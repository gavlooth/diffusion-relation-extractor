"""Count likelihood gradients, exact labels, actual births and trajectory replay."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch
from torch.func import functional_call

from dre.head.count import (CountContext, CountLawInput, CountNetwork, CountRecord, DocumentCountKey,
                            count_scalars, count_target, state_measures)
from dre.head.keep import GoldFact
from dre.head.rules import OpeningDecision, slot_birth_plan
from dre.head.state import FieldState
from dre.head.trajectory import decision_scalars
from dre.testing.count_fit import fit_readout, supported_examples
from dre.train.objective import covered_facts


def inputs(network, slots=1, level=.5):
    p = network.pool_heads * network.hidden
    return CountLawInput(torch.randn(1, 2 * p + 4, dtype=next(network.parameters()).dtype),
                         [0.] * 11 + [level, 0.], .75, level,
                         DocumentCountKey.from_document("redocred", "en", 400), slots, 4)


def network():
    model = CountNetwork(2, pool_heads=1, pooled_width=2, value_dim=4, latent=2, value_width=4).double()
    with torch.no_grad():
        model.count_readout_output.weight.normal_(0, .1)
    return model


def test_count_pools_and_all_parameters_have_correct_gradients():
    torch.manual_seed(18)
    model = network()
    parameters = dict(model.named_parameters())
    sizes = [p.numel() for p in parameters.values()]
    flat = torch.cat([p.detach().flatten() for p in parameters.values()]).requires_grad_()
    source = torch.randn(1, 2, 2, dtype=torch.double, requires_grad=True)
    example = inputs(model)

    def run(flat, source):
        params = {name: part.reshape_as(p) for (name, p), part in zip(parameters.items(), flat.split(sizes), strict=True)}
        pools = []
        for name in ("count_doc_pool", "count_slot_pool"):
            scores = torch.nn.functional.linear(source, params[name + ".weight"], params[name + ".bias"])
            pools.append((scores.transpose(1, 2).softmax(-1) @ source).flatten(1))
        example_ = replace(example, pooled=torch.cat((*pools, source.new_zeros(1, 4)), -1))
        return functional_call(model, params, ([example_],))

    assert torch.autograd.gradcheck(run, (flat, source), fast_mode=True, check_undefined_grad=False)
    loss = -model([example])[0, 1]
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    # The attention poolers are exercised by the numerical check above; prepooled
    # inputs deliberately do not create an attention-pool graph here.
    for (name, _), gradient in zip(model.named_parameters(), gradients, strict=True):
        if name.startswith(("count_doc_pool.", "count_slot_pool.")):
            continue
        assert gradient is not None and torch.isfinite(gradient).all(), name


def test_missing_label_counts_distinct_compatible_facts_and_skips_partial_or_overflow():
    facts = [SimpleNamespace(canonical=GoldFact(label, ((2, 3),), ((4, 5),))) for label in (1, 2)]
    held = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [0, None, None, None, None]]
    missing = len(facts) - covered_facts(held, facts, 0)
    assert missing == 1 and count_target(missing, True, 2) == 1
    assert count_target(missing, False, 2) is None
    assert count_target(missing, True, 1) is None
    held.append([None] * 5)
    assert len(facts) - covered_facts(held, facts, 0) == 0


def test_zero_birth_interval_does_not_infer_newborns_from_canvas_size():
    held = [[None] * 5, [1] * 5, [2] * 5]
    recent = state_measures(held, [.2, .4, .1], (1, 2))
    assert recent.opened == 1 and abs(recent.opened_expected - .6) < 1e-12
    empty = state_measures(held, [.2, .4, .1], (3, 3))
    assert empty.opened == empty.opened_expected == 0
    assert state_measures(held, [.2, .4, .1]).opened == 0
    context = CountContext(level=.25, call=2, newborn=(3, 3))
    assert count_scalars(empty, context)[3:6] == [0, 0, 0]


def test_history_replay_matches_live_reads_and_is_independent_by_document():
    torch.manual_seed(19)
    model = network()
    records = [[CountRecord.capture(inputs(model), 1), CountRecord.capture(inputs(model, slots=2), 0)],
               [CountRecord.capture(inputs(model), None)]]
    state, loss, labelled = model.replay(records)
    current = model.document_memory.initial(1, "cpu")
    expected_loss = current.sum() * 0
    for record in records[0]:
        logs, current, _ = model.read([record.inputs], current)
        expected_loss = expected_loss - logs[0, record.target]
    torch.testing.assert_close(state[:1], current)
    torch.testing.assert_close(loss[0], expected_loss)
    assert labelled == [2, 0] and loss[1] == 0
    records[1][0].inputs = replace(records[1][0].inputs, pooled=records[1][0].inputs.pooled + 100)
    after, _, _ = model.replay(records)
    torch.testing.assert_close(state[0], after[0])
    attached = inputs(model, slots=2)
    logs, _, current = model.read([attached], state[:1])
    assert current.shape == (1, model.document_memory.input_width)
    (-logs[0, 1] + loss[0]).backward()
    assert model.document_memory.initial_state.grad.abs().sum() > 0
    assert model.document_memory.recurrent.weight_hh.grad.abs().sum() > 0
    assert records[0][0].inputs.pooled.grad is None


def test_opening_uses_count_mode_at_ceiling_and_smallest_tie():
    state = FieldState(torch.full((2, 4, 5), -1), torch.zeros(2, 4, 5, dtype=torch.bool))
    valid = torch.arange(4) < torch.tensor([[1], [4]])
    logs = torch.tensor([[.1, .2, .35, .35], [.1, .2, .3, .4]], dtype=torch.double).log()
    _, means, law = decision_scalars(state, valid, [1, 4], [.5, .5], [1, 1], logs, [[0, 0, 0]] * 2, 4, 0)
    modes = law.argmax(-1)
    assert modes.tolist() == [2, 0]
    decision = OpeningDecision(means[0].item(), modes[0].item(), .25)
    ordinary = slot_birth_plan(existing_slots=1, decision=decision, call=1, max_calls=9)
    ceiling = slot_birth_plan(existing_slots=1, decision=decision, call=1, max_calls=1)
    terminal = slot_birth_plan(existing_slots=1, decision=decision, call=9, max_calls=9)
    assert ordinary.newborn_count == ceiling.newborn_count == 2
    assert ceiling.last and ceiling.cap_terminal and terminal.last and not terminal.cap_terminal and terminal.newborn_count == 2


def test_positive_clock_levels_do_not_become_the_zero_level_in_the_count_prior():
    model = CountNetwork(2, pool_heads=1, pooled_width=2, value_dim=4, latent=2, value_width=4)
    example = inputs(model, slots=3, level=1e-200)
    logs = model([example])
    assert torch.isfinite(logs).all() and logs[0, 0] == 0
    mean, dispersion = model.document_count_prior([example.key])[0].tolist()
    expected = math.log(example.level) + math.log(mean / (dispersion + mean)) + math.log(dispersion + example.filled)
    torch.testing.assert_close(logs[0, 1], logs.new_tensor(expected), rtol=0, atol=1e-5)


def test_count_fit_rejects_missing_covered_labels_even_if_the_canvas_can_only_return_zero():
    model = network()
    positive = dict(inputs=inputs(model), target=1, document=0, call=0, source="own")
    exhausted = dict(inputs=inputs(model, slots=4), target=0, document=0, call=1, source="own")
    with pytest.raises(ValueError, match="zero-count label with room left"):
        supported_examples([positive])
    with pytest.raises(ValueError, match="zero-count label with room left"):
        supported_examples([positive, exhausted])


def test_covered_label_fits_count_readout_without_changing_shared_document_memory():
    torch.manual_seed(21)
    model = network()
    before = {name: value.clone() for name, value in model.document_memory.state_dict().items()}
    example = dict(inputs=inputs(model, slots=3), target=0, document=0, call=1, source="own",
                   previous=model.document_memory.initial(1, "cpu").detach())
    # Snapshot 12400's Adam settings; only the readout is fitted.
    settings = dict(learning_rate=.0002, beta_1=.9, beta_2=.999, epsilon=1e-8)
    report = fit_readout(model, [example], settings, updates=1)
    assert report["after"]["mean_nll"] < report["before"]["mean_nll"]
    for name, value in model.document_memory.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_count_prior_stays_finite_at_extreme_log_parameters_and_nonpositive_divisor():
    for log_mean, log_disp in ((-120.0, 0.0), (120.0, 0.0), (0.0, -120.0), (0.0, 120.0), (-120.0, -120.0), (120.0, 120.0)):
        for filled in (0.0, 0.3, 2.0):
            model = network()
            with torch.no_grad():
                model.count_prior_sources[:, 0].fill_(log_mean)
                model.count_prior_sources[:, 1].fill_(log_disp)
                model.count_prior_sources[:, 2].zero_()
                model.count_prior_languages.zero_()
                model.count_prior_length.copy_(torch.tensor([0.0, 1.0, 0.0]))
            example = inputs(model, slots=1, level=0.5)
            example = replace(example, filled=filled)
            logs = model([example])
            assert torch.isfinite(logs).all()
            (-logs[0, 1]).backward()
            for parameter in (model.count_prior_sources, model.count_prior_languages, model.count_prior_length):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    model = network()
    with torch.no_grad():
        model.count_prior_length[1].fill_(0.0)
    logs = model([inputs(model, slots=1, level=0.5)])
    assert torch.isfinite(logs).all()
    (-logs[0, 1]).backward()
    assert torch.isfinite(model.count_prior_length.grad).all()
