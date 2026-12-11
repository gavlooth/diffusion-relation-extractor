"""Decision-network gradients, exact legal count laws and small exhaustive decision oracles."""

from dataclasses import replace
import itertools
import json
import math
import os
from pathlib import Path
import time

import pytest
import torch
from torch.func import functional_call

from dre.head.count import (CountContext, CountLawInput, CountNetwork, DocumentCountKey,
                            count_scalars, state_measures)
from dre.head.keep import (GoldFact, KeepNetwork, KeepStep, keep_input_hidden, keep_input_width,
                           keep_level_column, keep_loss, keep_loss_term, keep_slot_scalars,
                           keep_target, marginal_summaries, migrate_keep_tensors, others_mean,
                           right_together, set_loss, slots_that_can_close)
from dre.head.rules import OpeningDecision, accepts_retry, slot_birth_plan
from dre.testing.gradients import assert_gradients


def _flat_parameters(model):
    parameters = dict(model.named_parameters())
    sizes = [p.numel() for p in parameters.values()]
    flat = torch.cat([p.detach().flatten() for p in parameters.values()])
    def unpack(value):
        return {name: part.reshape_as(p) for (name, p), part in zip(parameters.items(), value.split(sizes))}
    return flat, unpack


def _count_inputs(model, pooled=None):
    if pooled is None:
        pooled = torch.randn(2, 2 * model.pool_heads * model.hidden + 4, dtype=next(model.parameters()).dtype)
    key = DocumentCountKey.from_document("redfm", "en", 300)
    return [CountLawInput(pooled[i:i+1], [float(j) / 13 for j in range(13)], 1.25, .6, key, i, 4) for i in range(2)]


def test_keep_network_and_all_its_parameters_have_correct_gradients():
    torch.manual_seed(4)
    model = KeepNetwork(2, width=2, digest=3, scalar_width=2).double()
    with torch.no_grad():
        for layer in (model.decision_output, model.set_check_output):
            layer.weight.normal_(0, .2)
    inputs = torch.randn(2, keep_input_width(2), dtype=torch.double)
    groups = torch.zeros(2, dtype=torch.long)
    flat, unpack = _flat_parameters(model)
    def run(parameters, previous):
        params = unpack(parameters)
        previous = torch.cat((params["initial"][None], previous[1:]), 0)
        step = functional_call(model, params, (inputs, previous, groups))
        # Exercise the set-check parameters through the normal forward contract too.
        features = torch.cat((step.decided, inputs.new_tensor([[1, 0, 0], [1, 1, 0]])), -1)
        from torch.nn import functional as f
        for name in ("set_check_first", "set_check_second"):
            features = f.gelu(f.linear(features, params[name + ".weight"], params[name + ".bias"]))
        checked = f.linear(features, params["set_check_output.weight"], params["set_check_output.bias"])
        return torch.cat((step.logits.flatten(), step.state.flatten(), checked.flatten()))
    assert_gradients(run, flat, torch.randn(2, 2))
    inputs.requires_grad_()
    model(inputs, model.initial.expand(2, -1), groups).logits.sum().backward()
    assert inputs.grad is None




def test_keep_search_equals_exhaustive_ranked_group_search():
    torch.manual_seed(11)
    model = KeepNetwork(2, width=3, digest=4, scalar_width=2)
    logits = torch.randn(8, 3)
    logits[0] = 0
    logits[7] = torch.tensor([2., 2., -0.])
    logits[6, 1] = -torch.inf
    offered = torch.tensor([[bool(mask >> f & 1) for f in range(3)] for mask in range(8)])
    step = KeepStep(logits, torch.zeros(8, 3), torch.randn(8, 3))
    with torch.no_grad():
        model.set_check_output.weight.normal_(0, 1)
    masks = torch.arange(8).repeat_interleave(8)
    table = model.check_sets(step, masks, offered.repeat(8, 1)).reshape(8, 8).detach()
    read = model.read_call(step, offered)
    for mask in range(8):
        order = sorted((f for f in range(3) if mask >> f & 1), key=lambda f: (-float(logits[mask, f]), f))
        feasible = [0]
        if len(order) == 1:
            feasible += [mask] if logits[mask, order[0]] > 0 else []
        else:
            for candidate in range(1, 8):
                k = candidate.bit_count()
                if candidate != sum(1 << f for f in order[:k]) or k > len(order):
                    continue
                if all(logits[mask, order[j]] > 0 and table[mask, sum(1 << f for f in order[:j+1])] > 0 for j in range(k)):
                    feasible.append(candidate)
        expected = max(feasible, key=int.bit_count)
        assert int((read.kept[mask] * (1 << torch.arange(3))).sum()) == expected


def test_count_law_is_normalized_and_has_exact_legal_support():
    model = CountNetwork(3, pool_heads=2, pooled_width=4, value_dim=4, latent=3, value_width=4).double()
    inputs = _count_inputs(model)
    inputs[1] = replace(inputs[1], level=0.)
    logs = model(inputs)
    torch.testing.assert_close(logs.exp().sum(-1), torch.ones(2, dtype=torch.double))
    assert logs[1, 0] == 0 and torch.isneginf(logs[1, 1:]).all()
    prior = model.document_count_prior([inputs[0].key])
    n, t, capacity = inputs[0].filled, inputs[0].level, inputs[0].support()
    expected = [0.]
    mu, k = prior[0].tolist()
    for m in range(capacity - 1):
        expected.append(expected[-1] + math.log((k+n+m)/(m+1)) + math.log(t*mu/(k+mu)))
    torch.testing.assert_close(logs[0], torch.tensor(expected, dtype=torch.double).log_softmax(-1))


def test_documents_do_not_influence_each_others_keep_or_count_laws():
    torch.manual_seed(17)
    keep = KeepNetwork(3, width=5, digest=7, scalar_width=3)
    x, previous = torch.randn(4, keep_input_width(3)), torch.randn(4, 5)
    groups = torch.tensor([0, 0, 1, 1])
    before = keep(x, previous, groups)
    x[2:] += 100
    previous[2:] += 100
    after = keep(x, previous, groups)
    torch.testing.assert_close(before.state[:2], after.state[:2])
    torch.testing.assert_close(before.decided[:2], after.decided[:2])
    torch.testing.assert_close(others_mean(previous, groups)[:2], previous[:2].flip(0))
    count = CountNetwork(3, pool_heads=2, pooled_width=4, value_dim=4, latent=3, value_width=4)
    with torch.no_grad():
        count.count_readout_output.weight.normal_(0, .2)
    inputs = _count_inputs(count)
    laws = count(inputs)
    inputs[1].pooled += 100
    torch.testing.assert_close(laws[0], count(inputs)[0])
    values = torch.randn(2, 3, 3)
    valid = torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    pools = count.pool(values, valid, slots=True)
    values[0, 2] += 100
    torch.testing.assert_close(pools, count.pool(values, valid, slots=True))
    assert torch.equal(pools[1], torch.zeros_like(pools[1]))


def test_keep_labels_preserve_joint_aliases_and_distinct_fact_coverage():
    fact = GoldFact(1, ((2, 3), (4, 5)), ((6, 7),))
    drawn, held = (1, 2, 5, 6, 7), [None] * 5
    right = right_together(held, drawn, [fact], 7)
    assert not right >> 7 & 1  # start and end from different aliases are not a pair
    mask, tied = keep_target(right, [-1., -2., -3.])
    assert mask == 5 and not tied
    # A different fact can support the entire subject but not this relation.
    # Among the two equal-size sets, the role's whole-event log mass wins.
    other = replace(fact, label=2, subjects=((2, 5),))
    right = right_together(held, drawn, [fact, other], 7)
    assert keep_target(right, [-4., -2., -1.]) == (6, True)
    held = [[None] * 5, [1, 2, 3, 6, 7], [0, None, None, None, None]]
    can_close, fits = slots_that_can_close(held, [fact], 0)
    assert fits and can_close == [True, True, False]


def test_keep_labels_equal_exhaustive_search_on_random_states():
    import random
    rng = random.Random(5)

    def fits_without(held, facts, without):
        open_slots = [slot for slot, values in enumerate(held) if values[0] != 0 and slot != without]
        return any(all(fact.agrees(held[slot]) for fact, slot in zip(facts, chosen))
                   for chosen in itertools.permutations(open_slots, len(facts)))

    for _ in range(400):
        pair = lambda: (rng.randrange(3), rng.randrange(3))  # noqa: E731
        facts = [GoldFact(rng.choice((1, 2)), tuple(pair() for _ in range(rng.randint(1, 2))),
                          tuple(pair() for _ in range(rng.randint(1, 2)))) for _ in range(rng.randint(0, 3))]
        held = [[rng.choice((None, None, 0, 1, 2))] + [rng.choice((None, None, 0, 1, 2)) for _ in range(4)]
                for _ in range(rng.randint(1, 4))]
        can_close, facts_fit = slots_that_can_close(held, facts, 0)
        assert facts_fit == fits_without(held, facts, None)
        assert can_close == [facts_fit and values[0] != 0 and fits_without(held, facts, slot)
                             for slot, values in enumerate(held)]
        values, drawn = held[0], [rng.randrange(3) for _ in range(5)]
        field_units = (0, 1, 1, 2, 2)
        hidden = sum({1 << unit for unit, held_value in zip(field_units, values) if held_value is None})
        right = right_together(values, drawn, facts, hidden)
        for mask in range(8):
            if not mask & ~hidden:
                shown = [draw if held_value is None and mask >> unit & 1 else held_value
                         for held_value, draw, unit in zip(values, drawn, field_units)]
                assert bool(right >> mask & 1) == any(fact.agrees(shown) for fact in facts)


def test_keep_loss_derivative_at_zero_and_weighted_set_loss():
    logits = torch.zeros(2, requires_grad=True)
    labels, weights = torch.tensor([1., 0.]), torch.tensor([2., 3.])
    keep_loss(logits, labels, weights).backward()
    torch.testing.assert_close(logits.grad, torch.tensor([-1., 1.5]))
    assert keep_loss_term(1000, False) == 1000
    assert keep_loss_term(-1000, True) == 1000
    model = KeepNetwork(2, width=3, digest=4, scalar_width=2)
    read = model.read_call(model(torch.randn(1, keep_input_width(2)), model.initial[None], torch.tensor([0])), torch.ones(1, 3, dtype=torch.bool))
    loss = set_loss(read, torch.ones(1, 8, dtype=torch.bool))
    assert float(loss.detach()) == pytest.approx(3 * math.log(2))


def test_keep_tensor_migration_preserves_relation_and_start_logits_and_full_pair_set_checks():
    rng = torch.Generator().manual_seed(7)
    old = {f"keep.{name}": torch.randn(shape, dtype=torch.double, generator=rng) for name, shape in
           [("decision_output.weight", (5, 3)), ("decision_output.bias", (5,)), ("set_check_first.weight", (3, 8))]}
    tensors = migrate_keep_tensors(old, "keep.")
    state = torch.randn(8, 3, dtype=torch.double, generator=rng)
    units = (torch.arange(8)[:, None] >> torch.arange(3) & 1).double()

    def linear(inputs, source, name, bias=None):
        return torch.nn.functional.linear(inputs, source[f"keep.{name}.weight"], bias)

    old_logits = linear(state, old, "decision_output", old["keep.decision_output.bias"])
    new_logits = linear(state, tensors, "decision_output", tensors["keep.decision_output.bias"])
    torch.testing.assert_close(new_logits, old_logits[:, [0, 1, 3]])
    torch.testing.assert_close(
        linear(torch.cat((state, units), -1), tensors, "set_check_first"),
        linear(torch.cat((state, units[:, [0, 1, 1, 2, 2]]), -1), old, "set_check_first"))


def test_feature_transforms_and_executed_newborn_interval():
    before, after = keep_slot_scalars(held=torch.zeros(1, 5, dtype=torch.bool),
        offered=torch.tensor([[True, False, True, False, False]]),
        logits=torch.tensor([[-math.inf, 0., -2., 0., 0.]]), previous=torch.zeros(1, 5), empty=torch.tensor([False]),
        lengths=torch.tensor([[2, 3]]), distance=torch.tensor([4]), level=torch.tensor([math.log(3)]),
        duplicates=torch.tensor([2]), joint=torch.tensor([-4.]), has_joint=torch.tensor([True]),
        unit_log_sum=torch.tensor([-math.inf]))
    assert before.shape == (1, 27) and after.shape == (1, 11)
    assert keep_input_hidden(keep_input_width(7)) == 7 and keep_level_column(7) == 72
    assert after[0, 0] == pytest.approx(math.log(3))
    assert before[0, 19] == pytest.approx(math.exp(-2))
    laws = [torch.tensor([[0., -torch.inf]])] * 5
    assert torch.isfinite(marginal_summaries(laws, 0)).all()
    context = CountContext()
    context.newborn = (1, 2)
    context.at_call(.5, 1)
    second = state_measures([[None]*5, [1]*5], [.3, .1], context.newborn)
    assert second.opened == 1 and second.opened_expected == pytest.approx(.9)
    scalars = count_scalars(second, context)
    assert len(scalars) == 13 and scalars[11] == .5


def test_last_call_and_ceiling_are_distinct_and_retry_requires_real_improvement():
    decision = OpeningDecision(3., 3, .5)
    assert slot_birth_plan(existing_slots=0, decision=decision, last=False, at_call_cap=True).newborn_count == 3
    assert slot_birth_plan(existing_slots=0, decision=decision, last=True, at_call_cap=True).newborn_count == 0
    assert accepts_retry(old_log_probability=-math.inf, proposed_log_probability=-2, same_event=False, log_normaliser=-3, slots=2)
    assert not accepts_retry(old_log_probability=-2, proposed_log_probability=-2+1e-8, same_event=False, log_normaliser=-3, slots=2)


REFERENCE = Path(os.environ.get("DRE_REFERENCE", str(Path.home() / "dre-scratch/reference/12400")))


@pytest.mark.skipif(not REFERENCE.exists(), reason="snapshot 12400 is on the remote machine")
def test_snapshot_loads_keep_and_count_by_name_with_shapes_checked():
    from safetensors.torch import load_file
    tensors = load_file(str(REFERENCE / "weights.safetensors"))
    keep, count = KeepNetwork(512), CountNetwork(512)
    keep.load_rust_weights(tensors)
    count.load_rust_weights(tensors)
    # Reject a transpose that could otherwise silently turn into a different warm start.
    broken = dict(tensors)
    broken["denoiser.count_document.weight"] = broken["denoiser.count_document.weight"].t()
    with pytest.raises(ValueError, match="Burn order"):
        count.load_rust_weights(broken)


@pytest.mark.skipif(not REFERENCE.exists(), reason="extraction decisions are on the remote machine")
def test_recorded_extraction_rules(capsys):
    totals, agreements, first = {}, {}, {}
    row_slots = {}
    def record(kind, same, event):
        totals[kind] = totals.get(kind, 0) + 1
        agreements[kind] = agreements.get(kind, 0) + int(same)
        if not same:
            first.setdefault(kind, event)
    for line in (REFERENCE / "cases/extraction/events.jsonl").open():
        e = json.loads(line)
        if e["kind"] == "opening":
            i = e["inputs"]
            row_slots[e["row"]] = i["existing_slots"]
        elif e["kind"] == "revision_decision":
            old = e["old_log_probability"] if e["old_log_probability"] is not None else -math.inf
            new = e["proposed_log_probability"] if e["proposed_log_probability"] is not None else -math.inf
            accepted = accepts_retry(old_log_probability=old, proposed_log_probability=new, same_event=e["same_event"],
                                     log_normaliser=e["log_normaliser"], slots=row_slots[e["row"]])
            record("retry_accept", accepted == e["accepted"], e)
    with capsys.disabled():
        print("RULE_REPORT", json.dumps({k: {"agreements": agreements[k], "total": totals[k], "first_disagreement": first.get(k)} for k in totals}))
        print("DECISION_TOTALS", json.dumps(totals))
    assert agreements == totals


@pytest.mark.skipif(os.environ.get("DRE_DECISION_GPU") != "1", reason="GPU cost measurement is opt-in")
def test_gpu_cost_256_slots_eight_documents(capsys):
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.manual_seed(23)
    device = "cuda"
    keep, count = KeepNetwork(512).to(device), CountNetwork(512).to(device)
    reports = {}
    for slots in (8, 64, 256):
        groups = torch.arange(8, device=device).repeat_interleave(slots)
        x = torch.randn(8 * slots, keep_input_width(512), device=device)
        previous = keep.initial.expand(8 * slots, -1)
        source = torch.randn(8, slots, 512, device=device)
        valid = torch.ones(8, slots, dtype=torch.bool, device=device)
        key = DocumentCountKey.from_document("redfm", "en", 1000)
        for name in ("keep", "count"):
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            if name == "keep":
                step = keep(x, previous, groups)
                read = keep.read_call(step, torch.ones(8*slots, 3, dtype=torch.bool, device=device))
                loss = keep_loss(step.logits, torch.ones_like(step.logits), torch.ones_like(step.logits)) + step.state.square().mean() + read.set_logits.square().mean()
            else:
                pooled = torch.cat((count.pool(source, valid), count.pool(source, valid, slots=True), source.new_zeros(8, 4)), -1)
                inputs = [CountLawInput(pooled[i:i+1], [0.]*13, slots*.7, .5, key, slots, 256) for i in range(8)]
                logs = count(inputs)
                loss = -logs[:, 0].mean()
            loss.backward()
            end.record()
            torch.cuda.synchronize()
            reports[f"{name}_{slots}"] = {"gpu_seconds": start.elapsed_time(end)/1000, "peak_bytes": torch.cuda.max_memory_allocated()}
            keep.zero_grad(set_to_none=True)
            count.zero_grad(set_to_none=True)
            del loss
    with capsys.disabled():
        print("GPU_REPORT", json.dumps(reports))
