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

from dre.circuit.evidence import ChainEvidence, HIDDEN, Values
from dre.circuit.oracle import Toy
from dre.circuit.queries import condition_pass
from dre.head.count import (CountContext, CountLawInput, CountNetwork, DocumentCountKey, StateMeasures,
                            count_scalars, missing_count_prior_logits, state_measures)
from dre.head.keep import (GoldFact, KeepNetwork, KeepStep, keep_input_hidden, keep_input_width,
                           keep_level_column, keep_loss, keep_loss_term, keep_slot_scalars,
                           keep_target, marginal_summaries, others_mean, reopen_target,
                           right_together, set_loss, slots_that_can_close)
from dre.head.rules import (HeldScope, accepts_retry, added_nothing, held_scope_log_probabilities,
                            held_scopes, joint_log_probabilities, opening_decision, reopened_fields,
                            retry_held_values, select_held_scope, slot_birth_plan, stops)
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
    return [CountLawInput(pooled[i:i+1], [float(j) / 21 for j in range(21)], 1.25, .6, key, i, 4) for i in range(2)]


def test_keep_network_and_all_its_parameters_have_correct_gradients():
    torch.manual_seed(4)
    model = KeepNetwork(2, width=2, digest=3, scalar_width=2).double()
    with torch.no_grad():
        for layer in (model.decision_output, model.reopen_output, model.set_check_output):
            layer.weight.normal_(0, .2)
    inputs = torch.randn(2, keep_input_width(2), dtype=torch.double)
    groups = torch.zeros(2, dtype=torch.long)
    flat, unpack = _flat_parameters(model)
    def run(parameters, previous):
        params = unpack(parameters)
        previous = torch.cat((params["initial"][None], previous[1:]), 0)
        step = functional_call(model, params, (inputs, previous, groups))
        # Exercise the set-check parameters through the normal forward contract too.
        features = torch.cat((step.decided, inputs.new_tensor([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0]])), -1)
        from torch.nn import functional as f
        for name in ("set_check_first", "set_check_second"):
            features = f.gelu(f.linear(features, params[name + ".weight"], params[name + ".bias"]))
        checked = f.linear(features, params["set_check_output.weight"], params["set_check_output.bias"])
        return torch.cat((step.logits.flatten(), step.state.flatten(), step.reopen.flatten(), checked.flatten()))
    assert_gradients(run, flat, torch.randn(2, 2))
    inputs.requires_grad_()
    model(inputs, model.initial.expand(2, -1), groups).logits.sum().backward()
    assert inputs.grad is None


def test_count_network_and_all_its_parameters_have_correct_gradients():
    torch.manual_seed(5)
    model = CountNetwork(2, pool_heads=1, pooled_width=2, width=2, value_dim=4, latent=2, value_width=2).double()
    with torch.no_grad():
        model.count_output.weight.normal_(0, .2)
    flat, unpack = _flat_parameters(model)
    source = torch.randn(2, 2, 2, dtype=torch.double)
    valid = torch.tensor([[True, True], [True, False]])
    def run(parameters, source):
        params = unpack(parameters)
        pools = []
        for name in ("count_doc_pool", "count_slot_pool"):
            logits = torch.nn.functional.linear(source, params[name + ".weight"], params[name + ".bias"]).transpose(1, 2)
            pools.append((logits.masked_fill(~valid.unsqueeze(1), -torch.inf).softmax(-1) @ source).flatten(1))
        pooled = torch.cat((*pools, source.new_zeros(2, 4)), -1)
        out = functional_call(model, params, (_count_inputs(model, pooled),))
        return torch.cat((out[0], out[1, :4]))
    assert_gradients(run, flat, source)


def test_keep_search_equals_exhaustive_ranked_group_search():
    torch.manual_seed(11)
    model = KeepNetwork(2, width=3, digest=4, scalar_width=2)
    logits = torch.randn(32, 5)
    logits[0] = 0
    logits[31] = torch.tensor([2., 2., -0., 1., 1.])
    logits[30, 1] = -torch.inf
    offered = torch.tensor([[bool(mask >> f & 1) for f in range(5)] for mask in range(32)])
    step = KeepStep(logits, torch.zeros_like(logits), torch.zeros(32, 3), torch.randn(32, 3))
    with torch.no_grad():
        model.set_check_output.weight.normal_(0, 1)
    all_masks = torch.tensor([[bool(mask >> f & 1) for f in range(5)] for mask in range(32)])
    rows = torch.arange(32).repeat_interleave(32)
    table = model.check_sets(step, rows, all_masks.repeat(32, 1)).reshape(32, 32).detach()
    read = model.read_call(step, offered)
    for mask in range(32):
        order = sorted((f for f in range(5) if mask >> f & 1), key=lambda f: (-float(logits[mask, f]), f))
        feasible = [0]
        if len(order) == 1:
            feasible += [mask] if logits[mask, order[0]] > 0 else []
        else:
            for candidate in range(1, 32):
                k = candidate.bit_count()
                if candidate != sum(1 << f for f in order[:k]) or k > len(order):
                    continue
                if all(logits[mask, order[j]] > 0 and table[mask, sum(1 << f for f in order[:j+1])] > 0 for j in range(k)):
                    feasible.append(candidate)
        expected = max(feasible, key=int.bit_count)
        assert int((read.kept[mask] * (1 << torch.arange(5))).sum()) == expected


def test_count_law_is_normalized_and_has_exact_legal_support():
    model = CountNetwork(3, pool_heads=2, pooled_width=4, width=5, value_dim=4, latent=3, value_width=4).double()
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
    count = CountNetwork(3, pool_heads=2, pooled_width=4, width=5, value_dim=4, latent=3, value_width=4)
    with torch.no_grad():
        count.count_output.weight.normal_(0, .2)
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
    right = right_together(held, drawn, [fact], 31)
    assert not right >> 31 & 1  # start and end from different aliases are not a pair
    mask, tied = keep_target(right, [-1., -2., -3., -4., -5.])
    assert mask == 27 and tied
    assert reopen_target([1, 2, 5, 6, 7], [fact], 31, 0, True) == 2
    held = [[None] * 5, [1, 2, 3, 6, 7], [0, None, None, None, None]]
    can_close, fits = slots_that_can_close(held, [fact], 0)
    assert fits and can_close == [True, True, False]
    assert reopen_target(held[2], [fact], 1, 0, False) == 1
    assert reopen_target([8, None, None, None, None], [fact], 0, 0, True) is None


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
        hidden = sum(1 << f for f in range(5) if values[f] is None)
        right = right_together(values, drawn, facts, hidden)
        for mask in range(32):
            if not mask & ~hidden:
                shown = [drawn[f] if mask >> f & 1 else values[f] for f in range(5)]
                assert bool(right >> mask & 1) == any(fact.agrees(shown) for fact in facts)
        if values[0] != 0:
            reopenable = rng.randrange(32) & ~hidden
            removals = [mask for mask in sorted(range(32), key=lambda mask: (mask.bit_count(), mask))
                        if not mask & ~reopenable
                        and any(fact.agrees([None if mask >> f & 1 else value for f, value in enumerate(values)]) for fact in facts)]
            assert reopen_target(values, facts, reopenable, 0, True) == (removals[0] if removals else None)


def test_keep_loss_derivative_at_zero_and_weighted_set_loss():
    logits = torch.zeros(2, requires_grad=True)
    labels, weights = torch.tensor([1., 0.]), torch.tensor([2., 3.])
    keep_loss(logits, labels, weights).backward()
    torch.testing.assert_close(logits.grad, torch.tensor([-1., 1.5]))
    assert keep_loss_term(1000, False) == 1000
    assert keep_loss_term(-1000, True) == 1000
    model = KeepNetwork(2, width=3, digest=4, scalar_width=2)
    read = model.read_call(model(torch.randn(1, keep_input_width(2)), model.initial[None], torch.tensor([0])), torch.ones(1, 5, dtype=torch.bool))
    loss = set_loss(read, torch.ones(1, 32, dtype=torch.bool))
    assert float(loss.detach()) == pytest.approx(5 * math.log(2))


def test_feature_transforms_and_carried_count_context():
    before, after = keep_slot_scalars(held=[False]*5, offered=[-math.inf, None, -2., None, None], previous=[0.]*5,
                                     empty=False, spans=(2, 3), distance=4, next_level=.25, duplicates=2, joint=-4.)
    assert len(before) == 27 and len(after) == 11
    assert keep_input_hidden(keep_input_width(7)) == 7 and keep_level_column(7) == 72
    assert after[0] == pytest.approx(math.log(3))
    laws = [torch.tensor([[0., -torch.inf]])] * 5
    assert torch.isfinite(marginal_summaries(laws, 0)).all()
    context = CountContext()
    first = state_measures([[None]*5], [.2])
    context.carry(first)
    context.at_call(.5, 1)
    second = state_measures([[None]*5, [1]*5], [.3, .1], context.previous)
    assert second.opened == 1 and second.opened_expected == pytest.approx(.9)
    scalars = count_scalars(second, second.minus(first), context)
    assert len(scalars) == 21 and scalars[11] == .5


def test_circuit_retry_queries_use_the_same_joint_and_do_not_change_supplied_values():
    toy = Toy.random(73, soft=True)
    call = toy.call()
    own = ChainEvidence.hidden(2)
    own.fields[0][0] = Values((1,))
    own.fields[1][0] = Values((1,))
    scopes = [[HeldScope(0, (True, False, False, False, False)), HeldScope(1, (True, False, False, False, False))]]
    scores = held_scope_log_probabilities(call, [own], scopes)[0]
    for scope, score in zip(scopes[0], scores):
        reduced = own.copy()
        reduced.fields[scope.slot][0] = HIDDEN
        expected = toy.log_mass(own, own) - toy.log_mass(reduced, own)
        assert score == pytest.approx(min(expected, 0.), abs=1e-10)
    released = own.copy()
    released.fields[0][0] = HIDDEN
    pass_ = condition_pass(call, [released])
    scores = joint_log_probabilities(pass_, [[[(0, [Values((1,)), HIDDEN, HIDDEN, HIDDEN, HIDDEN])]], [[]]])
    assert scores[0, 0] == pytest.approx(toy.log_mass(own, released) - toy.log_mass(released, released), abs=1e-10)
    assert scores[1, 0] == 0
    result = retry_held_values(call, [own], scopes, [[.3] * 49])
    for q in range(2):
        if q != result.selected[0].slot or not result.accepted[0]:
            assert result.evidence[0].fields[q] == own.fields[q]
    assert held_scopes(held=[[1, 2, None, None, None]], supplied=[[True, False, False, False, False]], no_relation=0) == [HeldScope(0, (False, True, False, False, False))]


def test_last_call_and_ceiling_are_distinct_and_retry_requires_real_improvement():
    decision = opening_decision(probabilities=[0., 0., 0., 1.], n_hat=0, existing_slots=0, max_slots=3, level=1.)
    assert decision.openings == 1 and decision.tail_cut == 3
    assert decision.next_level == pytest.approx(2/3)
    assert slot_birth_plan(existing_slots=0, decision=decision, last=False, at_call_cap=True).newborn_count == 3
    assert slot_birth_plan(existing_slots=0, decision=decision, last=True, at_call_cap=True).newborn_count == 0
    assert stops(after_nothing_added=True, openings=1, has_hidden=True)
    assert accepts_retry(old_log_probability=-math.inf, proposed_log_probability=-2, same_event=False, log_normaliser=-3, slots=2)
    assert not accepts_retry(old_log_probability=-2, proposed_log_probability=-2+1e-8, same_event=False, log_normaliser=-3, slots=2)
    assert reopened_fields(logits=[1]*5, reopenable=[True]*5, last=True) == [False]*5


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
    broken["denoiser.count_first.weight"] = broken["denoiser.count_first.weight"].t()
    with pytest.raises(ValueError, match="Burn order"):
        count.load_rust_weights(broken)


@pytest.mark.skipif(not REFERENCE.exists(), reason="extraction decisions are on the remote machine")
def test_recorded_extraction_rules(capsys):
    totals, agreements, first = {}, {}, {}
    differences, row_slots = {}, {}
    def record(kind, same, event):
        totals[kind] = totals.get(kind, 0) + 1
        agreements[kind] = agreements.get(kind, 0) + int(same)
        if not same:
            first.setdefault(kind, event)
    for line in (REFERENCE / "cases/extraction/events.jsonl").open():
        e = json.loads(line)
        if e["kind"] == "opening":
            i, d, p = e["inputs"], e["decision"], e["plan"]
            row_slots[e["row"]] = i["existing_slots"]
            log = i["count_log_masses"]
            shift = max(log)
            weights = [math.exp(x-shift) for x in log]
            probabilities = [x/sum(weights) for x in weights]
            decision = opening_decision(probabilities=probabilities, n_hat=i["n_hat"], existing_slots=i["existing_slots"], max_slots=i["max_slots"], level=i["level"])
            record("openings", decision.openings == d["openings"] and decision.tail_cut == d["tail_cut"], e)
            for output, reference in d.items():
                difference = abs(getattr(decision, output) - reference)
                item = differences.setdefault(output, {"max_absolute": 0., "max_relative": 0.})
                item["max_absolute"] = max(item["max_absolute"], difference)
                item["max_relative"] = max(item["max_relative"], difference / abs(reference) if reference else 0.)
            record("level", math.isclose(decision.next_level, d["next_level"], rel_tol=1e-12, abs_tol=1e-15), e)
            last = stops(after_nothing_added=i["after_nothing_added"], openings=decision.openings, has_hidden=i["has_hidden"])
            plan = slot_birth_plan(existing_slots=i["existing_slots"], decision=decision, last=last, at_call_cap=i["at_call_cap"])
            record("stop", plan.last == p["last"] and plan.cap_terminal == p["cap_terminal"] and plan.newborn_count == p["newborn_count"], e)
        elif e["kind"] == "revision_draw":
            candidates = e["candidates"]
            scopes = [HeldScope(c["slot"], tuple(x is not None for x in c["fields"])) for c in candidates]
            selected = select_held_scope(scopes=scopes, log_probabilities=[c["log_probability"] if c["log_probability"] is not None else -math.inf for c in candidates],
                                         empty=[c["fields"][0] == "Empty" for c in candidates])
            actual = None if selected is None else {"slot": selected.slot, "fields": list(selected.fields)}
            record("retry_scope", actual == e["selected"], e)
        elif e["kind"] == "revision_decision":
            old = e["old_log_probability"] if e["old_log_probability"] is not None else -math.inf
            new = e["proposed_log_probability"] if e["proposed_log_probability"] is not None else -math.inf
            accepted = accepts_retry(old_log_probability=old, proposed_log_probability=new, same_event=e["same_event"],
                                     log_normaliser=e["log_normaliser"], slots=row_slots[e["row"]])
            record("retry_accept", accepted == e["accepted"], e)
        elif e["kind"] == "keep_decision":
            reopened = reopened_fields(logits=e["reopen_logits"], reopenable=[e["reopenable_mask"] >> f & 1 for f in range(5)], last=False)
            record("reopen", sum(1 << f for f in range(5) if reopened[f]) == e["reopened_mask"], e)
    with capsys.disabled():
        print("RULE_REPORT", json.dumps({k: {"agreements": agreements[k], "total": totals[k], "first_disagreement": first.get(k)} for k in totals}))
        print("DIFFERENCE_REPORT", json.dumps(differences))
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
                read = keep.read_call(step, torch.ones(8*slots, 5, dtype=torch.bool, device=device))
                loss = keep_loss(step.logits, torch.ones_like(step.logits), torch.ones_like(step.logits)) + step.state.square().mean() + read.set_logits.square().mean()
            else:
                pooled = torch.cat((count.pool(source, valid), count.pool(source, valid, slots=True), source.new_zeros(8, 4)), -1)
                inputs = [CountLawInput(pooled[i:i+1], [0.]*21, slots*.7, .5, key, slots, 256) for i in range(8)]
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
