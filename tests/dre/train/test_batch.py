"""The objective of whole documents on a tiny joined model, one optimiser update, and the optimiser's
groups and schedule beside the Rust run's own records."""

from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace
import io
import json
import math
import os
from pathlib import Path
from random import Random, getstate
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dre.circuit.evidence import ChainEvidence
from dre.data.documents import Document, GoldRelation
from dre.data.packing import Microbatch, PackingLimits
from dre.encoder.encoder import retired_rust_encoder_tensors
from dre.head.count import CountNetwork, retired_rust_count_tensors
from dre.head.keep import KeepNetwork
from dre.head.linker import SameEntityLinker
from dre.head.clock import LevelClock
from dre.head.actions import ActionValues
from dre.head.revision import RevisionNetwork
from dre.head.state import FieldState, SlotLayout, SoftMask
from dre.model import RelationExtractor
from dre.train.corruption import CorruptionDraw, Survivor
from dre.train.diagnostics import gold_log_probabilities
from dre.train.objective import batch_objective, encode_microbatch
from dre.train.targets import content_target, gold_facts
from dre.train.optimizer import (GATE_LEARNING_RATE, CircuitOptimizer, FlowUpdate, Schedule, neural_optimizer,
                                 _parameter_kind, parameter_kinds, schedule_end, set_learning_rates,
                                 update_rows)
from dre.train.update import Trainer


def config():
    width = 4
    labels = ["NO_RELATION", "related", "other"]
    return {
        "ontology": {"labels": labels, "no_relation": "NO_RELATION",
                     "relations": [{"name": name, "description": "d"} for name in labels]},
        "encoder": {"max_tokens": 16, "embedding": {"vocab_size": 16, "embedding_dim": 3, "d_model": width},
                    "stream_init": {"d_model": width, "perturbation_std": 0.02},
                    "backbone": {"d_model": width, "schedule": ["SwiGlu"] * 5,
                                 "block_configs": [{"SwiGlu": {"d_model": width, "d_ff": 8}} for _ in range(5)],
                                 "ohc": {"d_model": width, "gate_scale_init": 0.01, "write_scale_init": 0.1,
                                         "gate_norm_epsilon": 1e-6, "norm_epsilon": 8e-6},
                                 "readout": {"d_model": width, "epsilon": 1e-5, "norm_epsilon": 8e-6},
                                 "relay_init": {"d_model": width, "relay_slots": 2, "perturbation_std": 0.02}}},
        "denoiser": {"hidden": width, "heads": 1, "head_dim": width, "graph_hidden": 8,
                     "circuit_states": 2, "gate_groups": 1},
        "span_prior": {"source_hidden": width, "heads": 1, "head_dim": width, "feedforward_hidden": 8,
                       "scorer_width": 4, "width_embedding": 2, "max_width": 2},
        "local_attention_radius": 1, "guidance": {"readout_trajectories": 2,
                                                    "max_component_slots": 4, "max_assignments": 16,
                                                    "constraint_specs": []},
        "train": {"sampling_seed": 19, "freeze_encoder": False, "soft_mask_probability": 0.8, "phase": "Joint",
                  "optimizer": optimizer_settings()},
        "output_schemas": [{"id": "redocred", "labels": labels, "label_mapping": {label: label for label in labels}}],
    }


def optimizer_settings():
    return {"schedule_start": 10, "schedule_continuation": None, "warmup_steps": 2, "learning_rate": 0.001,
            "final_learning_rate_fraction": 0.1, "soft_mask_learning_rate": 0.01, "weight_decay": 0.05,
            "beta_1": 0.9, "beta_2": 0.999, "epsilon": 1e-8, "lngram_tables_reference_rule": False,
            "gradient_clip_norm": 1.0}


class Tokens:
    def __init__(self, text):
        self.ids = np.array([ord(character) % 12 + 1 for character in text], dtype=np.int64)
        self.raw_start = np.arange(len(text), dtype=np.int64)
        self.raw_end = self.raw_start + 1

    def __len__(self):
        return len(self.ids)


class Tokenizer:
    pad_id = 0

    def encode(self, text):
        return Tokens(text)


def document(text="abcd", complete=True, facts=((0, 1, 1),)):
    """Entities are the characters at 0, 2 and (in a longer text) 4; `facts` are (subject, object, label)."""
    entities = [{"id": index, "mentions": [{"start": start, "end": start + 1, "text": text[start]}]}
                for index, start in enumerate(range(0, len(text) - 1, 2))]
    record = {"source": "redocred", "language": "en", "split": "train", "id": text, "text": text,
              "entities": entities, "relations": []}
    gold = [GoldRelation(subject, object_, label, None) for subject, object_, label in facts]
    return Document(record, Tokens(text), [[(mention["start"], mention["end"])] for mention in
                                           (entity["mentions"][0] for entity in entities)],
                    gold, sorted({(subject, object_) for subject, object_, _ in facts}),
                    [tuple(fact) for fact in facts] if complete else None)


def options(own=0.0):
    return {"max_slots": 3, "max_calls": 4, "max_padded_tokens": 16, "seed": 19, "train_indefinitely": False,
            "steps": 30, "exposure_warmup_start_step": 0, "exposure_warmup_updates": 0, "exposure_own_probability": own}


def model():
    torch.manual_seed(7)
    found = RelationExtractor(config())
    # The same networks at small widths, and trained-like nonzero outputs for the decisions.
    found.keep = KeepNetwork(4, width=3, digest=4, scalar_width=2)
    found.count = CountNetwork(4, pool_heads=1, pooled_width=3, value_dim=4, latent=3, value_width=3)
    found.same_entity_linker = SameEntityLinker(4, hidden_width=3)
    found.revision = RevisionNetwork(4, found.keep.width, found.document_memory.width)
    found.level_clock = LevelClock(4, found.document_memory.raw_read_width)
    found.actions = ActionValues(4, found.document_memory.raw_read_width, found.keep.width)
    with torch.no_grad():
        for layer in (found.keep.decision_output, found.keep.set_check_output,
                      found.count.count_readout_output):
            layer.weight.normal_(0, 0.5)
        found.keep.decision_output.bias.fill_(1.0)
    return found


def terms(objective):
    return {name: getattr(objective.terms, name).detach() for name in
            ("content", "forward_hidden", "forward_extra", "count", "linker", "role_argument")}


def test_measured_action_probe_rate_selects_the_same_occurrence_after_a_split():
    from dre.extract.reverse import random_key
    from dre.train.corruption import draw_corruption
    from dre.train.objective import _select_action_probe

    documents = [document(), document(), document(facts=()), document(complete=False)]
    seed, cap = 19, 4
    complete = [0, 1, 2]
    rate = 6.37 / ((101 / 37) * 14.678727341990452)
    forward_selections, sampled = 0, set()
    python_rng, torch_rng = getstate(), torch.get_rng_state()

    def select(order, draws, step, max_calls=cap):
        probe = _select_action_probe(documents, order, [draws[index] for index in order],
                                   {"max_calls": max_calls}, step, seed)
        return order[probe.owner] if probe is not None else None

    for step in range(128):
        draws = [draw_corruption(doc, [1] * len(doc.gold), seed=seed, step=step, occurrence=index,
                                 max_slots=3, soft_probability=.8, own_probability=.5)
                 for index, doc in enumerate(documents)]
        assert draws[0].key != draws[1].key
        random = Random(random_key(seed, "action document", step))
        expected = None
        if random.random() < len(complete) * rate:
            occurrence = random.choice(complete)
            draw = draws[occurrence]
            if draw.own:
                expected = occurrence
                sampled.add(occurrence)
            else:
                forward_selections += 1
        assert select([0, 1, 2, 3], draws, step) == expected
        assert select([3, 0, 2, 1], draws, step) == expected
        split = [select(order, draws, step) for order in ([2, 0], [3], [1])]
        assert [probe for probe in split if probe is not None] == ([] if expected is None else [expected])
        assert select([0, 1, 2, 3], draws, step, max_calls=1) is None
        assert select([0, 1, 2, 3], draws, step, max_calls=2) is None
    assert sampled == set(complete) and forward_selections
    assert getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)


@pytest.mark.parametrize("own", [0.0, 1.0])
def test_a_document_contributes_the_same_loss_alone_as_packed_with_another(own):
    found = model().eval()
    first = document("abcdef", facts=((0, 1, 1), (1, 2, 2)))
    second = document("ghij", complete=False)
    relations = torch.randn(3, 4)
    together = batch_objective(found, [first, second], Microbatch(((0, 1),), 16, 3, False), relations, options(own),
                               step=3, seed=19, pad_id=0)
    reversed_rows = batch_objective(found, [first, second], Microbatch(((1,), (0,)), 8, 3, False), relations,
                                    options(own), step=3, seed=19, pad_id=0)
    alone = [batch_objective(found, [first, second], Microbatch(((index,),), 8, 3, False), relations, options(own),
                             step=3, seed=19, pad_id=0) for index in range(2)]
    assert together.metrics["order"] == [0, 1] and reversed_rows.metrics["order"] == [1, 0]
    assert together.metrics["own"] == [bool(own)] * 2
    for name, values in terms(together).items():
        for index in range(2):
            expected = terms(alone[index])[name][0]
            torch.testing.assert_close(values[index], expected, atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(terms(reversed_rows)[name][1 - index], expected, atol=2e-5, rtol=2e-4)
    # The update's document mean adds the microbatches' parts.
    torch.testing.assert_close(together.terms.total(2), alone[0].terms.total(2) + alone[1].terms.total(2), atol=2e-5, rtol=2e-4)
    # The partly labelled document has no count term and no EMPTY target; the complete one has both kinds.
    assert together.metrics["count_targets"][1] is None and together.metrics["empty_targets"][1] == 0
    assert together.metrics["count_targets"][0] is not None
    assert together.metrics["placed_facts"] == [min(2, together.metrics["slots"][0]), 1]


@torch.no_grad()
def test_own_exposure_is_uniform_over_each_realized_trajectory(monkeypatch):
    from collections import Counter

    from dre.head.count import DocumentCountKey
    from dre.train import objective

    found = model().eval()
    short, long = document("abcd"), document("efghij")
    documents = [short, long] * 256
    rows = len(documents)
    encoded, _, _, offsets, boundaries = encode_microbatch(
        found, documents, Microbatch(tuple((row,) for row in range(rows)), 8, 3, False),
        torch.randn(3, 4), 0, lambda _: nullcontext())
    settings = options(1.)
    cap = settings["max_calls"]
    process = objective.ReverseProcess(found, encoded, [DocumentCountKey(None, None, 1.)] * rows,
                                       list(range(rows)), [{0, 1, 2}] * rows, 3, cap, offsets, boundaries)
    draws = [SimpleNamespace(own=True, key=row) for row in range(rows)]
    prepare_original = process.prepare_call.__func__

    def prepare(process):
        pre = prepare_original(process)
        births = [replace(birth, last=(call + 1 == (2 if len(offsets) == 4 else cap)), newborn_count=0)
                  for birth, call, offsets in zip(pre.births, process.calls, process.token_offsets, strict=True)]
        return replace(pre, births=births)

    monkeypatch.setattr(objective.ReverseProcess, "prepare_call", prepare)
    objective.own_rollout(process, draws, documents, [[] for _ in documents])
    for selected, length, critical in ((process.calls[::2], 2, 10.83), (process.calls[1::2], cap, 16.27)):
        counts = Counter(selected)
        assert set(counts) == set(range(length))
        mean = len(selected) / length
        # Pearson's chi-square, p=0.001 for 1 and 3 degrees of freedom respectively.
        assert sum((count - mean) ** 2 / mean for count in counts.values()) < critical


def test_compacted_exposure_uses_the_surviving_rows_relation_domain(monkeypatch):
    from dre.head.count import DocumentCountKey
    from dre.train import objective

    found = model().eval()
    documents = [document("abcd"), document("efgh", facts=((0, 1, 2),))]
    encoded, _, _, offsets, boundaries = encode_microbatch(
        found, documents, Microbatch(((0,), (1,)), 8, 3, False), torch.randn(3, 4), 0, lambda _: nullcontext())
    process = objective.ReverseProcess(found, encoded, [DocumentCountKey(None, None, 1.)] * 2, [11, 12],
                                       [{0, 1}, {0, 2}], 3, 2, offsets, boundaries)
    objective._resized(process, [1, 1])
    facts = [gold_facts(own, encoded.support, row) for row, own in enumerate(documents)]
    draws = [SimpleNamespace(own=True, key=key) for key in process.seeds]
    prepare, refine = process.prepare_call.__func__, process.refine.__func__
    observed = []

    def prepare_uneven(self):
        pre = prepare(self)
        # Both rows enter the prepass. The first stops there; the second runs
        # content with no newborn slots, so openings cannot rebuild its mask.
        return replace(pre, births=[replace(birth, last=row == 0, newborn_count=0)
                                    for row, birth in enumerate(pre.births)])

    def observe_draw(self, frame, prepared):
        observed.append(torch.isfinite(frame.circuit.potentials[0]).tolist())
        return refine(self, frame, prepared)

    monkeypatch.setattr(objective, "_own_call_candidates", lambda key, cap: [1])
    monkeypatch.setattr(objective.ReverseProcess, "prepare_call", prepare_uneven)
    monkeypatch.setattr(objective.ReverseProcess, "refine", observe_draw)
    with torch.no_grad():
        objective.own_rollout(process, draws, documents, facts)
    assert process.calls == [0, 1] and process.counts == [1, 1]
    assert observed == [[[[True, False, True]]]]


def test_parked_documents_keep_the_same_draws_and_clock_labels_with_different_peers(monkeypatch):
    from dre.head.count import DocumentCountKey
    from dre.train import objective

    found = model().double().eval()
    target, short, long = [document(text) for text in ("abcd", "efgh", "ijklmnop")]
    relations = torch.randn(3, 4, dtype=torch.float64)
    keys = {doc.record["id"]: index for index, doc in enumerate((target, short, long), 11)}
    original_prepare = objective.ReverseProcess.prepare_call
    original_refine = objective.ReverseProcess.refine
    history = []

    def prepare(process):
        pre = original_prepare(process)
        births = [replace(birth, last=(key == keys["abcd"] and call == 2),
                          newborn_count=int(count < 2))
                  for birth, count, key, call in zip(pre.births, process.counts, process.seeds, process.calls, strict=True)]
        return replace(pre, births=births)

    def refine(process, *args):
        results = original_refine(process, *args)
        history.extend((result.drawn, result.committed, result.accepted_revisions)
                       for key, result in zip(process.seeds, results, strict=True)
                       if key == keys["abcd"] and result is not None)
        return results

    monkeypatch.setattr(objective.ReverseProcess, "prepare_call", prepare)
    monkeypatch.setattr(objective.ReverseProcess, "refine", refine)
    monkeypatch.setattr(objective, "_own_call_candidates", lambda key, cap: {11: [3, 1], 12: [1], 13: [3]}[key])

    @torch.no_grad()
    def run(documents, with_probe=True):
        history.clear()
        rows = len(documents)
        encoded, _, _, offsets, boundaries = encode_microbatch(
            found, documents, Microbatch(tuple((row,) for row in range(rows)), 8 * rows, 3, False),
            relations, 0, lambda _: nullcontext())
        process = objective.ReverseProcess(found, encoded, [DocumentCountKey(None, None, 1.)] * rows,
            [keys[doc.record["id"]] for doc in documents], [{0, 1, 2}] * rows, 3, 4, offsets, boundaries)
        gold = [gold_facts(doc, encoded.support, row) for row, doc in enumerate(documents)]
        draws = [SimpleNamespace(own=True, key=keys[doc.record["id"]], lifetimes=(.9,)) for doc in documents]
        probe = objective.ActionProbe(documents.index(target), Random(11)) if with_probe else None
        torch_rng = torch.get_rng_state()
        objective.own_rollout(process, draws, documents, gold, probe)
        if probe is not None:
            assert probe.eligible_calls == 2
            assert probe.call == 1 and probe.reused_calls == 1
            # Two ordinary calls, one immediate finish and one terminal readout.
            assert len(history) == 4
        assert torch.equal(torch.get_rng_state(), torch_rng)
        row = documents.index(target)
        assert process.calls[row] == 1
        if long in documents:
            assert process.calls[documents.index(long)] == 3
        values = process.state.values[row, :process.counts[row]].tolist()
        stream = process.generators[row].get_state()
        prep = process.prepare_call()
        clocks = objective._clock_targets(process, prep, gold, draws, documents)
        assert clocks[row] is not None
        answers = None
        if probe is not None:
            answers = (probe.call, probe.finish_now.drawn, probe.continue_at_mode.drawn, list(history))
        return stream, (values, clocks[row]), answers

    alone, reference, answers = run([target])
    for docs in ([target, short], [long, target]):
        stream, result, paired = run(docs)
        assert torch.equal(stream, alone)
        assert result == reference and paired == answers
        unprobed, result, _ = run(docs, with_probe=False)
        assert torch.equal(unprobed, stream)
        assert result == reference


@pytest.mark.parametrize("choices", [[], [1]])
@pytest.mark.parametrize("cap", [3, 4])
@torch.no_grad()
def test_own_rollout_samples_populated_stop_even_without_room_for_openings(monkeypatch, choices, cap):
    from dre.head.count import DocumentCountKey
    from dre.head.rules import slot_birth_plan
    from dre.train import objective

    found = model().eval()
    documents = [document("abcd")]
    encoded, _, _, offsets, boundaries = encode_microbatch(
        found, documents, Microbatch(((0,),), 8, 3, False), torch.randn(3, 4), 0, lambda _: nullcontext())
    process = objective.ReverseProcess(found, encoded, [DocumentCountKey(None, None, 1.)], [11],
                                       [{0, 1, 2}], 1, cap, offsets, boundaries)
    original_prepare = objective.ReverseProcess.prepare_call

    def prepare(process):
        pre = original_prepare(process)
        count = process.counts[0]
        decision = replace(pre.decisions[0], openings=int(count == 0))
        birth = slot_birth_plan(existing_slots=count, decision=decision, last=True,
                                at_call_cap=process.calls[0] + 1 == process.max_calls)
        return replace(pre, decisions=[decision], births=[birth])

    monkeypatch.setattr(objective.ReverseProcess, "prepare_call", prepare)
    monkeypatch.setattr(objective, "_own_call_candidates", lambda key, cap: list(choices))
    probe = objective.ActionProbe(0, Random(11))
    draws = [SimpleNamespace(own=True, key=11)]
    facts = [gold_facts(documents[0], encoded.support, 0)]
    objective.own_rollout(process, draws, documents, facts, probe)
    assert process.calls == [len(choices)]
    assert process.counts == [len(choices)]
    assert probe.eligible_calls == 1 and probe.call == 1
    assert probe.reused_calls == 0
    assert probe.continuation_openings == 0
    assert probe.finish_now.births.last and probe.continue_at_mode.births.last
    assert (probe.finish_now.call, probe.continue_at_mode.call) == (2, 3)
    if cap == 3:
        assert probe.continue_again is None
        return
    assert probe.continue_again.call == 4
    from dre.train.labels_clock import ActionLabel
    label = ActionLabel((0, 0, 1), (1, 0, 0), (1, 0, 0))
    with torch.enable_grad():
        loss = probe.loss(found, label)
        loss.backward()
    report = probe.report(label)
    assert report["next_stop"]["advantage"] == 0
    assert report["next_stop"]["finish_now_counts"] == report["continuation_counts"]
    expected = ((report["predicted_advantage"] - 1) ** 2 + report["next_stop"]["predicted_advantage"] ** 2) / 2
    assert loss.item() == pytest.approx(expected)
    assert found.actions.readout.recurrent.weight_hh.grad.abs().sum() > 0
    assert found.level_clock.readout.output.weight.grad is None


def test_uneven_exposure_matches_dense_calls_through_the_attached_gradient(monkeypatch):
    from dre.head.count import CountRecord, count_target
    from dre.train import objective

    found = model().double().eval()
    documents = [document("abcdef"), document("ghij"), document("klmnopqr"), document("stuvwxyzab")]
    physical = Microbatch(((3,), (2,), (0, 1)), 16, 3, False)
    relations = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        found.revision.output.weight.zero_()
        found.revision.output.bias.copy_(torch.tensor([-2., -1., -1., 2.]))
    draw_original = objective.draw_corruption
    prepare_original = objective.ReverseProcess.prepare_call
    refine_original = objective.ReverseProcess.refine

    def draw(document, alias_counts, *, occurrence, **kwargs):
        # A first-round row, two selected interior states (one with a speculative suffix),
        # and a selected last state at the call cap.
        original = draw_original(document, alias_counts, occurrence=occurrence,
                                 **(kwargs | {"own_probability": float(occurrence != 3)}))
        return replace(original, key=occurrence)

    def prepare(process):
        result = prepare_original(process)
        births = []
        for birth, offsets, calls, count in zip(result.births, process.token_offsets, process.calls, process.counts,
                                                strict=True):
            last = (len(offsets) == 8 and calls == 2) or calls + 1 == process.max_calls
            births.append(replace(birth, last=last, newborn_count=int(not last and count < 2)))
        return replace(result, births=births)

    def dense(process, draws, documents, facts, probe, min_calls):
        """Reference: dense calls keep the padded batch, not the inactive draws."""
        assert min_calls == 1  # these options set no call floor
        rows = range(process.rows)
        paths = [[] for _ in rows]
        revision_paths = [[] for _ in rows]
        selected = [{0: 1, 1: 3, 2: 1, 3: 0}[draw.key] for draw in draws]
        while True:
            exposed = [process.calls[row] < selected[row] for row in rows]
            process.done = [not use for use in exposed]
            if not any(exposed):
                process.done = [False] * process.rows
                return paths, revision_paths, list(process.calls), [None] * process.rows
            before = process.state
            prepared = process.prepare_call()
            for row, values in enumerate(before.values.tolist()):
                if exposed[row]:
                    own = [[None if value < 0 else value for value in slot] for slot in values[:process.counts[row]]]
                    missing = len(facts[row]) - objective.covered_facts(own, facts[row], process.model.no_relation)
                    inputs = prepared.count_inputs[row]
                    target = count_target(missing, documents[row].fully_labelled, inputs.support())
                    process.count_history[row].append(CountRecord.capture(inputs, target))
            process.apply_openings(prepared, retry_rows=exposed)
            content = process.content_frame()
            objective._record_revision(process.revision_examples, documents, facts, revision_paths,
                                       process.model.no_relation, rows)
            parked = [(process.generators[row], process.generators[row].get_state())
                      for row in rows if not exposed[row]]
            objective._record_keep(process.refine(content, prepared), documents, facts, paths, rows)
            for generator, state in parked:
                assert torch.equal(generator.get_state(), state)
            if process.state.soft is not None:
                for item in fields(process.state.soft):
                    output = getattr(process.state.soft, item.name)
                    for row in rows:
                        if not exposed[row]:
                            output[row].fill_(SoftMask.fill(item.name))
                            if before.soft is not None:
                                previous = getattr(before.soft, item.name)
                                output[row, :previous.shape[1]] = previous[row]

    def run(rollout):
        snapshot, generated = [], []

        def refine(process, *args):
            results = refine_original(process, *args)
            generated.extend((key, result.call, result.drawn, result.committed, result.accepted_revisions)
                             for key, result in zip(process.seeds, results, strict=True) if result is not None)
            return results

        def capture(process, *args):
            with monkeypatch.context() as detached:
                detached.setattr(objective.ReverseProcess, "refine", refine)
                paths = rollout(process, *args)
            state = process.state
            snapshot.extend((state.values.clone(), state.supplied.clone()))
            snapshot.extend(getattr(state.soft, item.name).clone() for item in fields(state.soft))
            snapshot.extend(generator.get_state() for generator in process.generators)
            exposed = dict(zip(process.seeds, process.calls, strict=True))
            generated[:] = [item for item in generated if item[1] <= exposed[item[0]]]
            return paths

        monkeypatch.setattr(objective, "own_rollout", capture)
        result = batch_objective(found, documents, physical, relations, options(1.), step=3, seed=19, pad_id=0)
        parameters = (relations, found.denoiser.head_norm.weight, found.count.count_readout_output.weight,
                      found.keep.decision_output.weight, found.revision.output.weight)
        return result, snapshot, generated, torch.autograd.grad(result.loss, parameters)

    monkeypatch.setattr(objective, "draw_corruption", draw)
    monkeypatch.setattr(objective.ReverseProcess, "prepare_call", prepare)
    monkeypatch.setattr(objective, "_select_action_probe", lambda *args: None)
    monkeypatch.setattr(objective, "_own_call_candidates", lambda key, cap: {0: [1], 1: [3], 2: [3, 1]}[key])
    actual, states, draws, gradients = run(objective.own_rollout)
    expected, reference_states, reference_draws, reference_gradients = run(dense)
    assert actual.metrics["exposure_calls"] == expected.metrics["exposure_calls"] == [0, 1, 1, 3]
    assert actual.metrics["rollout_calls"] == [0, 2, 1, 3]
    assert all(value > 0 for value in actual.terms.content[1:])
    torch.testing.assert_close(actual.terms.content, expected.terms.content, rtol=1e-8, atol=1e-10)
    assert draws == reference_draws
    for left, right in zip(states, reference_states, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=1e-8, atol=1e-10)
    for left, right in zip(gradients, reference_gradients, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-8, atol=1e-10)


def test_an_unlabelled_fact_of_a_partly_labelled_document_adds_no_loss_and_no_slot_target():
    found = model().eval()
    relations = torch.randn(3, 4)
    physical = Microbatch(((0,),), 8, 3, False)
    one = batch_objective(found, [document("abcdef", complete=False)], physical, relations, options(), step=5, seed=19, pad_id=0)
    assert one.metrics["placed_facts"] == [1] and one.metrics["empty_targets"] == [0]
    assert 1 <= one.metrics["target_fields"][0] <= 5
    assert one.metrics["count_targets"] == [None] and float(one.terms.count) == 0
    # The same text labelled completely: its other slots are told EMPTY and the count is supervised.
    complete = batch_objective(found, [document("abcdef")], physical, relations, options(), step=5, seed=19, pad_id=0)
    assert complete.metrics["empty_targets"][0] == complete.metrics["slots"][0] - complete.metrics["placed_facts"][0]
    assert complete.metrics["count_targets"][0] is not None
    # A document that labels nothing has no content, role or count loss at all.
    empty = batch_objective(found, [document("abcdef", complete=False, facts=())], physical, relations, options(),
                            step=5, seed=19, pad_id=0)
    for name in ("content", "forward_hidden", "forward_extra", "count", "role_argument"):
        assert float(getattr(empty.terms, name)) == 0
    assert empty.flows() is None


@pytest.mark.parametrize("own, fact_count", [(False, 2), (True, 2), (False, 4)])
def test_complete_inventory_adds_only_scoring_slots_and_trains_their_fact_targets(monkeypatch, own, fact_count):
    from dre.train import objective

    found = model().eval()
    gold = ((0, 1, 1), (1, 2, 2), (1, 0, 1), (2, 0, 2))[:fact_count]
    document_with_inventory = document("abcdef", facts=gold)
    survivors = () if own else (Survivor(0, 0, (True, True, False, True, False)),)
    draw = CorruptionDraw(5, None if own else .25, True, own, (1.,) * fact_count, survivors, False)
    monkeypatch.setattr(objective, "draw_corruption", lambda *args, **kwargs: draw)
    apply_openings = objective.ReverseProcess.apply_openings

    def retain_slots(process, prepared, **kwargs):
        births = [replace(birth, newborn_count=0) for birth in prepared.births]
        apply_openings(process, replace(prepared, births=births), **kwargs)

    monkeypatch.setattr(objective.ReverseProcess, "apply_openings", retain_slots)
    denoise = found.denoise
    section = None
    denoised = []
    attached = []

    @contextmanager
    def profile(name):
        nonlocal section
        previous, section = section, name
        try:
            yield
        finally:
            section = previous

    def capture_frame(*args):
        denoised.append(section)
        frame = denoise(*args)
        if section == "denoiser_content":
            attached.append(frame.heads.relation_log_potential)
        return frame

    monkeypatch.setattr(found, "denoise", capture_frame)
    result = batch_objective(found, [document_with_inventory], Microbatch(((0,),), 8, 3, False),
                             torch.randn(3, 4), options(float(own)), step=5, seed=19, pad_id=0, profile=profile)
    measured = result.metrics
    opened, placed = len(survivors), min(fact_count, 3)
    assert measured["pre_opening_slots"] == measured["post_opening_slots"] == [opened]
    assert measured["openings"] == [0] and measured["scoring_slots_added"] == [placed - opened]
    assert measured["slots"] == measured["placed_facts"] == [placed]
    assert measured["facts_beyond_slot_capacity"] == [fact_count - placed]
    assert measured["unplaced_facts_within_capacity"] == [0] and measured["empty_targets"] == [0]
    assert measured["forward_hidden_fields"] == (0 if own else 2)
    assert "soft_feedback" not in denoised and denoised.count("denoiser_content") == 1
    assert len(attached) == 1
    gradient, = torch.autograd.grad(result.terms.content.sum(), attached[0])
    assert torch.isfinite(gradient[:, opened:placed]).all()
    assert (gradient[:, opened:placed].abs().sum(dim=-1) > 0).all()


def test_gold_log_probability_is_the_facts_alias_union_at_the_slot_training_places_it_on():
    found = model().eval()
    own = document("abcdef", facts=((0, 1, 1), (1, 2, 2)))
    encoded, *_ = encode_microbatch(found, [own], Microbatch(((0,),), 8, 3, False), torch.randn(3, 4), 0,
                                    lambda name: nullcontext())
    slots = SlotLayout.from_rows([[(0, 0), (0, 1), (0, 2)]], encoded.layout)
    values = torch.full((1, 3, 5), -1)
    values[0, 1, 0] = 2  # slot 1 shows the second fact's relation
    with torch.no_grad():
        frame = found.denoise(encoded, FieldState(values, torch.zeros_like(values, dtype=torch.bool)), slots,
                              torch.ones(1, 3, 3, dtype=torch.bool))
    first, = gold_log_probabilities(frame, [own])
    assert [(target["fact"], target["fixed_slot"], target["rematched_slot"]) for target in first] == [
        ((0, 1, 1), 0, 0), ((1, 2, 2), 1, 1)]
    assert all(target["fixed_log_p"] == target["rematched_log_p"] for target in first)
    facts = gold_facts(own, encoded.support, 0)
    assert [len(fact.subjects) for fact in facts] == [2, 4]  # every exact token and byte alias
    condition = [ChainEvidence.hidden(3)]
    for index, fact in enumerate(first):
        placement = [None] * 3
        placement[fact["fixed_slot"]] = index
        target, _, _ = content_target(condition[0], placement, facts, [], False, 0)
        expected = -frame.circuit.event_nll([target], condition)[0]
        assert fact["fixed_log_p"] == pytest.approx(expected.item(), abs=1e-4, rel=1e-4)
    # A later frame scores the fixed slots of the first frame beside its own placement.
    later, = gold_log_probabilities(frame, [own], anchors=[[dict(first[0], fixed_slot=2), first[1]]])
    assert [(target["fixed_slot"], target["rematched_slot"]) for target in later] == [(2, 0), (1, 1)]
    assert [target["rematched_log_p"] for target in later] == [target["fixed_log_p"] for target in first]
    assert later[1]["fixed_log_p"] == first[1]["fixed_log_p"] and later[0]["fixed_log_p"] != first[0]["fixed_log_p"]
    # A fixed slot the frame does not have gives no number.
    unseen, = gold_log_probabilities(frame, [own], anchors=[[dict(first[0], fixed_slot=5)]])
    assert unseen[0]["fixed_log_p"] is None and unseen[0]["rematched_slot"] == 0
    # A fact without an anchor slot stays out of the later placement and scores.
    grown, = gold_log_probabilities(frame, [own], anchors=[[dict(first[1], fixed_slot=2)]])
    assert grown == [dict(first[1], fixed_slot=2, fixed_log_p=grown[0]["fixed_log_p"])]


def test_nonanchor_fact_cannot_take_the_slot_of_a_gold_likelihood_target():
    found = model().eval()
    own = document("abcdef", facts=((0, 1, 1), (1, 2, 2)))
    encoded, *_ = encode_microbatch(found, [own], Microbatch(((0,),), 8, 1, False), torch.randn(3, 4), 0,
                                    lambda name: nullcontext())
    slots = SlotLayout.from_rows([[(0, 0)]], encoded.layout)

    def frame(relation, supplied=False):
        values = torch.tensor([[[relation, -1, -1, -1, -1]]])
        exact = torch.tensor([[[supplied, False, False, False, False]]])
        with torch.no_grad():
            return found.denoise(encoded, FieldState(values, exact), slots, torch.ones(1, 1, 1, dtype=torch.bool))

    anchor, = gold_log_probabilities(frame(2), [own])
    assert [(target["fact"], target["fixed_slot"]) for target in anchor] == [((1, 2, 2), 0)]
    (later,), = gold_log_probabilities(frame(1), [own], anchors=[anchor])
    assert (later["fact"], later["fixed_slot"], later["rematched_slot"]) == ((1, 2, 2), 0, 0)
    assert math.isfinite(later["fixed_log_p"]) and later["rematched_log_p"] == later["fixed_log_p"]
    (impossible,), = gold_log_probabilities(frame(1, supplied=True), [own], anchors=[anchor])
    assert impossible["fixed_log_p"] == -math.inf
    assert impossible["rematched_slot"] is None and impossible["rematched_log_p"] is None


def trainer(found, own, step=12):
    return Trainer(found, Tokenizer(), options(own), PackingLimits(8, 4, 16, 8, 4, 16), 30, step, 19, profile=False)


@pytest.mark.parametrize("own", [0.0, 1.0])
def test_one_update_steps_every_group_from_both_kinds_of_row_and_keeps_no_gradient(own):
    found = model()
    documents = [document("abcdef", facts=((0, 1, 1), (1, 2, 2))), document("ghij", complete=False)]
    before = {name: parameter.detach().clone() for name, parameter in found.named_parameters()}
    own_trainer = trainer(found, own)
    result = own_trainer.update(documents)
    assert result["documents"] == 2 and sum(len(batch["order"]) for batch in result["microbatches"]) == 2
    assert all(batch["own"] == [bool(own)] * len(batch["own"]) for batch in result["microbatches"])
    assert math.isfinite(result["objective"]) and result["gradient_norm"] > 0 and own_trainer.step == 13
    changed = {name for name, parameter in found.named_parameters() if not torch.equal(parameter, before[name])}
    assert all(torch.isfinite(parameter).all() for parameter in found.parameters())
    exponents = found.same_entity_linker.block_exponent
    assert ((exponents >= 0) & (exponents <= 1)).all()
    # The encoder, the definitions, the head, the scores and the linker all moved; the circuit's
    # intrinsic weights wait for the accumulation threshold.
    for name in ("encoder.embedding.table.weight", "relation_definitions.projection.weight",
                 "relation.projection.weight", "pointer.none", "chain_circuit.relation_projection.weight",
                 "same_entity_linker.mlp.first.weight", "count.count_readout_first.weight"):
        assert name in changed, name
    assert ("keep.decision_first.weight" in changed) == bool(own)
    assert "chain_circuit.initial" not in changed and "chain_circuit.transition" not in changed
    assert result["circuit_accumulation"]["step_taken"] is False
    assert own_trainer.circuit.pending.documents == result["circuit_accumulation"]["documents"] > 0
    assert all(parameter.grad is None for parameter in found.parameters())


@pytest.mark.parametrize("with_linker", [False, True])
def test_unlabelled_content_does_not_move_parameters_or_adam_moments(monkeypatch, with_linker):
    from dre.extract.reverse import ReverseProcess

    found = model()
    training = trainer(found, own=1.)
    labelled = document("abcdef", facts=((0, 1, 1), (1, 2, 2)))
    training.update([labelled])
    assert found.keep.initial in training.neural.state
    assert found.count.document_memory.initial_state in training.neural.state
    before = {name: parameter.detach().clone() for name, parameter in found.named_parameters()}
    adam = {parameter: {key: value.clone() for key, value in state.items()}
            for parameter, state in training.neural.state.items()}
    pending = training.circuit.pending

    # A partial inventory can open a slot without providing any target for it.
    # Keep one or two real entity mentions to separate unknown facts from known linker labels.
    prepare = ReverseProcess.prepare_call

    def open_one(self):
        pre = prepare(self)
        return replace(pre, births=[replace(pre.births[0], newborn_count=1)])

    monkeypatch.setattr(ReverseProcess, "prepare_call", open_one)
    steps = []
    training.neural.register_step_pre_hook(lambda *_: steps.append(True))
    training.options["exposure_own_probability"] = 0.
    unknown = document("abcd" if with_linker else "ab", complete=False, facts=())
    result = training.update([unknown])
    batch, = result["microbatches"]
    assert batch["slots"] == [1] and batch["count_targets"] == [None] and batch["target_variables"] == [0]
    assert batch["keep_labelled"] == batch["revision_labelled"] == 0
    assert training.circuit.pending is pending and result["circuit_accumulation"] is None
    for name, parameter in found.named_parameters():
        if with_linker and name.startswith("same_entity_linker."):
            continue
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0, msg=name)
        if parameter in adam:
            for key, expected in adam[parameter].items():
                torch.testing.assert_close(training.neural.state[parameter][key], expected, rtol=0, atol=0,
                                           msg=f"{name}.{key}")
        else:
            assert parameter not in training.neural.state, name
    assert steps == ([True] if with_linker else [])
    assert (result["loss"] > 0) == with_linker
    if with_linker:
        assert not torch.equal(found.same_entity_linker.mlp.first.weight, before["same_entity_linker.mlp.first.weight"])


def test_refinement_summary_excludes_forward_rows_and_unobserved_stop_decisions():
    from dre.train.update import refinement_metrics

    def batch(reward, stopped, call):
        return dict(own=[False, True, True], rollout_calls=[0, 0, call - 1],
                    first_stop_decisions=1, first_stops=int(stopped and call == 2),
                    action_probe=dict(advantage=reward, stopped=stopped, call=call, next_stop=None))

    stats = refinement_metrics([batch(.25, True, 2), batch(-.5, True, 3), batch(0., False, 2)])
    assert stats["own_documents"] == 6 and stats["ordinary_calls"] == 4
    assert stats["first_stop_rate"] == pytest.approx(1/3)
    assert stats["positive"] == stats["negative"] == stats["tied"] == 1
    assert stats["first_stops_compared"] == stats["first_stops_with_gain"] == 1
    assert stats["mean_f1_gain_after_first_stop"] == .25
    pair = batch(.25, True, 2)
    pair["action_probe"]["next_stop"] = dict(advantage=-.5)
    stats = refinement_metrics([pair])
    assert stats["diminishing_returns"] == 1 and stats["mean_change_in_f1_gain"] == -.75
    assert stats["comparisons"] == 2 and stats["next_stop_losses"] == 1
    assert stats["first_stops_compared"] == 1 and stats["mean_f1_gain"] == -.125


def test_no_count_clock_or_action_labels_leave_their_adam_state_unchanged(monkeypatch):
    from dre.train import objective

    found = model()
    training = trainer(found, own=1.)
    # Give the action head an eligible comparison after the first opening.
    monkeypatch.setattr(objective, "_own_call_candidates", lambda key, cap: [1] if cap > 1 else [])
    monkeypatch.setattr(objective, "_select_action_probe",
                        lambda docs, order, draws, options, step, seed:
                        objective.ActionProbe(0, Random(11)) if options["max_calls"] > 2 else None)
    documents = [document("abcdef", facts=((0, 1, 1), (1, 2, 2)))]
    first, = training.update(documents)["microbatches"]
    assert first["action_labelled"] == 1
    probe = first["action_probe"]
    labels = [probe] if probe["next_stop"] is None else [probe, probe["next_stop"]]
    errors = [(label["predicted_advantage"] - label["advantage"]) ** 2 for label in labels]
    assert first["action_loss"] == pytest.approx(sum(errors) / len(errors))
    parameters = [found.level_clock.readout.output.weight, found.actions.readout.output.weight,
                  found.count.count_readout_output.weight, found.count.document_memory.initial_state]
    before = [(parameter.detach().clone(), training.neural.state[parameter]["step"].clone())
              for parameter in parameters]
    training.options["max_calls"] = 1  # Cannot compare "finish now" to "one more call, then finish".
    training.options["max_slots"] = 1  # Two gold facts cannot fit in the count's remaining support.
    result = training.update(documents)
    batch, = result["microbatches"]
    assert batch["count_targets"] == [None] and batch["missing_beyond_capacity"] == [True]
    assert batch["clock_labelled"] == batch["action_labelled"] == 0
    assert result["refinement"]["mean_f1_gain"] is None
    assert result["refinement"]["first_stop_rate"] is None
    assert result["loss"] > 0 and result["gradient_norm"] > 0
    for parameter, (weight, step) in zip(parameters, before, strict=True):
        torch.testing.assert_close(parameter, weight, rtol=0, atol=0)
        torch.testing.assert_close(training.neural.state[parameter]["step"], step, rtol=0, atol=0)


def test_a_saved_snapshot_restores_the_model_both_optimisers_and_the_step():
    documents = [document("abcdef", facts=((0, 1, 1), (1, 2, 2)))]
    first = trainer(model(), 0.0)
    first.update(documents)
    saved = io.BytesIO()
    torch.save(first.snapshot({"loader": "state"}), saved)
    expected = first.update(documents)
    second = trainer(model(), 0.0)
    saved.seek(0)
    assert second.restore(torch.load(saved, weights_only=False)) == {"loader": "state"}
    assert second.step == 13 and second.circuit.pending.documents == 1
    actual = second.update(documents)
    assert actual["objective"] == pytest.approx(expected["objective"], rel=1e-6)
    assert actual["learning_rates"] == expected["learning_rates"] and second.step == first.step == 14
    for (name, left), (_, right) in zip(first.model.named_parameters(), second.model.named_parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-5, msg=name)


def test_parameter_groups_follow_the_rust_rules():
    found = model()
    kinds = parameter_kinds(found)
    expected = {
        "chain_circuit.initial": "intrinsic", "chain_circuit.transition": "intrinsic",
        "denoiser.field_query.soft_mask_relation.0": "soft_mask", "denoiser.field_query.soft_mask_endpoint.2": "soft_mask",
        "denoiser.soft_evidence": "soft_mask", "gates.initial.weight": "gate", "gates.transition.bias": "gate",
        "chain_circuit.transition_gate_delta.weight": "gate", "keep.initial": "keep",
        "actions.readout.recurrent.weight_ih": "auxiliary", "actions.readout.recurrent.bias_hh": "auxiliary",
        "level_clock.readout.first.weight": "auxiliary", "revision.first.weight": "auxiliary",
        "count.document_memory.recurrent.bias_ih": "auxiliary",
        "count.count_prior_length": "auxiliary", "same_entity_linker.mlp.first.weight": "auxiliary",
        "encoder.embedding.table.weight": "no_decay", "relation_definitions.norm_gain": "no_decay",
        "span_band.tail": "no_decay", "mention_head.prior_strengths": "no_decay", "denoiser.head_norm.weight": "no_decay",
        "pointer.hidden_start_byte_scale": "no_decay", "relation.projection.bias": "no_decay",
        "mention_head.first_norm.weight": "no_decay", "mention_head.first_norm.bias": "network",
        "relation.projection.weight": "network", "chain_circuit.relation_projection.weight": "network",
        "encoder.embedding.projection.weight": "network",
        "encoder.backbone.blocks.0.mixer.group_projection.weight": "network",
        "encoder.backbone.blocks.0.mixer.group_read_bias": "no_decay",
        "encoder.backbone.blocks.0.mixer.group_write_bias": "no_decay",
        "encoder.backbone.blocks.0.mixer.group_read_scale": "no_decay",
        "encoder.backbone.blocks.0.mixer.group_write_scale": "no_decay",
    }
    assert {name: kinds[name] for name in expected} == expected
    # A recurrent cell's biases are biases: no weight decay, wherever such a cell is in the network group.
    assert _parameter_kind("encoder.memory.bias_ih", set(), set()) == "no_decay"
    assert _parameter_kind("encoder.memory.bias_hh", set(), set()) == "no_decay"
    assert _parameter_kind("encoder.memory.weight_ih", set(), set()) == "network"
    schedule = Schedule(optimizer_settings(), 30, "Joint")
    optimizer = neural_optimizer(found, schedule)
    groups = {group["kind"]: group for group in optimizer.param_groups}
    assert "intrinsic" not in groups
    assert {kind: (group["weight_decay"], group["clipped"]) for kind, group in groups.items()} == {
        "network": (0.05, True), "no_decay": (0.0, True), "soft_mask": (0.0, False), "gate": (0.0, False),
        "keep": (0.0, False), "auxiliary": (0.0, False)}
    assert sum(len(group["params"]) for group in groups.values()) == len(kinds) - 2
    set_learning_rates(optimizer, schedule, 10)  # the first of two warm-up steps
    assert {kind: group["lr"] for kind, group in groups.items()} == pytest.approx(
        {"network": 0.0005, "no_decay": 0.0005, "auxiliary": 0.0005, "soft_mask": 0.005, "gate": 0.0005,
         "keep": 0.0005})
    set_learning_rates(optimizer, schedule, 20)
    assert groups["soft_mask"]["lr"] == 0.01 and groups["gate"]["lr"] == groups["keep"]["lr"] == 0.001
    assert groups["auxiliary"]["lr"] == pytest.approx(schedule.network_rate(20))
    assert groups["network"]["lr"] == pytest.approx(schedule.network_rate(20)) and groups["network"]["lr"] < 0.001


def test_schedule_warm_up_cosine_and_continuation():
    schedule = Schedule(optimizer_settings(), 30, "Joint")
    assert schedule.network_rate(10) == 0.0005 and schedule.network_rate(11) == 0.001 and schedule.network_rate(12) == 0.001
    assert schedule.network_rate(21) == pytest.approx(0.001 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 9 / 18))))
    assert schedule.network_rate(30) == pytest.approx(0.0001) and schedule.network_rate(99) == pytest.approx(0.0001)
    assert schedule.constant_rate(0.01, 10) == 0.005 and schedule.constant_rate(0.01, 12) == 0.01
    # Flat for the first tenth (2 of 20 steps), then cosine from 0.2 to 0.1 (S2 Table 5, joint phase).
    assert schedule.circuit_step(11) == 0.2 and schedule.circuit_step(30) == pytest.approx(0.1)
    assert schedule.circuit_step(21) == pytest.approx(0.1 + 0.1 * 0.5 * (1 + math.cos(math.pi * 9 / 18)))
    # A continuation stretches what was left of the old curve over the new end.
    extended = Schedule({**optimizer_settings(), "schedule_continuation": [20, 30]}, 50, "Joint")
    assert extended.network_rate(20) == pytest.approx(schedule.network_rate(20))
    assert extended.network_rate(35) == pytest.approx(schedule.network_rate(25))
    assert extended.network_rate(50) == pytest.approx(schedule.network_rate(30))
    assert schedule_end(optimizer_settings(), 30, {"train_indefinitely": False, "steps": 100}) == 30
    assert schedule_end(optimizer_settings(), 12, {"train_indefinitely": True, "steps": 100}) == 110


def test_intrinsic_update_is_equation_27_and_keeps_rows_without_flow_or_reach():
    weights = torch.tensor([[0.2, 0.8], [0.4, 0.6], [0.5, 0.5], [1.0, 0.0]], dtype=torch.double).log()
    positive = torch.tensor([[0.8, 0.2], [1.0, 0.0], [0.0, 0.0], [0.3, 0.3]], dtype=torch.double)
    negative = torch.tensor([[0.3, 0.7], [0.0, 1.0], [0.0, 0.0], [0.1, 0.5]], dtype=torch.double)
    reach = torch.tensor([[0.5], [0.0], [0.7], [0.9]], dtype=torch.double)
    actual = update_rows(weights, positive, negative, reach, 0.2)
    omega = weights[0].exp()
    proposal = omega * (omega * 0.5 + 0.2 * positive[0]) / (omega * 0.5 + 0.2 * negative[0])
    torch.testing.assert_close(actual[0].exp(), proposal / proposal.sum())
    assert torch.equal(actual[1], weights[1])  # no reach
    assert torch.equal(actual[2], weights[2])  # no flow
    assert actual[3, 1] == -torch.inf and actual[3, 0] == 0  # an absent child stays absent
    assert torch.equal(update_rows(weights, positive, negative, reach, 0.0), weights)
    # A child driven towards zero keeps the smallest positive 32-bit weight.
    floored = update_rows(torch.tensor([[1e-30, 1.0]], dtype=torch.double).log(), torch.tensor([[0.0, 1.0]], dtype=torch.double),
                          torch.tensor([[1.0, 0.0]], dtype=torch.double), torch.tensor([[1e-30]], dtype=torch.double), 0.2)
    assert floored[0, 0].item() == pytest.approx(-149 * math.log(2))


def test_circuit_steps_at_the_target_threshold_on_per_document_flows_with_momentum():
    circuit = SimpleNamespace(initial=torch.full((2,), -math.log(2)), transition=torch.full((5, 2, 2), -math.log(2)))
    schedule = Schedule(optimizer_settings(), 30, "Joint")
    optimizer = CircuitOptimizer(circuit, schedule)

    def update(documents, targets):
        edges = torch.ones(5, 2, 2) * documents
        return FlowUpdate((torch.tensor([0.8, 0.2]) * documents, edges), (torch.tensor([0.3, 0.7]) * documents, edges),
                          (torch.ones(2) * documents, edges), documents, targets)

    assert optimizer.accumulate(update(1, 100), 12)["step_taken"] is False
    assert torch.equal(circuit.initial, torch.full((2,), -math.log(2)))
    restored = CircuitOptimizer(circuit, schedule)
    restored.load_state_dict(optimizer.state_dict())
    report = restored.accumulate(update(3, 12700), 12)
    assert report["step_taken"] and report["pending_targets"] == 12800 and restored.steps == 1 and restored.pending is None
    # F_B = ΣF / D; the first bias-corrected momentum is F_B itself.
    torch.testing.assert_close(restored.momentum["positive"][0] / 0.1, torch.tensor([0.8, 0.2]))
    alpha = schedule.circuit_step(12)
    proposal = 0.5 * (0.5 * 2.0 + alpha * torch.tensor([0.8, 0.2])) / (0.5 * 2.0 + alpha * torch.tensor([0.3, 0.7]))
    torch.testing.assert_close(circuit.initial.exp(), proposal / proposal.sum())
    # Equal positive and negative edge flows leave the transitions as they were.
    torch.testing.assert_close(circuit.transition, torch.full((5, 2, 2), -math.log(2)))
    # The second step folds with momentum 0.9 and corrects by 1 − 0.9².
    restored.accumulate(update(2, 12800), 13)
    torch.testing.assert_close(restored.momentum["positive"][0] / (1 - 0.81), torch.tensor([0.8, 0.2]))
    with pytest.raises(FloatingPointError):
        restored.accumulate(FlowUpdate((torch.tensor([-1.0, 0.0]), torch.zeros(5, 2, 2)), (torch.zeros(2), torch.zeros(5, 2, 2)),
                                       (torch.zeros(2), torch.zeros(5, 2, 2)), 1, 1), 14)


REFERENCE = Path(os.environ.get("DRE_REFERENCE", str(Path.home() / "dre-scratch/reference/12400")))
RUN = Path(os.environ.get("DRE_RUN", str(Path.home() / "dre-scratch/experiments/slot-born-v28-h172")))

_RUST_GROUPS = (
    ("intrinsic", r"^denoiser\.chain_circuit\.(initial|transition)$"),
    ("soft_mask", r"^denoiser\.(soft_mask_relation\.[0-2]|soft_mask_endpoint\.[0-2]|soft_evidence)$"),
    ("gate", r"^denoiser\.(gate_head\.|chain_circuit\.transition_gate_delta\.(weight|bias)$)"),
    ("keep", r"^denoiser\.keep_network\."),
    ("auxiliary", r"^(denoiser\.count_|same_entity_linker\.)"),
    ("no_decay", r"(\.(gamma|bias)$|_(bias|scale|scales|offsets|gate|sink|prior_strength)$|\.cache\.(gate|sink)$"
                 r"|\.embedding\.table\.weight$|^denoiser\.span_pair_[^.]+$)"),
)


@pytest.mark.skipif(not (REFERENCE / "weights.safetensors").exists(), reason="snapshot 12400 is on the remote machine")
def test_retained_parameters_keep_the_rust_optimizer_group_sizes():
    from safetensors import safe_open
    config = json.loads((REFERENCE / "config.json").read_text())
    retired = retired_rust_encoder_tensors(config) | {"denoiser.relay_readout.weight", "denoiser.relay_readout.bias"}
    retired.update({"denoiser.keep_network.reopen_output.weight", "denoiser.keep_network.reopen_output.bias"})
    retired.update(retired_rust_count_tensors())
    # The field query's three layers are replaced by wider ones that embed them exactly; its own tests check that load.
    field_layers = ("denoiser.field_query_in.", "denoiser.field_query_mid.", "denoiser.field_query_out.")
    rust = {}
    with safe_open(str(REFERENCE / "weights.safetensors"), "pt") as file:
        for name in file.keys():
            if name in retired or name.startswith(("denoiser.grassmann_flow.", "denoiser.span_pair_", *field_layers)):
                continue
            kind = next((kind for kind, pattern in _RUST_GROUPS if re.search(pattern, name)), "network")
            rust[kind] = rust.get(kind, 0) + math.prod(file.get_slice(name).get_shape())
    found = RelationExtractor(config)
    initialized = {"encoder." + name for name in found.encoder.new_parameter_names()}
    initialized.update("count." + name for name in found.count.new_parameter_names())
    initialized.update("same_entity_linker." + name for name in found.same_entity_linker.new_parameter_names())
    initialized.update("denoiser.field_query." + name for name in found.denoiser.field_query.new_parameter_names())
    initialized.update(f"denoiser.field_query.{layer}.{part}" for layer in ("first", "second", "output") for part in ("weight", "bias"))
    initialized.add("span_band.tail")
    initialized.add("keep.other_slots_query.weight")
    initialized.update(name for name, _ in found.named_parameters() if name.startswith(("level_clock.", "actions.", "revision.")))
    kinds = parameter_kinds(found)
    python = {}
    for name, parameter in found.named_parameters():
        if name in initialized:
            continue
        python[kinds[name]] = python.get(kinds[name], 0) + parameter.numel()
    # Pointer coupling (D11) gave the keep decision one unit per relation, subject pair and object pair instead of
    # five fields: the decision output loses two rows and two biases, the set check's first layer two input columns.
    width = found.keep.decision_output.weight.shape[1]
    rust["keep"] -= 2 * (width + 1) + 2 * found.keep.set_check_first.weight.shape[0]
    rust["keep"] += 2 * found.keep.widen_first[1].out_features  # one new score per role pair
    rust["keep"] += found.keep.digest_first.out_features * sum(layer.in_features for layer in found.keep.widen_first)
    assert python == rust


@pytest.mark.skipif(not (RUN / "run/metrics.jsonl").exists(), reason="the Rust run's records are on the remote machine")
def test_rates_equal_the_rust_runs_logged_rates():
    config = json.loads((REFERENCE / "config.json").read_text())["train"]
    run_options = json.loads((RUN / "options.json").read_text())
    resume = json.loads((RUN / "run/latest/resume.json").read_text())
    schedule = Schedule(config["optimizer"], schedule_end(config["optimizer"], resume["total_steps"], run_options), config["phase"])
    rows = [json.loads(line) for line in (RUN / "run/metrics.jsonl").read_text().splitlines()[-40:]]
    rows = [row for row in rows if row.get("kind") == "step"]
    assert rows
    for row in rows:
        step = row["step"] - 1  # the Rust trainer logs an update under the step after it
        assert schedule.network_rate(step) == pytest.approx(row["learning_rate"], rel=1e-9)
        assert schedule.constant_rate(config["optimizer"]["soft_mask_learning_rate"], step) == pytest.approx(row["soft_mask_learning_rate"], rel=1e-9)
        assert schedule.constant_rate(GATE_LEARNING_RATE, step) == pytest.approx(row["gate_learning_rate"], rel=1e-9)
        assert schedule.circuit_step(step) == pytest.approx(row["circuit_step"], rel=1e-9)
        if row["circuit_accumulation"]:
            assert row["circuit_accumulation"]["threshold"] == schedule.accumulation_targets


def test_training_call_budget_respects_smaller_canvases_and_explicit_limits():
    from dre.train.objective import training_call_limit
    assert training_call_limit({"max_calls": 320}) == 10
    assert training_call_limit({"max_calls": 3}) == 3
    assert training_call_limit({"max_calls": 320, "max_training_calls": 6}) == 6
    from dre.train.objective import training_call_floor
    assert training_call_floor({"max_calls": 320}) == 1
    assert training_call_floor({"max_calls": 320, "min_training_calls": 7}) == 7
    with pytest.raises(ValueError, match="min_training_calls"):
        Trainer(model(), Tokenizer(), {**options(), "max_training_calls": 3, "min_training_calls": 4},
                PackingLimits(8, 4, 16, 8, 4, 16), 30, 12, 19, profile=False)
