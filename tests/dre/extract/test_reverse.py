"""Consumer-visible diffusion properties of the joined model and reverse process."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dre.circuit.queries import SlotQuery, condition_pass, slot_queries
from dre.circuit.evidence import Points, Values
from dre.data.documents import Document, GoldRelation
from dre.encoder.encoder import grown_config
from dre.extract.engine import Extractor, provided_pairs, source_support, trajectory_sources
from dre.extract.reverse import ReverseProcess, random_key
from dre.head.count import DocumentCountKey
from dre.head.state import FieldState, SlotLayout
from dre.layout import BatchLayout
from dre.model import RelationExtractor
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir
from dre.train.diagnostics import gold_log_probabilities


def tiny_config():
    width = 4
    return {
        'ontology': {'labels': ['EMPTY', 'related', 'other'], 'no_relation': 'EMPTY', 'relations': []},
        'encoder': {'max_tokens': 16, 'embedding': {'vocab_size': 16, 'embedding_dim': 3, 'd_model': width},
            'stream_init': {'d_model': width, 'perturbation_std': .02},
            'backbone': {'d_model': width, 'schedule': ['SwiGlu'] * 5,
                'block_configs': [{'SwiGlu': {'d_model': width, 'd_ff': 8}} for _ in range(5)],
                'ohc': {'d_model': width, 'gate_scale_init': .01, 'write_scale_init': .1,
                        'gate_norm_epsilon': 1e-6, 'norm_epsilon': 8e-6},
                'readout': {'d_model': width, 'epsilon': 1e-5, 'norm_epsilon': 8e-6},
                'relay_init': {'d_model': width, 'relay_slots': 2, 'perturbation_std': .02}}},
        'denoiser': {'hidden': width, 'heads': 1, 'head_dim': width, 'graph_hidden': 8,
                     'circuit_states': 2, 'gate_groups': 1},
        'span_prior': {'source_hidden': width, 'heads': 1, 'head_dim': width, 'feedforward_hidden': 8,
                       'scorer_width': 4, 'width_embedding': 2, 'max_width': 2},
        'local_attention_radius': 1, 'guidance': {'readout_trajectories': 2},
        'train': {'sampling_seed': 19},
        'output_schemas': [{'id': 'redocred', 'labels': ['EMPTY', 'related', 'other'],
                            'label_mapping': {'EMPTY': 'EMPTY', 'related': 'related', 'other': 'other'}}],
    }


class ByteTokenizer:
    def encode(self, text):
        return FakeTokens(text)


class FakeTokens:
    def __init__(self, text):
        self.ids = np.array([ord(char) % 12 + 1 for char in text], dtype=np.int64)
        self.raw_start = np.arange(len(text), dtype=np.int64)
        self.raw_end = self.raw_start + 1

    def __len__(self):
        return len(self.ids)


def small_process(seed=3):
    torch.manual_seed(seed)
    model = RelationExtractor(tiny_config()).eval()
    tokens = FakeTokens('abcd')
    layout, support, covers, boundaries = source_support([tokens], ['abcd'], model.device)
    with torch.no_grad():
        encoded = model.encode(torch.tensor(tokens.ids).unsqueeze(0), layout, support, torch.randn(3, 4))
    process = ReverseProcess(model, encoded, [DocumentCountKey.from_document('redocred', 'en', 4)],
                             [seed], [[0, 1, 2]], 2, 1, covers, boundaries)
    return model, process


def test_last_draw_never_changes_a_held_or_supplied_field_and_completes_hidden_fields():
    model, process = small_process()
    process.slots = SlotLayout.from_rows([[(0, 0), (0, 1)]], process.encoded.layout)
    values = torch.tensor([[[1, 0, -1, -1, -1], [1, -1, -1, -1, -1]]])
    supplied = torch.zeros_like(values, dtype=torch.bool)
    supplied[0, 0, 1] = True
    process.state = FieldState(values, supplied)
    before = values.clone()
    with torch.no_grad():
        prepared = process.prepare_call()
        process.accepted_revisions = [0]
        content = model.denoise(process.encoded, process.state, process.slots, process.legal)
        (result,), _ = process.refine(content, prepared, read_facts=True)
    assert torch.equal(process.state.values[before >= 0], before[before >= 0])
    assert (process.state.values >= 0).all()
    assert result.births.last
    assert result.committed == int((before < 0).sum())


@pytest.mark.parametrize("role,start", [(1, 1), (2, 3)])
@torch.no_grad()
def test_ordinary_keep_commits_a_due_role_as_one_proposal(role, start):
    model, process = small_process()
    process.max_calls = 2
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    values = torch.tensor([[[1, -1, -1, -1, -1]]])
    process.state = FieldState(values, values >= 0)
    model.trajectory_stop.readout.output.weight.zero_()
    model.trajectory_stop.readout.output.bias.fill_(-1)
    model.keep.decision_output.bias.fill_(-1)
    model.keep.decision_output.bias[role] = 1
    model.keep.set_check_output.bias.fill_(1)
    prepared = process.prepare_call()
    process.apply_openings(prepared)
    (result,), own = process.refine(process.content_frame(), prepared, read_facts=True, label_rows=(0,))
    assert not result.births.last
    assert result.drawn[0][0] == 1
    assert process.state.values[0, 0, start:start + 2].tolist() == result.drawn[0][start:start + 2]
    other = 4 - start
    assert process.state.values[0, 0, other:other + 2].tolist() == [-1, -1]

    # Check the feature law by sweeping the whole circuit under canonical
    # start and pair events, not by comparing two slot-query implementations.
    evidence = result.condition[0].copy()
    base = condition_pass(result.frame.circuit, result.condition).forward.log_evidence[0]
    points = process.encoded.boundary_points[0]
    evidence.fields[0][start] = Points(tuple(points[result.drawn[0][start]]))
    start_z = condition_pass(result.frame.circuit, result.condition, [evidence]).forward.log_evidence[0]
    evidence.fields[0][start + 1] = Points(tuple(points[result.drawn[0][start + 1]]))
    pair_z = condition_pass(result.frame.circuit, result.condition, [evidence]).forward.log_evidence[0]
    start_probability_feature = 4 * model.keep.hidden + 17 + start
    p_start, p_end_given_start = own.inputs[0, start_probability_feature:start_probability_feature + 2].tolist()
    assert p_end_given_start == pytest.approx((pair_z - start_z).exp().item())
    assert p_start * p_end_given_start == pytest.approx((pair_z - base).exp().item())


@pytest.mark.parametrize("release_pair", [False, True])
@torch.no_grad()
def test_ordinary_keep_waits_after_a_start_replacement_or_pair_release(release_pair):
    model, process = small_process()
    process.max_calls = 2
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    values = torch.tensor([[[1, 0, 1 if release_pair else -1, 2, 3]]])
    supplied = torch.zeros_like(values, dtype=torch.bool)
    process.state = FieldState(values, supplied)
    model.trajectory_stop.readout.output.weight.zero_()
    model.trajectory_stop.readout.output.bias.fill_(-1)
    model.keep.decision_output.bias.fill_(1)
    prepared = process.prepare_call()
    assert not prepared.births[0].last
    # Present the state after an accepted revision. A start replacement
    # defers its end; a released role must not recommit either endpoint.
    process._grow_decision_memory(1)
    replacement = values.clone()
    replacement[0, 0, 1:3] = torch.tensor([-1 if release_pair else 1, -1])
    process.state = FieldState(replacement, supplied)
    process.accepted_revisions = [1]
    frame = model.denoise(process.encoded, process.state, process.slots, process.legal)
    (result,), _ = process.refine(frame, prepared, read_facts=True)
    assert result.drawn[0][0] == 1
    torch.testing.assert_close(process.state.values, replacement)
    assert process.step()[0].births.last
    assert (process.state.values[0, 0, 1:3] >= 0).all()


def test_hidden_fields_read_circuit_feedback_and_source_banks_stay_unchanged():
    model, process = small_process()
    process.max_calls = 3
    frozen = [x.clone() for x in (process.encoded.h_early, process.encoded.h_final)]
    with torch.no_grad():
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(-1)
        first = process.step()[0]
        soft = process.state.soft
        assert soft is not None
        assert soft.present[process.slots.slot_valid].all()
        assert torch.allclose(soft.relation.sum(-1), torch.ones_like(soft.relation.sum(-1)))
        second = process.step()[0]
    assert second.frame.state.soft is not None
    assert (second.frame.core.soft_mask_strength > 0).any()
    for actual, expected in zip((process.encoded.h_early, process.encoded.h_final), frozen, strict=True):
        assert torch.equal(actual, expected)
    assert first.frame.encoded is second.frame.encoded


@pytest.mark.parametrize("seed", [3, 7, 9])
@torch.no_grad()
def test_fixed_transition_products_preserve_own_rollout_and_terminal_draws(monkeypatch, seed):
    from copy import deepcopy
    from dataclasses import fields
    from types import SimpleNamespace

    from dre.circuit.transfer import Transfer
    from dre.train.objective import _resized, own_rollout

    model, process = small_process(seed)
    process.max_calls = 3
    _resized(process, [2])
    process._grow_decision_memory(2)
    process.state.values[0] = torch.tensor([[1, 0, 1, 2, 3], [0, -1, -1, -1, -1]])
    process.state.supplied[0, 0, 1] = True
    model.trajectory_stop.readout.output.weight.zero_()
    model.trajectory_stop.readout.output.bias.fill_(-1)
    model.revision.output.weight.zero_()
    model.revision.output.bias.copy_(torch.tensor([-2., -1., -1., 2.]))
    reference = deepcopy(process)
    draws = [SimpleNamespace(own=True, key=seed)]
    monkeypatch.setattr("dre.train.objective._own_call_candidates", lambda key, cap: [cap - 1])
    documents = [SimpleNamespace(fully_labelled=False)]

    def raw_table(self, edge, backward):
        # The former transition path, retained only as an equality oracle.
        if backward:
            return self.weights[edge].reshape(self.states, self.groups, self.width).permute(1, 2, 0)
        return self.weights[edge].reshape(self.groups, self.width, self.states)

    with monkeypatch.context() as original:
        original.setattr(Transfer, "_table", raw_table)
        own_rollout(reference, draws, documents, [[]])
        expected = reference.step()[0]
    instances = []
    initialize = Transfer.__init__

    def remember(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(Transfer, "__init__", remember)
    own_rollout(process, draws, documents, [[]])
    actual = process.step()[0]
    assert len(instances) == 1
    assert process.calls == reference.calls == [3]
    assert actual.drawn == expected.drawn
    assert actual.scores == expected.scores
    assert actual.accepted_revisions == expected.accepted_revisions
    for name in ("keep_memory", "keep_decisions", "retry_values", "retry_fields", "retry_accepted", "document_memory"):
        torch.testing.assert_close(getattr(process, name), getattr(reference, name), atol=0, rtol=0)
    torch.testing.assert_close(process.state.values, reference.state.values, atol=0, rtol=0)
    for item in fields(process.state.soft):
        torch.testing.assert_close(getattr(process.state.soft, item.name),
                                   getattr(reference.state.soft, item.name), atol=0, rtol=0)


@torch.no_grad()
def test_training_refinement_omits_fact_scores_without_changing_the_reverse_call(monkeypatch):
    from copy import deepcopy
    from dataclasses import fields

    from dre.extract import reverse
    from dre.train.objective import _resized

    model, process = small_process(7)
    process.max_calls = 2
    _resized(process, [2])
    model.trajectory_stop.readout.output.weight.zero_()
    model.trajectory_stop.readout.output.bias.fill_(-1)
    process.state.values[0] = torch.tensor([[1, 0, 1, 2, 3], [1, -1, -1, 2, 3]])
    process.state.supplied[0] = process.state.values[0] >= 0
    reference = deepcopy(process)
    queried = []

    def count(pass_, queries):
        queried.extend(query.slot for row in queries for query in row)
        return slot_queries(pass_, queries)

    monkeypatch.setattr(reverse, "slot_queries", count)
    expected = reference.step()[0]
    assert 0 in queried and expected.scores[0] > 0
    original_queries = len(queried)
    queried.clear()

    prepared = process.prepare_call()
    process.apply_openings(prepared)
    results, examples = process.refine(process.content_frame(), prepared, label_rows=(0,))

    assert results is None and 0 not in queried and 0 < len(queried) < original_queries
    assert examples.slots == [(0, 1)]
    assert examples.drawn[0] == expected.drawn[1]
    assert process.previous_actions == reference.previous_actions
    assert torch.equal(process.generators[0].get_state(), reference.generators[0].get_state())
    for own, old in ((process.state.values, reference.state.values), (process.keep_memory, reference.keep_memory),
                     (process.keep_decisions, reference.keep_decisions), (process.retry_values, reference.retry_values)):
        torch.testing.assert_close(own, old, rtol=0, atol=0)
    for item in fields(process.state.soft):
        torch.testing.assert_close(getattr(process.state.soft, item.name),
                                   getattr(reference.state.soft, item.name), rtol=0, atol=0)


def test_both_feedback_calls_record_the_key_and_whether_the_start_was_sampled():
    model, process = small_process(7)
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    values = torch.tensor([[[1, 0, -1, -1, -1]]])
    supplied = torch.tensor([[[True, True, False, False, False]]])
    process.state = FieldState(values, supplied)
    with torch.no_grad():
        prepared = process.prepare_call()
        process.apply_openings(prepared)
        frame = process.content_frame()
        opening = frame.state.soft
        (result,), _ = process.refine(frame, prepared, read_facts=True)
    assert opening.end_key[0, 0, 0] == 0
    assert opening.end_key[0, 0, 1] >= 0
    assert opening.end_estimated[0, 0].tolist() == [False, True]
    assert process.state.soft.end_key[0, 0].tolist() == result.drawn[0][1::2]
    assert process.state.soft.end_estimated[0, 0].tolist() == [False, True]


def test_each_output_score_is_the_same_circuits_exact_fact_probability():
    model, process = small_process(7)
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    # Exact mentions still leave two possible positive relations, so the score is not a constant one.
    supplied = torch.tensor([[[False, True, True, True, True]]])
    process.state = FieldState(torch.tensor([[[-1, 0, 1, 2, 3]]]), supplied)
    with torch.no_grad():
        prepared = process.prepare_call()
        process.accepted_revisions = [0]
        frame = model.denoise(process.encoded, process.state, process.slots, process.legal)
        (result,), _ = process.refine(frame, prepared, read_facts=True)
        pass_ = condition_pass(frame.circuit, frame.evidence())
        target = [Values((result.drawn[0][0],)), *frame.evidence()[0].fields[0][1:]]
        query = SlotQuery(0, target, frame.evidence()[0].fields[0])
        log = slot_queries(pass_, [[query]]).log_evidence[0] - pass_.forward.log_evidence[0]
    assert result.drawn[0][0] in (1, 2)
    assert result.drawn[0][1:] == [0, 1, 2, 3]
    assert 0 < result.scores[0] < 1
    assert result.scores[0] == pytest.approx(log.exp().item())


@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf, .125, 5e-7])
def test_sampled_fact_score_rejects_bad_mass_but_allows_partition_roundoff(monkeypatch, value):
    model, process = small_process(7)
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    supplied = torch.tensor([[[False, True, True, True, True]]])
    process.state = FieldState(torch.tensor([[[-1, 0, 1, 2, 3]]]), supplied)

    def corrupted(pass_, queries):
        answer = slot_queries(pass_, queries)
        answer.log_condition = torch.zeros_like(answer.log_condition)
        answer.log_evidence = answer.log_condition + value
        return answer

    monkeypatch.setattr("dre.extract.reverse.slot_queries", corrupted)
    with torch.no_grad():
        prepared = process.prepare_call()
        process.accepted_revisions = [0]
        frame = model.denoise(process.encoded, process.state, process.slots, process.legal)
        if value == 5e-7:
            (result,), _ = process.refine(frame, prepared, read_facts=True)
            assert result.scores == [1.]
        else:
            with pytest.raises(ValueError, match="invalid canonical"):
                process.refine(frame, prepared, read_facts=True)


@pytest.mark.parametrize(("evidence", "condition"), [(torch.inf, 0), (torch.nan, 0), (.1, 0), (0, -torch.inf), (-torch.inf, 0)])
def test_gold_likelihood_distinguishes_impossible_targets_from_invalid_scores(monkeypatch, evidence, condition):
    model, process = small_process(7)
    process.slots = SlotLayout.from_rows([[(0, 0)]], process.encoded.layout)
    process.state = FieldState(torch.full((1, 1, 5), -1), torch.zeros(1, 1, 5, dtype=torch.bool))
    with torch.no_grad():
        frame = process.prepare_call().frame
    record = dict(id="gold", text="abcd", source="redocred", language="en", entities=[
        dict(id=0, mentions=[dict(start=0, end=1)]), dict(id=1, mentions=[dict(start=2, end=3)])])
    document = Document(record, FakeTokens("abcd"), [[(0, 1)], [(2, 3)]], [GoldRelation(0, 1, 1, None)], [])

    def corrupted(pass_, row, queries, laws):
        return SimpleNamespace(log_evidence=torch.full((len(queries),), float(evidence)),
                               log_condition=torch.tensor([float(condition)]))

    monkeypatch.setattr("dre.train.diagnostics.role_slot_queries", corrupted)
    if evidence == -torch.inf:
        (target,), = gold_log_probabilities(frame, [document])
        assert target == dict(fact=(0, 1, 1), fixed_slot=0, rematched_slot=0,
                              fixed_log_p=-torch.inf, rematched_log_p=-torch.inf)
    else:
        with pytest.raises(ValueError, match="invalid gold likelihood"):
            gold_log_probabilities(frame, [document])


def _readout_config():
    config = tiny_config()
    labels = ["NO_RELATION", "redocred:P27", "redocred:P17"]
    config["ontology"].update(labels=labels, no_relation=labels[0])
    config["output_schemas"][0].update(labels=labels, label_mapping={name: name for name in labels})
    config["guidance"]["constraint_specs"] = []
    return config


@torch.no_grad()
def test_proposed_draws_and_linked_answer_ignore_native_annotations():
    from dre.extract.ontology import Ontology
    from dre.extract.readout import SolverLimits, score
    from dre.extract.run import source_projector

    torch.manual_seed(111)
    config = _readout_config()
    config["guidance"]["readout_trajectories"] = 1
    ontology = Ontology(config)
    model = RelationExtractor(config).eval()
    model.count.count_prior_sources[:, 0].fill_(4.)
    model.trajectory_stop.readout.output.bias.fill_(-1.)
    model.relation.projection.weight.zero_()
    model.relation.projection.bias[0] = 100.
    relations = torch.zeros(3, 4)
    relations[2, 0] = 1.
    engine = Extractor(model, ByteTokenizer(), dict(max_slots=3, max_calls=3, seed=4), relations)
    blank = dict(id="same", text="abcd", source="redocred", language="en")

    def span(start, end):
        return dict(start=start, end=end, text=blank["text"][start:end])

    def entity(i, mention, type_):
        return dict(id=i, mentions=[span(*mention)], entity_type=type_)

    extract = lambda record: next(engine.extract_documents([record], projector=source_projector(
        model, ontology, SolverLimits(4, 16, 16), "proposed_entities")))
    unlabelled = extract(dict(blank, entities=[], relations=[]))
    emitted = unlabelled.project([t.last for t in unlabelled.trajectories]).result.output["relations"]
    fact = emitted[0]
    mentions = [tuple(fact[f"{role}_span"][key] for key in ("start_byte", "end_byte"))
                for role in ("subject", "object")]
    entities = list(dict.fromkeys(mentions))
    original = dict(blank, entities=[entity(i, mention, "person") for i, mention in enumerate(entities)],
                    relations=[dict(subject=entities.index(mentions[0]), object=entities.index(mentions[1]),
                                    label=fact["predicate_id"], evidence=[span(0, 2)], metadata=None)])
    changed = dict(blank, entities=[entity(0, (1, 2), "organization"), entity(1, (0, 4), "person")],
                   relations=[dict(subject=1, object=0, label="redocred:P27", evidence=[span(2, 4)], metadata=None)])
    first, second = extract(original), extract(changed)
    assert first.supplied_mentions is second.supplied_mentions is None
    assert any(step.drawn for t in first.trajectories for step in t.steps)
    for own, mutated in zip(first.trajectories, second.trajectories, strict=True):
        assert own.exit == mutated.exit
        assert [(step.drawn, step.scores) for step in own.steps] == [(step.drawn, step.scores) for step in mutated.steps]
    original_answer = first.project([t.last for t in first.trajectories]).result
    mutated_answer = second.project([t.last for t in second.trajectories]).result
    assert original_answer.pooled.facts and original_answer.output == mutated_answer.output
    assert score(original, original_answer.output, original_answer.slots)["tp"] == 1
    assert score(changed, mutated_answer.output, mutated_answer.slots)["tp"] == 0
    provided = list(engine.extract_documents([original, changed], mode="provided_entities"))
    assert provided[0].supplied_mentions != provided[1].supplied_mentions


def test_engine_keeps_the_intermediate_growth_free_gold_frame(monkeypatch):
    from dataclasses import replace

    torch.manual_seed(12)
    model = RelationExtractor(tiny_config()).eval()
    with torch.no_grad():
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(-1)
    engine = Extractor(model, ByteTokenizer(), dict(max_slots=3, max_calls=4, seed=4), torch.randn(3, 4))
    record = dict(id="same", text="abcd", source="redocred", language="en", entities=[
        dict(id=0, mentions=[dict(start=0, end=1)]), dict(id=1, mentions=[dict(start=1, end=3)])])
    document = Document(record, FakeTokens("abcd"), [[(0, 1)], [(1, 3)]], [GoldRelation(0, 1, 1, None)], [])
    step = ReverseProcess.step

    def quiet_from_second_call(process):
        result = step(process)
        if result[0] is not None:
            own = result[0]
            own.births = replace(own.births, newborn_count=int(own.call == 1))
        return result

    monkeypatch.setattr(ReverseProcess, "step", quiet_from_second_call)
    extraction = next(engine.extract_documents([document]))
    zero = extraction.trajectories[0]
    anchor, terminal = zero.steps[1], zero.last
    assert (anchor.call, terminal.call) == (2, 4)
    measured, = gold_log_probabilities(anchor.frame, [document], row=anchor.row)
    end, = gold_log_probabilities(terminal.frame, [document], anchors=[measured], row=terminal.row)
    (first_fact,), (last_fact,) = measured, end
    assert first_fact["fact"] == last_fact["fact"] == (0, 1, 1)
    assert first_fact["rematched_slot"] == first_fact["fixed_slot"] == last_fact["fixed_slot"] == 0
    assert math.isfinite(first_fact["fixed_log_p"]) and math.isfinite(last_fact["fixed_log_p"])


@torch.no_grad()
def test_revealed_endpoint_inputs_reuse_the_right_source_after_trajectory_duplication():
    torch.manual_seed(12)
    model = RelationExtractor(tiny_config()).double().eval()
    texts = ["abc", "def"]
    tokenized = [FakeTokens(text) for text in texts]
    layout, support, _, _ = source_support(tokenized, texts, model.device)
    encoded = model.encode(torch.tensor(np.stack([tokens.ids for tokens in tokenized])), layout, support,
                           torch.randn(3, 4, dtype=torch.double))
    values = torch.tensor([[[1, 1, 2, 0, 1]], [[2, 0, 1, 1, 2]]])

    def endpoint_inputs(source, held):
        state = FieldState(held, torch.zeros_like(held, dtype=torch.bool)).bind_layout(
            SlotLayout.from_counts([1] * source.layout.batch, source.layout))
        return state.revealed_inputs(source.support, 3, 0, source.source_values, source.offset_features,
                                     cache=source.revealed_endpoints)

    original = endpoint_inputs(encoded, values)
    assert not torch.equal(original[-1][0], original[-1][1])
    trajectories = trajectory_sources(encoded, 3)
    duplicated = endpoint_inputs(trajectories, values.repeat_interleave(3, 0))
    for found, expected in zip(duplicated, original, strict=True):
        assert torch.equal(found, expected.repeat_interleave(3, 0))


@torch.no_grad()
def test_batched_readouts_match_one_row_draws_exits_and_gold_likelihood():
    torch.manual_seed(12)
    model = RelationExtractor(tiny_config()).double().eval()
    model.trajectory_stop.readout.output.weight.zero_()
    model.trajectory_stop.readout.output.bias.fill_(-1)
    relations = torch.randn(3, 4, dtype=torch.float64)
    engine = Extractor(model, ByteTokenizer(), dict(max_slots=3, max_calls=3, seed=23, max_padded_tokens=64), relations)
    labels = [(0, 1, 2), (0, 1), (0, 2)]
    documents = []
    for row, (text, legal) in enumerate(zip(['abcd', 'bcdefg', 'cdefghijk'], labels, strict=True)):
        record = dict(id=str(row), text=text, source='redocred', language='en', entities=[
            dict(id=0, mentions=[dict(start=0, end=1)]),
            dict(id=1, mentions=[dict(start=len(text) - 1, end=len(text))])])
        documents.append(Document(record, FakeTokens(text), [[(0, 1)], [(len(text) - 1, len(text))]],
                                  [GoldRelation(0, 1, legal[1], None)], [(0, 1)]))

    together = list(engine.extract_documents(documents, labels, mode='provided_entities'))
    assert [own.record['id'] for own in together] == ['0', '1', '2']
    assert all(any(step.drawn for t in own.trajectories for step in t.steps) for own in together)
    for own, document, legal in zip(together, documents, labels, strict=True):
        record, tokens = document.record, document.tokens
        layout, support, covers, boundaries = source_support([tokens], [record['text']], model.device)
        encoded = model.encode(torch.tensor(tokens.ids).unsqueeze(0), layout, support, relations)
        pairs = provided_pairs(record, encoded.boundary_alias_host[0], boundaries[0])
        key = DocumentCountKey.from_document(record['source'], record['language'], len(record['text']))
        for index, batch in zip(range(2), own.trajectories, strict=True):
            seed = random_key(23, record['id'], record['text'], legal, index)
            single = ReverseProcess(model, encoded, [key], [seed], [legal], 3, 3, covers, boundaries, [pairs])
            expected = []
            while not single.done[0]:
                expected.append(single.step()[0])
            assert batch.exit == single.exits[0]
            assert batch.first is batch.steps[0] and batch.last is batch.steps[-1]
            for batched, step in zip(batch.steps, expected, strict=True):
                assert (batched.call, batched.drawn, batched.births.newborn_count) == \
                       (step.call, step.drawn, step.births.newborn_count)
                assert batched.scores == pytest.approx(step.scores, rel=1e-9, abs=1e-12)
            anchors_batch = anchors_single = None
            for batched, step in ((batch.first, expected[0]), (batch.last, expected[-1])):
                actual, = gold_log_probabilities(batched.frame, [document], anchors=anchors_batch,
                                                 supplied_mentions=[pairs], row=batched.row)
                reference, = gold_log_probabilities(step.frame, [document], anchors=anchors_single, supplied_mentions=[pairs])
                for found, wanted in zip(actual, reference, strict=True):
                    for field in ('fact', 'fixed_slot', 'rematched_slot'):
                        assert found[field] == wanted[field]
                    for field in ('fixed_log_p', 'rematched_log_p'):
                        if wanted[field] is None:
                            assert found[field] is None
                        else:
                            assert found[field] == pytest.approx(wanted[field], rel=1e-9, abs=1e-12)
                anchors_batch, anchors_single = [actual], [reference]


def test_deadlines_admit_only_completed_legal_readouts_without_stopping_batch_peers(monkeypatch):
    from dre.extract.ontology import Ontology
    from dre.extract.readout import SolverLimits
    from dre.extract.run import source_projector

    torch.manual_seed(12)
    config = _readout_config()
    model = RelationExtractor(config).eval()
    with torch.no_grad():
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(-1)
    engine = Extractor(model, ByteTokenizer(), dict(max_slots=3, max_calls=3, max_padded_tokens=40), torch.randn(3, 4))
    records = [dict(id=str(n), text='abcdefghijklmnop'[:n], source='redocred', language='en', entities=[])
               for n in (3, 4, 5, 2, 16)]
    now = 0
    step = ReverseProcess.step

    def clocked_step(process):
        nonlocal now
        results = step(process)
        now += 1
        return results

    make_projector = source_projector(model, Ontology(config), SolverLimits(4, 16, 16), "proposed_entities")
    finished = {}

    def projector(record, *args):
        project = make_projector(record, *args)

        def clocked_projection(steps):
            nonlocal now
            result = project(steps)
            id_ = record["id"]
            call = max(step.call for step in steps)
            finished[id_, call] = result
            if id_ == "4" or id_ == "5" and call == 2:
                now += 2
            return result

        return clocked_projection

    monkeypatch.setattr(ReverseProcess, 'step', clocked_step)
    monkeypatch.setattr('dre.extract.engine.time', SimpleNamespace(monotonic=lambda: now))
    expired, late, partial, complete, oversized = engine.extract_documents(
        records, timeouts=[0, 3, 6, None, None], projector=projector)
    assert expired.trajectories == late.trajectories == []
    assert ("3", 1) not in finished and ("4", 1) in finished
    assert [(t.exit, t.last.call) for t in partial.trajectories] == [('deadline', 1)] * 2
    assert partial.readouts["last"] is finished["5", 1] and ("5", 2) in finished
    assert partial.seconds == 3  # Timestamp of the legal answer, not the rejected draw/readout.
    assert len(complete.trajectories) == 2 and complete.boundaries[-1] == 2
    assert all(t.exit != 'deadline' and t.last.call >= 2 for t in complete.trajectories)
    assert len(oversized.trajectories) == 2 and oversized.boundaries[-1] == 16


def test_held_circuit_inputs_have_gradients_through_the_joined_model():
    # Check the joined source/definition path into one normalized event; constituent
    # parameter gradients are checked in their own modules' tests.
    model, process = small_process(4)
    model.double()
    layout, support = process.encoded.layout, process.encoded.support
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    state = FieldState(torch.full((1, 1, 5), -1, dtype=torch.long), torch.zeros(1, 1, 5, dtype=torch.bool))
    legal = torch.ones(1, 1, 3, dtype=torch.bool)
    # Encode normally so all source preparation uses the same differentiable interface.
    def score(relations):
        encoded = model.encode(torch.tensor([[1, 2, 3, 4]]), layout, support, relations)
        frame = model.denoise(encoded, state, slots, legal)
        target = frame.evidence()
        target[0].fields[0][0] = Values((1,))
        return frame.circuit.event_nll(target, frame.evidence())
    assert_gradients(score, torch.randn(3, 4, dtype=torch.float64))


def test_disabling_soft_feedback_hides_its_entropy_as_well_as_its_values():
    model, process = small_process(9)
    process.max_calls = 3
    with torch.no_grad():
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(-1)
        process.step()
        prepared = process.prepare_call()
        process.apply_openings(prepared, soft_feedback=[False], retry_rows=[False])
        assert process.state.soft is None
        content = process.content_frame()
        without = model.denoise(process.encoded, FieldState(process.state.values, process.state.supplied),
                                process.slots, process.legal)
    torch.testing.assert_close(content.hidden, without.hidden)


@pytest.mark.reference
def test_snapshot_load_retains_the_trained_blocks_and_initializes_only_the_added_parameters():
    root = reference_dir()
    config = json.loads((root / 'config.json').read_text())
    model = RelationExtractor(grown_config(config))
    from safetensors.torch import load_file
    tensors = load_file(root / 'weights.safetensors')
    report = model.load_rust(tensors)
    assert set(report.used).isdisjoint(report.ignored)
    assert set(report.used) | set(report.ignored) == set(tensors)
    assert {"denoiser.relay_readout.weight", "denoiser.relay_readout.bias"} <= set(report.ignored)
    assert not any(".ohc." in name for name in report.ignored)
    parameters = dict(model.named_parameters())
    assert set(report.filled).isdisjoint(report.initialized)
    assert set(report.filled) | set(report.initialized) == set(parameters)
    inserted = {*range(6, 13), 27, 28, 29}
    replaced = {1, 13, 19, 20, 26}
    expected = {
        f"encoder.backbone.blocks.{number - 1}.{name}"
        for number, block in enumerate(model.encoder.backbone.blocks, 1)
        for name, _ in block.named_parameters()
        if number in inserted or (number in replaced and name.startswith("operator."))
    }
    expected.update(
        f"encoder.backbone.blocks.{index}.mixer.{name}"
        for index, block in enumerate(model.encoder.backbone.blocks)
        for name in block.mixer.new_parameter_names()
    )
    expected.update(name for name in parameters if name.startswith(('level_clock.', 'trajectory_stop.', 'revision.')))
    expected.update("denoiser.field_query." + name for name in model.denoiser.field_query.new_parameter_names())
    expected.update("same_entity_linker." + name for name in model.same_entity_linker.new_parameter_names())
    expected.update("count." + name for name in model.count.new_parameter_names())
    expected.add("span_band.tail")
    assert set(report.initialized) == expected
    assert all(not parameters[name].count_nonzero() for name in expected if name.endswith(".output_gate"))
    assert "".join(kind.letter for kind in model.encoder.backbone.schedule) == "GWNKFKFGWFKFGWNKFKGGWNKFKGFGWF"


@pytest.fixture
def fresh_encoder_compilation():
    # Production width, dtype and inference mode need their own compiled Grassmann
    # graphs; do not share the limited graph cache with the small gradient tests.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.reference
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@torch.no_grad()
def test_growing_the_warm_start_preserves_both_banks_on_three_real_documents(dtype, fresh_encoder_compilation):
    from safetensors import safe_open
    from safetensors.torch import load_file

    root = reference_dir()
    config = json.loads((root / "config.json").read_text())
    recorded = root / "cases" / "encoder" / "three-documents"
    info = json.loads(recorded.with_suffix(".json").read_text())
    with safe_open(recorded.with_suffix(".safetensors"), "pt") as fixture:
        ids = fixture.get_tensor("input_ids").long()
    layout = BatchLayout.packed(info["documents_per_row"], info["tokens"])
    weights = load_file(root / "weights.safetensors")

    def banks(settings):
        model = RelationExtractor(settings).eval()
        model.load_rust(weights)
        return model.encoder.to(dtype)(ids, layout)

    old, grown = banks(config), banks(grown_config(config))
    for before, after in zip(old, grown, strict=True):
        if dtype == torch.float64:
            assert torch.equal(before, after)
        else:
            torch.testing.assert_close(before, after)
