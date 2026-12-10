"""Consumer-visible diffusion properties of the joined model and reverse process."""

import json

import numpy as np
import pytest
import torch

from dre.circuit.queries import SlotQuery, slot_queries
from dre.circuit.evidence import Values
from dre.encoder.encoder import grown_config
from dre.extract.engine import Extractor, source_support
from dre.extract.reverse import ReverseProcess
from dre.head.count import DocumentCountKey
from dre.head.state import FieldState, SlotLayout, SourceSupport
from dre.layout import BatchLayout
from dre.model import RelationExtractor
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir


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
    layout, support, covers, boundaries = source_support(tokens, 'abcd', model.device)
    with torch.no_grad():
        encoded = model.encode(torch.tensor(tokens.ids).unsqueeze(0), layout, support, torch.randn(3, 4))
    process = ReverseProcess(model, encoded, [DocumentCountKey.from_document('redocred', 'en', 4)],
                             [seed], [[0, 1, 2]], 2, 1, [covers], [boundaries])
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
        result = process.refine(content, prepared)[0]
    assert torch.equal(process.state.values[before >= 0], before[before >= 0])
    assert (process.state.values >= 0).all()
    assert result.births.last
    assert result.committed == int((before < 0).sum())


def test_hidden_fields_read_full_previous_circuit_laws_and_source_banks_stay_unchanged():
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
    from dataclasses import fields
    from types import SimpleNamespace

    from dre.circuit.transfer import Transfer
    from dre.train.labels_clock import frozen_process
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
    reference = frozen_process(process)
    draws = [SimpleNamespace(own=True, level=0.)]
    documents = [SimpleNamespace(fully_labelled=False)]

    def raw_table(self, edge, backward):
        # The former transition path, retained only as an equality oracle.
        if backward:
            return self.weights[edge].reshape(self.states, self.groups, self.width).permute(1, 2, 0)
        return self.weights[edge].reshape(self.groups, self.width, self.states)

    with monkeypatch.context() as original:
        original.setattr(Transfer, "_table", raw_table)
        own_rollout(reference, draws, documents, [[]], process.max_calls)
        reference.done = [False]
        expected = reference.step()[0]
    own_rollout(process, draws, documents, [[]], process.max_calls)
    process.done = [False]
    actual = process.step()[0]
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
        result = process.refine(frame, prepared)[0]
        pass_ = frame.field_laws()[0]
        target = [Values((result.drawn[0][0],)), *frame.evidence()[0].fields[0][1:]]
        query = SlotQuery(0, target, frame.evidence()[0].fields[0])
        log = slot_queries(pass_, 0, [query], []).log_evidence[0] - float(pass_.forward.log_evidence[0])
    assert result.drawn[0][0] in (1, 2)
    assert result.drawn[0][1:] == [0, 1, 2, 3]
    assert 0 < result.scores[0] < 1
    assert result.scores[0] == pytest.approx(torch.tensor(log).exp().item())


def test_joint_document_extraction_uses_the_same_keys_and_encodes_each_source_once():
    torch.manual_seed(8)
    model = RelationExtractor(tiny_config()).eval()
    relations = torch.randn(3, 4)
    engine = Extractor(model, ByteTokenizer(), {'max_slots': 2, 'max_calls': 2, 'seed': 23}, relations)
    documents = [dict(id=identity, text=text, source='redocred', language='en', entities=[])
                 for identity, text in [('first', 'abcd'), ('second', 'bcdef')]]
    encoded_calls = []
    hook = model.encoder.register_forward_hook(lambda *_: encoded_calls.append(1))
    try:
        together = engine.extract_documents(documents)
        assert len(encoded_calls) == 2
        alone = [engine.extract_document(record) for record in documents]
    finally:
        hook.remove()
    for batch_result, single in zip(together, alone):
        for a, b in zip(batch_result.trajectories, single.trajectories):
            assert a.first.drawn == b.first.drawn
            assert a.last.drawn == b.last.drawn
            assert a.last.scores == b.last.scores


def test_two_documents_as_rows_of_one_call_give_what_each_gives_alone_under_the_same_keys():
    torch.manual_seed(12)
    model = RelationExtractor(tiny_config()).double().eval()
    with torch.no_grad():
        # This checks ordinary draws, not a random untrained stop readout.
        model.trajectory_stop.readout.output.weight.zero_()
        model.trajectory_stop.readout.output.bias.fill_(-1)
    relations = torch.randn(3, 4, dtype=torch.float64)
    texts, seeds = ['abcd', 'bcdefg'], [31, 47]
    tokens = [FakeTokens(text) for text in texts]
    keys = [DocumentCountKey.from_document('redocred', 'en', len(text)) for text in texts]

    def run(process, rows):
        steps = [[] for _ in range(rows)]
        while not all(process.done):
            for row, step in enumerate(process.step()):
                if step is not None:
                    steps[row].append((step.call, step.drawn, step.scores, step.births.newborn_count))
        return steps

    alone = []
    with torch.no_grad():
        for own, text, key, seed in zip(tokens, texts, keys, seeds):
            layout, support, covers, boundaries = source_support(own, text, model.device)
            encoded = model.encode(torch.tensor(own.ids).unsqueeze(0), layout, support, relations)
            alone.append(run(ReverseProcess(model, encoded, [key], [seed], [[0, 1, 2]], 3, 3, [covers], [boundaries]), 1)[0])
        width = max(map(len, tokens))
        layout = BatchLayout.one_document_per_row([len(own) for own in tokens], width, model.device)
        covers = [list(zip(own.raw_start.tolist(), own.raw_end.tolist())) for own in tokens]
        support = SourceSupport.from_layout(layout, covers, 32, model.device, [[[0, 1]] * len(own) for own in tokens])
        ids = torch.zeros(2, width, dtype=torch.long)
        for row, own in enumerate(tokens):
            ids[row, :len(own)] = torch.tensor(own.ids)
        encoded = model.encode(ids, layout, support, relations)
        boundaries = [list(range(len(own) + 1)) for own in tokens]
        together = run(ReverseProcess(model, encoded, keys, seeds, [[0, 1, 2]] * 2, 3, 3, covers, boundaries), 2)
    # The comparison must cover real draws: both rows open slots, and they differ.
    assert all(any(drawn for _, drawn, _, _ in steps) for steps in together)
    assert together[0] != together[1]
    for batched, single in zip(together, alone, strict=True):
        assert [(call, drawn, births) for call, drawn, _, births in batched] == \
            [(call, drawn, births) for call, drawn, _, births in single]
        for (_, _, scores, _), (_, _, expected, _) in zip(batched, single, strict=True):
            assert scores == pytest.approx(expected, rel=1e-9, abs=1e-12)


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
        content = process.apply_openings(prepared, soft_feedback=[False], retry_rows=[False])
        assert not process.state.soft.present.any()
        assert not process.state.soft.entropy.any()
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
