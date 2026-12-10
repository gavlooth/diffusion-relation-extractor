import json

import torch

from dre.head.denoiser import Denoiser
from dre.head.slot_mixer import SlotMixer
from dre.head.state import FieldState, SlotLayout, SourceSupport
from dre.head.text_read import TextRead
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir, weights


def test_slot_layout_masks_tokens_and_neighbors_by_document():
    layout = BatchLayout.packed([[3, 2]], 6)
    slots = SlotLayout.from_rows([[(0, 0), (0, 1), (1, 0)]], layout)
    outside = slots.token_outside(6)
    assert outside[0, 0].tolist() == [False, False, False, True, True, True]
    assert outside[0, 2].tolist() == [True, True, True, False, False, True]
    assert slots.slot_adjacency()[0].tolist() == [[False, True, False], [True, False, False], [False, False, False]]


def test_source_support_keeps_document_local_boundary_names():
    layout = BatchLayout.packed([[2, 1]], 4)
    support = SourceSupport.from_layout(layout, [[(0, 2), (2, 4), (0, 1)]], byte_classes=3)
    assert support.boundary_counts.tolist() == [5, 2]
    assert support.alias[0, 0].tolist() == [0, 1, 2]
    assert support.alias[0, 1].tolist() == [2, 3, 4]
    assert support.alias[1, 2, 0].item() == 0
    assert support.boundary_alias()[0, 2].eq(-1).all()


def test_empty_and_padding_field_inputs_are_zero():
    layout = BatchLayout.one_document_per_row([2], 3)
    slots = SlotLayout.from_rows([[(0, 0)]], layout, slots_per_row=2)
    state = FieldState(torch.tensor([[[-1] * 5, [-1] * 5]]), torch.zeros(1, 2, 5, dtype=torch.bool)).bind_layout(slots)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], byte_classes=2)
    values = torch.randn(1, 3, 4)
    offsets = torch.randn(2, 4)
    relation, token, byte, inactive, interactions = state.revealed_inputs(support, 3, 0, values, offsets)
    assert relation.count_nonzero() == token.count_nonzero() == byte.count_nonzero() == inactive.count_nonzero() == 0
    assert interactions.count_nonzero() == 0


def test_text_read_reuses_projected_bank_and_never_reads_other_documents():
    torch.manual_seed(4)
    layout = BatchLayout.packed([[2, 2]], 4)
    slots = SlotLayout.from_rows([[(0, 0), (1, 0)]], layout)
    layer = TextRead(4, 2, 2).double().eval()
    source = torch.randn(1, 4, 4, dtype=torch.double)
    query = torch.randn(1, 2, 4, dtype=torch.double)
    bank = layer.project_bank(source)
    result = layer(query, bank, slots.token_outside(4))
    changed = source.clone()
    changed[0, 2:] += 100
    changed_bank = layer.project_bank(changed)
    changed_result = layer(query, changed_bank, slots.token_outside(4))
    assert torch.allclose(result[0, 0], changed_result[0, 0], atol=1e-10)
    assert torch.allclose(result[0, 1], changed_result[0, 1], atol=1e-10)
    assert torch.allclose(result, layer(query, (bank[0], bank[1]), slots.token_outside(4)), atol=0, rtol=0)


def test_slot_mixer_has_no_cross_document_attention():
    torch.manual_seed(5)
    layout = BatchLayout.packed([[2, 2]], 4)
    slots = SlotLayout.from_rows([[(0, 0), (0, 1), (1, 0)]], layout)
    layer = SlotMixer(4, 2, 2, 4).double().eval()
    values = torch.randn(1, 3, 4, dtype=torch.double)
    result = layer(values, slots.slot_adjacency())
    changed = values.clone()
    changed[0, 2] += 100
    changed_result = layer(changed, slots.slot_adjacency())
    assert torch.allclose(result[0, :2], changed_result[0, :2], atol=1e-10)


def test_text_read_and_slot_mixer_gradients():
    read = TextRead(2, 1, 2).double()
    query = torch.randn(1, 1, 2, dtype=torch.double)
    key, value = read.project_bank(torch.randn(1, 2, 2, dtype=torch.double))
    outside = torch.tensor([[[False, False]]])
    assert_gradients(lambda q, k, v: read(q, (k, v), outside).sum(), query, key, value)
    mixer = SlotMixer(2, 1, 2, 2).double()
    state = torch.randn(1, 2, 2, dtype=torch.double)
    adjacency = torch.tensor([[[False, True], [True, False]]])
    assert_gradients(lambda x: mixer(x, adjacency).sum(), state)


def test_snapshot_weights_load_into_every_core_part_with_shapes_checked():
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = config["denoiser"]
    model = Denoiser(settings["hidden"], settings["heads"], settings["head_dim"],
                     settings["graph_hidden"], config["encoder"]["backbone"]["d_model"])
    model.load_rust(weights("denoiser."))
