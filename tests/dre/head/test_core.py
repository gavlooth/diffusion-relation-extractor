import json
import math

import pytest
import torch

from dre.head.denoiser import Denoiser
from dre.head.revealed_endpoints import RevealedEndpointCache
from dre.head.slot_mixer import SlotMixer
from dre.head.state import FieldState, SlotLayout, SoftMask, SourceSupport, soft_evidence_factors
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
    assert not torch.allclose(result[0, 1], changed_result[0, 1])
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


@pytest.mark.reference(archive=True)
def test_snapshot_weights_load_into_every_core_part_with_shapes_checked():
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = config["denoiser"]
    model = Denoiser(settings["hidden"], settings["heads"], settings["head_dim"], settings["graph_hidden"])
    model.load_rust(weights("denoiser."))


def _soft_state(layout, slots, support, values, offsets):
    b, q = slots.slot_valid.shape
    relation_log = torch.log_softmax(torch.randn(b, q, 3, dtype=values.dtype), -1)
    m = int(support.boundary_counts.max()) + 2
    canonical = torch.log_softmax(torch.randn(b, q, 4, m, dtype=values.dtype), -1)
    aliases = support.boundary_alias()
    alias_count = torch.bincount(aliases[aliases >= 0], minlength=m).clamp_min(1)
    index = aliases[0].clamp_min(0)
    alias_log = canonical[..., index] - alias_count[index].to(values.dtype).log()
    alias_log = alias_log.masked_fill(aliases[0] < 0, -torch.inf)
    return SoftMask.from_marginals(relation_log, alias_log, canonical, support, slots, offsets, values)


def test_utf8_aliases_exclude_interior_bytes_and_keep_none():
    layout = BatchLayout.one_document_per_row([2], 3)
    support = SourceSupport.from_layout(layout, [[(0, 2), (2, 3)]], byte_classes=3,
                                        valid_offsets=[[[0, 2], [0, 1]]])
    assert support.alias[0, :2].tolist() == [[0, -1, 1], [1, 2, -1]]
    assert support.boundary_alias()[0, -1].tolist() == [3, -1, -1]
    assert support.byte_outside(layout)[0].tolist() == [
        [False, True, False], [False, False, True], [True, True, True], [False, True, True]]


def test_exact_alias_moments_and_none_differ_from_inactive():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    values = torch.tensor([[[2., 3., 4., 5.], [6., 7., 8., 9.], [10., 11., 12., 13.]]])
    offsets = torch.tensor([[2., 3., 4., 5.], [5., 6., 7., 8.]])
    state = FieldState(torch.tensor([[[1, 1, 3, 4, -1]]]), torch.zeros(1, 1, 5, dtype=torch.bool)).bind_layout(slots)
    relation, token, byte, inactive, moments = state.revealed_inputs(support, 3, 0, values, offsets)
    assert relation[0, 0].tolist() == [0, 1, 0]
    assert token[0, 0, 0].tolist() == [.5, .5, 0]
    assert byte[0, 0, 0].tolist() == [.5, .5]
    assert torch.equal(moments[0, 0, 0], (values[0, 0, :2] * offsets[1, :2] + values[0, 1, :2] * offsets[0, :2]) / 2)
    assert token[0, 0, 1].tolist() == [0, 0, 1]
    assert inactive[0, 0].tolist() == [0, 0, 1, 0]
    assert moments[0, 0, 1:].count_nonzero() == 0


def test_soft_mask_none_byte_matches_revealed_none_across_t_and_t_plus_1_and_keyed_ends():
    from dre.head.field_query import FieldQuery

    dtype = torch.double
    layout = BatchLayout.one_document_per_row([2], 2)
    # Slot 0 is valid; slot 1 is padding (~valid) to verify padding-slot zeroing and T == T+1 parity.
    slots = SlotLayout.from_rows([[(0, 0)]], layout, slots_per_row=2)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], byte_classes=2)
    values = torch.tensor([[[1., 2., 3., 4.], [5., 6., 7., 8.], [9., 10., 11., 12.]]], dtype=dtype)
    offsets = torch.tensor([[10., 20., 30., 40.], [1., 2., 3., 4.]], dtype=dtype)

    # 1) 100% soft NONE vs exact revealed NONE (T+1 and T paths, positive_log=None).
    rev_state = FieldState(torch.tensor([[[1, 3, 3, 3, 3], [-1] * 5]]),
                           torch.zeros(1, 2, 5, dtype=torch.bool)).bind_layout(slots)
    _, rev_tok, rev_byte, rev_inact, rev_inter = rev_state.revealed_inputs(support, 3, 0, values, offsets)
    rel_log = torch.tensor([[[0., 1., 0.], [0., 1., 0.]]], dtype=dtype).log()
    canon_none = torch.full((1, 2, 4, 5), -torch.inf, dtype=dtype)
    canon_none[..., 3] = 0.0
    alias_t1 = torch.full((1, 2, 4, 3, 2), -torch.inf, dtype=dtype)
    alias_t1[..., 2, 0] = 0.0  # intentionally nonzero on padding slot 1 too
    alias_t = alias_t1[..., :2, :]

    soft_t1 = SoftMask.from_marginals(rel_log, alias_t1, canon_none, support, slots, offsets, values)
    soft_t = SoftMask.from_marginals(rel_log, alias_t, canon_none, support, slots, offsets, values)
    for soft in (soft_t1, soft_t):
        torch.testing.assert_close(soft.token[0, 0], rev_tok[0, 0], rtol=0, atol=0)
        torch.testing.assert_close(soft.byte[0, 0], rev_byte[0, 0], rtol=0, atol=0)
        assert soft.endpoint_interactions[0, 0].count_nonzero() == 0
        # Padding slot 1 must be exact zero on both T and T+1 paths.
        assert soft.token[0, 1].count_nonzero() == 0
        assert soft.byte[0, 1].count_nonzero() == 0
        assert soft.endpoint_interactions[0, 1].count_nonzero() == 0
        assert soft.inactive[0, 1].count_nonzero() == 0
    torch.testing.assert_close(soft_t.token, soft_t1.token, rtol=0, atol=0)
    torch.testing.assert_close(soft_t.byte, soft_t1.byte, rtol=0, atol=0)

    # FieldQuery.field_embeddings: D3 mixture equals (1 - lam) * mask + lam * (source[:, T] + offsets[0]),
    # matching revealed NONE identically at lam = 1.
    fq = FieldQuery(4).double()
    masks = torch.tensor([[.2, .3, .4, .5], [.6, .7, .8, .9], [1.1, 1.2, 1.3, 1.4], [1.5, 1.6, 1.7, 1.8]], dtype=dtype)
    fq.bind_pointer_embeddings(masks)
    rels = torch.zeros(3, 4, dtype=dtype)
    closed = torch.zeros(1, 2, dtype=torch.bool)
    _, rev_ep, _ = fq.field_embeddings(
        torch.tensor([[[0., 1., 0.], [0., 0., 0.]]], dtype=dtype), rev_tok, rev_byte, rev_inact, rev_inter,
        rels, torch.tensor([[[True] * 5, [False] * 5]]), None, values, offsets, closed,
    )
    for lam_val in (0.35, 1.0):
        fq.soft_strength = lambda e, r, p, c=None, lv=lam_val: torch.full_like(e, lv) * p
        _, soft_ep, _ = fq.field_embeddings(
            torch.zeros(1, 2, 3, dtype=dtype), torch.zeros_like(rev_tok), torch.zeros_like(rev_byte),
            torch.zeros_like(rev_inact), torch.zeros_like(rev_inter),
            rels, torch.zeros(1, 2, 5, dtype=torch.bool), soft_t1, values, offsets, closed,
        )
        for field in range(4):
            expected = (1.0 - lam_val) * masks[field] + lam_val * rev_ep[field][0, 0]
            torch.testing.assert_close(soft_ep[field][0, 0], expected, rtol=1e-12, atol=1e-12)

    # 2) Keyed-end positive_log scaling across T+1 and T paths (including positive_log = -inf and grad tensor).
    rel_pos = torch.tensor([[[0.6, 0.4, 0.0], [1.0, 0.0, 0.0]]], dtype=dtype).log()
    pos_log = torch.tensor([[math.log(0.4), -torch.inf]], dtype=dtype, requires_grad=True)
    canon_keyed = torch.full((1, 2, 4, 5), -torch.inf, dtype=dtype)
    canon_keyed[0, 0, 0::2, 0] = math.log(0.12)
    canon_keyed[0, 0, 0::2, 3] = math.log(0.28)
    canon_keyed[0, 0, 0::2, 4] = math.log(0.6)
    canon_keyed[0, 0, 1::2, 0] = math.log(0.3)
    canon_keyed[0, 0, 1::2, 3] = math.log(0.7)
    canon_keyed[0, 0, 1::2, 4] = math.log(0.6)
    canon_keyed[0, 1, :, 4] = 0.0
    alias_k_t1 = torch.full((1, 2, 4, 3, 2), -torch.inf, dtype=dtype)
    alias_k_t1[0, 0, 0::2, 0, 0] = math.log(0.12)
    alias_k_t1[0, 0, 0::2, 2, 0] = math.log(0.28)
    alias_k_t1[0, 0, 1::2, 0, 0] = math.log(0.3)
    alias_k_t1[0, 0, 1::2, 2, 0] = math.log(0.7)
    alias_k_t = alias_k_t1[..., :2, :]
    end_key = torch.tensor([[[0, 0], [-1, -1]]], dtype=torch.long)

    sk_t1 = SoftMask.from_marginals(rel_pos, alias_k_t1, canon_keyed, support, slots, offsets, values,
                                    end_key=end_key, positive_log=pos_log)
    sk_t = SoftMask.from_marginals(rel_pos, alias_k_t, canon_keyed, support, slots, offsets, values,
                                   end_key=end_key, positive_log=pos_log)
    torch.testing.assert_close(sk_t.token, sk_t1.token, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sk_t.byte, sk_t1.byte, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sk_t.endpoint_interactions, sk_t1.endpoint_interactions, rtol=1e-12, atol=1e-12)
    for sk in (sk_t1, sk_t):
        # Slot 0 (valid): starts and keyed ends both have [0.12, 0.0, 0.28], byte=[0.4, 0.0], sum+inactive=1.0.
        torch.testing.assert_close(sk.token[0, 0], torch.tensor([0.12, 0.0, 0.28], dtype=dtype).expand(4, 3))
        torch.testing.assert_close(sk.byte[0, 0], torch.tensor([0.40, 0.0], dtype=dtype).expand(4, 2))
        torch.testing.assert_close(sk.byte.sum(-1), sk.token.sum(-1), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(sk.token[0, 0].sum(-1) + sk.inactive[0, 0], torch.ones(4, dtype=dtype))
        assert torch.isfinite(sk.token).all() and torch.isfinite(sk.byte).all()

    # 3) Valid slot with positive_log = -inf (100% EMPTY): finite zero token/byte/interactions on both paths.
    slots_all = SlotLayout.from_rows([[(0, 0), (0, 1)]], layout)
    canon_empty = torch.full((1, 2, 4, 5), -torch.inf, dtype=dtype)
    canon_empty[..., 3] = 0.0  # finite conditional NONE on end before scaling by exp(-inf) = 0
    canon_empty[..., 4] = 0.0
    alias_empty_t1 = torch.full((1, 2, 4, 3, 2), -torch.inf, dtype=dtype)
    alias_empty_t1[:, :, 1::2, 2, 0] = 0.0
    pos_empty = torch.full((1, 2), -torch.inf, dtype=dtype)
    for al in (alias_empty_t1, alias_empty_t1[..., :2, :]):
        se = SoftMask.from_marginals(torch.tensor([[[1.0, 0.0, 0.0]]] * 2, dtype=dtype).transpose(0, 1).log(),
                                     al, canon_empty, support, slots_all, offsets, values,
                                     end_key=torch.full((1, 2, 2), -1, dtype=torch.long), positive_log=pos_empty)
        assert torch.isfinite(se.token).all() and torch.isfinite(se.byte).all()
        assert se.token[:, :, 1::2].count_nonzero() == 0
        assert se.byte[:, :, 1::2].count_nonzero() == 0


def test_revealed_endpoints_follow_document_ownership_in_interleaved_slots():
    layout = BatchLayout.packed([[2, 2]], 4)
    slots = SlotLayout.from_rows([[(1, 0), (0, 0), (1, 1)]], layout, slots_per_row=4)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2), (0, 2), (2, 3)]], 3)
    values = torch.arange(20, dtype=torch.double).reshape(1, 5, 4)
    offsets = torch.arange(12, dtype=torch.double).reshape(3, 4)
    fields = torch.tensor([[[1, 2, 4, 5, -1], [1, 1, 3, 4, -1], [1, 0, -1, -1, -1], [-1] * 5]])
    state = FieldState(fields, torch.zeros_like(fields, dtype=torch.bool)).bind_layout(slots)

    _, token, byte, inactive, moments = state.revealed_inputs(support, 3, 0, values, offsets)

    assert token[0, :, 0].tolist() == [[0, 0, .5, .5, 0], [.5, .5, 0, 0, 0],
                                       [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]]
    assert byte[0, :, 0].tolist() == [[.5, 0, .5], [.5, .5, 0], [1, 0, 0], [0, 0, 0]]
    assert token[0, :, 1, -1].tolist() == [1, 1, 0, 0]
    assert inactive[0, :, 2].tolist() == [1, 1, 0, 0]
    assert torch.equal(moments[0, 0, 0],
                       (values[0, 2, :2] * offsets[2, :2] + values[0, 3, :2] * offsets[0, :2]) / 2)


def test_repeated_reveals_differentiate_source_and_offsets_with_duplicate_aliases():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_counts([2], layout)
    support = SourceSupport(torch.tensor([[[0, 0], [1, 0]]]), torch.tensor([2]), torch.tensor([0]),
                            torch.tensor([0]), torch.tensor([1]), 2, 2)
    fields = torch.tensor([[[1, 0, -1, -1, -1], [1, -1, 0, -1, -1]]])
    state = FieldState(fields, torch.zeros_like(fields, dtype=torch.bool)).bind_layout(slots)
    source = torch.arange(12, dtype=torch.double).reshape(1, 3, 4)
    offsets = torch.arange(8, dtype=torch.double).reshape(2, 4)
    _, token, byte, _, moments = state.revealed_inputs(support, 3, 0, source, offsets)
    torch.testing.assert_close(token[0, 0, 0], torch.tensor([2 / 3, 1 / 3, 0], dtype=source.dtype))
    torch.testing.assert_close(byte[0, 0, 0], torch.tensor([1 / 3, 2 / 3], dtype=source.dtype))
    expected = (source[0, 0, :2] * offsets[0, :2] + source[0, :2, :2].sum(0) * offsets[1, :2]) / 3
    torch.testing.assert_close(moments[0, 0, 0], expected)
    torch.testing.assert_close(moments[0, 1, 1], expected)
    assert_gradients(lambda values, positions: state.revealed_inputs(
        support, 3, 0, values, positions)[-1].square().sum(), source, offsets)


def test_revealed_cache_checks_source_tensors_and_survives_inference_reads():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_counts([1], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    fields = torch.tensor([[[1, 1, -1, -1, -1]]])
    state = FieldState(fields, torch.zeros_like(fields, dtype=torch.bool)).bind_layout(slots)
    source = torch.arange(12, dtype=torch.double).reshape(1, 3, 4)
    offsets = torch.arange(8, dtype=torch.double).reshape(2, 4)
    cache = RevealedEndpointCache(source, offsets, support.endpoint_aliases)
    with torch.inference_mode():
        original = state.revealed_inputs(support, 3, 0, source, offsets, cache=cache)[-1]

    for values, positions in ((source + 4, offsets), (source, offsets + 3)):
        from_cache = state.revealed_inputs(support, 3, 0, values, positions, cache=cache)[-1]
        assert torch.equal(from_cache, state.revealed_inputs(support, 3, 0, values, positions)[-1])
        assert not torch.equal(from_cache, original)

    fields[..., 1] = 2
    source.requires_grad_()
    attached = state.revealed_inputs(support, 3, 0, source, offsets, cache=cache)[-1]
    fresh = state.revealed_inputs(support, 3, 0, source, offsets)[-1]
    assert torch.equal(attached, fresh)
    assert torch.equal(torch.autograd.grad(attached.sum(), source)[0], torch.autograd.grad(fresh.sum(), source)[0])


def test_soft_evidence_preserves_positive_endpoint_mass_and_counts_presence_once():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    soft = _soft_state(layout, slots, support, torch.randn(1, 3, 4), torch.randn(2, 4))
    soft.evidence_relation = torch.tensor([[[.4, .45, .15]]], dtype=torch.double).log()
    soft.relation = soft.evidence_relation.exp()
    soft.evidence_canonical = torch.tensor([[[[.2, .3, .5, 0., 0.]]]], dtype=torch.double).log().expand(1, 1, 4, 5)
    strengths = torch.full((1, 1, 5), .7, dtype=torch.double)
    relation_legal = torch.ones(1, 1, 3, dtype=torch.bool)
    endpoint_legal = torch.tensor([[[[True, True, True, True, False]]]]).expand(1, 1, 4, 5)
    relation, endpoints = soft_evidence_factors(soft, strengths, torch.ones(2, dtype=torch.double),
                                               relation_legal, endpoint_legal, torch.zeros_like(strengths), 0)
    expected_presence = .6 ** 1.7
    assert torch.allclose((soft.relation[..., 1:] * relation[..., 1:].exp()).sum(), torch.tensor(expected_presence, dtype=torch.double))
    assert torch.allclose((soft.evidence_canonical.exp() * endpoints.movedim(0, 2).exp()).sum(-1), torch.ones(1, 1, 4, dtype=torch.double))
    assert torch.isfinite(endpoints[..., :4]).all()  # A legal exact zero stays revisable.
    assert endpoints[..., 4].eq(0).all()  # Inactive never gets endpoint evidence.
    zero_r, zero_e = soft_evidence_factors(soft, strengths * 0, torch.ones(2, dtype=torch.double),
                                          relation_legal, endpoint_legal, torch.zeros_like(strengths), 0)
    assert zero_r.eq(0).all() and zero_e.eq(0).all()


def test_rare_positive_endpoint_and_relation_laws_keep_shifted_normalization():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    rare = -2. ** 27
    relation_log = torch.tensor([[[0., rare, rare]]])
    canonical = torch.tensor([[[[rare, rare, -torch.inf, -torch.inf, 0.]]]]).expand(1, 1, 4, 5)
    aliases = torch.full((1, 1, 4, 2, 2), rare)
    soft = SoftMask.from_marginals(relation_log, aliases, canonical, support, slots,
                                   torch.ones(2, 4), torch.ones(1, 3, 4))
    expected = torch.tensor([.5, .5, 0., 0., 0.]).expand_as(canonical)
    torch.testing.assert_close(soft.evidence_canonical.exp(), expected)

    # Read the relation correction in FP64 so it remains visible in the final factor.
    strength = torch.ones(1, 1, 5, dtype=torch.float64)
    relation, _ = soft_evidence_factors(soft, strength, torch.ones(2, dtype=torch.float64),
                                        torch.ones_like(relation_log, dtype=torch.bool), expected > 0,
                                        torch.zeros_like(strength), 0)
    torch.testing.assert_close(relation[..., 1:] - rare,
                               torch.full((1, 1, 2), math.log(2.), dtype=torch.float64))


def test_evidence_masks_fields_independently_and_checks_invalid_legal_laws():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    soft = _soft_state(layout, slots, support, torch.randn(1, 3, 4), torch.randn(2, 4))
    soft.present[..., 2] = False
    revealed = torch.tensor([[[False, True, False, False, False]]])
    relation_legal = torch.ones(1, 1, 3, dtype=torch.bool)
    endpoint_legal = torch.ones(1, 1, 4, 5, dtype=torch.bool)
    endpoint_legal[..., -1] = False
    soft.evidence_relation[..., 1] = torch.nan
    r, e = soft_evidence_factors(soft, torch.ones(1, 1, 5), torch.ones(2), relation_legal,
                                endpoint_legal, revealed, 0)
    assert r.isnan().all()
    assert e[:2].eq(0).all()
    relation_legal[..., 1:] = False
    r, _ = soft_evidence_factors(soft, torch.ones(1, 1, 5), torch.ones(2), relation_legal,
                                endpoint_legal, revealed, 0)
    assert r.eq(0).all()  # An EMPTY-only domain cannot receive a presence factor.


def test_evidence_strength_gradients_include_zero_visibility():
    layout = BatchLayout.one_document_per_row([2], 2)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    soft = _soft_state(layout, slots, support, torch.randn(1, 3, 4, dtype=torch.double),
                       torch.randn(2, 4, dtype=torch.double))
    legal_r = torch.ones(1, 1, 3, dtype=torch.bool)
    legal_e = torch.ones(1, 1, 4, 5, dtype=torch.bool)
    legal_e[..., -1] = False

    def factors(strength, kappa):
        relation, endpoints = soft_evidence_factors(soft, strength, kappa, legal_r, legal_e,
                                                    torch.zeros(1, 1, 5, dtype=torch.bool), 0)
        return torch.cat((relation.flatten(), endpoints.flatten()))

    assert_gradients(factors, torch.zeros(1, 1, 5, dtype=torch.double), torch.ones(2, dtype=torch.double))


def test_complete_core_call_gradients_and_padding():
    torch.manual_seed(12)
    layout = BatchLayout.one_document_per_row([2], 3)
    slots = SlotLayout.from_rows([[(0, 0), (0, 1)]], layout, slots_per_row=3)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    model = Denoiser(2, 1, 2, 2).double()
    values = torch.randn(1, 4, 2, dtype=torch.double)
    offsets = torch.randn(2, 2, dtype=torch.double)
    soft = _soft_state(layout, slots, support, values, offsets)
    state = FieldState(torch.full((1, 3, 5), -1), torch.zeros(1, 3, 5, dtype=torch.bool), soft)

    def call(early, final, source, relations, byte_offsets, masks):
        banks = model.prepare(early, final, layout)
        return model(state, slots, banks, support, relations, source, byte_offsets, masks).slot_vectors

    inputs = (torch.randn(1, 3, 2, dtype=torch.double), torch.randn(1, 3, 2, dtype=torch.double),
              values, torch.randn(3, 2, dtype=torch.double), offsets, torch.randn(4, 2, dtype=torch.double))
    assert_gradients(call, *inputs)
    result = call(*inputs)
    assert result[0, 2].eq(0).all()
    changed = list(inputs)
    changed[0] = inputs[0].clone()
    changed[0][:, 2] = torch.nan
    changed[1] = inputs[1].clone()
    changed[1][:, 2] = torch.nan
    assert torch.allclose(result, call(*changed), atol=1e-12, rtol=0)


def test_soft_feedback_at_zero_strength_reads_like_no_feedback():
    torch.manual_seed(13)
    layout = BatchLayout.one_document_per_row([2], 3)
    slots = SlotLayout.from_rows([[(0, 0), (0, 1)]], layout, slots_per_row=3)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2)]], 2)
    model = Denoiser(2, 1, 2, 2).double()
    values = torch.randn(1, 4, 2, dtype=torch.double)
    offsets = torch.randn(2, 2, dtype=torch.double)
    soft = _soft_state(layout, slots, support, values, offsets)
    assert soft.entropy[slots.slot_valid].gt(0).any()
    soft.present = torch.zeros_like(soft.present)  # no field carries a previous law: zero strength
    hidden, supplied = torch.full((1, 3, 5), -1), torch.zeros(1, 3, 5, dtype=torch.bool)
    banks = model.prepare(torch.randn(1, 3, 2, dtype=torch.double), torch.randn(1, 3, 2, dtype=torch.double), layout)
    args = (support, torch.randn(3, 2, dtype=torch.double), values, offsets, torch.randn(4, 2, dtype=torch.double))
    with_soft = model(FieldState(hidden, supplied, soft), slots, banks, *args)
    without = model(FieldState(hidden, supplied), slots, banks, *args)
    torch.testing.assert_close(with_soft.query, without.query, rtol=0, atol=0)


def test_cached_text_banks_support_empty_slots_and_later_births():
    torch.manual_seed(21)
    layout = BatchLayout.packed([[2, 1]], 3)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2), (0, 1)]], 2)
    model = Denoiser(4, 2, 2, 4)
    early, final = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    banks = model.prepare(early, final, layout)
    other_early, other_final = early.clone(), final.clone()
    other_early[:, :2].neg_()
    other_final[:, :2].neg_()
    changed = model.prepare(other_early, other_final, layout)
    for owners in ([], [(1, 0)], [(0, 0), (1, 0), (0, 1)]):
        slots = SlotLayout.from_rows([owners], layout)
        q = len(owners)
        state = FieldState(torch.full((1, q, 5), -1), torch.zeros(1, q, 5, dtype=torch.bool))
        args = (state, slots, banks, support, torch.randn(3, 4), torch.randn(1, 4, 4),
                torch.randn(2, 4), torch.randn(4, 4))
        call = model(*args)
        assert call.slot_vectors.shape == (1, q, 4)
        if q:
            fresh = model.prepare(early, final, layout)
            assert torch.equal(call.slot_vectors, model(*args[:2], fresh, *args[3:]).slot_vectors)
            other = model(*args[:2], changed, *args[3:])
            untouched = slots.slot_document == 1
            torch.testing.assert_close(other.text_read_1[untouched], call.text_read_1[untouched])
            torch.testing.assert_close(other.text_read_2[untouched], call.text_read_2[untouched])


def test_state_factors_reach_circuit_canonical_bytes_and_empty_branch():
    from dre.circuit.circuit import ChainCircuit, ChainDocument, HeadOutputs
    from dre.circuit.evidence import ChainEvidence, Point, Points, Values

    dtype = torch.double
    layout = BatchLayout.one_document_per_row([1], 1)
    slots = SlotLayout.from_rows([[(0, 0)]], layout)
    support = SourceSupport.from_layout(layout, [[(0, 1)]], 2)
    soft = _soft_state(layout, slots, support, torch.randn(1, 2, 4, dtype=dtype),
                       torch.randn(2, 4, dtype=dtype))
    soft.relation = torch.tensor([[[.5, .3, .2]]], dtype=dtype)
    soft.evidence_relation = soft.relation.log()
    soft.evidence_canonical = torch.tensor([[[[.6, .3, .1, 0.]]]], dtype=dtype).log().expand(1, 1, 4, 4)
    legal_e = torch.tensor([[[[True, True, True, False]]]]).expand(1, 1, 4, 4)
    r, e = soft_evidence_factors(soft, torch.full((1, 1, 5), .7, dtype=dtype),
                                torch.ones(2, dtype=dtype), torch.ones(1, 1, 3, dtype=torch.bool),
                                legal_e, torch.zeros(1, 1, 5, dtype=torch.bool), 0)
    circuit = ChainCircuit(4, 2, 1).double()
    with torch.no_grad():
        for parameter in circuit.parameters():
            parameter.zero_()
    heads = HeadOutputs(
        torch.zeros(3, 4, dtype=dtype), torch.zeros(1, 1, 3, dtype=dtype),
        [torch.zeros(1, 1, 2, dtype=dtype) for _ in range(4)],
        torch.zeros(4, 1, 1, 2, dtype=dtype), torch.zeros(1, 2, 2, dtype=dtype),
        torch.zeros(1, 1, 1, 1, dtype=dtype), torch.zeros(1, 1, 1, dtype=dtype), 0,
        relation_soft=r, canonical=e)
    call = circuit.call(heads, torch.zeros(1, 2, 4, dtype=dtype), support.byte_outside(layout),
                        [ChainDocument(0, 0, 0, (0,))], torch.zeros(1, 1, 4, dtype=dtype),
                        support.boundary_alias())
    target, condition = ChainEvidence.hidden(1), ChainEvidence.hidden(1)
    target.fields[0][0] = Values((1,))
    target.fields[0][1] = Points((Point(0, 0),))
    endpoint_total = (torch.tensor([.25, .25, .5], dtype=dtype) * e[0, 0, 0, :3].exp()).sum()
    positive = r[0, 0, 1:].exp().sum() * endpoint_total**4
    empty = r[0, 0, 0].exp()
    numerator = r[0, 0, 1].exp() * .25 * e[0, 0, 0, 0].exp() * endpoint_total**3
    expected = numerator / (positive + empty)
    actual = (-call.event_nll([target], [condition])).exp()
    assert torch.allclose(actual, expected.unsqueeze(0), atol=1e-12, rtol=0)
