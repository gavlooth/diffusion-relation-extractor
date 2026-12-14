"""H195/H197 conditional EMPTY balance, batch-level normalization, count isolation, and auxiliary clipping tests."""

from types import SimpleNamespace

import pytest
import torch

from dre.data.loader import Loader
from dre.data.packing import Microbatch
from dre.model import RelationExtractor
from dre.train.objective import batch_objective
from dre.train.optimizer import Schedule, auxiliary_clip_buckets, clip_gradients, neural_optimizer
from dre.train.update import encode_relation_chunk, relation_chunks
from tests.dre.train.test_batch import Tokenizer, config, document, optimizer_settings, options


def _run_batch(docs, *, empty_extra_weight, step=12, placement=None):
    torch.manual_seed(7)
    cfg = config()
    model = RelationExtractor(cfg)
    tok = Tokenizer()
    chunks = relation_chunks(model, tok, 64)
    relations = torch.cat([encode_relation_chunk(model, ch) for ch in chunks]).detach().requires_grad_(True)
    if placement is None:
        placement = tuple((i,) for i in range(len(docs)))
    physical = Microbatch(tokens=8, placement=placement, slots_per_row=6, oversized_document=False)
    opts = options()
    opts["max_slots"] = 6
    return model, batch_objective(
        model, docs, physical, relations, opts, step=step, seed=19, pad_id=0,
        logical_documents=len(docs), empty_extra_weight=empty_extra_weight,
    )


def test_conditional_empty_extra_zero_on_partial_and_positive_balanced_on_complete():
    docs = [
        document("abcdef", complete=True, facts=((0, 1, 1),)),
        document("ghijkl", complete=False, facts=((0, 1, 1),)),
    ]
    _, base = _run_batch(docs, empty_extra_weight=0.0)
    model, weighted = _run_batch(docs, empty_extra_weight=5.0)

    # Partial document (index 1) must have exactly 0 empty_extra regardless of weight.
    assert weighted.terms.empty_extra[1].item() == 0.0
    assert base.terms.empty_extra[0].item() == 0.0
    assert base.terms.empty_extra[1].item() == 0.0

    # Complete document with empty slots must have positive conditional EMPTY NLL scaled by weight,
    # strictly bounded by content (since -log P(E | T+, C) <= -log P(T+, E | C)).
    if weighted.metrics["empty_targets"][0] > 0:
        cond_nll = weighted.terms.empty_extra[0].item() / 5.0
        assert cond_nll >= 0.0
        assert cond_nll <= weighted.terms.content[0].item() + 1e-4

    # Backward + Eq. (9) circuit flows must be finite, nonnegative, and pass FlowUpdate.check().
    weighted.loss.backward()
    flows = weighted.flows()
    assert flows is not None
    flows.check()
    # Initial flow balance: total positive flow equals total negative flow up to fp32 tolerance.
    assert torch.allclose(flows.positive[0].sum(), flows.negative[0].sum(), rtol=1e-4, atol=1e-4)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_loader_complete_document_probability_uses_token_share_and_sources_fallback():
    fake = object.__new__(Loader)
    fake.state = {
        "shards": [
            {"source": "redocred", "records": 3000},
            {"source": "sredfm", "records": 100000},
            {"source": "klue", "records": 20000},
        ],
        "positions": [
            {"documents": 100, "tokens": 20000},
            {"documents": 800, "tokens": 35000},
            {"documents": 100, "tokens": 15000},
        ],
    }
    fake.preparer = SimpleNamespace(
        trusted=SimpleNamespace(training_counts_by_source=lambda: {"redocred": 3000, "sredfm": 100})
    )
    prob = fake.complete_document_probability()
    expected = (20000 * 1.0 + 35000 * (100 / 100000) + 15000 * 0.0) / 70000
    assert prob == pytest.approx(expected)
    assert fake.empty_extra_weight() == pytest.approx(1.0 / expected - 1.0)

    # Fresh loader (tokens == 0 or missing key) falls back to SOURCES token weights.
    fake.state["positions"] = [{"documents": 0}, {"documents": 0}, {"documents": 0}]
    fallback = fake.complete_document_probability()
    expected_fallback = (0.20 * 1.0 + 0.35 * (100 / 100000) + 0.15 * 0.0) / (0.20 + 0.35 + 0.15)
    assert fallback == pytest.approx(expected_fallback)


def test_batch_level_normalization_is_microbatch_split_invariant_and_balanced():
    docs = [
        document("abcdef", complete=True, facts=((0, 1, 1),)),
        document("ghijkl", complete=True, facts=((0, 1, 1), (1, 0, 2))),
    ]
    model_all, obj_all = _run_batch(docs, empty_extra_weight=4.0, placement=((0,), (1,)))
    assert obj_all.metrics["logical_fact_fields"] == 5 + 10
    assert obj_all.metrics["logical_role_targets"] == 2 + 4
    assert obj_all.metrics["event_scale"] == pytest.approx(2 / 15)
    assert obj_all.metrics["role_scale"] == pytest.approx(2 / 6)

    # Split across two separate microbatches: event_scale, role_scale, and summed loss must match.
    _, part0 = _run_batch(docs, empty_extra_weight=4.0, placement=((0,),))
    _, part1 = _run_batch(docs, empty_extra_weight=4.0, placement=((1,),))
    assert part0.metrics["event_scale"] == pytest.approx(obj_all.metrics["event_scale"])
    assert part1.metrics["event_scale"] == pytest.approx(obj_all.metrics["event_scale"])
    assert (part0.loss + part1.loss).item() == pytest.approx(obj_all.loss.item(), rel=1e-5, abs=1e-5)

    obj_all.loss.backward()
    flows = obj_all.flows()
    assert flows is not None
    flows.check()
    assert torch.allclose(flows.positive[0].sum(), flows.negative[0].sum(), rtol=1e-4, atol=1e-4)
    assert all(torch.isfinite(p.grad).all() for p in model_all.parameters() if p.grad is not None)


def test_count_and_prepass_detach_encoder_and_denoiser_while_training_count_and_clock():
    docs = [
        document("abcdef", complete=True, facts=((0, 1, 1),)),
        document("ghijkl", complete=True, facts=((0, 1, 1), (1, 0, 2))),
    ]
    model, obj = _run_batch(docs, empty_extra_weight=0.0)
    # Differentiate ONLY count loss: count_doc_pool and readout must get gradients,
    # while encoder and denoiser must receive none.
    model.zero_grad(set_to_none=True)
    obj.terms.count.sum().backward()
    assert model.count.count_doc_pool.weight.grad is not None
    assert model.count.count_readout_output.weight.grad is not None
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None for p in model.denoiser.parameters())


def test_auxiliary_per_module_clipping_isolates_count_and_network_spikes():
    torch.manual_seed(11)
    model = RelationExtractor(config())
    schedule = Schedule(optimizer_settings(), 30, "Joint")
    opt = neural_optimizer(model, schedule)
    buckets = auxiliary_clip_buckets(model)

    # Plant a 50.0 spike on count, a 10.0 spike on network, and small 0.25 grads on linker & keep.
    for name, p in model.named_parameters():
        p.grad = None
    count_p = buckets["count"][0]
    linker_p = buckets["same_entity_linker"][0]
    net_p = next(p for g in opt.param_groups if g["kind"] == "network" for p in g["params"])
    keep_p = next(p for g in opt.param_groups if g["kind"] == "keep" for p in g["params"])

    count_p.grad = torch.full_like(count_p, 50.0 / (count_p.numel() ** 0.5))
    linker_p.grad = torch.full_like(linker_p, 0.25 / (linker_p.numel() ** 0.5))
    net_p.grad = torch.full_like(net_p, 10.0 / (net_p.numel() ** 0.5))
    keep_p.grad = torch.full_like(keep_p, 0.25 / (keep_p.numel() ** 0.5))

    net_norm, unclipped_norm, aux_norms = clip_gradients(opt, 1.0, auxiliary_buckets=buckets)
    assert net_norm == pytest.approx(10.0, rel=1e-4)
    assert unclipped_norm == pytest.approx(0.25, rel=1e-4)
    assert aux_norms["count"] == pytest.approx(50.0, rel=1e-4)
    assert aux_norms["same_entity_linker"] == pytest.approx(0.25, rel=1e-4)
    # Count clipped independently to 1.0 (NOT double-clipped by network's 0.1 scale).
    assert float(count_p.grad.norm()) == pytest.approx(1.0, rel=1e-4)
    # Network clipped to 1.0.
    assert float(net_p.grad.norm()) == pytest.approx(1.0, rel=1e-4)
    # Linker and keep untouched at 0.25 (neither crushed by count nor by network).
    assert float(linker_p.grad.norm()) == pytest.approx(0.25, rel=1e-4)
    assert float(keep_p.grad.norm()) == pytest.approx(0.25, rel=1e-4)
