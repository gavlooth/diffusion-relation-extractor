"""H195 conditional EMPTY Horvitz-Thompson supervision balance tests."""

from types import SimpleNamespace

import pytest
import torch

from dre.data.loader import Loader
from dre.data.packing import Microbatch
from dre.model import RelationExtractor
from dre.train.objective import batch_objective
from dre.train.update import encode_relation_chunk, relation_chunks
from tests.dre.train.test_batch import Tokenizer, config, document, options


def _run_batch(docs, *, empty_extra_weight, step=12):
    torch.manual_seed(7)
    cfg = config()
    model = RelationExtractor(cfg)
    tok = Tokenizer()
    chunks = relation_chunks(model, tok, 64)
    relations = torch.cat([encode_relation_chunk(model, ch) for ch in chunks]).detach().requires_grad_(True)
    physical = Microbatch(tokens=8, placement=tuple((i,) for i in range(len(docs))),
                          slots_per_row=6, oversized_document=False)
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


def test_loader_complete_document_probability_and_weight():
    fake = object.__new__(Loader)
    fake.state = {
        "shards": [
            {"source": "redocred", "records": 3000},
            {"source": "sredfm", "records": 100000},
            {"source": "klue", "records": 20000},
        ],
        "positions": [
            {"documents": 100},
            {"documents": 800},
            {"documents": 100},
        ],
    }
    fake.preparer = SimpleNamespace(
        trusted=SimpleNamespace(training_counts_by_source=lambda: {"redocred": 3000, "sredfm": 100})
    )
    prob = fake.complete_document_probability()
    expected = (100 * 1.0 + 800 * (100 / 100000) + 100 * 0.0) / 1000
    assert prob == pytest.approx(expected)
    assert fake.empty_extra_weight() == pytest.approx(1.0 / expected - 1.0)


def test_per_variable_normalization_keeps_role_and_event_scales_bounded():
    # Two documents: one with 1 fact, one with 2 facts; per-variable normalization keeps
    # event terms and role_argument at per-variable / per-role-target scale.
    docs = [
        document("abcdef", complete=True, facts=((0, 1, 1),)),
        document("ghijkl", complete=True, facts=((0, 1, 1), (1, 0, 2))),
    ]
    model, obj = _run_batch(docs, empty_extra_weight=4.0)
    assert obj.metrics["role_targets"] >= 1
    assert torch.isfinite(obj.terms.role_argument).all()
    assert torch.isfinite(obj.terms.content).all()
    obj.loss.backward()
    flows = obj.flows()
    assert flows is not None
    flows.check()
    assert torch.allclose(flows.positive[0].sum(), flows.negative[0].sum(), rtol=1e-4, atol=1e-4)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
