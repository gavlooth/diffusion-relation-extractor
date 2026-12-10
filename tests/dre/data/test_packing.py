"""Packing into rows and microbatches: the cases of the Rust `production_packing.rs` tests, same expectations."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from dre.data.packing import Microbatch, PackingLimits, plan_microbatches

LIMITS = PackingLimits(row_tokens=512, row_slots=2048, max_padded_tokens=4096, max_padded_slots=8192,
                       length_bucket=32, max_document_tokens=4096)


def plan(lengths, slots, limits=LIMITS):
    queries = [slots] * len(lengths)
    plans = plan_microbatches(lengths, queries, limits)
    placed = sorted(index for microbatch in plans for row in microbatch.placement for index in row)
    assert placed == list(range(len(lengths))), "every document is placed exactly once"
    for microbatch in plans:
        rows = len(microbatch.placement)
        assert rows & (rows - 1) == 0
        assert rows * microbatch.tokens <= limits.max_padded_tokens
        assert rows * microbatch.slots_per_row <= limits.max_padded_slots
        documents = [index for row in microbatch.placement for index in row]
        assert len(documents) * max(lengths[index] for index in documents) <= limits.max_padded_tokens
        for row in microbatch.placement:
            assert sum(lengths[index] for index in row) <= microbatch.tokens
            assert sum(queries[index] for index in row) <= microbatch.slots_per_row
    return plans


def test_query_reservations_change_which_documents_share_a_row():
    limits = PackingLimits(row_tokens=64, row_slots=32, max_padded_tokens=64, max_padded_slots=128,
                           length_bucket=16, max_document_tokens=64)
    assert plan([16, 16], 32, limits)[0].placement == ((0,), (1,))
    assert plan([16, 16], 0, limits)[0].placement == ((0, 1),)


def test_188_short_documents_use_the_budgets_instead_of_eight_document_splits():
    plans = plan([44] * 188, 256)
    assert len(plans) <= 6
    assert any(sum(map(len, microbatch.placement)) > 8 for microbatch in plans)
    assert all(sum(map(len, microbatch.placement)) <= 32 for microbatch in plans)


def test_token_budget_counts_power_of_two_row_padding():
    plans = plan([600] * 5, 512)
    assert len(plans) == 2
    assert any(len(microbatch.placement) == 4 and microbatch.tokens == 608 for microbatch in plans)
    padded = plan([600] * 3, 512)
    assert len(padded) == 1 and len(padded[0].placement) == 4
    assert sum(1 for row in padded[0].placement if not row) == 1


def test_token_padding_follows_the_length_bucket_and_the_caps():
    assert plan([65], 64)[0].tokens == 96
    wider = replace(LIMITS, length_bucket=128)
    assert plan([65], 64, wider)[0].tokens == 128
    near_budget = replace(wider, max_padded_tokens=105)
    assert plan([103], 64, near_budget)[0].tokens == 105
    with pytest.raises(ValueError, match="106 tokens, exceeding the microbatch token budget 105"):
        plan_microbatches([106], [64], near_budget)


def test_unpacked_token_budget_applies_within_rows_and_across_rows():
    packed_row = replace(LIMITS, row_tokens=1056, max_padded_tokens=1056)
    plans = plan([510, 257, 257], 64, packed_row)
    assert len(plans) == 2
    assert any(microbatch.placement == ((0, 1),) for microbatch in plans)
    packed_batch = replace(LIMITS, row_tokens=768, max_padded_tokens=1536)
    plans = plan([511, 257, 257, 257], 64, packed_batch)
    assert len(plans) == 2
    assert all(len(microbatch.placement[0]) == 2 for microbatch in plans)


def test_length_groups_keep_distant_documents_from_padding_each_other():
    plans = plan([43, 130, 44, 174, 42, 140], 64)
    assert [microbatch.placement for microbatch in plans] == [((3, 5, 1),), ((2, 0, 4),)]


def test_query_budget_splits_short_documents_when_the_token_budget_has_room():
    plans = plan([44] * 33, 256)
    assert len(plans) == 2
    assert any(sum(map(len, microbatch.placement)) == 32 for microbatch in plans)


def test_a_native_long_document_keeps_its_own_row():
    plans = plan([4096], 2048)
    assert len(plans) == 1
    assert plans[0].placement == ((0,),)
    assert (plans[0].tokens, plans[0].slots_per_row) == (4096, 2048)
    assert plans[0].oversized_document


def test_two_long_rows_that_fit_a_larger_token_budget_are_kept_apart_by_the_query_budget():
    native = plan([3072, 3072], 2048)
    assert len(native) == 2
    larger = replace(LIMITS, max_padded_tokens=6144)
    together = plan_microbatches([3072, 3072], [2048, 2048], larger)
    assert len(together) == 1
    assert len(together[0].placement) * together[0].tokens * together[0].slots_per_row == 4 * (8 * 768 * 512)


class _Tokens:
    def __init__(self, ids):
        self.ids = np.array(ids, dtype=np.int64)

    def __len__(self):
        return len(self.ids)


class _Document:
    def __init__(self, ids):
        self.tokens = _Tokens(ids)
        self.token_count = len(ids)


def test_a_microbatch_gives_the_layout_and_ids_of_its_packed_rows():
    documents = [_Document([5, 6, 7]), _Document([8, 9]), _Document([10, 11, 12, 13])]
    microbatch = Microbatch(placement=((2, 0), (1,), ()), tokens=8, slots_per_row=256, oversized_document=False)
    pad = 3
    ids = microbatch.input_ids(documents, pad)
    assert ids.tolist() == [
        [10, 11, 12, 13, 5, 6, 7, pad],
        [8, 9, pad, pad, pad, pad, pad, pad],
        [pad] * 8,
    ]
    layout = microbatch.layout(documents)
    assert layout.documents_per_row == ((4, 3), (2,), ())
    assert layout.document_id.tolist()[0] == [0, 0, 0, 0, 1, 1, 1, -1]
    assert layout.position_ids.tolist()[0] == [0, 1, 2, 3, 0, 1, 2, 0]
    assert torch.equal(layout.valid.squeeze(-1) == 1, ids != pad)
