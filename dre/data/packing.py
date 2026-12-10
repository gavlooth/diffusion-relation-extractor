"""How one logical batch is packed into rows and microbatches.

Mirrors `plan_query_microbatches` in `rust/src/train/production_packing.rs` (policy
`triplet_source_rows_length_grouped_v2`) as the trainer calls it (`triplet_plans`): every document reserves
`max_slots` query slots. Documents are sorted by length and grouped by power-of-two padded length; within a
group whole documents are packed into rows of at most `row_tokens` tokens and `row_slots` slots; rows are
gathered into microbatches whose power-of-two row count times padded tokens (and slots) stays within
`max_padded_tokens` (and `max_padded_slots`), and whose unpacked documents fit `max_padded_tokens`.

Not ported (`docs/pytorch_port_plan.md`, "microbatch splitting, memory recovery after a failed allocation"): the
further split of a batch named in the Rust allocation-recovery journal (`constrain_plans`).
"""

from dataclasses import dataclass

import torch

from dre.data.documents import Document
from dre.layout import BatchLayout


@dataclass(frozen=True)
class PackingLimits:
    """Rust `MicrobatchLimits`, as recorded in a snapshot's `resume.json` `.packing`."""

    row_tokens: int
    row_slots: int
    max_padded_tokens: int
    max_padded_slots: int
    length_bucket: int
    max_document_tokens: int


@dataclass(frozen=True)
class Microbatch:
    """One physical microbatch: `placement[row]` lists indices into the logical batch, packed from position 0.

    The row count is a power of two; rows beyond the packed ones are empty.
    """

    placement: tuple[tuple[int, ...], ...]
    tokens: int
    slots_per_row: int
    oversized_document: bool

    def layout(self, documents: list[Document], device=None) -> BatchLayout:
        return BatchLayout.packed(
            [[documents[index].token_count for index in row] for row in self.placement], self.tokens, device
        )

    def input_ids(self, documents: list[Document], pad_id: int, device=None) -> torch.Tensor:
        """`[B, T]` token ids, `pad_id` after each row's documents."""
        ids = torch.full((len(self.placement), self.tokens), pad_id, dtype=torch.long)
        for row, indices in enumerate(self.placement):
            offset = 0
            for index in indices:
                document_ids = torch.from_numpy(documents[index].tokens.ids)
                ids[row, offset:offset + len(document_ids)] = document_ids
                offset += len(document_ids)
        return ids.to(device)


def shape_bucket(value: int) -> int:
    """Next power of two (0 stays 0)."""
    return 0 if value == 0 else 1 << (value - 1).bit_length()


def query_axis_bucket(queries: int) -> int:
    """Padded query axis: at least 64, a power of two (Rust `dre_relations::plan::query_axis_bucket`)."""
    return 0 if queries == 0 else shape_bucket(max(queries, 64))


def _within_physical_limits(rows: int, tokens: int, slots: int, limits: PackingLimits) -> bool:
    return rows <= limits.max_padded_tokens // tokens and (slots == 0 or rows <= limits.max_padded_slots // slots)


@dataclass(frozen=True)
class _Shape:
    rows: int
    tokens: int
    slots: int
    documents: int
    longest_document: int

    def joined(self, other: "_Shape") -> "_Shape":
        return _Shape(self.rows + other.rows, max(self.tokens, other.tokens), max(self.slots, other.slots),
                      self.documents + other.documents, max(self.longest_document, other.longest_document))

    def fits(self, limits: PackingLimits) -> bool:
        return _within_physical_limits(shape_bucket(self.rows), self.tokens, self.slots, limits) \
            and self.documents <= limits.max_padded_tokens // self.longest_document


def _volume(shape: _Shape) -> int:
    return shape_bucket(shape.rows) * shape.tokens * max(shape.slots, 1)


def _cost(groups: list) -> tuple[int, int, int, int]:
    volume = queries = tokens = 0
    for group in groups:
        shape = group["shape"]
        rows = shape_bucket(shape.rows)
        volume += _volume(shape)
        queries += rows * shape.slots
        tokens += rows * shape.tokens
    return len(groups), volume, queries, tokens


def _regroup(physical: list, limits: PackingLimits) -> None:
    """Merge the pair of microbatches whose padded volume grows least, until no pair fits together."""
    while True:
        best = None
        for left in range(len(physical)):
            for right in range(left + 1, len(physical)):
                a, b = physical[left]["shape"], physical[right]["shape"]
                joined = a.joined(b)
                if not joined.fits(limits):
                    continue
                after = _volume(joined)
                before = _volume(a) + _volume(b)
                rows = shape_bucket(joined.rows)
                added_slots = max(rows * joined.slots
                                  - (shape_bucket(a.rows) * a.slots + shape_bucket(b.rows) * b.slots), 0)
                added_tokens = max(rows * joined.tokens
                                   - (shape_bucket(a.rows) * a.tokens + shape_bucket(b.rows) * b.tokens), 0)
                candidate = (after > before, -max(before - after, 0), max(after - before, 0),
                             added_slots, added_tokens, left, right)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            return
        left, right = best[5], best[6]
        merged = physical.pop(right)
        destination = physical[left]
        destination["shape"] = destination["shape"].joined(merged["shape"])
        destination["oversized"] |= merged["oversized"]
        destination["rows"].extend(merged["rows"])


def _plan_length_group(order, lengths, candidates, limits, padded) -> list[Microbatch]:
    token_capacity = min(limits.row_tokens, limits.max_document_tokens, limits.max_padded_tokens)
    slot_capacity = min(limits.row_slots, limits.max_padded_slots)
    rows = []
    for index in order:
        tokens, slots = lengths[index], candidates[index]
        oversized = tokens > token_capacity or slots > slot_capacity \
            or not _within_physical_limits(1, padded(tokens), query_axis_bucket(slots), limits)
        destination = None
        if not oversized:
            for row in rows:
                if not row["oversized"] and tokens <= token_capacity - row["tokens"] \
                        and slots <= slot_capacity - row["slots"] \
                        and _Shape(1, padded(row["tokens"] + tokens), query_axis_bucket(row["slots"] + slots),
                                   len(row["documents"]) + 1, lengths[row["documents"][0]]).fits(limits):
                    destination = row
                    break
        if destination is not None:
            destination["tokens"] += tokens
            destination["slots"] += slots
            destination["documents"].append(index)
        else:
            rows.append({"documents": [index], "tokens": tokens, "slots": slots, "oversized": oversized})
    # Dense rows first within similar shape classes; original indices break the remaining ties.
    rows.sort(key=lambda row: (
        -shape_bucket(query_axis_bucket(row["slots"])), -shape_bucket(padded(row["tokens"])),
        -row["slots"], -row["tokens"], row["documents"][0],
    ))
    physical, descending = [], []
    for index, row in enumerate(rows):
        shape = _Shape(1, padded(row["tokens"]), query_axis_bucket(row["slots"]), len(row["documents"]),
                       lengths[row["documents"][0]])
        # A second placement, most constrained first: local padding savings can strand a dense row when the
        # row count rounds up at the next power of two.
        for group in descending:
            if group["shape"].joined(shape).fits(limits):
                group["shape"] = group["shape"].joined(shape)
                group["oversized"] |= row["oversized"]
                group["rows"].append(index)
                break
        else:
            descending.append({"rows": [index], "shape": shape, "oversized": row["oversized"]})
        key = (shape_bucket(shape.tokens), shape_bucket(shape.slots))
        for group in physical:
            if (shape_bucket(group["shape"].tokens), shape_bucket(group["shape"].slots)) == key \
                    and group["shape"].joined(shape).fits(limits):
                group["shape"] = group["shape"].joined(shape)
                group["oversized"] |= row["oversized"]
                group["rows"].append(index)
                break
        else:
            physical.append({"rows": [index], "shape": shape, "oversized": row["oversized"]})
    _regroup(physical, limits)
    if _cost(descending) < _cost(physical):
        physical = descending
    microbatches = []
    for group in physical:
        placement = [tuple(rows[index]["documents"]) for index in group["rows"]]
        placement += [()] * (shape_bucket(len(placement)) - len(placement))
        microbatches.append(Microbatch(tuple(placement), group["shape"].tokens, group["shape"].slots,
                                       group["oversized"]))
    return microbatches


def plan_microbatches(lengths: list[int], candidates: list[int], limits: PackingLimits) -> list[Microbatch]:
    """Rust `plan_query_microbatches`: `lengths[i]` tokens and `candidates[i]` query slots of document `i`."""
    if len(lengths) != len(candidates):
        raise ValueError(f"{len(lengths)} token lengths but {len(candidates)} candidate counts")
    if min(limits.row_tokens, limits.row_slots, limits.max_padded_tokens, limits.max_padded_slots,
           limits.length_bucket, limits.max_document_tokens) <= 0:
        raise ValueError("all microbatch limits must be positive")
    for index, length in enumerate(lengths):
        if length == 0 or length > limits.max_document_tokens:
            raise ValueError(f"document {index} has {length} tokens, outside encoder range "
                             f"1..={limits.max_document_tokens}")
        if length > limits.max_padded_tokens:
            raise ValueError(f"document {index} has {length} tokens, exceeding the microbatch token budget "
                             f"{limits.max_padded_tokens}")
    ceiling = min(limits.max_document_tokens, limits.max_padded_tokens)

    def padded(tokens: int) -> int:
        return min(-(-tokens // limits.length_bucket) * limits.length_bucket, ceiling)

    order = sorted(range(len(lengths)), key=lambda index: (-lengths[index], -candidates[index], index))
    microbatches = []
    start = 0
    while start < len(order):
        length_class = shape_bucket(padded(lengths[order[start]]))
        end = start + 1
        while end < len(order) and shape_bucket(padded(lengths[order[end]])) == length_class:
            end += 1
        microbatches.extend(_plan_length_group(order[start:end], lengths, candidates, limits, padded))
        start = end
    return microbatches


def plan_training_batch(documents: list[Document], limits: PackingLimits, max_slots: int) -> list[Microbatch]:
    """The trainer's microbatches of one logical batch: each document reserves `max_slots` slots (`triplet_plans`)."""
    return plan_microbatches([document.token_count for document in documents], [max_slots] * len(documents), limits)
