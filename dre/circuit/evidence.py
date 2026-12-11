"""What is known about the fields of a document's slots: the events the circuit is asked about.

Mirrors `FieldEvidence`, `TupleSet`, `ChainEvidence` and `conjunction` of
`rust/crates/dre-relations/src/chain_circuit.rs` (lines 145-206 and 1194-1233). Coordinates are the
chain document's own (compact) endpoint axis: tokens `0..width-1`, positive NONE at `width-1`, the
inactive endpoint of EMPTY at `width`.
"""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

FIELDS = 5
RELATION = 0


class Point(NamedTuple):
    """An exact endpoint: a token and a byte offset inside it (`PointerEndpoint`)."""

    token: int
    byte: int


@dataclass(frozen=True)
class Hidden:
    """Nothing is known about the field."""


@dataclass(frozen=True)
class Values:
    """The field takes one of these values: relation classes, or endpoint tokens (any byte)."""

    values: tuple[int, ...]


@dataclass(frozen=True)
class Points:
    """The endpoint is one of these exact (token, byte) points (`FieldEvidence::EndpointValues`)."""

    points: tuple[Point, ...]

    def __post_init__(self):
        object.__setattr__(self, "points", tuple(sorted(set(self.points))))


HIDDEN = Hidden()
Pair = tuple[Point, Point]


@dataclass(frozen=True)
class TupleSet:
    """Positive facts known to be false: relations x subject (start, end) pairs x object pairs."""

    relations: tuple[int, ...]
    subjects: tuple[Pair, ...]
    objects: tuple[Pair, ...]


@dataclass
class ChainEvidence:
    """Evidence for one document, its slots in chain order.

    `absent`: no slot holds any of these facts. `slot_absent[q]`: slot `q` holds none of these.
    `supplied_endpoint_mentions`: every positive slot's subject and object pairs come from this list.
    `slot_endpoint_pairs[q][role]`: the subject (role 0) or object (role 1) pair of slot `q` is one of
    these; a listed slot cannot be EMPTY.
    """

    fields: list[list[Hidden | Values | Points]]
    absent: list[TupleSet] = field(default_factory=list)
    slot_absent: list[list[TupleSet]] = field(default_factory=list)
    supplied_endpoint_mentions: tuple[Pair, ...] | None = None
    slot_endpoint_pairs: list[list[tuple[Pair, ...] | None]] = field(default_factory=list)

    @classmethod
    def hidden(cls, slots: int) -> "ChainEvidence":
        return cls(fields=[[HIDDEN] * FIELDS for _ in range(slots)])

    @property
    def slots(self) -> int:
        return len(self.fields)

    def endpoint_pairs(self, slot: int, role: int) -> tuple[Pair, ...] | None:
        if slot < len(self.slot_endpoint_pairs):
            return self.slot_endpoint_pairs[slot][role]
        return None

    def set_slot_endpoint_pairs(self, slot: int, role: int, pairs) -> None:
        if not self.slot_endpoint_pairs:
            self.slot_endpoint_pairs = [[None, None] for _ in range(self.slots)]
        self.slot_endpoint_pairs[slot][role] = tuple(sorted(set(pairs)))

    def absent_at(self, slot: int) -> list[TupleSet]:
        own = self.slot_absent[slot] if slot < len(self.slot_absent) else []
        return list(self.absent) + list(own)

    def copy(self) -> "ChainEvidence":
        return replace(
            self,
            fields=[list(slot) for slot in self.fields],
            absent=list(self.absent),
            slot_absent=[list(sets) for sets in self.slot_absent],
            slot_endpoint_pairs=[list(pairs) for pairs in self.slot_endpoint_pairs],
        )


def field_conjunction(left, right):
    """Both field evidences at once: value sets intersect; tokens restrict points."""
    if isinstance(left, Hidden):
        return right
    if isinstance(right, Hidden):
        return left
    if isinstance(left, Values) and isinstance(right, Values):
        return Values(tuple(v for v in left.values if v in right.values))
    if isinstance(left, Points) and isinstance(right, Points):
        return Points(tuple(p for p in left.points if p in right.points))
    tokens, points = (left, right) if isinstance(left, Values) else (right, left)
    return Points(tuple(p for p in points.points if p.token in tokens.values))


def conjunction(target: ChainEvidence, condition: ChainEvidence) -> ChainEvidence:
    """The event `target and condition` of one document (`chain_circuit.rs:1196`)."""
    if target.slots != condition.slots:
        raise ValueError("target and condition cover the same slots")
    slots = target.slots

    def pairs(a, b):
        if a is not None and b is not None:
            return tuple(pair for pair in a if pair in set(b))
        return a if a is not None else b

    slot_absent = []
    if target.slot_absent or condition.slot_absent:
        slot_absent = [target.absent_at(q)[len(target.absent):] + condition.absent_at(q)[len(condition.absent):]
                       for q in range(slots)]
    slot_endpoint_pairs = []
    if target.slot_endpoint_pairs or condition.slot_endpoint_pairs:
        slot_endpoint_pairs = [[pairs(target.endpoint_pairs(q, role), condition.endpoint_pairs(q, role))
                                for role in range(2)] for q in range(slots)]
    return ChainEvidence(
        fields=[[field_conjunction(t, c) for t, c in zip(ts, cs)] for ts, cs in zip(target.fields, condition.fields)],
        absent=list(target.absent) + list(condition.absent),
        slot_absent=slot_absent,
        supplied_endpoint_mentions=pairs(target.supplied_endpoint_mentions, condition.supplied_endpoint_mentions),
        slot_endpoint_pairs=slot_endpoint_pairs,
    )
