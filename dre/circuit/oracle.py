"""The circuit by exact enumeration of every fact of every slot, for small documents in 64-bit.

Port of `Toy` and `RawToy` of `rust/crates/dre-relations/src/chain_oracle.rs`, extended to every
evidence kind of the call: each transition is materialised as RowNorm(W ⊙ exp G) (Eq. (11)), each
fact's mass is a product of explicit matrices and leaves, and every query is a sum over the facts it
names. It shares no code with `dre.circuit.call`.
"""

import itertools
import math
from dataclasses import dataclass

import torch

from dre.circuit.evidence import RELATION, ChainEvidence, Hidden, Point, Points, Values

INACTIVE = "inactive"


@dataclass
class Toy:
    """One document. `no_relation` is EMPTY's relation; endpoint values are (token, byte) points on
    tokens `0..V-1` (`V-1` is positive NONE), or inactive (EMPTY only)."""

    potentials: list[torch.Tensor]  # log ψ: [Q, R], 4 × [Q, V]
    tables: list[torch.Tensor]  # log π: [R, S], 4 × [V, S]
    log_initial: torch.Tensor  # [S]
    log_transition: torch.Tensor  # [5, S, S]
    gates: torch.Tensor  # [Q, 5, G, G]
    initial_gates: torch.Tensor  # [G]
    byte_query: torch.Tensor  # [4, Q, C]
    byte_source: torch.Tensor  # [V, C]
    byte_outside: torch.Tensor  # [V, C]
    no_relation: int
    soft: list[torch.Tensor] | None = None  # [Q, V_f]
    canonical: torch.Tensor | None = None  # [4, Q, M]
    canonical_alias: torch.Tensor | None = None  # [V, C], −1 none
    #: Eq. (9) perturbations of log ρ' `[S]` and log W `[5, S, S]` with every local normaliser held.
    flow_initial: torch.Tensor | None = None
    flow_transition: torch.Tensor | None = None

    @classmethod
    def random(cls, seed: int, slots=2, states=4, groups=2, relations=3, tokens=3, bytes_=2, soft=False,
               no_relation=0):
        g = torch.Generator().manual_seed(seed)
        uniform = lambda *shape, scale=1.0: (torch.rand(*shape, generator=g, dtype=torch.float64) * 2 - 1) * scale  # noqa: E731
        potentials = [uniform(slots, relations, scale=1.5)] + [uniform(slots, tokens, scale=1.5) for _ in range(4)]
        tables = [uniform(relations, states)] + [uniform(tokens, states) for _ in range(4)]
        log_initial = torch.log_softmax(uniform(states, scale=0.8), 0)
        log_transition = torch.log_softmax(uniform(5, states, states, scale=1.2), -1)
        outside = torch.zeros(tokens, bytes_, dtype=torch.bool)
        for t in range(tokens):
            outside[t, (t % bytes_) + 1:] = True  # token t has bytes 0..t%C
        outside[tokens - 1, 1:] = True  # NONE has the single offset 0
        boundaries = int((~outside[:-1]).sum()) + 1  # every real (token, byte), then NONE
        alias = torch.full((tokens, bytes_), -1, dtype=torch.long)
        alias[~outside] = torch.arange(boundaries)
        return cls(
            potentials=potentials, tables=tables, log_initial=log_initial, log_transition=log_transition,
            gates=uniform(slots, 5, groups, groups, scale=0.9), initial_gates=uniform(groups, scale=0.7),
            byte_query=uniform(4, slots, bytes_), byte_source=uniform(tokens, bytes_), byte_outside=outside,
            no_relation=no_relation,
            soft=[uniform(slots, relations, scale=0.6)] + [uniform(slots, tokens, scale=0.6) for _ in range(4)] if soft else None,
            canonical=uniform(4, slots, boundaries, scale=0.5) if soft else None,
            canonical_alias=alias if soft else None,
        )

    # ---- sizes ----
    @property
    def slots(self):
        return self.potentials[0].shape[0]

    @property
    def states(self):
        return self.log_initial.shape[0]

    @property
    def groups(self):
        return self.initial_gates.shape[0]

    @property
    def relations(self):
        return self.potentials[0].shape[1]

    @property
    def tokens(self):
        return self.potentials[1].shape[1]

    def group(self, state):
        return state // (self.states // self.groups)

    # ---- the joint ----
    def transfer(self, slot: int, edge: int) -> torch.Tensor:
        """K_e of one slot `[S, S]`: RowNorm(W_e ⊙ exp G), the perturbation outside the normaliser."""
        groups = torch.tensor([self.group(z) for z in range(self.states)])
        gate = self.gates[slot, edge][groups][:, groups]
        weights = self.log_transition[edge].exp() * gate.exp()
        moved = weights if self.flow_transition is None else weights * self.flow_transition[edge].exp()
        return moved / weights.sum(1, keepdim=True)

    def initial_law(self) -> torch.Tensor:
        gate = self.initial_gates[[self.group(z) for z in range(self.states)]]
        weights = self.log_initial.exp() * gate.exp()
        law = weights / weights.sum()
        return law if self.flow_initial is None else law * self.flow_initial.exp()

    def byte_law(self, field: int, slot: int, token: int) -> torch.Tensor:
        logits = (self.byte_query[field - 1, slot] + self.byte_source[token]).masked_fill(self.byte_outside[token], -math.inf)
        return torch.softmax(logits, 0)

    def points(self) -> list[Point]:
        return [Point(t, b) for t in range(self.tokens) for b in range(self.byte_source.shape[1])
                if not self.byte_outside[t, b]]

    def leaf(self, slot: int, field: int, value) -> torch.Tensor:
        """Eq. (10): P(value | state) `[S]`; an endpoint value is a (token, byte) point."""
        scores = (self.potentials[field][slot].unsqueeze(1) + self.tables[field]).exp()  # [V, S]
        if field == RELATION:
            return scores[value] / scores.sum(0)
        return scores[value.token] * self.byte_law(field, slot, value.token)[value.byte] / scores.sum(0)

    def facts(self) -> list[tuple]:
        """Every value of a slot: EMPTY, then every positive relation with every endpoint point."""
        empty = (self.no_relation, INACTIVE, INACTIVE, INACTIVE, INACTIVE)
        positive = [r for r in range(self.relations) if r != self.no_relation and math.isfinite(self.potentials[0][0, r])]
        points = self.points()
        return [empty] + [(r, *ends) for r in positive for ends in itertools.product(points, repeat=4)]

    def emission(self, slot: int, fact) -> torch.Tensor:
        """The fact's mass at each root state `[S]`."""
        relation = self.leaf(slot, RELATION, fact[0])
        if fact[1] == INACTIVE:
            return relation
        arms = torch.ones(self.states, dtype=torch.float64)
        for start in (1, 3):
            end_mass = self.transfer(slot, start + 1) @ self.leaf(slot, start + 1, fact[start + 1])
            arms = arms * (self.transfer(slot, start) @ (self.leaf(slot, start, fact[start]) * end_mass))
        return relation * arms

    def soft_weight(self, slot: int, fact, condition: ChainEvidence) -> float:
        """Soft evidence at the fields hidden in the condition; EMPTY gets its relation factor only."""
        if self.soft is None:
            return 1.0
        log = 0.0
        for field, value in enumerate(fact):
            if not isinstance(condition.fields[slot][field], Hidden):
                continue
            if field == RELATION:
                log += float(self.soft[0][slot, value])
            elif value != INACTIVE:
                log += float(self.soft[field][slot, value.token])
                if self.canonical is not None:
                    log += float(self.canonical[field - 1, slot, self.canonical_alias[value.token, value.byte]])
        return math.exp(log)

    # ---- events ----
    def holds(self, evidence: ChainEvidence, slot: int, fact) -> bool:
        positive = fact[1] != INACTIVE
        for field, value in enumerate(evidence.fields[slot]):
            if isinstance(value, Values):
                coordinate = fact[field] if field == RELATION else (fact[field].token if positive else self.tokens)
                if coordinate not in value.values:
                    return False
            elif isinstance(value, Points):
                if not positive or fact[field] not in value.points:
                    return False
        pairs = [evidence.endpoint_pairs(slot, role) for role in range(2)]
        if not positive:
            return all(p is None for p in pairs)
        subject, obj = (fact[1], fact[2]), (fact[3], fact[4])
        for role_pairs, pair in zip(pairs, (subject, obj)):
            if role_pairs is not None and pair not in role_pairs:
                return False
        mentions = evidence.supplied_endpoint_mentions
        if mentions is not None and (subject not in mentions or obj not in mentions):
            return False
        return not any(fact[0] in s.relations and subject in s.subjects and obj in s.objects
                       for s in evidence.absent_at(slot))

    def slot_masses(self, slot: int, evidence: ChainEvidence, condition: ChainEvidence):
        """Facts of the slot in the event and their emissions times soft weights `[F, S]`."""
        facts = [f for f in self.facts() if self.holds(evidence, slot, f)]
        if not facts:
            return facts, torch.zeros(0, self.states, dtype=torch.float64)
        return facts, torch.stack([self.emission(slot, f) * self.soft_weight(slot, f, condition) for f in facts])

    def joint(self, evidence: ChainEvidence, condition: ChainEvidence):
        """The facts of each slot in the event and the mass of every sequence of them:
        `(facts per slot, masses [F_0, ..., F_{Q-1}])`."""
        per_slot = [self.slot_masses(q, evidence, condition) for q in range(self.slots)]
        masses = self.initial_law()  # [..., S] mass of each prefix at its current root
        for q, (_, emissions) in enumerate(per_slot):
            entering = masses if q == 0 else masses @ self.transfer(q, 0)
            masses = entering.unsqueeze(-2) * emissions  # [..., F_q, S]
        return [facts for facts, _ in per_slot], masses.sum(-1)

    def log_mass(self, evidence: ChainEvidence, condition: ChainEvidence) -> float:
        total = float(self.joint(evidence, condition)[1].sum())
        return math.log(total) if total > 0 else -math.inf

    def law(self, condition: ChainEvidence):
        """Normalised law of the condition: `(facts per slot, probabilities [F_0, ..., F_{Q-1}])`."""
        facts, masses = self.joint(condition, condition)
        return facts, masses / masses.sum()

    def marginals(self, condition: ChainEvidence):
        """Relation law `[Q, R]` (EMPTY at `no_relation`) and alias laws `4 × [Q, V, C]`."""
        facts, probabilities = self.law(condition)
        relation = torch.zeros(self.slots, self.relations, dtype=torch.float64)
        aliases = torch.zeros(4, self.slots, self.tokens, self.byte_source.shape[1], dtype=torch.float64)
        for q, slot_facts in enumerate(facts):
            others = [axis for axis in range(self.slots) if axis != q]
            slot_law = probabilities.sum(others) if others else probabilities
            for fact, p in zip(slot_facts, slot_law):
                relation[q, fact[0]] += p
                if fact[1] != INACTIVE:
                    for f in range(1, 5):
                        aliases[f - 1, q, fact[f].token, fact[f].byte] += p
        return relation, aliases

    # ---- the same document as a call ----
    def call(self, dtype=torch.float64):
        from dre.circuit.call import ChainCall

        states, groups, slots = self.states, self.groups, self.slots
        initial_gates = self.initial_gates[[self.group(z) for z in range(states)]].unsqueeze(0)
        return ChainCall(
            counts=[slots], potentials=[p.unsqueeze(0).to(dtype) for p in self.potentials],
            tables=[t.unsqueeze(0).to(dtype) for t in self.tables], gates=self.gates.unsqueeze(0).to(dtype),
            initial_gates=initial_gates.to(dtype), log_initial=self.log_initial.to(dtype),
            log_transition=self.log_transition.to(dtype), groups=groups, no_relation=self.no_relation,
            byte_query=self.byte_query.unsqueeze(1).to(dtype), byte_source=self.byte_source.unsqueeze(0).to(dtype),
            byte_outside=self.byte_outside.unsqueeze(0),
            soft=None if self.soft is None else [s.unsqueeze(0).to(dtype) for s in self.soft],
            canonical=None if self.canonical is None else self.canonical.unsqueeze(1).to(dtype),
            canonical_alias=None if self.canonical_alias is None else self.canonical_alias.unsqueeze(0),
        )
