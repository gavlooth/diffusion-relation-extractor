"""Scalar posterior implementation, retained only as an optimization oracle."""

from dataclasses import dataclass

import torch

from dre.circuit.call import ChainCall, Conditioned, Forward, Inputs

from dre.circuit.evidence import FIELDS, RELATION, ChainEvidence, Hidden, Point, Points, Values

from dre.circuit.log_space import NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum

from dre.circuit.transfer import Transfer

ROLE_FIELDS = ((1, 2), (3, 4))

@dataclass
class ConditionPass:
    """One evidence list's sweeps under a condition (`ConditionPass`, `chain_queries.rs:19`)."""

    call: ChainCall
    evidence: list[ChainEvidence]
    condition: list[ChainEvidence]
    conditioned: Conditioned
    transfer: Transfer
    normalisers: torch.Tensor  # [D, Q, 5, S]
    inputs: Inputs
    forward: Forward
    #: `[D, Q, S]`: message entering each root after edge 0 (α) and mass after its emission (β).
    entry: torch.Tensor
    after: torch.Tensor

@dataclass
class Posterior:
    """Log posterior laws in chain layout (`EvidencePosterior`)."""

    log_evidence: torch.Tensor  # [D]
    log_relation: torch.Tensor  # [D, Q, R], EMPTY at no_relation
    log_aliases: list[torch.Tensor]  # 4 × [D, Q, V, C]
    no_relation: int

    def log_tokens(self) -> list[torch.Tensor]:
        return [log_sum(aliases, -1) for aliases in self.log_aliases]

    def log_empty(self) -> torch.Tensor:
        return self.log_relation[:, :, self.no_relation]

def root_weight(pass_: ConditionPass) -> torch.Tensor:
    """log α + log β − log Z at every root `[D, Q, S]` (`Sweep::weight`)."""
    log_z = pass_.forward.log_evidence.reshape(-1, 1, 1)
    weight = pass_.entry + pass_.after - finite(log_z)
    return weight.masked_fill(torch.isinf(log_z), NEG_INF)

def _table_rows(bank, d, t) -> torch.Tensor:
    """log π rows `[E, S]` of value `t` in document `d`."""
    return bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), t]

def _point_masses(bank, d, q, points, outside) -> torch.Tensor:
    """Posterior log mass of single points with outside messages `[P, S]`:
    ψ(t) + soft(t) + log p(b|t) + log Σ_z e^{o(z)} π(t, z) / n(z)."""
    device = bank.potential.device
    t = torch.tensor([p.token for p in points], device=device)
    b = torch.tensor([p.byte for p in points], device=device)
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    return bank.score()[d, q, t] + law + log_sum(outside + _table_rows(bank, d, t) - finite(bank.normaliser[d, q]), -1)

def _token_rows(bank, d, q, events, outside) -> torch.Tensor:
    """Posterior log mass of every value `[E, V]` of event rows `[E, V]` with outside messages `[E, S]`:
    one product with each entry's own document table (`log_product_masses`)."""
    weights = outside - finite(bank.normaliser[d, q])
    out = torch.empty_like(events)
    for document in d.unique().tolist():
        at = (d == document).nonzero().squeeze(1)
        table = bank.table[document if bank.table.shape[0] > 1 else 0].T.unsqueeze(0)  # [1, S, V]
        out[at] = log_product(weights[at].unsqueeze(0), table)[0]
    return events + out

class _Laws:
    """Accumulates value log masses: relation `[D, Q, R]`, endpoint aliases `[D, Q, V, C]`."""

    def __init__(self, laws: list[torch.Tensor]):
        self.laws = laws

    def add_tokens(self, field, bank, d, q, tokens):
        """Token masses `[E, V]`; an endpoint token's mass spreads over its bytes by the byte law."""
        if field == RELATION:
            values = tokens
        else:
            values = tokens.unsqueeze(-1) + bank.byte_law.cell_rows(d, q)
        self.laws[field] = self.laws[field].index_put((d, q), log_add(self.laws[field][d, q], values))

    def add_points(self, field, d, q, points, masses):
        law = self.laws[field]
        _, slots, tokens, bytes_ = law.shape
        t = torch.tensor([p.token for p in points], device=masses.device)
        b = torch.tensor([p.byte for p in points], device=masses.device)
        flat = ((d * slots + q) * tokens + t) * bytes_ + b
        cells, owner = flat.unique(return_inverse=True)
        summed = scatter_log_sum(masses.unsqueeze(1), owner, len(cells)).squeeze(1)
        values = law.reshape(-1)
        self.laws[field] = values.index_put((cells,), log_add(values[cells], summed)).reshape(law.shape)

@torch.no_grad()
def posterior(pass_: ConditionPass) -> Posterior:
    """The relation and alias log laws of the pass's evidence (`swept_log_posteriors`,
    `chain_likelihood.rs:595`). Endpoint masses cover positive facts; the inactive endpoints of
    EMPTY belong to the relation's EMPTY mass."""
    call, inputs, evidence = pass_.call, pass_.inputs, pass_.evidence
    documents, slots, states = call.documents, call.slots, call.states
    banks = pass_.conditioned.banks
    device = call.device
    cells = documents * slots
    weight = root_weight(pass_)
    padded = call.padded()
    laws = _Laws([torch.full((documents, slots, call.classes(RELATION)), NEG_INF, dtype=call.dtype, device=device)]
                 + [torch.full((documents, slots, call.classes(f), call.byte_source.shape[2]), NEG_INF,
                               dtype=call.dtype, device=device) for f in range(1, FIELDS)])
    if slots == 0:
        return Posterior(pass_.forward.log_evidence, laws.laws[0], laws.laws[1:], call.no_relation)
    laws.laws[RELATION][:, :, call.no_relation] = log_sum(weight + inputs.empty, -1).masked_fill(padded, NEG_INF)

    program_cell = torch.zeros(documents, slots, dtype=torch.bool)
    for program in inputs.programs:
        if program is not None:
            program_cell[program.documents, program.slot] = True
    gates = call.edge_gates().reshape(cells, 5, call.groups, call.groups)
    norms = pass_.normalisers.reshape(cells, 5, states)
    leaves = [leaf.reshape(cells, states) for leaf in inputs.leaves]
    roles = [role.reshape(cells, states) for role in inputs.arms["roles"]]
    plain = [(d, q) for d in range(documents) for q in range(call.counts[d]) if not program_cell[d, q]]
    if plain:
        at = torch.tensor([d * slots + q for d, q in plain], device=device)
        d = torch.tensor([d for d, _ in plain], device=device)
        q = torch.tensor([q for _, q in plain], device=device)
        w = weight.reshape(cells, states)[at]
        outside = [None] * FIELDS
        outside[RELATION] = w + roles[0][at] + roles[1][at]
        for role, (first, second) in enumerate(ROLE_FIELDS):
            context = w + leaves[RELATION][at] + roles[1 - role][at]
            entering = pass_.transfer.forward_message(first, context, gates[at, first], norms[at, first])
            moved = pass_.transfer.backward_message(second, leaves[second][at], gates[at, second], norms[at, second])
            outside[first] = entering + moved
            outside[second] = pass_.transfer.forward_message(second, entering + leaves[first][at],
                                                             gates[at, second], norms[at, second])
        for f in range(FIELDS):
            bank = banks[f]
            event, _ = call.leaf_event(bank, evidence, f, padded)
            point_rows = [i for i, (dd, qq) in enumerate(plain) if isinstance(evidence[dd].fields[qq][f], Points)]
            token_rows = sorted(set(range(len(plain))) - set(point_rows))
            if token_rows:
                k = torch.tensor(token_rows, device=device)
                laws.add_tokens(f, bank, d[k], q[k], _token_rows(bank, d[k], q[k], event[d[k], q[k]], outside[f][k]))
            for i in point_rows:
                dd, qq = plain[i]
                points = evidence[dd].fields[qq][f].points
                if not points:
                    continue
                pd = torch.full((len(points),), dd, device=device)
                pq = torch.full((len(points),), qq, device=device)
                masses = _point_masses(bank, pd, pq, points, outside[f][i].expand(len(points), -1))
                laws.add_points(f, pd, pq, points, masses)
    for program in inputs.programs:
        if program is not None:
            _program_posterior(pass_, program, weight, gates, norms, laws, padded)
    return Posterior(pass_.forward.log_evidence, laws.laws[RELATION], laws.laws[1:], call.no_relation)

def _program_posterior(pass_, program, weight, gates, norms, laws: _Laws, padded) -> None:
    """Value masses of every entry of one slot program (the program terms of `Derivatives`)."""
    call, slot, evidence = pass_.call, program.slot, pass_.evidence
    banks = pass_.conditioned.banks
    parts = pass_.inputs.arms["programs"].of(slot)
    rows = program.row_documents
    context = weight[torch.tensor(rows, device=call.device), slot]  # [rows, S]
    relation, roles = parts["relation"], parts["roles"]
    outsides = {}
    if program.entries[0]:
        owners = [row for row, _, _ in program.entries[0]]
        outsides[RELATION] = [(program.entries[0], 1, context[owners] + roles[0][owners] + roles[1][owners])]
    for segment, (first, second) in zip((1, 2), ROLE_FIELDS):
        entries = program.entries[segment]
        if not entries:
            continue
        owners = [row for row, _, _ in entries]
        cells = torch.tensor([rows[row] * call.slots + slot for row in owners], device=call.device)
        root = context[owners] + relation[owners] + roles[2 - segment][owners]
        entering = pass_.transfer.forward_message(first, root, gates[cells, first], norms[cells, first])
        moved = pass_.transfer.backward_message(second, parts["ends"][segment - 1], gates[cells, second],
                                                norms[cells, second])
        end_outside = pass_.transfer.forward_message(second, entering + parts["starts"][segment - 1],
                                                     gates[cells, second], norms[cells, second])
        outsides[first] = [(entries, 1, entering + moved)]
        outsides[second] = [(entries, 2, end_outside)]
    for f, groups in outsides.items():
        bank = banks[f]
        event, _ = pass_.call.leaf_event(bank, evidence, f, padded)
        for entries, side, outside in groups:
            for i, entry in enumerate(entries):
                d = rows[entry[0]]
                _add_entry(call, laws, bank, f, d, slot, entry[side], event, outside[i])

def _add_entry(call, laws: _Laws, bank, field, d, q, spec, event, outside) -> None:
    device = call.device
    dt = torch.tensor([d], device=device)
    qt = torch.tensor([q], device=device)
    kind = spec[0]
    if kind in ("point", "set"):
        points = (spec[1],) if kind == "point" else spec[1]
        if points:
            pd = dt.expand(len(points))
            pq = qt.expand(len(points))
            laws.add_points(field, pd, pq, points, _point_masses(bank, pd, pq, points, outside.expand(len(points), -1)))
        return
    score = bank.score()[d, q]
    if kind == "plain":
        values = event[d, q]
    elif kind == "value":
        values = torch.full_like(score, NEG_INF)
        values[spec[1]] = score[spec[1]]
    elif kind == "except":
        values = score.clone()
        values[list(spec[1])] = NEG_INF
    elif kind == "except_points":
        law = bank.byte_law.cell_rows(dt, qt)[0].clone()
        for point in spec[1]:
            law[point.token, point.byte] = NEG_INF
        tokens = _token_rows(bank, dt, qt, (score + log_sum(law, -1)).unsqueeze(0), outside.unsqueeze(0))[0]
        # Each token's mass over its remaining bytes, by the byte law restricted to them.
        share = law - finite(log_sum(law, -1, keepdim=True))
        cell = laws.laws[field][d, q]
        laws.laws[field][d, q] = log_add(cell, tokens.unsqueeze(-1) + share)
        return
    else:
        raise ValueError(f"unknown leaf {kind}")
    laws.add_tokens(field, bank, dt, qt, _token_rows(bank, dt, qt, values.unsqueeze(0), outside.unsqueeze(0)))
