"""Queries of the same joint the likelihood uses: posterior laws, marginals, canonical laws, slot
queries and exact draws (`rust/crates/dre-relations/src/chain_queries.rs`, `chain_likelihood.rs`).

Posteriors are formed by an explicit backward sweep in log space, so a legal value keeps its log
mass however far below the floating range it lies (`swept_log_posteriors`,
`chain_likelihood.rs:595`). Queries carry no gradient: the Rust queries run on a detached call.
"""

from dataclasses import dataclass, field
from functools import partial
from itertools import groupby, islice

import torch

from dre.circuit import programs
from dre.circuit.call import ChainCall, Conditioned, Forward, Inputs, point_set_leaves
from dre.circuit.draws import categorical
from dre.circuit.evidence import FIELDS, RELATION, ChainEvidence, Hidden, Point, Points, Values
from dre.circuit.graph_sweep import detached_sweeps
from dre.circuit.log_space import (NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum, segment_log_sum,
                                   segment_offsets, split_shift)
from dre.circuit.transfer import Gates, Transfer, backward_slot

ROLE_FIELDS = ((1, 2), (3, 4))


@dataclass
class ConditionPass:
    """One evidence list's sweeps under a condition (`ConditionPass`, `chain_queries.rs:19`)."""

    call: ChainCall
    evidence: list[ChainEvidence]
    condition: list[ChainEvidence]
    conditioned: Conditioned
    transfer: Transfer
    gated: Gates
    inputs: Inputs
    forward: Forward
    #: Relative messages entering and leaving the root `[D, Q, S]`, and their combined offset `[D, Q]`.
    entry: torch.Tensor
    after: torch.Tensor
    outside_scale: torch.Tensor
    _count_relation: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)


@dataclass
class Posterior:
    """Log posterior laws in chain layout (`EvidencePosterior`)."""

    log_evidence: torch.Tensor  # [D]
    log_relation: torch.Tensor  # [D, Q, R], EMPTY at no_relation
    log_aliases: list[torch.Tensor]  # 4 × [D, Q, V, C]
    no_relation: int
    end_key: torch.Tensor | None = None  # [D, Q, 2], -1 where no conditional law is available
    end_estimated: torch.Tensor | None = None  # sampled internally, rather than held or requested

    def positive_aliases(self) -> list[torch.Tensor]:
        """Rows in the positive branch's mass units, even if the end law is key-conditional."""
        if self.end_key is None:
            return self.log_aliases
        relation = self.log_relation.clone()
        relation[..., self.no_relation] = NEG_INF
        positive = log_sum(relation, -1)
        return [aliases if field % 2 == 0 else aliases + torch.where(
            self.end_key[..., field // 2] >= 0, positive, 0.)[..., None, None]
                for field, aliases in enumerate(self.log_aliases)]

    def log_tokens(self) -> list[torch.Tensor]:
        return [log_sum(aliases, -1) for aliases in self.log_aliases]

    def log_empty(self) -> torch.Tensor:
        return self.log_relation[:, :, self.no_relation]


@dataclass
class FieldMarginals:
    """Probabilities: relation `[D, Q, R]`, endpoints `4 × [D, Q, V + 1]` (tokens, positive NONE,
    inactive), EMPTY `[D, Q]`, log evidence `[D]` (`FieldMarginals`)."""

    relation: torch.Tensor
    endpoints: list[torch.Tensor]
    empty: torch.Tensor
    log_evidence: torch.Tensor


@torch.no_grad()
def condition_pass(call: ChainCall, condition: list[ChainEvidence], evidence: list[ChainEvidence] | None = None,
                   boundary: tuple[torch.Tensor, torch.Tensor] | None = None) -> ConditionPass:
    """Forward and backward sweep of `evidence` (default: the condition itself) under `condition`."""
    call = call.detached()
    evidence = condition if evidence is None else evidence
    conditioned = call.conditioned(condition)
    transfer = call.transfer()
    gated = transfer.gated(call.gates)
    inputs = call.inputs(evidence, conditioned, transfer, gated)
    return _sweep(call, condition, evidence, conditioned, transfer, gated, inputs, boundary)


def _sweep(call, condition, evidence, conditioned, transfer, gated, inputs, boundary):
    documents, slots, states = call.documents, call.slots, call.states
    if not slots:
        forward = call.forward(inputs, transfer, gated, boundary=boundary)
        empty = call.gates.new_empty(documents, 0, states)
        return ConditionPass(call, evidence, condition, conditioned, transfer, gated, inputs, forward, empty,
                             empty, forward.log_evidence.new_empty(documents, 0))
    x, start_shift, emission = call._start_forward(inputs, None, boundary)
    end = call.gates.new_zeros(documents, states) if boundary is None else boundary[1]
    beta, end_shift = split_shift(end)
    pads = call.padded()

    replay = detached_sweeps(transfer, x, beta, gated, emission, pads)
    if replay is None:
        entry, out, shifts = call._walk_forward(transfer, gated, pads, x, start_shift, emission)
        axes = (gated.log[:, :, 0], gated.norm[:, :, 0], emission, pads)
        move = partial(transfer.backward_message, 0)
        after, end_scales = [beta], [end_shift]
        for gate, norm, local, pad in reversed(tuple(zip(*(axis.unbind(1)[1:] for axis in axes), strict=True))):
            beta, scale = backward_slot(move, beta, gate, norm, local, pad)
            after.append(beta)
            end_scales.append(scale)
        outside = torch.stack(after[::-1], 1)
    else:
        messages, first, first_scale = replay
        entry = [x, *messages.entry.unbind(0)]
        out = [first, *messages.out.unbind(0)]
        shifts = [start_shift, first_scale, *messages.forward_scale.flatten(0, 1).unbind(0)]
        end_scales = [end_shift, *reversed(messages.backward_scale.unbind(0))]
        outside = torch.cat((messages.preceding.unsqueeze(1), messages.after.transpose(0, 1)), 1)
    forward = call._finish_forward(entry, out, shifts, emission, boundary)
    entry_scale = torch.stack(shifts[:-1], 1).cumsum(1, dtype=torch.float64)[:, ::2]
    after_scale = torch.stack(end_scales, 1).cumsum(1, dtype=torch.float64).flip((1,))
    return ConditionPass(call, evidence, condition, conditioned, transfer, gated, inputs, forward,
                         torch.stack(entry, 1), outside, entry_scale + after_scale)


def root_weight(pass_: ConditionPass) -> torch.Tensor:
    """Relative outside weight divided by the partition at that same root."""
    weight = pass_.entry + pass_.after
    local_total = log_sum(weight + pass_.forward.emission, -1, keepdim=True)
    return (weight - finite(local_total)).masked_fill(local_total.isneginf(), NEG_INF)


def _table_rows(bank, d, t) -> torch.Tensor:
    """log π rows `[E, S]` of value `t` in document `d`."""
    return bank.table[d if bank.table.shape[0] > 1 else torch.zeros_like(d), t]


def _point_masses(bank, d, q, t, b, outside) -> torch.Tensor:
    """Posterior log mass of single points with outside messages `[P, S]`:
    ψ(t) + soft(t) + log p(b|t) + log Σ_z e^{o(z)} π(t, z) / n(z)."""
    law = bank.byte_law.rows(d, q, t).gather(1, b.unsqueeze(1)).squeeze(1)
    return bank.score()[d, q, t] + law + log_sum(outside + _table_rows(bank, d, t) - finite(bank.normaliser[d, q]), -1)


def _token_rows(bank, d, q, events, outside, documents) -> torch.Tensor:
    """Posterior log mass of every value `[E, V]` of event rows `[E, V]` with outside messages `[E, S]`:
    one product with each entry's own document table (`log_product_masses`)."""
    weights = outside - finite(bank.normaliser[d, q])
    if bank.table.shape[0] == 1:
        return events + log_product(weights.unsqueeze(0), bank.table.transpose(1, 2))[0]
    groups = {}
    for row, document in enumerate(documents):
        groups.setdefault(document, []).append(row)
    order = torch.tensor([row for document in sorted(groups) for row in groups[document]], device=d.device)
    start = 0
    out = torch.empty_like(events)
    for document in sorted(groups):
        end = start + len(groups[document])
        at = order[start:end]
        start = end
        table = bank.table[document if bank.table.shape[0] > 1 else 0].T.unsqueeze(0)  # [1, S, V]
        out[at] = log_product(weights[at].unsqueeze(0), table)[0]
    return events + out


class _Laws:
    """Accumulates value log masses: relation `[D, Q, R]`, endpoint aliases `[D, Q, V, C]`."""

    def __init__(self, laws: list[torch.Tensor]):
        self.laws = laws

    def add_tokens(self, field, bank, d, q, tokens, merge=False):
        """Token masses `[E, V]`; an endpoint token's mass spreads over its bytes by the byte law."""
        if field == RELATION:
            values = tokens
        else:
            values = tokens.unsqueeze(-1) + bank.byte_law.cell_rows(d, q)
        self.add_aliases(field, d, q, values, merge)

    def add_aliases(self, field, d, q, values, merge=False):
        law = self.laws[field]
        if not merge:
            law[d, q] = torch.logaddexp(law[d, q], values)
            return
        cells, owner = (d * law.shape[1] + q).unique(return_inverse=True)
        summed = scatter_log_sum(values.flatten(1), owner, len(cells))
        flat = law.flatten(0, 1)
        flat[cells] = torch.logaddexp(flat[cells], summed.reshape(-1, *law.shape[2:]))

    def add_points(self, field, d, q, t, b, masses):
        law = self.laws[field]
        _, slots, tokens, bytes_ = law.shape
        flat = ((d * slots + q) * tokens + t) * bytes_ + b
        cells, owner = flat.unique(return_inverse=True)
        summed = scatter_log_sum(masses.unsqueeze(1), owner, len(cells)).squeeze(1)
        values = law.reshape(-1)
        values[cells] = torch.logaddexp(values[cells], summed)


@torch.no_grad()
def posterior(pass_: ConditionPass) -> Posterior:
    """The relation and alias log laws of the pass's evidence (`swept_log_posteriors`,
    `chain_likelihood.rs:595`). Endpoint masses cover positive facts; the inactive endpoints of
    EMPTY belong to the relation's EMPTY mass."""
    if pass_.call.end_band is not None:
        laws, ends = _keyed_start_laws(pass_)
        _add_keyed_ends(pass_, laws, ends)
    else:
        laws = _posterior_laws(pass_, range(FIELDS))
    return Posterior(pass_.forward.log_evidence, laws[RELATION], laws[1:], pass_.call.no_relation)


@torch.no_grad()
def relation_posterior(pass_: ConditionPass) -> torch.Tensor:
    """Exact relation law, without allocating or contracting endpoint marginals."""
    if pass_._count_relation is None:
        pass_._count_relation = _posterior_laws(pass_, (RELATION,))[RELATION]
    return pass_._count_relation


@torch.no_grad()
def keyed_posterior(pass_: ConditionPass, start_keys=None, generator=None) -> Posterior:
    """Exact relation and start masses; an exact end law at one start key per role.

    A requested key conditions on that start; −1 skips the role, −2 selects a start as if
    no key tensor were given. Use the held start if known, otherwise sample from the positive
    start marginal. Only that sample estimates the marginal end law. The end rows sum to
    one where a key is available. The generator can be shared or one per document.
    """
    call = pass_.call
    shape = (call.documents, call.slots, len(ROLE_FIELDS))
    if start_keys is not None and tuple(start_keys.shape) != shape:
        raise ValueError("one start key per document, slot and role")
    if call.end_band is None:
        law = posterior(pass_)
        law.end_key = torch.full(shape, -1, dtype=torch.long, device=call.device)
        law.end_estimated = torch.zeros_like(law.end_key, dtype=torch.bool)
        return law

    laws, ends = _keyed_start_laws(pass_)
    keys, estimated = _draw_start_keys(pass_, laws, start_keys, generator)
    _add_keyed_ends(pass_, laws, ends, keys)
    totals = []
    for _, end in ROLE_FIELDS:
        total = log_sum(laws[end].flatten(2), -1)
        laws[end].sub_(finite(total)[..., None, None])
        totals.append(total)
    available = torch.stack(totals, -1).isfinite()
    return Posterior(pass_.forward.log_evidence, laws[RELATION], laws[1:], call.no_relation,
                     keys.masked_fill(~available, -1), estimated & available)


def _keyed_start_laws(pass_):
    ends = [[], []]
    laws = _posterior_laws(pass_, (RELATION, 1, 3), ends)
    return laws, ends


def _draw_start_keys(pass_, laws, requested, generator):
    call = pass_.call
    device = call.device
    roles = len(ROLE_FIELDS)
    shape = (call.documents, call.slots, roles)
    wanted = requested.cpu().tolist() if requested is not None else None
    held = [-1] * (call.documents * call.slots * roles)
    unknown = [[], []]
    for d, count in enumerate(call.counts):
        for q in range(count):
            for role in range(roles):
                key = -2 if wanted is None else wanted[d][q][role]
                if key == -2:
                    key = call.held_start(pass_.evidence[d], d, q, role)
                    if key is None:
                        unknown[role].append((d, q))
                        continue
                held[(d * call.slots + q) * roles + role] = key
    keys = torch.tensor(held, dtype=torch.long, device=device).reshape(shape)
    estimated = torch.zeros_like(keys, dtype=torch.bool)
    if not any(unknown):
        return keys, estimated

    if isinstance(generator, (list, tuple)):
        # Draw from the same document stream even when the batch's padded slot width changes.
        uniform = torch.empty(shape, dtype=torch.float64, device=device)
        for d, (count, rng) in enumerate(zip(call.counts, generator, strict=True)):
            if count:
                uniform[d, :count] = torch.rand((count, roles), dtype=torch.float64, device=device, generator=rng)
    else:
        uniform = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
    alias = call.canonical_alias.flatten(1)
    for role, (start, _) in enumerate(ROLE_FIELDS):
        if not unknown[role]:
            continue
        d, q = torch.tensor(unknown[role], device=device).unbind(1)
        rows = laws[start].flatten(2)
        point = categorical(rows.flatten(0, 1) if len(d) == call.documents * call.slots else rows[d, q],
                            uniform[d, q, role]).long()
        keys[d, q, role] = alias[d, point.clamp_min(0)].masked_fill(point < 0, -1)
        estimated[d, q, role] = point >= 0
    return keys, estimated


@dataclass
class _EndRows:
    cells: list[tuple[int, int]]
    specs: list[tuple[tuple, tuple]]  # start event, end event (possibly with its key)
    entering: torch.Tensor  # outside mass already transferred to the start state
    starts: torch.Tensor  # start leaf before restricting it to a key


def _posterior_laws(pass_: ConditionPass, fields, keyed_ends=None) -> list[torch.Tensor]:
    # Count and opening feedback can read the same detached pass. Keep the
    # original field contractions and use its relation law for the second read.
    relation = pass_._count_relation
    if relation is not None:
        fields = tuple(field for field in fields if field != RELATION)
        if not fields:
            return [relation]
        pass_._count_relation = None
    wants_relation = RELATION in fields
    wants_endpoints = any(field != RELATION for field in fields)
    call, inputs, evidence = pass_.call, pass_.inputs, pass_.evidence
    documents, slots, states = call.documents, call.slots, call.states
    banks = pass_.conditioned.banks
    device = call.device
    cells = documents * slots
    weight = root_weight(pass_)
    byte_classes = call.byte_source.shape[-1]
    shapes = [(documents, slots, call.classes(RELATION))]
    if wants_endpoints:
        shapes.extend((documents, slots, call.classes(f), byte_classes) for f in range(1, FIELDS))
    laws = _Laws([relation if index == RELATION and relation is not None else
                  torch.full(shape, NEG_INF, dtype=call.dtype, device=device) for index, shape in enumerate(shapes)])
    if slots == 0:
        return laws.laws
    if wants_relation:
        laws.laws[RELATION][:, :, call.no_relation] = log_sum(weight + inputs.empty, -1).masked_fill(call.padded(), NEG_INF)

    program_cells = {(d, program.slot) for program in inputs.programs if program is not None for d in program.documents}
    gates = pass_.gated.expanded().reshape(cells, 5, call.groups, call.groups) if wants_endpoints else None
    norms = pass_.gated.norm.reshape(cells, 5, states)
    leaves = [leaf.reshape(cells, states) for leaf in inputs.leaves]
    roles = [role.reshape(cells, states) for role in inputs.arms["roles"]]
    plain = [(d, q) for d in range(documents) for q in range(call.counts[d]) if (d, q) not in program_cells]
    if plain:
        d, q = torch.tensor(plain, dtype=torch.long, device=device).unbind(1)
        at = d * slots + q
        w = weight.reshape(cells, states)[at]
        outside = [None] * FIELDS
        if wants_relation:
            outside[RELATION] = w + roles[0][at] + roles[1][at]
        for role, (first, second) in enumerate(ROLE_FIELDS):
            if first not in fields:
                continue
            context = w + leaves[RELATION][at] + roles[1 - role][at]
            entering = pass_.transfer.forward_message(first, context, gates[at, first], norms[at, first])
            moved = pass_.transfer.backward_message(second, leaves[second][at], gates[at, second], norms[at, second])
            outside[first] = entering + moved
            if keyed_ends is not None:
                keyed_ends[role].append(_EndRows(plain, [(programs.PLAIN, programs.PLAIN)] * len(plain),
                                                 entering, leaves[first][at]))
            else:
                outside[second] = pass_.transfer.forward_message(second, entering + leaves[first][at],
                                                                 gates[at, second], norms[at, second])
        for f in fields:
            bank = banks[f]
            event = inputs.events[f]
            point_rows = [i for i, (dd, qq) in enumerate(plain) if isinstance(evidence[dd].fields[qq][f], Points)]
            token_rows = sorted(set(range(len(plain))) - set(point_rows))
            if token_rows:
                k = torch.tensor(token_rows, device=device)
                token_documents = [plain[i][0] for i in token_rows]
                laws.add_tokens(f, bank, d[k], q[k], _token_rows(
                    bank, d[k], q[k], event[d[k], q[k]], outside[f][k], token_documents))
            points = [(i, point.token, point.byte) for i in point_rows
                      for point in evidence[plain[i][0]].fields[plain[i][1]][f].points]
            if points:
                owner, t, b = torch.tensor(points, dtype=torch.long, device=device).unbind(1)
                pd, pq = d[owner], q[owner]
                masses = _point_masses(bank, pd, pq, t, b, outside[f][owner])
                laws.add_points(f, pd, pq, t, b, masses)
    for program in inputs.programs:
        if program is not None:
            _program_posterior(pass_, program, weight, gates, norms, laws, fields, keyed_ends)
    return laws.laws


def _program_posterior(pass_, program, weight, gates, norms, laws: _Laws, fields, keyed_ends) -> None:
    """Value masses of every entry of one slot program (the program terms of `Derivatives`)."""
    call, slot = pass_.call, program.slot
    banks = pass_.conditioned.banks
    parts = pass_.inputs.arms["programs"].of(slot)
    rows = program.row_documents
    context = weight[torch.tensor(rows, device=call.device), slot]  # [rows, S]
    relation, roles = parts["relation"], parts["roles"]
    outsides = {}
    if RELATION in fields and program.entries[0]:
        owners = [row for row, _, _ in program.entries[0]]
        outsides[RELATION] = [(program.entries[0], 1, context[owners] + roles[0][owners] + roles[1][owners])]
    for segment, (first, second) in zip((1, 2), ROLE_FIELDS):
        if first not in fields:
            continue
        entries = program.entries[segment]
        if not entries:
            continue
        owners = [row for row, _, _ in entries]
        cells = torch.tensor([rows[row] * call.slots + slot for row in owners], device=call.device)
        root = context[owners] + relation[owners] + roles[2 - segment][owners]
        entering = pass_.transfer.forward_message(first, root, gates[cells, first], norms[cells, first])
        moved = pass_.transfer.backward_message(second, parts["ends"][segment - 1], gates[cells, second],
                                                norms[cells, second])
        outsides[first] = [(entries, 1, entering + moved)]
        start_leaves = parts["starts"][segment - 1]
        if keyed_ends is not None:
            keyed_ends[segment - 1].append(_EndRows([(rows[row], slot) for row in owners],
                                                    [(a, b) for _, a, b in entries], entering, start_leaves))
        else:
            end_outside = pass_.transfer.forward_message(second, entering + start_leaves,
                                                         gates[cells, second], norms[cells, second])
            outsides[second] = [(entries, 2, end_outside)]
    for f, groups in outsides.items():
        bank = banks[f]
        event = pass_.inputs.events[f]
        for entries, side, outside in groups:
            _add_entries(call, laws, bank, f, [rows[entry[0]] for entry in entries],
                         slot, entries, side, event, outside)


def _add_entries(call, laws: _Laws, bank, field, documents, slot, entries, side, event, outside) -> None:
    """Evaluate every entry of a field together, including repeated document/slot cells."""
    device = call.device
    points, tokens, aliases = [], [], []
    for i, entry in enumerate(entries):
        spec = entry[side]
        if spec[0] in ("point", "set"):
            points.extend((i, point.token, point.byte)
                          for point in ((spec[1],) if spec[0] == "point" else spec[1]))
        elif spec[0] == "except_points":
            aliases.append(i)
        else:
            tokens.append(i)
    d = torch.tensor(documents, dtype=torch.long, device=device)
    q = torch.full_like(d, slot)
    if points:
        owner, t, b = torch.tensor(points, dtype=torch.long, device=device).unbind(1)
        pd, pq = d[owner], q[owner]
        masses = _point_masses(bank, pd, pq, t, b, outside[owner])
        laws.add_points(field, pd, pq, t, b, masses)
    if tokens:
        at = torch.tensor(tokens, dtype=torch.long, device=device)
        dt, qt = d[at], q[at]
        values = bank.score()[dt, qt].clone()
        plain, single, included, excluded = [], [], [], []
        for row, i in enumerate(tokens):
            spec = entries[i][side]
            if spec[0] == "plain":
                plain.append(row)
            elif spec[0] == "value":
                single.append(row)
                included.append((row, spec[1]))
            elif spec[0] == "except":
                excluded.extend((row, value) for value in spec[1])
            else:
                raise ValueError(f"unknown leaf {spec[0]}")
        allowed = torch.ones_like(values, dtype=torch.bool)
        if single:
            allowed[torch.tensor(single, device=device)] = False
            row, value = torch.tensor(included, device=device).unbind(1)
            allowed[row, value] = True
        if excluded:
            row, value = torch.tensor(excluded, device=device).unbind(1)
            allowed[row, value] = False
        values = values.masked_fill(~allowed, NEG_INF)
        if plain:
            row = torch.tensor(plain, device=device)
            values[row] = event[dt[row], qt[row]]
        values = _token_rows(bank, dt, qt, values, outside[at], [documents[i] for i in tokens])
        laws.add_tokens(field, bank, dt, qt, values, merge=True)
    if aliases:
        at = torch.tensor(aliases, dtype=torch.long, device=device)
        dt, qt = d[at], q[at]
        law = bank.byte_law.cell_rows(dt, qt).clone()
        excluded = [(row, point.token, point.byte) for row, i in enumerate(aliases) for point in entries[i][side][1]]
        if excluded:
            row, token, byte = torch.tensor(excluded, device=device).unbind(1)
            law[row, token, byte] = NEG_INF
        total = log_sum(law, -1)
        tokens = _token_rows(bank, dt, qt, bank.score()[dt, qt] + total, outside[at], [documents[i] for i in aliases])
        share = law - finite(total).unsqueeze(-1)
        laws.add_aliases(field, dt, qt, tokens.unsqueeze(-1) + share, merge=True)


def _start_at_key(points, kind, members, evidence):
    if kind == "plain":
        return tuple(point for point in points if programs.endpoint_matches(evidence, point))
    if kind in ("point", "set"):
        return tuple(point for point in points if point in members)
    if kind == "value":
        return tuple(point for point in points if point.token in members)
    if kind == "except_points":
        return tuple(point for point in points if point not in members)
    if kind == "except":
        return tuple(point for point in points if point.token not in members)
    raise ValueError(f"unknown start leaf {kind}")


def _end_requests(pass_, rows, role, points, wanted):
    """Expand only the requested keys, or every supported key for the public marginal."""
    call = pass_.call
    start, end = ROLE_FIELDS[role]
    for i, ((d, q), (start_spec, end_spec)) in enumerate(zip(rows.cells, rows.specs)):
        requested = None if wanted is None else wanted[d][q][role]
        if requested is not None and requested < 0:
            continue
        evidence = pass_.evidence[d]
        held = None
        if end_spec[0] == "key":
            _, held, end_spec = end_spec
        else:
            if end_spec == programs.PLAIN:
                end_spec = programs.end_event_spec(evidence.fields[q][end])
            held = call.held_start(evidence, d, q, role)
        if held is not None and held >= 0:
            if requested is None or requested == held:
                yield i, d, q, held, end_spec, None
            continue
        candidates = points.get(d)
        if candidates is None:
            candidates = points[d] = call.key_points(d)
        keys = candidates if requested is None else (requested,)
        kind = start_spec[0]
        members = () if kind == "plain" else (
            (start_spec[1],) if kind in ("point", "value") else set(start_spec[1]))
        start_evidence = evidence.fields[q][start]
        for key in keys:
            aliases = _start_at_key(candidates.get(key, ()), kind, members, start_evidence)
            if aliases:
                yield i, d, q, key, end_spec, aliases


def _add_keyed_ends(pass_, laws, ends, keys=None):
    """Transfer after intersecting each start leaf with its canonical key, then mix end aliases."""
    call = pass_.call
    if not any(ends):
        return
    banks = pass_.conditioned.banks
    keyed = banks[2].keyed
    wanted = None if keys is None else keys.cpu().tolist()
    gates = pass_.gated.expanded()
    norms = pass_.gated.norm
    tokens, bytes_ = call.byte_source.shape[-2:]
    # A row reads a token/state product and emits one alias plane; do not keep all keys' planes.
    row_bytes = call.gates.element_size() * (4 * tokens * (call.states + bytes_)
                                             + call.states * (4 + 2 * call.groups))
    per_tile = max(1, call.program_workspace() // row_bytes)
    points = {}
    output = _Laws(laws)

    def demands():
        for role, groups in enumerate(ends):
            for rows in groups:
                for request in _end_requests(pass_, rows, role, points, wanted):
                    yield role, rows, request

    requests = demands()
    while tile := list(islice(requests, per_tile)):
        d, q = torch.tensor([request[1:3] for _, _, request in tile], device=call.device).unbind(1)
        outside = []
        specs = []
        blocks = []
        offset = 0
        for role, group in groupby(tile, key=lambda item: item[0]):
            start, end = ROLE_FIELDS[role]
            role_start = offset
            for _, same_rows in groupby(group, key=lambda item: id(item[1])):
                entries = list(same_rows)
                rows = entries[0][1]
                requests_at = [request for _, _, request in entries]
                at = torch.tensor([request[0] for request in requests_at], device=call.device)
                starts = rows.starts[at]
                narrowed = [(i, dd, qq, aliases) for i, (_, dd, qq, _, _, aliases) in enumerate(requests_at)
                            if aliases is not None]
                if narrowed:
                    take = torch.tensor([i for i, *_ in narrowed], device=call.device)
                    starts[take] = point_set_leaves(banks[start], [(dd, qq, aliases) for _, dd, qq, aliases in narrowed])
                stop = offset + len(entries)
                dd, qq = d[offset:stop], q[offset:stop]
                outside.append(pass_.transfer.forward_message(end, rows.entering[at] + starts,
                                                             gates[dd, qq, end], norms[dd, qq, end]))
                specs.extend((dd, qq, role, key, spec) for _, dd, qq, key, spec, _ in requests_at)
                offset = stop
            blocks.append((end, slice(role_start, offset)))
        mass = keyed.aliases(specs, outside[0] if len(outside) == 1 else torch.cat(outside),
                             retain=wanted is not None)
        for end, at in blocks:
            output.add_aliases(end, d[at], q[at], mass[at], merge=True)


# ---- marginals --------------------------------------------------------------------------------


@torch.no_grad()
def marginals(call: ChainCall, condition: list[ChainEvidence]) -> FieldMarginals:
    """Probabilities of every field under `condition` (`ChainCall::marginals`, `field_marginals`)."""
    return field_marginals(posterior(condition_pass(call, condition)))


def field_marginals(law: Posterior) -> FieldMarginals:
    empty = law.log_empty().exp()
    return FieldMarginals(
        relation=law.log_relation.exp(),
        endpoints=[torch.cat([log_sum(aliases, -1).exp(), empty.unsqueeze(-1)], -1)
                   for aliases in law.positive_aliases()],
        empty=empty, log_evidence=law.log_evidence,
    )


@dataclass
class CanonicalMarginals:
    """Canonical endpoint laws: per raw boundary, positive NONE, then inactive, as log masses
    (`CanonicalFieldMarginals`, `project_canonical`)."""

    log_relation: torch.Tensor
    log_endpoints: list[torch.Tensor]  # 4 × [D, Q, M + 1]
    log_aliases: list[torch.Tensor]


def canonical_marginals(law: Posterior, alias: torch.Tensor, boundaries: int, no_relation: int) -> CanonicalMarginals:
    """Each canonical boundary's aliases summed in log space (`FieldReference::canonical_log_mass`).

    `alias` `[D, V, C]` is the boundary index of each (token, byte), −1 where it has none;
    `boundaries` counts the boundaries including positive NONE. Index `boundaries` is inactive: the
    relation's EMPTY mass.
    """
    if not bool(torch.isfinite(law.log_evidence).all()):
        raise ValueError("no normalized posterior for nonfinite evidence")
    documents, slots = law.log_relation.shape[:2]
    inactive = law.log_relation[:, :, no_relation]
    endpoints = []
    aliases_by_field = law.positive_aliases()
    flat = alias.flatten(1)
    d, point = (flat >= 0).nonzero(as_tuple=True)
    sorted_index, order = (d * boundaries + flat[d, point]).sort(stable=True)
    offsets = segment_offsets(sorted_index, documents * boundaries)
    d, point = d[order], point[order]
    for aliases in aliases_by_field:
        values = aliases.flatten(2).transpose(1, 2)[d, point]
        canonical = segment_log_sum(values, offsets).reshape(documents, boundaries, slots).transpose(1, 2)
        endpoints.append(torch.cat((canonical, inactive.unsqueeze(-1)), -1))
    return CanonicalMarginals(law.log_relation, endpoints, aliases_by_field)


# ---- slot queries -----------------------------------------------------------------------------


@dataclass
class SlotQuery:
    """One slot of a document under its own evidence and condition (`SlotQuery`)."""

    slot: int
    evidence: list
    condition: list


@dataclass
class SlotRoleQuery:
    """A positive event at a slot with unions of exact (start, end) pairs per role (`SlotRoleQuery`)."""

    slot: int
    relation: int
    pairs: tuple[list, list]


@dataclass
class SlotAnswers:
    """Log Z per document and query, and relation probabilities per law query."""

    log_condition: torch.Tensor
    log_evidence: torch.Tensor
    relation: torch.Tensor


def _query_bytes(call: ChainCall) -> tuple[int, int]:
    """Fixed table scratch and live bytes per plain replacement row, from this call's tensor sizes."""
    element = call.potentials[0].element_size()
    index = torch.iinfo(torch.long).bits // 8
    widths = sum(p.shape[-1] for p in call.potentials)
    states, groups = call.states, call.groups
    tokens, byte_classes = call.byte_source.shape[-2:]
    aliases = tokens * byte_classes
    # One shared table is shifted at a time; the CPU also forms its shifted input before exp.
    table_buffers = 1 if call.device.type == "cuda" else 2
    table = max(t.shape[-2] * t.shape[-1] * element * table_buffers + max(t.shape[-2:]) * element
                for t in call.tables)
    # Picked gates and their normalisers, leaves, both arm tails and outside messages, and the
    # largest grouped contraction (partial product, sum with gates, shifts and exponentials).
    gates = 2 * call.gates.shape[-3] * groups**2 + 5 * states
    messages = 24 * states + 6 * groups * states
    # Potential, event, soft and shifted mass rows, plus the boolean support masks.
    row = element * (gates + messages + 6 * widths + 4 * byte_classes) + 2 * (widths + 5)
    if call.canonical is not None:
        # Four alias-index maps, four canonical rows and one live dense byte tilt. Each tilt
        # can retain base/factors while forming scores, shifts, exponentials and their reduction.
        row += 4 * aliases * index + element * (5 * aliases + 4 * (call.canonical.shape[-1] + tokens + 1))
    return table, row


def _query_chunks(pass_, queries, target_pairs):
    call = pass_.call
    fixed_bytes, row_bytes = _query_bytes(call)
    budget = max(0, call.program_workspace() - fixed_bytes)
    if target_pairs is not None and len(target_pairs) != sum(map(len, queries)):
        raise ValueError("one pair list per replacement query")
    pairs = iter(target_pairs) if target_pairs is not None else None
    for document, row in enumerate(queries):
        own = pass_.condition[document]
        chunk, used = [], 0
        for query in row:
            condition = picked_evidence(own, [query.condition], [query.slot])
            evidence = picked_evidence(own, [query.evidence], [query.slot])
            if pairs is not None:
                for role, role_pairs in enumerate(next(pairs)):
                    if role_pairs is not None:
                        evidence.set_slot_endpoint_pairs(0, role, role_pairs)
            program = programs.picked_program(call, evidence, document=document)
            needed = row_bytes
            if program is not None:
                needed += programs.program_bytes(call, program)
            else:
                needed += programs.point_bytes(call) * sum(
                    len(v.points) for v in evidence.fields[0][1:] if isinstance(v, Points))
            if chunk and used + needed > budget:
                yield document, chunk
                chunk, used = [], 0
            chunk.append((query.slot, condition, evidence, program))
            used += needed
        if chunk:
            yield document, chunk


def _query_chunk(pass_, document, chunk, relation):
    slots, condition, evidence, parts = zip(*chunk)
    slots = torch.tensor(slots, device=pass_.call.device)
    picked = pass_.call.picked_slots(document, slots)
    gated = Gates(pass_.gated.log[document, slots].unsqueeze(1), pass_.gated.norm[document, slots].unsqueeze(1))
    conditioned = picked.conditioned(condition)
    inputs = picked.inputs(evidence, conditioned, pass_.transfer, gated, programs=[programs.join_picked_programs(parts)])
    entry, after = pass_.entry[document, slots], pass_.after[document, slots]
    if relation:
        single = _sweep(picked, condition, evidence, conditioned, pass_.transfer, gated, inputs, (entry, after))
        return _posterior_laws(single, (RELATION,))[RELATION][:, 0].exp()
    emission = log_add(inputs.positive, inputs.empty)[:, 0]
    return pass_.outside_scale[document, slots] + log_sum(entry + emission + after, -1)


def picked_evidence(own: ChainEvidence, fields, slots) -> ChainEvidence:
    """The document's tuple exclusions and supplied mentions with the listed slots' own fields."""
    return ChainEvidence(
        fields=[list(f) for f in fields], absent=list(own.absent),
        slot_absent=[own.absent_at(slot)[len(own.absent):] for slot in slots] if own.slot_absent else [],
        supplied_endpoint_mentions=own.supplied_endpoint_mentions,
        slot_endpoint_pairs=[list(own.slot_endpoint_pairs[slot]) for slot in slots] if own.slot_endpoint_pairs else [],
    )


@torch.no_grad()
def slot_queries(pass_: ConditionPass, log_evidence: list[list[SlotQuery]],
                 laws: list[list[SlotQuery]] = (), target_pairs=None) -> SlotAnswers:
    """Evaluate one slot at a time between its original entry/exit messages.

    Queries share the addressed document's tables and run in workspace-sized chunks.
    The answers are in document, then input order.
    """
    log_condition = pass_.forward.log_evidence
    answers = [_query_chunk(pass_, d, chunk, False)
               for d, chunk in _query_chunks(pass_, log_evidence, target_pairs)] if any(log_evidence) else []
    relation = [_query_chunk(pass_, d, chunk, True)
                for d, chunk in _query_chunks(pass_, laws, None)] if any(laws) else []
    return SlotAnswers(log_condition, torch.cat(answers) if answers else log_condition.new_empty(0),
                       torch.cat(relation) if relation else pass_.call.gates.new_empty(0, pass_.call.classes(RELATION)))


@torch.no_grad()
def role_slot_queries(pass_: ConditionPass, document: int, targets: list[SlotRoleQuery], laws: list[SlotQuery]) -> SlotAnswers:
    """Score exact paired-endpoint unions and relation reveals on one conditioned pass
    (`role_slot_queries`, `chain_queries.rs:461`). The slot's legal support stays part of each event."""
    own = pass_.condition[document]
    queries, pairs = [], []
    for target in targets:
        if target.relation == pass_.call.no_relation:
            raise ValueError("a role query is a positive event")
        condition = list(own.fields[target.slot])
        evidence = list(condition)
        relation = condition[RELATION]
        allowed = isinstance(relation, Hidden) or (isinstance(relation, Values) and target.relation in relation.values)
        evidence[RELATION] = Values((target.relation,) if allowed else ())
        at_slot = []
        for role in range(2):
            first = 2 * role + 1

            def admits(field_index, point):
                value = condition[field_index]
                if isinstance(value, Values):
                    return point.token in value.values
                if isinstance(value, Points):
                    return point in value.points
                return True

            role_pairs = own.endpoint_pairs(target.slot, role)
            supplied = own.supplied_endpoint_mentions
            valid = sorted({pair for pair in target.pairs[role]
                            if admits(first, pair[0]) and admits(first + 1, pair[1])
                            and (role_pairs is None or pair in role_pairs) and (supplied is None or pair in supplied)})
            starts = sorted({pair[0] for pair in valid})
            ends = sorted({pair[1] for pair in valid})
            if valid and len(starts) * len(ends) == len(valid):
                evidence[first], evidence[first + 1] = Points(tuple(starts)), Points(tuple(ends))
                at_slot.append(None)
            else:
                at_slot.append(valid)
        queries.append(SlotQuery(target.slot, evidence, condition))
        pairs.append(at_slot)
    before = [[] for _ in range(document)]
    return slot_queries(pass_, [*before, queries], [*before, laws], pairs)


class ProposalSource:
    """Canonical boundary IDs and their exact token/byte events on the sampler's host side."""

    def __init__(self, alias, points=None):
        self.alias = None if alias is None else torch.as_tensor(alias, device='cpu')
        self.points = points if points is not None else []
        if points is None and self.alias is not None:
            for own in self.alias.tolist():
                grouped = {}
                for token, offsets in enumerate(own):
                    for byte, boundary in enumerate(offsets):
                        if boundary >= 0:
                            grouped.setdefault(boundary, []).append(Point(token, byte))
                self.points.append({value: tuple(aliases) for value, aliases in grouped.items()})

    def draws(self, samples, width, no_relation):
        """Pad the sampler's host output and look up all endpoint IDs in one operation."""
        addresses = [(row, slot) for row, own in enumerate(samples) for slot in range(len(own.facts))]
        values = torch.full((len(samples), width, FIELDS), -1, dtype=torch.long)
        if not addresses:
            return values
        rows, slots = torch.tensor(addresses).unbind(1)
        relations = torch.tensor([fact[0] for own in samples for fact in own.facts])
        values[rows, slots, 0] = relations
        if self.alias is not None:
            coords = torch.tensor([[(p.token, p.byte) for p in points]
                                   for own in samples for points in own.endpoints])
            # EMPTY's dummy coordinates are outside the positive endpoint axis.
            tokens, bytes_ = coords.unbind(-1)
            tokens = tokens.masked_fill(relations[:, None] == no_relation, 0)
            bytes_ = bytes_.masked_fill(relations[:, None] == no_relation, 0)
            alias_row = rows[:, None] if self.alias.shape[0] > 1 else torch.zeros_like(rows[:, None])
            endpoints = self.alias[alias_row, tokens, bytes_]
            inactive = self.alias[alias_row, -1, 0] + 1
            values[rows, slots, 1:] = torch.where(relations[:, None] == no_relation, inactive, endpoints)
        return values

    def events(self, row, values, raw_points, endpoint_classes, empty, mask=None):
        """Canonical evidence for selected fields of one draw; preserve alias ordering."""
        points = self.points[row if len(self.points) > 1 else 0] if self.points else {}
        return [
            None if mask is not None and not mask[field] else
            Values((value,)) if field == RELATION else
            Values((endpoint_classes,)) if empty else
            Points(points.get(value, (raw_points[field - 1],)))
            for field, value in enumerate(values)
        ]


def proposal_log_probabilities(relation: torch.Tensor, endpoints: torch.Tensor, drawn: torch.Tensor) -> torch.Tensor:
    """Log masses of canonical proposals, including EMPTY's inactive endpoints."""
    relation = relation.gather(-1, drawn[..., :1].clamp_min(0))
    endpoints = endpoints.gather(-1, drawn[..., 1:].clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.cat((relation, endpoints), -1)
