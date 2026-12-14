"""The circuit's trained parameters and the gathering of one denoiser call's head outputs into a
`ChainCall` (`ChainCircuit`, `ChainCircuit::call_with_gates`, `rust/crates/dre-relations/src/chain_circuit.rs:32-1192`,
and `EndpointLayout`, `chain_endpoints.rs`).

The head works on physical rows `[B, Q]` of slots and `[B, T+1]` source positions (NONE at `T`).
The circuit works per chain document: a document's slots in row order, padded to the widest
document's slot count by repeating its last slot (never reached), and its own token axis of
`width = longest document + 1` values (tokens from 0, then positive NONE; inactive is `width`).
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from dre.circuit.call import ChainCall
from dre.circuit.evidence import RELATION, ChainEvidence, Point, Points, TupleSet, Values
from dre.circuit.log_space import split_shift, take_rows

EDGES = 5


@dataclass(frozen=True)
class ChainDocument:
    """One document of the call: its row, its first and last token, its slots in chain order."""

    row: int
    first: int
    last: int
    slots: tuple[int, ...]

    @property
    def length(self) -> int:
        return self.last - self.first + 1


@dataclass
class HeadOutputs:
    """What the head produces at every call for all `Q` slots of each row (`HeadOutputs`)."""

    relations: torch.Tensor  # [R, H] encoded relation definitions
    relation_log_potential: torch.Tensor  # [B, Q, R], EMPTY at no_relation included
    endpoint_log_potential: list[torch.Tensor]  # 4 × [B, Q, T+1]
    byte_queries: torch.Tensor  # [4, B, Q, C]
    byte_source: torch.Tensor  # [B, T+1, C]
    transition_log_gates: torch.Tensor  # [B, Q, G, G]
    initial_log_gates: torch.Tensor  # [B, Q, G]
    no_relation: int
    #: soft evidence κλ log m: relation `[B, Q, R]` and canonical endpoint factors `[4, B, Q, M]`
    relation_soft: torch.Tensor | None = None
    canonical: torch.Tensor | None = None
    end_band: torch.Tensor | None = None  # [B, T, W] shared interval logits
    end_prior: torch.Tensor | None = None  # [B, 2, T+1] unary score to replace
    end_tail: torch.Tensor | None = None  # [2] learned score beyond W
    end_feedback_key: torch.Tensor | None = None  # [B, Q, 2] canonical start keys
    end_strength: torch.Tensor | None = None  # [2] interval strengths


def position_features(positions: int, hidden: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """Sinusoidal features of local positions `[positions, hidden]` (`pointer::position_features`)."""
    position = torch.arange(positions, dtype=torch.float64, device=device).unsqueeze(1)
    channel = torch.arange(hidden, device=device)
    angle = position / torch.pow(torch.tensor(10000.0, dtype=torch.float64), (2 * (channel // 2)).double() / hidden)
    return torch.where(channel % 2 == 0, angle.sin(), angle.cos()).to(dtype)


class ChainCircuit(nn.Module):
    """Intrinsic ω (log ρ and the five log W, trained by Eq. (9) flows, not by gradient) and the
    neural leaf projections (Codpula S2 Eq. (10), (11))."""

    def __init__(self, hidden: int, states: int, gate_groups: int):
        super().__init__()
        if states % gate_groups:
            raise ValueError("gate groups must divide the states")
        self.hidden, self.states, self.gate_groups = hidden, states, gate_groups
        uniform = -math.log(states)
        self.initial = nn.Parameter(torch.full((states,), uniform), requires_grad=False)
        self.transition = nn.Parameter(torch.full((EDGES, states, states), uniform), requires_grad=False)
        # H149: gate-logit residuals for the four edges inside a slot; zero at start.
        self.transition_gate_delta = nn.Linear(hidden, (EDGES - 1) * gate_groups * gate_groups)
        nn.init.zeros_(self.transition_gate_delta.weight)
        nn.init.zeros_(self.transition_gate_delta.bias)
        small = 0.01 / math.sqrt(hidden)
        self.relation_projection = nn.Linear(hidden, states, bias=False)
        self.endpoint_projection = nn.ModuleList(nn.Linear(hidden, states, bias=False) for _ in range(4))
        for layer in [self.relation_projection, *self.endpoint_projection]:
            nn.init.normal_(layer.weight, 0.0, small)
        # H149 extra adaptation: local source position and token features jointly shape π.
        self.endpoint_position_hidden = nn.Linear(2 * hidden, hidden)
        self.endpoint_position_out = nn.ModuleList(nn.Linear(hidden, states, bias=False) for _ in range(4))
        for layer in self.endpoint_position_out:
            nn.init.zeros_(layer.weight)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """Fill every parameter from `weights("denoiser.chain_circuit.")`; Burn stores a linear weight
        as `[inputs, outputs]`, PyTorch as `[outputs, inputs]`."""
        own = dict(self.named_parameters())
        if set(tensors) != set(own):
            raise KeyError(f"parameter names differ: missing {sorted(set(own) - set(tensors))}, "
                           f"extra {sorted(set(tensors) - set(own))}")
        with torch.no_grad():
            for name, value in tensors.items():
                target = own[name]
                if name.endswith(".weight"):
                    value = value.T
                if tuple(value.shape) != tuple(target.shape):
                    raise ValueError(f"{name}: snapshot {tuple(value.shape)}, module {tuple(target.shape)}")
                target.copy_(value)

    # ---- per call -----------------------------------------------------------------------------
    def edge_log_gates(self, hidden: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        """H149 log gates `[B, Q, 5, G, G]`: the shared affine plus a residual on edges 1–4."""
        batch, queries, groups, _ = shared.shape
        residual = self.transition_gate_delta(hidden).reshape(batch, queries, EDGES - 1, groups, groups)
        # A common offset in either affine must cancel before adding the other one's contrasts.
        shared = split_shift(shared)[0].unsqueeze(2)
        return torch.cat([shared, shared + split_shift(residual)[0]], 2)

    def tables(self, values: torch.Tensor, relations: torch.Tensor, documents: list[ChainDocument]) -> list[torch.Tensor]:
        """log π of every field: relation `[1, R, S]`, endpoints `[D, width, S]` (`project_tables`)."""
        width = max((document.length for document in documents), default=0) + 1
        index, padding = source_indices(documents, values.shape[1], width, values.device)
        local = values.reshape(-1, values.shape[-1])[index].reshape(len(documents), width, -1)
        local = local.masked_fill(padding.unsqueeze(-1), 0.0)
        positions = torch.cat([position_features(width - 1, self.hidden, local.dtype, local.device),
                               local.new_zeros(1, self.hidden)])
        positions = positions.unsqueeze(0).expand(len(documents), -1, -1).masked_fill(padding.unsqueeze(-1), 0.0)
        positioned = functional.gelu(self.endpoint_position_hidden(torch.cat([local, positions], -1)))
        endpoints = [(projection(local) + out(positioned)).masked_fill(padding.unsqueeze(-1), float("-inf"))
                     for projection, out in zip(self.endpoint_projection, self.endpoint_position_out)]
        return [self.relation_projection(relations).unsqueeze(0)] + endpoints

    def call(self, heads: HeadOutputs, values: torch.Tensor, byte_outside: torch.Tensor,
             documents: list[ChainDocument], slot_hidden: torch.Tensor,
             boundary_alias: torch.Tensor | None = None, boundary_alias_host=None) -> ChainCall:
        """One circuit call of every document (`call_with_slot_hidden`, `call_with_gates`).

        `values` `[B, T+1, H]` source features, `byte_outside` `[B, T+1, C]` illegal byte offsets,
        `slot_hidden` `[B, Q, H]` the head's slot features for the edge residuals, `boundary_alias`
        `[D, width, C]` the raw boundary index of every (token, byte) of each document (−1 none).
        """
        batch, queries, _ = heads.relation_log_potential.shape
        physical = values.shape[1]
        counts = [len(document.slots) for document in documents]
        slots = max(counts, default=0)
        width = max((document.length for document in documents), default=0) + 1
        device = values.device
        flat = torch.tensor([document.row * queries + document.slots[min(k, len(document.slots) - 1)]
                             if document.slots else 0 for document in documents for k in range(slots)],
                            dtype=torch.long, device=device)
        empty_documents = torch.tensor([not document.slots for document in documents], dtype=torch.bool, device=device)

        def gather(tensor, fill):
            rest = tensor.shape[2:]
            out = tensor.reshape(batch * queries, *rest)[flat].reshape(len(documents), slots, *rest)
            return out.masked_fill(empty_documents.reshape(-1, *[1] * (out.dim() - 1)), fill)

        index, padding = source_indices(documents, physical, width, device)
        tokens = index - torch.tensor([document.row * physical for document in documents], device=device).repeat_interleave(width)
        tokens = tokens.reshape(len(documents), 1, width)

        def gather_endpoint(potential):
            rows = gather(potential, float("-inf"))  # [D, Qm, T+1]
            out = torch.gather(rows, 2, tokens.expand(-1, slots, -1))
            return out.masked_fill(padding.unsqueeze(1), float("-inf"))

        source = heads.byte_source.reshape(batch * physical, -1)[index].reshape(len(documents), width, -1)
        outside = byte_outside.reshape(batch * physical, -1)[index].reshape(len(documents), width, -1)
        outside = outside | padding.unsqueeze(-1) | empty_documents.reshape(-1, 1, 1)
        gates = gather(self.edge_log_gates(slot_hidden, heads.transition_log_gates), 0.0)
        if queries == 0:
            initial = heads.initial_log_gates.new_zeros((len(documents), self.gate_groups))
        else:
            first = torch.tensor([document.row * queries + (document.slots[0] if document.slots else 0)
                                  for document in documents], dtype=torch.long, device=device)
            initial = heads.initial_log_gates.reshape(batch * queries, -1)[first]
            initial = initial.masked_fill(empty_documents.unsqueeze(-1), 0.0)
        soft = None
        if heads.relation_soft is not None:
            soft = [gather(heads.relation_soft, 0.0)] + [values.new_zeros(len(documents), slots, width) for _ in range(4)]
        band = heads.end_band
        if band is not None:
            band = take_rows(functional.pad(band, (0, 0, 0, 1)).reshape(batch * physical, -1), index)
            band = band.reshape(len(documents), width, -1)
        prior = heads.end_prior
        if prior is not None:
            prior = take_rows(prior.transpose(1, 2).reshape(batch * physical, 2), index)
            prior = prior.reshape(len(documents), width, 2).transpose(1, 2)
        return ChainCall(
            counts=counts,
            potentials=[gather(heads.relation_log_potential, float("-inf"))]
            + [gather_endpoint(p) for p in heads.endpoint_log_potential],
            tables=self.tables(values, heads.relations, documents),
            gates=gates,
            initial_gates=initial.repeat_interleave(self.states // self.gate_groups, -1),
            log_initial=self.initial.detach(), log_transition=self.transition.detach(),
            groups=self.gate_groups, no_relation=heads.no_relation,
            byte_query=torch.stack([gather(query, 0.0) for query in heads.byte_queries]),
            byte_source=source, byte_outside=outside, soft=soft,
            canonical=None if heads.canonical is None else torch.stack([gather(c, 0.0) for c in heads.canonical]),
            canonical_alias=boundary_alias,
            canonical_alias_host=boundary_alias_host, end_band=band, end_prior=prior,
            end_tail=heads.end_tail, end_strength=heads.end_strength,
            end_feedback_key=None if heads.end_feedback_key is None else gather(heads.end_feedback_key, -1),
        )


def source_indices(documents: list[ChainDocument], physical: int, width: int, device):
    """Flat `[B·(T+1)]` index of each document's compact token `[D·width]` and its padding `[D, width]`
    (`EndpointLayout::source_indices`): tokens, then NONE at `width − 1`; positions past the
    document's length address NONE and are padding."""
    index, padding = [], []
    for document in documents:
        for token in range(width):
            real = token < document.length
            index.append(document.row * physical + (document.first + token if real else physical - 1))
            padding.append(not real and token + 1 != width)
    return (torch.tensor(index, dtype=torch.long, device=device),
            torch.tensor(padding, dtype=torch.bool, device=device).reshape(len(documents), width))


# ---- coordinates ------------------------------------------------------------------------------


def local_token(document: ChainDocument, physical: int, width: int, token: int) -> int | None:
    """A physical endpoint token in the document's compact axis (`EndpointLayout::local_token`)."""
    if token == physical:
        return width  # inactive
    if token == physical - 1:
        return width - 1  # NONE
    local = token - document.first
    return local if 0 <= local < document.length else None


def compact_evidence(evidence: list[ChainEvidence], documents: list[ChainDocument], physical: int) -> list[ChainEvidence]:
    """Physical-coordinate evidence in each document's compact coordinates (`EndpointLayout::evidence`).
    Values outside the document are dropped."""
    width = max(document.length for document in documents) + 1

    def point(document, value):
        token = local_token(document, physical, width, value.token)
        return None if token is None else Point(token, value.byte)

    def pairs(document, values):
        out = [(point(document, a), point(document, b)) for a, b in values]
        return tuple(pair for pair in out if pair[0] is not None and pair[1] is not None)

    def sets(document, values):
        out = []
        for tuple_set in values:
            subjects, objects = pairs(document, tuple_set.subjects), pairs(document, tuple_set.objects)
            if subjects and objects:
                out.append(TupleSet(tuple_set.relations, subjects, objects))
        return out

    def field(document, index, value):
        if index == RELATION:
            return value
        if isinstance(value, Values):
            tokens = (local_token(document, physical, width, t) for t in value.values)
            return Values(tuple(t for t in tokens if t is not None))
        if isinstance(value, Points):
            return Points(tuple(p for p in (point(document, v) for v in value.points) if p is not None))
        return value

    out = []
    for document, own in zip(documents, evidence):
        out.append(ChainEvidence(
            fields=[[field(document, f, value) for f, value in enumerate(fields)] for fields in own.fields],
            absent=sets(document, own.absent),
            slot_absent=[sets(document, values) for values in own.slot_absent],
            supplied_endpoint_mentions=None if own.supplied_endpoint_mentions is None
            else pairs(document, own.supplied_endpoint_mentions),
            slot_endpoint_pairs=[[None if p is None else pairs(document, p) for p in roles]
                                 for roles in own.slot_endpoint_pairs],
        ))
    return out


def to_rows(values: torch.Tensor, documents: list[ChainDocument], batch: int, queries: int, fill: float) -> torch.Tensor:
    """Chain-layout `[D, Qm, ...]` back to head rows `[B, Q, ...]`; slots of no document hold `fill`
    (`ChainCall::to_rows_with_fill`)."""
    rest = values.shape[2:]
    out = values.new_full((batch * queries, *rest), fill)
    source = [d * values.shape[1] + k for d, document in enumerate(documents) for k in range(len(document.slots))]
    target = [document.row * queries + slot for document in documents for slot in document.slots]
    if source:
        out[torch.tensor(target, device=values.device)] = values.reshape(-1, *rest)[torch.tensor(source, device=values.device)]
    return out.reshape(batch, queries, *rest)


def endpoints_to_rows(values: torch.Tensor, documents: list[ChainDocument], batch: int, queries: int,
                      physical: int, fill: float) -> torch.Tensor:
    """Endpoint laws `[D, Qm, width, ...]` back to physical rows `[B, Q, T+1, ...]` (`EndpointLayout::unpack`)."""
    width = values.shape[2]
    rest = values.shape[3:]
    # Reverse calls have one prefix of slots per row and already use physical token width.
    if width == physical and values.shape[:2] == (batch, queries) and len(documents) == batch and all(
            d == doc.row and doc.first == 0 and doc.slots == tuple(range(len(doc.slots)))
            for d, doc in enumerate(documents)):
        live = torch.arange(queries, device=values.device) < torch.tensor(
            [len(doc.slots) for doc in documents], device=values.device).unsqueeze(1)
        tokens = torch.arange(width, device=values.device)
        source = (tokens <= torch.tensor([doc.last for doc in documents], device=values.device).unsqueeze(1)) | (tokens == width - 1)
        return values.masked_fill(~(live[:, :, None] & source[:, None, :]).reshape(batch, queries, width, *([1] * len(rest))), fill)
    out = values.new_full((batch, queries, physical, *rest), fill)
    addresses, sources = [], []
    for d, doc in enumerate(documents):
        for k, slot in enumerate(doc.slots):
            addresses.extend((doc.row, slot, t) for t in range(doc.first, doc.last + 1))
            addresses.append((doc.row, slot, physical - 1))
            sources.extend((d, k, t) for t in range(doc.length))
            sources.append((d, k, width - 1))
    if addresses:
        target = torch.tensor(addresses, device=values.device).unbind(1)
        source = torch.tensor(sources, device=values.device).unbind(1)
        out[target] = values[source]
    return out
