"""Slot ownership and the soft state of each annotation field."""

from dataclasses import dataclass, replace

import torch

from dre.head.revealed_endpoints import EndpointAliases, RevealedEndpointCache, RevealedMoment


@dataclass(frozen=True)
class SlotLayout:
    """Physical slots and their document ownership. ``-1`` marks padding slots."""

    slot_document: torch.Tensor  # [B, Q], document within its row or -1
    document_index: torch.Tensor  # [B, Q], index in BatchLayout or -1
    logical_id: torch.Tensor  # [B, Q], stable slot ID or -1
    slot_valid: torch.Tensor  # [B, Q]
    first: torch.Tensor  # [B, Q], first source token
    last: torch.Tensor  # [B, Q], last source token, inclusive
    prefix_counts: tuple[int, ...] | None = None  # one-document rows with logical IDs 0..count-1

    @classmethod
    def from_rows(cls, rows, batch_layout, slots_per_row=None, device=None):
        batch, tokens = batch_layout.batch, batch_layout.tokens
        q = max((len(row) for row in rows), default=0) if slots_per_row is None else slots_per_row
        if len(rows) != batch or any(len(row) > q for row in rows):
            raise ValueError("slot rows do not fit the batch layout")
        device = batch_layout.document_start.device if device is None else device
        document = torch.full((batch, q), -1, dtype=torch.long)
        global_document = document.clone()
        logical = document.clone()
        first = torch.zeros((batch, q), dtype=torch.long)
        last = torch.full((batch, q), tokens - 1, dtype=torch.long)
        document_starts = batch_layout.document_start.tolist()
        document_ends = batch_layout.document_end.tolist()
        for row, slots in enumerate(rows):
            for index, (doc, slot_id) in enumerate(slots):
                if not 0 <= doc < len(batch_layout.documents_per_row[row]):
                    raise ValueError("slot names a missing document")
                document[row, index] = doc
                logical[row, index] = slot_id
                global_index = sum(map(len, batch_layout.documents_per_row[:row])) + doc
                global_document[row, index] = global_index
                first[row, index] = document_starts[global_index]
                last[row, index] = document_ends[global_index]
        return cls(*(value.to(device) for value in (document, global_document, logical, document >= 0, first, last)))

    @classmethod
    def from_counts(cls, counts, batch_layout):
        """Prefix slots for the one-document rows used by the reverse process."""
        positions = torch.arange(max(counts, default=0), device=batch_layout.document_start.device)
        numbers = torch.tensor(counts, device=positions.device)
        valid = positions < numbers[:, None]
        rows = torch.arange(len(counts), device=positions.device)[:, None]
        return cls(torch.zeros_like(valid, dtype=torch.long).masked_fill_(~valid, -1),
                   rows.expand_as(valid).masked_fill(~valid, -1),
                   positions.expand_as(valid).masked_fill(~valid, -1), valid,
                   batch_layout.document_start[:, None].expand_as(valid).masked_fill(~valid, 0),
                   batch_layout.document_end[:, None].expand_as(valid).masked_fill(~valid, batch_layout.tokens - 1),
                   tuple(counts))

    def token_outside(self, tokens: int) -> torch.Tensor:
        positions = torch.arange(tokens, device=self.first.device).view(1, 1, -1)
        outside = (positions < self.first.unsqueeze(-1)) | (positions > self.last.unsqueeze(-1))
        return outside.masked_fill(~self.slot_valid.unsqueeze(-1), False)

    def slot_adjacency(self) -> torch.Tensor:
        same = self.slot_document[:, :, None] == self.slot_document[:, None, :]
        eye = torch.eye(self.slot_document.shape[1], dtype=torch.bool, device=self.slot_document.device)
        return same & ~eye & self.slot_valid[:, :, None] & self.slot_valid[:, None, :]


@dataclass(frozen=True)
class SourceSupport:
    """Per-document mapping of legal token/byte aliases to canonical raw boundaries."""

    alias: torch.Tensor  # [D, T, C], canonical boundary index or -1
    boundary_counts: torch.Tensor  # [D], positive boundaries (NONE is at count)
    document_rows: torch.Tensor  # [D]
    document_starts: torch.Tensor  # [D]
    document_ends: torch.Tensor  # [D], inclusive
    byte_classes: int
    tokens: int
    endpoint_aliases: EndpointAliases | None = None

    def __post_init__(self):
        if self.endpoint_aliases is None:
            object.__setattr__(self, "endpoint_aliases",
                               EndpointAliases.from_dense(self.alias, self.boundary_counts, self.alias.device))

    def select_documents(self, take, layout):
        """Take or repeat document rows while retaining their canonical boundary addresses."""
        return replace(self, alias=take(self.alias), boundary_counts=take(self.boundary_counts),
                       document_rows=layout.document_rows, document_starts=layout.document_start,
                       document_ends=layout.document_end,
                       endpoint_aliases=replace(self.endpoint_aliases,
                                                first_boundary=take(self.endpoint_aliases.first_boundary)))

    @classmethod
    def from_layout(cls, layout, token_offsets, byte_classes=None, device=None, valid_offsets=None):
        """Build from row-shaped raw covers and, for UTF-8, their legal byte offsets."""
        max_bytes = max((end - start + 1 for row in token_offsets for start, end in row), default=1)
        classes = max_bytes if byte_classes is None else byte_classes
        if classes < max_bytes:
            raise ValueError("byte_classes removes legal byte offsets")
        aliases = torch.full((layout.document_count, layout.tokens, classes), -1, dtype=torch.long)
        device = layout.document_start.device if device is None else device
        counts, rows, starts, ends = [], [], [], []
        doc_index = 0
        for row, lengths in enumerate(layout.documents_per_row):
            first = 0
            for length in lengths:
                last = first + length - 1
                covers = token_offsets[row][first:last + 1]
                offsets = [range(end - start + 1) for start, end in covers] if valid_offsets is None else valid_offsets[row][first:last + 1]
                boundaries = sorted({start + offset for (start, _), legal in zip(covers, offsets) for offset in legal})
                lookup = {value: index for index, value in enumerate(boundaries)}
                for token, ((start, end), legal) in enumerate(zip(covers, offsets), first):
                    for offset in legal:
                        aliases[doc_index, token, offset] = lookup[start + offset]
                counts.append(len(boundaries))
                rows.append(row)
                starts.append(first)
                ends.append(last)
                first = last + 1
                doc_index += 1
        return cls(aliases.to(device), torch.tensor(counts, dtype=torch.long, device=device),
                   torch.tensor(rows, dtype=torch.long, device=device),
                   torch.tensor(starts, dtype=torch.long, device=device),
                   torch.tensor(ends, dtype=torch.long, device=device), classes, layout.tokens,
                   EndpointAliases.from_dense(aliases, counts, device))

    def boundary_alias(self, width: int | None = None) -> torch.Tensor:
        """Circuit map [D, local token width incl. NONE, C], -1 for no alias."""
        width = self.tokens + 1 if width is None else width
        result = torch.full((self.alias.shape[0], width, self.byte_classes), -1,
                            dtype=torch.long, device=self.alias.device)
        for doc, (start, end) in enumerate(zip(self.document_starts.tolist(), self.document_ends.tolist())):
            length = end - start + 1
            result[doc, :length] = self.alias[doc, start:end + 1]
        result[:, width - 1, 0] = self.boundary_counts
        return result
    def byte_outside(self, layout, *, starts_only=False) -> torch.Tensor:
        """Illegal source bytes [B,T+1,C]; starts exclude every alias of the final boundary."""
        batch = layout.batch
        outside = torch.ones(batch, self.tokens + 1, self.byte_classes,
                             dtype=torch.bool, device=self.alias.device)
        for doc, (row, start, end) in enumerate(zip(
                self.document_rows.tolist(), self.document_starts.tolist(), self.document_ends.tolist())):
            aliases = self.alias[doc, start:end + 1]
            outside[row, start:end + 1] = aliases < 0
            if starts_only:
                outside[row, start:end + 1] |= aliases == self.boundary_counts[doc] - 1
        outside[:, self.tokens, 0] = False
        return outside


def _conditional_log_weights(values, finite):
    """Normalize on a nonempty support without reintroducing a common log offset."""
    has_mass = finite.any(-1, keepdim=True)
    # log_softmax subtracts the row maximum before its normalization correction.
    masked = values.masked_fill(~finite, -torch.inf).masked_fill(~has_mass, 0)
    normalised = masked.log_softmax(-1)
    return torch.where(finite, normalised, values).masked_fill(~has_mass, -torch.inf)


@dataclass
class SoftMask:
    """Previous-call marginal values used as revisable soft inputs (D2, D3)."""

    relation: torch.Tensor  # [B,Q,R]
    evidence_relation: torch.Tensor  # [B,Q,R], log marginal
    token: torch.Tensor  # [B,Q,4,T+1]
    byte: torch.Tensor  # [B,Q,4,C]
    inactive: torch.Tensor  # [B,Q,4]
    endpoint_interactions: torch.Tensor  # [B,Q,4,ceil(sqrt(H))]
    evidence_canonical: torch.Tensor  # [B,Q,4,M], positive boundaries + -inf for inactive
    entropy: torch.Tensor  # [B,Q,5]
    present: torch.Tensor  # [B,Q,5], each field can have its own prior-call law
    end_key: torch.Tensor | None = None  # [B,Q,2], canonical start used for each end; -1 absent
    end_estimated: torch.Tensor | None = None  # [B,Q,2], start sampled rather than held

    def __post_init__(self):
        shape = (*self.present.shape[:2], 2)
        if self.end_key is None:
            self.end_key = self.present.new_full(shape, -1, dtype=torch.long)
        if self.end_estimated is None:
            self.end_estimated = self.present.new_zeros(shape, dtype=torch.bool)

    @staticmethod
    def fill(name):
        """Value for missing rows and slots; a missing start key is not boundary zero."""
        if name == "end_key":
            return -1
        return -torch.inf if name.startswith("evidence_") else 0

    @classmethod
    def from_marginals(cls, relation_log, alias_log, canonical_log, support: SourceSupport,
                       layout: SlotLayout, offset_features: torch.Tensor, source_values: torch.Tensor,
                       *, end_key=None, end_estimated=None, positive_log=None):
        """Create revisable input marginals from row-shaped endpoint alias laws."""
        relation_log, alias_log, canonical_log = (value.detach() for value in (relation_log, alias_log, canonical_log))
        if positive_log is not None:
            positive_log = positive_log.detach()
        offset_features, source_values = offset_features.detach(), source_values.detach()
        batch, queries, labels = relation_log.shape
        tokens, classes = support.tokens, support.byte_classes
        if alias_log.shape not in ((batch, queries, 4, tokens, classes),
                                   (batch, queries, 4, tokens + 1, classes)):
            raise ValueError("alias marginals must have shape [B,Q,4,T,C] or [B,Q,4,T+1,C]")
        valid = layout.slot_valid.unsqueeze(-1)
        probability = alias_log.exp()
        if positive_log is not None:
            probability[..., 1::2, :, :] *= positive_log.exp()[..., None, None, None]
        probability.masked_fill_(~valid[..., None, None], 0.)
        token = probability.sum(-1)
        counts = support.boundary_counts[layout.document_index.clamp_min(0)][:, :, None, None].expand(-1, -1, 4, 1)
        if token.shape[-1] == tokens:
            none_mass = canonical_log.gather(-1, counts).exp()
            if positive_log is not None:
                none_mass[..., 1::2, :] *= positive_log.exp()[..., None, None]
            none_mass.masked_fill_(~valid.unsqueeze(-1), 0.)
            token = torch.cat((token, none_mass), -1)
        # Positive NONE sits at (token=tokens, byte=0), matching FieldState.revealed_inputs (S1/D3, H200).
        byte = probability[..., :tokens, :].sum(-2)
        byte[..., 0] += token[..., tokens]
        rank = int(source_values.shape[-1] ** 0.5 + 0.999999)
        token_values = source_values[:, :tokens, :rank][:, None, :, None, :]
        offsets = offset_features[:classes, :rank]
        alias_probability = probability[..., :tokens, :]
        basis = token_values * offsets[None, None, None, :, :]
        interactions = torch.einsum("bqftc,bqtcr->bqfr", alias_probability,
                                    basis.expand(batch, queries, tokens, classes, rank))
        inactive_at = counts + 1
        inactive = canonical_log.gather(-1, inactive_at).squeeze(-1).exp().masked_fill(~valid, 0.)
        inactive_column = (torch.arange(canonical_log.shape[-1], device=canonical_log.device) == inactive_at)
        evidence = canonical_log.masked_fill(inactive_column & valid.unsqueeze(-1), -torch.inf)
        evidence = _conditional_log_weights(evidence, torch.isfinite(evidence))
        full_log = canonical_log
        if positive_log is not None:
            full_log = canonical_log.clone()
            ends = canonical_log[..., 1::2, :]
            full_log[..., 1::2, :] = torch.where(inactive_column[..., 1::2, :],
                                                  ends, ends + positive_log[..., None, None])
        endpoint_entropy = -(full_log.exp() * full_log.masked_fill(~torch.isfinite(full_log), 0)).sum(-1)
        relation = relation_log.exp()
        entropy_relation = -(relation * relation_log.masked_fill(~torch.isfinite(relation_log), 0)).sum(-1)
        entropy = torch.cat((entropy_relation.unsqueeze(-1), endpoint_entropy), -1)
        present = layout.slot_valid.unsqueeze(-1).expand(-1, -1, 5).clone()
        if positive_log is not None:
            present[..., 2::2] &= (end_key >= 0) | positive_log.isneginf().unsqueeze(-1)
        return cls(relation, relation_log, token, byte, inactive, interactions,
                   evidence, entropy, present, end_key, end_estimated)


def soft_evidence_factors(soft: SoftMask, lambda_: torch.Tensor, kappa: torch.Tensor,
                          relation_legal: torch.Tensor, endpoint_legal: torch.Tensor,
                          revealed: torch.Tensor, no_relation: int):
    """Post-leaf log factors ``[B,Q,R]``, ``[4,B,Q,M]`` (D3, H146/H156).

    With alpha = visibility * softplus(raw kappa), positive relation identities are
    centered on their conditional law; endpoints on their unnormalized positive law.
    This contributes relation presence once, not again through each endpoint.
    The circuit applies these *after* Eq. (10)'s leaf normalization (extra adaptation).
    """
    batch, queries, labels = soft.relation.shape
    if lambda_.shape != (batch, queries, 5) or soft.present.shape != lambda_.shape or kappa.shape != (2,):
        raise ValueError("soft evidence strengths have the wrong shape")

    def evidence_logs(log_mass, legal):
        finite = torch.isfinite(log_mass) & legal
        has_mass = finite.any(-1, keepdim=True)
        zero = torch.isneginf(log_mass) & legal
        row_min = log_mass.masked_fill(~finite, torch.inf).amin(-1, keepdim=True)
        row_min = torch.where(has_mass, row_min, torch.zeros_like(row_min))
        floor = row_min - log_mass.new_tensor(2.0).log()
        invalid = (legal & ~finite & ~zero).any(-1, keepdim=True)
        invalid = invalid | (zero.any(-1, keepdim=True) & has_mass &
                             ((floor == row_min) | ~torch.isfinite(floor)))
        values = log_mass.masked_fill(~finite, 0)
        values = torch.where(zero & has_mass, floor, values)
        return values, finite, has_mass, invalid

    def log_total(values, finite):
        has_mass = finite.any(-1, keepdim=True)
        # Empty supports get a finite dummy row, keeping their unused gradients finite.
        values = values.masked_fill(~finite, -torch.inf)
        values = torch.where(has_mass, values, torch.zeros_like(values))
        return torch.logsumexp(values, -1, keepdim=True).masked_fill(~has_mass, 0)

    def renyi_shift(values, finite, alpha):
        safe = values.masked_fill(~finite, 0)
        return log_total(safe + safe * alpha, finite) - log_total(safe, finite)

    relation_log, finite, has_mass, invalid = evidence_logs(soft.evidence_relation, relation_legal)
    positive = relation_legal & (torch.arange(labels, device=relation_log.device) != no_relation)
    active = soft.present[..., :1].bool() & ~revealed[..., :1].bool() & positive.any(-1, keepdim=True)
    alpha = lambda_[..., :1] * kappa[0]
    weighted = alpha * relation_log
    invalid = invalid | ~has_mass | (relation_legal & ~torch.isfinite(weighted)).any(-1, keepdim=True)
    finite_positive = finite & positive
    conditional = _conditional_log_weights(relation_log, finite_positive)
    center = renyi_shift(conditional, finite_positive, alpha)
    relation_factor = weighted - torch.where(positive, center, torch.zeros_like(center))
    relation_factor = relation_factor.masked_fill(~(relation_legal & active), 0)
    relation_factor = relation_factor.masked_fill(relation_legal & active & invalid, torch.nan)

    endpoint_factors = []
    for field in range(4):
        legal = endpoint_legal[:, :, field]
        log_mass, finite, has_mass, invalid = evidence_logs(soft.evidence_canonical[:, :, field], legal)
        alpha = lambda_[..., field + 1:field + 2] * kappa[1]
        active = soft.present[..., field + 1:field + 2].bool() & ~revealed[..., field + 1:field + 2].bool()
        weighted = alpha * log_mass
        invalid = invalid | (legal & ~torch.isfinite(weighted)).any(-1, keepdim=True)
        factor = weighted - renyi_shift(log_mass, finite, alpha)
        factor = factor.masked_fill(~(legal & active & has_mass), 0)
        endpoint_factors.append(factor.masked_fill(legal & active & invalid, torch.nan))
    return relation_factor, torch.stack(endpoint_factors)


@dataclass
class FieldState:
    """Revealed/supplied values and the prior call's soft marginals."""

    values: torch.Tensor  # [B,Q,5], canonical IDs; -1 hidden
    supplied: torch.Tensor  # [B,Q,5] bool, fixed user constraints
    soft: SoftMask | None = None

    @property
    def revealed(self):
        return self.values >= 0

    def validate(self, layout: SlotLayout):
        if self.values.shape != self.supplied.shape or self.values.shape[:2] != layout.slot_valid.shape or self.values.shape[-1] != 5:
            raise ValueError("field state must be [B,Q,5]")
        if (self.supplied & ~self.revealed).any():
            raise ValueError("supplied fields need exact values")
        if ((self.revealed | self.supplied) & ~layout.slot_valid.unsqueeze(-1)).any():
            raise ValueError("padding slots cannot hold fields")

    def revealed_inputs(self, support: SourceSupport, labels: int, no_relation: int,
                        source_values: torch.Tensor, offset_features: torch.Tensor, *,
                        cache: RevealedEndpointCache | None = None):
        """Return relation one-hot, endpoint token/byte masses and joint endpoint moments."""
        batch, queries, _ = self.values.shape
        tokens, classes = support.tokens, support.byte_classes
        relation = source_values.new_zeros(batch, queries, labels)
        known_relation = self.revealed[..., 0]
        relation.scatter_(-1, self.values[..., :1].clamp_min(0), known_relation.unsqueeze(-1).to(relation.dtype))
        endpoint_token = source_values.new_zeros(batch, queries, 4, tokens + 1)
        endpoint_byte = source_values.new_zeros(batch, queries, 4, classes)
        inactive = source_values.new_zeros(batch, queries, 4)
        rank = int(source_values.shape[-1] ** 0.5 + 0.999999)
        endpoint_interactions = source_values.new_zeros(batch, queries, 4, rank)
        if support.boundary_counts.numel() == 0:
            return relation, endpoint_token, endpoint_byte, inactive, endpoint_interactions

        values = self.values[..., 1:]
        documents = self._layout.document_index.clamp_min(0)
        counts = support.boundary_counts[documents].unsqueeze(-1)
        none = values == counts
        endpoint_token[..., tokens] = none
        endpoint_byte[..., 0] = none
        inactive = (values == counts + 1).to(source_values.dtype)
        entries = ((values >= 0) & (values < counts)).nonzero()
        if not entries.numel():
            return relation, endpoint_token, endpoint_byte, inactive, endpoint_interactions

        rows, slots, fields = entries.unbind(-1)
        aliases = support.endpoint_aliases
        keys = aliases.first_boundary[documents[rows, slots]] + values[rows, slots, fields]
        sorted_keys, order = keys.sort(stable=True)
        unique, occurrences = sorted_keys.unique_consecutive(return_counts=True)
        source_rows = rows[order[occurrences.cumsum(0) - occurrences]]
        if cache is None:
            cache = RevealedEndpointCache(source_values, offset_features, aliases)
        revealed = cache.for_tensors(source_values, offset_features, aliases)
        revealed.fill(aliases, unique, source_rows, source_values, offset_features, tokens, classes, rank)

        at, owner, alias_count = aliases.points(keys)
        token, byte = aliases.token[at], aliases.byte[at]
        output = ((rows * queries + slots) * 4 + fields)[owner]
        token_mass, byte_mass = revealed.marginals[at].unbind(-1)
        endpoint_token.flatten().scatter_reduce_(0, output * (tokens + 1) + token, token_mass, reduce="amax")
        endpoint_byte.flatten().scatter_reduce_(0, output * classes + byte, byte_mass, reduce="amax")
        moments = revealed.moments[keys]
        if torch.is_grad_enabled() and (source_values.requires_grad or offset_features.requires_grad):
            probability = source_values.new_ones(owner.numel()) / alias_count[owner]
            moments = RevealedMoment.apply(moments, source_values, offset_features, rows, owner, token, byte, probability)
        endpoint_interactions[rows, slots, fields] = moments
        return relation, endpoint_token, endpoint_byte, inactive, endpoint_interactions

    def bind_layout(self, layout: SlotLayout):
        self._layout = layout
        self.validate(layout)
        return self
