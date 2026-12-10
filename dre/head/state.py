"""Slot ownership and the soft state of each annotation field."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SlotLayout:
    """Physical slots and their document ownership. ``-1`` marks padding slots."""

    slot_document: torch.Tensor  # [B, Q], document within its row or -1
    document_index: torch.Tensor  # [B, Q], index in BatchLayout or -1
    logical_id: torch.Tensor  # [B, Q], stable slot ID or -1
    slot_valid: torch.Tensor  # [B, Q]
    first: torch.Tensor  # [B, Q], first source token
    last: torch.Tensor  # [B, Q], last source token, inclusive

    @classmethod
    def from_rows(cls, rows, batch_layout, slots_per_row=None, device=None):
        batch, tokens = batch_layout.batch, batch_layout.tokens
        q = max((len(row) for row in rows), default=0) if slots_per_row is None else slots_per_row
        if len(rows) != batch or any(len(row) > q for row in rows):
            raise ValueError("slot rows do not fit the batch layout")
        document = torch.full((batch, q), -1, dtype=torch.long, device=device)
        global_document = document.clone()
        logical = document.clone()
        first = torch.zeros((batch, q), dtype=torch.long, device=device)
        last = torch.full((batch, q), tokens - 1, dtype=torch.long, device=device)
        for row, slots in enumerate(rows):
            for index, (doc, slot_id) in enumerate(slots):
                if not 0 <= doc < len(batch_layout.documents_per_row[row]):
                    raise ValueError("slot names a missing document")
                document[row, index] = doc
                logical[row, index] = slot_id
                global_index = sum(map(len, batch_layout.documents_per_row[:row])) + doc
                global_document[row, index] = global_index
                first[row, index] = batch_layout.document_start[global_index]
                last[row, index] = batch_layout.document_end[sum(map(len, batch_layout.documents_per_row[:row])) + doc]
        return cls(document, global_document, logical, document >= 0, first, last)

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

    @classmethod
    def from_layout(cls, layout, token_offsets, byte_classes=None, device=None):
        """Build from per-token ``(raw_start, raw_end)`` covers, in document order."""
        max_bytes = max((end - start + 1 for row in token_offsets for start, end in row), default=1)
        classes = max_bytes if byte_classes is None else byte_classes
        if classes < max_bytes:
            raise ValueError("byte_classes removes legal byte offsets")
        aliases = torch.full((layout.document_count, layout.tokens, classes), -1, dtype=torch.long, device=device)
        counts, rows, starts, ends = [], [], [], []
        doc_index = 0
        for row, lengths in enumerate(layout.documents_per_row):
            first = 0
            for length in lengths:
                last = first + length - 1
                covers = token_offsets[row][first:last + 1]
                boundaries = sorted({start + offset for start, end in covers for offset in range(end - start + 1)})
                lookup = {value: index for index, value in enumerate(boundaries)}
                for token, (start, end) in enumerate(covers, first):
                    for offset in range(end - start + 1):
                        aliases[doc_index, token, offset] = lookup[start + offset]
                counts.append(len(boundaries))
                rows.append(row)
                starts.append(first)
                ends.append(last)
                first = last + 1
                doc_index += 1
        return cls(aliases, torch.tensor(counts, dtype=torch.long, device=device),
                   torch.tensor(rows, dtype=torch.long, device=device),
                   torch.tensor(starts, dtype=torch.long, device=device),
                   torch.tensor(ends, dtype=torch.long, device=device), classes, layout.tokens)

    def boundary_alias(self, width: int | None = None) -> torch.Tensor:
        """Circuit map [D, local token width incl. NONE, C], -1 for no alias."""
        width = self.tokens + 1 if width is None else width
        result = torch.full((self.alias.shape[0], width, self.byte_classes), -1,
                            dtype=torch.long, device=self.alias.device)
        for doc, (start, end) in enumerate(zip(self.document_starts.tolist(), self.document_ends.tolist())):
            length = end - start + 1
            result[doc, :length] = self.alias[doc, start:end + 1]
        return result
    def byte_outside(self, layout) -> torch.Tensor:
        """Illegal source-byte positions [B,T+1,C]; NONE at T admits byte class zero."""
        batch = layout.batch
        outside = torch.ones(batch, self.tokens + 1, self.byte_classes,
                             dtype=torch.bool, device=self.alias.device)
        for doc, (row, start, end) in enumerate(zip(
                self.document_rows.tolist(), self.document_starts.tolist(), self.document_ends.tolist())):
            length = end - start + 1
            outside[row, start:end + 1] = self.alias[doc, start:end + 1] < 0
        outside[:, self.tokens, 0] = False
        return outside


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
    present: torch.Tensor  # [B,Q]

    @classmethod
    def from_marginals(cls, relation_log, alias_log, canonical_log, support: SourceSupport,
                       layout: SlotLayout, offset_features: torch.Tensor, source_values: torch.Tensor):
        """Create revisable input marginals from row-shaped endpoint alias laws."""
        batch, queries, labels = relation_log.shape
        tokens, classes = support.tokens, support.byte_classes
        if alias_log.shape not in ((batch, queries, 4, tokens, classes),
                                   (batch, queries, 4, tokens + 1, classes)):
            raise ValueError("alias marginals must have shape [B,Q,4,T,C] or [B,Q,4,T+1,C]")
        probability = alias_log.exp()
        token = probability.sum(-1)
        if token.shape[-1] == tokens:
            none_mass = canonical_log.new_zeros(batch, queries, 4, 1)
            for row in range(batch):
                for query in range(queries):
                    doc = int(layout.document_index[row, query])
                    if doc >= 0:
                        count = int(support.boundary_counts[doc])
                        none_mass[row, query] = canonical_log[row, query, :, count:count + 1].exp()
            token = torch.cat((token, none_mass), -1)
        byte = probability[..., :tokens, :].sum(-2)
        rank = int(source_values.shape[-1] ** 0.5 + 0.999999)
        token_values = source_values[:, :tokens, :rank][:, None, :, None, :]
        offsets = offset_features[:classes, :rank]
        alias_probability = probability[..., :tokens, :]
        basis = token_values * offsets[None, None, None, :, :]
        interactions = torch.einsum("bqftc,bqtcr->bqfr", alias_probability,
                                    basis.expand(batch, queries, tokens, classes, rank))
        inactive = canonical_log.new_zeros(batch, queries, 4)
        endpoint_entropy = canonical_log.new_zeros(batch, queries, 4)
        evidence = canonical_log.clone()
        for row in range(batch):
            for query in range(queries):
                doc = int(layout.document_index[row, query])
                if doc >= 0:
                    inactive_index = int(support.boundary_counts[doc]) + 1
                    inactive[row, query] = canonical_log[row, query, :, inactive_index].exp()
                    evidence[row, query, :, inactive_index] = -torch.inf
        endpoint_entropy = -(canonical_log.exp() * canonical_log.masked_fill(
            ~torch.isfinite(canonical_log), 0)).sum(-1)
        relation = relation_log.exp()
        entropy_relation = -(relation * relation_log.masked_fill(~torch.isfinite(relation_log), 0)).sum(-1)
        entropy = torch.cat((entropy_relation.unsqueeze(-1), endpoint_entropy), -1)
        return cls(relation, relation_log, token, byte, inactive, interactions,
                   evidence, entropy, layout.slot_valid)


def soft_evidence_factors(soft: SoftMask, lambda_: torch.Tensor, kappa: torch.Tensor,
                          relation_legal: torch.Tensor, endpoint_legal: torch.Tensor,
                          revealed: torch.Tensor, no_relation: int):
    """Return post-potential soft log factors (Rust `soft_evidence_factors`, D3).

    Positive relation identities and positive endpoint boundaries are centered by the
    log-partition change; relation presence is therefore contributed once. Legal zeros
    receive a finite floor so a later call can revise them.
    """
    batch, queries, labels = soft.relation.shape
    if lambda_.shape != (batch, queries, 5) or kappa.numel() != 2:
        raise ValueError("soft evidence strengths have the wrong shape")

    def safe_logs(log_mass, legal):
        finite = torch.isfinite(log_mass) & legal
        has_mass = finite.any(-1, keepdim=True)
        floor = log_mass.masked_fill(~finite, torch.inf).amin(-1, keepdim=True) - torch.log(
            log_mass.new_tensor(2.0))
        floor = torch.where(has_mass, floor, torch.zeros_like(floor))
        return torch.where(finite, log_mass, torch.where(legal & has_mass, floor, torch.zeros_like(log_mass))), finite

    relation_log, relation_finite = safe_logs(soft.evidence_relation, relation_legal)
    class_ids = torch.arange(labels, device=relation_log.device)
    positive = relation_legal & (class_ids != no_relation).view(1, 1, -1)
    has_positive = (relation_finite & positive).any(-1, keepdim=True)
    relation_active = soft.present.unsqueeze(-1) & ~revealed[..., :1].bool() & has_positive
    relation_alpha = lambda_[..., :1] * kappa[0]
    positive_finite = relation_finite & positive
    positive_log = relation_log.masked_fill(~positive_finite, -torch.inf)
    normalizer = torch.logsumexp(positive_log, -1, keepdim=True)
    normalizer = torch.where(has_positive, normalizer, torch.zeros_like(normalizer))
    conditional = torch.where(positive_finite, positive_log - normalizer, torch.zeros_like(positive_log))
    center = torch.logsumexp((1 + relation_alpha) * conditional, -1, keepdim=True)
    relation_factor = relation_alpha * relation_log - torch.where(positive, center, torch.zeros_like(center))
    relation_factor = torch.where(relation_legal & relation_active, relation_factor, torch.zeros_like(relation_factor))

    endpoint_logs, endpoint_legal_parts = soft.evidence_canonical, endpoint_legal
    endpoint_factors = []
    for field in range(4):
        legal = endpoint_legal_parts[:, :, field]
        log_mass, finite = safe_logs(endpoint_logs[:, :, field], legal)
        has_mass = finite.any(-1, keepdim=True)
        alpha = lambda_[..., field + 1:field + 2] * kappa[1]
        active = soft.present.unsqueeze(-1) & ~revealed[..., field + 1:field + 2].bool() & has_mass
        positive_log = log_mass.masked_fill(~finite, -torch.inf)
        normalizer = torch.logsumexp(positive_log, -1, keepdim=True)
        normalizer = torch.where(has_mass, normalizer, torch.zeros_like(normalizer))
        conditional = torch.where(finite, positive_log - normalizer, torch.zeros_like(positive_log))
        center = torch.logsumexp((1 + alpha) * conditional, -1, keepdim=True)
        factor = alpha * log_mass - center
        endpoint_factors.append(torch.where(legal & active, factor, torch.zeros_like(factor)))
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
                        source_values: torch.Tensor, offset_features: torch.Tensor):
        """Return relation one-hot, endpoint token/byte masses and joint endpoint moments."""
        batch, queries, _ = self.values.shape
        tokens, classes = support.tokens, support.byte_classes
        relation = torch.zeros(batch, queries, labels, device=self.values.device, dtype=torch.float32)
        known_relation = self.revealed[..., 0]
        relation.scatter_(-1, self.values[..., :1].clamp_min(0), known_relation.unsqueeze(-1).float())
        endpoint_token = torch.zeros(batch, queries, 4, tokens + 1, device=self.values.device)
        endpoint_byte = torch.zeros(batch, queries, 4, classes, device=self.values.device)
        inactive = torch.zeros(batch, queries, 4, device=self.values.device)
        rank = int(source_values.shape[-1] ** 0.5 + 0.999999)
        endpoint_interactions = torch.zeros(batch, queries, 4, rank, device=self.values.device)
        aliases = support.alias
        for row in range(batch):
            for query in range(queries):
                doc = int(self._layout.document_index[row, query])
                if doc < 0:
                    continue
                count = int(support.boundary_counts[doc])
                for field in range(4):
                    value = int(self.values[row, query, field + 1])
                    if value < 0:
                        continue
                    if value == count + 1:
                        inactive[row, query, field] = 1
                    elif value == count:
                        endpoint_token[row, query, field, tokens] = 1
                        endpoint_byte[row, query, field, 0] = 1
                    else:
                        hits = aliases[doc] == value
                        amount = hits.sum().clamp_min(1)
                        endpoint_token[row, query, field, :tokens] = hits.sum(-1).float() / amount
                        endpoint_byte[row, query, field] = hits.sum(0).float() / amount
                        basis = source_values[row, :tokens, :rank, None] * offset_features[None, :classes, :rank]
                        endpoint_interactions[row, query, field] = torch.einsum("tc,tcr->r", hits.float() / amount, basis)
        return relation, endpoint_token, endpoint_byte, inactive, endpoint_interactions

    def bind_layout(self, layout: SlotLayout):
        self._layout = layout
        self.validate(layout)
        return self
