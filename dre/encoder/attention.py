"""The two attention operators of the encoder.

`LocalAttention`: each position reads the positions of its own document within `radius` positions
(`rust/crates/dre-attention/src/layer.rs`, reference note `docs/references/local_attention.md`).

`LocalGlobalRelaySparse`: the same window plus 16 summary positions (relays) per document
(`rust/crates/dre-attention/src/relay.rs`, reference note `docs/references/relay_attention.md`). The relays
first read their whole document and themselves; the caller writes that update to the relay streams; the
source positions then read their window and the freshly written relays of their own document in one softmax.

The mathematics is that of the Rust kernels (`attention_kernel.rs`, `relay_attention_kernel.rs`) and their
oracles (`oracle.rs`); here it is ordinary PyTorch with automatic gradients. Attention and relay keys never
leave the document, also when several documents share a row.

Implementation: the window is computed in query blocks of `2 * radius` positions, each reading the
`4 * radius` keys around it, so scores are linear in the row length. The relays of the documents of one
row are laid side by side (`_Documents`), so every relay read is one masked matrix product per row.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from dre.layout import BatchLayout

#: Largest distance in positions between a query and a source key (`LOCAL_ATTENTION_RADIUS`,
#: `rust/crates/dre-attention/src/lib.rs`).
LOCAL_ATTENTION_RADIUS = 24
#: Base of the rotary frequencies: Burn's `RotaryEncodingConfig` default (burn-nn 0.22.1, `rope_encoding.rs`),
#: which `layer.rs` uses.
ROTARY_BASE = 10000.0


def _linear(width: int) -> nn.Linear:
    return nn.Linear(width, width)


def _load_linears(module: nn.Module, names: tuple[str, ...], tensors: dict[str, torch.Tensor]) -> None:
    """Fill the named linears from Burn's tensors: Burn keeps a weight as `[inputs, outputs]`."""
    expected = {f"{name}.{part}" for name in names for part in ("weight", "bias")}
    if set(tensors) != expected:
        raise KeyError(f"snapshot tensors {sorted(tensors)} differ from {sorted(expected)}")
    with torch.no_grad():
        for name in names:
            linear = getattr(module, name)
            weight, bias = tensors[f"{name}.weight"], tensors[f"{name}.bias"]
            if tuple(weight.shape) != (linear.in_features, linear.out_features):
                raise ValueError(f"{name}.weight has shape {tuple(weight.shape)}, expected [inputs, outputs]")
            if tuple(bias.shape) != (linear.out_features,):
                raise ValueError(f"{name}.bias has shape {tuple(bias.shape)}")
            linear.weight.copy_(weight.t())
            linear.bias.copy_(bias)


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """`[N, L, d]` to `[N, heads, L, d / heads]`."""
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    """`[N, heads, L, w]` to `[N, L, heads * w]`."""
    return x.transpose(1, 2).flatten(2)


def _rotate(q: torch.Tensor, k: torch.Tensor, layout: BatchLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """Adjacent-pair rotary transform at document-local positions; zero at padding.

    `rotate_document_sources` (`layer.rs`) and `rotary.rs`: channel pair `(2i, 2i + 1)` at position `p` turns by
    `p * θ_i`, `θ_i = 1 / exp(ln(base) * 2i / width)` as Burn computes it (the logarithm taken in 32-bit).
    """
    width = q.shape[-1]
    exponent = torch.arange(0, width, 2, dtype=q.dtype, device=q.device) / width
    theta = torch.exp(exponent * torch.tensor(ROTARY_BASE, dtype=torch.float32).log().item()).reciprocal()
    angle = layout.position_ids.to(q.dtype)[:, None, :, None] * theta
    cosine, sine = angle.cos(), angle.sin()
    real = layout.valid[:, None, :, :] > 0

    def turn(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        turned = torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), dim=-1).flatten(-2)
        return turned.masked_fill(~real, 0.0)

    return turn(q), turn(k)


def _softmax(scores: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Softmax over the allowed keys; a row without any allowed key (padding) gets zero weights.

    Such a row is normalised over its unmasked scores first and zeroed after, so no `NaN` enters the gradient.
    """
    has_key = allowed.any(dim=-1, keepdim=True)
    weights = torch.softmax(scores.masked_fill(~allowed & has_key, float("-inf")), dim=-1)
    return weights.masked_fill(~has_key, 0.0)


class _Window:
    """Each query's keys within `radius` positions in its own document, in blocks of `2 * radius` queries."""

    def __init__(self, layout: BatchLayout, radius: int):
        tokens = layout.tokens
        self.tokens, self.radius = tokens, radius
        self.block = max(2 * radius, 1)
        self.blocks = -(-tokens // self.block)
        self.span = self.block + 2 * radius
        device = layout.doc_start.device
        query = torch.arange(self.blocks * self.block, device=device).view(self.blocks, self.block, 1)
        key = (torch.arange(self.blocks, device=device) * self.block - radius).view(-1, 1, 1) \
            + torch.arange(self.span, device=device)
        near = (query - key).abs() <= radius
        start, end = self.per_query(layout.doc_start, 1), self.per_query(layout.doc_end, 0)
        #: `[B, 1, blocks, block, span]` query and key in the same document, at most `radius` apart.
        self.allowed = near & (key >= start) & (key <= end)

    def per_query(self, x: torch.Tensor, fill) -> torch.Tensor:
        """`[B, T]` to `[B, 1, blocks, block, 1]`, the positions past the row filled with `fill`."""
        return F.pad(x, (0, self.blocks * self.block - self.tokens), value=fill).view(
            -1, 1, self.blocks, self.block, 1)

    def queries(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, H, T, w]` to `[B, H, blocks, block, w]`."""
        batch, heads, _, width = x.shape
        return F.pad(x, (0, 0, 0, self.blocks * self.block - self.tokens)).view(
            batch, heads, self.blocks, self.block, width)

    def keys(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, H, T, w]` to `[B, H, blocks, span, w]`: the keys each query block may read."""
        extra = self.blocks * self.block - self.tokens
        return F.pad(x, (0, 0, self.radius, extra + self.radius)).unfold(2, self.span, self.block).transpose(-1, -2)

    def unblock(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, H, blocks, block, w]` to `[B, H, T, w]`."""
        return x.flatten(2, 3)[:, :, : self.tokens]


class _Documents:
    """The documents of each row laid side by side: document `n` of a row takes relay columns `n * R ..`."""

    def __init__(self, layout: BatchLayout, relays: int):
        rows = layout.documents_per_row
        device = layout.document_rows.device
        self.batch, self.relays = layout.batch, relays
        self.per_row = max((len(row) for row in rows), default=0)
        place = torch.tensor([n for row in rows for n in range(len(row))], dtype=torch.long, device=device)
        #: `[D]` index of each document in the flattened `[B * per_row]` places.
        self.index = layout.document_rows * self.per_row + place
        #: `[B, T]` place of each position's document within its row; -1 at padding.
        self.token_place = torch.where(layout.document_id >= 0, place[layout.document_id.clamp(min=0)], -1)
        #: `[per_row * R]` place of each relay column.
        self.column_place = torch.arange(self.per_row, device=device).repeat_interleave(relays)
        start = torch.full((self.batch * self.per_row,), layout.tokens, dtype=torch.long, device=device)
        end = torch.full_like(start, layout.tokens - 1)
        start[self.index], end[self.index] = layout.document_start, layout.document_end
        #: `[B, per_row * R, 1]` first and last source position of each relay column's document.
        self.start = start.view(self.batch, self.per_row, 1).repeat_interleave(relays, dim=1)
        self.end = end.view(self.batch, self.per_row, 1).repeat_interleave(relays, dim=1)

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`[D, R, d]` to `[B, per_row * R, d]`; places without a document hold zeros."""
        rows = x.new_zeros(self.batch * self.per_row, *x.shape[1:]).index_copy(0, self.index, x)
        return rows.view(self.batch, self.per_row * self.relays, -1)

    def from_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, per_row * R, d]` to `[D, R, d]`."""
        return x.reshape(self.batch * self.per_row, self.relays, -1).index_select(0, self.index)


class LocalAttention(nn.Module):
    """Bidirectional attention of each position over its own document within `radius` positions (`layer.rs`).

    `L_t = softmax(Q_t K_W(t)ᵀ / √head_dim) V_W(t) W_O`, `W(t) = {k : |t - k| ≤ radius, same document as t}`,
    with Q and K turned by rotary position within the document.
    """

    def __init__(self, width: int, heads: int, head_dim: int, radius: int = LOCAL_ATTENTION_RADIUS,
                 silenced: bool = False):
        super().__init__()
        if width != heads * head_dim:
            raise ValueError(f"width {width} must equal heads {heads} times head width {head_dim}")
        self.heads, self.radius = heads, radius
        # For measurement only: `silenced` makes the block's output exactly zero, to see what the trained
        # model takes from it; it is not a model setting.
        self.silenced = silenced
        self.query, self.key, self.value, self.output = (_linear(width) for _ in range(4))

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        _load_linears(self, ("query", "key", "value", "output"), tensors)

    def forward(self, u: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        if self.silenced:
            return u.new_zeros(u.shape)
        padding = layout.valid == 0
        u = u.masked_fill(padding, 0.0)
        q, k = _rotate(_heads(self.query(u), self.heads), _heads(self.key(u), self.heads), layout)
        v = _heads(self.value(u), self.heads)
        window = _Window(layout, self.radius)
        scores = window.queries(q) @ window.keys(k).transpose(-1, -2) / math.sqrt(q.shape[-1])
        attended = window.unblock(_softmax(scores, window.allowed) @ window.keys(v))
        return self.output(_merge(attended)).masked_fill(padding, 0.0)


class LocalGlobalRelaySparse(nn.Module):
    """Local window plus the relays of the position's document, and the relays' update (`relay.rs`).

    1. Relay query `a` of document `n` reads every source position of `n` and the R relays of `n` (one
       softmax; unrotated source keys). Its output, projected, is the relay update.
    2. The caller writes the update to the relay streams and returns their fresh read.
    3. Source query `t` reads, in one softmax, its window (rotary Q and K, as `LocalAttention`) and the R
       fresh relays of its document (unrotated Q, relay K and V of the fresh read).
    """

    def __init__(self, width: int, heads: int, head_dim: int, radius: int = LOCAL_ATTENTION_RADIUS,
                 silenced: bool = False):
        super().__init__()
        if width != heads * head_dim:
            raise ValueError(f"width {width} must equal heads {heads} times head width {head_dim}")
        self.heads, self.radius = heads, radius
        # For measurement only: `silenced` makes the token output and the relay update exactly zero, to see
        # what the trained model takes from this block; it is not a model setting.
        self.silenced = silenced
        names = self._names()
        for name in names:
            setattr(self, name, _linear(width))

    @staticmethod
    def _names() -> tuple[str, ...]:
        return ("source_query", "source_key", "source_value", "source_output",
                "relay_query", "relay_key", "relay_value", "relay_output")

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        _load_linears(self, self._names(), tensors)

    def forward(self, u: torch.Tensor, relays: torch.Tensor, layout: BatchLayout, write_relays):
        """`u [B, T, d]`, `relays [D, R, d]` (the relay streams' read); `write_relays(update [D, R, d])` returns
        `(fresh read [D, R, d], state)`. Returns `(source output [B, T, d], state)`."""
        if self.silenced:
            _, state = write_relays(relays.new_zeros(relays.shape))
            return u.new_zeros(u.shape), state
        heads, width = self.heads, u.shape[-1] // self.heads
        scale = 1.0 / math.sqrt(width)
        padding = layout.valid == 0
        u = u.masked_fill(padding, 0.0)
        documents = _Documents(layout, relays.shape[1])

        source_q = _heads(self.source_query(u), heads)
        source_k = _heads(self.source_key(u), heads)
        source_v = _heads(self.source_value(u), heads)

        # 1. Relay read: rows `[B, H, per_row * R, w]`.
        relay_rows = documents.to_rows(relays)
        relay_q = _heads(self.relay_query(relay_rows), heads)
        relay_k = _heads(self.relay_key(relay_rows), heads)
        relay_v = _heads(self.relay_value(relay_rows), heads)
        positions = torch.arange(layout.tokens, device=u.device)
        on_source = (positions >= documents.start) & (positions <= documents.end)
        on_relay = (documents.column_place[:, None] == documents.column_place).expand(layout.batch, -1, -1)
        weights = _softmax(
            torch.cat((relay_q @ source_k.transpose(-1, -2), relay_q @ relay_k.transpose(-1, -2)), dim=-1) * scale,
            torch.cat((on_source, on_relay), dim=-1).unsqueeze(1),
        )
        read = weights[..., : layout.tokens] @ source_v + weights[..., layout.tokens:] @ relay_v
        update = self.relay_output(documents.from_rows(_merge(read)))

        # 2. The caller's write.
        fresh, state = write_relays(update)

        # 3. Source attention over the window and the fresh relays of the position's document.
        fresh_rows = documents.to_rows(fresh)
        fresh_k = _heads(self.relay_key(fresh_rows), heads)
        fresh_v = _heads(self.relay_value(fresh_rows), heads)
        window = _Window(layout, self.radius)
        window_q, window_k = _rotate(source_q, source_k, layout)
        local_scores = window.queries(window_q) @ window.keys(window_k).transpose(-1, -2)
        relay_scores = window.queries(source_q) @ fresh_k.transpose(-1, -2).unsqueeze(2)
        own_relays = window.per_query(documents.token_place, -1) == documents.column_place
        weights = _softmax(torch.cat((local_scores, relay_scores), dim=-1) * scale,
                           torch.cat((window.allowed, own_relays), dim=-1))
        local_weights, relay_weights = weights.split((window.span, fresh_k.shape[2]), dim=-1)
        attended = window.unblock(local_weights @ window.keys(source_v) + relay_weights @ fresh_v.unsqueeze(2))
        return self.source_output(_merge(attended)).masked_fill(padding, 0.0), state
