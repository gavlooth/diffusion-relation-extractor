"""Bidirectional KronLSTM with HOLA memory over packed source documents.

Same mathematics as `rust/crates/dre-kron-hola/src/layer.rs` (`BidirKronHola`) and its plain 64-bit
reference `layer_reference.rs`; reference note `docs/references/kron_hola.md`.

- KronLSTM: arXiv:2610.26834, Eq. (10), key-major state `S [key, value]` per head.
  The read `S^T q / sqrt(key_dim)` carries a scale the paper's text (`h = S q`) does not show; the
  authors' code applies it by default (github.com/NX-AI/KronLSTM 3d800c9,
  `fla/ops/kronlstm/fused_recurrent.py`, `scale = K ** -0.5`), and so does Rust.
- HOLA: arXiv:2607.02303, exact softmax attention over the original keys and values of a cache of
  earlier positions plus the causal positions of the current span, with one zero-valued sink.

Each direction reads every document in its own order: the reverse direction reverses each document
of a packed row by itself (never the whole row) before convolution, recurrence and cache selection,
and its output is put back in source order. Every document starts from a zero state, its spans are
counted from its own first position, and nothing passes between documents or from padding.

The Rust build runs the recurrence as a sequential GPU scan and HOLA as fused kernels with
hand-written backward passes. Here both are ordinary operations with automatic gradients:

- the recurrence is solved chunk by chunk (chunks of `numerical_tile` positions, counted from each
  document's start): inside a chunk the scalar corrections solve one unit lower-triangular system,
  which is forward substitution of the same recurrence; only the state crosses chunk borders;
- the cache of a span is the top `cache_capacity` earlier positions of the same document by
  surprise. Rust merges the previous cache with each finished span; the top `n` of a union equals the
  top `n` of the previous top `n` and the new span under one total order (surprise descending, then
  earlier position), so all spans are selected at once here and give the same positions.

Gradients: the selection is discrete and Rust gives the surprise no gradient (`hola_ops.rs`,
"Ranking is detached metadata; no rank surrogate or score gradient"). The selected positions' keys,
values, the sink and every other input get their true derivatives. That is the true derivative of the
piecewise-constant selection, not a surrogate, so no custom backward is needed.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from dre.layout import BatchLayout, RelationDefinitionChunkLayout
from dre.encoder.streams import BranchProjection


class RmsNorm(nn.Module):
    """Burn's `RmsNorm`: `x / sqrt(mean(x^2) + epsilon) * gamma` over the last axis."""

    def __init__(self, width: int, epsilon: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.epsilon) * self.gamma


def l2_floor(x: torch.Tensor) -> torch.Tensor:
    """`x / max(||x||, 1e-12)` with the floor taken on the squared norm (`normalization.rs`)."""
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-24).sqrt()


@dataclass(frozen=True)
class Chunks:
    """Each document cut into chunks of `length` positions counted from the document's first position.

    Chunks are ordered by their index inside the document, then by the document's chunk count,
    longest first, so the chunks with index `j` are the next `counts[j]` rows and belong to the
    first `counts[j]` documents of that order.
    """

    length: int
    #: `[N, length]` flat index `row * T + t` of each slot; 0 at slots past the document's end.
    index: torch.Tensor
    #: `[N, length]` true at slots inside the document.
    slot_valid: torch.Tensor
    #: `[B * T]` flat chunk-major slot `m * length + i` of each position; 0 at padding.
    inverse: torch.Tensor
    #: `[N]` row, first position of the chunk, first position of its document, index inside the document.
    row: torch.Tensor
    first: torch.Tensor
    document_start: torch.Tensor
    ordinal: torch.Tensor
    counts: tuple[int, ...]

    @classmethod
    def build(cls, layout: BatchLayout, length: int, device) -> "Chunks":
        tokens = layout.tokens
        documents = []
        for row, lengths in enumerate(layout.documents_per_row):
            start = 0
            for size in lengths:
                documents.append((-math.ceil(size / length), len(documents), row, start, size))
                start += size
        documents.sort()
        most = -documents[0][0] if documents else 0
        chunks = []
        for ordinal in range(most):
            for negative_count, _, row, start, size in documents:
                if ordinal < -negative_count:
                    chunks.append((row, start + ordinal * length, start, ordinal, min(length, size - ordinal * length)))
        counts = tuple(sum(1 for d in documents if ordinal < -d[0]) for ordinal in range(most))
        row, first, document_start, ordinal, filled = (
            torch.tensor([c[i] for c in chunks], dtype=torch.long) for i in range(5)
        )
        slots = torch.arange(length)
        slot_valid = slots < filled[:, None]
        index = torch.where(slot_valid, row[:, None] * tokens + first[:, None] + slots, 0)
        inverse = torch.zeros(layout.batch * tokens, dtype=torch.long)
        inverse[index[slot_valid]] = torch.arange(len(chunks) * length).reshape(-1, length)[slot_valid]
        return cls(
            length=length,
            index=index.to(device),
            slot_valid=slot_valid.to(device),
            inverse=inverse.to(device),
            row=row.to(device),
            first=first.to(device),
            document_start=document_start.to(device),
            ordinal=ordinal.to(device),
            counts=counts,
        )

    # `index_select`, not `x[index]`: every slot past a document's end and every padding position
    # points at index 0, and the backward of `x[index]` sorts the indices and adds each run of equal
    # indices one element at a time. With many short documents in a batch (the relation definitions:
    # 299 in 16 rows of 512 tokens) that took 4.3 of the 7.1 seconds of the encoder's backward.
    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, T, ...]` to `[N, length, ...]`."""
        return x.flatten(0, 1).index_select(0, self.index.flatten()).unflatten(0, self.index.shape)

    def scatter(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """`[N, length, ...]` back to `[B, T, ...]`, zero at padding (`valid` `[B, T]`)."""
        batch, tokens = valid.shape
        out = x.flatten(0, 1).index_select(0, self.inverse).unflatten(0, (batch, tokens))
        return torch.where(valid.reshape(batch, tokens, *([1] * (out.dim() - 2))) > 0, out, 0.0)


def reverse_documents(x: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
    """Each document of each row reversed in place; padding stays where it is."""
    index = torch.arange(layout.tokens, device=x.device).repeat(layout.batch, 1)
    index = torch.where(layout.valid[..., 0] > 0, layout.doc_start + layout.doc_end - index, index)
    return x.gather(1, index.reshape(*index.shape, *([1] * (x.dim() - 2))).expand_as(x))


def causal_depthwise(x: torch.Tensor, taps: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
    """`out[t] = sum_lag x[t - lag] * taps[lag]` over lags that stay inside the position's document.

    Same as `convolution.rs`: a tap is taken only when `t - lag >= doc_start(t)`; padding emits zero.
    """
    tokens = x.shape[1]
    positions = torch.arange(tokens, device=x.device)
    valid = layout.valid[..., 0] > 0
    out = torch.zeros_like(x)
    for lag in range(taps.shape[0]):
        shifted = F.pad(x, (0, 0, lag, 0))[:, :tokens]
        inside = valid & (positions - lag >= layout.doc_start)
        out = out + torch.where(inside[..., None], shifted * taps[lag], 0.0)
    return out


def kron_scan(q, k, v, log_alpha, erase, write, chunks: Chunks):
    """KronLSTM Eq. (10) over every document from a zero state; `kron_reference.rs` sequentially.

    `q, k, log_alpha [B, T, H, K]`, `v [B, T, H, V]`, `erase, write [B, T, H]`, all in directional order,
    `q, k, v` already normalised. Per position, with `S_bar = diag(alpha) S_prev`:
    `z = write - erase * k^T S_bar v`, `S = S_bar + z k v^T`, `hidden = S^T q / sqrt(K)`,
    `surprise = |z| ||k|| ||v||`. Returns `hidden [N, C, H, V]` and `surprise [N, C, H]` chunk-major.

    Within a chunk, with `g_t` the cumulative log decay from the chunk's start and `S_0` the state
    before it: `S_bar_t = e^{g_t} S_0 + sum_{s<t} e^{g_t - g_s} k_s z_s v_s^T`, so
    `z_t + erase_t sum_{s<t} (k_t e^{g_t-g_s} . k_s)(v_t . v_s) z_s = write_t - erase_t (k_t e^{g_t})^T S_0 v_t`,
    a unit lower-triangular system solved by forward substitution.
    """
    gather = lambda x: chunks.gather(x).transpose(1, 2)  # [N, H, C, ...]
    q, k, v, log_alpha = gather(q), gather(k), gather(v), gather(log_alpha)
    erase, write = gather(erase), gather(write)
    keys = q.shape[-1]
    length = chunks.length
    g = log_alpha.cumsum(2)
    causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
    # e^{g_t - g_s} for s <= t, zero above the diagonal: [N, H, C(t), C(s), K].
    decay = torch.exp((g[:, :, :, None] - g[:, :, None]).masked_fill(~causal[:, :, None], -math.inf))
    key_key = torch.einsum("nhti,nhtsi,nhsi->nhts", k, decay, k)
    query_key = torch.einsum("nhti,nhtsi,nhsi->nhts", q, decay, k)
    system = torch.eye(length, dtype=q.dtype, device=q.device) + erase[..., None] * (
        key_key * (v @ v.transpose(-1, -2))
    ).tril(-1)
    to_end = g[:, :, -1:] - g
    keys_start, keys_end = k * g.exp(), k * to_end.exp()
    decay_end = g[:, :, -1].exp()

    # One split instead of a slice per step: the backward of each slice would write a gradient as
    # large as the whole tensor, once per step.
    steps = zip(*(t.split(chunks.counts) for t in (keys_start, keys_end, v, erase, write, system, decay_end)))
    state = q.new_zeros(chunks.counts[0] if chunks.counts else 0, q.shape[1], keys, v.shape[-1])
    starts, corrections = [], []
    for count, (start_keys, end_keys, values, forget, written, solve, end_decay) in zip(chunks.counts, steps):
        state = state[:count]
        predicted = ((start_keys @ state) * values).sum(-1)
        z = torch.linalg.solve_triangular(
            solve, (written - forget * predicted)[..., None], upper=False, unitriangular=True
        )
        starts.append(state)
        corrections.append(z[..., 0])
        state = end_decay[..., None] * state + (end_keys * z).transpose(-1, -2) @ values
    start = torch.cat(starts)
    z = torch.cat(corrections)
    hidden = ((q * g.exp()) @ start + query_key @ (z[..., None] * v)) / math.sqrt(keys)
    with torch.no_grad():
        surprise = z.abs() * k.norm(dim=-1) * v.norm(dim=-1)
    return hidden.transpose(1, 2), surprise.transpose(1, 2)


def select_cache(scores: torch.Tensor, spans: Chunks, capacity: int):
    """Cache positions of every span: the top `capacity` earlier positions of its document.

    `scores [B, T, H]` in directional order. Order: higher surprise first, then the earlier
    position (`hola.rs` `earlier`). Returns `positions [M, H, capacity]` (row coordinates, descending
    order as Rust keeps them) and `selected [M, H, capacity]`, false where a span has fewer earlier
    positions than `capacity` (always at a document's first span).
    """
    positions = torch.arange(scores.shape[1], device=scores.device)
    earlier = (positions >= spans.document_start[:, None]) & (positions < spans.first[:, None])
    ranked = scores.detach()[spans.row].masked_fill(~earlier[..., None], -math.inf).transpose(1, 2)
    order = ranked.sort(dim=-1, descending=True, stable=True).indices[..., :capacity]
    eligible = (spans.first - spans.document_start)[:, None, None]
    selected = (torch.arange(order.shape[-1], device=scores.device) < eligible).expand(order.shape)
    missing = capacity - order.shape[-1]
    if missing > 0:
        order = F.pad(order, (0, missing))
        selected = torch.cat([selected, selected.new_zeros(*selected.shape[:-1], missing)], -1)
    return order, selected


def hola_read(q, k, v, scores, sink, spans: Chunks, local_span: int, capacity: int):
    """HOLA exact read (`hola_reference.rs`); `q, k [B, T, H, K]`, `v [B, T, H, V]`, `sink [H]`.

    A query in a span sees the span's cache and the span's positions up to itself, plus a sink entry
    with learned logit and zero value. Returns `[M, L, H, V]` span-major.
    """
    _, tokens, heads, keys = q.shape
    cache_k = cache_v = None
    # A shorter physical span is used only when every document fits in its first span.
    if capacity and spans.length == local_span:
        cached, selected = select_cache(scores, spans, capacity)
        flat = (spans.row[:, None, None] * tokens + cached).flatten(0, 1)  # [M * H, capacity] per head
        head = torch.arange(heads, device=q.device)[None, :, None].expand(len(spans.row), heads, capacity)
        at = (flat * heads + head.flatten(0, 1)).flatten()  # key positions in `[B * T * H]`
        cache_k = k.flatten(0, 2).index_select(0, at).unflatten(0, (-1, heads, capacity))
        cache_v = v.flatten(0, 2).index_select(0, at).unflatten(0, (-1, heads, capacity))
    span_q = spans.gather(q).transpose(1, 2)  # [M, H, L, K]
    span_k = spans.gather(k).transpose(1, 2)
    span_v = spans.gather(v).transpose(1, 2)
    scale = 1.0 / math.sqrt(keys)
    from_cache = None if cache_k is None else (span_q @ cache_k.transpose(-1, -2) * scale).masked_fill(
        ~selected[:, :, None], -math.inf
    )
    causal = torch.ones(spans.length, spans.length, dtype=torch.bool, device=q.device).tril()
    local = (span_q @ span_k.transpose(-1, -2) * scale).masked_fill(~causal, -math.inf)
    sink = sink.reshape(1, heads, 1, 1).expand(*local.shape[:-1], 1)
    if from_cache is None:
        # Keep the sink and local scores in their original softmax columns. Shortening that
        # reduction can change the floating-point probabilities, even when the removed mass is zero.
        parts = [F.pad(local, (capacity, local_span - spans.length), value=-math.inf), sink]
    else:
        parts = [from_cache, local, sink]
    weights = torch.cat(parts, -1).softmax(-1)
    del parts
    cache_read = None if cache_v is None else weights[..., :capacity] @ cache_v
    local_read = weights[..., capacity:capacity + spans.length] @ span_v
    read = local_read if cache_read is None else cache_read + local_read
    return read.transpose(1, 2)


class Direction(nn.Module):
    """One reading direction: projections, convolution, KronLSTM, HOLA, gate and norm."""

    def __init__(self, d_model, heads, key_dim, value_dim, conv_width, norm_epsilon):
        super().__init__()
        self.heads, self.key_dim, self.value_dim = heads, key_dim, value_dim
        keys, values = heads * key_dim, heads * value_dim
        self.q = nn.Linear(d_model, keys, bias=False)
        self.k = nn.Linear(d_model, keys, bias=False)
        self.v = nn.Linear(d_model, values, bias=False)
        self.decay = nn.Linear(d_model, keys, bias=False)
        self.erase = nn.Linear(d_model, heads)
        self.write = nn.Linear(d_model, heads)
        self.output_gate = nn.Linear(d_model, values)
        # Direction::init in dre-kron-hola/src/layer.rs. With all-zero taps, even
        # the output projection of a newly inserted block would receive zero gradient.
        self.q_conv = nn.Parameter(torch.empty(conv_width, keys))
        self.k_conv = nn.Parameter(torch.empty(conv_width, keys))
        self.v_conv = nn.Parameter(torch.empty(conv_width, values))
        for taps in (self.q_conv, self.k_conv, self.v_conv):
            nn.init.normal_(taps, std=0.02)
        self.decay_scale = nn.Parameter(torch.zeros(heads))
        self.decay_bias = nn.Parameter(torch.zeros(keys))
        self.norm = RmsNorm(value_dim, norm_epsilon)
        self.cache = nn.Module()
        self.cache.q_norm = RmsNorm(key_dim, norm_epsilon)
        self.cache.k_norm = RmsNorm(key_dim, norm_epsilon)
        self.cache.gate = nn.Parameter(torch.zeros(heads))
        self.cache.sink = nn.Parameter(torch.zeros(heads))

    def forward(
        self, x, layout, chunks: Chunks, spans: Chunks, local_span: int, capacity: int,
        projection: BranchProjection | None = None, group_start: int = 0, reverse: bool = False,
    ):
        batch, tokens, _ = x.shape
        heads, keys, values = self.heads, self.key_dim, self.value_dim
        projections = [self.q, self.k, self.v, self.decay, self.erase, self.write, self.output_gate]
        projection = projection if projection is not None else BranchProjection()
        # Keep the original fused projection and its order. Its slices have different widths
        # (keys, values, scalar head gates), but all split on exactly the same heads.
        weight = torch.cat([p.weight for p in projections])
        projected = F.linear(x, weight)
        transform = None
        if reverse:
            transform = lambda differences: reverse_documents(differences.movedim(0, -2), layout).movedim(-2, 0)
        corrections = projection.corrections(
            [p.weight for p in projections], groups=heads, bands=(1,) * len(projections),
            start=group_start, transform=transform,
        )
        if corrections is not None:
            projected = projected + torch.cat(corrections, -1)
        q, k, v, decay, erase, write, gate = projected.split([p.out_features for p in projections], -1)
        taps = torch.cat([self.q_conv, self.k_conv, self.v_conv], 1)
        features = F.silu(causal_depthwise(torch.cat([q, k, v], -1), taps, layout))
        raw_q, raw_k, raw_v = features.split([heads * keys, heads * keys, heads * values], -1)
        raw_q, raw_k = raw_q.unflatten(-1, (heads, keys)), raw_k.unflatten(-1, (heads, keys))
        raw_v = raw_v.unflatten(-1, (heads, values))
        # alpha = exp(-exp(decay_scale) * softplus(W_decay x + decay_bias)), kept as its logarithm.
        log_alpha = -self.decay_scale.exp()[:, None] * torch.logaddexp(
            (decay + self.decay_bias).unflatten(-1, (heads, keys)), x.new_zeros(())
        )
        hidden, surprise = kron_scan(
            l2_floor(raw_q), l2_floor(raw_k), l2_floor(raw_v), log_alpha,
            torch.sigmoid(erase + self.erase.bias), torch.sigmoid(write + self.write.bias), chunks,
        )
        valid = layout.valid[..., 0]
        hidden = chunks.scatter(hidden, valid)
        surprise = chunks.scatter(surprise, valid)
        # HOLA reads learned RMS norms of the pre-floor features and the pre-floor values.
        exact = hola_read(
            self.cache.q_norm(raw_q), self.cache.k_norm(raw_k), raw_v, surprise, self.cache.sink, spans,
            local_span, capacity,
        )
        mixed = hidden + spans.scatter(exact, valid) * torch.sigmoid(self.cache.gate)[:, None]
        gated = mixed * torch.sigmoid(gate + self.output_gate.bias).unflatten(-1, (heads, values))
        return self.norm(gated).flatten(-2)


class BidirKronHola(nn.Module):
    """Forward and reverse `Direction`s and one shared output projection without bias."""

    def __init__(
        self, d_model, heads, key_dim, value_dim, conv_width, numerical_tile, cache_capacity, local_span,
        norm_epsilon,
    ):
        super().__init__()
        direction = lambda: Direction(d_model, heads, key_dim, value_dim, conv_width, norm_epsilon)
        self.forward_direction = direction()
        self.reverse_direction = direction()
        self.output = nn.Linear(2 * heads * value_dim, d_model, bias=False)
        self.groups = 2 * heads
        self.numerical_tile = numerical_tile
        self.cache_capacity = cache_capacity
        self.local_span = local_span

    def forward(
        self, u: torch.Tensor, layout: BatchLayout, projection: BranchProjection | None = None,
    ) -> torch.Tensor:
        invalid = layout.invalid
        u = u.masked_fill(invalid, 0.0)
        chunks = Chunks.build(layout, self.numerical_tile, u.device)
        span_width = self.local_span
        if isinstance(layout, RelationDefinitionChunkLayout):
            # Changing the product shapes can change fp32 rounding. Keep the source geometry
            # so source scores enter the training draws in the same arithmetic.
            longest = max((length for row in layout.documents_per_row for length in row), default=span_width)
            span_width = min(span_width, longest)
        spans = Chunks.build(layout, span_width, u.device)
        projection = projection if projection is not None else BranchProjection()
        forward = self.forward_direction(u, layout, chunks, spans, self.local_span, self.cache_capacity, projection)
        reverse = self.reverse_direction(
            reverse_documents(u, layout), layout, chunks, spans, self.local_span, self.cache_capacity, projection,
            self.forward_direction.heads, True,
        )
        joined = torch.cat([forward, reverse_documents(reverse, layout)], -1)
        return projection.output(joined, self.output).masked_fill(invalid, 0.0)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """Fill every parameter from the Rust paths under `...operator.KronHolaBidir.`.

        Burn stores a linear weight as `[inputs, outputs]`; it is transposed into PyTorch's layout.
        """
        targets = {}
        for name, module in self.named_modules():
            for leaf, parameter in module.named_parameters(recurse=False):
                path = f"{name}.{leaf}" if name else leaf
                path = path.replace("forward_direction.", "forward.").replace("reverse_direction.", "reverse.")
                targets[path] = (parameter, isinstance(module, nn.Linear) and leaf == "weight")
        missing = sorted(set(targets) - set(tensors))
        extra = sorted(set(tensors) - set(targets))
        if missing or extra:
            raise KeyError(f"Rust tensors missing {missing}, not used {extra}")
        with torch.no_grad():
            for path, (parameter, transposed) in targets.items():
                value = tensors[path].t() if transposed else tensors[path]
                if value.shape != parameter.shape:
                    raise ValueError(f"{path}: Rust shape {tuple(tensors[path].shape)}, expected {tuple(parameter.shape)}")
                parameter.copy_(value)
