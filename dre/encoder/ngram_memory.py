"""Latent n-gram memory (Lngram, single table) of the encoder.

Zheng et al., arXiv:2605.24869v1, §2.2 to §2.5 and Appendix A, as written in `docs/references/lngram.md`, with that
note's adaptations (compact sizes, own norms, bidirectional three-tap smoothing, prefix rule per document). The
Rust build `rust/crates/dre-lngram` is the source of the parameter names; where it departs from the paper and the
note, this module follows the paper (see `NgramMemory`).

Each position is discretised into `routes` symbols of `bits_per_route` bits (§2.2). For each order `n`, the gram
ending at `t`, the symbols of `t - n + 1 .. t` of one route, addresses one exact row of that order's table (§2.3).
The row is read only when the gram lies inside the document of `t`; otherwise `e^(n)_t = 0`, and the position still
reads `σ(q · k) b_V` through the projection biases, as in the paper. The rows are read through shared key and value
projections with one sigmoid gate per order (§2.4), then smoothed over the adjacent tokens of the same document.

The discretisation has no derivative. Its logits receive the one-bit counterfactual surrogate gradient of App. A.3
(`OneBitSurrogate`).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from dre.layout import BatchLayout


def _shift(x: torch.Tensor, steps: int) -> torch.Tensor:
    """`y[:, t] = x[:, t - steps]` along axis 1, zero where `t - steps` lies outside the row."""
    if steps == 0:
        return x
    tokens = x.shape[1]
    trailing = [0, 0] * (x.dim() - 2)
    if steps > 0:
        return F.pad(x, trailing + [steps, 0])[:, :tokens]
    return F.pad(x, trailing + [0, -steps])[:, -steps:]


def full_ngram(layout: BatchLayout, order: int) -> torch.Tensor:
    """`[B, T]` true where the gram of `order` ending at `t` lies inside the document of `t`; false at padding."""
    return (layout.position_ids >= order - 1) & (layout.valid[..., 0] > 0)


def gram_addresses(symbols: torch.Tensor, order: int, alphabet: int) -> torch.Tensor:
    """`[B, T, R]` row of each route's table block addressed by the gram ending at `t` (§2.3).

    The oldest symbol has radix weight `alphabet ** 0`, as in the official code. Symbols before the row start count
    as 0; such grams are never read (`full_ngram`).
    """
    address = torch.zeros_like(symbols)
    for slot in range(order):
        address = address + _shift(symbols, order - 1 - slot) * alphabet**slot
    return address


class OneBitSurrogate(torch.autograd.Function):
    """Identity on the looked-up rows; carries the one-bit counterfactual gradient to the bit probabilities.

    Surrogate, not a derivative. Source: paper App. A.3 and `Approximate_gradient_backpropagation.py` of the official
    code, as `docs/references/lngram.md` states it; the Rust build computes the same term in `routing.rs`
    (`memory_with_surrogate`, `vjp_kernel` without `expectation`). For a complete gram ending at `t` with upstream
    gradient `g = ∂L/∂memory[t, r]` and each of its slots `i` at `s = t - n + 1 + i`:

        ∂L/∂p[s, r, j] += scale · ⟨g, E[row with bit j of slot i set] − E[row with that bit cleared]⟩

    with `E` the table read without gradient. The rows themselves pass `g` on unchanged, so the table keeps its
    ordinary gradient. Autograd then applies `∂p/∂z = τ p (1 − p)` of `p = σ(τ z)`.
    """

    @staticmethod
    def forward(ctx, memory, probabilities, table, symbols, rows, fits, order, alphabet, scale):
        ctx.save_for_backward(probabilities, table, symbols, rows, fits)
        ctx.order, ctx.alphabet, ctx.scale = order, alphabet, scale
        return memory.view_as(memory)

    @staticmethod
    def backward(ctx, gradient):
        probabilities, table, symbols, rows, fits = ctx.saved_tensors
        bits = probabilities.shape[-1]
        last = ctx.order - 1
        complete = fits[:, :, None, None]
        current = (gradient * F.embedding(rows, table)).sum(-1, keepdim=True)
        powers = 1 << torch.arange(bits, device=rows.device)
        counterfactual = torch.zeros_like(probabilities)
        for slot in range(ctx.order):
            step = powers * ctx.alphabet**slot
            on = (_shift(symbols, last - slot)[..., None] & powers) != 0
            flipped = rows[..., None] + torch.where(on, -step, step)
            alternative = (gradient[:, :, :, None, :] * F.embedding(flipped, table)).sum(-1)
            # Rows of incomplete grams may hold anything; they are selected away before they reach the sum.
            difference = torch.where(complete, torch.where(on, current - alternative, alternative - current), 0.0)
            counterfactual = counterfactual + _shift(difference, slot - last)
        return gradient, counterfactual * ctx.scale, None, None, None, None, None, None, None


class NgramMemory(nn.Module):
    """`[B, T, width] -> [B, T, width]`; grams never cross a document limit and the output at padding is 0.

    Departures of the Rust build that this module does not follow, because neither the paper nor the reference note
    states a reason for them:
    - Rust places a gram at its central token (`t - (n-1)//2 .. t + n//2`) and reads an even-order gram at both
      central tokens, averaging the two reads. The paper and the note address the gram ending at `t`.
    - Rust gives a position whose gram is incomplete no readout for that order. The paper and the note set
      `e^(n)_t = 0` there, so the position reads `σ(q · RMSNorm(b_K)) b_V`.
    """

    def __init__(
        self,
        width: int,
        routes: int,
        bits_per_route: int,
        memory_width: int,
        orders,
        smoothing: bool = True,
        smoothing_dilation: int = 1,
        surrogate_temperature: float = 1.0,
        surrogate_scale: float = 1.0,
        init_std: float = 0.02,
        norm_epsilon: float = 8e-7,
    ):
        super().__init__()
        orders = tuple(int(order) for order in orders)
        if not orders or len(set(orders)) != len(orders) or min(orders) < 1:
            raise ValueError(f"n-gram orders must be distinct and start at 1: {orders}")
        self.width, self.routes, self.bits_per_route, self.memory_width = width, routes, bits_per_route, memory_width
        self.orders = orders
        self.alphabet = 1 << bits_per_route
        self.smoothing_dilation = smoothing_dilation
        self.surrogate_temperature, self.surrogate_scale = surrogate_temperature, surrogate_scale
        self.discretizer_norm = nn.RMSNorm(width, eps=norm_epsilon)
        self.discretizer = nn.Linear(width, routes * bits_per_route, bias=False)
        # Tables start at zero (`table_init_mode="zeros"` of the official code).
        self.tables = nn.ParameterList(
            nn.Parameter(torch.zeros(routes * self.alphabet**order, memory_width)) for order in orders
        )
        self.key = nn.Linear(routes * memory_width, width)
        self.value = nn.Linear(routes * memory_width, width)
        self.query_norm = nn.RMSNorm(width, eps=norm_epsilon)
        self.key_norm = nn.RMSNorm(width, eps=norm_epsilon)
        for linear in (self.discretizer, self.key, self.value):
            nn.init.normal_(linear.weight, std=init_std)
        nn.init.zeros_(self.key.bias)
        nn.init.zeros_(self.value.bias)
        if smoothing:
            self.smoothing_norm = nn.RMSNorm(width, eps=norm_epsilon)
            # Rows are the taps at `t - dilation`, `t`, `t + dilation`; zero at the start, as the official convolution.
            self.smoothing_weight = nn.Parameter(torch.zeros(3, width))
        else:
            self.smoothing_norm = None
            self.smoothing_weight = None

    @classmethod
    def from_config(cls, config: dict) -> "NgramMemory":
        """From the Rust `LngramConfig` as stored in a snapshot's `config.json`."""
        if config["surrogate"] != "OneBit":
            raise ValueError(f"only the one-bit surrogate is ported, the configuration asks for {config['surrogate']}")
        if config["table_initializer"] != "Zeros":
            raise ValueError(f"tables start at zero, the configuration asks for {config['table_initializer']}")
        return cls(
            width=config["d_model"],
            routes=config["routes"],
            bits_per_route=config["bits_per_route"],
            memory_width=config["memory_dim"],
            orders=config["orders"],
            smoothing=config["smoothing"],
            smoothing_dilation=1 if config.get("smoothing_dilation") is None else config["smoothing_dilation"],
            surrogate_temperature=config["surrogate_temperature"],
            surrogate_scale=config["surrogate_scale"],
            init_std=config["init_std"],
            norm_epsilon=config["norm_epsilon"],
        )

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """Fill the parameters from the snapshot tensors under `...operator.Lngram.`.

        Burn stores a linear weight as `[inputs, outputs]`: snapshot 12400 holds `discretizer.weight` as
        `[640, 256]` and `key.weight` as `[512, 640]`. Tables and the smoothing taps are stored as used.
        """
        targets = {
            "discretizer_norm.gamma": self.discretizer_norm.weight,
            "discretizer.weight": self.discretizer.weight,
            "key.weight": self.key.weight,
            "key.bias": self.key.bias,
            "value.weight": self.value.weight,
            "value.bias": self.value.bias,
            "query_norm.gamma": self.query_norm.weight,
            "key_norm.gamma": self.key_norm.weight,
        }
        targets.update({f"tables.{index}.weight": table for index, table in enumerate(self.tables)})
        if self.smoothing_weight is not None:
            targets["smoothing.norm.gamma"] = self.smoothing_norm.weight
            targets["smoothing.weight"] = self.smoothing_weight
        if set(tensors) != set(targets):
            raise KeyError(f"n-gram memory tensors {sorted(tensors)}, expected {sorted(targets)}")
        linear = {"discretizer.weight", "key.weight", "value.weight"}
        with torch.no_grad():
            for name, parameter in targets.items():
                stored = tensors[name].t() if name in linear else tensors[name]
                if stored.shape != parameter.shape:
                    raise ValueError(f"{name}: stored {tuple(tensors[name].shape)}, expected {tuple(parameter.shape)}")
                parameter.copy_(stored)

    def forward(self, u: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        padding = layout.invalid
        u = u.masked_fill(padding, 0.0)
        logits = self.discretizer(self.discretizer_norm(u)).unflatten(-1, (self.routes, self.bits_per_route))
        powers = 1 << torch.arange(self.bits_per_route, device=u.device)
        symbols = ((logits > 0).long() * powers).sum(-1)
        # The probabilities exist only to carry the surrogate gradient; inference does not build them.
        probabilities = (
            torch.sigmoid(logits * self.surrogate_temperature)
            if torch.is_grad_enabled() and logits.requires_grad
            else None
        )
        offsets = torch.arange(self.routes, device=u.device)
        memories = []
        for table, order in zip(self.tables, self.orders):
            fits = full_ngram(layout, order)
            rows = offsets * self.alphabet**order + gram_addresses(symbols, order, self.alphabet)
            memory = torch.where(fits[:, :, None, None], F.embedding(rows, table), 0.0)
            if probabilities is not None:
                memory = OneBitSurrogate.apply(
                    memory, probabilities, table.detach(), symbols, rows, fits, order, self.alphabet,
                    self.surrogate_scale,
                )
            memories.append(memory.flatten(2))
        readout = self._read(u, torch.stack(memories, 2))
        if self.smoothing_weight is not None:
            readout = readout + self._smooth(readout, layout)
        return readout.masked_fill(padding, 0.0)

    def _read(self, u: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Context-aware readout `Σ_n σ(RMSNorm(u) · RMSNorm(k_n) / √width) v_n` (§2.4), `memory: [B, T, N, R·d_m]`."""
        keys = self.key_norm(self.key(memory))
        values = self.value(memory)
        query = self.query_norm(u)[:, :, None]
        gates = torch.sigmoid((query * keys).sum(-1, keepdim=True) / math.sqrt(self.width))
        return (gates * values).sum(2)

    def _smooth(self, readout: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """`SiLU(w₋ ⊙ x[t-δ] + w₀ ⊙ x[t] + w₊ ⊙ x[t+δ])`, `x = RMSNorm(readout)`; taps outside the document read 0."""
        padding = layout.invalid
        normed = self.smoothing_norm(readout.masked_fill(padding, 0.0))
        positions = torch.arange(layout.tokens, device=readout.device)
        dilation = self.smoothing_dilation

        def tap(offset: int, weight: torch.Tensor) -> torch.Tensor:
            source = positions + offset
            inside = ((source >= layout.doc_start) & (source <= layout.doc_end))[..., None]
            return torch.where(inside, _shift(normed, -offset), 0.0) * weight

        before = tap(-dilation, self.smoothing_weight[0])
        after = tap(dilation, self.smoothing_weight[2])
        return F.silu(before + normed * self.smoothing_weight[1] + after).masked_fill(padding, 0.0)
