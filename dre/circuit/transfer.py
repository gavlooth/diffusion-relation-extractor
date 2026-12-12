"""The gated transitions of Codpula Eq. (11) (S2), never materialised as `[S, S]` per slot.

K_e(z, z') = W_e(z, z') · exp(g_e[a(z), h(z')]) / n_e(z),  n_e(z) = Σ_z' W_e(z, z') · exp(g_e[a(z), h(z')]),

with `a(z) = z // b`, `h(z') = z' // b` the gate groups of `b = S / G` states, `W_e` the stored row
normalised weights of edge `e` and `g_e` one `[G, G]` gate matrix per slot and edge
(`chain_kernels.rs:91-180`, `chain_gated.rs:58-130`). Products run in log space through
`log_product`, so a state keeps its mass however small (the Rust kernel's range repair).
"""

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from dre.circuit.log_space import (NEG_INF, ProductTable, finite, log_product, log_sum, split_shift,
                                  split_slot_shift)

# Elements of one `[G, rows, S]` partial product (`chain_gated.rs:20`, 256 MiB in 32-bit).
GATED_ELEMENTS = 1 << 26


def _subtract_normaliser(message, normaliser):
    if (message.is_cuda and message.numel() and not torch.is_grad_enabled()
            and message.dtype in (torch.float32, torch.float64)
            and message.shape == normaliser.shape and message.dtype == normaliser.dtype):
        from dre.circuit._cuda_product import subtract_normaliser

        return subtract_normaliser(message, normaliser)
    return (message - finite(normaliser)).masked_fill(normaliser.isinf() & ~message.isnan(), NEG_INF)


def _transition_product(message, gates, table, groups, backward):
    rows, states = message.shape
    width = states // groups
    grouped = message.reshape(rows, groups, width).transpose(0, 1)
    partial = log_product(grouped, table)
    if partial.is_cuda:
        from dre.circuit._cuda_product import GatedSum

        return GatedSum.apply(partial, gates, backward)
    # Reduce the originating or destination group without copying the gates across states.
    biases = (gates.transpose(1, 2) if backward else gates).transpose(0, 1)
    return log_sum(partial.reshape(groups, rows, groups, width) + biases.unsqueeze(-1), 0).view(rows, states)


def forward_slot(move, previous, gate, norm, emission, padded):
    """Enter a slot, then include its emission while keeping padded rows fixed."""
    entry, before_scale = split_slot_shift(move(previous, gate, norm), padded)
    out, after_scale = split_slot_shift(entry, padded, emission=emission, previous=previous)
    return entry, out, before_scale, after_scale


def backward_slot(move, following, gate, norm, emission, padded):
    """Move a slot's message into its predecessor; padding is an identity."""
    moved = move(emission + following, gate, norm)
    return split_slot_shift(moved, padded, previous=following)


@dataclass
class Gates:
    """Centered transition gates (shared or per edge) and their matching log normalisers."""

    log: torch.Tensor  # [..., 1|5, G, G]
    norm: torch.Tensor  # [..., 5, S]

    def expanded(self) -> torch.Tensor:
        return self.log.expand(*self.norm.shape[:-1], *self.log.shape[-2:])


class Transfer:
    """The five edge matrices of a call: log W `[5, S, S]` with `G` gate groups."""

    def __init__(self, log_transition: torch.Tensor, groups: int, flow: torch.Tensor | None = None):
        edges, states, columns = log_transition.shape
        if states != columns or states % groups:
            raise ValueError("gate groups must divide the states")
        self.edges, self.states, self.groups, self.width = edges, states, groups, states // groups
        self.log_transition = log_transition
        # Eq. (9) flows: a zero perturbation of log W inside K with every n_e held fixed.
        self.weights = log_transition if flow is None else log_transition + flow
        # log Σ_{z' in h} W_e(z, z')  `[5, S, G]`.
        self.row_groups = log_sum(log_transition.reshape(edges, states, groups, self.width), -1)
        self._tables = {}

    def _table(self, edge: int, backward: bool):
        """Only detached sweeps reuse masses; attached products retain their ordinary graph."""
        key = edge, backward
        attached = torch.is_grad_enabled()
        if not attached and key in self._tables:
            return self._tables[key]
        if backward:
            values = self.weights[edge].reshape(self.states, self.groups, self.width).permute(1, 2, 0)
        else:
            values = self.weights[edge].reshape(self.groups, self.width, self.states)
        if attached:
            return values
        table = ProductTable(values)
        self._tables[key] = table
        return table

    def gated(self, gates: torch.Tensor) -> Gates:
        """Cancel common gate offsets before combining with weights or reconstructing a transition."""
        log, _ = split_shift(gates)
        g, b = self.groups, self.width
        flat = log.reshape(-1, log.shape[-3], g, g).expand(-1, self.edges, g, g)
        rows = flat.shape[0]
        # n[n, e, a, i] = log Σ_h exp(gate[n, e, a, h] + rowgroup[e, a·b + i, h]).
        left = flat.permute(1, 2, 0, 3).reshape(self.edges * g, rows, g)
        right = self.row_groups.reshape(self.edges, g, b, g).transpose(2, 3).reshape(self.edges * g, g, b)
        out = log_product(left, right)  # [5·G, N, b]
        norm = out.reshape(self.edges, g, rows, b).permute(2, 0, 1, 3)
        return Gates(log, norm.reshape(*log.shape[:-3], self.edges, self.states))

    def _block(self, edge: int, message: torch.Tensor, gates: torch.Tensor, backward: bool) -> torch.Tensor:
        return _transition_product(message, gates, self._table(edge, backward), self.groups, backward)

    def _chunked(self, edge: int, message: torch.Tensor, gates: torch.Tensor, backward: bool) -> torch.Tensor:
        rows = message.shape[0]
        if rows == 0:
            return message
        per = max(1, GATED_ELEMENTS // (self.groups * self.states))
        parts = []
        for start in range(0, rows, per):
            args = (edge, message[start:start + per], gates[start:start + per], backward)
            if torch.is_grad_enabled() and (message.requires_grad or gates.requires_grad or self.weights.requires_grad):
                parts.append(checkpoint(self._block, *args, use_reentrant=False))
            else:
                parts.append(self._block(*args))
        return parts[0] if len(parts) == 1 else torch.cat(parts, 0)

    def backward_message(self, edge: int, y: torch.Tensor, gates: torch.Tensor, normaliser: torch.Tensor) -> torch.Tensor:
        """log Σ_z' K_e(z, z') e^{y(z')} per row: `y` `[N, S]`, `gates` `[N, G, G]`, `normaliser` `[N, S]`.

        A state without any supported transition (n = 0) has no mass (`Gated::backward_output`).
        """
        moved = self._chunked(edge, y, gates, backward=True)
        return _subtract_normaliser(moved, normaliser)

    def forward_message(self, edge: int, x: torch.Tensor, gates: torch.Tensor, normaliser: torch.Tensor) -> torch.Tensor:
        """log Σ_z e^{x(z)} K_e(z, z') per row (`Gated::forward_message`)."""
        x = _subtract_normaliser(x, normaliser)
        return self._chunked(edge, x, gates, backward=False)


def initial_law(log_initial: torch.Tensor, initial_gates: torch.Tensor) -> torch.Tensor:
    """Gated initial law log ρ'(z) = log ρ(z) + gate(z) − log Σ (`Intrinsic::initial`), `[D, S]`."""
    weights = log_initial.unsqueeze(0) + split_shift(initial_gates)[0]
    return weights - finite(log_sum(weights, -1, keepdim=True))
