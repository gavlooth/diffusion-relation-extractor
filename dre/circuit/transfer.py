"""The gated transitions of Codpula Eq. (11) (S2), never materialised as `[S, S]` per slot.

K_e(z, z') = W_e(z, z') · exp(g_e[a(z), h(z')]) / n_e(z),  n_e(z) = Σ_z' W_e(z, z') · exp(g_e[a(z), h(z')]),

with `a(z) = z // b`, `h(z') = z' // b` the gate groups of `b = S / G` states, `W_e` the stored row
normalised weights of edge `e` and `g_e` one `[G, G]` gate matrix per slot and edge
(`chain_kernels.rs:91-180`, `chain_gated.rs:58-130`). Products run in log space through
`log_product`, so a state keeps its mass however small (the Rust kernel's range repair).
"""

import torch
from torch.utils.checkpoint import checkpoint

from dre.circuit.log_space import NEG_INF, ProductTable, finite, log_product, log_sum

# Elements of one `[G, rows, S]` partial product (`chain_gated.rs:20`, 256 MiB in 32-bit).
GATED_ELEMENTS = 1 << 26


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

    def normalisers(self, gates: torch.Tensor) -> torch.Tensor:
        """log n_e(z) `[N, 5, S]` for gates `[N, 5, G, G]` (`chain_gated::normalisers`)."""
        rows = gates.shape[0]
        g, b = self.groups, self.width
        # n[n, e, a, i] = log Σ_h exp(gate[n, e, a, h] + rowgroup[e, a·b + i, h]).
        left = gates.permute(1, 2, 0, 3).reshape(self.edges * g, rows, g)
        right = self.row_groups.reshape(self.edges, g, b, g).transpose(2, 3).reshape(self.edges * g, g, b)
        out = log_product(left, right)  # [5·G, N, b]
        return out.reshape(self.edges, g, rows, b).permute(2, 0, 1, 3).reshape(rows, self.edges, self.states)

    def _backward_block(self, edge: int, y: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        rows, g, b = y.shape[0], self.groups, self.width
        grouped = y.reshape(rows, g, b).transpose(0, 1)  # [h, N, k]
        partial = log_product(grouped, self._table(edge, backward=True))  # [h, N, z]
        gate = gates.repeat_interleave(b, dim=1)  # [N, z, h] = gate[n, a(z), h]
        return log_sum(partial.permute(1, 2, 0) + gate, -1)

    def _forward_block(self, edge: int, x: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        rows, g, b = x.shape[0], self.groups, self.width
        grouped = x.reshape(rows, g, b).transpose(0, 1)  # [a, N, i]
        partial = log_product(grouped, self._table(edge, backward=False))  # [a, N, z']
        gate = gates.repeat_interleave(b, dim=2).transpose(0, 1)  # [a, N, z'] = gate[n, a, h(z')]
        return log_sum(partial + gate, 0)

    def _chunked(self, block, edge: int, message: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        rows = message.shape[0]
        if rows == 0:
            return message
        per = max(1, GATED_ELEMENTS // (self.groups * self.states))
        parts = []
        for start in range(0, rows, per):
            args = (edge, message[start:start + per], gates[start:start + per])
            if torch.is_grad_enabled() and (message.requires_grad or gates.requires_grad or self.weights.requires_grad):
                parts.append(checkpoint(block, *args, use_reentrant=False))
            else:
                parts.append(block(*args))
        return parts[0] if len(parts) == 1 else torch.cat(parts, 0)

    def backward_message(self, edge: int, y: torch.Tensor, gates: torch.Tensor, normaliser: torch.Tensor) -> torch.Tensor:
        """log Σ_z' K_e(z, z') e^{y(z')} per row: `y` `[N, S]`, `gates` `[N, G, G]`, `normaliser` `[N, S]`.

        A state without any supported transition (n = 0) has no mass (`Gated::backward_output`).
        """
        moved = self._chunked(self._backward_block, edge, y, gates)
        return torch.where(torch.isinf(normaliser), torch.full_like(moved, NEG_INF), moved - finite(normaliser))

    def forward_message(self, edge: int, x: torch.Tensor, gates: torch.Tensor, normaliser: torch.Tensor) -> torch.Tensor:
        """log Σ_z e^{x(z)} K_e(z, z') per row (`Gated::forward_message`)."""
        x = torch.where(torch.isinf(normaliser), torch.full_like(x, NEG_INF), x - finite(normaliser))
        return self._chunked(self._forward_block, edge, x, gates)


def initial_law(log_initial: torch.Tensor, initial_gates: torch.Tensor) -> torch.Tensor:
    """Gated initial law log ρ'(z) = log ρ(z) + gate(z) − log Σ (`Intrinsic::initial`), `[D, S]`."""
    weights = log_initial.unsqueeze(0) + initial_gates
    return weights - log_sum(weights, -1, keepdim=True)
