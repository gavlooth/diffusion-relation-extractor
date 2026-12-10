"""Document-local Grassmann encoder operator; sources and adaptations in docs/references/grassmann.md."""

import torch
from torch import nn
from torch.nn import functional

from dre.encoder.streams import zero_padding
from dre.layout import BatchLayout


# Zhang, arXiv:2512.19428v1, sections 3.2 and 4.1.
DEFAULT_RANK = 32
DEFAULT_OFFSETS = (1, 2, 4, 8, 12, 16)


def _plucker(first: torch.Tensor, second: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """Independent i<j coordinates of first wedge second; products round before subtraction."""
    return first[..., i] * second[..., j] - first[..., j] * second[..., i]


@torch.compile(
    backend="inductor",
    fullgraph=True,
    dynamic=True,
    options={"emulate_precision_casts": True, "use_fast_math": False},
)
def _pair_mean(z, ends, offsets, i, j, epsilon):
    # Precision-preserving compilation prevents FMA from turning an exactly zero
    # eager wedge into a residual above epsilon. H179/H180 checked this witness.
    feature = z.new_zeros(*z.shape[:2], i.shape[0])
    counts = torch.zeros(z.shape[:2], dtype=torch.int32, device=z.device)
    for offset in offsets:
        if offset >= z.shape[1]:
            continue
        p = _plucker(z[:, :-offset], z[:, offset:], i, j)
        p = p / torch.linalg.vector_norm(p, dim=-1, keepdim=True).clamp_min(epsilon)
        # Necessary adaptation: packed documents are independent encoder inputs.
        # Padding has end=t-1; no positive-offset edge can begin there.
        allowed = torch.arange(offset, z.shape[1], device=z.device) <= ends[:, :-offset]
        p = p.masked_fill(~allowed.unsqueeze(-1), 0.0)
        # Necessary adaptation: the encoder reads both directions, unlike the
        # causal paper layer. Route one canonical edge with opposite endpoint signs.
        feature = feature + functional.pad(p, (0, 0, 0, offset)) - functional.pad(p, (0, 0, offset, 0))
        count = allowed.to(torch.int32)
        counts = counts + functional.pad(count, (0, offset)) + functional.pad(count, (offset, 0))
    return feature / counts.clamp_min(1).unsqueeze(-1), counts


class GrassmannMixer(nn.Module):
    """Return a zero-initialized residual delta, not the paper layer's full output.

    ``forward(u, layout)`` maps ``[B,T,width]`` to the same shape. Each real token
    averages normalized self-first wedges over existing same-document partners at
    signed ``offsets``. The shared affine projection follows that mean exactly.
    """

    def __init__(
        self,
        width: int,
        *,
        rank: int = DEFAULT_RANK,
        offsets: tuple[int, ...] = DEFAULT_OFFSETS,
        dropout: float = 0.1,
        plucker_epsilon: float = 1e-8,
        layer_norm_epsilon: float = 1e-5,
    ):
        super().__init__()
        offsets = tuple(offsets)
        if width <= 0 or rank < 2:
            raise ValueError("Grassmann width must be positive and rank at least two")
        if not offsets or any(offset <= 0 for offset in offsets) or len(set(offsets)) != len(offsets):
            raise ValueError("Grassmann offsets must be distinct positive distances")
        if plucker_epsilon <= 0 or layer_norm_epsilon <= 0:
            raise ValueError("Grassmann normalization epsilons must be positive")
        self.width, self.rank = width, rank
        self.offsets, self.plucker_epsilon = offsets, plucker_epsilon
        self.reduce = nn.Linear(width, rank)
        self.project = nn.Linear(rank * (rank - 1) // 2, width)
        self.gate = nn.Linear(2 * width, width)
        # Epsilons, dropout and initialization: pinned standalone v4 reproduction.
        self.norm = nn.LayerNorm(width, eps=layer_norm_epsilon)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pairs", torch.triu_indices(rank, rank, offset=1), persistent=False)
        # Necessary adaptation: existing encoder stream writes consume a delta.
        # A new operator must initially add exactly zero without zeroing its internals.
        self.output_gate = nn.Parameter(torch.zeros(width))
        for linear in (self.reduce, self.project, self.gate):
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, u: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        u = zero_padding(u, layout)
        i, j = self.pairs
        feature, counts = _pair_mean(self.reduce(u), layout.doc_end, self.offsets, i, j, self.plucker_epsilon)
        # mean(W*p+b)=W*mean(p)+b only for nonempty partner sets.
        g = self.project(feature).masked_fill((counts == 0).unsqueeze(-1), 0.0)
        alpha = torch.sigmoid(self.gate(torch.cat((u, g), dim=-1)))
        y = self.dropout(self.norm(alpha * u + (1 - alpha) * g))
        return zero_padding(self.output_gate * (y - u), layout)
