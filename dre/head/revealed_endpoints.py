"""Sparse source aliases and their exact inputs for revealed endpoints."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from dre.circuit.log_space import sum_rows
from dre.head.pointer import POINTER_TILE_BYTES


@dataclass(frozen=True)
class EndpointAliases:
    first_boundary: torch.Tensor  # [D], index of the document's first canonical boundary
    point_offsets: torch.Tensor  # [M+1], positions in token and byte for each boundary
    token: torch.Tensor  # [A], row-local source token of each alias
    byte: torch.Tensor  # [A], byte offset of each alias

    @classmethod
    def from_dense(cls, alias, counts, device):
        counts = torch.as_tensor(counts, dtype=torch.long, device="cpu")
        ends = counts.cumsum(0)
        first = ends - counts
        flat = alias.cpu().flatten(1)
        docs, positions = ((flat >= 0) & (flat < counts[:, None])).nonzero(as_tuple=True)
        canonical = first[docs] + flat[docs, positions]
        order = canonical.argsort(stable=True)
        classes = alias.shape[-1]
        physical = positions[order]
        offsets = F.pad(torch.bincount(canonical, minlength=int(counts.sum())).cumsum(0), (1, 0))
        return cls(first.to(device), offsets.to(device), (physical // classes).to(device),
                   (physical % classes).to(device))

    def points(self, boundaries):
        """Return each point's position and owning input boundary, without rectangular padding."""
        first = self.point_offsets[boundaries]
        counts = self.point_offsets[boundaries + 1] - first
        owner = torch.repeat_interleave(counts)
        at = torch.arange(owner.numel(), device=owner.device) + (first - counts.cumsum(0) + counts)[owner]
        return at, owner, counts


@dataclass
class _EndpointValues:
    """Source-only endpoint inputs, indexed by the original source's canonical boundaries."""

    ready: torch.Tensor | None = None
    marginals: torch.Tensor | None = None  # [A,2], exact token and byte mass at each point
    moments: torch.Tensor | None = None  # [M,R]

    @torch.no_grad()
    def fill(self, aliases, keys, rows, source, offsets, tokens, classes, rank):
        if self.ready is None:
            boundaries = aliases.point_offsets.numel() - 1
            # An inference read may be followed by an attached read of the same encoded source.
            with torch.inference_mode(False):
                self.ready = source.new_zeros(boundaries, dtype=torch.bool)
                self.marginals = source.new_zeros(aliases.token.numel(), 2)
                self.moments = source.new_zeros(boundaries, rank)
        new = ~self.ready[keys]
        keys, rows = keys[new], rows[new]
        if not keys.numel():
            return
        counts = aliases.point_offsets[keys + 1] - aliases.point_offsets[keys]
        single = counts == 1
        one = aliases.point_offsets[keys[single]]
        self.marginals[one] = 1
        self.moments[keys[single]] = (source[rows[single], aliases.token[one], :rank] *
                                      offsets[aliases.byte[one], :rank])

        multiple = counts > 1
        many, many_rows = keys[multiple], rows[multiple].tolist()
        # A dense alias mass lives only while an uncomputed multi-alias boundary needs it.
        bytes_per_boundary = tokens * classes * source.element_size()
        per_tile = max(1, POINTER_TILE_BYTES // max(1, bytes_per_boundary))
        for first in range(0, len(many_rows), per_tile):
            tile = many[first:first + per_tile]
            at, owner, alias_count = aliases.points(tile)
            token, byte = aliases.token[at], aliases.byte[at]
            mass = source.new_zeros(tile.numel(), tokens, classes)
            mass[owner, token, byte] = mass.new_ones(owner.numel()) / alias_count[owner]
            self.marginals[at] = torch.stack((mass.sum(-1)[owner, token], mass.sum(1)[owner, byte]), -1)
            # Keep the original token and byte reduction geometry for multi-alias moments.
            self.moments[tile] = torch.stack([
                torch.einsum("tc,tr,cr->r", weights, source[row, :tokens, :rank], offsets[:classes, :rank])
                for weights, row in zip(mass.unbind(), many_rows[first:first + per_tile], strict=True)
            ])
        self.ready[keys] = True


def _version(tensor):
    return None if tensor.is_inference() else tensor._version


@dataclass(frozen=True)
class RevealedEndpointCache:
    """Bind the shared lookup values to the source view and offset features that generated them."""

    source: torch.Tensor
    offsets: torch.Tensor
    aliases: EndpointAliases
    values: _EndpointValues = field(default_factory=_EndpointValues)
    versions: tuple = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "versions", (_version(self.source), _version(self.offsets)))

    def for_tensors(self, source, offsets, aliases):
        if (source is self.source and offsets is self.offsets and aliases.point_offsets is self.aliases.point_offsets
                and self.versions == (_version(source), _version(offsets))):
            return self.values
        return _EndpointValues()

    def select_rows(self, previous_source, previous_offsets, source, offsets, aliases):
        """Bind a detached or row-selected view of the same immutable source."""
        values = self.for_tensors(previous_source, previous_offsets, aliases)
        return RevealedEndpointCache(source, offsets, aliases, values)


class RevealedMoment(torch.autograd.Function):
    """Adjoint of the exact source moments, without storing one dense mass and copy per endpoint."""

    @staticmethod
    def forward(ctx, moments, source, offsets, rows, owners, token, byte, probability):
        ctx.save_for_backward(source if offsets.requires_grad else None,
                              offsets if source.requires_grad else None,
                              rows, owners, token, byte, probability)
        ctx.source_shape = source.shape
        ctx.offset_shape = offsets.shape
        return moments

    @staticmethod
    def backward(ctx, gradient):
        source, offsets, rows, owners, token, byte, probability = ctx.saved_tensors
        batch, positions, width = ctx.source_shape
        classes, offset_width = ctx.offset_shape
        rank = gradient.shape[-1]
        source_gradient = offset_gradient = None
        if offsets is not None:
            point_gradient = (gradient[owners] * offsets[byte, :rank]) * probability[:, None]
            # Normally a token contributes one byte to a boundary. A manually built support
            # can repeat it. Sum within the endpoint before adding to other endpoints.
            keys, lengths = (owners * positions + token).unique_consecutive(return_counts=True)
            if keys.numel() != owners.numel():
                point_gradient = torch.segment_reduce(point_gradient, "sum", lengths=lengths, unsafe=True)
            source_at = rows[keys // positions] * positions + keys % positions
            # Assignment to individual endpoints previously accumulated from the last endpoint first.
            source_gradient = sum_rows(point_gradient.flip((0,)), source_at.flip((0,)), batch * positions)
            source_gradient = F.pad(source_gradient.reshape(batch, positions, rank), (0, width - rank))
        if source is not None:
            token_value = source[rows[owners], token, :rank] * probability[:, None]
            keys, grouped = (owners * classes + byte).unique(sorted=True, return_inverse=True)
            across_tokens = sum_rows(token_value, grouped, keys.numel())
            across_endpoints = gradient[keys // classes] * across_tokens
            offset_gradient = sum_rows(across_endpoints.flip((0,)), (keys % classes).flip((0,)), classes)
            offset_gradient = F.pad(offset_gradient, (0, offset_width - rank))
        return None, source_gradient, offset_gradient, None, None, None, None, None
