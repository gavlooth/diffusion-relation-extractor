"""Document-local decision memory, outside the denoiser and the joint circuit.

Extra adaptation to S1/S2: a fact set has an unknown size, so decisions about
opening slots read a recurrent document summary. Annotation queries and circuit
factors never read this state (D3). Its width is the slot memory's width.
"""

import torch
from torch import nn
import torch.nn.functional as F


# Each scalar kind has its own lift. Indices refer to MEMORY_SCALARS below.
MEMORY_KINDS = ((0, 1, 2, 13), (3, 4, 5), (6, 7, 8, 9, 10), (11,), (12,), (14, 15), (16, 17))
MEMORY_SCALARS = (
    "occupied_precision", "log_occupancy_variance", "occupied_share",
    "log_newborn_slots", "log_newborn_occupied", "newborn_occupied_share",
    "log_resolved_occupied", "log_resolved_slots", "log_unresolved_slots",
    "log_slots", "log_empty_mass", "level", "log_call", "log_occupied",
    "log_tokens", "legal_relation_share", "relation_collision_share", "partial_collision_share",
)


class DocumentMemory(nn.Module):
    """One state per document trajectory, with no cross-document aggregation.

    At head width 512, both pools have width 256 and scalars have width 18.
    Each kind is widened to the total scalar width (18); the current read is
    therefore 2*256 + 7*18 = 638 wide. Only the recurrent state is compressed:
    its 512 channels match the slot memory. All intermediate lifts are at least
    as wide as what they read. Vector blocks are RMS-normalised separately.
    """

    def __init__(self, pooled_width: int = 256, width: int = 512):
        super().__init__()
        self.width, self.pooled_width = width, pooled_width
        self.scalar_width = len(MEMORY_SCALARS)
        self.input_width = 2 * pooled_width + len(MEMORY_KINDS) * self.scalar_width
        self.initial_state = nn.Parameter(torch.zeros(width))
        self.scalar_lifts = nn.ModuleList(nn.Linear(len(kind), self.scalar_width) for kind in MEMORY_KINDS)
        self.recurrent = nn.GRUCell(self.input_width, width)

    def initial(self, documents: int, device) -> torch.Tensor:
        return self.initial_state.to(device=device).expand(documents, -1)

    def inputs(self, pooled_document, pooled_slots, scalars):
        """The current read, also used without recomputing it by the count head."""
        document = F.rms_norm(pooled_document, (self.pooled_width,))
        slots = F.rms_norm(pooled_slots, (self.pooled_width,))
        lifted = [F.gelu(layer(scalars[:, list(kind)]))
                  for kind, layer in zip(MEMORY_KINDS, self.scalar_lifts, strict=True)]
        return torch.cat((document, slots, *lifted), -1)

    def advance_inputs(self, state, inputs):
        return self.recurrent(inputs, state)

    def advance(self, state, pooled_document, pooled_slots, scalars) -> torch.Tensor:
        return self.advance_inputs(state, self.inputs(pooled_document, pooled_slots, scalars))
