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
MEMORY_LIFT_WIDTHS = (128, 128, 128, 64, 64, 64, 128)
MEMORY_SCALARS = (
    "occupied_precision", "log_occupancy_variance", "occupied_share",
    "log_newborn_slots", "log_newborn_occupied", "newborn_occupied_share",
    "log_resolved_occupied", "log_resolved_slots", "log_unresolved_slots",
    "log_slots", "log_empty_mass", "level", "log_call", "log_occupied",
    "log_tokens", "legal_relation_share", "relation_collision_share", "partial_collision_share",
)


def scalar_lift_width(base_width, memory_width, input_width):
    """Scale production lifts with the memory, keeping room for every input."""
    return max(input_width, base_width * memory_width // 512)


class DocumentMemory(nn.Module):
    """One state per document trajectory, with no cross-document aggregation.

    At head width 512, both pools have width 256 and scalars have width 18.
    Raw scalars and lifted groups are both available alongside the two
    separately RMS-normalised pools. Group widths give the compound occupancy
    and collision observations more room than the single-value groups.
    """

    def __init__(self, pooled_width: int = 256, width: int = 512):
        super().__init__()
        self.width, self.pooled_width = width, pooled_width
        # Preserve room for all saved channels in each scalar group.
        lift_widths = [scalar_lift_width(base, width, len(MEMORY_SCALARS)) for base in MEMORY_LIFT_WIDTHS]
        #: The normalised pools and raw scalars that start every `inputs` read; the decision
        #: readouts read only this part.
        self.raw_read_width = 2 * pooled_width + len(MEMORY_SCALARS)
        self.input_width = self.raw_read_width + sum(lift_widths)
        self.initial_state = nn.Parameter(torch.zeros(width))
        self.scalar_lifts = nn.ModuleList(nn.Linear(len(kind), lift_width)
                                         for kind, lift_width in zip(MEMORY_KINDS, lift_widths, strict=True))
        self.recurrent = nn.GRUCell(self.input_width, width)

    def initial(self, documents: int, device) -> torch.Tensor:
        return self.initial_state.to(device=device).expand(documents, -1)

    def inputs(self, pooled_document, pooled_slots, scalars):
        """The current read, also used without recomputing it by the count head."""
        document = F.rms_norm(pooled_document, (self.pooled_width,), eps=1e-5)
        slots = F.rms_norm(pooled_slots, (self.pooled_width,), eps=1e-5)
        lifted = [F.gelu(layer(scalars[:, list(kind)]))
                  for kind, layer in zip(MEMORY_KINDS, self.scalar_lifts, strict=True)]
        return torch.cat((document, slots, scalars, *lifted), -1)

    def advance_inputs(self, state, inputs):
        return self.recurrent(inputs, state)

    def advance(self, state, pooled_document, pooled_slots, scalars) -> torch.Tensor:
        return self.advance_inputs(state, self.inputs(pooled_document, pooled_slots, scalars))
