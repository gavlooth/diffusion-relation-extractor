"""Choose when the next call is the existing last call, never what it accepts.

Extra decoder adaptation to S1/S2. The expected signed F1 advantage of
continuing reads shared memory outside the denoiser and circuit (D3/D6/D8).
"""

from torch import nn
from dre.head.trajectory import MemoryReadout


class TrajectoryStop(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = MemoryReadout(width)

    def forward(self, memory, scalars):
        # Orient the existing readout toward continuing, preserving its learned
        # action preference when training starts from the previous stop weights.
        return -self.readout(memory, scalars)
