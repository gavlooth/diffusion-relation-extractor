"""Choose when the next call is the existing last call, never what it accepts.

Extra decoder adaptation to S1/S2. One logit per document/trajectory reads the
shared document memory outside the denoiser and the circuit (D3/D6/D8).
"""

from torch import nn
from dre.head.trajectory import MemoryReadout


class TrajectoryStop(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = MemoryReadout(width)

    def forward(self, memory, scalars):
        return self.readout(memory, scalars)
