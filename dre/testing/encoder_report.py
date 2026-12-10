"""Sanity report: the Python encoder with the weights of snapshot 12400 beside the recorded Rust encoder.

    python -m dre.testing.encoder_report [case]

Compares unchanged operators on their original Rust inputs. The two whole-bank rows instead measure
intentional warm-start drift: the Grassmann blocks begin at zero delta, not at the trained attention
outputs. This is a report, not a parity requirement.
"""

import json
import sys

import torch
from safetensors.torch import load_file

from dre.encoder.encoder import Encoder, EncoderSettings
from dre.encoder.rust_weights import tensors_under
from dre.encoder.schedule import OperatorKind
from dre.layout import BatchLayout
from dre.testing.reference import case, reference_dir


def line(name: str, actual: torch.Tensor, expected: torch.Tensor, valid: torch.Tensor) -> str:
    """Largest difference over real positions, absolute and relative to the largest recorded value."""
    mask = valid.reshape(valid.shape[:2] + (1,) * (expected.dim() - 2)).expand_as(expected) > 0
    difference = (actual.double() - expected.double()).abs()[mask].max().item()
    scale = expected.double().abs()[mask].max().item()
    return f"{name:28s} largest difference {difference:9.3e}   recorded up to {scale:9.3e}   relative {difference / scale:9.3e}"


def report(case_name: str) -> list[str]:
    config = json.loads((reference_dir() / "config.json").read_text())
    encoder = Encoder(EncoderSettings.from_rust(config))
    encoder.load_rust(tensors_under(load_file(reference_dir() / "weights.safetensors"), "encoder."))
    encoder = encoder.double().eval()
    recorded, settings = case("encoder", case_name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    lines = []
    with torch.no_grad():
        for index, block in enumerate(encoder.backbone.blocks):
            if block.kind is OperatorKind.GRASSMANN:
                continue
            output = block.operator(recorded[f"stage{index}.read"].double(), layout)
            lines.append(line(f"block {index:2d} {block.kind.value}", output, recorded[f"stage{index}.operator_out"], layout.valid))
        banks = encoder(recorded["input_ids"].long(), layout)
    lines.append(line("warm-start drift: h_early", banks.h_early, recorded["h_early"], layout.valid))
    lines.append(line("warm-start drift: h_final", banks.h_final, recorded["h_final"], layout.valid))
    return lines


if __name__ == "__main__":
    print("\n".join(report(sys.argv[1] if len(sys.argv) > 1 else "three-documents")))
