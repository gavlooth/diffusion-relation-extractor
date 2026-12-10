"""Outputs recorded from the Rust build, and the comparison of a part with them.

Layout of the reference directory (`$DRE_REFERENCE`, default `~/dre-scratch/reference/12400`):

    weights.safetensors            every tensor of snapshot 12400 under its Rust parameter path
    cases/<part>/<case>.safetensors  inputs and outputs of one part on one input
    cases/<part>/<case>.json         what cannot be a tensor: document lengths, settings, random keys

A recorded output `name` comes with `name.f64`, the same output computed in 64-bit by the Rust build, or,
where the Rust part cannot run in 64-bit, with `name.allowed`, a scalar holding the largest difference
measured between two Rust computations of that output (the case's settings say which two).
"""

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file


def reference_dir() -> Path:
    return Path(os.environ.get("DRE_REFERENCE", Path.home() / "dre-scratch/reference/12400"))


def weights(prefix: str) -> dict[str, torch.Tensor]:
    """Tensors of the snapshot whose path starts with `prefix`, keyed by the rest of the path."""
    found = {
        name[len(prefix):]: tensor
        for name, tensor in load_file(reference_dir() / "weights.safetensors").items()
        if name.startswith(prefix)
    }
    if not found:
        raise KeyError(f"no snapshot tensor starts with {prefix!r}")
    return found


def case(part: str, name: str) -> tuple[dict[str, torch.Tensor], dict]:
    """Recorded tensors and settings of one case of one part."""
    base = reference_dir() / "cases" / part / name
    tensors = load_file(base.with_suffix(".safetensors"))
    settings_path = base.with_suffix(".json")
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    return tensors, settings


def assert_matches(actual: torch.Tensor, recorded: dict[str, torch.Tensor], name: str) -> None:
    """`actual` equals the recorded output `name`.

    With a 64-bit recording, `actual` (computed in 64-bit) may differ from it by at most the largest
    difference between the Rust build's own 32-bit and 64-bit outputs. Otherwise `actual` may differ
    from the 32-bit recording by at most the recorded `name.allowed`.
    """
    expected = recorded[name]
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape {tuple(actual.shape)}, recorded {tuple(expected.shape)}")
    precise = recorded.get(f"{name}.f64")
    if precise is not None:
        allowed = (expected.double() - precise).abs().max().item()
        difference = (actual.double() - precise).abs().max().item()
    else:
        allowed = recorded[f"{name}.allowed"].item()
        difference = (actual.float() - expected).abs().max().item()
    if not difference <= allowed:
        raise AssertionError(f"{name}: largest difference {difference:.3e}, allowed {allowed:.3e}")
