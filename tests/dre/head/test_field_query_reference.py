"""Snapshot 12400: exact Python warm start and the recorded Rust query tolerance."""

import json

import pytest
import torch
from safetensors import safe_open

from dre.head.field_query import FieldQuery
from dre.testing.field_query_report import earlier_read
from dre.testing.reference import reference_dir, weights
from dre.head.denoiser import Denoiser
from dre.testing.field_query_report import replay
from dre.testing.reference import case


@pytest.mark.reference(archive=True)
@pytest.mark.parametrize("name", ["call0", "call12", "call25"])
def test_snapshot_queries_keep_the_python_output_and_match_the_recorded_rust_output(name):
    root = reference_dir()
    hidden = json.loads((root / "config.json").read_text())["denoiser"]["hidden"]
    tensors = weights("denoiser.")
    query = FieldQuery(hidden).double().eval()
    query.load_rust(tensors)
    with safe_open(root / "cases/head" / f"{name}.safetensors", framework="pt") as recorded:
        raw = recorded.get_tensor("output.field_input").double()
        expected = recorded.get_tensor("output.field_query")
    with torch.no_grad():
        actual = query.read_fields(raw[..., :5 * hidden].split(hidden, -1), raw[..., 5 * hidden:].split(5, -1))
        # Default float32 comparison tolerances, as for the other head components.
        torch.testing.assert_close(actual.float(), expected)
        small = raw.flatten(0, 1)[:2].contiguous()
        converted = query.read_fields(small[..., :5 * hidden].split(hidden, -1), small[..., 5 * hidden:].split(5, -1))
        assert torch.equal(converted, earlier_read(tensors, small))


@pytest.mark.reference(archive=True)
def test_snapshot_small_denoiser_replay_is_float64_exact():
    root = reference_dir()
    settings = json.loads((root / "config.json").read_text())["denoiser"]
    tensors = weights("denoiser.")
    model = Denoiser(settings["hidden"], settings["heads"], settings["head_dim"], settings["graph_hidden"]).double().eval()
    model.load_rust(tensors)
    recorded, info = case("head", "call25")
    raw = recorded["output.field_input"][:1, :1].double().contiguous()
    recorded["input.positions"] = recorded["input.positions"][:1, :1]
    info["slot_owner"] = [(0, 0, 0)]
    with torch.no_grad():
        converted = model.field_query.read_fields(raw[..., :5 * model.hidden].split(model.hidden, -1),
                                                  raw[..., 5 * model.hidden:].split(5, -1))
        earlier = earlier_read(tensors, raw)
        assert torch.equal(converted, earlier)
        after = replay(model, recorded, info, converted)
        before = replay(model, recorded, info, earlier)
        for name in after:
            assert torch.equal(after[name], before[name]), name
