"""CPU H174 load check and scalar-kind attribution on fixed recorded field vectors.

Run ``python -m dre.testing.field_query_report --rows 8``. No extraction or fit is
performed. A scalar-kind shuffle is an input ablation, not a new legal soft state;
its squared query displacement measures use, not task quality.
"""

import argparse
import json
import math
import time

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from dre.head.denoiser import Denoiser, TextBanks
from dre.head.field_query import FIELD_QUERY_KINDS
from dre.head.state import SlotLayout
from dre.layout import BatchLayout
from dre.testing.reference import reference_dir, weights


def earlier_read(tensors, values):
    for name in ("in", "mid", "out"):
        values = F.linear(values, tensors[f"field_query_{name}.weight"].double().t().contiguous(),
                          tensors[f"field_query_{name}.bias"].double())
        if name != "out":
            values = F.gelu(values)
    return values


def scalar_read(query, vectors, kinds):
    widened = tuple(F.gelu(second(F.gelu(first(values))))
                    for first, second, values in zip(query.widen_first, query.widen_second, kinds.unbind(-2)))
    return query.read_features(torch.cat((vectors, kinds.flatten(-2), *widened), -1))


def scalar_attribution(query, raw):
    hidden = query.hidden
    fields = raw[..., :5 * hidden].split(hidden, -1)
    plain = raw[..., 5 * hidden:].split(5, -1)
    features = query.features(fields, plain)
    vectors = features[..., :5 * hidden].detach()
    kinds = features[..., 5 * hidden:5 * hidden + 25].reshape(-1, 5, 5).detach().requires_grad_()
    output = scalar_read(query, vectors, kinds)
    # The derivative is of a declared scalar observable, not a single random channel.
    gradient, = torch.autograd.grad(output.square().sum() / 2, kinds)
    shuffled = kinds.detach().roll(1, 0)
    count = len(FIELD_QUERY_KINDS)
    displacement = []
    with torch.no_grad():
        for subset in range(1 << count):
            mask = torch.tensor([bool(subset & (1 << kind)) for kind in range(count)]).view(1, count, 1)
            changed = scalar_read(query, vectors, torch.where(mask, shuffled, kinds.detach()))
            displacement.append((changed - output.detach()).square().mean().item())
    result = {}
    for kind, name in enumerate(FIELD_QUERY_KINDS):
        credit = sum((displacement[subset | (1 << kind)] - displacement[subset])
                     / (count * math.comb(count - 1, subset.bit_count()))
                     for subset in range(1 << count) if not subset & (1 << kind))
        result[name] = {
            "input_rms": kinds[:, kind].detach().square().mean().sqrt().item(),
            "shuffle_input_rms": (shuffled[:, kind] - kinds[:, kind].detach()).square().mean().sqrt().item(),
            "query_shuffle_rms": math.sqrt(displacement[1 << kind]),
            "query_energy_derivative_rms": gradient[:, kind].square().mean().sqrt().item(),
            "shared_squared_displacement": credit,
        }
    return {"rows": len(raw), "query_rms": output.detach().square().mean().sqrt().item(),
            "all_kinds_query_shuffle_rms": math.sqrt(displacement[-1]), "kinds": result}


def replay(model, recorded, settings, field):
    batch, queries = field.shape[:2]
    lengths = [[end - start + 1 for start, end in row] for row in settings["document_ranges"]]
    layout = BatchLayout.packed(lengths, recorded["input.context.h_final"].shape[1])
    owners = [[None] * queries for _ in range(batch)]
    for owner in settings["slot_owner"]:
        if owner is not None:
            row, document, slot = owner
            owners[row][slot] = (document, slot)
    rows = [[owner for owner in row if owner is not None] for row in owners]
    slots = SlotLayout.from_rows(rows, layout, slots_per_row=queries)
    valid = slots.slot_valid.unsqueeze(-1)
    same = slots.slot_adjacency()
    others = torch.bmm(same.to(field.dtype), field * valid) / same.sum(-1, keepdim=True).clamp_min(1)
    query_module = model.field_query
    contrast = query_module.slot_contrast(torch.cat((field, field - others), -1))
    query = query_module.query_norm(query_module.source_query_position(recorded["input.positions"].double())
                                    + field + contrast + query_module.step_bias).masked_fill(~valid, 0)
    banks = TextBanks(tuple(recorded[f"input.early_bank.{name}"].double() for name in ("key", "value")),
                      tuple(recorded[f"input.final_bank.{name}"][..., :layout.tokens, :].double()
                            for name in ("key", "value")))
    text1, graph1, text2, graph2, final = model.read_slots(query, slots, banks)
    return {"field_query": field, "slot_contrast": contrast, "query": query, "text_reading_1": text1,
            "graph_mixer_1": graph1, "text_reading_2": text2, "graph_mixer_2": graph2, "head_norm": final}


def report(rows):
    root = reference_dir()
    config = json.loads((root / "config.json").read_text())["denoiser"]
    tensors = weights("denoiser.")
    model = Denoiser(config["hidden"], config["heads"], config["head_dim"], config["graph_hidden"]).double().eval()
    model.load_rust(tensors)
    query = model.field_query
    results = []
    for name in ("call0", "call12", "call25"):
        started = time.perf_counter()
        base = root / "cases/head" / name
        recorded = load_file(base.with_suffix(".safetensors"))
        settings = json.loads(base.with_suffix(".json").read_text())
        raw = recorded["output.field_input"].double()
        fields, plain = raw[..., :5 * query.hidden].split(query.hidden, -1), raw[..., 5 * query.hidden:].split(5, -1)
        with torch.no_grad():
            field = query.read_fields(fields, plain)
            earlier = earlier_read(tensors, raw)
            actual_outputs = replay(model, recorded, settings, field)
            earlier_outputs = replay(model, recorded, settings, earlier)
            load_differences = {key: (value - earlier_outputs[key]).abs().max().item()
                                for key, value in actual_outputs.items()}
            comparable = ("field_query", "slot_contrast", "query", "text_reading_1", "graph_mixer_1")
            recorded_differences = {key: (actual_outputs[key] - recorded["output." + key].double()).abs().max().item()
                                    for key in comparable}
            relative = {key: difference / recorded["output." + key].abs().max().item()
                        for key, difference in recorded_differences.items()}
        flat = raw.flatten(0, 1)
        index = torch.linspace(0, len(flat) - 1, min(rows, len(flat))).round().long()
        attribution = scalar_attribution(query, flat[index])
        results.append({"case": name, "load_max_abs": load_differences,
                        "recorded_max_abs": recorded_differences, "recorded_max_relative": relative,
                        "attribution": attribution, "seconds": time.perf_counter() - started})
    return {"device": "cpu", "dtype": "float64", "normalisation": query.normalisation.detach().tolist(),
            "join_width": query.first.in_features,
            "recorded_exclusions": "The second text read used retired summary tokens; the Rust head also used its retired Grassmann layer.",
            "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True, help="evenly spaced recorded slots per call for attribution")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    print(json.dumps(report(args.rows), indent=2))


if __name__ == "__main__":
    main()
