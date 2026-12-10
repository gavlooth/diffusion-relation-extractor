"""Difference report for pointer, relation and gate scores against the Rust call recordings.

Run with `python -m dre.testing.head_scores_report`. The outputs are a sanity check, not a parity gate;
absolute and relative maxima are printed for each named score and all three recorded calls.
"""

import json

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from dre.head.pointer import PointerHead
from dre.head.relation import GateScores, RelationScores
from dre.head.span import SpanBand, banded_span_bias
from dre.layout import BatchLayout
from dre.testing.reference import reference_dir, weights


def _difference(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual, expected = actual.double(), expected.double()
    same = actual == expected
    difference = torch.where(same, torch.zeros_like(actual), (actual - expected).abs())
    absolute = difference.max().item() if difference.numel() else 0.0
    finite = torch.isfinite(expected)
    scale = expected[finite].abs().max().item() if finite.any() else 0.0
    return absolute, absolute / scale if scale else (0.0 if absolute == 0 else float("inf"))


def _line(call: str, name: str, actual: torch.Tensor, expected: torch.Tensor) -> str:
    absolute, relative = _difference(actual, expected)
    return f"{call:5s} {name:34s} abs={absolute:.6e} rel={relative:.6e}"


def report() -> list[str]:
    root = reference_dir()
    config = json.loads((root / "config.json").read_text())
    hidden = config["denoiser"]["hidden"]
    relation = RelationScores(hidden)
    relation.load_rust(weights("denoiser.relation_head."))
    gates = GateScores(hidden, config["denoiser"]["gate_groups"])
    gates.load_rust(weights("denoiser.gate_head."))
    span_band = SpanBand()
    span_band.load_rust(weights("denoiser."))
    relation, gates, span_band = (module.double().eval() for module in (relation, gates, span_band))
    lines = []
    for call in ("call0", "call12", "call25"):
        recorded = load_file(root / "cases" / "head" / f"{call}.safetensors")
        settings = json.loads((root / "cases" / "head" / f"{call}.json").read_text())
        reference, _ = load_file(root / "cases" / "circuit" / f"{call}.safetensors"), None
        owners = settings["slot_owner"]
        batch, queries = recorded["output.head_norm"].shape[:2]
        slot_document = torch.full((batch, queries), -1, dtype=torch.long)
        for owner in owners:
            if owner is None:
                continue
            row, document, slot = owner
            slot_document[row, slot] = document
        lengths = [[end - start + 1 for start, end in row] for row in settings["document_ranges"]]
        layout = BatchLayout.packed(lengths, recorded["input.context.h_final"].shape[1])
        inputs = recorded
        byte_outside = inputs["input.context.byte_outside"].bool()
        priors = [inputs[f"input.token_prior.{field}"].double() for field in range(4)]
        start_embeddings = tuple(inputs[f"input.pointer.start_embedding.{role}"].double() for role in range(2))
        start_revealed = tuple(inputs[f"input.pointer.start_revealed.{role}"].double() for role in range(2))
        token_revealed = tuple(inputs[f"input.pointer.start_token_revealed.{role}"].double() for role in range(2))
        pointer = PointerHead(hidden)
        pointer.load_rust(weights("denoiser.pointer_head."))
        pointer = pointer.double().eval()
        with torch.no_grad():
            token, byte_query, byte_source, _, outside = pointer(
                inputs["output.head_norm"].double(), inputs["input.context.h_final"].double(), layout, slot_document,
                start_embeddings, start_revealed, token_revealed, byte_outside, priors)
            for field in range(4):
                lines.append(_line(call, f"pointer token before band {field}", token[field], inputs[f"output.pointer_token_before_band.{field}"].double()))
                lines.append(_line(call, f"pointer byte query {field}", byte_query[field], inputs[f"output.pointer_byte_queries.{field}"].double()))
                lines.append(_line(call, f"circuit byte query {field}", byte_query[field], reference[f"byte.query.{field}"].double()))
            lines.append(_line(call, "pointer byte source", byte_source, inputs["output.byte_source"].double()))
            lines.append(_line(call, "circuit byte source", byte_source, reference["byte.source"].double()))
            domains = torch.isfinite(inputs["output.relation_log_potential"])
            relation_logits = relation(inputs["output.head_norm"].double(), inputs["input.relations"].double(), domains)
            lines.append(_line(call, "relation log potential", relation_logits, inputs["output.relation_log_potential"].double()))
            lines.append(_line(call, "circuit relation potential", relation_logits, reference["upstream.relation_log_potential"].double()))
            transition, initial = gates(inputs["output.head_norm"].double())
            lines.append(_line(call, "transition log gates", transition, inputs["output.transition_log_gates"].double()))
            lines.append(_line(call, "initial log gates", initial, inputs["output.initial_log_gates"].double()))
            starts = []
            for role, field in enumerate((0, 2)):
                predicted = functional.log_softmax(token[field], -1)
                fixed = start_revealed[role].eq(1).expand_as(predicted)
                starts.append(torch.where(fixed, token_revealed[role].log(), predicted))
            missing = slot_document < 0
            legal_ends = (~outside[..., :-1]) & (~missing.unsqueeze(-1))
            band = inputs["input.span_band"].double()
            for role, end_field in enumerate((1, 3)):
                bias = span_band.end_bias(role, starts[role], band, legal_ends)
                final = (token[end_field] + bias).masked_fill(outside, float("-inf"))
                final = final.masked_fill(missing.unsqueeze(-1), 0.0)
                lines.append(_line(call, f"endpoint potential {end_field}", final,
                                   inputs[f"output.endpoint_log_potential.{end_field}"].double()))
                lines.append(_line(call, f"circuit endpoint potential {end_field}", final,
                                   reference[f"upstream.endpoint_log_potential.{end_field}"].double()))
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
