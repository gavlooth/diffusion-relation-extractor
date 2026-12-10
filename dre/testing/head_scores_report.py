"""Difference report for pointer, relation and gate scores against the Rust call recordings.

Run with `python -m dre.testing.head_scores_report`. The outputs are a sanity check, not a parity gate;
absolute and relative maxima are printed for each named score and all three recorded calls.
"""

import json

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from dre.circuit.circuit import ChainDocument, source_indices
from dre.head.pointer import PointerHead
from dre.head.relation import GateScores, RelationScores
from dre.head.span import SpanBand, banded_span_bias
from dre.layout import BatchLayout
from dre.testing.reference import reference_dir, weights


def _difference(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, int]:
    """Compare common finite entries; equal infinities agree, unequal nonfinite entries are counted separately."""
    if actual.shape != expected.shape:
        raise ValueError(f"output shapes differ: {tuple(actual.shape)} != {tuple(expected.shape)}")
    actual, expected = actual.double(), expected.double()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    mismatched = (~finite & (actual != expected)).sum().item()
    absolute = (actual[finite] - expected[finite]).abs().max().item() if finite.any() else 0.0
    scale = expected[finite].abs().max().item() if finite.any() else 0.0
    relative = absolute / scale if scale else (0.0 if absolute == 0 else float("inf"))
    return absolute, relative, mismatched


def _line(call: str, name: str, actual: torch.Tensor, expected: torch.Tensor) -> str:
    absolute, relative, mismatched = _difference(actual, expected)
    return f"{call:6s} {name:34s} abs={absolute:.6e} rel={relative:.6e} mask_mismatch={mismatched}"


def _circuit_slots(tensor: torch.Tensor, settings: dict) -> torch.Tensor:
    """Gather head rows into chain documents, repeating the last live slot at chain padding (`chain_circuit.rs:1088`)."""
    slots = settings["queries"]
    return torch.stack([tensor[document["row"], (document["slots"] + [document["slots"][-1]] * slots)[:slots]]
                        for document in settings["documents"]])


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
        reference = load_file(root / "cases" / "circuit" / f"{call}.safetensors")
        circuit_settings = json.loads((root / "cases" / "circuit" / f"{call}.json").read_text())
        documents = [ChainDocument(document["row"], *settings["document_ranges"][document["row"]][document["source_document"]],
                                   tuple(document["slots"])) for document in circuit_settings["documents"]]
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
                lines.append(_line(call, f"circuit byte query {field}", _circuit_slots(byte_query[field], circuit_settings),
                                   reference[f"byte.query.{field}"].double()))
            lines.append(_line(call, "pointer byte source", byte_source, inputs["output.byte_source"].double()))
            physical = byte_source.shape[1]
            index, _ = source_indices(documents, physical, reference["byte.source"].shape[1], byte_source.device)
            compact_source = byte_source.reshape(-1, byte_source.shape[-1])[index].reshape_as(reference["byte.source"])
            lines.append(_line(call, "circuit byte source", compact_source, reference["byte.source"].double()))
            domains = torch.isfinite(inputs["output.relation_log_potential"])
            relation_logits = relation(inputs["output.head_norm"].double(), inputs["input.relations"].double(), domains)
            lines.append(_line(call, "relation log potential", relation_logits, inputs["output.relation_log_potential"].double()))
            lines.append(_line(call, "circuit upstream relation", relation_logits, reference["upstream.relation_log_potential"].double()))
            lines.append(_line(call, "circuit relation potential", _circuit_slots(relation_logits, circuit_settings),
                               reference["potential.0"].double()))
            transition, initial = gates(inputs["output.head_norm"].double())
            lines.append(_line(call, "transition log gates", transition, inputs["output.transition_log_gates"].double()))
            lines.append(_line(call, "initial log gates", initial, inputs["output.initial_log_gates"].double()))
            starts = []
            for role, field in enumerate((0, 2)):
                predicted = functional.log_softmax(token[field], -1).masked_fill((slot_document < 0).unsqueeze(-1), float("-inf"))
                fixed = start_revealed[role].eq(1).expand_as(predicted)
                starts.append(torch.where(fixed, token_revealed[role].log(), predicted))
            missing = slot_document < 0
            legal_ends = (~outside[..., :-1]) & (~missing.unsqueeze(-1))
            band = inputs["input.span_band"].double()
            endpoints = list(token)
            for role, end_field in enumerate((1, 3)):
                bias = span_band.end_bias(role, starts[role], band, legal_ends)
                final = (token[end_field] + bias).masked_fill(outside, float("-inf"))
                endpoints[end_field] = final.masked_fill(missing.unsqueeze(-1), 0.0)
            for field, final in enumerate(endpoints):
                lines.append(_line(call, f"endpoint potential {field}", final,
                                   inputs[f"output.endpoint_log_potential.{field}"].double()))
                lines.append(_line(call, f"circuit upstream endpoint {field}", final,
                                   reference[f"upstream.endpoint_log_potential.{field}"].double()))
                lines.append(_line(call, f"circuit endpoint potential {field}", _circuit_slots(final, circuit_settings),
                                   reference[f"potential.{field + 1}"].double()))
    return lines


if __name__ == "__main__":
    print("\n".join(report()))
