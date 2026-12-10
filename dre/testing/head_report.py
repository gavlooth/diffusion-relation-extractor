"""Per-part recorded-input and complete core-chain comparisons with snapshot 12400.

The dump stores projected early K/V and projected relays, not their encoder inputs.
Supplied-field flags and relation-domain support are read from the recorded field
input and masked potential respectively; neither is exported separately by Rust.
"""

import json
import sys

import torch
from torch.nn import functional as F

from dre.head.denoiser import Denoiser, TextBanks, _slot_positions
from dre.head.state import SlotLayout, SoftMask, SourceSupport, soft_evidence_factors
from dre.layout import BatchLayout
from dre.testing.reference import case, reference_dir, weights


def _difference(name, actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: computed {actual.shape}, recorded {expected.shape}")
    actual, expected = actual.double(), expected.double()
    delta = torch.where(actual == expected, torch.zeros_like(actual), (actual - expected).abs())
    absolute = delta.max().item() if delta.numel() else 0.0
    scale = expected.abs().max().item() if expected.numel() else 0.0
    relative = absolute / max(scale, torch.finfo(torch.float64).tiny)
    return f"{name:35s} absolute={absolute:.6e} relative={relative:.6e}"


def recorded_inputs(tensors, meta):
    """The exported call inputs in the core's public layouts (no reference outputs)."""
    b, q, _ = tensors["input.revealed"].shape
    tokens = tensors["input.context.h_final"].shape[1]
    layout = BatchLayout.packed([[last - first + 1 for first, last in row]
                                 for row in meta["document_ranges"]], tokens)
    document = torch.full((b, q), -1, dtype=torch.long)
    global_document, logical = document.clone(), document.clone()
    row_offsets = [sum(len(row) for row in meta["document_ranges"][:r]) for r in range(b)]
    for index, owner in enumerate(meta["slot_owner"]):
        if owner is not None:
            row, doc, slot_id = owner
            position = index % q
            document[row, position] = doc
            global_document[row, position] = row_offsets[row] + doc
            logical[row, position] = slot_id
    slots = SlotLayout(document, global_document, logical, tensors["input.slot_valid"].bool(),
                       tensors["input.slot_first"], tensors["input.slot_last"])
    covers = [[(point["start"], point["end"]) for point in row if point is not None]
              for row in meta["token_offsets"]]
    legal_offsets = [[point["valid_offsets"] for point in row if point is not None]
                     for row in meta["token_offsets"]]
    support = SourceSupport.from_layout(layout, covers, meta["shape"]["byte_classes"],
                                        valid_offsets=legal_offsets)
    early = tuple(tensors[f"input.early_bank.{name}"] for name in ("key", "value"))
    final = tuple(tensors[f"input.final_bank.{name}"] for name in ("key", "value"))
    relay_count = meta["relays"]["slots_per_document"]
    relay_owner = torch.arange(meta["relays"]["documents_per_row"]).repeat_interleave(relay_count)
    banks = TextBanks(early, final, tensors["input.projected_relays"], relay_owner.unsqueeze(0).expand(b, -1))
    soft = None
    if "input.mask.relation" in tensors:
        soft = SoftMask(
            tensors["input.mask.relation"], tensors["input.mask.evidence_relation"],
            torch.stack([tensors[f"input.mask.token.{f}"] for f in range(4)], 2),
            tensors["input.mask.byte"], tensors["input.mask.inactive"],
            tensors["input.mask.endpoint_interactions"],
            torch.stack([tensors[f"input.mask.evidence_canonical.{f}"] for f in range(4)], 2),
            tensors["input.mask.entropy"], tensors["input.mask.present"].bool())
    return layout, slots, support, banks, soft


def report(case_name: str):
    tensors, meta = case("head", case_name)
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = config["denoiser"]
    snapshot = weights("denoiser.")
    model = Denoiser(settings["hidden"], settings["heads"], settings["head_dim"],
                     settings["graph_hidden"], config["encoder"]["backbone"]["d_model"]).eval()
    model.load_rust(snapshot)
    field = model.field_query
    layout, slots, support, banks, soft = recorded_inputs(tensors, meta)
    invalid = ~slots.slot_valid.unsqueeze(-1)
    adjacency = slots.slot_adjacency()
    lines = []

    def compare(name, actual, expected):
        lines.append(_difference(name, actual, tensors[expected] if isinstance(expected, str) else expected))

    with torch.no_grad():
        positions = _slot_positions(slots, model.hidden, slots.logical_id.device)
        compare("slot positions", positions, "input.positions")
        identity = field.source_query_position(tensors["input.positions"])
        compare("position projection", identity, "output.position_identity")
        x = tensors["output.field_input"]
        supplied = x[..., 5 * model.hidden + 10:5 * model.hidden + 15]
        field.bind_pointer_embeddings(snapshot["pointer_head.masks"])
        revealed = tensors["input.revealed"].bool()
        relation_values = tensors["input.relation_value"]
        token_values = torch.stack([tensors[f"input.token_value.{f}"] for f in range(4)], 2)
        inactive = tensors["input.inactive_value"]
        closed = relation_values[..., meta["no_relation"]].eq(1) | inactive.eq(1).any(-1)
        early_outside, final_outside = banks.masks(slots)
        compare("early attention mask", early_outside, tensors["input.context.attention_outside"].bool())
        recorded_relay = tensors["input.context.relay_documents_outside"].bool().repeat_interleave(
            meta["relays"]["slots_per_document"], -1)
        compare("final attention mask", final_outside, torch.cat((
            tensors["input.context.attention_outside"].bool(), recorded_relay), -1))
        query, field_input, chain_field, contrast, strength, starts = field(
            tensors["input.relations"], relation_values, token_values, tensors["input.byte_value"],
            inactive, tensors["input.revealed_interactions"], revealed, supplied, soft,
            tensors["input.context.values"], tensors["input.context.offset_features"], positions,
            slots.slot_document, slots.slot_valid, closed)
        compare("field input from call inputs", field_input, "output.field_input")
        if soft is not None:
            compare("soft-mask strength", strength, "output.soft_mask_strength")
        isolated_field = field.field_query_out(F.gelu(field.field_query_mid(F.gelu(field.field_query_in(x)))))
        compare("field query / isolated", isolated_field, "output.field_query")
        own = tensors["output.field_query"]
        other_mean = adjacency.to(own.dtype) @ own / adjacency.sum(-1, keepdim=True).clamp_min(1)
        isolated_contrast = field.slot_contrast(torch.cat((own, own - other_mean), -1))
        compare("slot contrast / isolated", isolated_contrast, "output.slot_contrast")
        isolated_query = field.query_norm(identity + own + tensors["output.slot_contrast"] + field.step_bias)
        compare("query norm / isolated", isolated_query.masked_fill(invalid, 0), "output.query")
        compare("early text / isolated", model.text_read_1(tensors["output.query"], banks.early, early_outside),
                "output.text_reading_1")
        compare("slot mixer 1 / isolated", model.slot_mixer_1(tensors["output.text_reading_1"], adjacency).masked_fill(invalid, 0),
                "output.graph_mixer_1")
        compare("final text / isolated", model.text_read_2(tensors["output.graph_mixer_1"], banks.final, final_outside).masked_fill(invalid, 0),
                "output.text_reading_2")
        compare("slot mixer 2 / isolated", model.slot_mixer_2(tensors["output.text_reading_2"], adjacency).masked_fill(invalid, 0),
                "output.graph_mixer_2")
        compare("head norm / isolated", model.head_norm(tensors["output.grassmann"]).masked_fill(invalid, 0), "output.head_norm")
        compare("zero Grassmann reference", tensors["output.grassmann"], "output.graph_mixer_2")
        for role, embedding in enumerate(starts):
            compare(f"start embedding {role}", embedding, f"input.pointer.start_embedding.{role}")
        for f in range(4):
            mass = token_values[:, :, f] * revealed[..., f + 1:f + 2]
            if soft is not None:
                mass = mass + soft.token[:, :, f] * strength[..., f + 1:f + 2]
            compare(f"expected source {f}", mass @ tensors["input.context.values"], f"output.expected_source_value.{f}")
        compare("field query / chain", chain_field, "output.field_query")
        compare("slot contrast / chain", contrast, "output.slot_contrast")
        compare("query norm / chain", query, "output.query")
        chain = model.read_slots(query, slots, banks)
        for name, result, recorded in zip(
                ("early text", "slot mixer 1", "final text", "slot mixer 2", "head norm"), chain,
                ("text_reading_1", "graph_mixer_1", "text_reading_2", "graph_mixer_2", "head_norm")):
            compare(name + " / chain", result, "output." + recorded)
        if soft is not None:
            relation_legal = torch.isfinite(tensors["output.relation_log_potential"])
            count = support.boundary_counts[slots.document_index.clamp_min(0)] + 1
            endpoint_legal = torch.arange(soft.evidence_canonical.shape[-1]) < count[..., None]
            endpoint_legal = endpoint_legal[:, :, None].expand_as(soft.evidence_canonical)
            relation_factor, endpoint_factors = soft_evidence_factors(
                soft, strength, F.softplus(model.soft_evidence), relation_legal, endpoint_legal,
                revealed, meta["no_relation"])
            compare("relation evidence", relation_factor, "output.virtual_evidence.relation")
            for f in range(4):
                compare(f"endpoint evidence {f}", endpoint_factors[f], f"output.virtual_evidence.canonical.{f}")
    return lines


if __name__ == "__main__":
    for name in sys.argv[1:] or ("call0", "call12", "call25"):
        print(name)
        print("\n".join(report(name)))
