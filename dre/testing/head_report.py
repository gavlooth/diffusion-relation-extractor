"""Per-part head differences on the recorded inputs from snapshot 12400."""

import json
import sys

import torch

from dre.head.field_query import FieldQuery
from dre.head.slot_mixer import SlotMixer
from dre.head.text_read import TextRead
from dre.testing.reference import case, reference_dir, weights


def _difference(name, actual, expected):
    actual, expected = actual.double(), expected.double()
    same = actual == expected
    delta = torch.where(same, torch.zeros_like(actual), (actual - expected).abs())
    absolute = delta.max().item() if delta.numel() else 0.0
    scale = expected.abs().max().item() if expected.numel() else 0.0
    relative = absolute / max(scale, torch.finfo(torch.float64).tiny)
    return f"{name:25s} absolute={absolute:.6e} relative={relative:.6e}"


def _adjacency(offsets, edges, batch, queries):
    result = torch.zeros(batch, queries, queries, dtype=torch.bool)
    offsets, edges = offsets.tolist(), edges.tolist()
    for query in range(batch * queries):
        row, local_query = divmod(query, queries)
        for edge in edges[offsets[query]:offsets[query + 1]]:
            if edge != query and edge // queries == row:
                result[row, local_query, edge % queries] = True
    return result


def report(case_name: str):
    tensors, _ = case("head", case_name)
    config = json.loads((reference_dir() / "config.json").read_text())["denoiser"]
    snapshot = weights("denoiser.")
    hidden = config["hidden"]
    field = FieldQuery(hidden)
    field.load_rust(snapshot)
    field.eval()
    b, q, _ = tensors["input.query"].shape
    lines = []
    with torch.no_grad():
        x = tensors["input.field_input"]
        query = field.field_query_out(torch.nn.functional.gelu(
            field.field_query_mid(torch.nn.functional.gelu(field.field_query_in(x)))))
        lines.append(_difference("field query", query, tensors["output.field_query"]))

        early = TextRead(hidden, config["heads"], config["head_dim"])
        early.load_rust(snapshot, "sparse_global_attention_1")
        early.eval()
        original_query = tensors["output.query"]
        early_bank = (tensors["input.early_bank.key"], tensors["input.early_bank.value"])
        outside = tensors["input.context.attention_outside"].bool()
        text1 = early(original_query, early_bank, outside)
        lines.append(_difference("early text read", text1, tensors["output.text_reading_1"]))

        adjacency = _adjacency(tensors["input.graph_offsets"], tensors["input.graph_edges"], b, q)
        graph = SlotMixer(hidden, config["heads"], config["head_dim"], config["graph_hidden"])
        graph.load_rust(snapshot, "graph")
        graph.eval()
        graph1 = graph(text1, adjacency)
        lines.append(_difference("first slot mixer", graph1, tensors["output.graph_mixer_1"]))

        final = TextRead(hidden, config["heads"], config["head_dim"])
        final.load_rust(snapshot, "sparse_global_attention_2")
        final.eval()
        final_bank = (tensors["input.final_bank.key"], tensors["input.final_bank.value"])
        relay_outside = tensors["input.context.relay_documents_outside"].bool()
        relay_outside = relay_outside.unsqueeze(-1).expand(-1, -1, -1, 16).reshape(b, q, -1)
        text2 = final(graph1, final_bank, torch.cat((outside, relay_outside), -1))
        lines.append(_difference("final text and relays", text2, tensors["output.text_reading_2"]))

        graph_final = SlotMixer(hidden, config["heads"], config["head_dim"], config["graph_hidden"])
        graph_final.load_rust(snapshot, "graph_final")
        graph_final.eval()
        graph2 = graph_final(text2, adjacency)
        lines.append(_difference("second slot mixer", graph2, tensors["output.graph_mixer_2"]))
        head_norm = torch.nn.functional.rms_norm(graph2, (hidden,), snapshot["head_norm.gamma"], 1e-5)
        lines.append(_difference("head norm", head_norm, tensors["output.head_norm"]))
    return lines


if __name__ == "__main__":
    for name in sys.argv[1:] or ("call0", "call12", "call25"):
        print(name)
        print("\n".join(report(name)))
