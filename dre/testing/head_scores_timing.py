"""GPU forward/backward cost of span prior, pointer, relation and gate scores at snapshot widths.

Run under the remote GPU lock and a 40 GiB systemd memory limit. This excludes the encoder, slot network
and circuit: the resulting HeadOutputs, source values and byte mask are the circuit's inputs.
"""

import gc
import json
import time

import torch

from dre.circuit.circuit import HeadOutputs
from dre.head.pointer import PointerHead
from dre.head.relation import GateScores, RelationScores
from dre.head.span import SpanBand, SpanPrior
from dre.layout import BatchLayout
from dre.testing.reference import reference_dir, weights


def run():
    torch.cuda.set_per_process_memory_fraction(0.3)
    torch.manual_seed(31)
    config = json.loads((reference_dir() / "config.json").read_text())
    hidden, groups = config["denoiser"]["hidden"], config["denoiser"]["gate_groups"]
    pointer, relation, gates = PointerHead(hidden), RelationScores(hidden), GateScores(hidden, groups)
    prior, span_band = SpanPrior.from_rust(config), SpanBand()
    for module, prefix in ((pointer, "denoiser.pointer_head."), (relation, "denoiser.relation_head."),
                           (gates, "denoiser.gate_head."), (prior, "mention_head."), (span_band, "denoiser.")):
        module.load_rust(weights(prefix))
        module.cuda().eval()
    with torch.no_grad():
        from safetensors.torch import load_file
        definitions = load_file(reference_dir() / "cases/head/call0.safetensors")["input.relations"].cuda()
    labels = definitions.shape[0]

    def measure(batch, tokens, slots, report):
        layout = BatchLayout.one_document_per_row([tokens] * batch, tokens, device="cuda")
        owners = torch.zeros(batch, slots, dtype=torch.long, device="cuda")
        source = torch.randn(batch, tokens, hidden, device="cuda", requires_grad=True)
        slot_hidden = torch.randn(batch, slots, hidden, device="cuda", requires_grad=True)
        starts = (torch.zeros_like(slot_hidden),) * 2
        revealed = (torch.zeros(batch, slots, 1, device="cuda"),) * 2
        fixed_tokens = (torch.zeros(batch, slots, tokens + 1, device="cuda"),) * 2
        # All 32 byte classes are legal at real tokens: the most costly supported byte bucket.
        byte_outside = torch.zeros(batch, tokens + 1, 32, dtype=torch.bool, device="cuda")
        byte_outside[:, -1, 1:] = True
        legal_relation = torch.ones(batch, slots, labels, dtype=torch.bool, device="cuda")
        for module in (pointer, relation, gates, prior, span_band):
            module.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        spans = prior(source, layout)
        endpoint, query, byte_source, values, outside = pointer(
            slot_hidden, source, layout, owners, starts, revealed, fixed_tokens, byte_outside, spans.token_priors)
        legal_ends = ~outside[..., :-1]
        for role, field in enumerate((0, 2)):
            endpoint[field + 1] = endpoint[field + 1] + span_band.end_bias(
                role, endpoint[field].log_softmax(-1), spans.band, legal_ends)
        transition, initial = gates(slot_hidden)
        heads = HeadOutputs(definitions, relation(slot_hidden, definitions, legal_relation), endpoint,
                            query, byte_source, transition, initial, no_relation=0)
        tensors = [heads.relation_log_potential, *heads.endpoint_log_potential, heads.byte_queries,
                   heads.byte_source, heads.transition_log_gates, heads.initial_log_gates]
        loss = sum(tensor.masked_fill(~torch.isfinite(tensor), 0).square().mean() for tensor in tensors)
        torch.cuda.synchronize()
        forward = time.perf_counter() - begin
        begin = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        backward = time.perf_counter() - begin
        for tensor in (source, slot_hidden):
            if not torch.isfinite(tensor.grad).all():
                raise ArithmeticError("nonfinite input gradient")
        for module in (pointer, relation, gates, prior, span_band):
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in module.parameters()):
                raise ArithmeticError("nonfinite parameter gradient")
        if report:
            shapes = {"relations": list(definitions.shape), "relation_log_potential": list(heads.relation_log_potential.shape),
                      "endpoint_log_potential": [list(value.shape) for value in endpoint],
                      "byte_queries": list(query.shape), "byte_source": list(byte_source.shape),
                      "transition_log_gates": list(transition.shape), "initial_log_gates": list(initial.shape),
                      "values": list(values.shape), "byte_outside": list(byte_outside.shape), "slot_hidden": list(slot_hidden.shape)}
            print(json.dumps({"documents": batch, "tokens": tokens, "slots": slots, "forward_seconds": forward,
                              "backward_seconds": backward, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                              "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "circuit_inputs": shapes}), flush=True)

    measure(1, 64, 16, False)
    for batch, tokens in ((1, 512), (8, 512), (1, 4096)):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            measure(batch, tokens, 256, True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"documents": batch, "tokens": tokens, "slots": 256, "error": "out of memory; stopped"}), flush=True)
            break


if __name__ == "__main__":
    run()
