"""One cached-source core call, forward/backward, growing to the requested GPU shapes.

Run under the repository's GPU lock and systemd memory limit. This measures the
core through head norm, not the pointer projections, circuit, encoder or optimiser.
"""

import gc
import json
import time

import torch

from dre.head.denoiser import Denoiser
from dre.head.state import FieldState, SlotLayout, SoftMask, SourceSupport
from dre.layout import BatchLayout
from dre.testing.reference import reference_dir, weights


def measure(model, snapshot, batch, tokens, queries, relay_width, relay_streams):
    hidden = model.hidden
    device = torch.device("cuda")
    layout = BatchLayout.one_document_per_row([tokens] * batch, tokens, device=device)
    slots = SlotLayout.from_rows([[(0, q) for q in range(queries)] for _ in range(batch)], layout)
    support = SourceSupport.from_layout(layout, [[(t, t + 1) for t in range(tokens)] for _ in range(batch)],
                                        byte_classes=32)
    early = torch.randn(batch, tokens, hidden, device=device, requires_grad=True)
    final = torch.randn(batch, tokens, hidden, device=device, requires_grad=True)
    relays = torch.randn(batch, 16, relay_streams, relay_width, device=device, requires_grad=True)
    values = torch.randn(batch, tokens + 1, hidden, device=device, requires_grad=True)
    offsets = torch.randn(32, hidden, device=device, requires_grad=True)
    relations = torch.randn(638, hidden, device=device, requires_grad=True)
    masks = snapshot["pointer_head.masks"].to(device).requires_grad_()
    # Full soft feedback, including joint source/offset moments; no alias tensor is
    # needed during a core call. C=32 is the production byte-axis bucket.
    relation_log = torch.log_softmax(torch.randn(batch, queries, 638, device=device), -1)
    canonical_log = torch.full((batch, queries, 4, tokens + 3), -float("inf"), device=device)
    canonical_log[..., :tokens + 2] = -torch.tensor(tokens + 2.).log().item()
    token = torch.full((batch, queries, 4, tokens + 1), .9 / (tokens + 1), device=device)
    byte = torch.zeros(batch, queries, 4, 32, device=device)
    byte[..., :2] = .45 * tokens / (tokens + 1)
    rank = model.field_query.rank
    moment = (values.detach()[:, :tokens, :rank].mean(1) * offsets.detach()[:2, :rank].mean(0))
    moment = moment[:, None, None].expand(batch, queries, 4, rank) * (.9 * tokens / (tokens + 1))
    entropy = torch.cat((-(relation_log.exp() * relation_log).sum(-1, keepdim=True),
                         torch.full((batch, queries, 4), torch.tensor(tokens + 3.).log().item(), device=device)), -1)
    soft = SoftMask(relation_log.exp(), relation_log, token, byte,
                    torch.full((batch, queries, 4), .1, device=device), moment,
                    canonical_log, entropy, torch.ones(batch, queries, 5, dtype=torch.bool, device=device))
    state = FieldState(torch.full((batch, queries, 5), -1, device=device),
                       torch.zeros(batch, queries, 5, dtype=torch.bool, device=device), soft)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    event_start.record()
    start = time.perf_counter()
    banks = model.prepare(early, final, relays, layout)
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    call = model(state, slots, banks, support, relations, values, offsets, masks)
    torch.cuda.synchronize()
    forwarded = time.perf_counter()
    # Nonuniform linear loss exercises every channel without RMSNorm's near-constant norm loss.
    loss = (call.slot_vectors * torch.linspace(-1, 1, hidden, device=device)).sum() / (batch * queries)
    loss.backward()
    event_end.record()
    torch.cuda.synchronize()
    end = time.perf_counter()
    finite = bool(torch.isfinite(call.slot_vectors).all()) and all(
        p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    if not finite:
        raise RuntimeError("nonfinite core output or parameter gradient")
    return {"documents": batch, "tokens": tokens, "slots_per_document": queries,
            "source_prepare_s": prepared - start, "forward_s": forwarded - prepared,
            "backward_s": end - forwarded, "gpu_s": event_start.elapsed_time(event_end) / 1000,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "finite_output_and_gradients": finite}


def main():
    torch.manual_seed(20)
    torch.cuda.set_per_process_memory_fraction(0.3)
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = config["denoiser"]
    relay_width = config["encoder"]["backbone"]["d_model"]
    snapshot = weights("denoiser.")
    model = Denoiser(settings["hidden"], settings["heads"], settings["head_dim"],
                     settings["graph_hidden"], relay_width)
    model.load_rust(snapshot)
    model.cuda().train()
    print("device", torch.cuda.get_device_name(), flush=True)
    print("parameters", sum(parameter.numel() for parameter in model.parameters()), flush=True)
    for batch, tokens, queries in ((1, 32, 8), (1, 512, 256), (8, 512, 256), (1, 4096, 256)):
        try:
            print(json.dumps(measure(model, snapshot, batch, tokens, queries, relay_width, 4)), flush=True)
        except torch.OutOfMemoryError as error:
            print(json.dumps({"documents": batch, "tokens": tokens, "slots_per_document": queries,
                              "error": str(error)}), flush=True)
            break
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
