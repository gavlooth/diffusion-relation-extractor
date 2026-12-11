"""Synthetic cost of H135's keyed operator, not a production circuit or update.

Run on an idle DGX: `timeout 270s python -m dre.circuit.keyed_end_timing`.
Each case is one document and role. Demand cases include one production gated
end-state transfer per key, exact conditional end summaries and a point-event adjoint.
The all-key case times only the normaliser and its adjoint: no deployed reader
needs an all-start end marginal. Its dense transfer work is reported separately.

The random FP32 fixture uses three legal start boundaries per token; byte zero
aliases the preceding token's last byte. The original byte softmax still reads
the padded byte axis. Shifted positive masses are sufficient for this fixture;
this is not a replacement for the circuit's full-range log-space arithmetic.
"""

import argparse
import json
import math
from resource import RUSAGE_SELF, getrusage
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dre.circuit.transfer import Transfer


CASES = ("k1", "k2", "k3", "k4", "all")
BYTES_PER_TOKEN = 3  # gives 12,288 raw start keys at 4,096 tokens, near the observed 12,249


def base_masses(potential, table, byte_query, byte_source, end_prior, byte_outside):
    """Shifted token/state masses [q,V,S] and the untilted byte shares [q,V,4]."""
    logits = (potential - end_prior).unsqueeze(-1) + table
    shift = logits.detach().amax(1)
    base = (logits - shift.unsqueeze(1)).exp()
    byte = (byte_query.unsqueeze(1) + byte_source).masked_fill(byte_outside, -torch.inf)
    return base, byte.softmax(-1)[..., :BYTES_PER_TOKEN + 1], shift


def demand(potential, table, byte_query, byte_source, end_prior, byte_outside,
           band, tail, keys, entering, transition, gates):
    base, byte, _ = base_masses(potential, table, byte_query, byte_source, end_prior, byte_outside)
    q, tokens, states = base.shape
    first, start_byte = keys // BYTES_PER_TOKEN, keys % BYTES_PER_TOKEN
    delta = torch.arange(tokens, device=keys.device) - first.unsqueeze(-1)
    width = band.shape[-1]
    inside = band[first.unsqueeze(-1), delta.clamp(0, width - 1)].exp()
    positive_score = torch.where(delta >= width, tail.exp(), inside).masked_fill(delta < 0, 0)
    zero_score = F.pad(positive_score[..., :-1], (1, 0))
    offsets = torch.arange(1, BYTES_PER_TOKEN + 1, device=keys.device)
    legal = (delta.unsqueeze(-1) > 0) | (offsets > start_byte[..., None, None])
    positive = byte[:, None, :, 1:] * positive_score.unsqueeze(-1) * legal
    zero = byte[:, None, :, 0] * zero_score

    # N_i(z) uses only original byte shares. Each key gets its own state transfer.
    normaliser = (zero + positive.sum(-1)) @ base
    transfer = Transfer(transition, gates.shape[-1])
    gated = transfer.gated(gates)
    owner = torch.arange(q, device=keys.device).repeat_interleave(keys.shape[1])
    state = transfer.forward_message(0, entering.reshape(-1, states),
                                     gated.log[:, 0].index_select(0, owner),
                                     gated.norm[:, 0].index_select(0, owner)).reshape(q, -1, states)
    state = state.softmax(-1)
    # The per-state base shifts cancel in A_i / N_i. Sum over end states once per token.
    mix = (state / normaliser) @ base.transpose(1, 2)
    aliases = mix.unsqueeze(-1) * positive
    byte_zero = mix * zero
    # Canonical boundary b=3 in token v also occurs as b=0 in token v+1.
    canonical = torch.cat((aliases[..., :-1],
                           (aliases[..., -1] + F.pad(byte_zero[..., 1:], (0, 1))).unsqueeze(-1)), -1)
    # Measure the conditional-law readout, but only the point event takes an adjoint.
    with torch.no_grad():
        mass = canonical.flatten(-2)
        summaries = torch.stack((-torch.special.xlogy(mass, mass).sum(-1), mass.amax(-1)), -1)
    # The document's final raw boundary is a legal exact target for every real start.
    return -canonical[..., -1, -1].log().sum(), summaries.sum()


def all_keys(potential, table, byte_query, byte_source, end_prior, byte_outside, band, tail):
    base, byte, shift = base_masses(potential, table, byte_query, byte_source, end_prior, byte_outside)
    tokens, width = band.shape
    positive = base * byte[..., 1:].sum(-1, keepdim=True)
    zero = F.pad((base * byte[..., :1])[:, 1:], (0, 0, 0, 1))
    by_last = positive + zero
    # Scan over covered last tokens, not raw aliases. Full vectorised [q,V,S,W]
    # storage is unnecessary; each addition reads one shifted view of the same groups.
    vector = by_last.transpose(1, 2).contiguous()
    suffix = vector.flip(-1).cumsum(-1).flip(-1).transpose(1, 2)
    wide = F.pad(suffix[:, width:], (0, 0, 0, width)) * tail.exp()
    groups = F.pad(by_last, (0, 0, 0, width - 1))
    score = band.exp()
    middle = wide
    for distance in range(1, width):
        middle = middle + groups[:, distance:distance + tokens] * score[:, distance, None]
    # Add disjoint start-token masses without subtracting nearly equal suffixes.
    # For each of the three raw keys in token I, only bytes above that key can end at I.
    front = middle + zero * score[:, :1]
    first = base * score[:, :1]
    byte_suffix = byte[..., 1:].flip(-1).cumsum(-1).flip(-1)
    loss = BYTES_PER_TOKEN * shift.sum()
    for offset in range(BYTES_PER_TOKEN):
        normaliser = front + first * byte_suffix[..., offset, None]
        loss = loss + normaliser.log().sum()
    return loss


def measure(device, action):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = action()
    if cuda:
        torch.cuda.synchronize(device)
    stats = {"seconds": time.perf_counter() - start}
    if cuda:
        stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        stats["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    else:
        stats["process_high_water_rss_gib"] = getrusage(RUSAGE_SELF).ru_maxrss / 2**20
    return result, stats


def run(case, args, device):
    slots, tokens, states, width = args.slots, args.tokens, args.states, args.width
    generator = torch.Generator(device=device).manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32, device=device, requires_grad=True)

    potential, table = randn(slots, tokens), randn(tokens, states)
    byte_query, byte_source = randn(slots, args.bytes), randn(tokens, args.bytes)
    byte_outside = torch.arange(args.bytes, device=device) > BYTES_PER_TOKEN
    band, end_prior, tail = randn(tokens, width), randn(tokens), randn()
    common = [potential, table, byte_query, byte_source, end_prior, band, tail]
    total_boundaries = BYTES_PER_TOKEN * tokens
    k = total_boundaries if case == "all" else int(case[1:])
    if case != "all":
        stride = torch.arange(k, device=device) * (total_boundaries // k)
        origin = torch.randint(total_boundaries, (slots, 1), generator=generator, device=device)
        keys = (origin + stride) % total_boundaries
        entering, transition = randn(slots, k, states), randn(1, states, states)
        gates = randn(slots, 1, args.groups, args.groups)
        common.extend((entering, transition, gates))

    def forward():
        losses, summaries = [], []
        for start in range(0, slots, args.tile_slots):
            at = slice(start, start + args.tile_slots)
            operands = potential[at], table, byte_query[at], byte_source, end_prior, byte_outside, band, tail
            # Replay one tile in backward rather than retain the token/state workspace of all slots.
            if case == "all":
                losses.append(checkpoint(all_keys, *operands, use_reentrant=False))
            else:
                loss, read = checkpoint(demand, *operands, keys[at], entering[at], transition, gates[at],
                                        use_reentrant=False)
                losses.append(loss)
                summaries.append(read)
        return torch.stack(losses).sum() / (slots * k), torch.stack(summaries).sum() if summaries else None

    for repeat in range(args.repeats):
        for tensor in common:
            tensor.grad = None
        (loss, summary), fwd = measure(device, forward)
        _, bwd = measure(device, loss.backward)
        loss_value = loss.item()
        summary_value = None if summary is None else summary.item()
        if not (math.isfinite(loss_value) and (summary_value is None or math.isfinite(summary_value))):
            raise ValueError(f"nonfinite timed output in {case}")
        print(json.dumps(dict(case=case, repeat=repeat, device=str(device), dtype="float32",
                              documents=1, roles=1, slots=slots, tokens=tokens, states=states,
                              groups=args.groups, width=width, bytes=args.bytes, keys_per_slot=k,
                              tile_slots=args.tile_slots,
                              normaliser_state_terms=slots * states * (tokens * width + k if case == "all"
                                                                      else k * tokens),
                              measured_transfer_macs=0 if case == "all" else slots * k * states**2,
                              full_transfer_worst_macs=slots * k * states**2,
                              loss=loss_value, end_summary_checksum=summary_value,
                              forward=fwd, backward=bwd)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--slots", type=int, default=256)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--states", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--width", type=int, default=28)
    parser.add_argument("--bytes", type=int, default=32)
    parser.add_argument("--tile-slots", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    args = parser.parse_args()
    if not (1 <= args.width <= args.tokens and args.tokens >= 2 and args.bytes > BYTES_PER_TOKEN
            and min(args.slots, args.states, args.groups, args.tile_slots, args.repeats) > 0
            and args.states % args.groups == 0):
        parser.error("need at least two tokens, width in [1, tokens], four bytes, positive sizes, "
                     "and groups that divide states")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    for case in args.cases:
        run(case, args, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
