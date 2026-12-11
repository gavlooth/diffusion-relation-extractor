"""Warmed FP32 timing of the keyed end law, not an end-to-end circuit or update.

Use the 99570136 replay receipts for actual wave rows and token widths. Where
slot histories were not traced, time samples of both monotone occupancy bounds.
A pre-opening wave and a post-refine wave each have one key per slot and role;
keep and post-refine feedback consume the same post-refine result. The ordinary
and retry draws start with a sampled state and do not pay for all states again.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dre.circuit.transfer import Transfer


# Projection counts, plus the old attached forward/backward estimates where this
# trial does not measure the attached canvas. Tokens/spans share the long trace.
ROSTERS = {
    "median": (29, 162, (0.24, 0.90)),
    "tokens": (15, 15, (0.004, 0.016)),
    "facts": (14, 70, None),
    "spans": (15, 15, (0.007, 0.027)),
    "slowest": (119, 793, (2.01, 7.70)),
}
TRACE_SLOTS = (95, 135, 181, 226, *([256] * 11))
BYTES_PER_TOKEN = 3
BYTE_AXIS = 32
BAND_WIDTH = 28
PARTITIONS = ("C", "T&C", "B&C")


def emit(kind, **row):
    print(json.dumps({"kind": kind, **row}, allow_nan=False), flush=True)


def receipt(name, directory):
    with (directory / f"{name}-99570136.json").open() as source:
        data = json.load(source)
    waves = sum(max(m["rollout_calls"]) for m in data["microbatches"])
    calls = sum(sum(m["rollout_calls"]) for m in data["microbatches"])
    if (waves, calls) != ROSTERS[name][:2]:
        raise ValueError(f"{name}: expected the projection's replay, got {waves} waves and {calls} row-calls")
    return data


def tiny_receipt(name):
    batches = [dict(tokens=[6, 9], rollout_calls=[2, 1], exposure_calls=[1, 0],
                    pre_opening_slots=[2, 0], slots=[4, 2], own=[True, False])]
    if name == "facts":
        batches += [dict(tokens=[5], rollout_calls=[0], exposure_calls=[0],
                         pre_opening_slots=[1], slots=[3], own=[False])] * 2
    return dict(seconds=0, microbatches=batches)


def shape(tokens, slots):
    """One (V including NONE, Q) per row with requested slots."""
    return tuple(sorted(((v + 1, q) for v, q in zip(tokens, slots, strict=True) if q), reverse=True))


def rollout(name, batches, high, cap, tiny):
    for batch in batches:
        tokens, calls = batch["tokens"], batch["rollout_calls"]
        retained = list(zip(batch["exposure_calls"], batch["pre_opening_slots"], strict=True))
        before = [0] * len(tokens)
        for wave in range(1, max(calls) + 1):
            pre = shape(tokens, [q if n >= wave else 0 for q, n in zip(before, calls, strict=True)])
            if not tiny and name in ("tokens", "spans"):
                before = [TRACE_SLOTS[wave - 1] if n >= wave else 0 for n in calls]
            else:
                # The retained prefix has q slots after c calls. It says nothing about
                # the exact birth times on either side of that observation.
                before = [0 if n < wave else (q if wave <= c else cap) if high else (q if wave >= c else 0)
                          for n, (c, q) in zip(calls, retained, strict=True)]
            yield pre, shape(tokens, before)


def representatives(waves, strata):
    """Time small sets of observed shapes, weighted by the number of waves they represent."""
    waves = [wave for wave in waves if wave]
    counts = Counter(waves)
    if len(counts) <= strata or all(len(wave) == 1 for wave in waves):
        return counts.items()
    # State work dominates short documents; also order by the padded token workload.
    def work(wave):
        slots = sum(q for _, q in wave)
        return slots, len(wave) * max(q for _, q in wave) * wave[0][0]

    waves.sort(key=work)
    selected = Counter()
    for i in range(strata):
        band = waves[len(waves) * i // strata:len(waves) * (i + 1) // strata]
        # Include the heaviest observed shape in the upper band.
        selected[band[-1] if i + 1 == strata else band[len(band) // 2]] += len(band)
    return selected.items()


class Canvas:
    """Random role/row banks and one key (two only for the revision comparison)."""

    def __init__(self, rows, args, device, *, keys=1, attached=False):
        self.args = args
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(0)
        self.lengths = [v - 1 for v, _ in rows for _ in range(2)]
        self.counts = [q for _, q in rows for _ in range(2)]
        self.roles, self.slots, self.tokens = len(self.lengths), max(self.counts), max(self.lengths) + 1
        m, q, v, s = self.roles, self.slots, self.tokens, args.states
        self.tile = max(1, args.tile_cells // (m * v * s))
        self.indices = None
        if sum(self.counts) != m * q:
            self.indices = torch.tensor([i * q + j for i, count in enumerate(self.counts) for j in range(count)],
                                        device=device)
        self.nkeys = keys
        self.real = torch.tensor(self.lengths, device=device)[:, None, None, None]
        self.role = torch.arange(m, device=device)[:, None, None, None]
        self.token = torch.arange(v, device=device)
        self.byte = torch.arange(BYTE_AXIS, device=device)
        self.parameters = []

        def normal(*size):
            x = torch.randn(size, generator=self.generator, device=device, dtype=torch.float32,
                            requires_grad=attached)
            if attached:
                self.parameters.append(x)
            return x

        self.potential, self.table, self.prior = normal(m, q, v), normal(m, v, s), normal(m, v)
        self.query, self.source = normal(m, q, BYTE_AXIS), normal(m, v, BYTE_AXIS)
        self.band, self.tail = normal(m, v, BAND_WIDTH), normal(m, 1, 1, 1)
        self.transition = normal(1, s, s)
        self.entering = normal(sum(self.counts), keys, s)
        self.gates = normal(sum(self.counts), 1, args.groups, args.groups)
        last = self.real.squeeze(-1) * BYTES_PER_TOKEN
        self.keys = (self.uniform(m, q, keys) * (last - 1)).long()
        if not attached and keys == 1:
            self.draw_state = (self.uniform(m, q) * s).long()
            self.draw_u = self.uniform(m, q)

    def uniform(self, *size):
        return torch.rand(size, generator=self.generator, device=self.device)

    def tiles(self, size):
        return (slice(i, min(i + size, self.slots)) for i in range(0, self.slots, size))

    def gated(self):
        transfer = Transfer(self.transition, self.args.groups)
        return transfer, transfer.gated(self.gates)

    def state(self, transfer, gated):
        gates, norm = gated.log[:, 0], gated.norm[:, 0]
        if self.nkeys > 1:
            gates = gates.repeat_interleave(self.nkeys, 0)
            norm = norm.repeat_interleave(self.nkeys, 0)
        moved = transfer.forward_message(0, self.entering.flatten(0, 1), gates, norm)
        moved = moved.softmax(-1).unflatten(0, (-1, self.nkeys))
        if self.indices is not None:
            dense = moved.new_zeros(self.roles * self.slots, *moved.shape[1:])
            moved = dense.index_copy_(0, self.indices, moved)
        return moved.unflatten(0, (self.roles, self.slots))

    def weights(self, at):
        """Unnormalised band/tail weights times original byte shares, [R,Q,K,V,B]."""
        logits = self.query[:, at, None] + self.source[:, None]
        byte = logits.masked_fill(self.byte > BYTES_PER_TOKEN, -torch.inf).softmax(-1)
        byte = byte[..., :BYTES_PER_TOKEN + 1].unsqueeze(2)
        first, start_byte = (x.unsqueeze(-1) for x in (self.keys[:, at] // BYTES_PER_TOKEN,
                                                       self.keys[:, at] % BYTES_PER_TOKEN))
        distance = self.token - first
        in_band = self.band[self.role, first, distance.clamp(0, BAND_WIDTH - 1)]
        score = torch.where(distance < BAND_WIDTH, in_band, self.tail).exp()
        score = score.masked_fill((distance < 0) | (self.token >= self.real), 0)
        legal = (distance.unsqueeze(-1) > 0) | (self.byte[1:BYTES_PER_TOKEN + 1] > start_byte.unsqueeze(-1))
        positive = byte[..., 1:] * score.unsqueeze(-1) * legal
        zero = byte[..., 0] * F.pad(score[..., :-1], (1, 0))
        return positive, zero.masked_fill(self.token >= self.real, 0)

    def shifted_base(self, at):
        logits = (self.potential[:, at] - self.prior[:, None]).unsqueeze(-1) + self.table[:, None]
        return (logits - logits.detach().amax(-2, keepdim=True)).exp()

    @staticmethod
    def canonical(mix, positive, zero):
        end = mix.unsqueeze(-1) * positive
        # Byte zero aliases the previous token's last byte. Sum before entropy or drawing.
        last = end[..., -1] + F.pad((mix * zero)[..., 1:], (0, 1))
        return torch.cat((end[..., :-1], last.unsqueeze(-1)), -1).flatten(-2)

    def readout(self, state):
        summaries = []
        for at in self.tiles(self.tile):
            base = self.shifted_base(at)
            positive, zero = self.weights(at)
            norm = (zero + positive.sum(-1)) @ base
            mix = (state[:, at] / norm) @ base.transpose(-1, -2)
            mass = self.canonical(mix, positive, zero)
            summaries.append(torch.stack((mass.sum(), -torch.special.xlogy(mass, mass).sum(), mass.amax(-1).sum())))
        return torch.stack(summaries).sum(0)

    def draw(self):
        # Index a single sampled state column, never materialise a token-by-state bank per slot.
        picked = []
        tile = max(1, self.args.tile_cells // (self.roles * self.tokens * BYTE_AXIS))
        for at in self.tiles(tile):
            column = self.table.transpose(1, 2)[self.role[:, 0, 0], self.draw_state[:, at]]
            logits = self.potential[:, at] - self.prior[:, None] + column
            mass = (logits - logits.amax(-1, keepdim=True)).exp().unsqueeze(2)
            cdf = self.canonical(mass, *self.weights(at)).squeeze(2).cumsum(-1)
            picked.append((cdf <= self.draw_u[:, at, None] * cdf[..., -1:]).sum(-1))
        return picked[0] if len(picked) == 1 else torch.cat(picked, dim=1)

    def point_losses(self, at, state, events):
        base = self.shifted_base(at)
        positive, zero = self.weights(at)
        norm = (zero + positive.sum(-1)) @ base
        mix = (state / norm).squeeze(2)
        losses = []
        for role, slot, token, byte in events:
            alias = base[role, slot, token] * positive[role, slot, 0, token, byte, None]
            following = (token + 1).clamp_max(self.tokens - 1)
            get_zero = (byte == BYTES_PER_TOKEN - 1) & (token + 1 < self.tokens)
            alias = alias + base[role, slot, following] * (zero[role, slot, 0, following] * get_zero)[:, None]
            losses.append(-((mix[role, slot] * alias).sum(-1)).log().sum())
        return torch.stack(losses)

    def partition_events(self, counts):
        # Exact aggregate key counts, random memberships/point targets within each synthetic canvas.
        keys = self.keys.squeeze(-1)
        last = self.real.reshape(-1, 1) * BYTES_PER_TOKEN
        events = []
        for n in counts:
            first = torch.randperm(sum(self.counts), device=self.device, generator=self.generator)[:n]
            if self.indices is not None:
                first = self.indices[first]
            role, slot = first // self.slots, first % self.slots
            start = keys[role, slot]
            point = start + (self.uniform(n) * (last[role, 0] - start)).long()
            events.append((role, slot, point // BYTES_PER_TOKEN, point % BYTES_PER_TOKEN))
        tiled = []
        for at in self.tiles(self.tile):
            per_tile = []
            for role, slot, token, byte in events:
                selected = (at.start <= slot) & (slot < at.stop)
                per_tile.append((role[selected], slot[selected] - at.start, token[selected], byte[selected]))
            tiled.append((at, per_tile))
        return tiled


def timed(device, action):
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


def warmed(device, action):
    action()
    return timed(device, action)


class Trial:
    def __init__(self, args, device):
        self.args, self.device = args, device
        self.cache = {}

    @torch.no_grad()
    def wave(self, rows, keys):
        if (rows, keys) not in self.cache:
            canvas = Canvas(rows, self.args, self.device, keys=keys)
            transfer, gates = canvas.gated()
            state, moved = warmed(self.device, lambda: canvas.state(transfer, gates))
            summary, readout = warmed(self.device, lambda: canvas.readout(state))
            mass, entropy, mode = summary.tolist()
            if not (math.isclose(mass, sum(canvas.counts) * keys, rel_tol=2e-5)
                    and math.isfinite(entropy) and math.isfinite(mode)):
                raise ValueError(f"bad conditional-law summaries: {summary.tolist()}")
            stats = dict(readout=readout, transfer=moved)
            if keys == 1:
                draw, stats["draw"] = warmed(self.device, canvas.draw)
                last = canvas.real.reshape(-1, 1) * BYTES_PER_TOKEN
                if not ((canvas.keys.squeeze(-1) <= draw) & (draw < last)).all().item():
                    raise ValueError("detached draw chose an illegal end")
            self.cache[rows, keys] = {part: rec["seconds"] for part, rec in stats.items()}
            emit("wave", rows=len(rows), roles=2, tokens_and_slots=rows, keys_per_slot=keys,
                 states=self.args.states, tile_slots=canvas.tile, **stats)
        return self.cache[rows, keys]

    def estimate(self, name, phase, waves, *, keys=1, sample=True):
        counts = representatives(waves, self.args.strata) if sample else Counter(filter(None, waves)).items()
        totals = Counter()
        for rows, weight in counts:
            times = self.wave(rows, keys)
            for part, seconds in times.items():
                totals[part] += weight * seconds
            emit("weight", roster=name, phase=phase, tokens_and_slots=rows, keys_per_slot=keys, waves=weight)
        return totals

    def facts(self, batches):
        totals = Counter()
        # Facts has one union key at every row/slot/role, in all three microbatches.
        # C and B&C share that union; allocate their census counts proportionally
        # across the random canvases rather than pretending to know memberships.
        sizes = [2 * sum(batch["slots"]) for batch in batches]
        facts = (921, 5632, 2144) if not self.args.tiny else (sum(sizes) // 3, sum(sizes), sum(sizes) // 2)
        prefix = 0
        for i, (batch, size) in enumerate(zip(batches, sizes, strict=True)):
            rows = shape(batch["tokens"], batch["slots"])
            counts = [(prefix + size) * keys // sum(sizes) - prefix * keys // sum(sizes) for keys in facts]
            prefix += size
            canvas = Canvas(rows, self.args, self.device, attached=True)
            events = canvas.partition_events(counts)

            def forward():
                state = canvas.state(*canvas.gated())
                parts = torch.stack([checkpoint(canvas.point_losses, at, state[:, at], index,
                                                use_reentrant=False, preserve_rng_state=False)
                                     for at, index in events]).sum(0)
                return (parts[1] + parts[2] - 2 * parts[0]) / size

            forward().backward()
            for param in canvas.parameters:
                param.grad = None
            value, fwd = timed(self.device, forward)
            _, bwd = timed(self.device, value.backward)
            if not math.isfinite(value.item()) or not all(torch.isfinite(p.grad).all().item() for p in canvas.parameters):
                raise ValueError(f"nonfinite attached facts result in microbatch {i}")
            totals.update(forward=fwd["seconds"], backward=bwd["seconds"])
            emit("attached", roster="facts", microbatch=i, tokens_and_slots=rows, roles=2, states=self.args.states,
                 partition_keys=dict(zip(PARTITIONS, counts, strict=True)), shared_keys=size, forward=fwd, backward=bwd)
        return totals

    def update(self, name, data):
        batches = data["microbatches"]
        attached_pre = [shape(m["tokens"], m["pre_opening_slots"]) for m in batches]
        attached_retry = [shape(m["tokens"], [q if own else 0 for q, own in
                                             zip(m["pre_opening_slots"], m["own"], strict=True)]) for m in batches]
        attached = self.facts(batches) if name == "facts" else dict(zip(("forward", "backward"), ROSTERS[name][2]))
        prepass = self.estimate(name, "attached_pre", attached_pre, sample=False)
        retry = self.estimate(name, "attached_retry", attached_retry, sample=False)
        rev = self.estimate(name, "attached_revision", [one_slot(w) for w in attached_retry], keys=2, sample=False)
        for label in (("trace",) if name in ("tokens", "spans") and not self.args.tiny else ("low", "high")):
            before, after = zip(*rollout(name, batches, label == "high", 4 if self.args.tiny else 256, self.args.tiny))
            pre = self.estimate(name, label + "_pre", before)
            post = self.estimate(name, label + "_post", after)
            revision = self.estimate(name, label + "_revision", [one_slot(w) for w in before], keys=2)
            rollout_parts = dict(conditional_readout=pre["readout"] + post["readout"],
                                 state_transfer=pre["transfer"] + post["transfer"], draw=post["draw"],
                                 retry_draw=pre["draw"], revision_two_key_upper=revision["readout"] + revision["transfer"])
            attached_parts = dict(pre_readout=prepass["readout"], pre_transfer=prepass["transfer"],
                                  retry_draw=retry["draw"], revision_two_key_upper=rev["readout"] + rev["transfer"], **attached)
            extra = sum(rollout_parts.values()) + sum(attached_parts.values())
            emit("update", roster=name, occupancy=label, refine_waves=len(after),
                 rollout_seconds_per_wave={p: s / len(after) for p, s in rollout_parts.items()},
                 rollout_seconds_per_update=rollout_parts, attached_seconds_per_update=attached_parts,
                 attached_forward_backward_source="measured" if name == "facts" else "projection",
                 added_seconds_per_update=extra, replay_seconds=data["seconds"],
                 projected_seconds_per_update=data["seconds"] + extra)
        if name == "slowest" and not self.args.tiny:
            # Memory/latency stress only: the widest real wave, with every slot eligible.
            widest = max((wave for _, wave in rollout(name, batches, True, 256, False)), key=lambda w: (len(w), w))
            peak = tuple((v, 256) for v, _ in widest)
            emit("stress", roster=name, tokens_and_slots=peak, wave_seconds=self.wave(peak, 1))


def one_slot(rows):
    return tuple((v, 1) for v, _ in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--receipts", type=Path, help="directory of the five *-99570136.json replay receipts")
    parser.add_argument("--tiny", action="store_true", help="exercise all trial paths with a small CPU fixture")
    parser.add_argument("--states", type=int)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--strata", type=int, default=3, help="weighted wave shapes per rollout phase and occupancy bound")
    parser.add_argument("--tile-cells", type=int, default=1 << 25, help="target maximum token/state cells per tile")
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    args = parser.parse_args()
    args.states = args.states if args.states is not None else (8 if args.tiny else 1024)
    args.groups = args.groups if args.groups is not None else (2 if args.tiny else 32)
    if not (min(args.states, args.groups, args.strata, args.tile_cells) > 0
            and args.states % args.groups == 0 and 0 < args.memory_fraction <= 1):
        parser.error("positive sizes, groups dividing states, and a memory fraction in (0, 1] are required")
    if not args.tiny and args.receipts is None:
        parser.error("--receipts is required for the real roster geometry")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    start = time.perf_counter()
    trial = Trial(args, device)
    for name in ROSTERS:
        trial.update(name, tiny_receipt(name) if args.tiny else receipt(name, args.receipts))
    emit("completed", device=str(device), dtype="float32", tiny=args.tiny, wall_seconds=time.perf_counter() - start)


if __name__ == "__main__":
    main()
