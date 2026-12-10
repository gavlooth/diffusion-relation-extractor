"""Seconds and peak memory of the circuit at the largest shapes training and extraction reach.

Run on the GPU: `python -m dre.circuit.timing`. Random tensors at the shapes of the hardest
batches (`docs/references/circuit_in_python.md`, "Cost"): one call's event likelihood (two log
normalisers) forward and backward, the posterior laws of one condition, and one exact draw.
"""

import argparse
import random
import time

import torch

from dre.circuit.call import ChainCall
from dre.circuit.draws import per_document, sample
from dre.circuit.evidence import ChainEvidence, Point, Points, TupleSet, Values
from dre.circuit.queries import condition_pass, posterior

SHAPES = {
    # documents, slots, values per endpoint (tokens + NONE)
    "one document of 4096 tokens": (1, 256, 4097),
    "two documents of 4096 tokens": (2, 256, 4097),
    "32 documents of 256 tokens": (32, 256, 257),
}
# A quarter-size call that shows how memory grows before the full shapes run.
SMALL = "small check"
SHAPES[SMALL] = (1, 64, 1025)


def random_call(documents, slots, values, relations, states, groups, bytes_, boundaries, dtype, device) -> ChainCall:
    g = torch.Generator(device="cpu").manual_seed(0)
    randn = lambda *shape: torch.randn(*shape, generator=g, dtype=dtype).to(device).requires_grad_()  # noqa: E731
    outside = torch.rand(documents, values, bytes_, generator=g) > 0.3
    outside[:, :, 0] = False
    alias = torch.randint(0, boundaries, (documents, values, bytes_), generator=g).masked_fill(outside, -1)
    return ChainCall(
        counts=[slots] * documents,
        potentials=[randn(documents, slots, relations)] + [randn(documents, slots, values) for _ in range(4)],
        tables=[randn(1, relations, states)] + [randn(documents, values, states) for _ in range(4)],
        gates=randn(documents, slots, 5, groups, groups), initial_gates=randn(documents, states),
        log_initial=torch.log_softmax(torch.randn(states, generator=g, dtype=dtype), 0).to(device),
        log_transition=torch.log_softmax(torch.randn(5, states, states, generator=g, dtype=dtype), -1).to(device),
        groups=groups, no_relation=0,
        byte_query=randn(4, documents, slots, bytes_), byte_source=randn(documents, values, bytes_),
        byte_outside=outside.to(device),
        soft=[randn(documents, slots, relations)] + [torch.zeros(documents, slots, values, dtype=dtype, device=device)
                                                     for _ in range(4)],
        canonical=randn(4, documents, slots, boundaries), canonical_alias=alias.to(device),
    )


def training_evidence(documents, slots, values, facts, exclusions):
    """A corrupted training state: a third of the gold facts' fields revealed as exact points, the
    rest hidden; the target names every field of every gold fact; checked-negative tuple sets."""
    rng = random.Random(1)
    point = lambda: Point(rng.randrange(values - 1), 0)  # noqa: E731
    conditions, targets = [], []
    for _ in range(documents):
        condition, target = ChainEvidence.hidden(slots), ChainEvidence.hidden(slots)
        for q in range(min(facts, slots)):
            fact = [Values((rng.randrange(1, 5),))] + [Points((point(),)) for _ in range(4)]
            target.fields[q] = list(fact)
            for f in range(5):
                if rng.random() < 1 / 3:
                    condition.fields[q][f] = fact[f]
        condition.absent = [TupleSet((rng.randrange(1, 5),), ((point(), point()),), ((point(), point()),))
                            for _ in range(exclusions)]
        conditions.append(condition)
        targets.append(target)
    return targets, conditions


def measure(step, device):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    step()
    torch.cuda.synchronize()
    return time.perf_counter() - start, (torch.cuda.max_memory_allocated() - base) / 2**30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--relations", type=int, default=638)
    parser.add_argument("--bytes", type=int, default=32)
    parser.add_argument("--facts", type=int, default=64)
    parser.add_argument("--exclusions", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    # A ceiling on this job's share of the GB10's unified memory, so a shape that does not fit
    # fails with an out-of-memory error instead of pushing other jobs out of memory.
    parser.add_argument("--memory-fraction", type=float, default=0.35)
    parser.add_argument("--shapes", nargs="*", default=[name for name in SHAPES if name != SMALL])
    args = parser.parse_args()
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    for name in args.shapes:
        documents, slots, values = SHAPES[name]
        call = random_call(documents, slots, values, args.relations, args.states, args.groups, args.bytes,
                           boundaries=2 * values, dtype=torch.float32, device=device)
        targets, conditions = training_evidence(documents, slots, values, args.facts, args.exclusions)
        # Extraction conditions carry revealed fields but no checked-negative tuple sets.
        extraction = [ChainEvidence(fields=condition.fields) for condition in conditions]
        rows = []
        for _ in range(args.repeats):
            holder = {}

            def forward():
                holder["loss"] = call.event_nll(targets, conditions).sum()

            def backward():
                holder.pop("loss").backward()

            def query():
                posterior(condition_pass(call, extraction))

            def draw():
                pass_ = condition_pass(call, extraction)
                sample(pass_, [[random.random() for _ in range(per_document(slots))] for _ in range(documents)])

            rows.append([measure(step, device) for step in (forward, backward, query, draw)])
        best = rows[-1]
        print(f"{name}: likelihood forward {best[0][0]:.2f} s ({best[0][1]:.2f} GiB), backward {best[1][0]:.2f} s "
              f"({best[1][1]:.2f} GiB), posterior laws {best[2][0]:.2f} s ({best[2][1]:.2f} GiB), "
              f"one draw {best[3][0]:.2f} s ({best[3][1]:.2f} GiB)", flush=True)
        del call
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
