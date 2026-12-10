"""Circuit cost on the trainer's actual exclusion and alias inventories.

Run on dgx: `python -m dre.circuit.timing --hardest ~/dre-scratch/experiments/slot-born-v28-h172`.
The condition is all-hidden: revealing fields can only prune the clean target's programs. Every
labelled fact up to the slot capacity is placed in source order, as in production_triplet.rs.
"""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from dre.circuit.call import ChainCall
from dre.circuit.evidence import ChainEvidence, Point, Points, TupleSet, Values
from dre.circuit import programs

SHAPES = {
    "small check": (1, 64, 1025),
    "one document of 4096 tokens": (1, 256, 4097),
    "two documents of 4096 tokens": (2, 256, 4097),
    "32 documents of 256 tokens": (32, 256, 257),
}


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
    """The earlier stress input, now putting checked negatives only on the numerator target."""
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
        target.absent = [TupleSet((rng.randrange(1, 5),), ((point(), point()),), ((point(), point()),))
                         for _ in range(exclusions)]
        conditions.append(condition)
        targets.append(target)
    return targets, conditions


def hardest_batches(run):
    """Resolve exactly the replay definitions used by tests/dre/data/test_data_rust_records.py."""
    from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
    from dre.data.hardest import read_batch_file, read_documents
    from dre.data.loader import Loader
    from dre.data.tokenizer import Tokenizer

    run = Path(run).expanduser()
    snapshot = run / "snapshots/12400"
    config = json.loads((snapshot / "config.json").read_text())
    labels = native_label_indices(config)
    options = json.loads((run / "options.json").read_text())
    preparer = DocumentPreparer(Tokenizer(snapshot / "tokenizer.json"), labels, config["encoder"]["max_tokens"],
                               TrustedFacts(options["trusted_inventory"], labels))
    ledger = json.loads((run.parent / "H162-converging-coupled-revision/inputs/test-2/baseline.json").read_text())
    batches = {}
    for case in ledger["case_ledger"]:
        if case["replay_batch"]:
            batch = read_documents(read_batch_file(case["replay_batch"]).documents, preparer)
        else:
            resume = json.loads((run / f"hardest-batches/fitted-{case['id']}/resume.json").read_text())
            batch = Loader(resume["loader"], preparer).next_batch()
        batches[case["id"]] = batch
    return batches, labels


def document_target(document, labels, slots):
    """All-hidden condition and clean target: exact raw aliases, source negatives and role lists.

    production_triplet.rs: entity_pairs, gold_triplets, absent_sets/disjoint_absence,
    cartesian_endpoints and content_target. Training supplies no entity inventory.
    """
    from collections import defaultdict

    tokens, record = document.tokens, document.record

    def endpoints(raw):
        return tuple(Point(t, raw - int(a)) for t, (a, b) in enumerate(zip(tokens.raw_start, tokens.raw_end))
                     if a <= raw <= b)

    def span(mention):
        return {(a, b) for a in endpoints(mention["start"]) for b in endpoints(mention["end"])}

    entities = [set().union(*(span(m) for m in entity["mentions"])) for entity in record["entities"]]
    identities = (document.trusted_facts if document.trusted_facts is not None else
                  {(r["subject"], r["object"], labels[r["label"]]) for r in record["relations"]
                   if r["label"] != "NO_RELATION"})
    gold = [(label, tuple(sorted(entities[s])), tuple(sorted(entities[o])), s, o) for s, o, label in identities]
    gold.sort(key=lambda fact: (*min(fact[1]), *min(fact[2]), fact[0], fact[3], fact[4]))
    absent = defaultdict(set)
    if record["source"] in ("klue", "webred"):
        owners = defaultdict(set)
        for e, entity in enumerate(record["entities"]):
            for m in entity["mentions"]:
                owners[m["start"], m["end"]].add(e)
        unambiguous = [set().union(*(span(m) for m in entity["mentions"]
                                     if len(owners[m["start"], m["end"]]) == 1))
                       for entity in record["entities"]]
        for s, o in document.candidate_pairs:
            annotations = [r for r in record["relations"] if (r["subject"], r["object"]) == (s, o)]
            positives = {r["label"] for r in annotations if r["label"] != "NO_RELATION"}
            negatives = ({native for native in labels if native.startswith("klue:")} if record["source"] == "klue"
                         else {r["metadata"]["candidate_label"] for r in annotations
                               if r["label"] == "NO_RELATION" and "candidate_label" in (r["metadata"] or {})})
            for native in negatives - positives:
                for subject in unambiguous[s]:
                    absent[labels[native], subject].update(unambiguous[o])
    # Remove all labelled positives, including facts beyond the slot capacity.
    for label, subjects, objects, _, _ in gold:
        for subject in subjects:
            if (label, subject) in absent:
                absent[label, subject].difference_update(objects)
    target = ChainEvidence.hidden(slots)
    target.absent = [TupleSet((label,), (subject,), tuple(sorted(objects)))
                     for (label, subject), objects in sorted(absent.items()) if objects]
    for q, (label, subjects, objects, _, _) in enumerate(gold[:slots]):
        target.fields[q][0] = Values((label,))
        for role, pairs in enumerate((subjects, objects)):
            starts, ends = (tuple(sorted({pair[side] for pair in pairs})) for side in range(2))
            if len(starts) * len(ends) == len(pairs):
                target.fields[q][2 * role + 1] = Points(starts)
                target.fields[q][2 * role + 2] = Points(ends)
            else:
                target.set_slot_endpoint_pairs(q, role, pairs)
    if document.fully_labelled:
        for q in range(len(gold), slots):
            target.fields[q][0] = Values((0,))
    return target, ChainEvidence.hidden(slots), len(gold)


def inventory(batches, labels, slots):
    """Per-document inventories and exact compiled row/entry counts at the slot ceiling."""
    from types import SimpleNamespace

    rows = []
    for name, documents in batches.items():
        for document in documents:
            target, condition, facts = document_target(document, labels, slots)
            classes = lambda field: max(labels.values()) + 1 if field == 0 else document.token_count + 1  # noqa: E731
            bytes_ = max((document.tokens.raw_end - document.tokens.raw_start).tolist(), default=0) + 1
            call = SimpleNamespace(slots=slots, counts=[slots], documents=1, no_relation=0, classes=classes,
                                   byte_source=SimpleNamespace(shape=(1, document.token_count + 1, bytes_)))
            compiled = programs.slot_programs(call, [target])
            groups = programs.exclusion_groups(target.absent)[1]
            pair_lists = [target.endpoint_pairs(q, role) for q in range(slots) for role in range(2)
                          if target.endpoint_pairs(q, role) is not None]
            rows.append(dict(case=name, id=document.record["id"], source=document.record["source"],
                             tokens=document.token_count, facts=facts, absent_sets=len(target.absent),
                             exclusion_patterns=len(groups), supplied_mentions=0,
                             role_lists=len(pair_lists), role_pairs=sum(map(len, pair_lists)),
                             distinct_role_patterns=len(set(map(tuple, pair_lists))),
                             program_slots=sum(p is not None for p in compiled),
                             rows=sum(len(p.row_documents) for p in compiled if p is not None),
                             entries=[sum(len(p.entries[k]) for p in compiled if p is not None) for k in range(3)]))
    return rows


def source_support(call, documents):
    """Use each real document's legal UTF-8 byte offsets, with padding excluded."""
    outside = torch.ones(call.byte_outside.shape, dtype=torch.bool)
    for d, document in enumerate(documents):
        raw = document.record["text"].encode("utf-8")
        for t, (a, b) in enumerate(zip(document.tokens.raw_start, document.tokens.raw_end)):
            for offset in range(int(b - a) + 1):
                at = int(a) + offset
                if at == len(raw) or raw[at] & 0xC0 != 0x80:
                    outside[d, t, offset] = False
        outside[d, -1, 0] = False  # positive NONE
    call.byte_outside = outside.to(call.device)
    call.canonical_alias = call.canonical_alias.masked_fill(call.byte_outside, -1)
    padding = torch.zeros(call.documents, call.classes(1), dtype=torch.bool, device=call.device)
    for d, document in enumerate(documents):
        padding[d, document.token_count:-1] = True
    for f in range(1, 5):
        call.potentials[f] = call.potentials[f].detach().masked_fill(padding.unsqueeze(1), float("-inf")).requires_grad_()
        call.tables[f] = call.tables[f].detach().masked_fill(padding.unsqueeze(-1), float("-inf")).requires_grad_()


def measure(step, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    step()
    torch.cuda.synchronize(device)
    return time.perf_counter() - start, torch.cuda.max_memory_allocated(device) / 2**30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=int, default=1024)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--relations", type=int, default=638)
    parser.add_argument("--bytes", type=int, default=32)
    parser.add_argument("--facts", type=int, default=64)
    parser.add_argument("--exclusions", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    parser.add_argument("--workspace-gib", type=float, default=None)
    parser.add_argument("--hardest", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--shapes", nargs="*", default=list(SHAPES))
    args = parser.parse_args()
    batches, labels = hardest_batches(args.hardest) if args.hardest else ({}, {})
    if args.inventory_only:
        print(json.dumps(inventory(batches, labels, 256), indent=2))
        return
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    shapes = [(name, *SHAPES[name], None) for name in args.shapes if name != "hardest"]
    if "hardest" in args.shapes:
        from dre.data.packing import PackingLimits, plan_training_batch
        limits = PackingLimits(**json.loads((args.hardest / "snapshots/12400/resume.json").read_text())["packing"])
        for name, documents in batches.items():
            for k, plan in enumerate(plan_training_batch(documents, limits, 256)):
                selected = [documents[i] for row in plan.placement for i in row]
                shapes.append((f"{name} microbatch {k}", len(selected), 256,
                               max(d.token_count for d in selected) + 1, selected))
    for name, count, slots, values, selected in shapes:
        if batches and selected is None:
            source = batches["d32-exclusions"] if values < 4097 else batches["tokens"]
            source = [d for d in source if d.token_count < values]
            if not source:
                raise ValueError(f"no real document fits {name}")
            selected = [source[i % len(source)] for i in range(count)]
        call = random_call(count, slots, values, args.relations, args.states, args.groups, args.bytes,
                           boundaries=2 * values, dtype=torch.float32, device="cuda")
        if args.workspace_gib is not None:
            call.program_workspace_bytes = int(args.workspace_gib * 2**30)
        if selected:
            source_support(call, selected)
            evidence = [document_target(d, labels, slots) for d in selected]
            targets, conditions = [e[0] for e in evidence], [e[1] for e in evidence]
        else:
            targets, conditions = training_evidence(count, slots, values, args.facts, args.exclusions)
        tensor_inputs = [*call.potentials, *call.tables, call.gates, call.initial_gates,
                         call.byte_query, call.byte_source, *call.soft, call.canonical]
        holder = {}
        for _ in range(args.repeats):
            for tensor in tensor_inputs:
                tensor.grad = None

            def forward():
                holder["loss"] = call.event_nll(targets, conditions).sum()

            def backward():
                loss = holder.pop("loss")
                if not bool(torch.isfinite(loss)):
                    raise ValueError("real target has non-finite likelihood")
                loss.backward()

            fwd = measure(forward, call.device)
            bwd = measure(backward, call.device)
            print(json.dumps(dict(shape=name, documents=count, slots=slots, values=values,
                                  forward_seconds=fwd[0], forward_peak_gib=fwd[1],
                                  backward_seconds=bwd[0], backward_peak_gib=bwd[1])), flush=True)
        del call, tensor_inputs, targets, conditions, holder
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
