"""Opt-in, short warm-start fit on the three recorded reference documents.

Run with DRE_REVISION_FIT=1; this measures replay agreement, not held-out quality.
Historical records have no document memory or slot-GRU snapshots. Their initial
vectors are used, while held content and the teacher choice come from the log.
"""

import json
import math
import os
from pathlib import Path
import re
import time
from types import MethodType, SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from dre.circuit.evidence import Point
from dre.head.keep import KeepNetwork, SourceSpans
from dre.head.state import FieldState
from dre.head.revision import RevisionNetwork, revision_inputs


@pytest.mark.skipif(os.environ.get("DRE_REVISION_FIT") != "1", reason="short reference fit is opt-in")
def test_recorded_scope_decisions_fit(tmp_path, capsys):
    root = Path(os.environ.get("DRE_REFERENCE", str(Path.home() / "dre-scratch/reference/12400")))
    config = json.loads((root / "config.json").read_text())
    records, call, rows, reopen_count, reopen_fields = [], None, None, 0, 0
    for line in (root / "cases/extraction/events.jsonl").open():
        event = json.loads(line)
        if event["kind"] == "call":
            call, rows = event["call"], event["rows"]
        elif event["kind"] == "revision_draw" and call in (12, 25):
            records.append((call, rows, event))
        elif event["kind"] == "keep_decision" and event["reopened_mask"]:
            reopen_count += 1
            reopen_fields += event["reopened_mask"].bit_count()
    from safetensors import safe_open
    with safe_open(str(root / "weights.safetensors"), framework="pt") as weights:
        initial = weights.get_tensor("denoiser.keep_network.initial")
    keep = SimpleNamespace(width=len(initial), initial=initial)
    keep.previous_states = MethodType(KeepNetwork.previous_states, keep)
    batches, targets, documents = [], [], set()
    for number in (12, 25):
        meta = json.loads((root / f"cases/head/call{number}.json").read_text())
        tensors = load_file(root / f"cases/head/call{number}.safetensors")
        selected = [(rows, event) for call, rows, event in records if call == number]
        if not selected:
            continue
        rows = selected[0][0]
        width, batch = meta["shape"]["queries"], meta["shape"]["batch"]
        held = [[[None] * 5 for _ in range(width)] for _ in range(batch)]
        fixed = [[[False] * 5 for _ in range(width)] for _ in range(batch)]
        choices = {}
        for _, event in selected:
            row = event["row"]
            documents.add(rows[row]["document"])
            for candidate in event["candidates"]:
                for field, value in enumerate(candidate["fields"]):
                    if value is not None:
                        held[row][candidate["slot"]][field] = 0 if value == "Empty" else int(re.fullmatch(r"Value\((\d+)\)", value)[1])
            choices[row] = event["selected"]
        boundaries, points, offsets = [], [], []
        for tokens in meta["token_offsets"]:
            own = sorted({token["start"] + offset for token in tokens if token is not None for offset in token["valid_offsets"]})
            at = {value: index for index, value in enumerate(own)}
            pairs = {}
            for token, description in enumerate(tokens):
                if description is None:
                    continue
                for byte in description["valid_offsets"]:
                    pairs.setdefault(at[description["start"] + byte], []).append(Point(token, byte))
            boundaries.append(own)
            points.append(pairs)
            offsets.append([(-1, -1) if token is None else (token["start"], token["end"]) for token in tokens])
        source = tensors["input.context.h_final"]
        process = SimpleNamespace(
            done=[False] * batch, model=SimpleNamespace(no_relation=0, keep=keep),
            encoded=SimpleNamespace(h_final=source, relations=tensors["input.relations"], boundary_points=points),
            rows=batch, boundaries=boundaries, token_offsets=offsets,
            keep_memory=source.new_zeros(batch, width, keep.width),
            keep_fresh=torch.ones(batch, width, dtype=torch.bool), keep_decisions=source.new_zeros(batch, width, 5),
            retry_values=torch.full((batch, width, 5), -1), retry_fields=torch.zeros(batch, width, 5, dtype=torch.bool),
            retry_accepted=source.new_zeros(batch, width), levels=[row["level"] for row in rows], calls=[number] * batch)
        process.counts = [len(row) for row in held]
        values = torch.tensor([[[(-1 if value is None else value) for value in slot] for slot in row]
                               for row in held])
        process.state = FieldState(values, torch.tensor(fixed))
        spans = SourceSpans(source, offsets, boundaries, points)
        frame = SimpleNamespace(hidden=tensors["output.head_norm"], observations=(values, process.state.supplied))
        examples = revision_inputs(process, frame, source.new_zeros(batch, keep.width), spans)
        target = []
        for (row, slot), masks in zip(examples.slots, examples.masks.tolist(), strict=True):
            choice = choices.get(row)
            mask = sum(1 << f for f, yes in enumerate(choice["fields"]) if yes) if choice and choice["slot"] == slot else 0
            target.append(masks.index(mask))
        batches.append(examples)
        targets.extend(target)
    assert len(documents) <= 3
    torch.manual_seed(20261015)  # The reference extraction's sampling seed.
    network = RevisionNetwork(512)
    inputs = torch.cat([examples.inputs for examples in batches])
    masks = torch.cat([examples.masks for examples in batches])
    target = torch.tensor(targets)
    counts = target.bincount(minlength=4)
    weights = len(target) / counts.clamp_min(1)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config["train"]["optimizer"]["learning_rate"])

    def agreement():
        with torch.no_grad():
            predicted = network(inputs, masks).argmax(-1)
        selected = target != 0
        return dict(agree=int((predicted == target).sum()), total=len(target),
                    selected_agree=int((predicted[selected] == target[selected]).sum()), selected_total=int(selected.sum()))

    before = agreement()
    start, updates = time.monotonic(), 0
    while time.monotonic() - start < 120:
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(network(inputs, masks), target, weight=weights)
        loss.backward()
        optimizer.step()
        updates += 1
        after = agreement()
        if after["agree"] == after["total"]:
            break
    output = Path(os.environ.get("DRE_REVISION_WEIGHTS", str(tmp_path / "revision-fit.pt")))
    torch.save({"revision." + name: tensor for name, tensor in network.state_dict().items()}, output)
    report = dict(documents=sorted(documents), before=before, after=after, updates=updates,
                  seconds=time.monotonic() - start, parameters=sum(p.numel() for p in network.parameters()),
                  historical_reopen_decisions=reopen_count, historical_reopen_fields=reopen_fields,
                  weights=str(output), unavailable_history="initial slot and document vectors")
    with capsys.disabled():
        print("REVISION_FIT", json.dumps(report))
    assert after["selected_agree"] >= before["selected_agree"]
