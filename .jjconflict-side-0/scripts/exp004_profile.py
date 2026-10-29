#!/usr/bin/env python3
"""Summarize opt-in EXP004 region records; read logs only, never launch training."""
import argparse
import collections
import json
from pathlib import Path


def union_seconds(intervals):
    total = 0.0
    end = float("-inf")
    for first, last in sorted(intervals):
        total += max(0.0, last - max(first, end))
        end = max(end, last)
    return total


def summarize(path):
    completed = []
    pending = {}
    transfers = []
    autodiff = []
    pending_autodiff = {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        kind = row.get("kind")
        if kind == "exp004_autodiff_begin":
            pending_autodiff[row["root_node"]] = row
        elif kind == "exp004_autodiff_backward":
            pending_autodiff.pop(row["root_node"], None)
            autodiff.append(row)
        if kind not in {"exp004_profile_begin", "exp004_profile"}:
            if kind and kind.startswith("exp004_") and ("transfer" in kind or "matching" in kind):
                transfers.append(row)
            continue
        key = (row.get("scope", "root"), row.get("id"))
        if kind == "exp004_profile_begin":
            pending[key] = row
        else:
            pending.pop(key, None)
            completed.append(row)
    # These scopes are nested on the training thread. Sort once rather than comparing
    # every pair in logs containing thousands of per-field/per-refinement regions.
    intervals = sorted(((row["unix_start"],
                         row["unix_start"] + row.get("total_seconds", row.get("seconds", 0.0)),
                         index) for index, row in enumerate(completed)),
                       key=lambda interval: (interval[0], -interval[1]))
    children = collections.defaultdict(list)
    stack = []
    for first, last, index in intervals:
        while stack and (first >= stack[-1][0] or last > stack[-1][0]):
            stack.pop()
        if stack:
            children[stack[-1][1]].append((first, last))
        stack.append((last, index))
    groups = collections.defaultdict(list)
    shapes = collections.defaultdict(list)
    documents = []
    shape_fields = ("tokens", "queries", "rows", "mode", "edges",
                    "source_tokens", "byte_classes", "documents", "document_capacity", "input_shape")
    for index, row in enumerate(completed):
        scope = row.get("scope", "root")
        name = row["name"]
        total = row.get("total_seconds", row.get("seconds", 0.0))
        first = row["unix_start"]
        row["exclusive_total_seconds"] = max(0.0, total - union_seconds(children[index]))
        groups[(scope, name)].append(row)
        context = row.get("context", {})
        shape = tuple(context.get(key, row.get(key)) for key in shape_fields[:-1]) + (
            tuple(row.get("shape", ())),)
        shapes[(scope, name, shape)].append(row)
        if scope == "root" and name == "document":
            documents.append({**context, "seconds": total, "unix_start": first})
    timings = []
    fields = ("host_seconds", "resolve_seconds", "gpu_wait_seconds", "total_seconds",
              "input_resolve_seconds", "input_gpu_wait_seconds", "exclusive_total_seconds")
    counter_fields = ("autodiff_registration_calls", "autodiff_new_step_insertions")
    for (scope, name), rows in groups.items():
        timings.append({"scope": scope, "name": name, "calls": len(rows),
                        **{field: sum(row.get(field, 0.0) for row in rows) for field in fields},
                        **{field: sum(row.get(field, 0) for row in rows)
                           if any(field in row for row in rows) else None for field in counter_fields}})
    shape_costs = []
    for (scope, name, shape), rows in shapes.items():
        rows.sort(key=lambda row: row["unix_start"])
        times = [row.get("total_seconds", row.get("seconds", 0.0)) for row in rows]
        shape_costs.append({"scope": scope, "name": name,
                            "shape": dict(zip(shape_fields, shape)),
                            "calls": len(rows), "first_observed_seconds": times[0],
                            "repeat_mean_seconds": sum(times[1:]) / len(times[1:]) if len(times) > 1 else None,
                            "sum_seconds": sum(times)})
    return {
        "log": str(path), "completed_regions": len(completed),
        "timing_semantics": "Nested totals/host/waits are not additive. Exclusive totals subtract the union of completed nested regions. First vs repeat shapes indicate cold-shape cost but do not isolate compilation from autotuning or execution. GPU wait is not kernel-only time.",
        "regions": sorted(timings, key=lambda row: -row["exclusive_total_seconds"]),
        "documents": sorted(documents, key=lambda row: -row["seconds"]),
        "shapes": sorted(shape_costs, key=lambda row: -row["sum_seconds"]),
        "unfinished_regions": sorted(pending.values(), key=lambda row: row["unix_start"]),
        "matching_transfer_records": transfers,
        "autodiff_backward_records": autodiff,
        "unfinished_autodiff": sorted(pending_autodiff.values(), key=lambda row: row["unix_start"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log), indent=2))


if __name__ == "__main__":
    main()
