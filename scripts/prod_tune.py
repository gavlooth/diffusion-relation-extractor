#!/usr/bin/env python3
"""Serial real-data CUDA throughput trials and a 48-hour schedule from measured step times."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RESERVE_BYTES = 27_000_000_000
STOP_BYTES = 32_000_000_000


def require_stopped():
    state = subprocess.run(["systemctl", "--user", "is-active", "dre-prod-training.service"],
                           capture_output=True, text=True)
    if state.stdout.strip() != "inactive":
        raise SystemExit("Stop production before GPU regression/trials")
    if subprocess.run(["pgrep", "-x", "prod_train"], capture_output=True).returncode == 0:
        raise SystemExit("A prod_train process is already running")
    if subprocess.run(["pgrep", "-f", "^([^ ]*/)?target/release/"], capture_output=True).returncode == 0:
        raise SystemExit("A repository GPU executable is already running")


def available_memory():
    with open("/proc/meminfo") as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is unavailable; refusing an unprotected GPU trial")


def run_guarded(command, log, unit, timeout_seconds=600):
    minimum = available_memory()
    if minimum < STOP_BYTES:
        raise RuntimeError("Less than32GB available before trial; do not start the GPU")
    scoped = ["systemd-run", "--user", "--scope", "--quiet", "--unit", unit,
              "-p", "MemoryHigh=74G", "-p", "MemoryMax=80G", "-p", "MemorySwapMax=0",
              "nice", "-n", "10", *command]
    environment = dict(os.environ, DRE_CUDA_MEMORY_LIMIT_BYTES="80000000000",
                       DRE_CUDA_MEMORY_RESERVE_BYTES=str(RESERVE_BYTES))
    process = subprocess.Popen(scoped, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, env=environment)
    deadline = time.monotonic() + timeout_seconds
    peak = 0
    cgroup = None
    reason = None

    def stop_owned_scope():
        subprocess.run(["systemctl", "--user", "kill", "--kill-whom=all", "--signal=TERM", unit],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            subprocess.run(["systemctl", "--user", "kill", "--kill-whom=all", "--signal=KILL", unit],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    try:
        while True:
            minimum = min(minimum, available_memory())
            if cgroup is None:
                status = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"],
                                        capture_output=True, text=True)
                group = status.stdout.strip()
                if group:
                    cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
            if cgroup is not None:
                try:
                    peak = max(peak, int((cgroup / "memory.peak").read_text()))
                except (OSError, ValueError):
                    pass
            if minimum < STOP_BYTES:
                reason = "MemAvailable below32GB"
                stop_owned_scope()
                return 137, {"minimum_available_bytes": minimum, "cgroup_peak_bytes": peak, "stop_reason": reason, "command": scoped}
            if time.monotonic() >= deadline:
                reason = f"timeout{timeout_seconds}"
                stop_owned_scope()
                return 124, {"minimum_available_bytes": minimum, "cgroup_peak_bytes": peak, "stop_reason": reason, "command": scoped}
            try:
                code = process.wait(timeout=0.25)
                return code, {"minimum_available_bytes": minimum, "cgroup_peak_bytes": peak, "stop_reason": reason, "command": scoped}
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            stop_owned_scope()


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def source_multilabel_fractions(metrics):
    """Aggregate delivered candidate counts, not speculative loader draws or repeated snapshots."""
    final_step = next((row for row in reversed(metrics) if row.get("kind") == "step"), {})
    sources = {}
    for key, counts in final_step.get("data_mix", {}).get("strata", {}).items():
        phase, _stage, source, _language = key.split("/")
        total = sources.setdefault(f"{phase}/{source}", {"candidate_pairs": 0, "multilabel_pairs": 0})
        for field in ("candidate_pairs", "multilabel_pairs"):
            total[field] += counts[field]
    for counts in sources.values():
        counts["fraction"] = counts["multilabel_pairs"] / counts["candidate_pairs"] if counts["candidate_pairs"] else None
    return sources


def main():
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "models/tokenizer/tokenizer.json")
    parser.add_argument("--precision", choices=("fp32", "bf16_mixed"), required=True)
    parser.add_argument("--hours", type=float, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--trial-steps", type=int, default=12)
    parser.add_argument("--documents", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--rows", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--accumulations", type=int, nargs="*", default=[2, 4])
    parser.add_argument("--row-slots", type=int, default=512)
    parser.add_argument("--physical-tokens", type=int, default=8192)
    parser.add_argument("--physical-slots", type=int, default=2048)
    args = parser.parse_args()
    if args.trial_steps < 8 or args.hours <= 0:
        parser.error("at least 8 trial steps and positive hours required")
    binary = ROOT / "target/release/prod_train"
    require_stopped()
    if not args.tokenizer.is_file():
        raise SystemExit("production tokenizer prerequisite missing")
    base = ROOT / "runs/prod-tuning" / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base.mkdir(parents=True)
    inventory_options = base / "inventory-options.json"
    inventory_options.write_text(json.dumps({"tokenizer": str(args.tokenizer), "workers": args.workers}) + "\n")
    with (base / "inventory.log").open("wb") as log:
        # Cold scans of the real 35GB corpus must not consume a timed GPU trial's window.
        subprocess.run(["timeout", "600", str(binary), "--prepare-data", str(inventory_options)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    reports = []
    def run_trial(row, documents, accumulation):
        trial = base / f"row-{row}-docs-{documents}-accum-{accumulation}"
        trial.mkdir()
        options = {
            "tokenizer": str(args.tokenizer), "output": str(trial), "steps": args.trial_steps,
            "phase1_steps": args.trial_steps // 2, "warmup_steps": 2,
            "batch_documents": documents, "row_tokens": row, "accumulation": accumulation,
            "row_slots": args.row_slots, "max_padded_tokens": args.physical_tokens, "max_padded_slots": args.physical_slots,
            "workers": args.workers, "validation_per_shard": 1,
            "eval_interval": args.trial_steps, "checkpoint_minutes": 15,
            "precision": args.precision, "trial": True, "profile_encoder": True,
            "throughput_only": True,
            "memory_headroom_bytes": RESERVE_BYTES,
        }
        config = trial / "options.json"
        config.write_text(json.dumps(options, indent=2) + "\n")
        started = time.monotonic()
        with (trial / "service.log").open("wb") as log:
            unit = f"dre-tune-{base.name}-{row}-{documents}-{accumulation}.scope"
            code, safety = run_guarded([str(binary), "--config", str(config)], log, unit)
        metrics = []
        metrics_path = trial / "metrics.jsonl"
        if metrics_path.exists():
            for line in metrics_path.read_text().splitlines():
                try:
                    metrics.append(json.loads(line))
                except ValueError:
                    pass
        steps = [r for r in metrics if r.get("kind") == "step"]
        phase_stats = {}
        for phase in (1, 2):
            phase_steps = [r for r in steps if r["phase"] == phase]
            if phase_steps:
                phase_stats[str(phase)] = {
                    "tokens_per_second": sum(r["tokens"] for r in phase_steps) / sum(r["seconds"] for r in phase_steps),
                    "median_seconds": statistics.median(r["seconds"] for r in phase_steps),
                    "mean_seconds": statistics.mean(r["seconds"] for r in phase_steps),
                    "mean_tokens": statistics.mean(r["tokens"] for r in phase_steps),
                }
        memory = [safety["minimum_available_bytes"]]
        memory.extend(item["minimum_available_bytes"] for item in metrics if "minimum_available_bytes" in item)
        peak_rss = max((item.get("memory", {}).get("process_peak_rss_bytes", 0) or 0 for item in metrics), default=0)
        peak_cuda = max((item.get("gpu", {}).get("cuda_pool_peak_bytes", 0) or 0 for item in metrics), default=0)
        report = {"row_tokens": row, "batch_documents": documents, "accumulation": accumulation,
                  "row_slots": args.row_slots, "max_padded_tokens": args.physical_tokens, "max_padded_slots": args.physical_slots,
                  "returncode": code, "wall_seconds": time.monotonic() - started,
                  "phase": phase_stats, "min_mem_available_bytes": min(memory), "process_peak_rss_bytes": peak_rss,
                  "cuda_pool_peak_bytes": peak_cuda,
                  "multilabel_pair_fractions": source_multilabel_fractions(metrics),
                  "safety": safety, "path": str(trial), "throughput_semantics": "all_observed_source_batches_including_heavy_ReDocRED; no_tiny_batch_warmup_selection"}
        report["eligible"] = code == 0 and len(phase_stats) == 2 and min(memory) >= STOP_BYTES
        if report["eligible"]:
            report["score_tokens_per_second"] = 2 / sum(1 / phase_stats[str(p)]["tokens_per_second"] for p in (1, 2))
        reports.append(report)
        print(json.dumps(report), flush=True)
        (base / "trials.json").write_text(json.dumps(reports, indent=2) + "\n")
        return report

    for row in args.rows:
        for documents in args.documents:
            report = run_trial(row, documents, 1)
            if report["returncode"] != 0:
                # Larger batches increase memory/candidate pressure for this row length.
                break
    eligible = [r for r in reports if r["eligible"]]
    if not eligible:
        raise SystemExit(f"No complete guarded two-phase trial retained35GB available; see {base}")
    batch_choice = max(eligible, key=lambda r: r["score_tokens_per_second"])
    for accumulation in args.accumulations:
        if accumulation <= 1:
            parser.error("extra accumulation trials must be >1")
        run_trial(batch_choice["row_tokens"], batch_choice["batch_documents"], accumulation)
    choice = max((r for r in reports if r["eligible"]), key=lambda r: r["score_tokens_per_second"])
    p1 = choice["phase"]["1"]
    p2 = choice["phase"]["2"]
    evaluation = []
    metrics = Path(choice["path"]) / "metrics.jsonl"
    for line in metrics.read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "eval":
            evaluation.append(r["seconds"])
    # Allow 10% wall-time slack for evaluation, checkpoints and changing document lengths.
    effective_seconds = args.hours * 3600 * 0.9
    common_tokens = effective_seconds / (1/p1["tokens_per_second"] + 1/p2["tokens_per_second"])
    # Preserve the data plan's phase-2 100M budget; give remaining measured time to phase 1 (up to 600M).
    phase2_tokens = min(common_tokens, 100_000_000)
    phase1_tokens = min(600_000_000, max(1, effective_seconds - phase2_tokens / p2["tokens_per_second"]) * p1["tokens_per_second"])
    phase1_tokens = max(6, int(phase1_tokens))
    phase2_tokens = max(1, int(phase2_tokens))
    warm_start_tokens = phase1_tokens * 5 // 6
    phase1_consolidation_tokens = phase1_tokens - warm_start_tokens
    phase1_steps = max(1, int(phase1_tokens / p1["mean_tokens"]))
    phase2_steps = max(1, int(phase2_tokens / p2["mean_tokens"]))
    steps = phase1_steps + phase2_steps
    planned_seconds = (phase1_steps*p1["mean_seconds"] + phase2_steps*p2["mean_seconds"]) / 0.9
    options = {
        "tokenizer": str(args.tokenizer), "output": str(ROOT / "runs/prod"),
        "steps": steps, "phase1_steps": phase1_steps, "warmup_steps": max(1, int(steps * 0.05)),
        "warm_start_tokens": warm_start_tokens,
        "phase1_consolidation_tokens": phase1_consolidation_tokens,
        "phase2_consolidation_tokens": phase2_tokens,
        "batch_documents": choice["batch_documents"], "row_tokens": choice["row_tokens"],
        "row_slots": choice["row_slots"], "max_padded_tokens": choice["max_padded_tokens"], "max_padded_slots": choice["max_padded_slots"],
        "accumulation": choice["accumulation"], "workers": args.workers,
        "validation_per_shard": 8, "eval_interval": max(1, int(30*60 / max(p1["mean_seconds"], p2["mean_seconds"]))),
        "checkpoint_minutes": 15, "precision": args.precision, "trial": False,
        "memory_headroom_bytes": RESERVE_BYTES,
    }
    prod = ROOT / "runs/prod"
    prod.mkdir(exist_ok=True)
    if (prod / "latest").exists():
        raise SystemExit("Existing production latest: do not replace its exact-resume options")
    (prod / "options.json").write_text(json.dumps(options, indent=2) + "\n")
    result = {"choice": choice, "options": options, "hours_target": args.hours,
              "measured_trial_evaluation_seconds": evaluation, "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "cubecl_environment": os.environ.get("CUBECL_ENVIRONMENT"),
              "planned_seconds": planned_seconds,
              "phase_token_budgets": {"1": phase1_tokens, "2": phase2_tokens},
              "phase1_curriculum": {"warm_start_tokens": warm_start_tokens, "consolidation_tokens": phase1_consolidation_tokens, "plan_ratio": "5:1", "full_500M_plus_100M_completed": False},
              "estimated_end_if_started_now": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=planned_seconds)).isoformat(),
              "note": "Measured ~48h curriculum scaled down from500M+100M with5:1 phase1 ratio; actual transitions/end follow tokenbudgets, steps size LR estimates; 10% timing slack, validation/checkpoint costs and source length variation affect completion."}
    (prod / "tuning.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
