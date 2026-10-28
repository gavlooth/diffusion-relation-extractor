#!/usr/bin/env python3
"""Guarded phase-2 batching cutover: wait, benchmark, restart, and observe on the Spark."""
import argparse
import datetime
import json
from pathlib import Path
import statistics
import subprocess
import time

from prod_tune import ROOT, require_stopped, run_guarded, RESERVE_BYTES, STOP_BYTES

RUN = ROOT / "runs/prod"
SERVICE = "dre-prod-training.service"
ARTIFACTS = RUN / "phase2-batching"


def load(path):
    return json.loads(path.read_text())


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def status():
    result = subprocess.run(["systemctl", "--user", "show", SERVICE, "-p", "ActiveState", "-p", "NRestarts", "-p", "MainPID"], text=True, capture_output=True, check=True)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def metrics(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wait_boundary():
    """Do not stop at the estimated phase1_steps: preserve the actual consolidation budget."""
    while True:
        state = load(RUN / "latest/resume.json")
        if state.get("phase1_finished_at") is not None:
            break
        service = status()
        if service["ActiveState"] != "active":
            raise SystemExit(f"Service stopped before the real phase boundary: {service}")
        print(json.dumps({"waiting_for": "phase1_token_budget_exhaustion", "latest_step": state["next_step"], "tokens": state["consumed_tokens"], "time": time.time()}), flush=True)
        time.sleep(30)
    subprocess.run(["systemctl", "--user", "stop", SERVICE], check=True)
    state = load(RUN / "latest/resume.json")
    record = {"stopped_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "step": state["next_step"], "phase1_finished_at": state["phase1_finished_at"],
              "early_phase2_steps": state["next_step"] - state["phase1_finished_at"],
              "consumed_tokens": state["consumed_tokens"], "old_options": load(RUN / "options.json"),
              "loader": state["loader"], "service": status()}
    store(ARTIFACTS / "boundary.json", record)
    print(json.dumps({key: value for key, value in record.items() if key != "loader"}), flush=True)


def sample_gpu(path):
    output = path.open("w")
    try:
        process = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"], stdout=output, stderr=subprocess.STDOUT)
    except BaseException:
        output.close()
        raise
    return process, output


def finish_gpu(sampler):
    process, output = sampler
    process.terminate()
    process.wait(timeout=10)
    output.close()


def gpu_statistics(path):
    values = []
    for line in path.read_text().splitlines():
        try:
            values.append(float(line.rsplit(",", 1)[-1].strip()))
        except ValueError:
            continue
    return {"samples": len(values), "mean_utilization_percent": statistics.mean(values) if values else None,
            "idle_share": sum(value == 0 for value in values) / len(values) if values else None,
            "idle_definition": "utilization.gpu == 0 at 500ms samples"}


def regressions():
    require_stopped()
    cargo = ["cargo", "test", "--release", "--features", "cuda"]
    cases = [
        ("packed-gather", ["-p", "dre-relations", "--test", "relations", "packed_gather_equivalence"]),
        ("mention-f64", ["-p", "dre-relations", "--test", "relations", "mention_pool"]),
        ("denoiser-f64", ["-p", "dre-relations", "--test", "relations", "denoiser_precision_reference"]),
        ("span-pointer", ["-p", "dre-relations", "--test", "span_pointer"]),
        ("compact-scheduler", ["-p", "dre-relations", "--lib", "diffusion_scheduler::tests"]),
        ("production-replay", ["--lib", "production_loop::review_regressions"]),
        ("production-replay-gpu", ["--lib", "production_loop::review_regressions"]),
        ("source-immutability-cpu", ["--test", "source_immutability"]),
        ("source-immutability", ["--test", "source_immutability"]),
        ("optimizer-resume", ["--test", "production_checkpoint"]),
        ("optimizer-resume-gpu", ["--test", "production_checkpoint", "production_optimizer_and_atomic_bundles_resume_exactly_cuda"]),
        ("graph-attention-f64", ["-p", "dre-relations", "--lib", "graph_attention_tests::graph_csr_forward_backward_f64"]),
    ]
    reports = []
    for label, arguments in cases:
        command = cargo + arguments + ["--", "--nocapture", "--test-threads=1"]
        if label in {"packed-gather", "mention-f64", "denoiser-f64", "production-replay-gpu",
                     "source-immutability", "optimizer-resume-gpu", "graph-attention-f64"}:
            command = ["env", "DRE_TEST_GPU=1", *command, "--ignored"]
        with (ARTIFACTS / f"regression-{label}.log").open("wb") as log:
            code, safety = run_guarded(command, log,
                                      f"dre-phase2-gate-{label}-{int(time.time())}.scope")
        reports.append({"test": label, "returncode": code, "safety": safety})
        store(ARTIFACTS / "regressions.json", reports)
        print(json.dumps(reports[-1]), flush=True)
        if code != 0:
            raise SystemExit(f"GPU regression failed: {label}; production remains stopped")



def trials():
    require_stopped()
    boundary = load(ARTIFACTS / "boundary.json")
    old = boundary["old_options"]
    reports = []
    for budget in (32768, 65536):
        directory = ARTIFACTS / f"tokens-{budget}"
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "latest").exists():
            raise SystemExit(f"Trial already exists; refusing to benchmark a resumed trial: {directory}")
        options = dict(old, output=str(directory), batch_tokens=budget, trial=True, throughput_only=True, memory_headroom_bytes=RESERVE_BYTES,
                       phase2_restart={"checkpoint": str(RUN / "latest"), "remaining_tokens": 42_760_000,
                                       "reason": "Measured phase-2 token-budget batching throughput trial", "trial_steps": 8})
        store(directory / "options.json", options)
        sampler = sample_gpu(directory / "gpu.csv")
        started = time.monotonic()
        try:
            with (directory / "service.log").open("wb") as log:
                code, safety = run_guarded([str(ROOT / "target/release/prod_train"), "--config", str(directory / "options.json")], log,
                                          f"dre-phase2-{budget}-{int(time.time())}.scope")
        finally:
            finish_gpu(sampler)
        rows = metrics(directory / "metrics.jsonl")
        steps = [row for row in rows if row["kind"] == "step"]
        report = {"batch_tokens": budget, "returncode": code, "steps": len(steps), "wall_seconds": time.monotonic() - started,
                  "tokens_per_second": sum(row["tokens"] for row in steps) / sum(row["seconds"] for row in steps) if steps else None,
                  "tokens_per_step": [row["tokens"] for row in steps], "safety": safety,
                  "gpu": gpu_statistics(directory / "gpu.csv"),
                  "peak_cuda_bytes": max((row.get("gpu", {}).get("cuda_pool_peak_bytes", 0) or 0 for row in steps), default=0),
                  "minimum_available_bytes": min([safety["minimum_available_bytes"]] + [row["minimum_available_bytes"] for row in steps]),
                  "path": str(directory)}
        report["eligible"] = code == 0 and len(steps) == 8 and all(row["phase"] == 2 for row in steps) and report["minimum_available_bytes"] >= STOP_BYTES
        reports.append(report)
        store(ARTIFACTS / "trials.json", reports)
        print(json.dumps(report), flush=True)
    eligible = [report for report in reports if report["eligible"]]
    if not eligible:
        raise SystemExit("Neither guarded budget completed eight safe phase-2 steps")
    choice = max(eligible, key=lambda report: report["tokens_per_second"])
    options = dict(old, batch_tokens=choice["batch_tokens"], memory_headroom_bytes=RESERVE_BYTES, phase2_restart={
        "checkpoint": str(RUN / "latest"), "remaining_tokens": 42_760_000,
        "reason": "Deliberate phase-2 schedule restart after full phase-1 curriculum; measured 32K/64K token batching, preserving weights and Adam state"})
    store(ARTIFACTS / "selected-options.json", options)
    store(ARTIFACTS / "selection.json", choice)


def start():
    require_stopped()
    options = load(ARTIFACTS / "selected-options.json")
    # Old options remain in boundary.json and the previous start metric. No checkpoint is edited.
    store(RUN / "options.json", options)
    subprocess.run(["systemctl", "--user", "start", SERVICE], check=True)
    store(ARTIFACTS / "launch.json", {"unix_time": time.time(), "service": status()})


def monitor(minutes):
    started = time.time()
    end = time.monotonic() + minutes * 60
    states = []
    sampler = sample_gpu(ARTIFACTS / "production-gpu.csv")
    try:
        while True:
            current = status()
            states.append(current)
            print(json.dumps({"unix_time": time.time(), "service": current}), flush=True)
            if current["ActiveState"] != "active" or time.monotonic() >= end:
                break
            time.sleep(min(30, end - time.monotonic()))
    finally:
        finish_gpu(sampler)
    rows = [row for row in metrics(RUN / "metrics.jsonl") if row.get("unix_time", 0) >= started]
    steps = [row for row in rows if row["kind"] == "step"]
    report = {"seconds": time.time() - started, "steps": len(steps), "states": states,
              "tokens_per_second": sum(row["tokens"] for row in steps) / sum(row["seconds"] for row in steps) if steps else None,
              "wall_tokens_per_second": sum(row["tokens"] for row in steps) / (time.time() - started),
              "gpu": gpu_statistics(ARTIFACTS / "production-gpu.csv"), "baseline_mean_utilization_percent": 60,
              "baseline_idle_share": 0.25,
              "minimum_available_bytes": min((row["minimum_available_bytes"] for row in steps), default=None),
              "peak_cuda_bytes": max((row.get("gpu", {}).get("cuda_pool_peak_bytes", 0) or 0 for row in steps), default=0),
              "peak_process_rss_bytes": max((row.get("memory", {}).get("process_peak_rss_bytes", 0) or 0 for row in steps), default=0),
              "first_step": steps[0]["step"] if steps else None, "last_step": steps[-1]["step"] if steps else None}
    store(ARTIFACTS / "monitor.json", report)
    print(json.dumps(report), flush=True)
    if any(state["ActiveState"] != "active" or int(state["NRestarts"]) != 0 for state in states):
        raise SystemExit("Service stopped or restarted during monitoring")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("wait-boundary", "regressions", "trials", "start", "monitor"))
    parser.add_argument("--minutes", type=float, default=30)
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    {"wait-boundary": wait_boundary, "regressions": regressions, "trials": trials, "start": start,
     "monitor": lambda: monitor(args.minutes)}[args.action]()


if __name__ == "__main__":
    main()
