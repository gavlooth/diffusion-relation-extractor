#!/usr/bin/env python3
"""Prepare and run isolated production NaN replays on the Spark GPU host.

`prepare` is CPU-only. Every CUDA command requires the explicit
`--gpu-window-open` acknowledgement; outputs stay under runs/prod/diagnosis/nan-repro/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from prod_tune import require_stopped

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "r2": {
        "step": 6605,
        "batch_hash": "cf061f22288880d65373b95752338448bb861d0f859a2f87f0367d5fd74744dd",
        "weights": "runs/prod/exp004-a4f-20261021-r2/source/latest",
        "state_source": "runs/prod/exp004-a4f-20261021-r2/source/latest/resume.json",
        "records": "runs/prod/exp004-a4f-20261021-r2/metrics.jsonl",
        "record_kind": "nonfinite_gradient",
    },
    "6270": {
        "step": 6270,
        "batch_hash": "10e199d68e5057bfb8d34f53d4a507407fffc12e23617d245850880bfbcf8ad2",
        "weights": "runs/prod/diagnosis/a4b-6270-original/latest",
        "state_source": "runs/prod/diagnosis/a4b-6270-original/state-exact.json",
        "records": "runs/prod/diagnosis/a4b-6270-original/r-exact.json",
        "record_kind": "replay_batch",
    },
}
DIAG = Path("runs/prod/diagnosis/nan-repro")
STATE_NAME = "state-exact.json"
PLANS_NAME = "plans.json"
SANITIZER = "/usr/local/cuda-13.0/bin/compute-sanitizer"
TEST_ARGS = [
    "cargo", "test", "--release", "--features", "cuda", "-p",
    "diffusion-relation-extractor", "--lib", "--",
    "production_component_gradient_replay", "--ignored", "--nocapture",
    "--test-threads=1",
]
VENDOR_FILES = (
    "vendor/burn-cubecl/src/kernel/matmul/base.rs",
    "vendor/burn-cubecl-fusion/src/engine/codegen/kernel.rs",
    "vendor/burn-cubecl-fusion/src/optim/matmul/optimization.rs",
    "vendor/burn-cubecl-fusion/src/engine/launch/vectorization/planner.rs",
)
UNPATCHED_VENDOR_HASHES = {
    "vendor/burn-cubecl/src/kernel/matmul/base.rs":
        "1726e4407a80c3f148c0052d81dd0796f124eac3957ad3f2e75c2ccd567280dd",
    "vendor/burn-cubecl-fusion/src/engine/codegen/kernel.rs":
        "9f9429ed4c4c763ea6b89e1b4e11d27e8e4e3b3e3e3e757f27da4b538b2e7c03",
    "vendor/burn-cubecl-fusion/src/optim/matmul/optimization.rs":
        "c765e0a0c2152e2060250f485975f380049563ba74f520f8bb03910015ff05e3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(case: str) -> None:
    root = ROOT.resolve()
    source = CASES[case]
    weights = Path(source["weights"])
    resume_path = Path(source["state_source"])
    records_path = Path(source["records"])
    if not (root / "Cargo.toml").is_file():
        raise SystemExit(f"not a repository root: {root}")
    if not (root / resume_path).is_file() or not (root / records_path).is_file():
        raise SystemExit(f"missing immutable {case} replay inputs")

    state = json.loads((root / resume_path).read_text())
    step = source["step"]
    batch_hash = source["batch_hash"]
    if state.get("next_step") != step:
        raise SystemExit(f"{case} source next_step={state.get('next_step')}, expected {step}")
    pending = state.get("nonfinite_gradient_batch")
    if pending is not None and (pending.get("step") != step or pending.get("batch_hash") != batch_hash):
        raise SystemExit(f"{case} source checkpoint has a pending failure for another batch")
    state["nonfinite_gradient_batch"] = None

    record = None
    record_line = None
    with (root / records_path).open() as records:
        for line in records:
            row = json.loads(line)
            if row.get("kind") == source["record_kind"] and row.get("batch_hash") == batch_hash:
                record = row
                record_line = line
                break
    if record is None:
        raise SystemExit(f"no {source['record_kind']} record for {batch_hash} in {records_path}")
    recorded_step = record.get("step", record.get("loader_step"))
    if recorded_step != step:
        raise SystemExit(f"{case} record step={recorded_step}, expected {step}")
    plans = record.get("physical_plans")
    if not isinstance(plans, list) or len(plans) != 2:
        raise SystemExit(f"{case} expected two exact physical microbatches, found {plans!r}")
    for index, plan in enumerate(plans):
        if plan.get("microbatch") != index or not all(
            key in plan for key in ("placement", "tokens_per_row", "queries_per_row", "oversized_document", "seed")
        ):
            raise SystemExit(f"{case} physical plan {index} is incomplete or reordered: {plan!r}")

    out_dir = root / DIAG / case
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / STATE_NAME
    plans_path = out_dir / PLANS_NAME
    state_path.write_text(json.dumps(state, separators=(",", ":")) + "\n")
    plans_path.write_text(json.dumps(plans, separators=(",", ":")) + "\n")
    source_manifest = root / weights / "manifest.json"
    prepared = {
        "case": case,
        "batch_hash": batch_hash,
        "step": step,
        "documents": record.get("documents"),
        "weights": str(weights),
        "state": str(DIAG / case / STATE_NAME),
        "plans": str(DIAG / case / PLANS_NAME),
        "physical_plans": plans,
        "pending_record_removed": True,
        "source_resume_sha256": sha256_file(root / resume_path),
        "source_bundle_manifest_sha256": sha256_file(source_manifest),
        "source_record_sha256": hashlib.sha256(record_line.encode()).hexdigest(),
        "state_sha256": sha256_file(state_path),
        "plans_sha256": sha256_file(plans_path),
    }
    (out_dir / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    print(json.dumps(prepared, indent=2))

def safe_label(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise SystemExit("label must use 1-80 ASCII letters, digits, '.', '_' or '-'")
    return value


def run(args: argparse.Namespace) -> int:
    if not args.gpu_window_open:
        raise SystemExit("CUDA execution is blocked until the parent grants GPU WINDOW OPEN; pass --gpu-window-open only then")
    require_stopped()
    root = ROOT.resolve()
    case_dir = root / DIAG / args.case
    prepared_path = case_dir / "prepared.json"
    if not prepared_path.is_file():
        raise SystemExit(f"run `python3 scripts/nan_repro.py prepare --case {args.case}` on the GPU host first")
    prepared = json.loads(prepared_path.read_text())
    batch_hash = prepared["batch_hash"]
    step = prepared["step"]
    plans_path = root / prepared["plans"]
    state_path = root / prepared["state"]
    if prepared.get("case") != args.case or not plans_path.is_file() or not state_path.is_file():
        raise SystemExit("prepared replay manifest does not match this case or is missing state/plans")

    label = safe_label(args.label)
    run_dir = case_dir / label
    run_dir.mkdir(parents=True, exist_ok=False)
    report = DIAG / args.case / f"{label}.jsonl"
    if (root / report).exists():
        raise SystemExit(f"refusing to append to existing replay report: {report}")
    plans_text = json.dumps(json.loads(plans_path.read_text()), separators=(",", ":"))
    environment = args.environment or f"dre-nan-{step}-{uuid.uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", environment):
        raise SystemExit("CubeCL environment must use 1-80 ASCII letters, digits, '.', '_' or '-'")

    env = os.environ.copy()
    env.update({
        "DRE_TEST_GPU": "1",
        "BURN_DEVICE": "cuda",
        "CUBECL_ENVIRONMENT": environment,
        "DRE_CUDA_MEMORY_LIMIT_BYTES": str(args.memory_limit_bytes),
        "DRE_CUDA_MEMORY_RESERVE_BYTES": str(args.memory_reserve_bytes),
        "DRE_DIAG_WEIGHTS": prepared["weights"],
        "DRE_DIAG_STATE": prepared["state"],
        "DRE_DIAG_REPORT": str(report),
        "DRE_DIAG_HASHES": batch_hash,
        "DRE_DIAG_PLANS": plans_text,
        "DRE_DIAG_COMPONENTS": "total",
        "DRE_DIAG_STEPS": "1",
        "DRE_DIAG_ASSERT_FINITE": "1",
        "DRE_DIAG_POOL_POISON_MIB": str(args.poison_mib if args.mode == "poison" else 0),
        "BURN_FUSION_LOG": "full",
        "RUST_BACKTRACE": "full",
    })
    if args.microbatches:
        env["DRE_DIAG_MICROBATCH_INDICES"] = args.microbatches
    else:
        env.pop("DRE_DIAG_MICROBATCH_INDICES", None)
    if args.autotune_level:
        env["CUBECL_AUTOTUNE_LEVEL"] = args.autotune_level
    if args.mode in {"initcheck", "memcheck", "racecheck", "autotune"}:
        cubecl_log = str((run_dir / "cubecl.log").resolve())
        env["CUBECL_DEBUG_LOG"] = cubecl_log
    else:
        env.pop("CUBECL_DEBUG_LOG", None)
    if args.fusion_trigger_log:
        env["DRE_FUSION_TRIGGER_LOG"] = str((run_dir / "fusion-triggers.log").resolve())
    else:
        env.pop("DRE_FUSION_TRIGGER_LOG", None)

    command = TEST_ARGS
    if args.mode in {"initcheck", "memcheck", "racecheck"}:
        command = [
            SANITIZER, "--tool", args.mode, "--error-exitcode", "79",
            "--print-limit", "1000", *command,
        ]
    command = ["timeout", "--kill-after=10s", f"{args.timeout_seconds}s", *command]
    config = {
        "case": args.case,
        "batch_hash": batch_hash,
        "step": step,
        "mode": args.mode,
        "label": label,
        "command": command,
        "gpu_window_acknowledged": True,
        "cubecl_environment": environment,
        "autotune_level": args.autotune_level or "balanced (CubeCL default)",
        "microbatches": args.microbatches or "all (exact two-microbatch failed plan)",
        "pool_poison_mib": args.poison_mib if args.mode == "poison" else 0,
        "timeout_seconds": args.timeout_seconds,
        "cwd": str(root),
        "report": str(report),
        "environment": {key: env[key] for key in (
            "DRE_TEST_GPU", "BURN_DEVICE", "CUBECL_ENVIRONMENT", "DRE_CUDA_MEMORY_LIMIT_BYTES",
            "DRE_CUDA_MEMORY_RESERVE_BYTES", "DRE_DIAG_WEIGHTS", "DRE_DIAG_STATE", "DRE_DIAG_REPORT",
            "DRE_DIAG_HASHES", "DRE_DIAG_COMPONENTS", "DRE_DIAG_STEPS", "DRE_DIAG_ASSERT_FINITE",
            "CUBECL_AUTOTUNE_LEVEL", "CUBECL_DEBUG_LOG", "DRE_DIAG_MICROBATCH_INDICES",
            "DRE_FUSION_TRIGGER_LOG",
        ) if key in env},
    }
    (run_dir / "command.json").write_text(json.dumps(config, indent=2) + "\n")
    log_path = run_dir / "stdout.log"
    started = time.monotonic()
    with log_path.open("wb") as output:
        output.write((json.dumps(config, indent=2) + "\n\n").encode())
        output.flush()
        status = subprocess.run(command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
    result = {
        "case": args.case,
        "batch_hash": batch_hash,
        "mode": args.mode,
        "label": label,
        "status": status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "command": str(run_dir / "command.json"),
        "stdout": str(log_path),
        "report": str(root / report),
        "cubecl_log": str((run_dir / "cubecl.log").resolve()) if "CUBECL_DEBUG_LOG" in env else None,
        "fusion_trigger_log": str((run_dir / "fusion-triggers.log").resolve()) if "DRE_FUSION_TRIGGER_LOG" in env else None,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return status


def run_cpu(args: argparse.Namespace) -> int:
    root = ROOT.resolve()
    case_dir = root / DIAG / args.case
    prepared_path = case_dir / "prepared.json"
    if not prepared_path.is_file():
        raise SystemExit(f"run `python3 scripts/nan_repro.py prepare --case {args.case}` on the GPU host first")
    prepared = json.loads(prepared_path.read_text())
    plans_path = root / prepared["plans"]
    state_path = root / prepared["state"]
    if prepared.get("case") != args.case or not plans_path.is_file() or not state_path.is_file():
        raise SystemExit("prepared replay manifest does not match this case or is missing state/plans")

    label = safe_label(args.label)
    run_dir = case_dir / label
    run_dir.mkdir(parents=True, exist_ok=False)
    report = DIAG / args.case / f"{label}.jsonl"
    if (root / report).exists():
        raise SystemExit(f"refusing to append to existing replay report: {report}")
    plans_text = json.dumps(json.loads(plans_path.read_text()), separators=(",", ":"))
    target_dir = str(Path(args.target_dir).expanduser())
    env = os.environ.copy()
    for key in (
        "DRE_TEST_GPU", "CUBECL_ENVIRONMENT", "DRE_CUDA_MEMORY_LIMIT_BYTES",
        "DRE_CUDA_MEMORY_RESERVE_BYTES", "BURN_FUSION_LOG", "CUBECL_DEBUG_LOG",
        "CUBECL_AUTOTUNE_LEVEL", "DRE_FUSION_TRIGGER_LOG",
    ):
        env.pop(key, None)
    env.update({
        "DRE_DIAG_CPU": "1",
        "BURN_DEVICE": "ndarray",
        "CUDA_VISIBLE_DEVICES": "",
        "RAYON_NUM_THREADS": str(args.threads),
        "RUST_TEST_THREADS": "1",
        "CARGO_TARGET_DIR": target_dir,
        "DRE_DIAG_WEIGHTS": prepared["weights"],
        "DRE_DIAG_STATE": prepared["state"],
        "DRE_DIAG_REPORT": str(report),
        "DRE_DIAG_HASHES": prepared["batch_hash"],
        "DRE_DIAG_PLANS": plans_text,
        "DRE_DIAG_COMPONENTS": "total",
        "DRE_DIAG_STEPS": "1",
        "DRE_DIAG_ASSERT_FINITE": "1",
        "DRE_DIAG_POOL_POISON_MIB": "0",
    })
    if args.microbatches:
        env["DRE_DIAG_MICROBATCH_INDICES"] = args.microbatches
    else:
        env.pop("DRE_DIAG_MICROBATCH_INDICES", None)

    command = [
        "nice", "-n", "19", "timeout", "--kill-after=10s",
        f"{args.timeout_seconds}s", "cargo", "test", "--release", "-j", str(args.jobs),
        "-p", "diffusion-relation-extractor", "--lib", "--",
        "production_component_gradient_replay", "--ignored", "--nocapture",
        "--test-threads=1",
    ]
    config = {
        "case": args.case,
        "batch_hash": prepared["batch_hash"],
        "step": prepared["step"],
        "device": "ndarray",
        "label": label,
        "command": command,
        "microbatches": args.microbatches or "all",
        "pool_poison_mib": 0,
        "timeout_seconds": args.timeout_seconds,
        "cargo_target_dir": target_dir,
        "cwd": str(root),
        "report": str(report),
        "environment": {key: env[key] for key in (
            "DRE_DIAG_CPU", "BURN_DEVICE", "CUDA_VISIBLE_DEVICES", "RAYON_NUM_THREADS",
            "RUST_TEST_THREADS", "DRE_DIAG_WEIGHTS", "DRE_DIAG_STATE", "DRE_DIAG_REPORT",
            "DRE_DIAG_HASHES", "DRE_DIAG_COMPONENTS", "DRE_DIAG_STEPS",
            "DRE_DIAG_ASSERT_FINITE", "DRE_DIAG_POOL_POISON_MIB",
            "DRE_DIAG_MICROBATCH_INDICES",
        ) if key in env},
    }
    (run_dir / "command.json").write_text(json.dumps(config, indent=2) + "\n")
    log_path = run_dir / "stdout.log"
    started = time.monotonic()
    with log_path.open("wb") as output:
        output.write((json.dumps(config, indent=2) + "\n\n").encode())
        output.flush()
        status = subprocess.run(command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
    result = {
        "case": args.case,
        "batch_hash": prepared["batch_hash"],
        "device": "ndarray",
        "label": label,
        "status": status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "command": str(run_dir / "command.json"),
        "stdout": str(log_path),
        "report": str(root / report),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return status


def run_regression(args: argparse.Namespace) -> int:
    if not args.gpu_window_open:
        raise SystemExit("CUDA execution is blocked until the parent grants GPU WINDOW OPEN; pass --gpu-window-open only then")
    root = ROOT.resolve()
    label = safe_label(args.label)
    environment = args.environment or f"dre-{args.version}-{uuid.uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", environment):
        raise SystemExit("CubeCL environment must use 1-80 ASCII letters, digits, '.', '_' or '-'")
    target_dir = Path(args.target_dir) if args.target_dir else root / "target"
    vendor_hashes = {path: sha256_file(root / path) for path in VENDOR_FILES}
    if args.version == "unpatched":
        mismatches = {
            path: {"expected": expected_hash, "actual": vendor_hashes[path]}
            for path, expected_hash in UNPATCHED_VENDOR_HASHES.items()
            if vendor_hashes[path] != expected_hash
        }
        if mismatches:
            raise SystemExit(f"unpatched vendor sources do not match main: {mismatches!r}")
    run_dir = root / DIAG / "regressions" / label
    run_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("DRE_CUDA_MEMORY_RESERVE_BYTES", None)
    env.update({
        "DRE_TEST_GPU": "1",
        "BURN_DEVICE": "cuda",
        "DRE_CUDA_MEMORY_LIMIT_BYTES": str(args.memory_limit_bytes),
        "CUBECL_ENVIRONMENT": environment,
        "BURN_FUSION_LOG": "full",
        "CARGO_TARGET_DIR": str(target_dir),
    })
    command = [
        "timeout", "--kill-after=10s", f"{args.timeout_seconds}s", "cargo", "test",
        "--features", "cuda", "--lib", args.test_filter, "--",
        "--ignored", "--nocapture", "--test-threads=1",
    ]
    config = {
        "version": args.version,
        "test_filter": args.test_filter,
        "label": label,
        "command": command,
        "cwd": str(root),
        "target_dir": str(target_dir),
        "vendor_source_sha256": vendor_hashes,
        "timeout_seconds": args.timeout_seconds,
        "cubecl_environment": environment,
        "environment": {
            key: env[key] for key in (
                "DRE_TEST_GPU", "BURN_DEVICE", "DRE_CUDA_MEMORY_LIMIT_BYTES",
                "CUBECL_ENVIRONMENT", "BURN_FUSION_LOG", "CARGO_TARGET_DIR",
            )
        },
    }
    (run_dir / "command.json").write_text(json.dumps(config, indent=2) + "\n")
    log_path = run_dir / "stdout.log"
    started = time.monotonic()
    with log_path.open("wb") as output:
        output.write((json.dumps(config, indent=2) + "\n\n").encode())
        output.flush()
        status = subprocess.run(command, cwd=root, env=env, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
    result = {
        "version": args.version,
        "test_filter": args.test_filter,
        "label": label,
        "status": status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "command": str(run_dir / "command.json"),
        "stdout": str(log_path),
        "vendor_source_sha256": vendor_hashes,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return status

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare_parser = subparsers.add_parser("prepare", help="extract exact replay inputs (CPU-only)")
    prepare_parser.add_argument("--case", choices=tuple(CASES), default="r2")
    run_parser = subparsers.add_parser("run", help="run one guarded CUDA replay or sanitizer")
    run_parser.add_argument("--gpu-window-open", action="store_true", help="required explicit parent GPU-window acknowledgement")
    run_parser.add_argument("--case", choices=tuple(CASES), default="r2")
    run_parser.add_argument("--mode", choices=("replay", "poison", "autotune", "initcheck", "memcheck", "racecheck"), required=True)
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--environment", help="explicit CubeCL environment; otherwise a fresh UUID per process")
    run_parser.add_argument("--autotune-level", choices=("minimal", "balanced", "extensive", "full"))
    run_parser.add_argument("--microbatches", help="optional original plan indices (e.g. 1 for 6270's one-document microbatch)")
    run_parser.add_argument("--poison-mib", type=int, default=1024)
    run_parser.add_argument("--fusion-trigger-log", action="store_true", help="capture fusion singleton-axis trigger counts")
    run_parser.add_argument("--timeout-seconds", type=int, default=1500)
    run_parser.add_argument("--memory-limit-bytes", type=int, default=80_000_000_000)
    run_parser.add_argument("--memory-reserve-bytes", type=int, default=27_000_000_000)
    regression_parser = subparsers.add_parser("regression", help="run one guarded CUDA regression and save its output")
    regression_parser.add_argument("--gpu-window-open", action="store_true", help="required explicit parent GPU-window acknowledgement")
    regression_parser.add_argument("--version", choices=("unpatched", "patched"), required=True)
    regression_parser.add_argument("--test-filter", choices=(
        "fused_gather_singleton_index_broadcast_cuda",
        "fused_gather_nonlast_singleton_source_broadcast_cuda",
        "fused_gather_expanded_zero_stride_indices_cuda",
        "fused_select_singleton_source_broadcast_cuda",
        "fused_select_last_dimension_singleton_broadcast_cuda",
        "fused_cat_singleton_source_broadcast_cuda",
        "zero_shared_dimension_matmul_is_zero_after_nan_pool_poison_cuda",
    ), required=True)
    regression_parser.add_argument("--label", required=True)
    regression_parser.add_argument("--environment", help="fresh CubeCL environment name")
    regression_parser.add_argument("--target-dir", help="override Cargo target directory for the isolated unpatched tree")
    regression_parser.add_argument("--timeout-seconds", type=int, default=120)
    regression_parser.add_argument("--memory-limit-bytes", type=int, default=2_000_000_000)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.case)
        return 0
    if args.action == "regression":
        return run_regression(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
