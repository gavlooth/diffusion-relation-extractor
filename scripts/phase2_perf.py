#!/usr/bin/env python3
"""Serial guarded EXP004 profiling; service actions use prod_service.py --config PATH."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import threading
import collections
import sqlite3
import shutil
import tomllib
import uuid

from prod_tune import ROOT, run_guarded, available_memory, RESERVE_BYTES, STOP_BYTES
from phase2_batching import load, store, metrics, require_stopped, sample_gpu, finish_gpu, gpu_statistics
EXTRACTION_MODES = {"provided_entities", "proposed_entities"}
SELECTION_MODE = "proposed_entities"


class HostSampler:
    """Attribute serial CPU time to the actual training threads, including the CubeCL submitter."""
    def __init__(self, perf_directory=None):
        self.stop = threading.Event()
        self.threads = {}
        self.minimum_available_bytes = available_memory()
        self.memory_samples = []
        self.perf_directory = perf_directory
        self.perf = None
        self.perf_log = None
        self.worker = threading.Thread(target=self.sample, daemon=True)
        self.worker.start()

    def sample(self):
        while not self.stop.is_set():
            available = available_memory()
            self.minimum_available_bytes = min(self.minimum_available_bytes, available)
            self.memory_samples.append((time.time(), available))
            for process in Path("/proc").glob("[0-9]*"):
                try:
                    if (process / "exe").resolve().name != "prod_train":
                        continue
                    if self.perf_directory is not None and self.perf is None:
                        self.perf_log = (self.perf_directory / "perf.log").open("wb")
                        self.perf = subprocess.Popen(["sudo", "-n", "perf", "record", "-F", "99",
                            "--call-graph", "dwarf,16384", "--output", str(self.perf_directory / "cpu.data"),
                            "--pid", process.name], stdout=self.perf_log, stderr=subprocess.STDOUT)
                    for task in (process / "task").iterdir():
                        stat = (task / "stat").read_text()
                        name = stat.split("(", 1)[1].rsplit(")", 1)[0]
                        fields = stat.rsplit(")", 1)[1].split()
                        ticks = int(fields[11]) + int(fields[12])
                        self.threads[(process.name, task.name)] = (name, ticks)
                except (OSError, ValueError):
                    continue
            self.stop.wait(0.5)

    def finish(self):
        self.stop.set()
        self.worker.join()
        if self.perf is not None:
            if self.perf.poll() is None:
                subprocess.run(["sudo", "-n", "kill", "-INT", str(self.perf.pid)], check=True)
            self.perf.wait(timeout=30)
            self.perf_log.close()
            with (self.perf_directory / "cpu.txt").open("wb") as output:
                subprocess.run(["sudo", "-n", "perf", "report", "--stdio", "--no-children",
                    "--sort", "comm,symbol", "--percent-limit", "1", "--input",
                    str(self.perf_directory / "cpu.data")], stdout=output, check=True)
        tick_rate = os.sysconf("SC_CLK_TCK")
        return [{"pid": pid, "tid": tid, "name": name, "cpu_seconds": ticks / tick_rate}
                for (pid, tid), (name, ticks) in sorted(self.threads.items(), key=lambda item: -item[1][1])[:20]]


def sampled_step_minimum(row, samples):
    return min((available for timestamp, available in samples
                if row["unix_time"] - row["seconds"] <= timestamp <= row["unix_time"]),
               default=row.get("memory", {}).get("available_bytes"))


def native_extraction_protocol(evaluation):
    metric = evaluation["metrics"]
    return (evaluation.get("phase") == 2 and metric.get("selection_mode") == SELECTION_MODE
            and set(metric.get("modes", {})) == EXTRACTION_MODES)


def native_best_selection(evaluation, source_best_f1, best):
    """Mirror ResumeState::record_selection; an inherited best need not be improved."""
    f1 = evaluation["metrics"]["f1"]
    requires_best = source_best_f1 is None or f1 > source_best_f1
    correct = native_extraction_protocol(evaluation) and (best is None if not requires_best else (
        best is not None and best["best_f1"] == f1 and best["selection_phase"] == 2
        and best["selection_mode"] == SELECTION_MODE))
    return {"source_best_f1": source_best_f1, "f1": f1, "new_best_expected": requires_best,
            "best_written": best is not None, "correct": correct}


def artifact_directory(run, label, source=None):
    """Keep new profiling output separate from preserved checkpoints and historical runs."""
    run = Path(run).resolve()
    root = ROOT / "runs/exp"
    if not run.is_relative_to(root) or run == root:
        raise ValueError("--run must name an experiment under runs/exp/, never production output")
    if not label or label in {".", ".."} or Path(label).name != label:
        raise ValueError("label must be a single directory name")
    artifacts = run / "phase2-perf"
    if source is not None:
        source = Path(source).resolve()
        if artifacts.is_relative_to(source) or source.is_relative_to(artifacts):
            raise ValueError("profiling output must not overlap the source checkpoint")
    return artifacts / label


def cuda_cache_root(runtime_config):
    """Match CubeCL's configured cache location for this repository's launch cwd."""
    location = tomllib.loads(runtime_config).get("environment", {}).get("path", "target")
    cache_home = os.environ.get("XDG_CACHE_HOME")
    user_cache = (Path(cache_home) if cache_home and Path(cache_home).is_absolute()
                  else Path.home() / ".cache") / "cubecl"
    if location == "local":
        return ROOT
    if location == "global":
        return user_cache
    if isinstance(location, dict) and set(location) == {"directory"}:
        return (ROOT / location["directory"]).resolve()
    if location != "target":
        raise ValueError(f"unsupported CubeCL cache location: {location!r}")
    manifests = [parent for parent in (ROOT, *ROOT.parents) if (parent / "Cargo.toml").exists()]
    if manifests:
        return manifests[-1] / "target/environment"
    return user_cache


def environment_databases(environment):
    """Observe actual stores, including the precision suffix appended by dre_core."""
    databases = []
    for path in sorted(Path(environment["cache_root"]).glob(environment["name"] + "*.db")):
        files = []
        for candidate in (path, *(Path(str(path) + suffix) for suffix in ("-wal", "-tshm", "-shm"))):
            if candidate.exists():
                stat = candidate.stat()
                files.append({"path": str(candidate), "bytes": stat.st_size,
                              "modified_unix": stat.st_mtime})
        databases.append({"active_environment_name": path.stem, "database": str(path), "files": files})
    return databases


def fresh_trial_environment(runtime_config):
    """Never inherit the shared/default tuning database when measuring a new trial."""
    burn_path = ROOT / "burn.toml"
    burn_config = burn_path.read_text() if burn_path.exists() else None
    environment = {
        "name": "dre-exp004-perf-" + uuid.uuid4().hex,
        "name_semantics": "CubeCL environment name, not a JSON filename",
        "inherited_name_replaced": os.environ.get("CUBECL_ENVIRONMENT"),
        "cache_root": str(cuda_cache_root(runtime_config)),
        "cubecl_config": {"path": str(ROOT / "cubecl.toml"), "contents": runtime_config,
                          "sha256": hashlib.sha256(runtime_config.encode()).hexdigest()},
        "burn_config": {"path": str(burn_path), "contents": burn_config,
                        "sha256": hashlib.sha256(burn_config.encode()).hexdigest() if burn_config is not None else None},
    }
    environment["initial_databases"] = environment_databases(environment)
    if environment["initial_databases"]:
        raise RuntimeError("new trial environment already has cache databases")
    return environment


def trial_command(options_path, environment):
    return ["env", "CUBECL_ENVIRONMENT=" + environment["name"],
            str(ROOT / "target/release/prod_train"), "--config", str(options_path)]


def trial_options(base, args, directory):
    """Import the selected checkpoint into an isolated new-objective experiment."""
    retired = {
        "phase2_restart", "experiment_start", "experiment_learning_rate_continue",
        "experiment_learning_rate_restart", "masked_pointer_training", "span_loss_weight",
        "span_balance_exhaustive", "joint_span_scorer", "joint_span_warm_start",
        "bank_aware_adaptation", "proposal_max_spans", "proposal_min_confidence",
        "proposal_length_prior", "selection_proposal_max_spans",
        "adaptive_refinement", "constraints_enabled",
    }
    options = {key: value for key, value in base.items() if key not in retired}
    if isinstance(options.get("guidance"), dict):
        options["guidance"] = {key: value for key, value in options["guidance"].items()
                               if key != "constraints_enabled"}
    options.update(
        output=str(directory), batch_tokens=args.tokens, row_slots=args.row_slots,
        accumulation=1, trial=True, throughput_only=not args.native_validation,
        profile_encoder=args.profile, slot_chunk=args.chunk, selection_mode=SELECTION_MODE,
        max_padded_slots=args.slots, max_padded_tokens=args.padded_tokens,
        memory_headroom_bytes=RESERVE_BYTES, eval_interval=1_000_000,
        phase2_consolidation_tokens=args.remaining_tokens,
        encoder_learning_rate=0.00001, mention_boundary_loss_weight=1.0, pointer_loss_weight=1.0,
        source_queries={"minimum": 64, "density_numerator": 10, "density_denominator": 29},
        experiment_start={
            "checkpoint": str(args.source_checkpoint.resolve()),
            "remaining_tokens": args.remaining_tokens,
            "reason": f"EXP004 profiling trial: {args.label}",
            "trial_steps": args.steps,
        },
        experiment_learning_rate_restart={
            "peak_learning_rate": 0.0002, "warmup_tokens": 427940,
        },
    )
    return options


def trial(args):
    require_stopped()
    directory = artifact_directory(args.run, args.label, args.source_checkpoint)
    options = trial_options(load(args.options), args, directory)
    directory.mkdir(parents=True, exist_ok=False)
    store(directory / "options.json", options)
    runtime_config = (ROOT / "cubecl.toml").read_text()
    environment = fresh_trial_environment(runtime_config)
    store(directory / "runtime-environment.json", environment)
    command = trial_command(directory / "options.json", environment)
    if args.native_validation:
        command = ["env", "DRE_VALIDATION_PROFILE=1", *command]
    if args.profile:
        command = ["env", "DRE_COMPONENT_PROFILE=1", *command]
    if args.budget_diagnostics:
        command = ["env", "DRE_CUDA_BUDGET_DIAGNOSTICS=1", *command]
    if args.nsys:
        command = ["nsys", "profile", "--trace=cuda,osrt", "--sample=process-tree",
                   "--cpuctxsw=process-tree", "--force-overwrite=true", "--output", str(directory / "trace"), *command]
    sampler = sample_gpu(directory / "gpu.csv")
    host_sampler = HostSampler(directory if args.perf else None)
    started = time.monotonic()
    try:
        with (directory / "service.log").open("wb") as log:
            code, safety = run_guarded(command, log, f"dre-perf-{args.label}-{int(time.time())}.scope", args.timeout)
    finally:
        finish_gpu(sampler)
        cpu_threads = host_sampler.finish()
    store(directory / "host-memory.json", host_sampler.memory_samples)
    environment["final_databases"] = environment_databases(environment)
    store(directory / "runtime-environment.json", environment)
    steps = [row for row in metrics(directory / "metrics.jsonl") if row["kind"] == "step"]
    report = {"label": args.label, "returncode": code, "steps": len(steps), "wall_seconds": time.monotonic() - started,
              "tokens_per_second": sum(row["tokens"] for row in steps) / sum(row["seconds"] for row in steps) if steps else None,
              "gpu": gpu_statistics(directory / "gpu.csv"), "safety": safety,
              "cpu_threads": cpu_threads,
              "peak_cuda_bytes": max((row.get("gpu", {}).get("cuda_pool_peak_bytes", 0) or 0 for row in steps), default=0),
              "step_metrics": [dict({key: row.get(key) for key in ("step", "tokens", "slots", "logical_batch_identity", "seconds", "physical_microbatches", "component_profile", "optimizer_and_pending_backward_seconds", "minimum_available_bytes")},
                                   minimum_available_during_step_bytes=sampled_step_minimum(row, host_sampler.memory_samples)) for row in steps],
              "eligible": code == 0 and len(steps) == args.steps, "options": options,
              "runtime_config": runtime_config, "runtime_environment": environment}
    report["memory_policy"] = {"cuda_cap_bytes": 80_000_000_000, "allocator_reserve_bytes": RESERVE_BYTES,
                               "hard_exit_bytes": 27_000_000_000, "checkpoint_stop_bytes": 30_000_000_000,
                               "trial_stop_and_selection_minimum_bytes": STOP_BYTES, "selection_cuda_peak_maximum_bytes": 72_000_000_000,
                               "scope_memory_high": "74G", "scope_memory_max": "80G", "timeout_seconds": args.timeout}
    report["evaluations"] = [row for row in metrics(directory / "metrics.jsonl") if row["kind"] == "eval"]
    report["best"] = load(directory / "best/resume.json") if (directory / "best/resume.json").exists() else None
    if args.native_validation:
        selection = native_best_selection(report["evaluations"][0], None, report["best"]) if len(report["evaluations"]) == 1 else {"correct": False}
        report["native_best_selection"] = selection
        report["eligible"] = (report["eligible"] and selection["correct"] and len(report["evaluations"]) == 1
            and report["evaluations"][0]["metrics"]["documents"] == 216)
    store(directory / "report.json", report)
    print(json.dumps(report), flush=True)
    if args.nsys and (directory / "trace.nsys-rep").exists():
        subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "--output", str(directory / "trace.sqlite"), str(directory / "trace.nsys-rep")], check=True)
    for name in ("latest", "best"):
        if (directory / name).exists():
            shutil.rmtree(directory / name)
    return code


def analyze(run, label):
    directory = artifact_directory(run, label)
    steps = [row for row in metrics(directory / "metrics.jsonl") if row["kind"] == "step"]
    spans = []
    for line in (directory / "service.log").read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("kind") == "component_profile":
            spans.append(row)
    if spans:
        result = []
        for step in steps:
            seconds = collections.defaultdict(float)
            counts = collections.Counter()
            for span in spans:
                if step["unix_time"] - step["seconds"] <= span["unix_start"] + span["seconds"] <= step["unix_time"] + 0.001:
                    seconds[span["name"]] += span["seconds"]
                    counts[span["name"]] += 1
            result.append({"step": step["step"], "slots": step["slots"], "seconds": step["seconds"],
                           "components": dict(seconds), "counts": dict(counts)})
        store(directory / "components-summary.json", result)
        print(json.dumps(result), flush=True)
    if not (directory / "trace.sqlite").exists():
        return
    with sqlite3.connect(directory / "trace.sqlite") as connection:
        epoch = connection.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0] / 1e9
        result = []
        for step in steps:
            end = int((step["unix_time"] - epoch) * 1e9)
            start = end - int(step["seconds"] * 1e9)
            kernels = connection.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start between ? and ? order by start", (start, end)).fetchall()
            busy, previous = 0, start
            for a, b in kernels:
                busy += max(0, b - max(a, previous))
                previous = max(previous, b)
            api = connection.execute("select s.value,count(*),sum(a.end-a.start)/1e9 from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds s on s.id=a.nameId where start between ? and ? group by nameId order by 3 desc limit 8", (start, end)).fetchall()
            result.append({"step": step["step"], "slots": step["slots"], "seconds": step["seconds"],
                           "launches": len(kernels), "gpu_kernel_busy_seconds": busy / 1e9,
                           "gpu_kernel_busy_share": busy / 1e9 / step["seconds"], "cuda_api": api})
        store(directory / "trace-summary.json", result)
        print(json.dumps(result), flush=True)


def validation_cases():
    return [
        ("deferred-optimizer-refusal", ["--lib", "train::production_recovery::regressions::backward::deferred_optimizer_refusal_stops_without_document_recovery"]),
        ("constraints-oracles", ["-p", "dre-relations", "--test", "constraints"]),
        ("relations-lib", ["-p", "dre-relations", "--lib"]),
        ("graph-attention-f64", ["-p", "dre-relations", "--lib", "graph_attention_tests::graph_csr_forward_backward_f64"]),
        ("extraction-guidance", ["--test", "guidance"]),
        ("extraction-guidance-gpu", ["--test", "guidance"]),
        ("production-replay", ["--lib", "production_loop::review_regressions"]),
        ("production-replay-gpu", ["--lib", "production_loop::review_regressions"]),
        ("energy-f64-adjoints", ["-p", "dre-relations", "--test", "energy_guidance"]),
        ("source-pointer-exp004", ["-p", "dre-relations", "--test", "span_pointer", "exp004"]),
        ("gradient-norm-f64", ["--lib", "training_loop::gradient_norm_tests"]),
        ("production-data", ["--test", "production_data"]),
        ("allocation-recovery", ["--lib", "production_recovery"]),
        ("launcher-shutdown", ["--bin", "prod_train", "supervisor_"]),
        ("production-config", ["--lib", "config::"]),
        ("deferred-backward-refusal", ["--lib", "train::production_recovery::regressions::backward::deferred_backward_refusal_is_attributed_before_leaving_microbatch"]),
        ("native-best-policy", []),
    ]


def gates(run, label, validation_only=False):
    require_stopped()
    directory = artifact_directory(run, label)
    directory.mkdir(parents=True, exist_ok=False)
    store(directory / "runtime-config.json", (ROOT / "cubecl.toml").read_text())
    cases = [
        ("relation-f64-equivalence", ["-p", "dre-relations", "--test", "relations"]),
        ("source-pointer-exp004", ["-p", "dre-relations", "--test", "span_pointer", "exp004"]),
        ("energy-f64-adjoints", ["-p", "dre-relations", "--test", "energy_guidance"]),
        ("scheduler-segmented-energy", ["-p", "dre-relations", "--lib"]),
        ("graph-attention-f64", ["-p", "dre-relations", "--lib", "graph_attention_tests::graph_csr_forward_backward_f64"]),
        ("production-replay", ["--lib", "production_loop::review_regressions"]),
        ("production-replay-gpu", ["--lib", "production_loop::review_regressions"]),
        ("source-immutability-cpu", ["--test", "source_immutability"]),
        ("source-immutability", ["--test", "source_immutability"]),
        ("optimizer-resume", ["--test", "production_checkpoint"]),
        ("optimizer-resume-gpu", ["--test", "production_checkpoint", "production_optimizer_and_atomic_bundles_resume_exactly_cuda"]),
        ("production-data", ["--test", "production_data"]),
        ("production-memory-guard", ["--lib", "production_memory::tests"]),
        ("allocation-recovery", ["--lib", "production_recovery::tests"]),
        ("cuda-allocation-budget", ["--manifest-path", "vendor/cubecl-cuda/Cargo.toml", "--lib", "compute::storage::"]),
    ]
    if validation_only:
        cases = validation_cases()
    reports = []
    for name, arguments in cases:
        command = ["cargo", "test", "--release"]
        if name != "cuda-allocation-budget":
            command += ["--features", "cuda"]
        command += [*arguments, "--", "--nocapture", "--test-threads=1"]
        if name == "cuda-allocation-budget":
            command = ["env", f"CARGO_TARGET_DIR={ROOT / 'target'}", *command, "--skip", "zero_size_allocations"]
        if name in {"relation-f64-equivalence", "energy-f64-adjoints", "graph-attention-f64",
                    "production-replay-gpu", "source-immutability", "optimizer-resume-gpu",
                    "extraction-guidance-gpu", "deferred-backward-refusal", "deferred-optimizer-refusal"}:
            command = ["env", "DRE_TEST_GPU=1", *command, "--ignored"]
        if name in {"deferred-backward-refusal", "deferred-optimizer-refusal"}:
            command += ["--exact"]
        if name == "native-best-policy":
            command = ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_phase2_perf.py"]
        with (directory / f"{name}.log").open("wb") as log:
            code, safety = run_guarded(command, log, f"dre-perf-gate-{name}-{int(time.time())}.scope")
        reports.append({"test": name, "returncode": code, "safety": safety})
        store(directory / "report.json", reports)
        print(json.dumps(reports[-1]), flush=True)
        if code:
            return code
    return 0


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--run", type=Path, required=True,
                        help="new named run; artifacts go under RUN/phase2-perf/LABEL")
    parser.add_argument("--options", type=Path, help="base experiment options (required for a trial)")
    parser.add_argument("--source-checkpoint", type=Path,
                        help="separate read-only import checkpoint (required for a trial)")
    parser.add_argument("--remaining-tokens", type=int, default=42793971)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--slots", type=int, default=8192)
    parser.add_argument("--row-slots", type=int, default=2048)
    parser.add_argument("--padded-tokens", type=int, default=16384)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--budget-diagnostics", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--gates", action="store_true")
    parser.add_argument("--validation-gates", action="store_true")
    parser.add_argument("--native-validation", action="store_true")
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    try:
        artifact_directory(args.run, args.label)
        if args.analyze:
            analyze(args.run, args.label)
            return
        if args.validation_gates or args.gates:
            raise SystemExit(gates(args.run, args.label, validation_only=args.validation_gates))
        if args.options is None or args.source_checkpoint is None:
            parser.error("trials require --options and --source-checkpoint")
        if min(args.steps, args.remaining_tokens, args.tokens, args.slots,
               args.row_slots, args.padded_tokens, args.chunk, args.timeout) <= 0:
            parser.error("trial sizes, token budget and timeout must be positive")
        artifact_directory(args.run, args.label, args.source_checkpoint)
    except ValueError as error:
        parser.error(str(error))
    raise SystemExit(trial(args))


if __name__ == "__main__":
    main()
