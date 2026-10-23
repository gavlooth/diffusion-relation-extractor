#!/usr/bin/env python3
"""Install/control the Spark user service and inspect the last production metrics."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request


def repository_root(script):
    path = Path(script).resolve()
    if path.parent.parts[-3:] == ("runs", "prod", "bin"):
        return Path(json.loads((path.parent / "manifest.json").read_text())["repo_root"])
    return path.parents[1]


SERVICE = "dre-prod-training.service"
ROOT = repository_root(__file__)
VALIDATION_WORKERS_ENV = "DRE_VALIDATION_DOCUMENT_WORKERS"


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], check=True, text=True)


def last_metrics(run):
    path = run / "metrics.jsonl"
    if not path.exists():
        print("No production metrics yet")
        return
    # Read backwards in fixed chunks; metrics can grow over a multi-day run.
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        position = stream.tell()
        data = b""
        while position and data.count(b"\n") < 12:
            count = min(16384, position)
            position -= count
            stream.seek(position)
            data = stream.read(count) + data
    rows = []
    for line in data.splitlines():
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            pass
    for kind in ("step", "eval", "diagnostics", "checkpoint", "complete"):
        row = next((row for row in reversed(rows) if row.get("kind") == kind), None)
        if row:
            print(json.dumps(row, ensure_ascii=False, indent=2))


def probe(label, run):
    results = []
    for name, port in (("classifier", 8899), ("gliner", 8792)):
        url = f"http://127.0.0.1:{port}/health"
        started = time.monotonic()
        row = {"service": name, "url": url, "label": label, "unix_time": time.time()}
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                row["status"] = response.status
                row["body"] = response.read(4096).decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError) as error:
            row["error"] = str(error)
        row["seconds"] = time.monotonic() - started
        results.append(row)
        print(json.dumps(row))
    run.mkdir(parents=True, exist_ok=True)
    with (run / "shared_service_health.jsonl").open("a") as output:
        for row in results:
            output.write(json.dumps(row) + "\n")


def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def selected_run(config):
    try:
        config = config.resolve(strict=True)
        options = json.loads(config.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read training config {config}: {error}") from error
    if not isinstance(options, dict):
        raise SystemExit(f"Training config {config} must be a JSON object")
    output = options.get("output", "runs/prod")
    if not isinstance(output, str) or not output:
        raise SystemExit(f"Training config {config} needs a nonempty output path")
    run = Path(output)
    return config, (run if run.is_absolute() else ROOT / run).resolve()


def parse_validation_document_workers(raw):
    try:
        raw.encode("utf-8")
    except UnicodeEncodeError as error:
        raise SystemExit(f"{VALIDATION_WORKERS_ENV} must be UTF-8") from error
    digits = raw[1:] if raw.startswith("+") else raw
    message = f"{VALIDATION_WORKERS_ENV} must be a positive integer"
    if not raw.isascii() or not digits.isdecimal():
        raise SystemExit(message)
    try:
        workers = int(raw)
    except ValueError as error:
        raise SystemExit(message) from error
    if not 0 < workers <= 2 * sys.maxsize + 1:
        raise SystemExit(message)
    return workers


def configure_validation_workers(workers):
    unit = Path.home() / ".config" / "systemd" / "user" / SERVICE
    try:
        current = unit.read_text()
    except OSError as error:
        raise SystemExit(f"Install {SERVICE} before starting it: {error}") from error
    lines = current.splitlines(keepends=True)
    if lines.count("[Service]\n") != 1:
        raise SystemExit(f"Installed unit {unit} needs one [Service] section")
    prefix = f"Environment={VALIDATION_WORKERS_ENV}="
    if workers is None:
        installed = [line[len(prefix):].removesuffix("\n") for line in lines if line.startswith(prefix)]
        if len(installed) > 1:
            raise SystemExit(f"Installed unit {unit} has multiple {VALIDATION_WORKERS_ENV} settings")
        workers = parse_validation_document_workers(installed[0] if installed else "4")
    setting = f"{prefix}{workers}\n"
    updated = []
    found = False
    for line in lines:
        if line.startswith(prefix):
            if not found:
                updated.append(setting)
            found = True
        else:
            updated.append(line)
    if not found:
        updated.insert(updated.index("[Service]\n") + 1, setting)
    text = "".join(updated)
    if text != current:
        unit.write_text(text)
        systemctl("daemon-reload")
    return workers


def install(config, run):
    environment = os.environ.get("CUBECL_ENVIRONMENT")
    if not environment or not environment.strip() or any(character in environment for character in "\n\r\0"):
        raise SystemExit("Set an explicit fresh CUBECL_ENVIRONMENT before installing the service")
    workers = parse_validation_document_workers(os.environ.get(VALIDATION_WORKERS_ENV, "4"))
    # Production runs only from the run's own copied executable; a working-tree build must never become production.
    binary = run / "executables" / "prod_train"
    if not binary.is_file():
        raise SystemExit(f"Copy the trainer to {binary} before installing the service")
    unit = Path.home() / ".config" / "systemd" / "user" / SERVICE
    unit.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    service_log = str(run / "service.log").replace("%", "%%")
    unit.write_text(f"""[Unit]
Description=Production source-anchored relation extractor training
After=default.target
StartLimitIntervalSec=600
StartLimitBurst=3

[Service]
Type=simple
Environment={VALIDATION_WORKERS_ENV}={workers}
WorkingDirectory={str(ROOT).replace("%", "%%")}
ExecStart={quote(binary)} --config {quote(config)}
Restart=on-failure
RestartSec=30
RestartPreventExitStatus=78
Nice=10
CPUWeight=20
IOWeight=20
MemoryHigh=74G
MemoryMax=80G
MemorySwapMax=0
Environment=RUST_BACKTRACE=1
Environment=CARGO_BUILD_JOBS=12
Environment=BURN_DEVICE=cuda
Environment=DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
Environment=DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
Environment={quote("CUBECL_ENVIRONMENT=" + environment)}
Environment={quote("CUBECL_PTX_FAILURE_DIR=" + str(run / "ptx-failures"))}
StandardOutput=append:{service_log}
StandardError=append:{service_log}
TimeoutStopSec=1800
KillMode=mixed
KillSignal=SIGTERM

[Install]
WantedBy=default.target
""")
    systemctl("daemon-reload")
    systemctl("enable", SERVICE)
    print(f"Installed {SERVICE} with --config {config}; use the same --config for start, status and watch")


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "start", "stop", "status", "probe", "watch"))
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--label", default="manual")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--no-probes", action="store_true", help="Do not query services the user has disabled")
    args = parser.parse_args()
    ROOT = args.repo_root.resolve()
    if args.config is None:
        args.config = ROOT / "runs" / "prod" / "options.json"
    if args.action == "stop":
        systemctl("stop", SERVICE)
        return
    config, run = selected_run(args.config)
    if args.action == "install":
        install(config, run)
    elif args.action == "start":
        raw_workers = os.environ.get(VALIDATION_WORKERS_ENV)
        workers = parse_validation_document_workers(raw_workers) if raw_workers is not None else None
        busy = subprocess.run(["pgrep", "-af", "target/release|/executables/prod_train([[:space:]]|$)"], capture_output=True, text=True)
        if busy.returncode == 0:
            raise SystemExit(f"A GPU executable is already running; do not overlap:\n{busy.stdout}")
        workers = configure_validation_workers(workers)
        if not args.no_probes:
            probe("before", run)
        systemctl("start", SERVICE)
        launched = datetime.datetime.now(datetime.timezone.utc)
        launch = {"service": SERVICE, "config": str(config), "output": str(run), "started_at": launched.isoformat(),
                  "validation_document_workers": workers}
        tuning_path = run / "tuning.json"
        if tuning_path.exists():
            tuning = json.loads(tuning_path.read_text())
            elapsed = 0
            resume_path = run / "latest/resume.json"
            if resume_path.exists():
                elapsed = json.loads(resume_path.read_text()).get("elapsed_seconds", 0)
            remaining = max(0, tuning["planned_seconds"] - elapsed)
            launch.update(estimated_end=(launched + datetime.timedelta(seconds=remaining)).isoformat(),
                          remaining_measured_schedule_seconds=remaining)
        run.mkdir(parents=True, exist_ok=True)
        (run / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        print(json.dumps(launch, indent=2))
    elif args.action == "status":
        subprocess.run(["systemctl", "--user", "show", SERVICE, "-p", "ActiveState", "-p", "SubState", "-p", "NRestarts", "-p", "MainPID"])
        last_metrics(run)
        if (run / "launch.json").exists():
            print((run / "launch.json").read_text(), end="")
    elif args.action == "probe":
        if not args.no_probes:
            probe(args.label, run)
    else:
        started_at = time.time()
        end = time.monotonic() + args.minutes * 60
        max_restarts = 0
        states = []
        while True:
            status = subprocess.run(["systemctl", "--user", "show", SERVICE, "-p", "ActiveState", "-p", "NRestarts"], capture_output=True, text=True, check=True)
            print(status.stdout, end="", flush=True)
            fields = dict(line.split("=", 1) for line in status.stdout.splitlines() if "=" in line)
            max_restarts = max(max_restarts, int(fields.get("NRestarts", "0")))
            states.append(fields.get("ActiveState"))
            last_metrics(run)
            if states[-1] not in ("active", "activating") or time.monotonic() >= end:
                break
            time.sleep(min(60, end - time.monotonic()))
        if not args.no_probes:
            probe("after-watch", run)
        metrics = []
        path = run / "metrics.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                    if row.get("unix_time", 0) >= started_at:
                        metrics.append(row)
                except ValueError:
                    pass
        steps = [r for r in metrics if r.get("kind") == "step"]
        evaluations = [r for r in metrics if r.get("kind") == "eval"]
        checkpoints = [r for r in metrics if r.get("kind") == "checkpoint"]
        window = min(10, len(steps) // 2)
        first_loss = sum(r["loss"] for r in steps[:window]) / window if window else None
        last_loss = sum(r["loss"] for r in steps[-window:]) / window if window else None
        report = {
            "observed_seconds": time.time() - started_at, "optimizer_steps": len(steps),
            "first_window_mean_loss": first_loss, "last_window_mean_loss": last_loss,
            "loss_falling": last_loss < first_loss if window else None,
            "max_restarts": max_restarts, "active_states": sorted(set(states)),
            "evaluations": evaluations, "checkpoints": checkpoints,
            "checked_diagnostics": [r for r in metrics if r.get("kind") == "diagnostics"],
            "tokens_per_second": sum(r["tokens"] for r in steps) / sum(r["seconds"] for r in steps) if steps else None,
            "wall_tokens_per_second": sum(r["tokens"] for r in steps) / (time.time() - started_at),
            "cuda_pool_peak_bytes": max((r.get("gpu", {}).get("cuda_pool_peak_bytes", 0) or 0 for r in metrics), default=0),
            "minimum_available_bytes": min((r["minimum_available_bytes"] for r in metrics if "minimum_available_bytes" in r), default=None),
        }
        (run / "first_hour_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if states[-1] not in ("active", "activating") or max_restarts:
            raise SystemExit("Training stopped or restarted during observation; inspect service.log")


if __name__ == "__main__":
    main()
