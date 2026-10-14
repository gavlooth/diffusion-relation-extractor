#!/usr/bin/env python3
"""Install/control the Spark user service and inspect the last production metrics."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

SERVICE = "dre-prod-training.service"
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "prod"


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], check=True, text=True)


def last_metrics():
    path = RUN / "metrics.jsonl"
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


def probe(label):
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
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "shared_service_health.jsonl").open("a") as output:
        for row in results:
            output.write(json.dumps(row) + "\n")


def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def install(config):
    config = config.resolve(strict=True)
    binary = ROOT / "target" / "release" / "prod_train"
    if not binary.is_file():
        raise SystemExit(f"Build {binary} before installing the service")
    unit = Path.home() / ".config" / "systemd" / "user" / SERVICE
    unit.parent.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    unit.write_text(f"""[Unit]
Description=Production source-anchored relation extractor training
After=default.target
StartLimitIntervalSec=600
StartLimitBurst=3

[Service]
Type=simple
WorkingDirectory={str(ROOT).replace("%", "%%")}
ExecStart={quote(binary)} --config {quote(config)}
Restart=on-failure
RestartSec=30
Nice=10
CPUWeight=20
IOWeight=20
MemoryHigh=65G
MemoryMax=70G
MemorySwapMax=0
Environment=RUST_BACKTRACE=1
Environment=DRE_CUDA_MEMORY_LIMIT_BYTES=70000000000
Environment=DRE_CUDA_MEMORY_RESERVE_BYTES=30000000000
Environment={quote("CUBECL_ENVIRONMENT=" + os.environ.get("CUBECL_ENVIRONMENT", "dre-prod"))}
StandardOutput=append:{RUN}/service.log
StandardError=append:{RUN}/service.log
TimeoutStopSec=900
KillSignal=SIGTERM

[Install]
WantedBy=default.target
""")
    systemctl("daemon-reload")
    systemctl("enable", SERVICE)
    print(f"Installed {SERVICE}; start with: python3 scripts/prod_service.py start")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "start", "stop", "status", "probe", "watch"))
    parser.add_argument("--config", type=Path, default=RUN / "options.json")
    parser.add_argument("--label", default="manual")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--no-probes", action="store_true", help="Do not query services the user has disabled")
    args = parser.parse_args()
    if args.action == "install":
        install(args.config)
    elif args.action == "start":
        busy = subprocess.run(["pgrep", "-af", "target/release"], capture_output=True, text=True)
        if busy.returncode == 0:
            raise SystemExit(f"A GPU executable is already running; do not overlap:\n{busy.stdout}")
        if not args.no_probes:
            probe("before")
        systemctl("start", SERVICE)
        launched = datetime.datetime.now(datetime.timezone.utc)
        tuning_path = RUN / "tuning.json"
        if tuning_path.exists():
            tuning = json.loads(tuning_path.read_text())
            elapsed = 0
            resume_path = RUN / "latest/resume.json"
            if resume_path.exists():
                elapsed = json.loads(resume_path.read_text()).get("elapsed_seconds", 0)
            remaining = max(0, tuning["planned_seconds"] - elapsed)
            launch = {"service": SERVICE, "started_at": launched.isoformat(),
                      "estimated_end": (launched + datetime.timedelta(seconds=remaining)).isoformat(),
                      "remaining_measured_schedule_seconds": remaining}
            (RUN / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
            print(json.dumps(launch, indent=2))
    elif args.action == "stop":
        systemctl("stop", SERVICE)
    elif args.action == "status":
        subprocess.run(["systemctl", "--user", "show", SERVICE, "-p", "ActiveState", "-p", "SubState", "-p", "NRestarts", "-p", "MainPID"])
        last_metrics()
        if (RUN / "launch.json").exists():
            print((RUN / "launch.json").read_text(), end="")
    elif args.action == "probe":
        probe(args.label)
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
            last_metrics()
            if states[-1] not in ("active", "activating") or time.monotonic() >= end:
                break
            time.sleep(min(60, end - time.monotonic()))
        if not args.no_probes:
            probe("after-watch")
        metrics = []
        path = RUN / "metrics.jsonl"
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
        (RUN / "first_hour_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if states[-1] not in ("active", "activating") or max_restarts:
            raise SystemExit("Training stopped or restarted during observation; inspect service.log")


if __name__ == "__main__":
    main()
