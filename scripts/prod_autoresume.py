#!/usr/bin/env python3
"""Watchdog that keeps production training running after it dies.

Runs every two minutes from a systemd user timer (`install` starts it for the current boot only). Each check:

* Does nothing while the training unit is active, inactive (a deliberate stop) or while
  `runs/prod/AUTORESUME_PAUSED` exists.
* Kills a trainer whose post-failure gradient diagnostics are still running 3 minutes after it exhausted its
  non-finite-gradient retry. The failing parameters, pre-step checkpoint and exact plans are written before those
  diagnostics start; the per-component re-runs themselves have always been finite and have hung on
  out-of-memory re-splits.
* When the unit has failed and the latest checkpoint holds a pending non-finite objective or gradient record
  (exit 78), starts a new run from a read-only copy of that checkpoint with the record moved into
  `autoresume-provenance.json`. The failed batch is retried once in the fresh process. If the same
  batch fails again, another run excludes it without changing the token endpoint. An already excluded
  hash failing again pauses instead of creating an exclusion loop.
* When the unit has failed without a pending record (systemd stopped restarting it), resets and
  restarts the same run from its own latest checkpoint.

At most eight new runs or restarts per 24 hours. Every decision is appended to `runs/prod/autoresume.jsonl`.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from prod_service import quote, repository_root

ROOT = repository_root(__file__)
RUNS = ROOT / "runs" / "prod"
UNIT = "dre-prod-training.service"
LOG = RUNS / "autoresume.jsonl"
PAUSE = RUNS / "AUTORESUME_PAUSED"
PROVENANCE = "autoresume-provenance.json"
HUNG_DIAGNOSTICS_SECONDS = 3 * 60
MAX_NEW_RUNS_PER_DAY = 8


def log(**record):
    record["unix_time"] = time.time()
    with LOG.open("a") as out:
        out.write(json.dumps(record) + "\n")


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def unit_state():
    output = systemctl("show", UNIT, "-p", "ActiveState", "-p", "ExecMainStatus", "-p", "FragmentPath",
                       "-p", "ExecMainStartTimestampMonotonic").stdout
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def unit_setting(fragment, name):
    text = Path(fragment).read_text()
    if name == "config":
        return Path(re.search(r'--config "([^"]+)"', text).group(1))
    match = re.search(rf'Environment="?{name}=([^"\n]+)"?', text)
    return match.group(1) if match else None


def records(run):
    path = run / "metrics.jsonl"
    if not path.exists():
        return []
    with path.open() as lines:
        return [json.loads(line) for line in lines if line.strip()]


def retried_hashes(run):
    """Batch hashes that earlier automatic resumes in this run's lineage already retried."""
    hashes = set()
    while run is not None:
        provenance = run / PROVENANCE
        if not provenance.exists():
            break
        data = json.loads(provenance.read_text())
        hashes.add(data["pending_record_removed"]["batch_hash"])
        run = Path(data["previous_run"])
    return hashes


def actions_last_day(*actions):
    if not LOG.exists():
        return 0
    cutoff = time.time() - 86400
    with LOG.open() as lines:
        return sum(1 for line in lines if (r := json.loads(line))["action"] in actions and r["unix_time"] > cutoff)


def service(command, config, environment):
    env = dict(os.environ, DRE_VALIDATION_DOCUMENT_WORKERS="1", CUBECL_ENVIRONMENT=environment)
    arguments = [sys.executable, str(Path(__file__).resolve().with_name("prod_service.py")), command,
                 "--repo-root", str(ROOT), "--config", str(config)]
    if command == "start":
        arguments.append("--no-probes")
    result = subprocess.run(arguments, capture_output=True, text=True, env=env, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"prod_service.py {command} failed: {result.stderr[-2000:]}")


def next_run_name(run):
    match = re.fullmatch(r"(.*)-r(\d+)", run.name)
    base, number = (match.group(1), int(match.group(2))) if match else (run.name, 0)
    return RUNS / f"{base}-r{number + 1}"


def new_run(run, config, environment, pending, exclusion=None):
    target = next_run_name(run)
    if target.exists():
        raise RuntimeError(f"{target} already exists")
    options = json.loads(config.read_text())
    # The token endpoint is fixed: the previous start checkpoint's consumed tokens plus its remaining budget.
    start = options["experiment_start"]
    endpoint = json.loads((Path(start["checkpoint"]) / "resume.json").read_text())["consumed_tokens"] + start["remaining_tokens"]
    (target / "executables").mkdir(parents=True)
    shutil.copy2(run / "executables" / "prod_train", target / "executables" / "prod_train")
    source = target / "source" / "latest"
    shutil.copytree(run / "latest", source, symlinks=True)
    resume = json.loads((source / "resume.json").read_text())
    resume["nonfinite_gradient_batch"] = None
    if exclusion is not None:
        resume.setdefault("excluded_nonfinite_batches", []).append(exclusion)
    (source / "resume.json").write_text(json.dumps(resume, indent=1))
    manifest = json.loads((source / "manifest.json").read_text())
    for member in manifest["files"]:
        if member["file"] == "resume.json":
            member["sha256"] = hashlib.sha256((source / "resume.json").read_bytes()).hexdigest()
    (source / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for path in [target / "executables" / "prod_train", *source.rglob("*")]:
        path.chmod(path.stat().st_mode & ~0o222)
    options["output"] = str(target)
    options["trial"] = False
    options["experiment_start"] = {
        "checkpoint": str(source), "remaining_tokens": endpoint - resume["consumed_tokens"], "trial_steps": None,
        "reason": f"Automatic resume after exit 78 at step {pending['step']} (batch {pending['batch_hash'][:12]}): "
                  "pending non-finite record moved to autoresume-provenance.json; "
                  + ("batch excluded after a fresh-process retry." if exclusion is not None else "batch retried once."),
    }
    new_config = target / "options.json"
    new_config.write_text(json.dumps(options, indent=1))
    provenance = {"previous_run": str(run), "pending_record_removed": pending, "endpoint_tokens": endpoint}
    if exclusion is not None:
        provenance["excluded_nonfinite_batch"] = exclusion
    (target / PROVENANCE).write_text(json.dumps(provenance, indent=1))
    service("install", new_config, environment)
    service("start", new_config, environment)
    return target, new_config


def check():
    if PAUSE.exists():
        return
    state = unit_state()
    config = unit_setting(state["FragmentPath"], "config")
    environment = unit_setting(state["FragmentPath"], "CUBECL_ENVIRONMENT")
    run = config.parent
    if state["ActiveState"] == "active":
        events = records(run)
        exhausted = [r for r in events if r.get("kind") == "nonfinite_gradient_retry_exhausted"]
        if exhausted:
            last = exhausted[-1]
            later_step = any(r.get("kind") == "step" and r.get("unix_time", 0) > last["unix_time"] for r in events)
            now = time.time()
            started_micros = int(state.get("ExecMainStartTimestampMonotonic", "0"))
            started = now - time.monotonic() + started_micros / 1_000_000
            if (started_micros > 0 and last["unix_time"] > started and not later_step
                    and now - last["unix_time"] > HUNG_DIAGNOSTICS_SECONDS):
                systemctl("kill", "--signal=SIGKILL", UNIT)
                log(action="killed_hung_diagnostics", run=str(run), step=last.get("step"))
        return
    if state["ActiveState"] != "failed":
        return
    if actions_last_day("new_run", "new_run_excluding_batch", "restarted_same_run") >= MAX_NEW_RUNS_PER_DAY:
        PAUSE.write_text("more than eight automatic resumes or restarts in 24 hours\n")
        log(action="paused_rate_limit", run=str(run))
        return
    resume_path = run / "latest" / "resume.json"
    resume = json.loads(resume_path.read_text()) if resume_path.exists() else {}
    pending = resume.get("nonfinite_gradient_batch")
    if pending is None:
        systemctl("reset-failed", UNIT)
        service("start", config, environment)
        log(action="restarted_same_run", run=str(run), exit_status=state.get("ExecMainStatus"))
        return
    if pending["batch_hash"] in {batch["batch_hash"] for batch in resume.get("excluded_nonfinite_batches", [])}:
        PAUSE.write_text(f"already excluded batch {pending['batch_hash']} failed again\n")
        log(action="paused_excluded_batch", run=str(run), batch_hash=pending["batch_hash"], step=pending["step"])
        return
    exclusion = None
    if pending["batch_hash"] in retried_hashes(run):
        # Trainers built before batch exclusion refuse unknown resume fields, so only a binary that knows the
        # field may be given an exclusion; older ones keep the earlier behaviour and wait for a person.
        if b"excluded_nonfinite_batches" not in (run / "executables" / "prod_train").read_bytes():
            PAUSE.write_text(f"batch {pending['batch_hash']} failed again after a fresh-process retry and this "
                             "trainer cannot exclude batches\n")
            log(action="paused_repeated_batch", run=str(run), batch_hash=pending["batch_hash"], step=pending["step"])
            return
        quantity = "objective" if pending.get("quantity") == "objective" else "gradients"
        exclusion = {"step": pending["step"], "batch_hash": pending["batch_hash"],
                     "reason": f"non-finite {quantity} repeated after one fresh-process retry"}
    systemctl("reset-failed", UNIT)
    try:
        target, _ = new_run(run, config, environment, pending, exclusion)
    except Exception as error:
        # A partly created next run would make every later check fail on `target.exists()`; stop for a person.
        PAUSE.write_text(f"creating the resume run after step {pending['step']} failed: {error}\n")
        log(action="paused_resume_failed", run=str(run), step=pending["step"], error=str(error)[-2000:])
        raise
    log(action="new_run_excluding_batch" if exclusion is not None else "new_run",
        previous_run=str(run), run=str(target), step=pending["step"], batch_hash=pending["batch_hash"])


def install():
    """Write the units and start the timer for this boot only; it is never enabled at startup."""
    binaries = RUNS / "bin"
    binaries.mkdir(parents=True, exist_ok=True)
    manifest = {"repo_root": str(ROOT), "files": []}
    for name in ("prod_autoresume.py", "prod_service.py"):
        content = (ROOT / "scripts" / name).read_bytes()
        temporary = binaries / (name + ".tmp")
        temporary.unlink(missing_ok=True)
        temporary.write_bytes(content)
        temporary.chmod(0o444)
        temporary.replace(binaries / name)
        manifest["files"].append({"file": name, "sha256": hashlib.sha256(content).hexdigest()})
    temporary = binaries / "manifest.json.tmp"
    temporary.unlink(missing_ok=True)
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.chmod(0o444)
    temporary.replace(binaries / "manifest.json")
    units = Path.home() / ".config" / "systemd" / "user"
    units.mkdir(parents=True, exist_ok=True)
    (units / "dre-prod-autoresume.service").write_text(
        "[Unit]\nDescription=Resume production training after it dies\n\n"
        f"[Service]\nType=oneshot\nWorkingDirectory={str(ROOT).replace('%', '%%')}\n"
        f"ExecStart={quote(sys.executable)} {quote(binaries / 'prod_autoresume.py')} check --repo-root {quote(ROOT)}\n")
    (units / "dre-prod-autoresume.timer").write_text(
        "[Unit]\nDescription=Check production training every two minutes\n\n"
        "[Timer]\nOnActiveSec=2min\nOnUnitActiveSec=2min\n")
    systemctl("daemon-reload")
    systemctl("disable", "dre-prod-autoresume.timer")
    result = systemctl("start", "dre-prod-autoresume.timer")
    if result.returncode != 0:
        raise SystemExit(result.stderr)


def main():
    global ROOT, RUNS, LOG, PAUSE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "install"))
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.repo_root.resolve()
    RUNS = ROOT / "runs" / "prod"
    LOG = RUNS / "autoresume.jsonl"
    PAUSE = RUNS / "AUTORESUME_PAUSED"
    {"check": check, "install": install}[args.action]()


if __name__ == "__main__":
    main()
