"""Frozen training validation cohorts and their independent wall-clock cadence."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

# H169 took the first three report rows of H107's already ranked, token-checked decision set.
# Take longer prefixes of that same frozen selection, not a new draw from the validation split.
VALIDATION_ROSTER = (Path(__file__).resolve().parents[2] / "experiments/results/H107-decision-set/decision-set.json")
COHORT_SIZES = {"quick": 3, "full": 15}
# Wait this many times the cohort's measured cost after it finishes: validation then takes 1/(1+n) of wall time,
# about 4% for the quick trend check and about 9% for the full cohort (owner, 2026-12-11).
WAIT_PER_COST = {"quick": 25, "full": 10}


def validation_cohorts():
    roster = json.loads(VALIDATION_ROSTER.read_text(encoding="utf-8"))
    records = roster.pop("records")
    if len(records) < COHORT_SIZES["full"]:
        raise ValueError("the frozen validation roster has fewer documents than the full cohort")
    return {name: dict(roster, records=records[:size]) for name, size in COHORT_SIZES.items()}


class ValidationSchedule:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.next_run = {}

    def due(self, *, stopped):
        if stopped:
            return ()
        now = self.clock()
        return tuple(name for name in COHORT_SIZES if now >= self.next_run.get(name, now))

    def record(self, cohort, seconds):
        # Wait a fixed multiple of the measured cost after completion, separately for each cohort.
        self.next_run[cohort] = self.clock() + WAIT_PER_COST[cohort] * seconds


def paired_quality(pair, first):
    if pair is None:
        return None
    summary = {}
    metrics = ("f1", "fixed_target_gold_log_p", "rematched_gold_log_p")
    for side in (first, "terminal"):
        row = pair[side]
        counts = row["counts"]
        right, wrong, missed = counts["counts"]
        summary[side] = dict(right=right, wrong=wrong, missed=missed,
                             rematched_moved_targets=counts["rematched_moved_targets"])
        for metric in metrics:
            summary[side][metric] = row[metric]
            summary[side][metric + "_ci95"] = row[metric + "_ci95"]
    summary["documents_left_out"] = pair["documents_left_out"]
    summary["differences"] = {metric: pair["differences"][metric] for metric in metrics}
    return summary


def validate(args, options, checkpoint, step, cohort, manifest, stopped):
    started = time.monotonic()
    row = {"step": step, "cohort": cohort}
    try:
        with tempfile.TemporaryDirectory(dir=args.output) as directory:
            report = Path(directory) / "report.json"
            frozen = Path(directory) / "cohort.json"
            frozen.write_text(json.dumps(manifest), encoding="utf-8")
            command = [sys.executable, "-m", "dre.extract.run", "--checkpoint", checkpoint, "--tokenizer", args.tokenizer,
                       "--output", report, "--cohort", frozen, "--modes", "proposed", "--gold-likelihood", "on",
                       "--device", args.device, "--memory-fraction", str(args.memory_fraction),
                       "--max-slots", str(options["max_slots"]), "--max-calls", str(options["max_calls"])]
            if options.get("trusted_inventory"):
                command.extend(("--trusted-inventory", options["trusted_inventory"],
                                "--trusted-inventory-sha256", options["trusted_inventory_sha256"]))
            if stopped():
                return None
            with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as process:
                while not stopped():
                    try:
                        _, stderr = process.communicate(timeout=1)
                    except subprocess.TimeoutExpired:
                        continue
                    break
                else:
                    process.kill()
                    return None
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
            found = json.loads(report.read_text())
            diffusion = found["modes"]["proposed_entities"]["overall"]["diffusion"]
            row.update(paired_first_last=paired_quality(diffusion["paired_first_last"], "first"),
                       paired_settled_terminal=paired_quality(diffusion["paired_settled_terminal"], "settled"),
                       cohort_sha256=found["cohort"]["sha256"], memory=found["memory"])
    except subprocess.CalledProcessError as error:
        row.update(error=error.stderr or str(error), returncode=error.returncode)
    except (OSError, KeyError, TypeError, ValueError) as error:
        row["error"] = str(error)
    row["seconds"] = time.monotonic() - started
    return row
