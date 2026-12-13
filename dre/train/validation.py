"""Frozen training validation cohorts and their independent wall-clock cadence."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from dre.data.record import value_json
from dre.extract.ontology import Ontology
from dre.head.rules import refinement_call_limit
from dre.extract.run import cohort_sha256, load_cohort, trusted_scoring_facts

# H169 took the first three report rows of H107's already ranked, token-checked decision set.
# Take longer prefixes of that same frozen selection, not a new draw from the validation split.
VALIDATION_ROSTER = (Path(__file__).resolve().parents[2] / "experiments/results/H107-decision-set/decision-set.json")
COHORT_SIZES = {"quick": 3, "full": 15}
# Wait this many times the cohort's measured cost after it finishes: validation then takes 1/(1+n) of wall time,
# about 4% for the quick trend check and about 9% for the full cohort (owner, 2026-12-11).
WAIT_PER_COST = {"quick": 25, "full": 10}


def validation_cohorts():
    data = VALIDATION_ROSTER.read_bytes()
    roster = json.loads(data)
    records = roster.pop("records")
    if len(records) < COHORT_SIZES["full"]:
        raise ValueError("the frozen validation roster has fewer documents than the full cohort")
    roster_sha256 = hashlib.sha256(data).hexdigest()
    return {name: dict(roster, records=records[:size], roster_sha256=roster_sha256)
            for name, size in COHORT_SIZES.items()}


def validation_identity(cohorts, config, trusted):
    """Pin ordered records and which of them have complete judgements before drawing any updates."""
    full = cohorts["full"]
    records, _, report = load_cohort(value_json(full).encode("utf-8"))
    complete = []
    if trusted is not None:
        ontology = Ontology(config)
        for index, (record, entry) in enumerate(zip(records, report["records"], strict=True)):
            facts = trusted_scoring_facts(record, trusted, ontology)
            if facts is not None:
                complete.append((index, [entry["record_sha256"], len(facts)]))
    return dict(
        roster_sha256=full["roster_sha256"],
        trusted_inventory_sha256=None if trusted is None else trusted.sha256,
        cohorts={
            name: dict(cohort_sha256=cohort_sha256(report["records"][:size]), documents=size,
                       trusted_records=sorted(row for index, row in complete if index < size))
            for name, size in COHORT_SIZES.items()
        },
    )


def check_validation_resume(state, identity):
    if "validation_identity" in state and state["validation_identity"] != identity:
        raise ValueError("validation identity differs from the checkpoint (roster or scoring coverage changed)")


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
        for field in ("reference_targets", "labelled_facts", "rematched_assigned", "fixed_missing_targets", "rematched_missing_targets",
                      "fixed_zero_probability_targets", "rematched_zero_probability_targets", "gold_likelihood_unavailable_documents"):
            summary[side][field] = counts[field]
        for field in ("judged_emitted_facts", "unjudged_emitted_facts", "paired_fixed_targets", "paired_rematched_targets"):
            summary[side][field] = row[field]
        for metric in metrics:
            summary[side][metric] = row[metric]
            summary[side][metric + "_ci95"] = row[metric + "_ci95"]
    summary["documents_left_out"] = pair["documents_left_out"]
    summary["differences"] = {metric: pair["differences"][metric] for metric in metrics}
    return summary


def refinement_metrics(documents):
    """Count complete validation trajectories, including the terminal readout."""
    trajectories = [t for doc in documents for t in doc["diffusion"]["trajectories"]]
    calls = [t["calls"] for t in trajectories]
    exits = {}
    for trajectory in trajectories:
        reason = trajectory["exit"]
        exits[reason] = exits.get(reason, 0) + 1
    return dict(trajectories=len(calls), calls=sum(calls),
                mean_calls_per_trajectory=sum(calls) / len(calls) if calls else None,
                max_calls=max(calls, default=None), exits=exits,
                capacity_reached=sum(t["capacity_reached"] for t in trajectories),
                calls_per_document=[dict(id=doc["id"], calls=[t["calls"] for t in doc["diffusion"]["trajectories"]])
                                    for doc in documents])


def validate(args, options, checkpoint, step, cohort, manifest, identity, stopped):
    call_limit = refinement_call_limit(options["max_calls"])
    started = time.monotonic()
    expected = identity["cohorts"][cohort]
    row = dict(step=step, cohort=cohort, cohort_sha256=expected["cohort_sha256"], cohort_documents=expected["documents"],
               roster_sha256=identity["roster_sha256"], trusted_inventory_sha256=identity["trusted_inventory_sha256"],
               validation_series=hashlib.sha256(value_json(identity).encode("utf-8")).hexdigest(),
               trusted_scoring_documents=None, scoring_coverage=None)
    try:
        with tempfile.TemporaryDirectory(dir=args.output) as directory:
            report = Path(directory) / "report.json"
            frozen = Path(directory) / "cohort.json"
            frozen.write_text(json.dumps(manifest), encoding="utf-8")
            command = [sys.executable, "-m", "dre.extract.run", "--checkpoint", checkpoint, "--tokenizer", args.tokenizer,
                       "--output", report, "--cohort", frozen, "--modes", "proposed", "--gold-likelihood", "on",
                       "--device", args.device, "--memory-fraction", str(args.memory_fraction),
                       "--max-slots", str(options["max_slots"]), "--max-calls", str(call_limit)]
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
            proposed = found["modes"]["proposed_entities"]
            diffusion = proposed["overall"]["diffusion"]
            complete = sorted(row for source in diffusion["trusted_intersection"].values()
                              for row in source["record_hashes_and_counts"])
            if (found["cohort"]["sha256"] != expected["cohort_sha256"]
                    or found["trusted_inventory_sha256"] != identity["trusted_inventory_sha256"]
                    or proposed["documents_evaluated"] != expected["documents"]
                    or complete != expected["trusted_records"]):
                raise ValueError("validation evaluator scored a different cohort or trusted coverage")
            row.update(paired_first_last=paired_quality(diffusion["paired_first_last"], "first"),
                       refinement=dict(refinement_metrics(proposed["documents"]), call_limit=call_limit),
                       paired_settled_terminal=paired_quality(diffusion["paired_settled_terminal"], "settled"),
                       trusted_scoring_documents=len(complete),
                       scoring_coverage=proposed["recall_and_exhaustive_precision"],
                       evaluator_sha256=found["evaluator_sha256"], memory=found["memory"])
    except subprocess.CalledProcessError as error:
        row.update(error=error.stderr or str(error), returncode=error.returncode)
    except (OSError, KeyError, TypeError, ValueError) as error:
        row["error"] = str(error)
    row["seconds"] = time.monotonic() - started
    return row
