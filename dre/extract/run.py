"""`python -m dre.extract.run`: extract the documents of a cohort file and write the evaluator's report.

The command of `rust/src/bin/eval_modes.rs` for a frozen cohort (`rust/src/eval/{modes,diffusion}.rs`),
with the same option names and the same report fields, so the tools under `experiments/tools/` read
its output. Every validation table has the first call and the last call side by side (D9 of
`docs/references/soft_diffusion.md`): `diffusion.steps` of each document, `paired_first_last` of each
total, and beside them the pair from the first call after which trajectory zero opened no more
slots (`settled_steps`, `paired_settled_terminal`).

    python -m dre.extract.run --bundle SNAPSHOT --weights WEIGHTS.safetensors --output REPORT.json \
        --split validation --documents 3 --cohort COHORT.json --trusted-inventory FACTS.json \
        --trusted-inventory-sha256 HASH --modes proposed --max-slots 256 --max-calls 9 \
        --max-padded-tokens 8192 --threads 1 --gold-likelihood on

The report and its `*.proposed-tuples.json` sidecar keep these names. Both are written completely
under hidden temporary names; the report of an unfinished earlier pair is removed, then the sidecar
and last the report are renamed in. A report and sidecar that both parse and record the same model,
evaluator, overlays and cohort are a fully published pair and are never overwritten. A run
interrupted while writing leaves at most an incomplete pair, which the next run with the same
`--output` replaces.

`--recorded-input DIR` reads a recorded run instead of running the model: `DIR/events.jsonl` (each
trajectory's draws per call) and `DIR/final-facts.json` (the answer). No model and no tokenizer are
loaded. The report then says under `recorded_replay` which numbers come from the recording.

Not ported: the built-in cohorts (54, 216, 1000 documents), the test split, relaxed span matching
and the per-call instrumentation of the Rust evaluator. `unavailable_fields` of the report lists
every field left empty and why.
"""

from __future__ import annotations

import argparse
import fcntl
from glob import escape
import hashlib
import json
import math
import os
import random
import resource
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from dre.data.record import parse_record, record_sha256, value_json
from dre.encoder.schedule import OperatorKind
from dre.extract.ontology import EntityFacts, Ontology
from dre.extract.readout import (COUNT_FIELDS, METRICS, Fact, Grouping, Readout, SolverLimits, add_step, drawn_facts,
                                 f1, gold_call, lost_facts, make_output, matched_volume, metric_sums, metrics,
                                 metrics_of_sums, new_step, output_tuples, paired_gold_sums, readout, recorded_output, reference_facts,
                                 score, step_report, step_summary)
from dre.head.rules import REFINEMENT_CALLS, refinement_call_limit

COHORT_FORMAT = "diffusion-step0-cohort-v1"
#: `COHORT_SEED` of `rust/src/eval/modes.rs`: an identifier the report carries, not a model quantity.
COHORT_SEED = 20261015
GOLD_NOT_MEASURED = "not measured: eval_modes --gold-likelihood off"
#: Rust `ExtractionExit`, weakest first: a document ends by the strongest reason among its trajectories.
EXITS = ("natural_stop", "scheduled", "call_cap", "capacity", "deadline")
#: Smallest number of resamples the Rust evaluator accepts.
LEAST_BOOTSTRAP_SAMPLES = 100
_GOLD_KEYS = {"labelled_log_p_sum", "labelled_facts", "gold_likelihood_unavailable_documents", "gold_call",
              "rematched_assigned", "rematched_log_p_sum", "rematched_moved_targets", "cost_matched_assigned",
              "gold_likelihood_targets", "fixed_missing_targets", "rematched_missing_targets", "fixed_zero_probability_targets",
              "rematched_zero_probability_targets", "paired_fixed_targets", "paired_rematched_targets",
              "cost_matched_log_p_sum", "reveal_targets", "reveal_probability_sum", "reveal_max_normalization_error",
              "wrong_soft_relation_inputs", "recovered_soft_relation_inputs", "fixed_hidden_relation_probe",
              "labelled_log_p_per_fact_ci95", "gold_likelihood"}
_GOLD_METRICS = ("fixed_target_gold_log_p", "rematched_gold_log_p", "fixed_assignment_coverage",
                 "rematched_assignment_coverage", "cost_matched_gold_log_p")
_SEMANTICS = {
    "scoring": "source-rated entity-pair label-set triples; unknown pairs NEVER negatives; duplicate triples deduplicated",
    "precision_limit": "Unjudged predictions on partial records are not negatives. On the record-level trusted scoring "
                       "intersection, a distinct linked prediction whose endpoints never map is a false positive.",
    "pair_coverage": "unique positive gold ordered entity pairs; any exact raw mention alternative suffices for each endpoint",
    "error_buckets": "false-negative triples partition: no completed legal readout; missing decoded span; endpoints present "
                     "but never selected together; otherwise wrong relation or terminal duplicate/projection",
    "grounded_pool": "pool diagnostics use exact span pairs that were drawn; scoring still uses the selected endpoints",
    "output_counters": "first and terminal completed legal model outputs per document, including natural empty; forced exits "
                       "without output retain every reference in recall",
    "span_recall": "unique exact raw gold mentions in the output entity inventory, including aliases; not coverage of every "
                   "query; provided inputs are diagnostic only",
    "calibration": "not fitted or applied; configured label decisions and guidance unchanged",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluator_sha256() -> str:
    """One hash over every source file of the `dre` package (the Rust report hashes its executable)."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "little") + name + len(data).to_bytes(8, "little") + data)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------
# Inputs


def cohort_sha256(rows: list[dict]) -> str:
    return _sha256(value_json(rows).encode("utf-8"))


class RejectedCohortRecords(ValueError):
    """Frozen cohort records that fail one validation step, all of them, each with its identity and reason.

    A frozen cohort is evaluated whole or not at all: skipping a record would change the benchmark
    and replacing one is not permitted, so the run stops here, before any extraction.
    """

    def __init__(self, step: str, rejected: list[dict]):
        self.step, self.rejected = step, rejected
        super().__init__(f"{len(rejected)} frozen cohort record(s) failed {step}; no record is skipped or replaced: "
                         + json.dumps(rejected, ensure_ascii=False))


def _check_each_record(step: str, rows: list[dict], items: list, check) -> list:
    """`check` of every item, or RejectedCohortRecords naming each cohort row whose check raised ValueError.

    Only ValueError, which the record validators raise, is attributed to a record; any other
    error is not about the input and propagates unchanged.
    """
    results, rejected = [], []
    for position, (row, item) in enumerate(zip(rows, items, strict=True)):
        try:
            results.append(check(item))
        except ValueError as error:
            rejected.append(dict(step=step, cohort_row=position, id=row["id"], source=row["source"],
                                 language=row["language"], line_sha256=row["line_sha256"], reason=str(error)))
    if rejected:
        raise RejectedCohortRecords(step, rejected)
    return results


def prepare_cohort(preparer, rows: list[dict], lines: list[bytes]) -> list:
    """Every cohort document prepared for the encoder, or RejectedCohortRecords naming each that cannot be."""
    def prepare(line):
        document = preparer.prepare(line)
        if document is None:
            raise ValueError(f"more tokens than the encoder's capacity of {preparer.max_tokens}")
        return document

    return _check_each_record("document preparation", rows, lines, prepare)


def load_cohort(path: Path | bytes, documents: int | None = None) -> tuple[list[dict], list[bytes], dict]:
    """The records of a frozen cohort file in its order, their lines, and the report's `cohort` (`frozen_cohort`).

    The source file is the one the cohort names; its bytes and each chosen line must have the
    recorded hashes. A missing record is an error; none is replaced.
    Departure from Rust: the cohort need not be English Re-DocRED; every row must agree with its line.
    """
    data = path if isinstance(path, bytes) else path.read_bytes()
    manifest = json.loads(data)
    if manifest.get("format") != COHORT_FORMAT:
        raise ValueError("unsupported frozen cohort format")
    source_bytes = Path(manifest["source_file"]).read_bytes()
    if _sha256(source_bytes) != manifest["source_sha256"]:
        raise ValueError("frozen cohort source bytes changed")
    rows = manifest["records"]
    if not rows or (documents is not None and documents != len(rows)):
        raise ValueError("frozen cohort record count differs from --documents")
    wanted: dict[str, dict] = {}
    for row in rows:
        if row.get("partition") not in ("report", "choosing"):
            raise ValueError("frozen cohort records need a partition")
        if wanted.setdefault(row["id"], row) is not row:
            raise ValueError("duplicate frozen cohort id")
    found: dict[str, bytes] = {}
    for line in source_bytes.split(b"\n"):
        if not line:
            continue
        header = json.loads(line)
        if header["split"] != "validation":
            raise ValueError("non-validation source row in frozen cohort input")
        row = wanted.get(header["id"])
        if row is None:
            continue
        if _sha256(line) != row["line_sha256"] or (header["source"], header["language"]) != (row["source"], row["language"]):
            raise ValueError(f"frozen cohort record changed: {header['id']}")
        if found.setdefault(header["id"], line) is not line:
            raise ValueError("duplicate frozen cohort source id")
    for row in rows:
        if row["id"] not in found:
            raise ValueError(f"missing frozen cohort record {row['id']}")
    lines = [found[row["id"]] for row in rows]
    records = _check_each_record("record parsing", rows, lines, parse_record)
    rows = [dict(row, record_sha256=record_sha256(record)) for row, record in zip(rows, records)]
    report = dict(name=COHORT_FORMAT, seed=COHORT_SEED, sha256=cohort_sha256(rows),
                  manifest_sha256=_sha256(data), manifest=manifest, records=rows, split="validation", record_rows=len(rows),
                  unique_record_hashes=len(rows), duplicate_record_rows=0,
                  selection="frozen choosing/report inventory; source bytes and exact line hashes verified; Rust canonical "
                            "record hashes recorded; no replacements",
                  checked_diagnostics=False, test_splits_opened=False)
    return records, lines, report


def load_trusted(path: Path | None, sha256: str | None, ontology: Ontology):
    """The inventory of records with a complete list of facts, or None."""
    if (path is None) != (sha256 is None):
        raise ValueError("trusted inventory path and SHA-256 must be supplied together")
    if path is None:
        return None
    from dre.data.documents import TrustedFacts
    labels = {alias: index for aliases in ontology.schemas.values() for alias, index in aliases.items()}
    inventory = TrustedFacts(path, labels)
    if inventory.sha256 != sha256:
        raise ValueError("trusted inventory differs from its caller-provided sha256")
    return inventory


def trusted_scoring_facts(record: dict, inventory, ontology: Ontology) -> list[tuple[int, int, str]] | None:
    """The complete facts of a record listed for scoring, by native label; None for a partly labelled record."""
    row = None if inventory is None else inventory.records.get(record_sha256(record))
    if row is None or row["split"] != "scoring":
        return None
    if (row["source"], row["language"], row["id"]) != (record["source"], record["language"], record["id"]):
        raise ValueError("trusted inventory record metadata differs from its hash")
    return [(s, o, ontology.native_label(record["source"], relation)) for s, o, relation in row["facts"]]


def recorded_extractions(root: Path, records: list[dict], ontology: Ontology) -> tuple[list, dict]:
    """A recorded run as the engine's result: per document, each trajectory's draws per call.

    `events.jsonl` holds no circuit probability of a drawn slot and no link probability between
    mentions. Every drawn fact therefore has weight one (the plain sampled law of the paper), and
    mentions are grouped as the recorded answer groups them, each other mention alone.
    Endpoints are indices into the characters' byte offsets, which is the engine's boundary list
    when every character lies in a token. The recording confirms the count: the index after the
    last boundary is the NONE endpoint, and the next one fills the endpoints of an EMPTY slot.
    """
    answers = {row["id"]: row for row in json.loads((root / "final-facts.json").read_text())["documents"]}
    outcomes: dict[tuple[str, int], list[dict]] = {}
    openings: dict[tuple[str, int, int], dict] = {}
    with (root / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "call_outcome":
                outcomes.setdefault((event["document"], event["trajectory"]), []).append(event)
            elif event["kind"] == "opening":
                openings[event["document"], event["trajectory"], event["call"]] = event
    exits = {"Some(NaturalStop)": "natural_stop", "Some(CallCap)": "call_cap", "Some(Capacity)": "capacity",
             "Some(Deadline)": "deadline"}
    extractions, checks = [], {}
    for record in records:
        boundaries, offset = [0], 0
        for character in record["text"]:
            offset += len(character.encode("utf-8"))
            boundaries.append(offset)
        trajectories, confirmed = [], None
        for index in sorted(t for name, t in outcomes if name == record["id"]):
            steps = []
            for event in sorted(outcomes[record["id"], index], key=lambda event: event["call"]):
                for relation, *endpoints in event["drawn"]:
                    if relation == ontology.no_relation:
                        confirmed = confirmed is not False and all(point == len(boundaries) + 1 for point in endpoints)
                opening = openings[record["id"], index, event["call"]]
                steps.append(SimpleNamespace(
                    call=event["call"] + 1, level=opening["inputs"]["level"], drawn=event["drawn"],
                    scores=[1.0] * len(event["drawn"]), n_hat=opening["inputs"]["n_hat"],
                    decision=SimpleNamespace(**opening["decision"]), births=SimpleNamespace(**opening["plan"]),
                    committed=len(event["committed"]), reopened=len(event["reopened"]), accepted_revisions=None))
            trajectories.append(SimpleNamespace(capacity_reached=event["exit"] == "Some(Capacity)",
                                                first=steps[0], last=steps[-1], steps=steps,
                                                exit=exits[event["exit"]]))
        checks[record["id"]] = confirmed
        answer = answers[record["id"]]
        if answer["record_sha256"] != record_sha256(record):
            raise ValueError("the recorded answer belongs to another record")
        extractions.append(SimpleNamespace(record=record, boundaries=boundaries, trajectories=trajectories, seconds=0.0,
                                           answer=recorded_output(answer["tuples"], record["id"])))
    return extractions, checks


# ---------------------------------------------------------------------------------------------
# One document


def _identity(record: dict) -> dict:
    return dict(id=record["id"], source=record["source"], language=record["language"], record_sha256=record_sha256(record))


@dataclass
class Projection:
    result: Readout
    samples: list[list[Fact]]
    grouping: Grouping
    provided: list[dict] | None


def readout_projector(record, boundaries, ontology, limits, mode, prepare_grouping):
    """Build the same legal answer from live or recorded draws, before any scoring."""
    provided = entity_facts = None
    if mode == "provided_entities":
        provided = [dict(id=f"e{entity['id']}",
                         mentions=[dict(start_byte=m["start"], end_byte=m["end"]) for m in entity["mentions"]])
                    for entity in record["entities"]]
        entity_facts = [EntityFacts(f"e{entity['id']}", entity.get("source_id")) for entity in record["entities"]]
        supplied = {(m["start_byte"], m["end_byte"]): i
                    for i, entity in enumerate(provided) for m in entity["mentions"]}
        prepare_grouping = lambda spans: (lambda subset: [supplied[span] for span in subset])

    def project(steps):
        samples, invalid = [], 0
        for step in steps:
            facts, failures = drawn_facts(step.drawn, step.scores, boundaries, record["text"], ontology, record["source"])
            samples.append(facts)
            invalid += failures
        grouping = prepare_grouping(sorted({span for sample in samples for fact in sample for span in (fact.subject, fact.object)}))
        result = readout(samples, record["id"], record["source"], ontology, limits, grouping, provided, entity_facts,
                         queries=max(len(step.drawn) for step in steps), boundary_no_answer=invalid)
        return Projection(result, samples, grouping, provided)

    return project


def source_projector(model, ontology, limits, mode):
    from dre.head.linker import LinkMention, LinkProbabilityCache

    def for_source(record, tokenized, source, boundaries):
        if mode == "provided_entities":
            return readout_projector(record, boundaries, ontology, limits, mode, None)
        cache = LinkProbabilityCache()
        covers = list(zip(tokenized.raw_start.tolist(), tokenized.raw_end.tolist(), strict=True))
        text = record["text"]

        def prepare_grouping(spans):
            if len(spans) > 1:
                mentions = [LinkMention.from_raw_span(0, 0, 0, text, covers, span) for span in spans]
                if None in mentions:
                    raise ValueError("a drawn span lies in no token")
                cache.prepare(model.same_entity_linker, source, mentions)
            return cache.groups

        return readout_projector(record, boundaries, ontology, limits, mode, prepare_grouping)

    return for_source


def evaluate_document(extraction, ontology: Ontology, trusted_facts, mode: str, project, measure_gold,
                      tokens: int, answer: dict | None = None, *, completed=None):
    """The report row of one extracted document, its answer as tuples, and its row of lost facts.

    `project(steps)` produces the legal answer from a pooled set of draws; timed extraction
    supplies its on-time answers in `completed`. `measure_gold(step, anchor)` returns the labelled
    facts' log-probabilities at a circuit call (`dre.train.diagnostics.gold_log_probabilities`) or None.
    `answer`: a recorded answer scored in place of this readout's own.
    """
    projection_seconds = 0.0
    record = extraction.record
    dataset, identity = record["source"], _identity(record)
    provided = mode == "provided_entities"
    trajectories = extraction.trajectories
    zero = trajectories[0]
    roles = {"first": [t.first for t in trajectories]}
    # The first call of trajectory zero's last run of calls that opened no slot (Rust `growth_free`).
    quiet = next((i for i in range(len(zero.steps), 0, -1) if zero.steps[i - 1].births.newborn_count), 0)
    if quiet < len(zero.steps):
        anchor = zero.steps[quiet].call
        roles["settled"] = [max((s for s in t.steps if s.call <= anchor), key=lambda s: s.call) for t in trajectories]
    if any(t.last is not t.first for t in trajectories):
        roles["last"] = [t.last for t in trajectories]
    positive = lambda steps: sum(values[0] != ontology.no_relation for step in steps for values in step.drawn)
    per_trajectory = [dict(trajectory=i, exit=t.exit, calls=t.last.call, capacity_reached=t.capacity_reached)
                      for i, t in enumerate(trajectories)]
    scored, anchors, trajectory_zero_gold, projected = {}, {}, {}, {}
    for role, steps in roles.items():
        if completed:
            projection = completed[role]
        else:
            key = tuple(id(step) for step in steps)
            if key not in projected:
                started = time.perf_counter()
                projected[key] = project(steps)
                projection_seconds += time.perf_counter() - started
            projection = projected[key]
        result, samples, grouping = projection.result, projection.samples, projection.grouping
        call = max(step.call for step in steps)
        row, fact_rows, ranked = step_summary(record, result, ontology, trusted_facts, provided, call)
        active = [step for step in steps if step.call == call]
        row.update(slots=sum(len(step.drawn) for step in active), drawn_facts=positive(active), pooled_drawn_facts=positive(steps))
        if role != "settled":
            for index, (step, sample) in enumerate(zip(steps, samples, strict=True)):
                if role == "first":
                    measured = anchors[index] = measure_gold(step, None)
                else:
                    anchor = anchors[index]
                    measured = None if anchor is None else measure_gold(step, anchor)
                output, slots = make_output(sample, record["id"], dataset, ontology, grouping, projection.provided)
                counts = score(record, output, slots, trusted_facts, tokens=tokens, provided=provided)
                likelihood = gold_call(measured, step.call)
                per_trajectory[index][role] = dict(
                    call=step.call, right=counts["tp"], wrong=counts["fp"], missed=counts["fn_"],
                    f1=f1(counts["tp"], counts["fp"], counts["fn_"]), **likelihood)
                if index == 0:
                    trajectory_zero_gold[role] = measured
                    row.update(likelihood)
        scored[role] = result, row, [dict(fact, record_sha256=identity["record_sha256"]) for fact in fact_rows], ranked
    terminal = scored.get("last", scored["first"])
    for row in per_trajectory:
        row.setdefault("last", row["first"])
    steps = [scored[role][1] for role in ("first", "last") if role in scored]
    matched_volume(steps, [scored[role][3] for role in ("first", "last") if role in scored])
    settled_steps = []
    if "settled" in scored:
        anchor = roles["settled"][0]
        if anchor is zero.first:
            start_gold = trajectory_zero_gold["first"]
            end_gold = trajectory_zero_gold.get("last", start_gold)
        else:
            start_gold = measure_gold(anchor, None)
            end_gold = start_gold if start_gold is None or anchor is zero.last else measure_gold(zero.last, start_gold)
        scored["settled"][1].update(gold_call(start_gold, anchor.call))
        end, blank = terminal[1].copy(), new_step()
        for name in _GOLD_KEYS:
            end.pop(name, None)
            if name in blank:
                end[name] = blank[name]
        end.update(gold_call(end_gold, zero.last.call))
        settled_steps = [scored["settled"][1], end]
        matched_volume(settled_steps, [scored["settled"][3], terminal[3]])
    result = terminal[0]
    if answer is None:
        answer_slots, tuples = result.slots, output_tuples(result.output)
        counts = score(record, result.output, answer_slots, trusted_facts, result.diagnostics, tokens, provided)
    else:
        answer_slots, tuples = [dict(relation, emitted=True) for relation in answer["relations"]], output_tuples(answer)
        counts = score(record, answer, answer_slots, trusted_facts, dict(result.diagnostics, hard_repaired=0), tokens)
    seconds = extraction.seconds + projection_seconds
    calls: dict[int, list[dict]] = {}
    for index, trajectory in enumerate(trajectories):
        for step in trajectory.steps:
            # The document count network's ordinary choice and its executed birth count.
            calls.setdefault(step.call, []).append(dict(
                trajectory=index, level=step.level, existing_slots=step.births.first_newborn_id,
                expected_missing=step.decision.expected_missing,
                openings=step.decision.openings, next_level=step.decision.next_level,
                executed_openings=step.births.newborn_count, executed_next_level=step.births.next_level,
                last=step.births.last, slots=len(step.drawn), committed=step.committed,
                accepted_revisions=step.accepted_revisions))
    opening = [step.births.newborn_count for trajectory in trajectories for step in trajectory.steps]
    diffusion = dict(
        id=identity["id"], record_sha256=identity["record_sha256"], source=dataset, exhaustive=trusted_facts is not None,
        rows=[fact for role in ("first", "last") if role in scored for fact in scored[role][2]], steps=steps,
        termination=max((t.exit for t in trajectories), key=EXITS.index), elapsed_ms=seconds * 1000,
        trusted_count=len(trusted_facts) if trusted_facts is not None else None, missed_without_readout=None, pressure=[],
        settled_steps=settled_steps, calls=max(calls), opening_calls=sum(count > 0 for count in opening),
        single_opening_calls=sum(count == 1 for count in opening), trajectories=per_trajectory)
    document = dict(**identity, counts=counts, seconds=seconds, boundary_variants={}, missed_spans=[],
                    step_counts=[[row["step"], row["counts"]] for row in steps],
                    refinement=dict(documents=1, steps=[dict(step=call, pressure=rows) for call, rows in sorted(calls.items())]),
                    proposed_selected_candidate_diagnostics=None, diffusion=diffusion)
    loss = dict(lost_facts(record, result, answer_slots, ontology, trusted_facts, provided),
                record_sha256=identity["record_sha256"])
    return document, tuples, loss


def document_without_readout(record: dict, trusted_facts, tokens: int, reason: str, seconds: float) -> dict:
    """A document whose extraction ended before its first readout: every labelled fact is missed."""
    identity = _identity(record)
    missed = len(reference_facts(record, trusted_facts))
    counts = dict.fromkeys(COUNT_FIELDS, 0)
    counts.update(fn_=missed, no_readout_misses=missed, tokens=tokens)
    diffusion = dict(id=identity["id"], record_sha256=identity["record_sha256"], source=record["source"],
                     exhaustive=trusted_facts is not None, rows=[], steps=[], termination=reason, elapsed_ms=seconds * 1000,
                     trusted_count=missed if trusted_facts is not None else None, missed_without_readout=missed, pressure=[],
                     settled_steps=[], calls=0, opening_calls=0, single_opening_calls=0, trajectories=[])
    return dict(**identity, counts=counts, seconds=seconds, boundary_variants={}, missed_spans=[], step_counts=[],
                refinement=dict(documents=1, steps=[]), proposed_selected_candidate_diagnostics=None, diffusion=diffusion)


# ---------------------------------------------------------------------------------------------
# Totals with intervals. The resampling unit is the record hash; its draws come from Python's
# generator, so intervals differ from the Rust evaluator's for the same seed.


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    position = p * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def _interval(values: list[float]) -> list[float] | None:
    values = sorted(values)
    return [_percentile(values, 0.025), _percentile(values, 0.975)] if values else None


def _sum_columns(rows) -> tuple:
    return tuple(math.fsum(column) for column in zip(*rows, strict=True))


def _sum_counts(rows) -> dict:
    rows = list(rows)
    return {name: sum(row[name] for row in rows) for name in COUNT_FIELDS}


def _clusters(rows: list[dict]) -> list[list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["record_sha256"], []).append(row)
    return [groups[key] for key in sorted(groups)]


def _without_readout(document: dict) -> list[dict] | None:
    missed = document["missed_without_readout"]
    if missed is None:
        return None
    row = new_step()
    row.update(documents=1, failed_documents=1, reference_targets=missed, counts=[0, 0, missed],
               gold_likelihood_unavailable_documents=1)
    if document["exhaustive"]:
        row.update(exhaustive_documents=1, exhaustive_counts=[0, 0, missed])
    return [row, row]


def _first_terminal(document: dict) -> list[dict] | None:
    return _without_readout(document) or ([document["steps"][0], document["steps"][-1]] if document["steps"] else None)


def _settled_terminal(document: dict) -> list[dict] | None:
    return _without_readout(document) or (document["settled_steps"] if len(document["settled_steps"]) == 2 else None)


def _paired(clusters: list[list[dict]], samples: int, seed: int, names: tuple[str, str], endpoints) -> dict | None:
    """Two roles of every document, summed and resampled by record (`paired` of `eval/diffusion.rs`)."""
    left_out, grouped, sums = 0, [], []
    for cluster in clusters:
        roles = [new_step(), new_step()]
        gold = []
        for document in cluster:
            rows = endpoints(document)
            if rows is None:
                left_out += 1
                continue
            for total, row in zip(roles, rows):
                add_step(total, row)
            gold.append(paired_gold_sums(*rows))
        if gold:
            grouped.append(roles)
            likelihood = map(_sum_columns, zip(*gold, strict=True))
            sums.append([metric_sums(role, scores) for role, scores in zip(roles, likelihood, strict=True)])
    if not grouped:
        return None
    total = [new_step(), new_step()]
    for roles in grouped:
        for a, b in zip(total, roles):
            add_step(a, b)
    point_sums = [_sum_columns(side) for side in zip(*sums, strict=True)]
    point = [metrics_of_sums(side) for side in point_sums]
    rng = random.Random(seed)
    draws = [[[] for _ in METRICS] for _ in range(3)]
    for _ in range(samples):
        chosen = [sums[rng.randrange(len(sums))] for _ in sums]
        first, last = (metrics_of_sums(_sum_columns(side)) for side in zip(*chosen, strict=True))
        for index, (a, b) in enumerate(zip(first, last)):
            if a is not None:
                draws[0][index].append(a)
            if b is not None:
                draws[1][index].append(b)
            if a is not None and b is not None:
                draws[2][index].append(b - a)
    report = {}
    for side, name in enumerate(names):
        row = step_report(total[side], point[side])
        fixed_targets, _, rematched_targets, _ = point_sums[side][-4:]
        row.update(paired_fixed_targets=int(fixed_targets), paired_rematched_targets=int(rematched_targets))
        del row["step"], row["counts"]["step"]
        for index, metric in enumerate(METRICS):
            row[metric + "_ci95"] = _interval(draws[side][index]) if point[side][index] is not None else None
        report[name] = row
    differences = {}
    for index, (a, b) in enumerate(zip(*point, strict=True)):
        differences[METRICS[index]] = None if a is None or b is None else dict(
            last_minus_first=b - a, ci95=_interval(draws[2][index]), bootstrap_samples=len(draws[2][index]))
    report.update(canonical_document_clusters=len(grouped), documents_left_out=left_out, differences=differences)
    return report


def _paired_first_last(clusters, samples, seed):
    pair = _paired(clusters, samples, seed, ("first", "terminal"), _first_terminal)
    if pair is not None:
        pair["pressure"] = None
    return pair


def _step_table(clusters: list[list[dict]], samples: int, seed: int) -> list[dict]:
    totals: dict[int, dict] = {}
    for document in (d for cluster in clusters for d in cluster):
        for step in document["steps"]:
            add_step(totals.setdefault(step["step"], new_step(step["step"])), step)
    without = [d["missed_without_readout"] for cluster in clusters for d in cluster if d["missed_without_readout"] is not None]
    draws: dict[int, list[float]] = {step: [] for step in totals}
    rng = random.Random(seed)
    for _ in range(samples):
        sample: dict[int, list[float]] = {}
        for _ in clusters:
            for document in clusters[rng.randrange(len(clusters))]:
                for step in document["steps"]:
                    pair = sample.setdefault(step["step"], [0.0, 0])
                    pair[0] += step["labelled_log_p_sum"]
                    pair[1] += step["labelled_facts"]
        for step, (total, facts) in sample.items():
            if facts > 0 and math.isfinite(total):
                draws[step].append(total / facts)
    rows = []
    for step, total in sorted(totals.items()):
        row = step_report(total)
        row.update(documents_without_readout=len(without), missed_without_readout=sum(without),
                   labelled_log_p_per_fact_ci95=_interval(draws[step]) if row["fixed_target_gold_log_p"] is not None else None)
        rows.append(row)
    return rows


def _trajectory_table(documents: list[dict]) -> dict | None:
    """Per trajectory, summed over the documents: right, wrong, missed and F1 at its first and its last call,
    and mean gold log probability for shared scored events over all trajectories."""
    tables = [document["trajectories"] for document in documents if document["trajectories"]]
    if not tables:
        return None
    gold = [paired_gold_sums(row["first"], row["last"]) for table in tables for row in table]
    report = {}
    for role, side in zip(("first", "last"), zip(*gold, strict=True), strict=True):
        rows = []
        for index in range(min(map(len, tables))):
            total = {name: sum(table[index][role][name] for table in tables) for name in ("right", "wrong", "missed")}
            rows.append(dict(trajectory=index, **total, f1=f1(total["right"], total["wrong"], total["missed"])))
        scores = [row["f1"] for row in rows]
        fixed_targets, fixed_sum, rematched_targets, rematched_sum = _sum_columns(side)
        mean = lambda total, count: total / count if count and math.isfinite(total) else None
        report[role] = dict(trajectories=rows, f1_lowest=min(scores), f1_mean=math.fsum(scores) / len(scores), f1_highest=max(scores),
                            paired_fixed_targets=int(fixed_targets), paired_rematched_targets=int(rematched_targets),
                            fixed_target_gold_log_p=mean(fixed_sum, fixed_targets),
                            rematched_gold_log_p=mean(rematched_sum, rematched_targets))
    return report


def diffusion_report(documents: list[dict], samples: int, seed: int) -> dict:
    """First call against last call over the documents (`report` of `eval/diffusion.rs`)."""
    from dre.data.documents import SOURCES
    measured = [d for d in documents if d["steps"] or d["missed_without_readout"] is not None]
    clusters = _clusters(measured)
    by_source, trusted = {}, {}
    for source in sorted(name for name, _ in SOURCES):
        rows = [d for d in measured if d["source"] == source]
        by_source[source] = _paired_first_last(_clusters(rows), samples, seed)
        listed = [[d["record_sha256"], d["trusted_count"]] for d in rows if d["exhaustive"]]
        trusted[source] = dict(rows=len(listed), canonical_documents=len({row[0] for row in listed}),
                               record_hashes_and_counts=listed)
    opening = sum(d["opening_calls"] for d in measured)
    single = sum(d["single_opening_calls"] for d in measured)
    return dict(
        per_step=_step_table(clusters, samples, seed),
        documents=dict(recall_documents=[d["id"] for d in measured],
                       exhaustive_precision_documents=[d["id"] for d in measured if d["exhaustive"]]),
        by_source=by_source, trusted_intersection=trusted,
        growth=dict(calls_by_trusted_count=[[d["trusted_count"], d["calls"]] for d in measured if d["trusted_count"] is not None],
                    mean_calls=sum(d["calls"] for d in measured) / len(measured) if measured else None,
                    opening_calls=opening, single_opening_calls=single,
                    single_opening_share=single / opening if opening else None),
        paired_first_last=_paired_first_last(clusters, samples, seed),
        paired_settled_terminal=_paired(clusters, samples, seed, ("settled", "terminal"), _settled_terminal),
        trajectories=_trajectory_table(measured),
        bootstrap=dict(samples=samples, seed=seed, unit="canonical document hash; paired first and own terminal readouts"),
        semantics="Per-step rows describe observed calls only. First/terminal comparisons retain every document. The "
                  "settled/terminal pair compares the first call from which trajectory zero opened no more slots with the "
                  "terminal call; documents whose trajectory zero still opened slots at its last call are left out and "
                  "counted. Missing legal readout counts all references as missed. Likelihoods measure trajectory zero only. "
                  "Each pair places only the gold facts assigned at its first or settled anchor. Fixed and rematched "
                  "likelihood means and intervals use their respective shared scored events on both calls. Counts retain "
                  "missing placements, zero-probability events and moves. Pooled F1 can include births from other trajectories. "
                  "Likelihoods are slot events. `trajectories` holds every trajectory's own first and last call.")


def aggregate(documents: list[dict], samples: int, seed: int, wall: float | None = None) -> dict:
    """Totals of a set of documents (`aggregate` of `eval/modes.rs`): facts are summed, not document scores averaged."""
    total = _sum_counts(document["counts"] for document in documents)
    groups = [_sum_counts(document["counts"] for document in cluster) for cluster in _clusters(documents)]
    point = metrics(total)
    draws = {name: [] for name in point}
    rng = random.Random(seed)
    for _ in range(samples if groups else 0):
        chosen = [groups[rng.randrange(len(groups))] for _ in groups]
        for name, value in metrics(_sum_counts(chosen)).items():
            draws[name].append(value)
    times = sorted(document["seconds"] for document in documents)
    return dict(
        documents=len(documents), canonical_document_clusters=len(groups), counts=total,
        metrics={name: dict(value=value, ci95=_interval(draws[name])) for name, value in point.items()},
        refinement=dict(documents=len(documents), steps=[]),
        per_step=_step_curve(documents),
        diffusion=diffusion_report([document["diffusion"] for document in documents], samples, seed),
        proposed_selected_candidate_diagnostics=None,
        latency=dict(document_seconds_sum=sum(times), mean_seconds=sum(times) / len(times) if times else 0.0,
                     p50_seconds=_percentile(times, 0.5), p95_seconds=_percentile(times, 0.95), mode_wall_seconds=wall,
                     tokens_per_wall_second=total["tokens"] / wall if wall else None, gpu_hours=wall / 3600 if wall else None))


def _step_curve(documents: list[dict]) -> list[dict]:
    totals: dict[int, list[int]] = {}
    for document in documents:
        for step, counts in document["step_counts"]:
            totals[step] = [a + b for a, b in zip(totals.get(step, [0, 0, 0]), counts)]
    ratio = lambda n, d: n / d if d else 0.0
    return [dict(step=step, tp=tp, fp=fp, fn=missed, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + missed),
                 f1=ratio(2 * tp, 2 * tp + fp + missed)) for step, (tp, fp, missed) in sorted(totals.items())]


def _coverage(documents: list[dict]) -> dict:
    everything = _sum_counts(d["counts"] for d in documents)
    exhaustive = [d for d in documents if d["diffusion"]["exhaustive"]]
    complete = _sum_counts(d["counts"] for d in exhaustive)
    ratio = lambda n, d: n / d if d else 0.0
    return dict(
        recall=dict(value=ratio(everything["tp"], everything["tp"] + everything["fn_"]), true_positives=everything["tp"],
                    missed=everything["fn_"], documents=[d["id"] for d in documents]),
        exhaustive_precision=dict(value=ratio(complete["tp"], complete["tp"] + complete["fp"]) if exhaustive else None,
                                  true_positives=complete["tp"], false_positives=complete["fp"],
                                  documents=[d["id"] for d in exhaustive]),
        semantics="recall: references recovered over every evaluated document; exhaustive_precision: emitted facts that are "
                  "gold over record-level trusted scoring members only; an unjudged partial-record prediction is not a negative")


def _loss_report(losses: list[dict], documents: list[dict]) -> dict:
    def total(rows):
        result: dict = {}
        for row in rows:
            for name, value in row["stages"].items():
                result[name] = [a + b for a, b in zip(result.get(name, [0] * len(value)), value)] \
                    if isinstance(value, list) else result.get(name, 0) + value
        return result

    def per_call(side):
        def summary(rows):
            steps = [d["diffusion"]["steps"][side] for d in rows]
            facts = sum(step["labelled_facts"] for step in steps)
            log_p = math.fsum(step["labelled_log_p_sum"] for step in steps)
            return dict(documents=len(rows), reference_facts=sum(step["reference_targets"] for step in steps),
                        assigned_facts=facts, log_p_sum=log_p, log_p_per_assigned_fact=log_p / facts if facts else None,
                        document_ids=[d["id"] for d in rows])
        rows = [d for d in documents if d["diffusion"]["steps"] and not d["diffusion"]["steps"][side]["gold_likelihood_unavailable_documents"]]
        return dict(call="first" if side == 0 else "last", overall=summary(rows),
                    by_source={source: summary([d for d in rows if d["source"] == source])
                               for source in sorted({d["source"] for d in rows})})

    return dict(
        diagnostic_only=True,
        semantics=dict(
            pool="the canonical facts of the trajectories' final documents, each with its trajectory frequency",
            decision="the exact expected-F1 maximiser over the pooled final documents (Dembczynski 2011); ignores document constraints",
            stages="output; pair_not_in_pool (no pooled fact with exact gold subject and object mentions); relation_not_in_pool "
                   "(pair present, never with gold relation); only_illegal_in_pool; outside_top_k (no legal gold fact in the "
                   "expected-F1 output); removed_by_document_selection (a gold fact in the expected-F1 output, but not chosen "
                   "under ontology/document constraints or linking); lost_after_selection",
            sweep_facts="every legal pooled fact with its trajectory frequency and source-rated triples; empty rated means "
                        "unrated or unmatched endpoints",
            fixed_target_gold_log_p="trajectory zero's exact alias-event log probability at the first-call slot, conditional "
                                    "on having a slot; a single call fills both roles",
            widths="endpoint byte-length buckets 1,2-3,4-7,...,>=1024; pool counts every pooled endpoint, chosen counts final "
                   "document choices"),
        overall=total(losses), by_source={source: total([row for row in losses if row["source"] == source])
                                           for source in sorted({row["source"] for row in losses})},
        fixed_target_gold_log_p=dict(first_call=per_call(0), last_call=per_call(-1)), documents=losses)


def omit_gold_likelihood(value):
    """Remove every key that carries the labelled facts' log-probability from a report made without it."""
    if isinstance(value, dict):
        for key in [key for key in value if key in _GOLD_KEYS or any(
                key == metric or key.startswith(metric + "_") for metric in _GOLD_METRICS)]:
            del value[key]
        for item in value.values():
            omit_gold_likelihood(item)
    elif isinstance(value, list):
        for item in value:
            omit_gold_likelihood(item)


def mode_report(documents: list[dict], losses: list[dict], samples: int, seed: int, wall: float, failures=()) -> dict:
    """The report of one mode. `failures`: documents the mode cannot take, each with its reason."""
    slices = lambda field: {key: aggregate([d for d in documents if d[field] == key], samples, seed)
                            for key in sorted({d[field] for d in documents})}
    overall = aggregate(documents, samples, seed, wall)
    if failures and not documents:
        overall["metrics"] = None
    return dict(
        overall=overall, recall_and_exhaustive_precision=_coverage(documents),
        loss_stages=_loss_report(losses, documents),
        diagnostics=dict(boundary_variants={}, missing_span_categories={},
                         warning="relaxed span matching is not computed; every count uses exact byte spans"),
        by_source=slices("source"), by_language=slices("language"), documents=documents,
        status="complete" if not failures else "partial" if documents else "failed",
        documents_total=len(documents) + len(failures), documents_evaluated=len(documents), documents_skipped=len(failures),
        failures=list(failures),
        metric_scope="all evaluated documents, including forced exits without a legal readout; skipped diagnostic inputs "
                     "listed separately")


# ---------------------------------------------------------------------------------------------
# The command


def load_overlays(model, paths, initialized):
    """Load new parameter tensors only; retain the frozen snapshot's trained parameters."""
    import torch
    parameters = dict(model.named_parameters())
    allowed = set(initialized)
    loaded = []
    for path in paths:
        value = torch.load(path, map_location="cpu", weights_only=True)
        state = value["state"] if isinstance(value, dict) and "state" in value else value
        if not isinstance(state, dict):
            raise ValueError(f"overlay is not a parameter dictionary: {path}")
        for name, tensor in state.items():
            if name not in allowed:
                raise ValueError(f"overlay parameter is not initialized: {name}")
            if not isinstance(tensor, torch.Tensor) or tensor.shape != parameters[name].shape:
                raise ValueError(f"overlay parameter shape differs: {name}")
        with torch.no_grad():
            for name, tensor in state.items():
                parameters[name].copy_(tensor)
        loaded.append(dict(path=str(path), sha256=_file_sha256(path), parameters=sorted(state)))
    return loaded


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m dre.extract.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="snapshot directory: config.json, tokenizer.json, manifest.json")
    source.add_argument("--checkpoint", type=Path,
                        help="trusted Python checkpoint; upgrades old keep weights in memory; supply --tokenizer")
    p.add_argument("--output", type=Path, required=True, help="report file; the answers go beside it as *.proposed-tuples.json")
    p.add_argument("--cohort", type=Path, required=True, help="frozen cohort file")
    p.add_argument("--split", choices=("validation",), default="validation")
    p.add_argument("--documents", type=int, help="must equal the cohort's number of records")
    p.add_argument("--max-slots", type=int, required=True, help="most slots of a trajectory (operational limit)")
    p.add_argument("--max-calls", type=int, required=True,
                   help=f"most calls of a trajectory, up to the {REFINEMENT_CALLS}-call refinement schedule")
    p.add_argument("--max-padded-tokens", type=int,
                   help="maximum padded source tokens across trajectory rows in a batch")
    p.add_argument("--threads", type=int, default=4, help="CPU threads of PyTorch")
    p.add_argument("--modes", choices=("all", "proposed"), default="all")
    p.add_argument("--gold-likelihood", choices=("on", "off"), default="on")
    p.add_argument("--trusted-inventory", type=Path)
    p.add_argument("--trusted-inventory-sha256")
    p.add_argument("--deadlines", type=Path, help="JSON: record SHA-256 to milliseconds")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20261124)
    p.add_argument("--weights", type=Path, help="tensors by Rust parameter path (default BUNDLE/weights.safetensors)")
    p.add_argument("--overlay", nargs="+", type=Path, default=[], help="new initialized parameter tensors over a frozen Rust snapshot")
    p.add_argument("--tokenizer", type=Path, help="default BUNDLE/tokenizer.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory-fraction", type=float, help="share of the GPU this process may hold")
    p.add_argument("--silence", nargs="+", choices=tuple(kind.value for kind in OperatorKind),
                   help="switch the output of every encoder block of these kinds off")
    p.add_argument("--recorded-input", type=Path, help="score a recorded run (events.jsonl, final-facts.json) without the model")
    return p


def _memory(peak_allocated: int, peak_reserved: int, allocated: int, reserved: int) -> dict:
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":")
        meminfo[name] = int(value.split()[0]) * 1024
    page = resource.getpagesize()
    return dict(host=dict(available_bytes=meminfo["MemAvailable"], system_total_bytes=meminfo["MemTotal"],
                          process_rss_bytes=int(Path("/proc/self/statm").read_text().split()[1]) * page,
                          process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                cuda_allocator=dict(committed_bytes=allocated, peak_committed_bytes=peak_allocated,
                                    reserved_bytes=reserved, peak_reserved_bytes=peak_reserved),
                scope="process RSS high-water since launch; PyTorch allocated (committed) and reserved bytes, peaks over "
                      "the documents' extraction and readout")


def _limits(config: dict) -> SolverLimits:
    guidance = config["guidance"]
    total = guidance.get("max_total_assignments")
    # Rust: without a shared budget the search is limited per component only.
    return SolverLimits(guidance["max_component_slots"], guidance["max_assignments"], math.inf if total is None else total)


def run(options) -> tuple[dict, dict]:
    if options.max_slots <= 0 or options.max_calls <= 0 or options.threads <= 0:
        raise ValueError("--max-slots, --max-calls and --threads must be positive")
    call_limit = refinement_call_limit(options.max_calls) if options.recorded_input is None else options.max_calls
    if options.max_padded_tokens is not None and options.max_padded_tokens <= 0:
        raise ValueError("--max-padded-tokens must be positive")
    if options.bootstrap < LEAST_BOOTSTRAP_SAMPLES:
        raise ValueError(f"--bootstrap must be at least {LEAST_BOOTSTRAP_SAMPLES}")
    started = time.perf_counter()
    if options.overlay and (options.checkpoint or options.recorded_input):
        raise ValueError("--overlay requires a frozen Rust snapshot")
    overlays, retries = [], None
    if options.checkpoint:
        if options.weights or options.recorded_input or not options.tokenizer:
            raise ValueError("--checkpoint needs --tokenizer and cannot be combined with --weights or --recorded-input")
        import torch
        checkpoint = torch.load(options.checkpoint, weights_only=False, mmap=True, map_location="cpu")
        config, manifest, manifest_path = checkpoint["config"], None, None
    else:
        config = json.loads((options.bundle / "config.json").read_text())
        manifest_path = options.bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if options.recorded_input is None:
        from dre.data.tokenizer import Tokenizer, check_tokenizer

        tokenizer = Tokenizer(options.tokenizer or options.bundle / "tokenizer.json")
        check_tokenizer(tokenizer, config)
    ontology = Ontology(config)
    limits = _limits(config)
    records, lines, cohort = load_cohort(options.cohort, options.documents)
    trusted = load_trusted(options.trusted_inventory, options.trusted_inventory_sha256, ontology)
    scoring_facts = _check_each_record("the trusted inventory check", cohort["records"], records,
                                       lambda record: trusted_scoring_facts(record, trusted, ontology))
    deadlines = json.loads(options.deadlines.read_text()) if options.deadlines else None
    measure = options.gold_likelihood == "on" and options.recorded_input is None
    unavailable = {
        "boundary_variants, missed_spans, diagnostics": "relaxed span matching of the Rust evaluator is not ported; exact byte spans only",
        "refinement (count law probabilities, soft-mask, commit and timing statistics per call; the aggregate), pressure scores, "
        "proposed_selected_candidate_diagnostics":
            "refinement.steps[].pressure[] holds each call's count decision, slots, committed and accepted revisions; "
            "the engine reports nothing else per call",
        "cost_matched_*, reveal_*, wrong_soft_relation_inputs, recovered_soft_relation_inputs, fixed_hidden_relation_probe":
            "the cost-matched placement and the relation reveal probe are not ported; their counters are zero and their metrics null",
        "completed_ms": "the engine does not time single calls",
        "posterior_policy_sha256": "a hash of Rust settings structures",
        "paired_first_last.pressure": "not ported",
    }
    peaks = dict(peak_allocated=0, peak_reserved=0, allocated=0, reserved=0)
    modes, tuple_documents, replay = {}, [], None
    if options.recorded_input is not None:
        extractions, checks = recorded_extractions(options.recorded_input, records, ontology)
        recorded = json.loads((options.recorded_input / "final-facts.json").read_text())
        model_sha256 = recorded["manifest"]["model_sha256"]
        mode_started, documents, losses = time.perf_counter(), [], []
        for extraction, facts in zip(extractions, scoring_facts):
            groups = {(m["start_byte"], m["end_byte"]): entity["id"] for entity in extraction.answer["entities"] for m in entity["mentions"]}
            project = readout_projector(extraction.record, extraction.boundaries, ontology, limits, "proposed_entities",
                                        lambda spans: (lambda subset: [groups.get(span, span) for span in subset]))
            row, tuples, loss = evaluate_document(extraction, ontology, facts, "proposed_entities", project,
                                                  lambda step, fixed: None, tokens=0, answer=extraction.answer)
            documents.append(row)
            losses.append(loss)
            tuple_documents.append(dict(source=row["source"], language=row["language"], id=row["id"],
                                        record_sha256=row["record_sha256"], tuples=tuples))
        modes["proposed_entities"] = mode_report(documents, losses, options.bootstrap, options.bootstrap_seed,
                                                 time.perf_counter() - mode_started)
        replay = dict(
            source=str(options.recorded_input),
            from_the_recorded_answer="documents[].counts and every total of counts and metrics: final-facts.json scored against the labels",
            from_the_recorded_draws="diffusion (steps, settled_steps, rows, trajectories), step_counts, per_step, loss_stages: "
                                    "the readout of this program on the draws of events.jsonl",
            assumptions=dict(circuit_probability="one for every drawn slot: events.jsonl holds none",
                             entity_groups="the groups of the recorded answer; every other mention alone: events.jsonl holds no link probability",
                             boundaries_confirmed_by_empty_slots=checks),
            not_recorded=["seconds", "tokens", "memory", "labelled facts' log-probability (no circuit call)", "hard_repaired"])
        gold_text = "not measured: the recording holds no circuit call"
    else:
        import torch
        from dre.data.documents import DocumentPreparer
        from dre.extract.engine import Extractor
        from dre.model import RelationExtractor
        from dre.train.diagnostics import gold_log_probabilities
        from dre.head.rules import RetryCounts

        torch.set_num_threads(options.threads)
        labels = {alias: index for aliases in ontology.schemas.values() for alias, index in aliases.items()}
        preparer = DocumentPreparer(tokenizer, labels, config["encoder"]["max_tokens"], trusted, "scoring")
        # Before the model is loaded, so a cohort that cannot run costs no model load.
        prepared = prepare_cohort(preparer, cohort["records"], lines)
        if torch.device(options.device).type == "cuda" and options.memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(options.memory_fraction, torch.device(options.device).index)
        weights = options.checkpoint or options.weights or options.bundle / "weights.safetensors"
        torch.manual_seed(config["train"]["sampling_seed"])
        model = RelationExtractor(config)
        packing = checkpoint["packing"] if options.checkpoint else {}
        if options.checkpoint:
            model.load_checkpoint_weights(checkpoint["model"])
            del checkpoint
        else:
            load_report = model.load_rust(weights)
            overlays = load_overlays(model, options.overlay, load_report.initialized)
        model.to(options.device).eval()
        model_sha256 = _file_sha256(weights)
        if options.silence:
            for kind in options.silence:
                model.encoder.backbone.silence(OperatorKind(kind))
        engine_options = dict(max_slots=options.max_slots, max_calls=call_limit, seed=config["train"]["sampling_seed"])
        engine_options["max_padded_tokens"] = (options.max_padded_tokens or
                                               packing.get("max_padded_tokens", model.encoder.max_tokens))
        if "max_padded_slots" in packing:
            engine_options["max_padded_slots"] = packing["max_padded_slots"]
        retries = RetryCounts()
        engine = Extractor(model, tokenizer, engine_options, retry_observer=retries)
        cuda = torch.device(options.device).type == "cuda"
        for mode in ("proposed_entities",) if options.modes == "proposed" else ("provided_entities", "proposed_entities"):
            mode_started, documents, losses, failures = time.perf_counter(), [], [], []
            candidates = []
            for record, document, facts in zip(records, prepared, scoring_facts):
                if mode == "provided_entities":
                    supplied: dict[tuple[int, int], int] = {}
                    shared = [(m["start"], m["end"]) for index, entity in enumerate(record["entities"]) for m in entity["mentions"]
                              if supplied.setdefault((m["start"], m["end"]), index) != index]
                    if shared:
                        # Rust `validate_provided`: a mention of two supplied entities cannot fix one identity.
                        failures.append(dict(mode=mode, id=record["id"], source=record["source"], language=record["language"],
                                             split=record["split"],
                                             error=f"provided mention belongs to multiple clusters: {shared[0][0]}..{shared[0][1]}; "
                                                   "shared-span provided diagnostics are skipped"))
                        continue
                candidates.append((record, document, facts))
            extractions = engine.extract_documents(
                [document for _, document, _ in candidates],
                [ontology.allowed_relations(record["source"]) for record, _, _ in candidates], mode=mode,
                timeouts=None if deadlines is None else [
                    deadlines[record_sha256(record)] / 1000 for record, _, _ in candidates],
                projector=source_projector(model, ontology, limits, mode))
            for (record, document, facts), extraction in zip(candidates, extractions, strict=True):
                if not extraction.trajectories:
                    row = document_without_readout(record, facts, len(document.tokens), "deadline", extraction.seconds)
                    documents.append(row)
                    if mode == "proposed_entities":
                        tuple_documents.append(dict(source=row["source"], language=row["language"], id=row["id"],
                                                    record_sha256=row["record_sha256"], tuples=[]))
                    continue
                # With supplied entities, the probe's circuit holds the same endpoint pairs as the extraction's.
                mention_pairs = None if extraction.supplied_mentions is None else [extraction.supplied_mentions]

                def measure_gold(step, anchor, document=document, mention_pairs=mention_pairs):
                    if not measure:
                        return None
                    anchors = None if anchor is None else [anchor]
                    return gold_log_probabilities(step.frame, [document], anchors=anchors, supplied_mentions=mention_pairs,
                                                  row=step.row)[0]

                row, tuples, loss = evaluate_document(extraction, ontology, facts, mode, extraction.project, measure_gold,
                                                      len(extraction.tokenized), completed=extraction.readouts)
                documents.append(row)
                losses.append(loss)
                if cuda:
                    peaks.update(peak_allocated=max(peaks["peak_allocated"], extraction.peak_memory_bytes,
                                                    torch.cuda.max_memory_allocated()),
                                 peak_reserved=max(peaks["peak_reserved"], torch.cuda.max_memory_reserved()),
                                 allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved())
                if mode == "proposed_entities":
                    tuple_documents.append(dict(source=row["source"], language=row["language"], id=row["id"],
                                                record_sha256=row["record_sha256"], tuples=tuples))
            modes[mode] = mode_report(documents, losses, options.bootstrap, options.bootstrap_seed,
                                      time.perf_counter() - mode_started, failures)
            if not measure:
                omit_gold_likelihood(modes[mode])
                modes[mode]["gold_likelihood"] = GOLD_NOT_MEASURED
        gold_text = "measured" if measure else GOLD_NOT_MEASURED
    evaluator = evaluator_sha256()
    report = dict(
        version=3, bundle=str(options.bundle or options.checkpoint), manifest=manifest, evaluator_sha256=evaluator, model_sha256=model_sha256,
        overlays=overlays, retries=None if retries is None else retries.report,
        posterior_policy_sha256=None,
        candidate_selection_policy="final_committed_documents_pooled_over_trajectories_exact_expected_f1_maximiser_v9"
                                   "_representative_spans_earliest_in_source",
        trusted_inventory=str(options.trusted_inventory) if options.trusted_inventory else None,
        trusted_inventory_sha256=options.trusted_inventory_sha256,
        deadlines=str(options.deadlines) if options.deadlines else None, gold_likelihood=gold_text,
        deadline_ns_by_record={key: round(value * 1e6) for key, value in sorted(deadlines.items())} if deadlines else None,
        max_calls=call_limit, memory=_memory(**peaks),
        query_policy=dict(canvas="adaptive slot births from zero; local EMPTY", max_slots=options.max_slots,
                          max_calls=call_limit),
        cohort=cohort, modes=modes,
        provided_inference=dict(kind="same_adaptive_extraction_with_supplied_entity_inventory", calibration="not applied"),
        bootstrap=dict(unit="canonical record hash clusters preserving repeated referee row exposures",
                       samples=options.bootstrap, seed=options.bootstrap_seed,
                       method="percentile cluster bootstrap with Python's generator; same seed for every table; "
                              "slice-local resampling",
                       zero_denominator="zero; empty slices omitted"),
        latency=dict(threads=options.threads, total_wall_seconds=time.perf_counter() - started,
                     document_execution="inline_caller_thread",
                     scope="per-document latency measures its shared reverse batch through completed legal projection; "
                           "separate scoring and gold diagnostics are excluded; mode wall includes them"),
        semantics=_SEMANTICS, encoder_silenced=options.silence, unavailable_fields=unavailable)
    if replay is not None:
        report["recorded_replay"] = replay
    sidecar = dict(version=1, kind="proposed_entity_relation_tuples",
                   manifest=dict(bundle_manifest_sha256=_file_sha256(manifest_path) if manifest is not None else None,
                                 model_sha256=model_sha256, evaluator_sha256=evaluator,
                                 overlays=overlays,
                                 cohort={name: cohort[name] for name in ("name", "seed", "sha256", "split", "record_rows")}),
                   documents=tuple_documents)
    return report, sidecar


def _json_value(value):
    """Non-finite numbers become null, as serde_json writes them."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _published_pair(report_path: Path, sidecar_path: Path) -> bool:
    """Whether both files parse and describe the same run, which only a finished publication leaves.

    The run is identified by the model, evaluator, overlay and cohort hashes that the report and
    the sidecar manifest both record. A field missing from either file does not count against
    the pair, so a complete pair is replaced only when its own files contradict each other.
    """
    try:
        report, sidecar = (json.loads(path.read_text(encoding="utf-8")) for path in (report_path, sidecar_path))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(report, dict) or not isinstance(sidecar, dict):
        return False
    manifest = sidecar.get("manifest") or {}
    if not isinstance(manifest, dict):
        return False
    report_cohort = report.get("cohort") or {}
    sidecar_cohort = manifest.get("cohort") or {}
    if not isinstance(report_cohort, dict) or not isinstance(sidecar_cohort, dict):
        return False
    identities = [(report.get(name), manifest.get(name)) for name in ("model_sha256", "evaluator_sha256", "overlays")]
    identities.append((report_cohort.get("sha256"), sidecar_cohort.get("sha256")))
    return all(ours is None or theirs is None or ours == theirs for ours, theirs in identities)


def _publish_report_and_sidecar(report_path: Path, sidecar_path: Path, report: dict, sidecar: dict) -> None:
    """Publish the sidecar and then the report under their stable names, refusing a published pair.

    Publication holds an exclusive flock on the output directory, so two runs never interleave
    their files, and under it the hidden files of interrupted runs are deleted. Both files are
    first written and synced under hidden ".<name>.*.partial" names. The report of the
    unfinished or contradictory pair found there is then removed and the removal synced, before
    the new sidecar and then the new report are renamed over their stable names. A kill at any
    point therefore leaves either the new pair or a pair without a report, which the next run
    replaces; an old report never sits beside a new sidecar.
    """
    directory = report_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(directory, os.O_RDONLY)
    staged: list[Path] = []
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        if _published_pair(report_path, sidecar_path):
            raise FileExistsError(report_path)
        for path in (sidecar_path, report_path):
            for unfinished in directory.glob(f".{escape(path.name)}.*.partial"):
                unfinished.unlink()
        for path, value in ((sidecar_path, sidecar), (report_path, report)):
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, prefix=f".{path.name}.",
                                             suffix=".partial", delete=False) as stream:
                staged.append(Path(stream.name))
                json.dump(_json_value(value), stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        if os.path.lexists(report_path):
            os.unlink(report_path)
            os.fsync(directory_fd)
        for complete, path in zip(staged, (sidecar_path, report_path), strict=True):
            os.replace(complete, path)
            os.fsync(directory_fd)
        staged.clear()
    finally:
        for leftover in staged:
            leftover.unlink(missing_ok=True)
        os.close(directory_fd)


def main(argv=None) -> None:
    options = parser().parse_args(argv)
    sidecar_path = options.output.with_name(options.output.stem + ".proposed-tuples.json")
    if _published_pair(options.output, sidecar_path):
        raise FileExistsError(options.output)
    report, sidecar = run(options)
    _publish_report_and_sidecar(options.output, sidecar_path, report, sidecar)
    print(options.output)


if __name__ == "__main__":
    main()
