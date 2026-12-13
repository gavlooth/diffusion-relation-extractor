import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from dre.extract.readout import new_step, step_report
from dre.train import validation
from dre.train.validation import WAIT_PER_COST, ValidationSchedule, paired_quality, validation_cohorts


def test_first_validation_is_due_for_both_cohorts_unless_stopping():
    schedule = ValidationSchedule(clock=lambda: 800)
    assert schedule.due(stopped=True) == ()
    assert schedule.due(stopped=False) == ("quick", "full")


@pytest.mark.parametrize("quick_seconds,full_seconds", [(8, 40), (13, 61)])
def test_cohorts_wait_their_multiple_of_their_own_last_duration(quick_seconds, full_seconds):
    now = 800
    schedule = ValidationSchedule(clock=lambda: now)
    now += quick_seconds
    schedule.record("quick", quick_seconds)
    quick_due = now + WAIT_PER_COST["quick"] * quick_seconds
    now += full_seconds
    schedule.record("full", full_seconds)
    full_due = now + WAIT_PER_COST["full"] * full_seconds
    now = quick_due - 1
    assert schedule.due(stopped=False) == ()
    now = quick_due
    assert schedule.due(stopped=False) == ("quick",)
    now = full_due - 1
    schedule.record("quick", 1)
    assert schedule.due(stopped=False) == ()
    now = full_due
    assert schedule.due(stopped=False) == ("full",)
    now = full_due + WAIT_PER_COST["quick"] - 1
    assert schedule.due(stopped=False) == ("quick", "full")
    assert schedule.due(stopped=True) == ()


def test_full_extends_the_original_quick_cohort_in_frozen_hash_order():
    cohorts = validation_cohorts()
    quick, full = cohorts["quick"]["records"], cohorts["full"]["records"]
    assert [row["id"] for row in quick] == ["Çağlar Söyüncü", "Robert K. Huntington", "Ali Akbar Moradi"]
    assert full[:3] == quick
    assert len(full) == len({row["id"] for row in full}) == 15
    assert full == sorted(full, key=lambda row: row["key"])
    assert full[-1]["id"] == "Ages of consent in Oceania"
    assert cohorts["quick"]["seed"] == cohorts["full"]["seed"] == "H107-decision-set-v1"
    assert validation_cohorts() == cohorts


def test_paired_validation_preserves_judged_coverage_and_gold_denominators():
    def endpoint(counts, fixed, rematched, unjudged):
        step = new_step()
        step.update(counts=counts, reference_targets=12, labelled_facts=fixed, rematched_assigned=rematched,
                    right_slots=counts[0], wrong_slots=counts[1], unjudged_slots=unjudged,
                    rematched_missing_targets=fixed - rematched, gold_likelihood_unavailable_documents=1)
        row = step_report(step)
        return dict(row, f1_ci95=None, fixed_target_gold_log_p_ci95=None, rematched_gold_log_p_ci95=None,
                    paired_fixed_targets=4, paired_rematched_targets=2)

    pair = dict(first=endpoint([2, 1, 10], 4, 3, 5), terminal=endpoint([4, 2, 8], 4, 2, 6),
                documents_left_out=0, differences=dict.fromkeys(("f1", "fixed_target_gold_log_p", "rematched_gold_log_p")))
    summary = paired_quality(pair, "first")
    first, terminal = summary["first"], summary["terminal"]
    assert (first["judged_emitted_facts"], first["unjudged_emitted_facts"]) == (3, 5)
    assert (terminal["judged_emitted_facts"], terminal["unjudged_emitted_facts"]) == (6, 6)
    assert (first["reference_targets"], first["labelled_facts"], first["rematched_assigned"]) == (12, 4, 3)
    assert (terminal["reference_targets"], terminal["labelled_facts"], terminal["rematched_assigned"]) == (12, 4, 2)
    assert (first["rematched_missing_targets"], terminal["rematched_missing_targets"]) == (1, 2)
    assert first["paired_rematched_targets"] == terminal["paired_rematched_targets"] == 2
    assert terminal["gold_likelihood_unavailable_documents"] == 1


@pytest.mark.parametrize("matched", [True, False])
def test_validation_rows_attest_actual_trusted_scoring_coverage(tmp_path, monkeypatch, matched):
    coverage = dict(recall=dict(documents=["one", "two"], true_positives=0, missed=3),
                    exhaustive_precision=dict(documents=["one"], true_positives=0, false_positives=0))
    identity = dict(roster_sha256="roster", trusted_inventory_sha256="inventory", cohorts={
        "quick": dict(cohort_sha256="cohort", documents=2, trusted_records=[["one-hash", 3]])
    })
    seen = "one-hash" if matched else "two-hash"
    diffusion = dict(trusted_intersection={"redocred": {"record_hashes_and_counts": [[seen, 3]]}},
                     paired_first_last=None, paired_settled_terminal=None)
    documents = [dict(id="one", diffusion=dict(trajectories=[dict(calls=2, exit="natural_stop", capacity_reached=False),
                                                               dict(calls=6, exit="call_cap", capacity_reached=True)])),
                 dict(id="two", diffusion=dict(trajectories=[]))]
    report = dict(cohort=dict(sha256="cohort"), trusted_inventory_sha256="inventory", evaluator_sha256="evaluator",
                  modes={"proposed_entities": dict(overall=dict(diffusion=diffusion), documents_evaluated=2,
                                                   documents=documents,
                                                   recall_and_exhaustive_precision=coverage)}, memory={})

    @contextmanager
    def completed(command, **kwargs):
        assert command[command.index("--max-calls") + 1] == "6"
        Path(command[command.index("--output") + 1]).write_text(json.dumps(report))
        yield SimpleNamespace(returncode=0, communicate=lambda **kwargs: (None, None))

    monkeypatch.setattr(validation.subprocess, "Popen", completed)
    args = SimpleNamespace(output=tmp_path, tokenizer="unused", device="cpu", memory_fraction=0)
    row = validation.validate(args, dict(max_slots=1, max_calls=320, max_training_calls=6), tmp_path / "latest.pt", 17, "quick", {},
                              identity, lambda: False)
    assert (row["step"], row["cohort"], row["cohort_sha256"], row["roster_sha256"]) == (17, "quick", "cohort", "roster")
    if matched:
        assert row["refinement"] == dict(trajectories=2, calls=8, mean_calls_per_trajectory=4, max_calls=6, capacity_reached=1, call_limit=6,
                                         exits={"natural_stop": 1, "call_cap": 1},
                                         calls_per_document=[dict(id="one", calls=[2, 6]), dict(id="two", calls=[])])
        assert row["trusted_scoring_documents"] == 1
        assert row["scoring_coverage"] == coverage and "error" not in row
    else:
        assert row["trusted_scoring_documents"] is None
        assert "different cohort or trusted coverage" in row["error"]
        assert row["scoring_coverage"] is None and "paired_first_last" not in row
