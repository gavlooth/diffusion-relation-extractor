import pytest

from dre.train.validation import WAIT_PER_COST, ValidationSchedule, validation_cohorts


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
