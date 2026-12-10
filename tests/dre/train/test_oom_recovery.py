"""Allocation retries preserve document draws, gradients and the single optimiser step."""

from dataclasses import replace

import pytest
import torch

from dre.data.packing import query_axis_bucket
from dre.train import update
from test_batch import document, model, trainer


def packed_trainer(own):
    training = trainer(model(), own)
    # The generic tiny fixture has a slot budget below even one query-axis bucket.
    # Here two four-token documents share a row, so retry genuinely changes the physical split.
    slots = training.options["max_slots"] * 2
    training.limits = replace(training.limits, row_slots=slots, max_padded_slots=query_axis_bucket(slots),
                              max_padded_tokens=training.limits.row_tokens)
    return training


def gradients_at_step(training):
    found = {}
    step = training.neural.step

    def record(*args, **kwargs):
        found.update({name: value.grad.detach().clone() for name, value in training.model.named_parameters()
                      if value.grad is not None})
        return step(*args, **kwargs)

    training.neural.step = record
    return found


def compare_updates(expected, actual, expected_gradients, actual_gradients):
    # Packing changes float32 reduction order; compare both the denoising report and all losses.
    assert actual["objective"] == pytest.approx(expected["objective"], rel=2e-4, abs=2e-5)
    assert actual["loss"] == pytest.approx(expected["loss"], rel=2e-4, abs=2e-5)
    assert actual_gradients.keys() == expected_gradients.keys()
    for name in actual_gradients:
        torch.testing.assert_close(actual_gradients[name], expected_gradients[name], atol=2e-5, rtol=2e-4, msg=name)
    keyed = lambda result: {at: (batch["own"][row], batch["soft"][row], batch["levels"][row], batch["slots"][row])
                            for batch in result["microbatches"] for row, at in enumerate(batch["order"])}
    assert keyed(actual).keys() == keyed(expected).keys()
    for at, values in keyed(expected).items():
        # A learned clock's float32 output can differ with the matrix shape, not its random key.
        assert keyed(actual)[at] == pytest.approx(values, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("own", [0., 1.])
@pytest.mark.parametrize("failure", ["forward", "backward", "flows"])
def test_retry_restarts_the_whole_update_with_the_same_draws(monkeypatch, own, failure):
    documents = [document(text) for text in ("abcd", "efgh", "ijkl", "mnop")]
    baseline = packed_trainer(own)
    expected_gradients = gradients_at_step(baseline)
    expected = baseline.update(documents)
    training = packed_trainer(own)
    actual_gradients = gradients_at_step(training)
    original, allocate = update.batch_objective, torch.empty
    calls, failed = [], False
    active = False

    def allocator(*args, **kwargs):
        nonlocal failed
        if active and not failed:
            failed = True
            # Consume a random draw too: retry must restore non-keyed generator state.
            torch.rand(())
            raise torch.OutOfMemoryError("injected allocator failure")
        return allocate(*args, **kwargs)

    def fail_allocation():
        nonlocal active
        active = True
        try:
            torch.empty(())
        finally:
            active = False

    def objective(*args, **kwargs):
        physical = args[2]
        indices = [at for row in physical.placement for at in row]
        calls.append(indices)
        # Fail after a previous microbatch has already accumulated gradients and circuit flows.
        inject = len(calls) == 2
        if inject and failure == "forward":
            fail_allocation()
        found = original(*args, **kwargs)
        if inject and failure == "backward":
            found.loss.register_hook(lambda gradient: (fail_allocation(), gradient)[1])
        if inject and failure == "flows":
            flows = found.flows
            found.flows = lambda: (fail_allocation(), flows())[1]
        return found

    monkeypatch.setattr(torch, "empty", allocator)
    monkeypatch.setattr(update, "batch_objective", objective)
    actual = training.update(documents)
    compare_updates(expected, actual, expected_gradients, actual_gradients)
    assert actual["oom_retries"] == 1 and actual["dropped_documents"] == 0
    assert sorted(map(len, actual["microbatch_split"])) == [1, 1, 2]
    assert calls[0] == calls[2]  # the already-completed first microbatch was recomputed
    assert training.step == baseline.step == 13
    assert training.circuit.pending.documents == baseline.circuit.pending.documents
    for state in training.neural.state.values():
        assert state["step"] == 1
    assert all(value.grad is None for value in training.model.parameters())


def test_single_document_failure_drops_only_that_record_without_rekeying(monkeypatch, caplog):
    documents = [document(text) for text in ("abcd", "efgh", "ijkl")]
    bad = 1
    planner = update.plan_training_batch

    def without_bad(docs, limits, slots):
        selected = [at for at in range(len(docs)) if at != bad]
        return [replace(plan, placement=tuple(tuple(selected[at] for at in row) for row in plan.placement))
                for plan in planner([docs[at] for at in selected], limits, slots)]

    baseline = packed_trainer(0)
    expected_gradients = gradients_at_step(baseline)
    with monkeypatch.context() as patch:
        patch.setattr(update, "plan_training_batch", without_bad)
        expected = baseline.update(documents)
    training = packed_trainer(0)
    actual_gradients = gradients_at_step(training)
    original, allocate = update.batch_objective, torch.full
    active = False

    def objective(*args, **kwargs):
        nonlocal active
        active = any(bad in row for row in args[2].placement)
        try:
            return original(*args, **kwargs)
        finally:
            active = False

    def full(*args, **kwargs):
        if active:
            raise torch.OutOfMemoryError("record does not fit")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(update, "batch_objective", objective)
    monkeypatch.setattr(torch, "full", full)
    actual = training.update(documents)
    compare_updates(expected, actual, expected_gradients, actual_gradients)
    assert actual["documents"] == 2 and actual["dropped_documents"] == 1
    assert actual["oom_retries"] == 2 and actual["oom_dropped_record_ids"] == ["efgh"]
    assert sorted(at for group in actual["microbatch_split"] for at in group) == [0, 2]
    assert "record_id=efgh" in caplog.text
    assert actual["circuit_accumulation"] == expected["circuit_accumulation"]


def test_an_entirely_unallocatable_batch_does_not_step_either_optimizer(monkeypatch):
    training = trainer(model(), 0)
    before = {name: value.detach().clone() for name, value in training.model.named_parameters()}

    def full(*args, **kwargs):
        raise torch.OutOfMemoryError("single document does not fit")

    monkeypatch.setattr(torch, "full", full)
    result = training.update([document()])
    assert result["documents"] == 0 and result["dropped_documents"] == result["oom_retries"] == 1
    assert result["objective"] == result["loss"] == 0 and result["microbatch_split"] == []
    assert training.step == 13 and not training.neural.state and training.circuit.pending is None
    for name, value in training.model.named_parameters():
        assert value.grad is None
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
