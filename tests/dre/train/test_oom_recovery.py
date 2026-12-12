"""Allocation retries preserve document draws, gradients and the single optimiser step."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from dre.data.packing import query_axis_bucket
from dre.encoder.encoder import Encoder, EncoderSettings
from dre.encoder.schedule import OperatorKind
from dre.layout import RelationDefinitionChunkLayout
from dre.train import update
from test_batch import document, model, trainer


def packed_trainer(found, own):
    training = trainer(found, own)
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

@pytest.mark.parametrize("retry", [False, True])
def test_relation_replay_matches_retained_dropout_gradient(monkeypatch, retry):
    documents = [document("abcd"), document("efgh")]
    with torch.random.fork_rng(devices=[]):
        found = model().train()
        settings = EncoderSettings.from_rust(found.config)
        found.encoder = Encoder(replace(
            settings, blocks=((OperatorKind.GRASSMANN, {"width": 4, "rank": 3, "offsets": (1,)}),),
            max_tokens=32, early_bank_after_block=1,
        ))
        gate = found.encoder.backbone.blocks[0].operator.output_gate
        with torch.no_grad():
            gate.fill_(0.5)
        training = packed_trainer(found, 0)
        chunk, = training.relation_chunks
        assert isinstance(chunk[3], RelationDefinitionChunkLayout)
        adjoint = torch.tensor([[0.08, -0.02, 0.04, -0.01], [0.03, 0.05, -0.03, 0.01],
                                [-0.06, 0.02, -0.07, 0.04]])
        names = ("encoder.backbone.blocks.0.operator.output_gate", "relation_definitions.pool.weight")
        initial = torch.get_rng_state()
        reference = update.encode_relation_chunk(found, chunk)
        expected = torch.autograd.grad(reference, (gate, found.relation_definitions.pool.weight), adjoint)
        reference = reference.detach()
        for _ in documents:
            torch.rand(())
        expected_rng = torch.get_rng_state()

        def objective(model, documents, physical, relations, options, *, logical_documents, **kwargs):
            torch.testing.assert_close(relations, reference)
            count = sum(map(len, physical.placement))
            for _ in range(count):
                torch.rand(())  # Intervening draws, as from a train-mode source encoder.
            loss = (relations * adjoint).sum() * (count / logical_documents)
            return SimpleNamespace(loss=loss, flows=lambda: None, terms=SimpleNamespace(per_document=loss),
                                   metrics=dict(slots=[0], own=[False] * count, rollout_calls=[0] * count,
                                                first_stop_decisions=0, first_stops=0, action_probe=None))

        failed = False

        def fail_replay(_pool, _inputs, _output):
            nonlocal failed
            if retry and torch.is_grad_enabled() and not failed:
                failed = True
                raise torch.OutOfMemoryError("injected after definition dropout")

        monkeypatch.setattr(update, "batch_objective", objective)
        actual = gradients_at_step(training)
        torch.set_rng_state(initial)
        with found.relation_definitions.register_forward_hook(fail_replay):
            result = training.update(documents)
        assert result["oom_retries"] == int(retry)
        for name, grad in zip(names, expected, strict=True):
            assert torch.count_nonzero(grad)
            torch.testing.assert_close(actual[name], grad, atol=1e-8, rtol=1e-6,
                                       msg=lambda message: f"{name}: {message}")
        assert torch.equal(torch.get_rng_state(), expected_rng)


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
    baseline = packed_trainer(model(), own)
    expected_gradients = gradients_at_step(baseline)
    expected = baseline.update(documents)
    training = packed_trainer(model(), own)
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
    assert actual["oom_retries"] == 1
    assert sorted(map(len, actual["microbatch_split"])) == [1, 1, 2]
    assert calls[0] == calls[2]  # the already-completed first microbatch was recomputed
    assert training.step == baseline.step == 13
    assert training.circuit.pending.documents == baseline.circuit.pending.documents
    for state in training.neural.state.values():
        assert state["step"] == 1
    assert all(value.grad is None for value in training.model.parameters())


def test_single_document_refusal_aborts_the_whole_update(monkeypatch):
    documents = [document(text) for text in ("abcd", "efgh", "ijkl")]
    training = packed_trainer(model(), 0)
    # There is already live Adam and circuit state from an earlier successful update.
    training.update(documents)
    before = {name: value.detach().clone() for name, value in training.model.named_parameters()}
    steps = {parameter: state["step"].clone() for parameter, state in training.neural.state.items()}
    pending = training.circuit.pending
    pending_targets = pending.targets
    start = training.step
    rng = torch.get_rng_state()
    original = update.batch_objective
    attempts = []

    def objective(*args, **kwargs):
        indices = [at for row in args[2].placement for at in row]
        attempts.append(indices)
        if 1 in indices:
            torch.rand(())
            raise torch.OutOfMemoryError("record does not fit")
        return original(*args, **kwargs)

    monkeypatch.setattr(update, "batch_objective", objective)
    with pytest.raises(torch.OutOfMemoryError, match=r"record_id=efgh.*record does not fit"):
        training.update(documents)
    assert len(attempts[0]) > 1 and attempts[-1] == [1]
    assert [0] in attempts  # A retry had already accumulated gradients before failing.
    assert training.step == start and training.circuit.pending is pending and pending.targets == pending_targets
    assert torch.equal(torch.get_rng_state(), rng)
    assert steps.keys() == training.neural.state.keys()
    for parameter, step in steps.items():
        torch.testing.assert_close(training.neural.state[parameter]["step"], step, atol=0, rtol=0)
    for name, value in training.model.named_parameters():
        assert value.grad is None
        torch.testing.assert_close(value, before[name], atol=0, rtol=0, msg=name)


def test_shared_allocation_refusal_does_not_discard_documents_to_retry(monkeypatch):
    training = packed_trainer(model(), 0)
    attempts = 0

    def encode(*args):
        nonlocal attempts
        attempts += 1
        raise torch.OutOfMemoryError("definitions do not fit")

    monkeypatch.setattr(update, "encode_relation_chunk", encode)
    with pytest.raises(torch.OutOfMemoryError, match=r"outside a training microbatch.*definitions do not fit"):
        training.update([document("abcd"), document("efgh")])
    assert attempts == 2 and training.step == 12  # One split, then nothing can be made smaller.
    assert not training.neural.state and training.circuit.pending is None
