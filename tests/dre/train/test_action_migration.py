"""Restore a native checkpoint written before the joint opening actions."""

import pytest
import torch

from dre.train.optimizer import FlowUpdate
from test_batch import model, trainer


def old_name(name):
    if name.startswith("actions.readout."):
        return "trajectory_stop." + name.removeprefix("actions.")
    return name


def fresh_action_parameter(name):
    return (name.startswith("actions.") and not name.startswith("actions.readout.")
            or name.startswith("level_clock.opening_lift."))


def stop_snapshot(source):
    snapshot = source.snapshot({"loader": "old"})
    snapshot["model"] = {old_name(name): value for name, value in snapshot["model"].items()
                         if not fresh_action_parameter(name)}
    indices = {}
    for group in snapshot["neural_optimizer"]["param_groups"]:
        names = snapshot["neural_parameter_names"][group["kind"]]
        retained = [(old_name(name), index) for name, index in zip(names, group["params"], strict=True)
                    if not fresh_action_parameter(name)]
        snapshot["neural_parameter_names"][group["kind"]] = [name for name, _ in retained]
        group["params"] = [index for _, index in retained]
        for name, index in retained:
            indices[name] = index
            value = snapshot["model"][name]
            snapshot["neural_optimizer"]["state"][index] = {
                "step": torch.tensor(float(index + 1)),
                "exp_avg": torch.full_like(value, index + 0.125),
                "exp_avg_sq": torch.full_like(value, index + 0.5),
            }
    return snapshot, indices


@pytest.mark.parametrize("recorded_names", [False, True])
def test_action_upgrade_preserves_adam_history_and_pending_circuit(recorded_names):
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    intrinsic = source.model.chain_circuit.initial, source.model.chain_circuit.transition
    positive = tuple(torch.full_like(value, 3) for value in intrinsic)
    negative = tuple(torch.ones_like(value) for value in intrinsic)
    reach = tuple(torch.full_like(value, 2) for value in intrinsic)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, source.schedule.accumulation_targets), source.step)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, 7), source.step)
    old, indices = stop_snapshot(source)
    if not recorded_names:
        old.pop("neural_parameter_names")

    with torch.no_grad():
        target.model.level_clock.opening_lift.weight.fill_(42)
    torch.rand(3)
    assert target.restore(old) == {"loader": "old"}
    assert torch.equal(torch.get_rng_state(), old["torch_rng"])
    assert target.step == source.step
    assert target.circuit.steps == source.circuit.steps == 1
    assert target.circuit.pending.targets == source.circuit.pending.targets == 7
    for name in ("positive", "negative", "reach"):
        for before, after in zip(getattr(source.circuit.pending, name), getattr(target.circuit.pending, name), strict=True):
            assert torch.equal(before, after)
    for name, values in source.circuit.momentum.items():
        for before, after in zip(values, target.circuit.momentum[name], strict=True):
            assert torch.equal(before, after)

    for name, parameter in target.model.named_parameters():
        if fresh_action_parameter(name):
            assert parameter not in target.neural.state
            if not name.startswith("actions.count_basis."):
                assert torch.count_nonzero(parameter) == 0
        else:
            legacy = old_name(name)
            assert torch.equal(parameter, old["model"][legacy])
            if legacy in indices:
                state = old["neural_optimizer"]["state"][indices[legacy]]
                for key, value in state.items():
                    assert torch.equal(target.neural.state[parameter][key], value)
    migration = target.checkpoint_upgrade
    assert migration["retained"]["trajectory_stop.readout.output.bias"] == "actions.readout.output.bias"
    assert migration["circuit"] == {"completed": "retained", "pending": "retained"}
    basis = target.model.actions.count_basis[0].weight
    expected_basis = basis.detach().clone()
    with torch.no_grad():
        basis.zero_()
    torch.rand(3)
    target.restore(old)
    assert torch.equal(basis, expected_basis)
    assert torch.equal(torch.get_rng_state(), old["torch_rng"])
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None


@pytest.mark.parametrize("damage", ["mixed layouts", "missing readout", "missing moment"])
def test_action_upgrade_rejects_bad_snapshot_before_loading_weights(damage):
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    old, indices = stop_snapshot(source)
    target_bias = target.model.actions.readout.output.bias
    with torch.no_grad():
        target_bias.fill_(42)
    stop_bias = "trajectory_stop.readout.output.bias"
    if damage == "mixed layouts":
        old["model"]["actions.readout.output.bias"] = torch.zeros_like(target_bias)
        message = "mixes action layouts"
    elif damage == "missing readout":
        del old["model"][stop_bias]
        message = "complete stop readout"
    else:
        del old["neural_optimizer"]["state"][indices[stop_bias]]["exp_avg"]
        message = "incomplete AdamW state"
    with pytest.raises(ValueError, match=message):
        target.restore(old)
    assert torch.all(target_bias == 42)
    assert not target.neural.state
