"""Restore a native checkpoint written before the recurrent finish readout."""

import pytest
import torch

from dre.train.optimizer import FlowUpdate
from test_batch import model, trainer


def old_name(name, joint):
    if not joint and name.startswith("actions.readout."):
        return "trajectory_stop." + name.removeprefix("actions.")
    return name


def fresh_action_parameter(name):
    return name.startswith(("actions.readout.recurrent.", "actions.readout.next_level_lift."))


def old_readout_parameters(source, joint):
    width = source.model.document_memory.width
    parameters = {}
    prefix = "actions." if joint else "trajectory_stop."
    layers = {"readout.first": (width, width), "readout.second": (width, width)}
    if joint:
        layers.update({"count_basis.0": (width, 2), "count_basis.2": (width, width),
                       "posterior_lift": (width, width), "count_coefficients": (width, width),
                       "local_coefficients": (3, width)})
        parameters.update({"level_clock.opening_lift.weight": torch.zeros(width, 1),
                           "level_clock.opening_lift.bias": torch.zeros(width)})
    for layer, shape in layers.items():
        parameters[f"{prefix}{layer}.weight"] = torch.zeros(shape)
        parameters[f"{prefix}{layer}.bias"] = torch.zeros(shape[0])
    return parameters


def stop_snapshot(source, joint=False):
    snapshot = source.snapshot({"loader": "old"})
    snapshot["model"] = {old_name(name, joint): value for name, value in snapshot["model"].items()
                         if not fresh_action_parameter(name)}
    indices = {}
    for group in snapshot["neural_optimizer"]["param_groups"]:
        names = snapshot["neural_parameter_names"][group["kind"]]
        retained = [(old_name(name, joint), index) for name, index in zip(names, group["params"], strict=True)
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
    retired = old_readout_parameters(source, joint)
    snapshot["model"].update(retired)
    for name in retired:
        kind = "no_decay" if name.endswith(".bias") else "network"
        group = next(group for group in snapshot["neural_optimizer"]["param_groups"] if group["kind"] == kind)
        position = next(i for i, own in enumerate(snapshot["neural_parameter_names"][kind])
                        if own.startswith(old_name("actions.readout.output.", joint)))
        index = max(index for group in snapshot["neural_optimizer"]["param_groups"] for index in group["params"]) + 1
        snapshot["neural_parameter_names"][kind].insert(position, name)
        group["params"].insert(position, index)
    return snapshot, indices


@pytest.mark.parametrize("joint", [False, True])
def test_action_upgrade_preserves_adam_history_and_pending_circuit(joint):
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    intrinsic = source.model.chain_circuit.initial, source.model.chain_circuit.transition
    positive = tuple(torch.full_like(value, 3) for value in intrinsic)
    negative = tuple(torch.ones_like(value) for value in intrinsic)
    reach = tuple(torch.full_like(value, 2) for value in intrinsic)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, source.schedule.accumulation_targets), source.step)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, 7), source.step)
    old, indices = stop_snapshot(source, joint)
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
        if fresh_action_parameter(name) or name == "actions.readout.output.weight":
            assert parameter not in target.neural.state
        else:
            legacy = old_name(name, joint)
            assert torch.equal(parameter, old["model"][legacy])
            if legacy in indices:
                state = old["neural_optimizer"]["state"][indices[legacy]]
                for key, value in state.items():
                    assert torch.equal(target.neural.state[parameter][key], value)
    migration = target.checkpoint_upgrade
    assert migration["retained"][old_name("actions.readout.output.bias", joint)] == "actions.readout.output.bias"
    assert migration["circuit"] == {"completed": "retained", "pending": "retained"}
    basis = target.model.actions.readout.recurrent.weight_ih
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
        message = "complete prior action readout"
    else:
        del old["neural_optimizer"]["state"][indices[stop_bias]]["exp_avg"]
        message = "incomplete AdamW state"
    with pytest.raises(ValueError, match=message):
        target.restore(old)
    assert torch.all(target_bias == 42)
    assert not target.neural.state
