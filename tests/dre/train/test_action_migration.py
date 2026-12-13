"""Retire checkpoint stop weights without losing the remaining optimizer history."""

import pytest
import torch

from dre.train.optimizer import FlowUpdate
from test_batch import model, trainer


def stop_snapshot(source, retired):
    snapshot = source.snapshot({"loader": "old"})
    optimizer = snapshot["neural_optimizer"]
    names = snapshot["neural_parameter_names"]
    auxiliary = next(group for group in optimizer["param_groups"] if group["kind"] == "auxiliary")
    next_index = max(index for group in optimizer["param_groups"] for index in group["params"]) + 1
    for index, name in enumerate(retired, next_index):
        snapshot["model"][name] = torch.zeros(1)
        names["auxiliary"].insert(0, name)
        auxiliary["params"].insert(0, index)
    indices = {}
    for group in optimizer["param_groups"]:
        for name, index in zip(names[group["kind"]], group["params"], strict=True):
            indices[name] = index
            value = snapshot["model"][name]
            optimizer["state"][index] = {
                "step": torch.tensor(float(index + 1)),
                "exp_avg": torch.full_like(value, index + 0.125),
                "exp_avg_sq": torch.full_like(value, index + 0.5),
            }
    return snapshot, indices


@pytest.mark.parametrize("retired", [
    ("actions.readout.output.bias", "actions.readout.recurrent.weight_ih"),
    ("actions.count_basis.0.weight", "level_clock.opening_lift.bias"),
    ("trajectory_stop.readout.output.bias",),
])
def test_stop_removal_preserves_adam_history_and_pending_circuit(retired):
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    intrinsic = source.model.chain_circuit.initial, source.model.chain_circuit.transition
    positive = tuple(torch.full_like(value, 3) for value in intrinsic)
    negative = tuple(torch.ones_like(value) for value in intrinsic)
    reach = tuple(torch.full_like(value, 2) for value in intrinsic)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, source.schedule.accumulation_targets), source.step)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, 7), source.step)
    old, indices = stop_snapshot(source, retired)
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
        assert torch.equal(parameter, old["model"][name])
        if name in indices:
            state = old["neural_optimizer"]["state"][indices[name]]
            for key, value in state.items():
                assert torch.equal(target.neural.state[parameter][key], value)
    migration = target.checkpoint_upgrade
    assert set(migration["retired"]) == set(migration["adamw"]["retired"]) == set(retired)
    assert not migration["fresh"]
    assert migration["circuit"] == {"completed": "retained", "pending": "retained"}
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None


@pytest.mark.parametrize("damage", ["unknown weight", "missing readout", "missing moment"])
def test_stop_removal_rejects_bad_snapshot_before_loading_weights(damage):
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    old, indices = stop_snapshot(source, ("actions.readout.output.bias",))
    target_bias = target.model.level_clock.readout.output.bias
    with torch.no_grad():
        target_bias.fill_(42)
    clock_bias = "level_clock.readout.output.bias"
    if damage == "unknown weight":
        old["model"]["unknown.weight"] = torch.zeros_like(target_bias)
        message = "parameter inventory differs"
    elif damage == "missing readout":
        del old["model"][clock_bias]
        message = "parameter inventory differs"
    else:
        del old["neural_optimizer"]["state"][indices[clock_bias]]["exp_avg"]
        message = "incomplete AdamW state"
    with pytest.raises(ValueError, match=message):
        target.restore(old)
    assert torch.all(target_bias == 42)
    assert not target.neural.state
