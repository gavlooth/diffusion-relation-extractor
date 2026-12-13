"""Restore checkpoints written before the decision group and the normalised decision readouts."""

import torch

from dre.head.expand_weights import DECISION_LIFTS
from test_batch import model, trainer


def as_written_before_the_decision_group(snapshot):
    """Regroup a snapshot as the earlier rule saved it: the stop readout, clock and revision
    networks in the clipped `network` group while `keep` and `count` stay unclipped. Every
    parameter gets distinct saved moments."""
    groups = snapshot["neural_optimizer"]["param_groups"]
    names = snapshot["neural_parameter_names"]
    auxiliary = next(group for group in groups if group["kind"] == "auxiliary")
    network = next(group for group in groups if group["kind"] == "network")
    moved = ("actions.", "level_clock.", "revision.")
    kept_names, kept_params = [], []
    for name, index in zip(names["auxiliary"], auxiliary["params"], strict=True):
        if name.startswith(moved):
            names["network"].append(name)
            network["params"].append(index)
        else:
            kept_names.append(name)
            kept_params.append(index)
    names["auxiliary"] = kept_names
    auxiliary["params"] = kept_params
    indices = {}
    for group in groups:
        for name, index in zip(names[group["kind"]], group["params"], strict=True):
            indices[name] = index
            value = snapshot["model"][name]
            snapshot["neural_optimizer"]["state"][index] = {
                "step": torch.tensor(float(index + 1)),
                "exp_avg": torch.full_like(value, index + 0.125),
                "exp_avg_sq": torch.full_like(value, index + 0.5),
            }
    return snapshot, indices


def test_decision_networks_leave_the_clip_with_fresh_moments_and_the_keep_network_keeps_its_own():
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    old, indices = as_written_before_the_decision_group(source.snapshot({"loader": "old"}))
    assert target.restore(old) == {"loader": "old"}
    moved = ("actions.", "level_clock.", "revision.")
    for name, parameter in target.model.named_parameters():
        if name.startswith(moved):
            assert parameter not in target.neural.state, name
        elif name in indices:
            for key, value in old["neural_optimizer"]["state"][indices[name]].items():
                assert torch.equal(target.neural.state[parameter][key], value), name
    groups = {group["kind"]: group for group in target.neural.param_groups}
    assert groups["auxiliary"]["clipped"] is False and groups["auxiliary"]["weight_decay"] == 0.0
    assert groups["keep"]["clipped"] is False and groups["keep"]["weight_decay"] == 0.0
    assert groups["network"]["clipped"] is True
    migration = target.checkpoint_upgrade
    assert "actions.readout.output.weight" in migration["adamw"]["moments_reset"]
    assert not any(name.startswith("keep.") for name in migration["adamw"]["moments_reset"])
    assert "left the global gradient clip" in migration["reset_reason"]
    assert migration["circuit"] == {"completed": "retained", "pending": "retained"}
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None


def replace_tensors(snapshot, removed, added):
    """Swap tensors of a snapshot together with their AdamW names; added ones join the auxiliary group."""
    groups = snapshot["neural_optimizer"]["param_groups"]
    names = snapshot["neural_parameter_names"]
    state = snapshot["neural_optimizer"]["state"]
    for group in groups:
        kept = [(name, index) for name, index in zip(names[group["kind"]], group["params"], strict=True)]
        for name, index in kept:
            if name in removed:
                state.pop(index, None)
        kept = [(name, index) for name, index in kept if name not in removed or name in added]
        names[group["kind"]] = [name for name, _ in kept]
        group["params"] = [index for _, index in kept]
    for name in removed:
        del snapshot["model"][name]
    auxiliary = next(group for group in groups if group["kind"] == "auxiliary")
    for name, value in added.items():
        if name not in names["auxiliary"]:
            names["auxiliary"].append(name)
            auxiliary["params"].append(max(index for group in groups for index in group["params"]) + 1)
        snapshot["model"][name] = value


def written_by_unnormalised_readouts(source):
    """A snapshot in the `ec16185c` layout: one-layer scalar lifts and a one-layer next-level lift
    of other widths, a slot query reading only the previous state, wider input matrices with random
    new columns, revision lifts of other widths and a revision readout repeating its raw content."""
    snapshot = source.snapshot({"loader": "old"})
    tensors = snapshot["model"]
    found = source.model
    width = found.document_memory.width
    old = {"actions.readout.slot_query.weight": tensors["actions.readout.slot_query.weight"][:, :width] + 1,
           "actions.readout.next_level_lift.weight": torch.randn(width, 1),
           "actions.readout.next_level_lift.bias": torch.randn(width)}
    for prefix, readout in (("level_clock.readout.", found.level_clock.readout), ("actions.readout.", found.actions.readout)):
        for i, group in enumerate(readout.scalar_groups):
            size = group[0].in_features
            old[f"{prefix}scalar_groups.{i}.weight"] = torch.randn(size + 5, size)
            old[f"{prefix}scalar_groups.{i}.bias"] = torch.randn(size + 5)
    for name in ("level_clock.readout.first.weight", "actions.readout.recurrent.weight_ih"):
        rows, columns = tensors[name].shape
        old[name] = torch.randn(rows, columns + 7)
    revision = found.revision
    old_lifts = 0
    for i, layer in enumerate(revision.widen):
        size, lift = layer[0].in_features, layer[2].out_features + 3
        old_lifts += lift
        old.update({f"revision.widen.{i}.0.weight": torch.randn(lift, size), f"revision.widen.{i}.0.bias": torch.randn(lift),
                    f"revision.widen.{i}.2.weight": torch.randn(lift, lift), f"revision.widen.{i}.2.bias": torch.randn(lift)})
    count = len(revision.content)
    carried = count * revision.hidden + sum(revision.vector_widths[count:])
    scalars = sum(revision.scalar_widths)
    first = tensors["revision.first.weight"]
    rows = first.shape[0]
    old["revision.first.weight"] = torch.cat((first[:, :carried], torch.randn(rows, old_lifts),
                                              torch.randn(rows, count * revision.hidden), first[:, -scalars:]), -1)
    # The current two-layer lifts go; tensors of the same name are replaced by their earlier values.
    removed = {name for name in tensors if name.startswith(DECISION_LIFTS) or name in old}
    replace_tensors(snapshot, removed, old)
    return snapshot, first, carried, scalars


def test_ec16185c_checkpoint_keeps_document_memory_columns_and_restarts_the_lifts():
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    old, revision_first, carried, scalars = written_by_unnormalised_readouts(source)
    saved = {name: value.clone() for name, value in old["model"].items()}
    target.restore(old)
    width = target.model.document_memory.width
    parameters = dict(target.model.named_parameters())
    query = parameters["actions.readout.slot_query.weight"]
    assert torch.equal(query[:, :width], saved["actions.readout.slot_query.weight"])
    assert query[:, width:].eq(0).all()
    for name in ("level_clock.readout.first.weight", "actions.readout.recurrent.weight_ih"):
        assert parameters[name].shape != saved[name].shape
        assert torch.equal(parameters[name][:, :width], saved[name][:, :width])
        assert parameters[name][:, width:].eq(0).all()
    revision = parameters["revision.first.weight"]
    assert torch.equal(revision[:, :carried], revision_first[:, :carried])
    assert revision[:, carried:revision.shape[1] - scalars].eq(0).all()
    assert torch.equal(revision[:, -scalars:], revision_first[:, -scalars:])
    seeded = target.model.fresh_decision_tensors()
    for name, parameter in parameters.items():
        if name.startswith(DECISION_LIFTS):
            assert torch.equal(parameter, seeded[name]), name
            assert parameter not in target.neural.state
    migration = target.checkpoint_upgrade
    assert "actions.readout.next_level_lift.weight" in migration["retired"]
    assert "level_clock.readout.scalar_groups.0.weight" in migration["retired"]
    for name in ("actions.readout.slot_query.weight", "level_clock.readout.first.weight",
                 "actions.readout.recurrent.weight_ih", "revision.first.weight", "revision.widen.0.0.weight"):
        assert name in migration["warm_started"] and parameters[name] not in target.neural.state
    assert "narrower two-layer scalar lifts" in migration["reset_reason"]
    assert "private recurrent" not in migration["reset_reason"]
    for name, parameter in parameters.items():
        if name not in migration["fresh"]:
            assert torch.equal(parameter, saved[name]), name
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None
