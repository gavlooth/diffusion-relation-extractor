"""Restore checkpoints written before the decision group and the normalised decision readouts."""

import torch

from test_batch import model, trainer


def as_written_before_the_decision_group(snapshot):
    """Regroup a snapshot as the earlier rule saved it: the keep network alone in an unclipped `keep`
    group, and the stop readout, clock and revision networks in the clipped `network` group. Every
    parameter gets distinct saved moments."""
    groups = snapshot["neural_optimizer"]["param_groups"]
    names = snapshot["neural_parameter_names"]
    decision = next(group for group in groups if group["kind"] == "decision")
    network = next(group for group in groups if group["kind"] == "network")
    keep = dict(decision, kind="keep", params=[])
    keep_names = []
    for name, index in zip(names.pop("decision"), decision["params"], strict=True):
        if name.startswith("keep."):
            keep_names.append(name)
            keep["params"].append(index)
        else:
            names["network"].append(name)
            network["params"].append(index)
    groups.remove(decision)
    groups.append(keep)
    names["keep"] = keep_names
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
    assert groups["decision"]["clipped"] is False and groups["decision"]["weight_decay"] == 0.0
    assert groups["network"]["clipped"] is True
    migration = target.checkpoint_upgrade
    assert "actions.readout.output.weight" in migration["adamw"]["moments_reset"]
    assert not any(name.startswith("keep.") for name in migration["adamw"]["moments_reset"])
    assert "left the global gradient clip" in migration["reset_reason"]
    assert migration["circuit"] == {"completed": "retained", "pending": "retained"}
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None


def written_by_unnormalised_readouts(source):
    """A snapshot in the layout that fed raw decision blocks: a slot query reading only the previous
    state, random new input columns and a revision readout repeating its raw content blocks."""
    snapshot = source.snapshot({"loader": "old"})
    tensors = snapshot["model"]
    width = source.model.document_memory.width
    query = "actions.readout.slot_query.weight"
    tensors[query] = tensors[query][:, :width] + 1
    for name in ("level_clock.readout.first.weight", "actions.readout.recurrent.weight_ih"):
        tensors[name] = torch.randn_like(tensors[name])
    revision = source.model.revision
    count = len(revision.content)
    repeats = (count * revision.hidden + sum(revision.vector_widths[count:])
               + sum(layer[2].out_features for layer in revision.widen))
    first = tensors["revision.first.weight"]
    tensors["revision.first.weight"] = torch.cat(
        (first[:, :repeats], torch.randn(first.shape[0], count * revision.hidden), first[:, repeats:]), -1)
    return snapshot, first


def test_unnormalised_readout_checkpoint_keeps_document_memory_columns_and_zeroes_the_rest():
    source, target = trainer(model(), own=0), trainer(model(), own=0)
    old, revision_first = written_by_unnormalised_readouts(source)
    saved = {name: value.clone() for name, value in old["model"].items()}
    target.restore(old)
    width = target.model.document_memory.width
    parameters = dict(target.model.named_parameters())
    query = parameters["actions.readout.slot_query.weight"]
    assert torch.equal(query[:, :width], saved["actions.readout.slot_query.weight"])
    assert query[:, width:].eq(0).all()
    for name in ("level_clock.readout.first.weight", "actions.readout.recurrent.weight_ih"):
        assert torch.equal(parameters[name][:, :width], saved[name][:, :width])
        assert parameters[name][:, width:].eq(0).all()
    assert torch.equal(parameters["revision.first.weight"], revision_first)
    migration = target.checkpoint_upgrade
    for name in ("actions.readout.slot_query.weight", "level_clock.readout.first.weight",
                 "actions.readout.recurrent.weight_ih", "revision.first.weight"):
        assert name in migration["warm_started"] and parameters[name] not in target.neural.state
    assert "normalise each input block" in migration["reset_reason"]
    for name, parameter in parameters.items():
        if name not in migration["warm_started"]:
            assert torch.equal(parameter, saved[name]), name
    target.restore(target.snapshot({"loader": "new"}))
    assert target.checkpoint_upgrade is None
