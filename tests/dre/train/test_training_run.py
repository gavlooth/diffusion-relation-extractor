"""Checkpoint and stop behaviour on a real joined tiny model and a real, cycling data shard."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace

import pytest
import torch

from dre.data.loader import initial_state, training_shards
from dre.model import AVERAGED_SPAN_PARAMETERS, KEEP_SCORE_WEIGHT, RelationExtractor
from dre.train import run, validation
from dre.train.optimizer import FlowUpdate
from test_batch import Tokenizer, document, model, trainer


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def training(tmp_path, monkeypatch):
    # Use the same small heads and character vocabulary as the objective tests, with the
    # production model, update, snapshot and shard loader. No Rust files exist on native resume.
    def small_model(config):
        found = model()
        found.config = config
        return found

    tokenizer = Tokenizer()
    tokenizer.model_sha256, tokenizer.vocab_size = "0" * 64, 32
    monkeypatch.setattr(run, "RelationExtractor", small_model)
    monkeypatch.setattr(run, "Tokenizer", lambda path: tokenizer)
    monkeypatch.setattr(run, "validate", lambda args, options, checkpoint, step, cohort, manifest, identity, stopped:
                        dict(step=step, cohort=cohort, seconds=100))
    found = model()
    found.config["text"] = dict(tokenizer_model_sha256=tokenizer.model_sha256, vocab_size=tokenizer.vocab_size)
    found.config["train"]["max_document_tokens"] = found.encoder.max_tokens
    found.config["output_schemas"][0]["label_mapping"]["redocred:related"] = "related"
    training = trainer(found, own=0)
    training.options.update(accumulation=2, checkpoint_steps=None, checkpoint_minutes=30,
                            steps=training.step + 2, profile_phase_sync=False)
    corpus = tmp_path / "prepared"
    shard = corpus / "redocred/en/train.jsonl"
    shard.parent.mkdir(parents=True)
    records = []
    for text in ("abcd", "efgh", "ijklmn", "opqrstuv", "wxyz"):
        record = document(text).record
        record.update(licence="test", annotation_quality="test", text_origin="test", converter_version="test",
                      relations=[dict(subject=0, object=1, label="redocred:related", evidence=[])])
        for entity in record["entities"]:
            entity["entity_type"] = "ORG"
        records.append(json.dumps(record))
    shard.write_text("\n".join(records) + "\n")
    loader = initial_state(dict(prepared_root=str(corpus), max_tokens=found.encoder.max_tokens,
                                documents_per_batch=1, tokens_per_batch=0, seed=training.seed,
                                train_indefinitely=True, workers=1),
                           list(found.config["ontology"]["labels"]), training_shards(corpus))
    config, options, start = [tmp_path / name for name in ("config.json", "options.json", "start.pt")]
    config.write_text(json.dumps(found.config))
    options.write_text(json.dumps(training.options))
    snapshot = training.snapshot(loader)
    snapshot["options"] = dict(snapshot["options"], eval_interval=100, validation_per_shard=2)
    torch.save(snapshot, start)

    validation_source = tmp_path / "validation-source.jsonl"
    validation_lines = [json.dumps(dict(json.loads(records[0]), id=str(index), split="validation")).encode()
                        for index in range(16)]
    validation_source.write_bytes(b"\n".join(validation_lines) + b"\n")
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps(dict(format="diffusion-step0-cohort-v1", source_file=str(validation_source),
                                      source_sha256=hashlib.sha256(validation_source.read_bytes()).hexdigest(),
                                      records=[dict(id=str(index), source="redocred", language="en", partition="report",
                                                    line_sha256=hashlib.sha256(line).hexdigest())
                                               for index, line in enumerate(validation_lines)])))
    monkeypatch.setattr(validation, "VALIDATION_ROSTER", roster)

    def args(output, device="cpu"):
        if not output.exists():
            output.mkdir()
            shutil.copyfile(start, output / "latest.pt")
        return ["--config", str(config), "--options", str(options), "--weights", "unused", "--resume-state", "unused",
                "--tokenizer", "characters", "--output", str(output), "--device", device]

    return args


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA")])])
def test_resuming_repeats_the_uninterrupted_next_objective(training, tmp_path, device):
    full, split = tmp_path / "full", tmp_path / "split"
    run.main(training(full, device))
    args = training(split, device)
    run.main([*args, "--stop-at-step", "13"])
    assert not (split / "validation.jsonl").exists()
    run.main(args)
    continued = rows(split / "metrics.jsonl")
    assert [(row["step"], row["documents"]) for row in continued] == [(12, 2), (13, 2)]
    assert all(row["oom_retries"] == 0 and row["microbatch_split"] for row in continued)
    for left, right in zip(continued, rows(full / "metrics.jsonl"), strict=True):
        assert left["tokens"] == right["tokens"]
        assert left["objective"] == right["objective"]
        assert left["learning_rates"] == right["learning_rates"]
    snapshot = torch.load(split / "latest.pt", weights_only=False, map_location="cpu")
    assert snapshot["next_step"] == 14 and snapshot["loader"]["emitted_documents"] == 4
    assert not {"eval_interval", "validation_per_shard"} & snapshot["options"].keys()
    if device == "cpu":
        uninterrupted = torch.load(full / "latest.pt", weights_only=False, map_location="cpu")
        for name, value in snapshot["model"].items():
            assert torch.equal(value, uninterrupted["model"][name]), name
        left, right = snapshot["neural_optimizer"], uninterrupted["neural_optimizer"]
        assert left["param_groups"] == right["param_groups"] and left["state"].keys() == right["state"].keys()
        for index, moments in left["state"].items():
            for name, value in moments.items():
                assert torch.equal(value, right["state"][index][name]), (index, name)
        assert torch.equal(snapshot["torch_rng"], uninterrupted["torch_rng"])
    assert [(row["step"], row["cohort"]) for row in rows(full / "validation.jsonl")] == [(13, "quick"), (13, "full")]
    assert [(row["step"], row["cohort"]) for row in rows(split / "validation.jsonl")] == [(14, "quick"), (14, "full")]


def test_native_resume_upgrades_a_saved_five_field_keep_once(training, tmp_path):
    output = tmp_path / "five-field"
    args = training(output)
    latest = output / "latest.pt"
    old = torch.load(latest, weights_only=False)
    weight, bias, sets = ("keep.decision_output.weight", "keep.decision_output.bias",
                          "keep.set_check_first.weight")
    values = old["model"]
    width = values[weight].shape[1]
    values[weight] = torch.arange(5 * width, dtype=torch.float32).reshape(5, width)
    values[bias] = torch.arange(5, dtype=torch.float32)
    values[sets] = torch.arange(width * (width + 5), dtype=torch.float32).reshape(width, width + 5)
    names = old["neural_parameter_names"]
    adam = old["neural_optimizer"]
    reset_ids = set()
    for group in adam["param_groups"]:
        for name, index in zip(names[group["kind"]], group["params"], strict=True):
            adam["state"][index] = dict(step=torch.tensor(float(index + 1)),
                                        exp_avg=torch.full_like(values[name], index + 0.125),
                                        exp_avg_sq=torch.full_like(values[name], index + 0.5))
            if name in (weight, bias, sets):
                reset_ids.add(index)
    torch.save(old, latest)
    args = [*args, "--stop-at-step", str(old["next_step"])]
    run.main(args)
    upgraded = torch.load(latest, weights_only=False)
    assert upgraded["next_step"] == old["next_step"]
    assert torch.equal(upgraded["torch_rng"], old["torch_rng"])
    assert upgraded["loader"]["emitted_documents"] == old["loader"]["emitted_documents"]
    assert torch.equal(upgraded["model"][weight], values[weight][[0, 1, 3]])
    assert torch.equal(upgraded["model"][bias], values[bias][[0, 1, 3]])
    old_mask, new_mask = torch.tensor([1., 1., 1., 0., 0.]), torch.tensor([1., 1., 0.])
    assert torch.equal(upgraded["model"][sets][:, -3:] @ new_mask, values[sets][:, -5:] @ old_mask)
    for name in values.keys() - {weight, bias, sets}:
        assert torch.equal(upgraded["model"][name], values[name]), name
    upgraded_adam = upgraded["neural_optimizer"]
    assert upgraded_adam["param_groups"] == adam["param_groups"]
    assert upgraded_adam["state"].keys() == adam["state"].keys() - reset_ids
    for index, moments in upgraded_adam["state"].items():
        for name, value in moments.items():
            assert torch.equal(value, adam["state"][index][name]), (index, name)
    assert upgraded["migration"]["warm_started"] == sorted((weight, bias, sets))
    assert upgraded["migration"]["adamw"]["fresh"] == sorted((weight, bias, sets))
    saved = latest.read_bytes()
    run.main(args)
    assert latest.read_bytes() == saved


def test_native_resume_migrates_keyed_end_weights_and_adamw_by_name():
    source_model, target_model = model(), model()
    before = torch.nn.Module()
    for name in sorted(AVERAGED_SPAN_PARAMETERS):
        before.register_parameter(name.rsplit(".", 1)[-1], torch.nn.Parameter(torch.ones(2)))
    source_model.span_band = before
    wide = source_model.keep.widen_first[1]
    source_model.keep.widen_first[1] = torch.nn.Linear(wide.in_features - 2, wide.out_features)
    source, target = trainer(source_model, own=0), trainer(target_model, own=0)
    kept = "keep.decision_output.bias"
    old_parameters, new_parameters = map(lambda found: dict(found.named_parameters()), (source_model, target_model))
    for name in AVERAGED_SPAN_PARAMETERS | {KEEP_SCORE_WEIGHT, kept}:
        old_parameters[name].grad = torch.ones_like(old_parameters[name])
    source.neural.step()
    target.restore(source.snapshot({}))
    assert target.checkpoint_upgrade["adamw"] == {
        "fresh": sorted([KEEP_SCORE_WEIGHT, "span_band.tail"]),
        "retired": sorted(AVERAGED_SPAN_PARAMETERS | {KEEP_SCORE_WEIGHT}),
        "retained": {kept: kept}, "moments_reset": [],
    }
    inputs = new_parameters[KEEP_SCORE_WEIGHT].detach()
    torch.testing.assert_close(inputs[:, :-2], old_parameters[KEEP_SCORE_WEIGHT].detach())
    assert not inputs[:, -2:].count_nonzero() and not new_parameters["span_band.tail"].count_nonzero()
    for name in (KEEP_SCORE_WEIGHT, "span_band.tail"):
        assert new_parameters[name] not in target.neural.state
    for key, value in source.neural.state[old_parameters[kept]].items():
        torch.testing.assert_close(target.neural.state[new_parameters[kept]][key], value)


def test_restart_resumes_after_completed_memory_retry(training, tmp_path, monkeypatch):
    output = tmp_path / "restart"
    args = training(output)
    update = run.Trainer.update

    def trigger_once(self, documents):
        result = update(self, documents)
        if result["step"] == 12:
            result["oom_retries"] = 1
        return result

    monkeypatch.setattr(run.Trainer, "update", trigger_once)
    with pytest.raises(SystemExit) as error:
        run.main(args)
    assert error.value.code == 75
    assert not (output / "STOP").exists()
    run.main(args)
    first, second = rows(output / "metrics.jsonl")
    assert first["restart_reason"] and "restart_reason" not in second
    assert [first["step"], second["step"]] == [12, 13]
    assert torch.load(output / "latest.pt", weights_only=False)["loader"]["emitted_documents"] == 4


def test_incomplete_update_cannot_request_restart():
    batch = dict(documents=2, logical_documents=2, order=[0, 0])
    with pytest.raises(RuntimeError, match="exactly once"):
        run.check_update(dict(documents=2, microbatches=[batch], oom_retries=1), 2)


@pytest.mark.parametrize("stop", ["file", "signal"])
def test_stop_during_update_saves_that_update_without_starting_another(training, tmp_path, monkeypatch, stop):
    output = tmp_path / "stopped"
    update = run.Trainer.update

    def request_then_finish(self, documents):
        if stop == "file":
            (output / "STOP").touch()
        else:
            signal.raise_signal(signal.SIGTERM)
        return update(self, documents)

    monkeypatch.setattr(run.Trainer, "update", request_then_finish)
    previous = signal.getsignal(signal.SIGTERM)
    run.main(training(output))
    assert signal.getsignal(signal.SIGTERM) == previous
    assert [row["step"] for row in rows(output / "metrics.jsonl")] == [12]
    assert not (output / "validation.jsonl").exists()
    snapshot = torch.load(output / "latest.pt", weights_only=False)
    assert snapshot["next_step"] == 13 and snapshot["loader"]["emitted_documents"] == 2


def test_stop_after_quick_validation_skips_full_validation(training, tmp_path, monkeypatch):
    output = tmp_path / "stopped_between_cohorts"

    def finish_validation(args, options, checkpoint, step, cohort, manifest, identity, stopped):
        (output / "STOP").touch()
        return dict(step=step, cohort=cohort, seconds=100)

    monkeypatch.setattr(run, "validate", finish_validation)
    run.main(training(output))
    assert [row["step"] for row in rows(output / "metrics.jsonl")] == [12]
    assert [(row["step"], row["cohort"]) for row in rows(output / "validation.jsonl")] == [(13, "quick")]


def test_native_resume_rejects_a_changed_roster_before_drawing(training, tmp_path):
    output = tmp_path / "roster-changed"
    args = training(output)
    run.main([*args, "--stop-at-step", "13"])
    roster_file = validation.VALIDATION_ROSTER
    roster = json.loads(roster_file.read_text())
    roster["records"][8] = roster["records"].pop()
    roster_file.write_text(json.dumps(roster))
    with pytest.raises(ValueError, match="validation identity differs"):
        run.main(args)
    assert [row["step"] for row in rows(output / "metrics.jsonl")] == [12]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("model_sha256", "1" * 64, "tokenizer model sha256 differs"),
    ("vocab_size", 33, "tokenizer vocab size differs"),
])
def test_native_resume_rejects_a_different_tokenizer_before_drawing(training, tmp_path, field, value, message):
    output = tmp_path / "tokenizer-changed"
    args = training(output)
    tokenizer = run.Tokenizer("characters")
    setattr(tokenizer, field, value)
    with pytest.raises(ValueError, match=message):
        run.main(args)
    assert not (output / "metrics.jsonl").exists()


@pytest.mark.parametrize("pending_reason", [None, "the circuit loss changed"])
def test_migration_preserves_adam_history_by_name_and_starts_fresh_entries_at_zero(tmp_path, pending_reason):
    source_model, target_model = model(), model()
    source_model.extra = torch.nn.ParameterList([torch.nn.Parameter(torch.full((2,), value)) for value in (3., 7.)])
    target_model.extra = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(2)) for _ in range(2)])
    source_model.keep.decision_output = torch.nn.Linear(source_model.keep.width, 7)
    source, target = trainer(source_model, own=0), trainer(target_model, own=0)
    source.empty_extra_weight, target.empty_extra_weight = 2.5, None
    old_params, params = dict(source.model.named_parameters()), dict(target.model.named_parameters())
    fresh = ["keep.initial", "keep.decision_output.weight", "keep.decision_output.bias"]
    for i, name in enumerate([*fresh, "extra.0", "extra.1", "denoiser.head_norm.weight"], 1):
        parameter = old_params[name]
        for _ in range(i):
            parameter.grad = torch.full_like(parameter, float(i))
            source.neural.step()
            source.neural.zero_grad()
    intrinsic = (source.model.chain_circuit.initial, source.model.chain_circuit.transition)
    positive = tuple(torch.full_like(value, 3) for value in intrinsic)
    negative = tuple(torch.ones_like(value) for value in intrinsic)
    reach = tuple(torch.full_like(value, 2) for value in intrinsic)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, source.schedule.accumulation_targets), source.step)
    source.circuit.accumulate(FlowUpdate(positive, negative, reach, 1, 7), source.step)
    loader = {"byte_offset": 21}
    old = source.snapshot(loader)
    kept = {name: name for name in old_params.keys() - set(fresh)}
    kept.update({"extra.0": "extra.1", "extra.1": "extra.0"})
    plan = {"retained": kept, "retired": fresh, "fresh": fresh,
            "reset_reason": "the keep output's units and initial-state meaning changed"}
    if pending_reason is not None:
        plan["pending_circuit_reset_reason"] = pending_reason
    unchanged = {name: params[name].detach().clone() for name in fresh}
    torch.rand(3)
    migration = run.migrate(target, old, [], (), plan)
    assert torch.equal(torch.get_rng_state(), old["torch_rng"])
    # A migration starts a new run configuration: training takes the weight from the loader, not the old run.
    assert old["empty_extra_weight"] == 2.5 and target.empty_extra_weight is None
    assert target.circuit.steps == source.circuit.steps == 1
    for channel, values in source.circuit.momentum.items():
        for before, after in zip(values, target.circuit.momentum[channel], strict=True):
            assert torch.equal(before, after)
    if pending_reason is None:
        assert target.circuit.pending.targets == source.circuit.pending.targets == 7
        for channel in ("positive", "negative", "reach"):
            for before, after in zip(getattr(source.circuit.pending, channel),
                                     getattr(target.circuit.pending, channel), strict=True):
                assert torch.equal(before, after)
    else:
        assert target.circuit.pending is None and source.circuit.pending.targets == 7
        assert migration["circuit"]["reason"] == pending_reason
    for name in ("extra.0", "extra.1", "denoiser.head_norm.weight"):
        parameter = params[kept[name]]
        assert torch.equal(parameter, old_params[name])
        before, after = source.neural.state[old_params[name]], target.neural.state[parameter]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(after[key], before[key])
    reference = torch.optim.AdamW([torch.nn.Parameter(value.clone()) for value in unchanged.values()],
                                 lr=target.schedule.settings["learning_rate"], weight_decay=0)
    for name, reference_parameter in zip(fresh, reference.param_groups[0]["params"], strict=True):
        assert params[name] not in target.neural.state
        assert torch.equal(params[name], unchanged[name])
        params[name].grad = torch.full_like(params[name], 0.25)
        reference_parameter.grad = params[name].grad.clone()
    target.neural.step()
    reference.step()
    for name, reference_parameter in zip(fresh, reference.param_groups[0]["params"], strict=True):
        assert torch.equal(params[name], reference_parameter)
        assert target.neural.state[params[name]]["step"].item() == 1
    run.save_checkpoint(tmp_path / "migrated.pt", target, SimpleNamespace(snapshot=lambda: loader), {}, migration)
    snapshot = torch.load(tmp_path / "migrated.pt", weights_only=False)
    assert snapshot["migration"]["reset_reason"] == plan["reset_reason"]
    assert snapshot["migration"]["adamw"] == {
        "retained": {name: kept[name] for name in ("extra.0", "extra.1", "denoiser.head_norm.weight")},
        "fresh": sorted(fresh), "retired": sorted(fresh), "moments_reset": [],
    }
    with pytest.raises(ValueError, match="migration inventory"):
        run.migrate(target, old, [], (), dict(plan, retired=[]))


def test_migration_warm_starts_paired_keep_from_the_live_five_field_weights():
    source_model, target_model = model(), model()
    width = source_model.keep.width
    source_model.keep.decision_output = torch.nn.Linear(width, 5)
    source_model.keep.set_check_first = torch.nn.Linear(width + 5, width)
    source, target = trainer(source_model, own=0), trainer(target_model, own=0)
    names = {"keep.decision_output.weight", "keep.decision_output.bias", "keep.set_check_first.weight"}
    source_params = dict(source_model.named_parameters())
    for name in names:
        source_params[name].grad = torch.ones_like(source_params[name])
    source.neural.step()
    old = source.snapshot({})
    plan = {"retained": {name: name for name in old["model"] if name not in names},
            "retired": sorted(names), "fresh": sorted(names), "reset_reason": "the two pointer fields now share a keep"}
    record = run.migrate(target, old, [], (), plan)
    state = torch.arange(width, dtype=torch.float32)
    old_logits = source_model.keep.decision_output(state)
    torch.testing.assert_close(target_model.keep.decision_output(state), old_logits[[0, 1, 3]])
    for old_mask, new_mask in (([1., 1., 1., 0., 0.], [1., 1., 0.]), ([0., 0., 0., 1., 1.], [0., 0., 1.])):
        before = source_model.keep.set_check_first(torch.cat((state, torch.tensor(old_mask))))
        after = target_model.keep.set_check_first(torch.cat((state, torch.tensor(new_mask))))
        torch.testing.assert_close(after, before)
    params = dict(target_model.named_parameters())
    assert all(params[name] not in target.neural.state for name in names)
    assert record["warm_started"] == sorted(names)


def test_allocation_retry_is_written_to_metrics(training, tmp_path, monkeypatch):
    import dre.train.update as update
    from dataclasses import replace
    from dre.data.packing import query_axis_bucket

    planner = update.plan_training_batch

    def packed(documents, limits, slots):
        capacity = slots * len(documents)
        return planner(documents, replace(limits, row_slots=capacity,
                                          max_padded_slots=query_axis_bucket(capacity)), slots)

    monkeypatch.setattr(update, "plan_training_batch", packed)

    original, allocate = update.batch_objective, torch.full
    active = False
    failed = False

    def objective(*args, **kwargs):
        nonlocal active
        physical = args[2]
        active = sum(map(len, physical.placement)) > 1
        try:
            return original(*args, **kwargs)
        finally:
            active = False

    def full(*args, **kwargs):
        nonlocal failed
        if active and not failed:
            failed = True
            raise torch.OutOfMemoryError("injected allocation failure")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(update, "batch_objective", objective)
    monkeypatch.setattr(torch, "full", full)
    output = tmp_path / "retried"
    run.main([*training(output), "--stop-at-step", "13"])
    row, = rows(output / "metrics.jsonl")
    assert row["oom_retries"] == 1
    assert sorted(row["microbatch_split"]) == [[0], [1]]


def test_single_document_oom_does_not_commit_the_loader_cursor(training, tmp_path, monkeypatch):
    from dre.train import update

    output = tmp_path / "refused"
    args = [*training(output), "--stop-at-step", "13"]
    latest = output / "latest.pt"
    before = latest.read_bytes()
    original = update.batch_objective
    refused, replayed = [], []

    def fail(model, documents, physical, *args, **kwargs):
        refused.extend(documents[index].record["id"] for row in physical.placement for index in row)
        raise torch.OutOfMemoryError("single document does not fit")

    def record(model, documents, physical, *args, **kwargs):
        replayed.extend(documents[index].record["id"] for row in physical.placement for index in row)
        return original(model, documents, physical, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(update, "batch_objective", fail)
        with pytest.raises(torch.OutOfMemoryError, match="single document does not fit"):
            run.main(args)
    failed, = refused
    assert latest.read_bytes() == before and not (output / "metrics.jsonl").exists()
    monkeypatch.setattr(update, "batch_objective", record)
    run.main(args)
    assert replayed[0] == failed and len(replayed) == 2
    checkpoint = torch.load(latest, weights_only=False)
    assert checkpoint["next_step"] == 13 and checkpoint["loader"]["emitted_documents"] == 2


def test_interrupted_checkpoint_write_preserves_previous_snapshot(training, tmp_path, monkeypatch):
    output = tmp_path / "failed_save"
    args = training(output)
    latest = output / "latest.pt"
    before = latest.read_bytes()

    def broken_save(snapshot, stream):
        stream.write(b"unfinished")
        stream.flush()
        assert latest.read_bytes() == before
        raise OSError("disk write failed")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="disk write failed"):
        run.main([*args, "--stop-at-step", "13"])
    assert latest.read_bytes() == before
    assert set(output.iterdir()) == {latest, output / "metrics.jsonl"}


def test_checkpoint_pruning_keeps_two_latest_and_preserves_best_across_prunes(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    loader = SimpleNamespace(snapshot=lambda: {"emitted": 1})

    def fake_trainer(step):
        return SimpleNamespace(step=step, snapshot=lambda l: {"next_step": step, "loader": l})

    def full_row(step, f1, series="s1"):
        return {
            "step": step, "cohort": "full", "validation_series": series,
            "cohort_sha256": "c", "trusted_inventory_sha256": "t",
            "paired_first_last": {"terminal": {"f1": f1, "rematched_gold_log_p": -7.0, "fixed_target_gold_log_p": -9.0}},
        }

    # Save 4 steps; step 2 achieves the best full F1 (0.35), while quick F1 (0.99) is ignored.
    run.save_retained_checkpoint(output, fake_trainer(10), loader, {}, None)
    assert run.update_best_checkpoint(output, output / "latest.pt", full_row(10, 0.25))

    run.save_retained_checkpoint(output, fake_trainer(20), loader, {}, None)
    assert run.update_best_checkpoint(output, output / "latest.pt", full_row(20, 0.35))
    assert not run.update_best_checkpoint(output, output / "latest.pt", {**full_row(20, 0.99), "cohort": "quick"})

    run.save_retained_checkpoint(output, fake_trainer(30), loader, {}, None)
    assert not run.update_best_checkpoint(output, output / "latest.pt", full_row(30, 0.30))

    run.save_retained_checkpoint(output, fake_trainer(40), loader, {}, None)
    assert not run.update_best_checkpoint(output, output / "latest.pt", full_row(40, 0.32))

    # Only step-30.pt and step-40.pt remain among numbered checkpoints; latest.pt == step 40; best.pt == step 20.
    step_files = sorted(p.name for p in output.glob("step-*.pt"))
    assert step_files == ["step-30.pt", "step-40.pt"]
    assert torch.load(output / "latest.pt", weights_only=False)["next_step"] == 40
    assert torch.load(output / "best.pt", weights_only=False)["next_step"] == 20
    assert json.loads((output / "best.json").read_text())["f1"] == pytest.approx(0.35)

    # A new best at step 50 promotes best.pt and prunes step-30.pt.
    run.save_retained_checkpoint(output, fake_trainer(50), loader, {}, None)
    assert run.update_best_checkpoint(output, output / "latest.pt", full_row(50, 0.41))
    assert sorted(p.name for p in output.glob("step-*.pt")) == ["step-40.pt", "step-50.pt"]
    assert torch.load(output / "best.pt", weights_only=False)["next_step"] == 50
    assert json.loads((output / "best.json").read_text())["f1"] == pytest.approx(0.41)


SAVED_LOADER = SimpleNamespace(snapshot=lambda: {"emitted": 1})


def saving_trainer(step, line="first line"):
    return SimpleNamespace(step=step, snapshot=lambda loader: {"next_step": step, "line": line, "loader": loader})


def step_files(output):
    return sorted(int(path.name.removeprefix("step-").removesuffix(".pt")) for path in output.glob("step-*.pt"))


def saved(path):
    snapshot = torch.load(path, weights_only=False)
    return snapshot["next_step"], snapshot["line"]


def promoted_row(step, f1):
    return {"step": step, "cohort": "full", "validation_series": "s1", "paired_first_last": {"terminal": {"f1": f1}}}


def test_rollback_below_both_retained_steps_keeps_the_resumed_save_and_the_new_save(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    for step, f1 in ((10, 0.1), (20, 0.5), (30, 0.2), (40, 0.3), (50, 0.4)):
        run.save_retained_checkpoint(output, saving_trainer(step), SAVED_LOADER, {}, None)
        run.update_best_checkpoint(output, output / "latest.pt", promoted_row(step, f1))
    assert step_files(output) == [40, 50]
    # Training resumes from best.pt, step 20, below both retained steps; its own step file was removed.
    run._link_replace(output / "best.pt", output / "latest.pt")
    run.save_retained_checkpoint(output, saving_trainer(21, "after rollback"), SAVED_LOADER, {}, None)
    assert step_files(output) == [20, 21]
    assert (output / "step-20.pt").samefile(output / "best.pt")
    assert (output / "latest.pt").samefile(output / "step-21.pt")
    assert saved(output / "latest.pt") == (21, "after rollback")
    run.save_retained_checkpoint(output, saving_trainer(22, "after rollback"), SAVED_LOADER, {}, None)
    assert step_files(output) == [21, 22]
    assert saved(output / "latest.pt") == (22, "after rollback")
    assert saved(output / "best.pt") == (20, "first line")
    # Training state goes back to step 80 while latest.pt still names step 100; then step 80 is saved again.
    run.save_retained_checkpoint(output, saving_trainer(100, "before second rollback"), SAVED_LOADER, {}, None)
    run.save_retained_checkpoint(output, saving_trainer(80, "second rollback"), SAVED_LOADER, {}, None)
    assert step_files(output) == [80, 100]
    run.save_retained_checkpoint(output, saving_trainer(80, "repeat"), SAVED_LOADER, {}, None)
    assert step_files(output) == [80, 100]
    assert saved(output / "step-100.pt") == (100, "before second rollback")
    assert saved(output / "latest.pt") == (80, "repeat")
    assert (output / "latest.pt").samefile(output / "step-80.pt")


def test_previous_latest_save_is_kept_when_it_is_not_the_highest_step(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    for step in (40, 50):
        run.save_retained_checkpoint(output, saving_trainer(step), SAVED_LOADER, {}, None)
    run._link_replace(output / "step-40.pt", output / "latest.pt")
    run.save_retained_checkpoint(output, saving_trainer(41, "after rollback"), SAVED_LOADER, {}, None)
    assert step_files(output) == [40, 41]
    assert saved(output / "step-40.pt") == (40, "first line")
    assert (output / "latest.pt").samefile(output / "step-41.pt")


def test_same_step_replacement_keeps_the_earlier_retained_save_and_removes_leftovers(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    for step in (20, 30):
        run.save_retained_checkpoint(output, saving_trainer(step), SAVED_LOADER, {}, None)
    # Leftover step files from an older run and from before a rollback, written before the retained saves.
    for step in (10, 50):
        torch.save({"next_step": step, "line": "leftover"}, output / f"step-{step}.pt")
        os.utime(output / f"step-{step}.pt", ns=(step, step))
    run.save_retained_checkpoint(output, saving_trainer(30, "replacement"), SAVED_LOADER, {}, None)
    assert step_files(output) == [20, 30]
    assert saved(output / "step-20.pt") == (20, "first line")
    assert saved(output / "step-30.pt") == (30, "replacement")
    assert (output / "latest.pt").samefile(output / "step-30.pt")


def test_latest_without_a_step_file_is_kept_under_its_step(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    torch.save({"next_step": 12, "line": "before step files"}, output / "latest.pt")
    run.save_retained_checkpoint(output, saving_trainer(13), SAVED_LOADER, {}, None)
    assert step_files(output) == [12, 13]
    assert saved(output / "step-12.pt") == (12, "before step files")
    assert (output / "latest.pt").samefile(output / "step-13.pt")


def test_latest_without_a_step_file_saved_again_at_its_step_keeps_the_newest_leftover(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    torch.save({"next_step": 12, "line": "before step files"}, output / "latest.pt")
    # Leftovers: step 50 written long ago, step 11 written later; save time decides, not step.
    for step, written in ((50, 1_000), (11, 2_000)):
        torch.save({"next_step": step, "line": "leftover"}, output / f"step-{step}.pt")
        os.utime(output / f"step-{step}.pt", ns=(written, written))
    run.save_retained_checkpoint(output, saving_trainer(12, "replacement"), SAVED_LOADER, {}, None)
    assert step_files(output) == [11, 12]
    assert saved(output / "step-12.pt") == (12, "replacement")
    assert saved(output / "latest.pt") == (12, "replacement")
    assert (output / "latest.pt").samefile(output / "step-12.pt")


def test_training_resumes_through_latest_after_a_rollback_and_keeps_both_saves(training, tmp_path):
    output = tmp_path / "rollback"
    args = [*training(output), "--stop-at-step", "13"]
    # The fixture copies the start snapshot in as latest.pt without a step file.
    run.main(args)
    assert step_files(output) == [12, 13]
    assert torch.load(output / "step-12.pt", weights_only=False)["next_step"] == 12
    run._link_replace(output / "step-12.pt", output / "latest.pt")
    run.main(args)
    assert step_files(output) == [12, 13]
    assert torch.load(output / "step-12.pt", weights_only=False)["next_step"] == 12
    assert (output / "latest.pt").samefile(output / "step-13.pt")
    assert torch.load(output / "latest.pt", weights_only=False)["next_step"] == 13
    first, again = rows(output / "metrics.jsonl")
    assert first["step"] == again["step"] == 12
    assert first["objective"] == again["objective"] and first["tokens"] == again["tokens"]


def microbatch_empty_weights(path):
    return [batch["empty_extra_weight"] for row in rows(path) for batch in row["microbatches"]]


def loader_weight_from_drawn_documents(monkeypatch):
    # Like the real estimate, it needs drawn documents; its value moves with the documents emitted so far.
    def estimate(loader):
        if loader.drawn_documents() == 0:
            raise ValueError("the complete-document probability needs drawn documents")
        return 1.0 + loader.state["emitted_documents"]

    monkeypatch.setattr(run.Loader, "empty_extra_weight", estimate)


def empty_weight_sources(capsys):
    return [json.loads(line)["source"] for line in capsys.readouterr().out.splitlines()
            if line.startswith('{"kind": "empty_extra_weight"')]


def test_fresh_run_takes_the_empty_extra_weight_after_its_first_batch_and_resumes_keep_it(training, tmp_path,
                                                                                         monkeypatch, capsys):
    loader_weight_from_drawn_documents(monkeypatch)
    monkeypatch.setattr(RelationExtractor, "load_rust", lambda self, path: None)
    reference, output = tmp_path / "reference", tmp_path / "fresh"
    run.main([*training(reference), "--stop-at-step", "13"])
    output.mkdir()
    args = training(output)
    start = torch.load(tmp_path / "start.pt", weights_only=False)
    assert sum(position["documents"] for position in start["loader"]["positions"]) == 0
    resume = tmp_path / "resume.json"
    resume.write_text(json.dumps({"loader": start["loader"], "packing": start["packing"], "rng_seed": start["seed"],
                                  "total_steps": start["total_steps"], "next_step": start["next_step"]}))
    args[args.index("--resume-state") + 1] = str(resume)
    capsys.readouterr()
    run.main([*args, "--stop-at-step", "13"])
    snapshot = torch.load(output / "latest.pt", weights_only=False)
    # Taken after the first logical batch of two documents, with no further draw.
    assert snapshot["empty_extra_weight"] == 3.0 and snapshot["loader"]["emitted_documents"] == 2
    first, = rows(output / "metrics.jsonl")
    assert first["tokens"] == rows(reference / "metrics.jsonl")[0]["tokens"]
    run.main(args)
    assert set(microbatch_empty_weights(output / "metrics.jsonl")) == {3.0}
    assert empty_weight_sources(capsys) == ["loader at new run, after the first batch this run drew", "snapshot"]


def test_an_older_snapshot_with_drawn_documents_takes_the_loader_weight_before_drawing(training, tmp_path,
                                                                                       monkeypatch, capsys):
    output = tmp_path / "older"
    args = training(output)
    run.main([*args, "--stop-at-step", "13"])
    loader_weight_from_drawn_documents(monkeypatch)
    older = torch.load(output / "latest.pt", weights_only=False)
    assert older["loader"]["emitted_documents"] == 2
    del older["empty_extra_weight"]
    torch.save(older, output / "latest.pt")
    capsys.readouterr()
    run.main(args)
    snapshot = torch.load(output / "latest.pt", weights_only=False)
    assert snapshot["empty_extra_weight"] == 3.0 and snapshot["loader"]["emitted_documents"] == 4
    assert microbatch_empty_weights(output / "metrics.jsonl")[-1] == 3.0
    assert empty_weight_sources(capsys) == ["loader at this resume; the snapshot predates the stored weight"]


def test_an_update_refuses_an_unset_empty_extra_weight():
    unset = trainer(model(), own=0)
    unset.empty_extra_weight = None
    with pytest.raises(ValueError, match="EMPTY extra weight is unset"):
        unset.update([document("abcd")])
