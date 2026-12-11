"""Checkpoint and stop behaviour on a real joined tiny model and a real, cycling data shard."""

import hashlib
import json
from pathlib import Path
import shutil
import signal

import pytest
import torch

from dre.data.loader import initial_state, training_shards
from dre.train import run, validation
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
    assert [(row["step"], row["cohort"]) for row in rows(full / "validation.jsonl")] == [(13, "quick"), (13, "full")]
    assert [(row["step"], row["cohort"]) for row in rows(split / "validation.jsonl")] == [(14, "quick"), (14, "full")]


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


def test_migration_follows_the_explicit_mapping_and_leaves_same_name_fresh_weights_intact(capsys):
    class Blocks(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(1)) for _ in range(2)])

    old = {"model": {"blocks.0": torch.tensor([3.]), "blocks.1": torch.tensor([7.])},
           "next_step": 13, "seed": 7, "loader": {"byte_offset": 21}}
    plan = {"retained": {"blocks.0": "blocks.1"}, "retired": ["blocks.1"], "fresh": ["blocks.0"],
            "reset_reason": "the block's objective changed"}
    model = Blocks()
    state = run.migrate(model, old, [], ("blocks.0",), {}, plan)
    assert model.blocks[0].item() == 0 and model.blocks[1].item() == 3
    assert state["next_step"] == 13 and state["loader"]["byte_offset"] == 21
    assert state["migration"]["reset_reason"] == "the block's objective changed"
    assert json.loads(capsys.readouterr().out)["fresh"] == ["blocks.0"]
    with pytest.raises(ValueError, match="migration inventory"):
        run.migrate(Blocks(), old, [], ("blocks.0",), {}, dict(plan, retired=[]))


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
