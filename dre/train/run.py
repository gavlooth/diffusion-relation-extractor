"""Continue relation extraction training. The first update from Rust weights uses fresh moments.

Once OUTPUT/latest.pt exists, both optimisers, the random generators and the loader resume from
that trusted Python checkpoint, not from the Rust files. A five-field keep network is
upgraded to paired keeps on native resume; its three changed tensors start fresh AdamW
history, and the next snapshot records the upgrade. OUTPUT/STOP or SIGTERM requests a
checkpoint after the current update. Remove STOP before restarting. Each snapshot stores the EMPTY
extra objective weight the run trains with and a resume restores it; a new run, a migration, or a
resume of a snapshot written before the weight was stored takes it from the loader, after the first
batch is drawn when the loader state has drawn no document yet. Training metrics use the
step passed to the objective and schedule; validation labels the checkpoint by its next step.

`--migrate-from PLAN.json` starts a new output directory from a Python checkpoint of an older
architecture. The plan names the `checkpoint` (relative to the plan file or absolute), maps
`retained` parameter names from old to new, and lists `retired` old and `fresh` new names.
Fresh parameters start with their warm-start or overlay values and no AdamW history;
the plan's `reset_reason` explains the retired and fresh entries. The migration from
five field keeps to three joint keep units warm-starts the three changed tensors
from the source checkpoint; list them as both retired and fresh. Retained AdamW moments and
step clocks, the absolute step, loader, seed and random streams carry over. If the loss changed,
`pending_circuit_reset_reason` explains why unfinished circuit flow cannot carry over.
"""

import argparse
from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
import re
import signal
import tempfile
import time

import torch

from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.loader import Loader
from dre.data.packing import PackingLimits
from dre.data.tokenizer import Tokenizer, check_tokenizer
from dre.model import RelationExtractor
from dre.train.negatives import CheckedNegatives
from dre.train.optimizer import INTRINSIC_PARAMETERS, migrate_adamw
from dre.train.update import Trainer
from dre.train.validation import (ValidationSchedule, check_validation_resume, validate, validation_cohorts,
                                  validation_identity)


def append_row(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


#: Owner retention policy (2026-12-14): keep the 2 newest step checkpoints plus best.pt; the two
#: are the newest save and the save `latest.pt` named before it (`save_retained_checkpoint`).
_STEP_CHECKPOINT = re.compile(r"^step-(\d+)\.pt$")


def save_checkpoint(path, trainer, loader, identity, migration):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            snapshot = trainer.snapshot(loader.snapshot())
            snapshot["validation_identity"] = identity
            if migration is not None:
                snapshot["migration"] = migration
            torch.save(snapshot, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _link_replace(source: Path, target: Path) -> None:
    """Atomically point `target` at `source` via a same-directory hardlink (zero extra disk copy)."""
    temporary = Path(tempfile.mktemp(dir=target.parent, prefix=target.name + ".link."))
    try:
        os.link(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _step_file_linked_to(output: Path, checkpoint: Path) -> Path | None:
    """The `step-*.pt` file that is the same file (hardlink) as `checkpoint`, if any."""
    if not checkpoint.is_file():
        return None
    identity = checkpoint.stat()
    for entry in output.iterdir():
        if _STEP_CHECKPOINT.match(entry.name) and entry.is_file() and os.path.samestat(entry.stat(), identity):
            return entry
    return None


def save_retained_checkpoint(output: Path, trainer, loader, identity, migration) -> Path:
    """Save `step-<next_step>.pt`, point `latest.pt` at it, keep the save before it, remove other step files.

    The save before is the one `latest.pt` named, found by file identity rather than step number, so it
    survives when training resumed from a lower step (a rollback). When `latest.pt` has no `step-*.pt`
    hardlink (a directory written before step checkpoints, or `latest.pt` copied in by hand), it is first
    linked as `step-<its next_step>.pt`. When the new save replaced that save's own step file (same step),
    the save before is the most recently written other step file, whatever its step; after an earlier
    retained save that is the one other file kept then. Each write and link replaces its target
    atomically, in the order new save, previous save's step name, `latest.pt`, removals, so `latest.pt`
    names a complete save at every point of a failure. `best.pt` stays untouched.
    """
    latest = output / "latest.pt"
    step_path = output / f"step-{trainer.step}.pt"
    previous = _step_file_linked_to(output, latest)
    save_checkpoint(step_path, trainer, loader, identity, migration)
    if previous is None and latest.is_file():
        saved_step = torch.load(latest, weights_only=False, mmap=True, map_location="cpu")["next_step"]
        previous = output / f"step-{saved_step}.pt"
        if previous != step_path:
            _link_replace(latest, previous)
    _link_replace(step_path, latest)
    others = [entry for entry in output.iterdir()
              if _STEP_CHECKPOINT.match(entry.name) and entry.is_file() and entry != step_path]
    if previous == step_path:
        previous = max(others, key=lambda entry: entry.stat().st_mtime_ns, default=None)
    for entry in others:
        if entry != previous:
            entry.unlink(missing_ok=True)
    return step_path


def update_best_checkpoint(output: Path, checkpoint: Path, row: dict) -> bool:
    """Promote `checkpoint` to `best.pt` + `best.json` when a `full` validation row sets a new best terminal F1."""
    if row.get("cohort") != "full" or "error" in row:
        return False
    paired = row.get("paired_first_last")
    if not isinstance(paired, dict) or not isinstance(paired.get("terminal"), dict):
        return False
    terminal = paired["terminal"]
    f1 = terminal.get("f1")
    if not isinstance(f1, (int, float)) or not math.isfinite(f1):
        return False
    best_pt = output / "best.pt"
    best_meta = output / "best.json"
    series = row.get("validation_series")
    if best_pt.is_file() and best_meta.is_file():
        try:
            previous = json.loads(best_meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = None
        if (isinstance(previous, dict) and previous.get("validation_series") == series
                and isinstance(previous.get("f1"), (int, float)) and f1 <= previous["f1"]):
            return False
    _link_replace(checkpoint, best_pt)
    _write_json_atomic(best_meta, {
        "step": row["step"],
        "cohort": row["cohort"],
        "f1": f1,
        "rematched_gold_log_p": terminal.get("rematched_gold_log_p"),
        "fixed_target_gold_log_p": terminal.get("fixed_target_gold_log_p"),
        "validation_series": series,
        "cohort_sha256": row.get("cohort_sha256"),
        "trusted_inventory_sha256": row.get("trusted_inventory_sha256"),
    })
    return True


@contextmanager
def stop_requested(output):
    requested = False

    def on_term(signum, frame):
        nonlocal requested
        requested = True

    previous = signal.signal(signal.SIGTERM, on_term)
    stop = output / "STOP"
    try:
        yield lambda: requested or stop.exists()
    finally:
        signal.signal(signal.SIGTERM, previous)


def remove_old_validation_options(options):
    # Older options files and native snapshots recorded the retired update-based schedule.
    for key in ("eval_interval", "validation_per_shard"):
        options.pop(key, None)


def migrate(trainer, old, overlays, initialized, plan):
    """Migrate weights and optimiser histories using the explicitly retained names."""
    from dre.extract.run import load_overlays

    model = trainer.model
    old_parameters = old["model"]
    parameters = dict(model.named_parameters())
    kept = plan["retained"]
    retired, fresh = set(plan["retired"]), set(plan["fresh"])
    targets = set(kept.values())
    if (retired & kept.keys() or fresh & targets or kept.keys() | retired != old_parameters.keys()
            or targets | fresh != parameters.keys() or len(targets) != len(kept)
            or len(retired) != len(plan["retired"]) or len(fresh) != len(plan["fresh"])):
        raise ValueError("migration inventory must classify every old and new parameter exactly once")
    reason = plan["reset_reason"].strip()
    if not reason:
        raise ValueError("migration must record why parameters are retired or fresh")
    for source, target in kept.items():
        if old_parameters[source].shape != parameters[target].shape:
            raise ValueError(f"migration inventory maps tensors of different shapes: {source} -> {target}")
        if old_parameters[source].dtype != parameters[target].dtype:
            raise ValueError(f"migration inventory maps tensors of different dtypes: {source} -> {target}")
    pending_reason = plan.get("pending_circuit_reset_reason")
    if pending_reason is not None and not pending_reason.strip():
        raise ValueError("migration must record why unfinished circuit flow is reset")
    warm_start = model.checkpoint_keep_upgrade(old_parameters)
    if not warm_start.keys() <= retired & fresh:
        raise ValueError("the pointer-pair keep migration must retire and refresh its changed tensors")
    with torch.no_grad():
        for source, target in kept.items():
            parameters[target].copy_(old_parameters[source])
        for name, value in warm_start.items():
            parameters[name].copy_(value)
    loaded = load_overlays(model, overlays, fresh.intersection(initialized).union(warm_start))
    adamw = migrate_adamw(model, trainer.neural, old, kept, retired, fresh)
    if all(kept.get(name) == name for name in INTRINSIC_PARAMETERS):
        circuit = old["circuit_optimizer"]
        if pending_reason is not None:
            circuit = dict(circuit, pending=None)
        trainer.restore_circuit(circuit)
        circuit_report = dict(completed="retained", pending="reset" if pending_reason is not None else "retained")
        if pending_reason is not None:
            circuit_report["reason"] = pending_reason
    else:
        circuit_report = dict(completed="reset", pending="reset", reason="the intrinsic circuit parameters changed")
    trainer.restore_rng(old)
    migration = dict(retained=kept, retired=sorted(retired), fresh=sorted(fresh), overlays=loaded,
                     adamw=adamw, circuit=circuit_report, reset_reason=reason, source_step=old["next_step"])
    if warm_start:
        migration["warm_started"] = sorted(warm_start.keys() - {name for item in loaded for name in item["parameters"]})
    print(json.dumps(dict(kind="migration", **migration), separators=(",", ":")), flush=True)
    return migration


def check_update(result, expected):
    batches = result["microbatches"]
    if (result["documents"] != expected or result.get("dropped_documents", 0)
            or any(batch["logical_documents"] != expected or batch["documents"] != len(batch["order"])
                   for batch in batches)
            or sorted(i for batch in batches for i in batch["order"]) != list(range(expected))):
        raise RuntimeError("update did not process every document exactly once")
    if result["oom_retries"]:
        return "memory retry completed"
    return None


def train(args, stopped):
    latest = args.output / "latest.pt"
    options = json.loads(args.options.read_text())
    remove_old_validation_options(options)
    config = json.loads(args.config.read_text())
    tokenizer = Tokenizer(args.tokenizer)
    check_tokenizer(tokenizer, config)
    resuming = latest.is_file()
    state = torch.load(latest, weights_only=False, mmap=True, map_location="cpu") if resuming else json.loads(
        args.resume_state.read_text())
    old = plan = None
    if resuming:
        if args.migrate_from is not None:
            raise ValueError("migration requires a new output directory without latest.pt")
        remove_old_validation_options(state["options"])
        check_tokenizer(tokenizer, state["config"])
        seed = state["seed"]
    elif args.migrate_from is not None:
        plan = json.loads(args.migrate_from.read_text())
        old = torch.load(args.migrate_from.parent / plan["checkpoint"], weights_only=False, mmap=True, map_location="cpu")
        check_tokenizer(tokenizer, old["config"])
        seed = old["seed"]
    else:
        seed = state["rng_seed"]
    labels = native_label_indices(config)
    trusted = TrustedFacts(options["trusted_inventory"], labels) if options.get("trusted_inventory") else None
    if trusted is not None and trusted.sha256 != options["trusted_inventory_sha256"]:
        raise ValueError("the trusted inventory differs from the one the options record")
    cohorts = validation_cohorts()
    identity = validation_identity(cohorts, config, trusted)
    validation_log = args.output / "validation.jsonl"
    if resuming:
        check_validation_resume(state, identity)
        if "validation_identity" not in state and validation_log.is_file():
            print(json.dumps(dict(kind="validation_series_started",
                                  reason="the previous checkpoint did not record validation coverage")), flush=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device.index)
    torch.manual_seed(seed)
    model = RelationExtractor(config).to(device)
    if not resuming:
        report = model.load_rust(args.weights)
    next_step = state["next_step"] if old is None else old["next_step"]
    migration = state.get("migration")
    preparer = DocumentPreparer(tokenizer, labels, config["train"]["max_document_tokens"], trusted)
    checked = options.get("checked_training_negatives")
    negatives = None if checked is None else CheckedNegatives(checked["path"], checked["sha256"], config)
    source_state = state if old is None else old
    trainer = Trainer(model, tokenizer, options, PackingLimits(**source_state["packing"]),
                      source_state["total_steps"], next_step, seed, negatives,
                      profile=options["profile_phase_sync"])
    upgraded = False
    if resuming:
        loader_state = trainer.restore(state)
        if trainer.checkpoint_upgrade is not None:
            migration = trainer.checkpoint_upgrade
            upgraded = True
            print(json.dumps(dict(kind="migration", **migration), separators=(",", ":")), flush=True)
    elif old is not None:
        migration = migrate(trainer, old, args.overlay, report.initialized, plan)
        loader_state = old["loader"]
        del old
    else:
        loader_state = state["loader"]
    if loader_state["labels"] != config["ontology"]["labels"]:
        raise ValueError("loader label order differs from the model config")
    del state

    def stopping():
        return stopped() or (args.stop_at_step is not None and trainer.step >= args.stop_at_step)

    schedule = ValidationSchedule()
    with closing(Loader(loader_state, preparer)) as loader:
        del loader_state
        source = ("loader at this resume; the snapshot predates the stored weight" if resuming
                  else "loader at migration" if migration is not None else "loader at new run")

        def take_empty_extra_weight_from_loader(source):
            trainer.empty_extra_weight = loader.empty_extra_weight()
            print(json.dumps(dict(kind="empty_extra_weight", value=trainer.empty_extra_weight, source=source)),
                  flush=True)

        if trainer.empty_extra_weight is not None:
            print(json.dumps(dict(kind="empty_extra_weight", value=trainer.empty_extra_weight, source="snapshot")),
                  flush=True)
        elif loader.drawn_documents() > 0:
            take_empty_extra_weight_from_loader(source)
        # A loader state that has drawn nothing shows its draw mix only after the first batch below draws.
        saved_step = trainer.step if resuming and not upgraded else None
        saved_at = time.monotonic()
        while (options["train_indefinitely"] or trainer.step < options["steps"]) and not stopping():
            documents = []
            for _ in range(options["accumulation"]):
                batch = loader.next_batch()
                if not batch:
                    break
                documents.extend(batch)
            if not documents:
                break
            if trainer.empty_extra_weight is None:
                take_empty_extra_weight_from_loader(source + ", after the first batch this run drew")
            result = trainer.update(documents)
            restart = check_update(result, len(documents))
            if restart:
                result["restart_reason"] = restart
            append_row(args.output / "metrics.jsonl", result)
            if restart:
                save_retained_checkpoint(args.output, trainer, loader, identity, migration)
                if not stopping() and (options["train_indefinitely"] or trainer.step < options["steps"]):
                    print(json.dumps(dict(kind="restart", reason=restart, next_step=trainer.step)), flush=True)
                    raise SystemExit(os.EX_TEMPFAIL)
                return
            interval = options.get("checkpoint_steps")
            due = schedule.due(stopped=stopping())
            if (due or (interval and trainer.step % interval == 0)
                    or time.monotonic() - saved_at >= options["checkpoint_minutes"] * 60):
                save_retained_checkpoint(args.output, trainer, loader, identity, migration)
                saved_step, saved_at = trainer.step, time.monotonic()
            for name in due:
                if stopping():
                    break
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                row = validate(args, options, latest, trainer.step, name, cohorts[name], identity, stopping)
                if row is not None:
                    schedule.record(name, row["seconds"])
                    append_row(validation_log, row)
                    update_best_checkpoint(args.output, latest, row)
        if saved_step != trainer.step:
            save_retained_checkpoint(args.output, trainer, loader, identity, migration)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "weights", "resume-state", "options", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--migrate-from", type=Path, help="migration plan JSON with an explicit parameter inventory")
    parser.add_argument("--overlay", nargs="+", type=Path, default=[], help="fitted tensors for the new parts (with --migrate-from)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=0.4, help="share of the GPU this process may hold")
    parser.add_argument("--stop-at-step", type=int, help="checkpoint and exit before this absolute update step")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    with stop_requested(args.output) as stopped:
        train(args, stopped)


if __name__ == "__main__":
    main()
