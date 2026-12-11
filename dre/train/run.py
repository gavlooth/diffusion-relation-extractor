"""Continue relation extraction training. The first update from Rust weights uses fresh moments.

Once OUTPUT/latest.pt exists, both optimisers, the random generators and the loader resume from
that trusted Python checkpoint, not from the Rust files. OUTPUT/STOP or SIGTERM requests a
checkpoint after the current update. Remove STOP before restarting. Training metrics use the
step passed to the objective and schedule; validation labels the checkpoint by its next step.

`--migrate-from CHECKPOINT` starts a new output directory from a Python checkpoint of an older
architecture: the Rust warm start provides every parameter, `--overlay` files seed the new parts,
then each parameter with the same name and shape in the checkpoint's model is copied over them
(initialized parameters stay as seeded). The step and loader come from the checkpoint; moments are fresh.
"""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import signal
import tempfile
import time

import torch

from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.loader import Loader
from dre.data.packing import PackingLimits
from dre.data.tokenizer import Tokenizer
from dre.model import RelationExtractor
from dre.train.negatives import CheckedNegatives
from dre.train.update import Trainer
from dre.train.validation import ValidationSchedule, validate, validation_cohorts


def append_row(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def save_checkpoint(path, trainer, loader):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(trainer.snapshot(loader.snapshot()), stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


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


def migrate(model, old, overlays, initialized, resume_state):
    """Seed the new parts from overlays, copy every other parameter the checkpoint has at the same shape; return the continuation state."""
    from dre.extract.run import load_overlays
    loaded = load_overlays(model, overlays, initialized)
    seeded = {name for item in loaded for name in item["parameters"]}
    old_parameters = old["model"]
    copied, reshaped = 0, []
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in seeded or name not in old_parameters:
                continue
            if old_parameters[name].shape != parameter.shape:
                reshaped.append(name)
                continue
            parameter.copy_(old_parameters[name])
            copied += 1
    print(json.dumps(dict(kind="migration", copied=copied, seeded=len(seeded), reshaped=reshaped,
                          overlays=[{key: item[key] for key in ("path", "sha256")} for item in loaded],
                          next_step=old["next_step"]), separators=(",", ":")), flush=True)
    return {**resume_state, "next_step": old["next_step"], "rng_seed": old["seed"], "loader": old["loader"]}


def train(args, stopped):
    latest = args.output / "latest.pt"
    options = json.loads(args.options.read_text())
    remove_old_validation_options(options)
    config = json.loads(args.config.read_text())
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device.index)
    resuming = latest.is_file()
    state = torch.load(latest, weights_only=False, mmap=True, map_location="cpu") if resuming else json.loads(
        args.resume_state.read_text())
    if resuming:
        remove_old_validation_options(state["options"])
    seed = state["seed" if resuming else "rng_seed"]
    torch.manual_seed(seed)
    tokenizer = Tokenizer(args.tokenizer)
    model = RelationExtractor(config).to(device)
    if not resuming:
        report = model.load_rust(args.weights)
        if args.migrate_from is not None:
            old = torch.load(args.migrate_from, weights_only=False, mmap=True, map_location="cpu")
            state = migrate(model, old, args.overlay, report.initialized, state)
            seed = state["rng_seed"]
    labels = native_label_indices(config)
    trusted = TrustedFacts(options["trusted_inventory"], labels) if options.get("trusted_inventory") else None
    if trusted is not None and trusted.sha256 != options["trusted_inventory_sha256"]:
        raise ValueError("the trusted inventory differs from the one the options record")
    preparer = DocumentPreparer(tokenizer, labels, config["train"]["max_document_tokens"], trusted)
    checked = options.get("checked_training_negatives")
    negatives = None if checked is None else CheckedNegatives(checked["path"], checked["sha256"], config)
    trainer = Trainer(model, tokenizer, options, PackingLimits(**state["packing"]), state["total_steps"],
                      state["next_step"], seed, negatives, profile=options["profile_phase_sync"])
    loader_state = trainer.restore(state) if resuming else state["loader"]
    del state

    def stopping():
        return stopped() or (args.stop_at_step is not None and trainer.step >= args.stop_at_step)

    schedule = ValidationSchedule()
    cohorts = None
    with closing(Loader(loader_state, preparer)) as loader:
        del loader_state
        saved_step = trainer.step if resuming else None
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
            result = trainer.update(documents)
            append_row(args.output / "metrics.jsonl", result)
            interval = options.get("checkpoint_steps")
            due = schedule.due(stopped=stopping())
            if (due or (interval and trainer.step % interval == 0)
                    or time.monotonic() - saved_at >= options["checkpoint_minutes"] * 60):
                save_checkpoint(latest, trainer, loader)
                saved_step, saved_at = trainer.step, time.monotonic()
            for name in due:
                if stopping():
                    break
                if cohorts is None:
                    cohorts = validation_cohorts()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                row = validate(args, options, latest, trainer.step, name, cohorts[name], stopping)
                if row is not None:
                    schedule.record(name, row["seconds"])
                    append_row(args.output / "validation.jsonl", row)
        if saved_step != trainer.step:
            save_checkpoint(latest, trainer, loader)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "weights", "resume-state", "options", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--migrate-from", type=Path, help="Python checkpoint of an older architecture to continue from")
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
