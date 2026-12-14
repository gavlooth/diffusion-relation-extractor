"""Single training updates on given batches, written as JSON lines to standard output.

    python -m dre.train.replay --reference ~/dre-scratch/reference/12400 \\
        --resume RUN/latest/resume.json --options RUN/options.json --next-batches 1 \\
        --rust-phases RUN/phases.jsonl --rust-metrics RUN/metrics.jsonl

The model starts from the Rust weights of `--reference` with fresh optimiser states. `--resume`
gives the loader state, the next step, the seed and the packing limits; the EMPTY extra weight is
the loader's estimate at that state, as a new training run takes it. Each `--batch` (a
hardest-batch file) is one update on its documents; `--next-batches N` then draws N batches from the
loader state. Updates run one after another on the same model, as training would.

Nothing is saved: no model, optimiser state, loader state or trace file is written.
"""

import argparse
import json
from pathlib import Path

import torch

from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.hardest import read_batch_file, read_documents
from dre.data.loader import Loader
from dre.data.packing import PackingLimits
from dre.data.tokenizer import Tokenizer
from dre.model import RelationExtractor
from dre.train.negatives import CheckedNegatives
from dre.train.update import Trainer, empty_extra_weight_at

def microbatch_terms(batch: dict) -> dict:
    """One microbatch's terms under the names of the Rust `denoising_metrics` record."""
    terms = {name: sum(values) for name, values in batch["loss_terms"].items()}
    documents = batch["logical_documents"]
    weighted = terms["content"] + terms["count"] + terms["forward_extra"] + terms.get("empty_extra", 0.0)
    return {
        "target_nll": terms["content"] + terms["count"], "weighted_nll": weighted, "count_nll": terms["count"],
        "forward_hidden_nll": terms["forward_hidden"], "forward_hidden_extra_nll": terms["forward_extra"],
        "linker_loss": terms["linker"] / documents, "objective": weighted / documents,
        "pointer_role_nll": terms["role_argument"], "pointer_role_targets": batch["role_targets"],
        "loss": (weighted + terms["linker"] + terms["role_argument"]) / documents,
        "keep_loss": batch["keep_loss_sum"], "keep_labelled_units": batch["keep_labelled"],
        "documents": batch["documents"], "own_documents": sum(batch["own"]),
        "exhaustive_documents": sum(batch["fully_labelled"]), "labelled_facts": sum(batch["labelled_facts"]),
        "assigned_facts": sum(batch["placed_facts"]), "target_variables": sum(batch["target_variables"])
        + sum(target is not None for target in batch["count_targets"]),
        "target_fields": sum(batch["target_fields"]), "empty_targets": sum(batch["empty_targets"]),
        "absent_sets": sum(batch["absent_sets"]),
        "count_targets": sum(target is not None for target in batch["count_targets"]),
        "missing_target_sum": sum(target or 0 for target in batch["count_targets"]),
        "pre_birth_slots": sum(batch["pre_opening_slots"]), "openings": sum(batch["openings"]),
        "query_rows": sum(batch["slots"]),
        "soft_masked_documents": sum(soft and slots > 0 for soft, slots in zip(batch["soft"], batch["pre_opening_slots"])),
        "noise_time": sum(batch["levels"]), "forward_hidden_fields": batch["forward_hidden_fields"],
    }


def rust_records(phases_path, metrics_path, step):
    """The Rust run's records of the update at `step`: per microbatch its `denoising_metrics` and
    `role_argument_metrics` values (`phases.jsonl`), and the update's own line (`metrics.jsonl`,
    which the Rust trainer writes under the step after the update)."""
    microbatches, update = {}, None
    if phases_path is not None:
        with Path(phases_path).open() as file:
            for line in file:
                if f'"step":{step},' not in line and f'"step":{step}}}' not in line:
                    continue
                row = json.loads(line)
                if row.get("step") != step or row.get("kind") != "phase_values":
                    continue
                if row.get("phase") in ("denoising_metrics", "role_argument_metrics"):
                    microbatches.setdefault(row["microbatch"], {}).update(row["metrics"])
    if metrics_path is not None:
        with Path(metrics_path).open() as file:
            for line in file:
                if f'"step":{step + 1},' not in line:
                    continue
                row = json.loads(line)
                if row.get("kind") == "step" and row.get("step") == step + 1:
                    update = {"loss": row["loss"], "seconds": row["seconds"], "gradient_norm": row["gradient_norm"],
                              "logical_documents": row["logical_documents"], "tokens": row["tokens"], "slots": row["slots"],
                              "peak_memory_bytes": row.get("cuda_memory", {}).get("peak_committed_bytes"),
                              "microbatch_shapes": row.get("microbatch_shapes")}
    return microbatches, update


def comparison(result, phases_path, metrics_path):
    """Each term of this build beside its Rust counterpart, per microbatch and for the update."""
    rust_microbatches, rust_update = rust_records(phases_path, metrics_path, result["step"])
    rows = []
    for batch in result["microbatches"]:
        own = microbatch_terms(batch)
        rust = rust_microbatches.get(batch["microbatch"], {})
        terms = {name: {"python": own[name], "rust": rust.get(name)} for name in own}
        if "pointer_role_nll" in rust and "objective" in rust and "linker_loss" in rust:
            terms["loss"]["rust"] = rust["objective"] + rust["linker_loss"] + rust["pointer_role_nll"] / batch["logical_documents"]
        rows.append({"microbatch": batch["microbatch"], "terms": terms})
    return {"microbatches": rows, "update": {
        "python": {"loss": sum(microbatch_terms(batch)["loss"] for batch in result["microbatches"]),
                   "seconds": result["seconds"], "gradient_norm": result["gradient_norm"],
                   "logical_documents": result["documents"], "tokens": result["tokens"], "slots": result["slots"],
                   "peak_memory_bytes": result["peak_memory_bytes"]},
        "rust": rust_update}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True, help="directory with weights.safetensors and config.json")
    parser.add_argument("--resume", type=Path, required=True, help="a Rust resume.json: loader state, next step, seed, packing")
    parser.add_argument("--options", type=Path, required=True, help="the run's options.json")
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json; default: beside the resume file")
    parser.add_argument("--batch", type=Path, action="append", default=[], help="a hardest-batch file; one update each")
    parser.add_argument("--next-batches", type=int, default=0, help="updates on batches drawn from the loader state")
    parser.add_argument("--first-documents", type=int,
                        help="keep only the first documents of each batch (a smaller shape; the result says so)")
    parser.add_argument("--memory-fraction", type=float, default=0.4, help="share of the GPU this process may hold")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-profile", action="store_true", help="do not synchronise the device to time each part")
    parser.add_argument("--rust-phases", type=Path, help="the Rust run's phases.jsonl, for the per-microbatch terms")
    parser.add_argument("--rust-metrics", type=Path, help="the Rust run's metrics.jsonl, for the update's line")
    parser.add_argument("--overlay", nargs="+", type=Path, default=[], help="fitted tensors for the new parts, over the Rust warm start")
    args = parser.parse_args(argv)
    if not args.batch and args.next_batches <= 0:
        parser.error("give --batch or --next-batches")

    resume = json.loads(args.resume.read_text())
    options = json.loads(args.options.read_text())
    config = json.loads((args.reference / "config.json").read_text())
    tokenizer = Tokenizer(args.tokenizer or args.resume.parent / "tokenizer.json")
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.manual_seed(resume["rng_seed"])
    model = RelationExtractor(config).to(device)
    loaded = model.load_rust(args.reference / "weights.safetensors")
    if args.overlay:
        from dre.extract.run import load_overlays
        load_overlays(model, args.overlay, loaded.initialized)
    labels = native_label_indices(config)
    trusted = TrustedFacts(options["trusted_inventory"], labels) if options.get("trusted_inventory") else None
    if trusted is not None and trusted.sha256 != options["trusted_inventory_sha256"]:
        raise ValueError("the trusted inventory differs from the one the options record")
    preparer = DocumentPreparer(tokenizer, labels, config["train"]["max_document_tokens"], trusted)
    checked = options.get("checked_training_negatives")
    negatives = None if checked is None else CheckedNegatives(checked["path"], checked["sha256"], config)
    loader = Loader(resume["loader"], preparer) if args.next_batches > 0 else None
    try:
        if loader is not None and not args.batch:
            empty_extra_weight = loader.empty_extra_weight() if loader.drawn_documents() > 0 else None
        else:
            empty_extra_weight = empty_extra_weight_at(resume["loader"], preparer)
        trainer = Trainer(model, tokenizer, options, PackingLimits(**resume["packing"]), resume["total_steps"],
                          resume["next_step"], resume["rng_seed"], negatives, profile=not args.no_profile,
                          empty_extra_weight=empty_extra_weight)
        for path in [*args.batch, *[None] * max(args.next_batches, 0)]:
            if path is not None:
                batch = read_batch_file(path)
                documents, quantity = read_documents(batch.documents, preparer), batch.quantity
            else:
                documents, quantity = [], "loader"
                for _ in range(options["accumulation"]):
                    documents.extend(loader.next_batch())
                if trainer.empty_extra_weight is None:
                    trainer.empty_extra_weight = loader.empty_extra_weight()
            batch_documents = len(documents)
            if args.first_documents is not None:
                documents = documents[:args.first_documents]
            result = trainer.update(documents)
            result.update(quantity=quantity, batch=None if path is None else str(path), batch_documents=batch_documents,
                          dropped_documents=batch_documents - len(documents), snapshot_written=False,
                          loaded_parameters=len(loaded.filled), initialized_parameters=len(loaded.initialized),
                          rust_tensors_without_a_parameter=len(loaded.ignored))
            if args.rust_phases is not None or args.rust_metrics is not None:
                result["comparison"] = comparison(result, args.rust_phases, args.rust_metrics)
            print(json.dumps(result), flush=True)
    finally:
        if loader is not None:
            loader.close()


if __name__ == "__main__":
    main()
