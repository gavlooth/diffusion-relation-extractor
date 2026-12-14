"""Full-corpus hardest-batch scanner and replay reader for training documents.

Each replay file lists the shard path, byte offset and record id of each document
in one update. The scan report `hardest.json` lists the distinct batches. Both the
whole corpus and the partial-label subset use the H173 replay quantity names.

Every token interval [s, e] is a candidate span. A document with T tokens has
T * (T + 1) // 2 intervals, so the token ranking also gives the span ranking.
The SpanPrior band only determines which intervals get individual scores.

Usage
    python -m dre.data.hardest --checkpoint RUN/latest.pt --out SCAN_DIR
    python -m dre.data.hardest --config SNAPSHOT/config.json --options RUN/options.json --out SCAN_DIR
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

import sentencepiece

from dre.data.documents import Document, DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.loader import training_shards
from dre.data.tokenizer import Tokenizer, check_tokenizer

#: The six kept lists: each quantity over all usable documents, then over partly labelled ones (H173).
HARDEST_LISTS: tuple[tuple[str, bool], ...] = (
    ("tokens", False),
    ("facts", False),
    ("candidate_pairs", False),
    ("tokens", True),
    ("facts", True),
    ("candidate_pairs", True),
)


def list_label(quantity: str, partial: bool) -> str:
    return f"partial-{quantity}" if partial else quantity


@dataclass(frozen=True)
class DocumentPlace:
    """Where one training document's line starts in its shard, and its record id."""

    path: str
    byte_offset: int
    id: str


@dataclass(frozen=True)
class DocumentSize:
    """One usable training document and the exact sizes driving update time and memory."""

    path: str
    byte_offset: int
    id: str
    tokens: int
    facts: int
    candidate_pairs: int
    partial: bool

    @property
    def place(self) -> DocumentPlace:
        return DocumentPlace(self.path, self.byte_offset, self.id)

    @property
    def candidate_spans(self) -> int:
        return self.tokens * (self.tokens + 1) // 2

    @classmethod
    def measure(cls, place: DocumentPlace, document: Document, no_relation: int) -> DocumentSize:
        # Match the positive targets used by the training objective on complete and partial records.
        facts = (sum(label != no_relation for _, _, label in document.trusted_facts)
                 if document.fully_labelled else document.labelled_fact_count(no_relation))
        return cls(place.path, place.byte_offset, place.id, document.token_count, facts,
                   len(document.candidate_pairs), not document.fully_labelled)


@dataclass(frozen=True)
class ReplayBatch:
    quantity: str
    documents: tuple[DocumentPlace, ...]


def read_batch_file(path: str | Path) -> ReplayBatch:
    data = json.loads(Path(path).read_text())
    documents = tuple(DocumentPlace(place["path"], place["byte_offset"], place["id"]) for place in data["documents"])
    if not documents:
        raise ValueError(f"{path}: no documents")
    return ReplayBatch(data["quantity"], documents)


def read_scan_report(scan_directory: str | Path) -> dict[str, Path]:
    """Batch file of each hardest batch in a scan's `hardest.json`, keyed by its `+`-joined quantities."""
    report = json.loads((Path(scan_directory) / "hardest.json").read_text())
    return {"+".join(batch["quantities"]): Path(batch["file"]) for batch in report["batches"]}


def read_documents(places: tuple[DocumentPlace, ...], preparer: DocumentPreparer) -> list[Document]:
    """The listed documents, in list order, prepared as the loader prepares a draw."""
    documents = []
    for place in places:
        with open(place.path, "rb") as file:
            file.seek(place.byte_offset)
            line = file.readline()
        if not line:
            raise ValueError(f"{place.path}: no line at byte {place.byte_offset}")
        document = preparer.prepare(line)
        if document is None:
            raise ValueError(f"{place.id} is over the encoder's token limit")
        if document.record["id"] != place.id:
            raise ValueError(f"{place.path} byte {place.byte_offset}: record {document.record['id']} is not {place.id}")
        documents.append(document)
    return documents


def pack_hardest(documents: Sequence[DocumentSize], batch_tokens: int, batch_documents: int) -> list[DocumentSize]:
    """Pack documents in descending order under the loader's token or document budget.

    With a token budget, each document whose tokens fit the remaining budget is kept (the first
    always), stopping once the budget is reached. A single over-budget candidate later in the list
    does not end the batch. With `batch_tokens == 0`, takes the first `batch_documents`.
    """
    if batch_tokens < 0 or batch_documents <= 0:
        raise ValueError("batch_tokens must be non-negative and batch_documents positive")
    if batch_tokens == 0:
        return list(documents[:batch_documents])
    batch: list[DocumentSize] = []
    tokens = 0
    for document in documents:
        if batch and document.tokens > max(batch_tokens - tokens, 0):
            continue
        tokens += document.tokens
        batch.append(document)
        if tokens >= batch_tokens:
            break
    return batch


def _sha256(data: Any) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any], *, pretty: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name + ".", delete=False, encoding="utf-8"
    ) as stream:
        temporary = Path(stream.name)
        try:
            if pretty:
                json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            else:
                json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class _Rankings:
    """Exact candidates for a descending greedy pack, independent of shard completion order.

    At length L the pack can use at most floor(budget / L) documents (at least one
    when the first is oversized). Once a document of that length fails to fit, all
    later ones of that length also fail. A single global top list could discard the
    only short document that fits the remaining tokens. With a document budget one
    heap per ranking suffices.
    """

    def __init__(self, batch_tokens: int, batch_documents: int):
        self.batch_tokens = batch_tokens
        self.batch_documents = batch_documents
        self.heaps = {key: {} for key in HARDEST_LISTS}

    def add(self, doc: DocumentSize, shard_index: int) -> None:
        if self.batch_tokens:
            if not doc.tokens:
                raise ValueError(f"{doc.id}: cannot pack a zero-token training document")
            length = doc.tokens
            keep = max(1, self.batch_tokens // length)
        else:
            length, keep = 0, self.batch_documents
        for (quantity, partial), groups in self.heaps.items():
            if partial and not doc.partial:
                continue
            heap = groups.setdefault(length, [])
            entry = (getattr(doc, quantity), doc.tokens, -shard_index, -doc.byte_offset, doc)
            if len(heap) < keep:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

    def candidates(self) -> list[dict]:
        # Each place occurs once in the shard cache even when it leads several rankings.
        by_offset = {entry[-1].byte_offset: entry[-1] for groups in self.heaps.values()
                     for heap in groups.values() for entry in heap}
        return [vars(by_offset[offset]) for offset in sorted(by_offset)]

    def packed(self, quantity: str, partial: bool) -> list[DocumentSize]:
        entries = sorted((entry for heap in self.heaps[quantity, partial].values() for entry in heap),
                         reverse=True)
        return pack_hardest([entry[-1] for entry in entries], self.batch_tokens, self.batch_documents)


def _skips() -> Counter:
    return Counter(over_encoder_max_tokens=0, held_out_trusted_scoring_text=0, no_annotated_candidates=0)


def scan_shard(shard: dict, preparer: DocumentPreparer, batch_tokens: int, batch_documents: int) -> dict:
    """Stream a single shard through the production preparer with the loader's admission rules."""
    rankings = _Rankings(batch_tokens, batch_documents)
    skips = _skips()
    no_relation = preparer.labels["NO_RELATION"]
    documents = 0
    started = time.perf_counter()
    digest = hashlib.sha256()
    offset = 0
    with open(shard["path"], "rb") as stream:
        for raw in stream:
            line_offset = offset
            offset += len(raw)
            digest.update(raw)
            document = preparer.prepare(raw)
            if document is None:
                skips["over_encoder_max_tokens"] += 1
                continue
            record = document.record
            if (record["source"], record["language"], record["split"]) != (
                    shard["source"], shard["language"], "train"):
                raise ValueError(f"{shard['path']} byte {line_offset}: record does not match training shard")
            if preparer.trusted is not None and preparer.trusted.excludes_training(document):
                skips["held_out_trusted_scoring_text"] += 1
                continue
            if not document.candidate_pairs and not document.fully_labelled:
                skips["no_annotated_candidates"] += 1
                continue
            place = DocumentPlace(shard["path"], line_offset, record["id"])
            rankings.add(DocumentSize.measure(place, document, no_relation), 0)
            documents += 1
    if digest.hexdigest() != shard["sha256"] or documents + skips.total() != shard["records"]:
        raise ValueError(f"{shard['path']}: training shard changed during scan")
    return dict(shard=shard, documents=documents, skips=skips, seconds=time.perf_counter() - started,
                candidates=rankings.candidates())


_worker_preparer: DocumentPreparer


def _init_worker(preparer: DocumentPreparer) -> None:
    global _worker_preparer
    _worker_preparer = preparer


def _scan_to_cache(shard: dict, cache_file: Path, provenance: dict,
                   preparer: DocumentPreparer | None = None) -> None:
    scan = scan_shard(shard, preparer or _worker_preparer, provenance["batch_tokens"], provenance["batch_documents"])
    _write_json_atomic(cache_file, dict(scan, provenance=provenance), pretty=False)


def _load_cached_shard(cache_file: Path, shard: dict, provenance: dict) -> dict | None:
    try:
        cached = json.loads(cache_file.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if (isinstance(cached, dict) and cached.get("shard") == shard and cached.get("provenance") == provenance
            and isinstance(cached.get("candidates"), list) and isinstance(cached.get("documents"), int)
            and bool(cached["candidates"]) == bool(cached["documents"]) and isinstance(cached.get("skips"), dict)
            and cached["documents"] + sum(cached["skips"].values()) == shard["records"]):
        return cached
    return None


def scan_hardest(
    *,
    prepared_root: str | Path,
    tokenizer_path: str | Path,
    labels: dict[str, int],
    max_tokens: int,
    batch_tokens: int,
    batch_documents: int,
    out: str | Path,
    trusted_inventory: str | Path | None = None,
    trusted_inventory_sha256: str | None = None,
    workers: int | None = None,
    shard_filter: Sequence[str] | None = None,
    model_config: dict[str, Any] | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Scan all training shards (resuming verified per-shard caches), pack hardest batches, and write outputs."""
    started = time.perf_counter()
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if batch_tokens < 0 or batch_documents <= 0:
        raise ValueError("batch_tokens must be non-negative and batch_documents positive")
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    prepared_root = Path(prepared_root).resolve()
    no_relation = labels.get("NO_RELATION")
    if no_relation is None:
        raise ValueError("training scan requires NO_RELATION in labels")

    tokenizer_path = Path(tokenizer_path).resolve()
    tokenizer = Tokenizer(tokenizer_path)
    if model_config is not None and "text" in model_config:
        check_tokenizer(tokenizer, model_config)

    trusted_path_str = None if trusted_inventory is None else str(Path(trusted_inventory).resolve())
    trusted = TrustedFacts(trusted_path_str, labels) if trusted_path_str is not None else None
    if trusted_inventory_sha256 and (trusted is None or trusted.sha256 != trusted_inventory_sha256):
        raise ValueError(
            f"trusted inventory sha256 mismatch, expected {trusted_inventory_sha256}"
        )

    shards = training_shards(prepared_root)
    if shard_filter:
        wanted = set(shard_filter)
        shards = [shard for shard in shards if f"{shard['source']}/{shard['language']}" in wanted]
        found = {f"{shard['source']}/{shard['language']}" for shard in shards}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"requested shards not found under {prepared_root}: {', '.join(missing)}")
    if not shards:
        raise ValueError(f"no prepared training shards under {prepared_root}")

    labels_digest = _sha256(sorted(labels.items()))
    provenance = {
        "tokenizer_model_sha256": tokenizer.model_sha256,
        "max_tokens": int(max_tokens),
        "trusted_inventory_sha256": None if trusted is None else trusted.sha256,
        "labels_sha256": labels_digest,
        "batch_tokens": batch_tokens,
        "batch_documents": batch_documents,
        "sentencepiece": sentencepiece.__version__,
        "lists": [list_label(qty, partial) for qty, partial in HARDEST_LISTS],
    }

    out_dir = Path(out).resolve()
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    preparer = DocumentPreparer(tokenizer, labels, max_tokens, trusted)
    rankings = _Rankings(batch_tokens, batch_documents)
    documents, scan_seconds = 0, 0.0
    skipped = _skips()

    def merge(index: int, scan: dict) -> None:
        nonlocal documents, scan_seconds
        documents += scan["documents"]
        scan_seconds += scan["seconds"]
        skipped.update(scan["skips"])
        for entry in scan["candidates"]:
            rankings.add(DocumentSize(**entry), index)

    pending = []
    for index, shard in enumerate(shards):
        cache_file = shard_dir / f"{shard['source']}-{shard['language']}.json"
        cached = _load_cached_shard(cache_file, shard, provenance)
        if cached is None:
            pending.append((index, cache_file))
        else:
            merge(index, cached)

    def completed(index: int, cache_file: Path) -> None:
        scan = _load_cached_shard(cache_file, shards[index], provenance)
        if scan is None:
            raise ValueError(f"{cache_file}: scan result changed before merge")
        merge(index, scan)
        if not quiet:
            print(json.dumps(dict(kind="scan_shard", path=shards[index]["path"], documents=scan["documents"],
                                  skips=scan["skips"], seconds=scan["seconds"])), file=sys.stderr, flush=True)

    worker_count = min(len(pending), workers or 1)
    if worker_count <= 1:
        for index, cache_file in pending:
            _scan_to_cache(shards[index], cache_file, provenance, preparer)
            completed(index, cache_file)
    else:
        # Workers write directly to disk. Finished futures never retain a corpus of shard results.
        pending.sort(key=lambda item: shards[item[0]]["bytes"], reverse=True)
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(preparer,)) as pool:
            futures = {pool.submit(_scan_to_cache, shards[index], path, provenance): (index, path)
                       for index, path in pending}
            for future in as_completed(futures):
                future.result()
                completed(*futures[future])

    batches: list[tuple[list[str], list[DocumentSize]]] = []
    maxima: dict[str, int] = {}
    for qty, partial in HARDEST_LISTS:
        label = list_label(qty, partial)
        packed = rankings.packed(qty, partial)
        maxima[label] = getattr(packed[0], qty) if packed else 0
        if qty == "tokens":
            maxima[list_label("candidate_spans", partial)] = packed[0].candidate_spans if packed else 0
        if not packed:
            continue
        for existing_names, existing_docs in batches:
            if existing_docs == packed:
                existing_names.append(label)
                break
        else:
            batches.append(([label], packed))

    report_batches: list[dict[str, Any]] = []
    for names, members in batches:
        for member in members:
            document, = read_documents((member.place,), preparer)
            if DocumentSize.measure(member.place, document, no_relation) != member:
                raise ValueError(f"{member.id}: replay document sizes changed since scan")
        quantity_label = "+".join(names)
        batch_file = out_dir / f"batch-{quantity_label}.json"
        replay_payload = {
            "quantity": quantity_label,
            "documents": [asdict(member.place) for member in members],
        }
        _write_json_atomic(batch_file, replay_payload, pretty=True)
        report_batches.append({
            "quantities": names,
            "file": str(batch_file),
            "documents": len(members),
            "tokens": sum(member.tokens for member in members),
            "facts": sum(member.facts for member in members),
            "candidate_pairs": sum(member.candidate_pairs for member in members),
            "candidate_spans": sum(member.candidate_spans for member in members),
            "members": [asdict(member) for member in members],
        })

    result = {
        "kind": "hardest_batches",
        "shards": len(shards),
        "documents": documents,
        "skipped": dict(skipped),
        "scan_seconds": scan_seconds,  # Sum of shard times, including reused shards.
        "elapsed_seconds": time.perf_counter() - started,
        "scanned_records": sum(shards[i]["records"] for i, _ in pending),
        "reused_shards": len(shards) - len(pending),
        "shard_filter": sorted(set(shard_filter or ())),
        "maxima": maxima,
        "batch_documents": int(batch_documents),
        "batch_tokens": int(batch_tokens),
        "max_tokens": int(max_tokens),
        "tokenizer": str(tokenizer_path),
        "tokenizer_model_sha256": tokenizer.model_sha256,
        "trusted_inventory": trusted_path_str,
        "trusted_inventory_sha256": None if trusted is None else trusted.sha256,
        "labels_sha256": labels_digest,
        "prepared_root": str(prepared_root),
        "shard_inventory_sha256": _sha256(shards),
        "candidate_spans_rule": "tokens * (tokens + 1) // 2 per document, ranked by tokens",
        "batches": report_batches,
    }
    _write_json_atomic(out_dir / "hardest.json", result, pretty=True)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="PyTorch training checkpoint (reads config and options)")
    parser.add_argument("--config", type=Path, help="model/snapshot config.json")
    parser.add_argument("--options", type=Path, help="training options.json")
    parser.add_argument("--out", type=Path, required=True, help="output directory for shards/, batch-*.json, hardest.json")
    parser.add_argument("--prepared-root", type=Path, help="override prepared training corpus root")
    parser.add_argument("--tokenizer", type=Path, help="override tokenizer.json path")
    parser.add_argument("--trusted-inventory", type=Path, help="override trusted complete-fact inventory json")
    parser.add_argument("--max-tokens", type=int, help="override encoder max_document_tokens")
    parser.add_argument("--batch-tokens", type=int, help="override loader batch_tokens (0 = document budget only)")
    parser.add_argument("--batch-documents", type=int, help="override loader batch_documents")
    parser.add_argument("--shard", action="append", default=[], help="limit scan to SOURCE/LANGUAGE (repeatable)")
    parser.add_argument("--workers", type=int, help="worker processes for shard scanning (default: one)")
    parser.add_argument("--quiet", action="store_true", help="suppress per-shard progress lines on stderr")
    args = parser.parse_args(argv)

    config: dict[str, Any] | None = None
    options: dict[str, Any] = {}
    if args.checkpoint is not None:
        import torch

        snapshot = torch.load(args.checkpoint, weights_only=False, mmap=True, map_location="cpu")
        config = snapshot["config"]
        options = dict(snapshot["options"])
        if "loader" in snapshot:
            loader = snapshot["loader"]["config"]
            options.update(batch_tokens=loader["tokens_per_batch"], batch_documents=loader["documents_per_batch"],
                           prepared_root=loader["prepared_root"])
        del snapshot
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.options is not None:
        options = json.loads(args.options.read_text(encoding="utf-8"))
    if config is None:
        parser.error("provide --checkpoint or --config")

    labels = native_label_indices(config)
    prepared_root = args.prepared_root or options.get("prepared_root")
    if prepared_root is None:
        parser.error("provide --prepared-root or --options/--checkpoint containing prepared_root")
    tokenizer_path = args.tokenizer or options.get("tokenizer")
    if tokenizer_path is None:
        parser.error("provide --tokenizer or --options/--checkpoint containing tokenizer")
    trusted_inventory = args.trusted_inventory if args.trusted_inventory is not None else options.get("trusted_inventory")
    trusted_sha256 = options.get("trusted_inventory_sha256")
    max_tokens = args.max_tokens if args.max_tokens is not None else int(config["train"]["max_document_tokens"])
    batch_tokens = args.batch_tokens if args.batch_tokens is not None else options.get("batch_tokens")
    batch_documents = args.batch_documents if args.batch_documents is not None else options.get("batch_documents")
    if batch_tokens is None or batch_documents is None:
        parser.error("provide the loader budgets with --checkpoint, --options or --batch-tokens and --batch-documents")

    report = scan_hardest(
        prepared_root=prepared_root,
        tokenizer_path=tokenizer_path,
        labels=labels,
        max_tokens=max_tokens,
        batch_tokens=batch_tokens,
        batch_documents=batch_documents,
        out=args.out,
        trusted_inventory=trusted_inventory,
        trusted_inventory_sha256=trusted_sha256,
        workers=args.workers,
        shard_filter=args.shard or None,
        model_config=config,
        quiet=args.quiet,
    )
    print(json.dumps({
        "kind": report["kind"],
        "out": str(args.out),
        "shards": report["shards"],
        "documents": report["documents"],
        "skipped": report["skipped"],
        "maxima": report["maxima"],
        "scan_seconds": round(report["scan_seconds"], 3),
        "elapsed_seconds": round(report["elapsed_seconds"], 3),
        "scanned_records": report["scanned_records"],
        "reused_shards": report["reused_shards"],
        "batches": [
            {
                "quantities": b["quantities"],
                "file": b["file"],
                "documents": b["documents"],
                "tokens": b["tokens"],
                "facts": b["facts"],
                "candidate_pairs": b["candidate_pairs"],
                "candidate_spans": b["candidate_spans"],
            }
            for b in report["batches"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
