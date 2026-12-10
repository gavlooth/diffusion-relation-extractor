"""Hardest-batch definitions written by the Rust scan, and the documents they name.

Mirrors `ReplayBatch`, `replay_batch` and `read_documents` in `rust/src/train/production_hardest.rs` and
`production_data.rs`. A batch file (`batch-<quantities>.json`, or a case's `batch.json`) lists the documents
one replayed update trains on, by shard path, the byte offset of the record's line and the record id; the scan
report `hardest.json` lists every batch file with the quantities it is hardest in.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from dre.data.documents import Document, DocumentPreparer


@dataclass(frozen=True)
class DocumentPlace:
    """Where one training document's line starts in its shard, and its record id."""

    path: str
    byte_offset: int
    id: str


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
