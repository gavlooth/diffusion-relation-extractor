"""A prepared training document: the in-memory form the Rust trainer builds from one record.

Mirrors `prepare_example` and `TrustedFactInventory` in `rust/src/train/production_data.rs`.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dre.data.record import parse_record, record_json, record_sha256, text_sha256, validate
from dre.data.tokenizer import TokenizedText, Tokenizer

#: The relation sources the loader reads, with their share of training tokens (`SOURCES`).
SOURCES = (("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10))
#: Sources whose records a trusted inventory may declare completely labelled.
_COMPLETENESS_SOURCES = ("redocred", "redfm", "sredfm")


@dataclass(frozen=True)
class GoldRelation:
    """One labelled directed assertion: entity indices, model label index, evidence token span or `None`."""

    subject: int
    object: int
    label: int
    evidence: tuple[int, int] | None

    def sort_key(self):
        return (self.subject, self.object, self.label, (0,) if self.evidence is None else (1, *self.evidence))


@dataclass
class Document:
    """One record prepared for training (Rust `ProductionExample`)."""

    record: dict
    tokens: TokenizedText
    #: Per entity, the token span `[start, end)` of each mention.
    entities: list[list[tuple[int, int]]]
    #: Sorted by (subject, object, label, evidence); identical mapped rows appear once.
    gold: list[GoldRelation]
    #: Distinct (subject, object) pairs with at least one annotation, sorted.
    candidate_pairs: list[tuple[int, int]]
    #: Complete distinct (subject, object, label) facts when a trusted inventory lists the record; `None` when the
    #: document is only partly labelled (absence of a fact is unknown, not negative).
    trusted_facts: list[tuple[int, int, int]] | None = None

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def fully_labelled(self) -> bool:
        return self.trusted_facts is not None

    @property
    def text_sha256(self) -> str:
        return text_sha256(self.record["text"])

    @property
    def record_sha256(self) -> str:
        return record_sha256(self.record)

    def labelled_fact_count(self, no_relation: int) -> int:
        """Distinct labelled (subject, object, label) triples other than `NO_RELATION` (Rust `positive_fact_count`)."""
        return len({(gold.subject, gold.object, gold.label) for gold in self.gold if gold.label != no_relation})

    def identity_bytes(self) -> bytes:
        """What `batch_identity` hashes for this document: source, language, id, text, each length-prefixed."""
        parts = []
        for field in ("source", "language", "id", "text"):
            encoded = self.record[field].encode("utf-8")
            parts.append(len(encoded).to_bytes(8, "little") + encoded)
        return b"".join(parts)


def batch_identity(documents: list[Document]) -> str:
    """Rust `batch_identity`: the hash that names a logical batch in the trainer's records."""
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.identity_bytes())
    return digest.hexdigest()


def native_label_indices(config: dict) -> dict[str, int]:
    """Native label → model label index, from a snapshot's `config.json` (`schema_domain::native_label_indices`)."""
    indices = {label: index for index, label in enumerate(config["ontology"]["labels"])}
    labels: dict[str, int] = {}
    for schema in config["output_schemas"]:
        for native, canonical in schema["label_mapping"].items():
            if canonical not in indices:
                raise ValueError(f"unknown canonical identity {canonical}")
            index = indices[canonical]
            if labels.setdefault(native, index) != index:
                raise ValueError(f"conflicting native label mapping for {native}")
    return labels


def raw_to_tokens(tokens: TokenizedText, starts, ends) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per raw span `[start, end)`: the smallest token span `[first, last)` covering every token whose raw bytes
    overlap it, and whether any token does (Rust `raw_to_tokens`; an empty span covers nothing)."""
    starts = np.asarray(starts, dtype=np.int64)[:, None]
    ends = np.asarray(ends, dtype=np.int64)[:, None]
    first, last = tokens.raw_start[None, :], tokens.raw_end[None, :]
    # A token with an empty span (a byte piece before the last of its character) overlaps a span holding its start.
    overlap = np.where(first == last, (starts <= first) & (first < ends), (first < ends) & (last > starts))
    found = overlap.any(axis=1) & (starts[:, 0] < ends[:, 0])
    count = overlap.shape[1]
    if count == 0:
        return np.zeros(len(starts), dtype=np.int64), np.zeros(len(starts), dtype=np.int64), found
    return overlap.argmax(axis=1), count - overlap[:, ::-1].argmax(axis=1), found


class TrustedFacts:
    """Hash-listed complete fact inventories (Rust `TrustedFactInventory`).

    A listed record of the training split is fully labelled with the listed facts; every text listed for scoring
    is excluded from training.
    """

    def __init__(self, path: str | Path, labels: dict[str, int]):
        data = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        manifest = json.loads(data)
        if manifest["version"] != 1 or not manifest["inputs"]:
            raise ValueError("unsupported trusted inventory or missing input provenance")
        self.records: dict[str, dict] = {}
        self.texts: set[str] = set()
        self.scoring_texts: set[str] = set()
        training_texts = set()

        def valid_hash(value: str) -> bool:
            return len(value) == 64 and all(character in "0123456789abcdef" for character in value)

        for row in manifest["records"]:
            if not valid_hash(row["record_sha256"]) or not valid_hash(row["text_sha256"]) \
                    or row["source"] not in _COMPLETENESS_SOURCES:
                raise ValueError("invalid trusted inventory identity or unsupported completeness source")
            raw = row.get("record_json")
            if raw is not None:
                if hashlib.sha256(raw.encode("utf-8")).hexdigest() != row["record_sha256"]:
                    raise ValueError("trusted original row hash differs")
                record = parse_record(raw)
                if (record["source"], record["language"], record["id"]) != (row["source"], row["language"], row["id"]) \
                        or text_sha256(record["text"]) != row["text_sha256"]:
                    raise ValueError("trusted original row metadata differs")
                canonical = hashlib.sha256(record_json(record).encode("utf-8")).hexdigest()
            else:
                canonical = row["record_sha256"]
            prefix = row["source"] + ":"
            native = sorted({(subject, object_, label) for subject, object_, label in row["facts"]})
            facts = set()
            for subject, object_, label in native:
                if not label.startswith(prefix):
                    raise ValueError(f"invalid trusted native label {label}")
                if label not in labels:
                    raise ValueError(f"ontology lacks trusted label {label}")
                facts.add((subject, object_, labels[label]))
            if len(facts) != len(native):
                raise ValueError("distinct trusted native facts collapse under the model ontology")
            if row["split"] == "training":
                training_texts.add(row["text_sha256"])
            elif row["split"] == "scoring":
                self.scoring_texts.add(row["text_sha256"])
            else:
                raise ValueError(f"unknown trusted split {row['split']}")
            if canonical in self.records:
                raise ValueError("duplicate hash in trusted inventory")
            self.records[canonical] = {
                "text_sha256": row["text_sha256"], "source": row["source"], "language": row["language"],
                "id": row["id"], "split": row["split"], "facts": sorted(facts),
            }
            self.texts.add(row["text_sha256"])
        if training_texts & self.scoring_texts:
            raise ValueError("trusted training and scoring texts overlap")

    def excludes_training(self, document: Document) -> bool:
        return document.text_sha256 in self.scoring_texts

    def training_counts_by_source(self) -> dict[str, int]:
        """Number of trusted training records per source."""
        counts: dict[str, int] = {}
        for row in self.records.values():
            if row["split"] == "training":
                source = row["source"]
                counts[source] = counts.get(source, 0) + 1
        return counts

    def apply(self, document: Document, split: str = "training") -> None:
        """Set `trusted_facts` when the record is listed for `split` (Rust `TrustedFactInventory::apply`)."""
        document.trusted_facts = None
        # A record whose text is not listed cannot have a listed record hash; skip serializing it.
        if document.text_sha256 not in self.texts:
            return
        row = self.records.get(document.record_sha256)
        if row is None:
            return
        record = document.record
        if (row["source"], row["language"], row["id"]) != (record["source"], record["language"], record["id"]):
            raise ValueError("trusted inventory record metadata differs from its hash")
        if row["split"] != split:
            return
        if any(not (0 <= fact[0] < len(document.entities)) or not (0 <= fact[1] < len(document.entities))
               for fact in row["facts"]):
            raise ValueError(f"{record['id']}: trusted fact entity outside native inventory")
        document.trusted_facts = list(row["facts"])


class DocumentPreparer:
    """Turns one JSONL line into a `Document` as the loader's tokenizer pool does (`prepare_example`)."""

    def __init__(self, tokenizer: Tokenizer, labels: dict[str, int], max_tokens: int,
                 trusted: TrustedFacts | None = None, split: str = "training"):
        self.tokenizer = tokenizer
        self.labels = labels
        self.max_tokens = max_tokens
        self.trusted = trusted
        self.split = split

    def prepare(self, line: bytes | str) -> Document | None:
        """The document, or `None` when it has more tokens than the encoder accepts."""
        record = parse_record(line)
        text = record["text"]
        validate(record, text.encode("utf-8"))
        if record["source"] not in dict(SOURCES):
            raise ValueError(f"unsupported annotation semantics: {record['source']}")
        tokens = self.tokenizer.encode(text)
        if not tokens:
            raise ValueError(f"{record['id']}: document has 0 tokens")
        if len(tokens) > self.max_tokens:
            return None

        spans = [mention for entity in record["entities"] for mention in entity["mentions"]]
        spans += [span for relation in record["relations"] for span in relation["evidence"]]
        first, last, found = raw_to_tokens(tokens, [span["start"] for span in spans], [span["end"] for span in spans])
        mapped = iter(zip(first.tolist(), last.tolist(), found.tolist(), spans))

        def token_span() -> tuple[int, int]:
            start, end, covered, span = next(mapped)
            if not covered:
                raise ValueError(
                    f"{record['id']}: annotation [{span['start']},{span['end']}) has no tokenizer coverage"
                )
            return start, end

        entities = [[token_span() for _ in entity["mentions"]] for entity in record["entities"]]
        pairs = set()
        gold = set()
        for relation in record["relations"]:
            pairs.add((relation["subject"], relation["object"]))
            label = self.labels.get(relation["label"])
            if label is None:
                raise ValueError(f"ontology lacks {relation['label']}")
            if not relation["evidence"]:
                gold.add(GoldRelation(relation["subject"], relation["object"], label, None))
            else:
                # Disjoint evidence spans stay separate rows; identical mapped rows are kept once.
                for _ in relation["evidence"]:
                    gold.add(GoldRelation(relation["subject"], relation["object"], label, token_span()))
        document = Document(record, tokens, entities, sorted(gold, key=GoldRelation.sort_key), sorted(pairs))
        if self.trusted is not None:
            self.trusted.apply(document, self.split)
        return document
