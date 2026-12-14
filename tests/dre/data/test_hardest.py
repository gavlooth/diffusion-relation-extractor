"""Tests for the full-corpus hardest-batch scanner and replay file compatibility."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from dre.data.documents import DocumentPreparer, TrustedFacts
from dre.data.hardest import (
    DocumentSize,
    _Rankings,
    main as hardest_main,
    pack_hardest,
    read_batch_file,
    read_documents,
    read_scan_report,
    scan_hardest,
)
from dre.data.record import record_sha256, text_sha256
from dre.data.tokenizer import Tokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKENIZER_JSON = FIXTURES / "fixture_unigram_4099.json"
LABELS = {
    "NO_RELATION": 0,
    "redfm:employer": 1,
    "redfm:residence": 2,
    "klue:per:origin": 3,
}


def _make_record(
    source: str,
    language: str,
    rec_id: str,
    middle_words: int,
    relations: list[tuple[int, int, str, int]],
    *,
    num_entities: int = 3,
) -> dict:
    entity_words = [f"Ent{i}" for i in range(num_entities)]
    filler = ["works", "near", "Bilbo", "Acme", "river"]
    body = [filler[i % len(filler)] for i in range(middle_words)]
    parts = entity_words + body
    text = " ".join(parts)
    raw_bytes = text.encode("utf-8")

    entities = []
    pos = 0
    for idx, word in enumerate(entity_words):
        start = raw_bytes.index(word.encode("utf-8"), pos)
        end = start + len(word.encode("utf-8"))
        pos = end
        entities.append({
            "id": idx,
            "mentions": [{"start": start, "end": end, "text": word}],
            "entity_type": "PER",
            "source_id": None,
        })

    rel_rows = []
    for subj, obj, label, ev_count in relations:
        ev = [{"start": 0, "end": len(entity_words[0].encode("utf-8")), "text": entity_words[0]}] * ev_count
        rel_rows.append({
            "subject": subj,
            "object": obj,
            "label": label,
            "evidence": ev,
            "evidence_granularity": None,
            "metadata": None,
        })

    return {
        "id": rec_id,
        "text": text,
        "entities": entities,
        "relations": rel_rows,
        "language": language,
        "source": source,
        "split": "train",
        "licence": "l",
        "annotation_quality": "q",
        "text_origin": "o",
        "source_id": None,
        "source_title": None,
        "converter_version": "v",
    }


def _write_trusted_inventory(path: Path, train_rec: dict, scoring_rec: dict) -> str:
    def row(rec: dict, split: str) -> dict:
        facts = sorted({
            (r["subject"], r["object"], r["label"])
            for r in rec["relations"]
            if r["label"] != "NO_RELATION"
        })
        if split == "training":
            # The trusted inventory labels a pair whose native row has NO_RELATION.
            facts.append((2, 1, "redfm:employer"))
        return {
            "source": rec["source"],
            "language": rec["language"],
            "id": rec["id"],
            "split": split,
            "record_sha256": record_sha256(rec),
            "text_sha256": text_sha256(rec["text"]),
            "facts": [list(f) for f in facts],
        }

    manifest = {
        "version": 1,
        "inputs": [{"name": "test"}],
        "records": [row(train_rec, "training"), row(scoring_rec, "scoring")],
    }
    raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_pack_hardest_token_and_document_budgets_match_rust_rules() -> None:
    def doc(offset: int, tokens: int, facts: int) -> DocumentSize:
        return DocumentSize("shard", offset, str(offset), tokens, facts, facts, True)

    docs = [doc(0, 700, 3), doc(1, 300, 9), doc(2, 500, 9), doc(3, 100, 1), doc(4, 400, 5)]
    by_tokens = sorted(docs, key=lambda d: (-d.tokens, d.byte_offset))
    by_facts = sorted(docs, key=lambda d: (-d.facts, -d.tokens, d.byte_offset))

    assert [d.byte_offset for d in by_facts[:3]] == [2, 1, 4]
    assert [d.byte_offset for d in pack_hardest(by_tokens, batch_tokens=1000, batch_documents=10)] == [0, 1]
    assert [d.byte_offset for d in pack_hardest(by_facts, batch_tokens=1000, batch_documents=10)] == [2, 1, 3]
    assert len(pack_hardest(by_tokens, batch_tokens=0, batch_documents=2)) == 2
    # First document is always kept even if larger than batch_tokens.
    assert [d.byte_offset for d in pack_hardest([doc(9, 1500, 1)], batch_tokens=1000, batch_documents=10)] == [9]


def test_only_short_document_fits_after_more_long_documents_than_the_token_budget(tmp_path: Path) -> None:
    root = tmp_path / "prepared"
    shard = root / "redfm" / "en" / "train.jsonl"
    shard.parent.mkdir(parents=True)
    relations = [(0, 1, "redfm:employer", 0)]
    large = _make_record("redfm", "en", "large", 15, relations)
    small = _make_record("redfm", "en", "small", 1, relations)
    tokenizer = Tokenizer(TOKENIZER_JSON)
    budget = len(tokenizer.encode(large["text"])) + len(tokenizer.encode(small["text"]))
    rows = [dict(large, id=str(i)) for i in range(budget + 1)] + [small]
    shard.write_bytes(b"\r\n".join(json.dumps(r).encode() for r in rows))
    report = scan_hardest(prepared_root=root, tokenizer_path=TOKENIZER_JSON, labels=LABELS, max_tokens=budget,
                          batch_tokens=budget, batch_documents=1, out=tmp_path / "scan", quiet=True)
    batch, = report["batches"]
    assert batch["tokens"] == budget
    assert [d["id"] for d in batch["members"]] == ["0", "small"]
    assert len(batch["quantities"]) == 6


@pytest.mark.parametrize("tokens, count", [(0, 7), (1, 1), (64, 1), (195, 3)])
def test_streaming_merge_equals_full_ranking_in_reverse_shard_order(tokens: int, count: int) -> None:
    rng = random.Random(37)
    documents = []
    merged = _Rankings(tokens, count)
    for shard in reversed(range(4)):
        local = _Rankings(tokens, count)
        for offset in range(500):
            doc = DocumentSize(str(shard), offset, str(offset), rng.randrange(1, 90),
                               rng.randrange(12), rng.randrange(20), rng.choice([False, True]))
            documents.append(doc)
            local.add(doc, 0)
        for entry in local.candidates():
            merged.add(DocumentSize(**entry), shard)
    for partial in (False, True):
        for quantity in ("tokens", "facts", "candidate_pairs", "candidate_spans"):
            ordered = sorted((d for d in documents if d.partial or not partial),
                             key=lambda d: (-getattr(d, quantity), -d.tokens, d.path, d.byte_offset))
            expected = pack_hardest(ordered, tokens, count)
            key = "tokens" if quantity == "candidate_spans" else quantity
            assert merged.packed(key, partial) == expected


def test_scan_hardest_exact_skips_partial_splits_dedup_and_replay_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "prepared"
    (root / "redfm" / "en").mkdir(parents=True)
    (root / "klue" / "ko").mkdir(parents=True)

    # Complete trusted training doc with highest facts (not partial!)
    trusted_complete = _make_record(
        "redfm", "en", "trusted-complete", 10,
        [(0, 1, "redfm:employer", 2), (0, 1, "redfm:employer", 1), (0, 2, "redfm:residence", 0),
         (1, 2, "redfm:employer", 0), (2, 0, "redfm:residence", 0), (2, 1, "NO_RELATION", 0)],
    )
    # Held-out trusted scoring text (must be skipped)
    scoring_rec = _make_record("redfm", "en", "scoring-heldout", 15, [(0, 1, "redfm:employer", 0)])
    # Overlong doc (> max_tokens=120, must be skipped)
    overlong_rec = _make_record("redfm", "en", "too-long", 250, [(0, 1, "redfm:employer", 0)])
    # Partial doc with no relations (must be skipped)
    empty_partial = _make_record("redfm", "en", "no-rels", 8, [])
    # Partial doc longest in tokens (also highest candidate_spans)
    long_partial = _make_record("redfm", "en", "long-partial", 45, [(0, 1, "redfm:employer", 0)])
    # Partial doc with high facts (2 positive facts, 3 candidate pairs including NO_RELATION)
    facts_partial = _make_record(
        "klue", "ko", "facts-partial", 12,
        [(0, 1, "klue:per:origin", 1), (1, 2, "klue:per:origin", 0), (2, 0, "NO_RELATION", 0)],
    )
    # Second partial doc to pack alongside
    short_partial = _make_record("klue", "ko", "short-partial", 6, [(0, 1, "klue:per:origin", 0)])

    (root / "redfm" / "en" / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [trusted_complete, scoring_rec, overlong_rec, empty_partial, long_partial]) + "\n",
        encoding="utf-8",
    )
    (root / "klue" / "ko" / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [facts_partial, short_partial]) + "\n",
        encoding="utf-8",
    )

    trusted_path = tmp_path / "trusted.json"
    trusted_sha = _write_trusted_inventory(trusted_path, trusted_complete, scoring_rec)

    out_serial = tmp_path / "scan-serial"
    out_parallel = tmp_path / "scan-parallel"
    report_serial = scan_hardest(
        prepared_root=root,
        tokenizer_path=TOKENIZER_JSON,
        labels=LABELS,
        max_tokens=120,
        batch_tokens=80,
        batch_documents=16,
        out=out_serial,
        trusted_inventory=trusted_path,
        trusted_inventory_sha256=trusted_sha,
        workers=1,
        quiet=True,
    )
    report_parallel = scan_hardest(
        prepared_root=root,
        tokenizer_path=TOKENIZER_JSON,
        labels=LABELS,
        max_tokens=120,
        batch_tokens=80,
        batch_documents=16,
        out=out_parallel,
        trusted_inventory=trusted_path,
        trusted_inventory_sha256=trusted_sha,
        workers=2,
        quiet=True,
    )

    assert report_serial["shards"] == 2
    assert report_serial["documents"] == 4
    assert report_serial["skipped"] == {
        "over_encoder_max_tokens": 1,
        "held_out_trusted_scoring_text": 1,
        "no_annotated_candidates": 1,
    }
    # Training uses the five trusted facts. Native annotations alone give only four.
    assert report_serial["maxima"]["facts"] == 5
    assert report_serial["maxima"]["candidate_pairs"] == 5
    # partial-facts excludes trusted_complete, so facts_partial leads with 2 positive facts and 3 candidate pairs
    assert report_serial["maxima"]["partial-facts"] == 2
    assert report_serial["maxima"]["partial-candidate_pairs"] == 3
    longest = report_serial["maxima"]["tokens"]
    assert longest == report_serial["maxima"]["partial-tokens"]
    assert report_serial["maxima"]["candidate_spans"] == sum(range(1, longest + 1))

    # Parallel and serial scans produce identical maxima, skips, and batch membership
    assert report_parallel["maxima"] == report_serial["maxima"]
    assert report_parallel["skipped"] == report_serial["skipped"]
    assert [
        (b["quantities"], b["members"], b["candidate_spans"]) for b in report_parallel["batches"]
    ] == [
        (b["quantities"], b["members"], b["candidate_spans"]) for b in report_serial["batches"]
    ]

    # Existing replay consumers read every emitted batch cleanly
    report_map = read_scan_report(out_serial)
    assert report_map
    tokenizer = Tokenizer(TOKENIZER_JSON)
    trusted = TrustedFacts(trusted_path, LABELS)
    preparer = DocumentPreparer(tokenizer, LABELS, max_tokens=120, trusted=trusted)
    for key, batch_path in report_map.items():
        replay = read_batch_file(batch_path)
        assert replay.quantity == key
        docs = read_documents(replay.documents, preparer)
        assert [d.record["id"] for d in docs] == [p.id for p in replay.documents]
        summary, = [b for b in report_serial["batches"] if b["file"] == str(batch_path)]
        assert summary["candidate_spans"] == sum(sum(range(1, d.token_count + 1)) for d in docs)


def test_scan_hardest_reuses_valid_shard_cache_and_invalidates_on_changed_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "prepared"
    (root / "redfm" / "en").mkdir(parents=True)
    shard_path = root / "redfm" / "en" / "train.jsonl"
    rec_a = _make_record("redfm", "en", "a", 10, [(0, 1, "redfm:employer", 0)])
    rec_b = _make_record("redfm", "en", "b", 20, [(0, 1, "redfm:employer", 0), (1, 2, "redfm:residence", 0)])
    shard_path.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n", encoding="utf-8")

    out_dir = tmp_path / "scan"
    first = scan_hardest(
        prepared_root=root, tokenizer_path=TOKENIZER_JSON, labels=LABELS,
        max_tokens=120, batch_tokens=100, batch_documents=8, out=out_dir, workers=1, quiet=True,
    )
    assert first["maxima"]["facts"] == 2

    # Second run with unchanged inputs must reuse cached shard without calling scan_shard
    from dre.data import hardest as hardest_mod

    calls = 0
    real_scan_shard = hardest_mod.scan_shard

    def _counting_scan_shard(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_scan_shard(*args, **kwargs)

    monkeypatch.setattr(hardest_mod, "scan_shard", _counting_scan_shard)
    second = scan_hardest(
        prepared_root=root, tokenizer_path=TOKENIZER_JSON, labels=LABELS,
        max_tokens=120, batch_tokens=100, batch_documents=8, out=out_dir, workers=1, quiet=True,
    )
    assert calls == 0
    assert second["scanned_records"] == 0 and second["reused_shards"] == 1
    assert second["batches"] == first["batches"]

    # Mutating the shard invalidates the cache via shard_sha256
    rec_c = _make_record(
        "redfm", "en", "c", 22,
        [(0, 1, "redfm:employer", 0), (1, 2, "redfm:residence", 0), (2, 0, "redfm:employer", 0)],
    )
    shard_path.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n" + json.dumps(rec_c) + "\n", encoding="utf-8")
    third = scan_hardest(
        prepared_root=root, tokenizer_path=TOKENIZER_JSON, labels=LABELS,
        max_tokens=120, batch_tokens=100, batch_documents=8, out=out_dir, workers=1, quiet=True,
    )
    assert calls == 1
    assert third["scanned_records"] == 3 and third["reused_shards"] == 0
    assert third["maxima"]["facts"] == 3

    # The same numerical budget in documents needs different candidates from a token budget.
    fixed = scan_hardest(prepared_root=root, tokenizer_path=TOKENIZER_JSON, labels=LABELS, max_tokens=120,
                         batch_tokens=0, batch_documents=100, out=out_dir, workers=1, quiet=True)
    assert calls == 2
    assert all(batch["documents"] == 3 for batch in fixed["batches"])


def test_scan_hardest_cli_config_and_options_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "prepared"
    (root / "redfm" / "en").mkdir(parents=True)
    rec = _make_record("redfm", "en", "cli-doc", 12, [(0, 1, "redfm:employer", 0)])
    (root / "redfm" / "en" / "train.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "train": {"max_document_tokens": 120},
        "ontology": {"labels": ["NO_RELATION", "EMPLOYER"]},
        "output_schemas": [{"label_mapping": {"NO_RELATION": "NO_RELATION", "redfm:employer": "EMPLOYER"}}],
    }), encoding="utf-8")
    options_path = tmp_path / "options.json"
    options_path.write_text(json.dumps({
        "prepared_root": str(root),
        "tokenizer": str(TOKENIZER_JSON),
        "batch_tokens": 100,
        "batch_documents": 8,
    }), encoding="utf-8")

    out_dir = tmp_path / "cli-out"
    hardest_main(["--config", str(config_path), "--options", str(options_path), "--out", str(out_dir), "--workers", "1", "--quiet"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["documents"] == 1
    assert read_scan_report(out_dir)

def test_checkpoint_uses_loader_budget_and_rejects_changed_trusted_inventory(tmp_path: Path) -> None:
    import torch

    shard = tmp_path / "redfm" / "en" / "train.jsonl"
    shard.parent.mkdir(parents=True)
    record = _make_record("redfm", "en", "trusted", 10, [])
    scoring = _make_record("redfm", "en", "scoring", 12, [])
    shard.write_text(json.dumps(record))
    inventory = tmp_path / "trusted.json"
    digest = _write_trusted_inventory(inventory, record, scoring)
    checkpoint = tmp_path / "latest.pt"
    torch.save({
        "config": {"train": {"max_document_tokens": 120}, "ontology": {"labels": list(LABELS)},
                   "output_schemas": [{"label_mapping": {k: k for k in LABELS}}]},
        "options": {"tokenizer": str(TOKENIZER_JSON), "batch_tokens": 40,
                    "trusted_inventory": str(inventory), "trusted_inventory_sha256": digest},
        "loader": {"config": {"tokens_per_batch": 0, "documents_per_batch": 2, "prepared_root": str(tmp_path)}},
    }, checkpoint)
    out = tmp_path / "report"
    args = ["--checkpoint", str(checkpoint), "--out", str(out), "--quiet"]
    hardest_main(args)
    report = json.loads((out / "hardest.json").read_text())
    assert (report["batch_tokens"], report["batch_documents"]) == (0, 2)
    assert report["documents"] == report["maxima"]["facts"] == 1
    assert report["maxima"]["partial-tokens"] == 0
    inventory.write_bytes(inventory.read_bytes() + b" ")
    with pytest.raises(ValueError, match="trusted inventory"):
        hardest_main([*args, "--trusted-inventory", str(inventory)])
