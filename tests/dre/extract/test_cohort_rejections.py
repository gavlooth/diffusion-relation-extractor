"""A frozen cohort with records that fail validation stops before extraction and names every such record."""

import hashlib
import json
from pathlib import Path

import pytest

from dre.data.documents import DocumentPreparer
from dre.data.tokenizer import Tokenizer
from dre.extract.run import RejectedCohortRecords, _check_each_record, load_cohort, prepare_cohort

TOKENIZER = Path(__file__).resolve().parents[1] / "data/fixtures/fixture_unigram_4099.json"


def _record(identity, text="Ann met Bob in Rome.", label="redocred:P27", **changes):
    span = lambda start, end: dict(start=start, end=end, text=text[start:end])
    record = dict(id=identity, text=text, entities=[
        dict(id=0, mentions=[span(0, 3)], entity_type="PER", source_id=None),
        dict(id=1, mentions=[span(15, 19)], entity_type="LOC", source_id=None)],
        relations=[dict(subject=0, object=1, label=label, evidence=[], evidence_granularity=None, metadata=None)],
        language="en", source="redocred", split="validation", licence="test", annotation_quality="human",
        text_origin="test", source_id=None, source_title=None, converter_version="test")
    record.update(changes)
    return record


def _cohort(tmp_path: Path, records: list[dict]) -> tuple[Path, list[dict], list[bytes]]:
    lines = [json.dumps(record).encode() for record in records]
    source = tmp_path / "validation.jsonl"
    source.write_bytes(b"\n".join(lines) + b"\n")
    rows = [dict(source="redocred", language="en", id=record["id"], partition="report",
                 line_sha256=hashlib.sha256(line).hexdigest()) for record, line in zip(records, lines)]
    manifest = dict(format="diffusion-step0-cohort-v1", source_file=str(source),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), records=rows)
    path = tmp_path / "cohort.json"
    path.write_text(json.dumps(manifest))
    return path, rows, lines


def test_every_record_missing_a_field_is_named_with_its_row_and_reason(tmp_path):
    records = [_record("good"), _record("no-text"), _record("also-good"), _record("no-entities")]
    del records[1]["text"], records[3]["entities"]
    path, rows, _ = _cohort(tmp_path, records)
    with pytest.raises(RejectedCohortRecords) as caught:
        load_cohort(path)
    assert isinstance(caught.value, ValueError) and "no record is skipped or replaced" in str(caught.value)
    assert caught.value.rejected == [
        dict(step="record parsing", cohort_row=1, id="no-text", source="redocred", language="en",
             line_sha256=rows[1]["line_sha256"], reason="invalid prepared record: missing field `text`"),
        dict(step="record parsing", cohort_row=3, id="no-entities", source="redocred", language="en",
             line_sha256=rows[3]["line_sha256"], reason="invalid prepared record: missing field `entities`"),
    ]


def test_preparation_names_span_label_and_capacity_failures_and_keeps_the_good_cohort(tmp_path):
    long_text = "Ann met Bob in Rome. " + "word " * 200
    records = [_record("good"),
               _record("span", entities=[dict(id=0, mentions=[dict(start=0, end=3, text="Bob")], entity_type="PER",
                                              source_id=None),
                                         dict(id=1, mentions=[dict(start=15, end=19, text="Rome")], entity_type="LOC",
                                              source_id=None)]),
               _record("label", label="redocred:P999"),
               _record("long", text=long_text)]
    path, rows, lines = _cohort(tmp_path, records)
    loaded, loaded_lines, cohort = load_cohort(path)
    preparer = DocumentPreparer(Tokenizer(TOKENIZER), {"redocred:P27": 0}, 64, None, "scoring")
    with pytest.raises(RejectedCohortRecords) as caught:
        prepare_cohort(preparer, cohort["records"], loaded_lines)
    rejected = {entry["id"]: entry for entry in caught.value.rejected}
    assert sorted(rejected) == ["label", "long", "span"]
    assert {entry["step"] for entry in rejected.values()} == {"document preparation"}
    assert [rejected[name]["cohort_row"] for name in ("span", "label", "long")] == [1, 2, 3]
    assert rejected["span"]["reason"] == "span mismatch [0,3) expected 'Bob'"
    assert rejected["label"]["reason"] == "ontology lacks redocred:P999"
    assert rejected["long"]["reason"] == "more tokens than the encoder's capacity of 64"
    good = prepare_cohort(preparer, cohort["records"][:1], loaded_lines[:1])
    assert [document.record["id"] for document in good] == ["good"]


def test_errors_that_are_not_about_the_input_are_not_attributed_to_a_record():
    rows = [dict(id="a", source="redocred", language="en", line_sha256="0" * 64)]

    def device_failure(_):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="CUDA error"):
        _check_each_record("document preparation", rows, [b"{}"], device_failure)
