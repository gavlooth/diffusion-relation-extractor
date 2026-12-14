import hashlib
import json
from types import SimpleNamespace

import pytest

from dre.train.negatives import CheckedNegatives


@pytest.mark.parametrize(("subject_span", "object_span", "valid"), [
    ((0, 2), (4, 5), True),
    ((-5, -3), (4, 5), False),
    ((0, 2), (4, 9), False),
])
def test_checked_negatives_require_spans_inside_the_source_bytes(tmp_path, subject_span, object_span, valid):
    digest = "a" * 64
    identity = {"source": "redfm", "language": "en", "id": "example", "split": "train"}
    record = SimpleNamespace(record={**identity, "text": "éZXY"}, record_sha256=digest, fully_labelled=False, gold=[])
    assertion = {
        "candidate_id": "b" * 64,
        "predicate_id": "redfm:related",
        "subject_span_bytes": subject_span,
        "object_span_bytes": object_span,
        "subject_text": "é",
        "object_text": "Y",
    }
    data = {"version": 1, "kind": "checked_training_negatives",
            "documents": [{**identity, "record_sha256": digest, "negative_assertions": [assertion]}]}
    for key in ("source_model_sha256", "input_records_sha256", "selection_sha256", "verdicts_sha256"):
        data[key] = digest
    path = tmp_path / "negatives.json"
    payload = json.dumps(data).encode("utf-8")
    path.write_bytes(payload)
    config = {"ontology": {"labels": ["related"]},
              "output_schemas": [{"label_mapping": {"redfm:related": "related"}}]}
    negatives = CheckedNegatives(path, hashlib.sha256(payload).hexdigest(), config)

    if valid:
        assert negatives.for_document(record) == [(0, 2, 4, 5, 0)]
    else:
        with pytest.raises(ValueError, match="source-byte span or surface differs"):
            negatives.for_document(record)
