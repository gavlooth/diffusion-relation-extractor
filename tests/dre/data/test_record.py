"""Record identity: the JSON the Rust build writes for a record. Expected strings were written by serde_json 1.0.154."""

import json

import pytest

from dre.data.record import parse_record, record_json, validate, value_json


def test_numbers_are_spelled_as_serde_json_spells_them():
    values = [0.0, -0.0, 1.0, 0.1, 1e-5, 1.5e-6, 123456789012345.6, 1e15, 1e16, 1.25e16, 1e21, -2.5e-300,
              0.81103515625, 100000.0, 5e-324, 18446744073709551616, -9223372036854775809]
    assert value_json(values) == (
        "[0.0,-0.0,1.0,0.1,0.00001,1.5e-6,123456789012345.6,1000000000000000.0,1e+16,1.25e+16,1e+21,"
        "-2.5e-300,0.81103515625,100000.0,5e-324,1.8446744073709552e+19,-9.223372036854776e+18]"
    )


def test_a_record_is_written_in_field_order_with_unknown_fields_dropped():
    line = json.dumps({
        "id": "x", "text": "Ab \u00e9",
        "entities": [{"id": 0, "mentions": [{"start": 0, "end": 2, "text": "Ab", "annotation_surfaceform": "AB"}],
                      "entity_type": "PER", "extra": 1}],
        "relations": [{"subject": 0, "object": 0, "label": "redfm:x", "evidence": [],
                       "metadata": {"z": 1.0, "a": [1e-7, None]}}],
        "language": "en", "source": "redfm", "split": "train", "licence": "l", "annotation_quality": "q",
        "text_origin": "o", "converter_version": "v", "unknown": True,
    })
    assert record_json(parse_record(line)) == (
        '{"id":"x","text":"Ab é","entities":[{"id":0,"mentions":[{"start":0,"end":2,"text":"Ab",'
        '"annotation_surfaceform":"AB"}],"entity_type":"PER","source_id":null}],"relations":[{"subject":0,'
        '"object":0,"label":"redfm:x","evidence":[],"evidence_granularity":null,"metadata":{"a":[1e-7,null],'
        '"z":1.0}}],"language":"en","source":"redfm","split":"train","licence":"l","annotation_quality":"q",'
        '"text_origin":"o","source_id":null,"source_title":null,"converter_version":"v"}'
    )


def _record(**changes):
    record = {"id": "r", "text": "Anna lives in Bilbo.", "language": "en", "source": "redfm", "split": "train",
              "licence": "l", "annotation_quality": "q", "text_origin": "o", "converter_version": "v",
              "entities": [{"id": 0, "mentions": [{"start": 0, "end": 4, "text": "Anna"}], "entity_type": "PER"},
                           {"id": 1, "mentions": [{"start": 14, "end": 19, "text": "Bilbo"}], "entity_type": "LOC"}],
              "relations": [{"subject": 0, "object": 1, "label": "redfm:residence", "evidence": []}]}
    record.update(changes)
    return record


def test_spans_that_do_not_slice_their_text_are_refused():
    validate(_record(), _record()["text"].encode())
    moved = _record(entities=[{"id": 0, "mentions": [{"start": 1, "end": 5, "text": "Anna"}], "entity_type": "PER"},
                              _record()["entities"][1]])
    with pytest.raises(ValueError, match="span mismatch"):
        validate(moved, moved["text"].encode())
    inside_character = _record(text="Ånna", entities=[
        {"id": 0, "mentions": [{"start": 1, "end": 2, "text": "\x85"}], "entity_type": "PER"}], relations=[])
    with pytest.raises(ValueError, match="span mismatch"):
        validate(inside_character, inside_character["text"].encode())
    past_end = _record(entities=[
        {"id": 0, "mentions": [{"start": 14, "end": 99, "text": "Bilbo."}], "entity_type": "LOC"}], relations=[])
    with pytest.raises(ValueError, match="span mismatch"):
        validate(past_end, past_end["text"].encode())


def test_unnamespaced_labels_and_outside_entities_are_refused():
    with pytest.raises(ValueError, match="unnamespaced"):
        validate(_record(relations=[{"subject": 0, "object": 1, "label": "residence", "evidence": []}]),
                 _record()["text"].encode())
    with pytest.raises(ValueError, match="outside entity list"):
        validate(_record(relations=[{"subject": 0, "object": 2, "label": "redfm:x", "evidence": []}]),
                 _record()["text"].encode())
    with pytest.raises(ValueError, match="outside entity list"):
        validate(_record(relations=[{"subject": -1, "object": 1, "label": "redfm:x", "evidence": []}]),
                 _record()["text"].encode())
    with pytest.raises(ValueError, match="outside entity list"):
        validate(_record(relations=[{"subject": 0, "object": -1, "label": "redfm:x", "evidence": []}]),
                 _record()["text"].encode())
