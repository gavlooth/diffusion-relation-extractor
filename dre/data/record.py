"""One prepared relation record (one JSONL line) and its identity hashes.

Mirrors `Record` in `rust/src/data/mod.rs`. A record's hash is the sha256 of the JSON the Rust build writes for
it (`Record::sha256`, `serde_json::to_vec`): struct fields in declaration order, absent optional fields as
`null`, unknown fields dropped, object keys of free-form `metadata` sorted, numbers spelled as serde_json 1.0.154
spells them. The trusted-fact inventory is keyed by that hash.
"""

import hashlib
import json
import math

_SPAN_FIELDS = ("start", "end", "text")
_ENTITY_FIELDS = ("id", "mentions", "entity_type", "source_id")
_RELATION_FIELDS = ("subject", "object", "label", "evidence", "evidence_granularity", "metadata")
_RECORD_FIELDS = (
    "id", "text", "entities", "relations", "language", "source", "split", "licence", "annotation_quality",
    "text_origin", "source_id", "source_title", "converter_version",
)
_OPTIONAL = {"source_id", "source_title", "evidence_granularity", "metadata", "annotation_surfaceform"}

_U64_LIMIT = 1 << 64
_I64_LOWEST = -(1 << 63)


def float_text(value: float) -> str:
    """A finite float as serde_json 1.0.154 writes it (the `zmij` crate 1.0.23, `write`).

    Shortest round-trip digits; plain notation when the decimal exponent of the first digit is in -5..=15,
    else `d.ddde+X` / `d.ddde-X`. Python's `repr` gives the same shortest digits.
    """
    if value != value or value in (float("inf"), float("-inf")):
        return "null"
    sign = "-" if math.copysign(1.0, value) < 0 else ""
    value = abs(value)
    if value == 0:
        return sign + "0.0"
    text = repr(value)
    mantissa, _, exponent = text.partition("e")
    exponent = int(exponent) if exponent else 0
    point = mantissa.find(".")
    if point < 0:
        point = len(mantissa)
    every_digit = mantissa.replace(".", "")
    leading_zeros = len(every_digit) - len(every_digit.lstrip("0"))
    digits = every_digit.strip("0")
    first_digit_exponent = point - 1 - leading_zeros + exponent
    length = len(digits)
    if -5 <= first_digit_exponent <= 15:
        if length - 1 <= first_digit_exponent:
            return sign + digits + "0" * (first_digit_exponent + 1 - length) + ".0"
        if first_digit_exponent >= 0:
            return sign + digits[: first_digit_exponent + 1] + "." + digits[first_digit_exponent + 1:]
        return sign + "0." + "0" * (-first_digit_exponent - 1) + digits
    fraction = "." + digits[1:] if length > 1 else ""
    exponent_sign = "+" if first_digit_exponent >= 0 else "-"
    return f"{sign}{digits[0]}{fraction}e{exponent_sign}{abs(first_digit_exponent)}"


def value_json(value) -> str:
    """A parsed JSON value written as serde_json writes a `serde_json::Value` (keys sorted, compact)."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        # serde_json keeps integers in u64 or i64; anything wider is read as f64.
        return str(value) if _I64_LOWEST <= value < _U64_LIMIT else float_text(float(value))
    if isinstance(value, float):
        return float_text(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(value_json(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + value_json(value[key]) for key in sorted(value)
        ) + "}"
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def _struct_json(value: dict, fields, where: str) -> str:
    parts = []
    for field in fields:
        if field not in value and field not in _OPTIONAL:
            raise ValueError(f"invalid prepared record: missing field `{field}` in {where}")
        parts.append(json.dumps(field) + ":" + value_json(value.get(field)))
    return "{" + ",".join(parts) + "}"


def _span_json(span: dict) -> str:
    text = _struct_json(span, _SPAN_FIELDS, "span")
    surface = span.get("annotation_surfaceform")
    if surface is None:
        return text
    return text[:-1] + ',"annotation_surfaceform":' + value_json(surface) + "}"


def record_json(record: dict) -> str:
    """The JSON the Rust build writes for this record."""
    parts = []
    for field in _RECORD_FIELDS:
        if field not in record and field not in _OPTIONAL:
            raise ValueError(f"invalid prepared record: missing field `{field}`")
        value = record.get(field)
        if field == "entities":
            text = "[" + ",".join(
                "{" + ",".join(
                    json.dumps(key) + ":" + (
                        "[" + ",".join(_span_json(span) for span in entity["mentions"]) + "]"
                        if key == "mentions" else value_json(entity.get(key))
                    )
                    for key in _ENTITY_FIELDS
                ) + "}"
                for entity in value
            ) + "]"
        elif field == "relations":
            text = "[" + ",".join(
                "{" + ",".join(
                    json.dumps(key) + ":" + (
                        "[" + ",".join(_span_json(span) for span in relation["evidence"]) + "]"
                        if key == "evidence" else value_json(relation.get(key))
                    )
                    for key in _RELATION_FIELDS
                ) + "}"
                for relation in value
            ) + "]"
        else:
            text = value_json(value)
        parts.append(json.dumps(field) + ":" + text)
    return "{" + ",".join(parts) + "}"


def record_sha256(record: dict) -> str:
    return hashlib.sha256(record_json(record).encode("utf-8")).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_span(text: bytes, span: dict) -> None:
    start, end, expected = span["start"], span["end"], span["text"]
    # A slice equal to complete UTF-8 bytes starts and ends on character boundaries.
    if not (0 <= start < end <= len(text)) or text[start:end] != expected.encode("utf-8"):
        raise ValueError(f"span mismatch [{start},{end}) expected {expected!r}")


def validate(record: dict, text: bytes) -> None:
    """Rust `Record::validate`: offsets and entity references agree with the source text."""
    entities = record["entities"]
    for index, entity in enumerate(entities):
        for field in _ENTITY_FIELDS:
            if field not in entity and field not in _OPTIONAL:
                raise ValueError(f"invalid prepared record: missing field `{field}` in entity")
        if entity["id"] != index or not entity["mentions"]:
            raise ValueError("invalid entity IDs/empty mentions")
        for mention in entity["mentions"]:
            _check_span(text, mention)
    prefix = record["source"] + ":"
    for relation in record["relations"]:
        for field in _RELATION_FIELDS:
            if field not in relation and field not in _OPTIONAL:
                raise ValueError(f"invalid prepared record: missing field `{field}` in relation")
        if not (0 <= relation["subject"] < len(entities)) or not (0 <= relation["object"] < len(entities)):
            raise ValueError("relation entity outside entity list")
        label = relation["label"]
        if label != "NO_RELATION" and not label.startswith(prefix):
            raise ValueError("unnamespaced label")
        for evidence in relation["evidence"]:
            _check_span(text, evidence)


def parse_record(line: bytes | str) -> dict:
    """One JSONL line as a record, refusing a line that lacks a required field."""
    record = json.loads(line)
    for field in _RECORD_FIELDS:
        if field not in record and field not in _OPTIONAL:
            raise ValueError(f"invalid prepared record: missing field `{field}`")
    return record
