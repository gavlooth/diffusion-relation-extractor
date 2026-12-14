"""Read the hash-pinned checked negative assertions without extending source judgements."""

import hashlib
import json
from pathlib import Path
import re

from dre.data.documents import native_label_indices

_SHA256 = re.compile('[0-9a-f]{64}\\Z')


class CheckedNegatives:
    def __init__(self, path, sha256, config):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError('checked training negative file SHA256 differs from recorded input')
        value = json.loads(data)
        if value['version'] != 1 or value['kind'] != 'checked_training_negatives' or not all(
                _SHA256.fullmatch(value[key]) for key in ('source_model_sha256', 'input_records_sha256',
                                                          'selection_sha256', 'verdicts_sha256')):
            raise ValueError('invalid checked training negative provenance')
        labels = native_label_indices(config)
        self.documents = {}
        ids = set()
        assertions = 0
        for document in value['documents']:
            if document['split'] != 'train' or document['source'] not in ('redfm', 'sredfm') or not (
                    document['language'] and document['id'] and _SHA256.fullmatch(document['record_sha256'])):
                raise ValueError('checked negatives require identified REDFM/SREDFM training records')
            indexed, seen = [], set()
            for assertion in document['negative_assertions']:
                candidate = assertion['candidate_id']
                native = assertion['predicate_id']
                if native == 'NO_RELATION' or not native.startswith(document['source'] + ':') or native not in labels:
                    raise ValueError('invalid checked negative predicate')
                if not _SHA256.fullmatch(candidate) or candidate in ids:
                    raise ValueError('invalid or repeated checked negative assertion')
                ids.add(candidate)
                ss, se = assertion['subject_span_bytes']
                os, oe = assertion['object_span_bytes']
                key = ss, se, os, oe, labels[native]
                if key in seen:
                    raise ValueError('duplicate exact checked negative assertion')
                seen.add(key)
                indexed.append((key, assertion['subject_text'], assertion['object_text']))
                assertions += 1
            key = document['source'], document['language'], document['id']
            if key in self.documents:
                raise ValueError('duplicate checked training document')
            self.documents[key] = document['record_sha256'], indexed
        if not assertions:
            raise ValueError('checked training negative input has no assertions')

    def for_document(self, document):
        record = document.record
        key = record['source'], record['language'], record['id']
        if key not in self.documents:
            return ()
        sha256, indexed = self.documents[key]
        if record['split'] != 'train' or document.record_sha256 != sha256:
            raise ValueError('checked negative record identity differs')
        text = record['text'].encode('utf-8')
        triples = document.trusted_facts if document.fully_labelled else {
            (g.subject, g.object, g.label) for g in document.gold}
        tuples = []
        for (ss, se, os, oe, label), subject, object_ in indexed:
            if not (0 <= ss < se <= len(text) and 0 <= os < oe <= len(text) and text[ss:se] == subject.encode('utf-8')
                    and text[os:oe] == object_.encode('utf-8')):
                raise ValueError('checked negative source-byte span or surface differs')
            for s, o, relation in triples:
                if relation != label:
                    continue
                mentions = lambda entity: {(m['start'], m['end']) for m in record['entities'][entity]['mentions']}
                if (ss, se) in mentions(s) and (os, oe) in mentions(o):
                    raise ValueError('checked negative contradicts a labelled positive')
            tuples.append((ss, se, os, oe, label))
        return tuples
