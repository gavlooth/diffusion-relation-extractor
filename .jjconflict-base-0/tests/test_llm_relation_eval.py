"""CPU-only regressions for binding verdicts to the exact judged assertions."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

spec = importlib.util.spec_from_file_location(
    'llm_relation_eval', Path(__file__).resolve().parents[1] / 'scripts/llm_relation_eval.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.candidates = self.root / 'candidates'
        self.candidates.mkdir()
        self.work = self.root / 'work'
        self.work.mkdir()
        (self.work / 'PROMPT.md').write_text('Frozen prompt')
        self.cost = self.root / 'cost.json'
        self.cost.write_text('{}')
        self.record = {
            'source': 'sredfm', 'language': 'ca', 'id': 'document', 'text': 'Alice met Bob.',
            'entities': [
                {'id': 0, 'mentions': [{'start': 0, 'end': 5, 'text': 'Alice'}]},
                {'id': 1, 'mentions': [{'start': 10, 'end': 13, 'text': 'Bob'}]},
            ],
            'relations': [
                {'subject': 0, 'object': 1, 'label': 'sredfm:country'},
                {'subject': 0, 'object': 1, 'label': 'sredfm:place of birth'},
            ],
        }
        for language in evaluation.LANGUAGES:
            self.write_candidates(language, [self.record] if language == 'ca' else [])
        with contextlib.redirect_stdout(io.StringIO()):
            evaluation.prepare(SimpleNamespace(work=self.work, candidates=self.candidates))
        uid = evaluation.evaluation_id(self.record)
        result = {'evaluation_id': uid, 'verdicts': [
            {'relation_id': uid + ':0', 'verdict': 'supported'},
            {'relation_id': uid + ':1', 'verdict': 'unsupported'},
        ]}
        (self.work / 'verdicts/batch_000.jsonl').write_text(json.dumps(result) + '\n')

    def write_candidates(self, language, records):
        (self.candidates / (language + '.candidates.jsonl')).write_text(
            ''.join(json.dumps(record) + '\n' for record in records))

    def aggregate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            evaluation.aggregate(SimpleNamespace(
                work=self.work, candidates=self.candidates, output=self.root / 'checked', cost=self.cost))

    def test_unchanged_candidates_keep_only_supported_assertions(self):
        self.aggregate()
        result = json.loads((self.root / 'checked/ca.jsonl').read_text())
        self.assertEqual(result['relations'], self.record['relations'][:1])
        self.assertEqual(result['text'], self.record['text'])
        self.assertEqual(result['entities'], self.record['entities'])
        self.assertEqual(result['annotation_quality'], 'llm_checked_silver')

    def test_changed_judged_fields_fail_before_creating_checked_shards(self):
        mutations = [
            lambda r: r.update(text='Different source.'),
            lambda r: r['entities'][0]['mentions'][0].update(start=1),
            lambda r: r['relations'][0].update(label='sredfm:spouse'),
            lambda r: r['relations'][0].update(subject=1, object=0),
            lambda r: r['relations'].reverse(),
            lambda r: r['relations'].pop(),
            lambda r: r['relations'].append(dict(r['relations'][0])),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                record = copy.deepcopy(self.record)
                mutate(record)
                self.write_candidates('ca', [record])
                with self.assertRaisesRegex(ValueError, 'differs from judged input'):
                    self.aggregate()
                self.assertFalse((self.root / 'checked').exists())

    def test_missing_extra_and_wrong_language_candidates_fail_before_publication(self):
        extra = dict(self.record, id='extra')
        cases = [([], 'missing sampled'), ([self.record, extra], 'extra sampled')]
        for records, message in cases:
            with self.subTest(message=message):
                self.write_candidates('ca', records)
                with self.assertRaisesRegex(ValueError, message):
                    self.aggregate()
                self.assertFalse((self.root / 'checked').exists())
        self.write_candidates('ca', [])
        self.write_candidates('el', [self.record])
        with self.assertRaisesRegex(ValueError, 'wrong language shard'):
            self.aggregate()
        self.assertFalse((self.root / 'checked').exists())

    def test_identical_duplicate_samples_remain_deduplicated(self):
        self.write_candidates('ca', [self.record, self.record])
        self.aggregate()
        rows = (self.root / 'checked/ca.jsonl').read_text().splitlines()
        self.assertEqual(len(rows), 1)
        report = json.loads((self.root / 'checked/report.json').read_text())
        self.assertEqual(report['statistics']['ca']['duplicate_sampled_rows'], 1)

    def test_malformed_verdicts_are_recorded_without_aborting_the_audit(self):
        uid = evaluation.evaluation_id(self.record)
        cases = [
            'not a document', [], 7,
            {'evaluation_id': uid, 'verdicts': 'not a list'},
            *({'evaluation_id': uid, 'verdicts': [entry]}
              for entry in ('not an object', [], None, 7,
                            {'relation_id': [], 'verdict': 'supported'})),
        ]
        for result in cases:
            with self.subTest(result=result):
                (self.work / 'verdicts/batch_000.jsonl').write_text(json.dumps(result) + '\n')
                report = evaluation.audit(SimpleNamespace(work=self.work))
                self.assertEqual(report['checked_batches'], 1)
                self.assertEqual(len(report['mismatches']), 1)
                self.assertEqual(report['mismatches'][0]['line'], 1)
                self.assertEqual(report, json.loads((self.work / 'verdict_audit.json').read_text()))
                with self.assertRaises(ValueError):
                    self.aggregate()
                self.assertFalse((self.root / 'checked').exists())


if __name__ == '__main__':
    unittest.main()
