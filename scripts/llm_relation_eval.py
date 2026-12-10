#!/usr/bin/env python3
"""Prepare Luna task batches and strictly aggregate every candidate verdict."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

LANGUAGES = ['ca', 'el', 'hi', 'ja', 'ko', 'nl', 'pl', 'pt', 'ru', 'sv', 'vi']


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def evaluation_id(record):
    return record['source'] + ':' + record['language'] + ':' + record['id']


def judged_input(record):
    uid = evaluation_id(record)
    relations = [{'id': uid + ':' + str(i), 'subject': relation['subject'], 'object': relation['object'],
                  'label': relation['label'], 'predicate': relation['label'].split(':', 1)[1]}
                 for i, relation in enumerate(record['relations'])]
    return {'evaluation_id': uid, 'language': record['language'], 'text': record['text'],
            'entities': record['entities'], 'candidate_relations': relations}


def verified_candidates(directory, input_documents):
    """Freeze all candidates in memory and compare them before publishing any shard."""
    samples = {}
    seen = {}
    for language in LANGUAGES:
        samples[language] = list(lines(directory / (language + '.candidates.jsonl')))
        for record in samples[language]:
            uid = evaluation_id(record)
            if record['language'] != language:
                raise ValueError('sampled document in wrong language shard: ' + uid)
            if uid not in input_documents:
                raise ValueError('extra sampled document: ' + uid)
            if judged_input(record) != input_documents[uid]:
                raise ValueError('sampled document differs from judged input: ' + uid)
            if uid in seen and seen[uid] != record:
                raise ValueError('conflicting duplicate sampled document: ' + uid)
            seen[uid] = record
    missing = input_documents.keys() - seen.keys()
    if missing:
        raise ValueError('missing sampled documents: ' + ', '.join(sorted(missing)))
    return samples


def prepare(args):
    directory = args.work / 'batches'
    directory.mkdir(parents=True, exist_ok=True)
    (args.work / 'verdicts').mkdir(exist_ok=True)
    records = []
    for language in LANGUAGES:
        for record in lines(args.candidates / (language + '.candidates.jsonl')):
            records.append(judged_input(record))
    batches = []
    for i, start in enumerate(range(0, len(records), 100)):
        batch = records[start:start + 100]
        path = directory / f'batch_{i:03d}.jsonl'
        path.write_text(''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in batch))
        batches.append({'path': str(path), 'documents': len(batch),
                        'relations': sum(len(record['candidate_relations']) for record in batch),
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {'model': 'gpt-6-luna-task', 'temperature': 'host default; not exposed by task interface',
                'prompt_sha256': hashlib.sha256((args.work / 'PROMPT.md').read_bytes()).hexdigest(),
                'languages': LANGUAGES, 'documents': len(records),
                'relations': sum(batch['relations'] for batch in batches), 'batches': batches}
    (args.work / 'batch_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


def audit(args):
    manifest = json.loads((args.work / 'batch_manifest.json').read_text())
    report = {'missing_batches': [], 'mismatches': [], 'checked_batches': 0}
    for batch in manifest['batches']:
        path = Path(batch['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != batch['sha256']:
            raise ValueError('batch changed: ' + str(path))
        output = args.work / 'verdicts' / path.name
        if not output.exists():
            report['missing_batches'].append(path.name)
            continue
        expected = list(lines(path))
        actual = list(lines(output))
        report['checked_batches'] += 1
        for position in range(max(len(expected), len(actual))):
            wanted = expected[position] if position < len(expected) else None
            observed = actual[position] if position < len(actual) else None
            reasons = []
            wanted_ids = {r['id'] for r in wanted['candidate_relations']} if wanted else set()
            document_valid = isinstance(observed, dict)
            verdicts = observed.get('verdicts') if document_valid else None
            verdicts_valid = isinstance(verdicts, list)
            observed_ids = [r['relation_id'] for r in verdicts
                            if isinstance(r, dict) and isinstance(r.get('relation_id'), str)] if verdicts_valid else []
            if wanted is None:
                reasons.append('extra output line')
            elif observed is None:
                reasons.append('missing output line')
            elif not document_valid:
                reasons.append('invalid document schema')
            else:
                if observed.get('evaluation_id') != wanted['evaluation_id']:
                    reasons.append('evaluation_id differs from input at same position')
                if set(observed_ids) != wanted_ids:
                    reasons.append('relation_id set differs from input at same position')
                if len(observed_ids) != len(set(observed_ids)):
                    reasons.append('duplicate relation verdict IDs')
                if set(observed) != {'evaluation_id', 'verdicts'}:
                    reasons.append('invalid document schema')
                if not verdicts_valid or any(
                    not isinstance(r, dict) or set(r) != {'relation_id', 'verdict'}
                    or not isinstance(r.get('relation_id'), str)
                    or r.get('verdict') not in ['supported', 'unsupported']
                    for r in verdicts
                ):
                    reasons.append('invalid relation verdict schema')
            if reasons:
                report['mismatches'].append({'batch': path.name, 'line': position + 1, 'reasons': reasons,
                    'expected_evaluation_id': wanted.get('evaluation_id') if wanted else None,
                    'observed_evaluation_id': observed.get('evaluation_id') if document_valid else None,
                    'missing_relation_ids': sorted(wanted_ids - set(observed_ids)),
                    'extra_relation_ids': sorted(set(observed_ids) - wanted_ids)})
    (args.work / 'verdict_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def aggregate(args):
    manifest = json.loads((args.work / 'batch_manifest.json').read_text())
    checked = audit(args)
    if checked['missing_batches'] or checked['mismatches']:
        raise ValueError('verdict completeness/position audit failed; see ' + str(args.work / 'verdict_audit.json'))
    input_documents = {}
    duplicate_inputs = duplicate_outputs = 0
    verdicts = {}
    for batch in manifest['batches']:
        path = Path(batch['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != batch['sha256']:
            raise ValueError('batch changed: ' + str(path))
        expected = {}
        for record in lines(path):
            uid = record['evaluation_id']
            if uid in input_documents:
                if input_documents[uid] != record:
                    raise ValueError('conflicting repeated input document: ' + uid)
                duplicate_inputs += 1
            else:
                input_documents[uid] = record
            expected[uid] = {r['id'] for r in record['candidate_relations']}
        output = args.work / 'verdicts' / path.name
        seen = set()
        for result in lines(output):
            uid = result['evaluation_id']
            if set(result) != {'evaluation_id', 'verdicts'} or uid not in expected:
                raise ValueError('unexpected evaluation document: ' + uid)
            seen.add(uid)
            decisions = {}
            for item in result['verdicts']:
                rid = item['relation_id']
                if set(item) != {'relation_id', 'verdict'} or rid not in expected[uid] or rid in decisions:
                    raise ValueError('unexpected/duplicate relation: ' + rid)
                if item['verdict'] not in ['supported', 'unsupported']:
                    raise ValueError('invalid verdict: ' + rid)
                decisions[rid] = item['verdict']
            if set(decisions) != expected[uid]:
                raise ValueError('missing candidate decisions: ' + uid)
            if uid in verdicts:
                if verdicts[uid] != decisions:
                    raise ValueError('conflicting repeated document verdicts: ' + uid)
                duplicate_outputs += 1
            else:
                verdicts[uid] = decisions
        if seen != set(expected):
            raise ValueError('missing document decisions: ' + str(output))
    samples = verified_candidates(args.candidates, input_documents)
    stats = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for language in LANGUAGES:
        count = collections.Counter()
        source_records = {}
        with (args.output / (language + '.jsonl')).open('w') as out:
            for record in samples[language]:
                uid = evaluation_id(record)
                count['sampled_rows'] += 1
                if uid in source_records:
                    if source_records[uid] != record:
                        raise ValueError('conflicting duplicate sampled document: ' + uid)
                    count['duplicate_sampled_rows'] += 1
                    continue
                source_records[uid] = record
                record = dict(record)
                decisions = verdicts.pop(uid)
                supported = []
                for i, relation in enumerate(record['relations']):
                    verdict = decisions[uid + ':' + str(i)]
                    count[verdict] += 1
                    if verdict == 'supported':
                        supported.append(relation)
                record['relations'] = supported
                record['annotation_quality'] = 'llm_checked_silver'
                record['evaluation_verification'] = {'model': manifest['model'], 'prompt_sha256': manifest['prompt_sha256'],
                                                     'candidate_verdicts': decisions}
                count['documents'] += 1
                count['documents_with_supported_relations'] += bool(supported)
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
        count['candidate_relations'] = count['supported'] + count['unsupported']
        count['unique_documents'] = count['documents']
        stats[language] = {**count, 'silver_agreement_rate': count['supported'] / count['candidate_relations'] if count['candidate_relations'] else None}
    if verdicts:
        raise ValueError('unconsumed judgments')
    cost = json.loads(args.cost.read_text())
    report = {**manifest, 'statistics': stats, 'cost': cost,
              'unique_documents': sum(row['unique_documents'] for row in stats.values()),
              'duplicate_input_rows': duplicate_inputs, 'duplicate_verdict_rows': duplicate_outputs,
              'metric_note': 'Support rate against sampled silver assertions, not human-gold accuracy or exhaustive true-negative annotation.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'audit', 'aggregate'])
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--work', type=Path, default=Path('data/llm_eval'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cost', type=Path, help='Host-reported model/cost/temperature JSON; never estimate an unavailable charge as zero')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args)
    elif args.action == 'audit':
        print(json.dumps(audit(args), indent=2))
    else:
        if args.output is None or args.cost is None:
            parser.error('aggregate requires --output and --cost')
        aggregate(args)


if __name__ == '__main__':
    main()
