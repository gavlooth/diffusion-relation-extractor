#!/usr/bin/env python3
"""Run the Rust converters; build heldout identities and deterministic LLM samples."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

LLM_LANGUAGES = ['ca', 'el', 'hi', 'ja', 'ko', 'nl', 'pl', 'pt', 'ru', 'sv', 'vi']


def identity(record):
    result = {key: record.get(key) for key in ['id', 'text', 'language', 'source', 'split', 'source_id', 'source_title']}
    source = record['source']
    result['source_family'] = 'wikipedia' if source in ['sredfm', 'redfm', 'redocred'] else source
    result['page_id'] = record['id'].split('-')[0] if source in ['sredfm', 'redfm'] else None
    if source in ['sredfm', 'redfm', 'redocred'] and record.get('source_title'):
        result['url'] = 'https://' + record['language'] + '.wikipedia.org/wiki/' + quote(record['source_title'].replace(' ', '_'), safe='')
    elif source == 'webred':
        result['url'] = record.get('source_id')
    return result


def shard(entry):
    source, path = entry['source'], Path(entry['path'])
    if source in ['sredfm', 'redfm'] and path.suffix == '.jsonl':
        split, language, _ = path.name.split('.')
        return source, language, 'validation' if split == 'dev' else split
    if source == 'redocred' and path.name.endswith('_revised.json'):
        return source, 'en', 'validation' if path.name.startswith('dev') else path.name.split('_')[0]
    if source == 'klue' and path.name.startswith('klue-re-v1.1_'):
        return source, 'ko', 'validation' if '_dev.' in path.name else 'train'
    if source == 'webred' and path.suffix == '.tfrecord':
        return source, 'en', 'train' if path.stem == 'webred_21' else 'test'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, default=Path('data/relations_sources.json'))
    parser.add_argument('--binary', type=Path, default=Path('rust/target/release/prepare_relations'))
    parser.add_argument('--heldout-only', action='store_true')
    parser.add_argument('--family-links', type=Path, help='Pinned/cached WebRED Wikipedia QID + translated URL JSONL')
    args = parser.parse_args()
    if not args.heldout_only and args.family_links is None:
        parser.error('full preparation requires --family-links for translated WebRED Wikipedia family exclusions')
    if args.family_links:
        companion = json.loads(args.family_links.with_suffix('.manifest.json').read_text())
        snapshot_dir = args.root / 'family_snapshots'
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        temporary = snapshot_dir / 'family_links.jsonl.part'
        digest = hashlib.sha256()
        with args.family_links.open('rb') as source, temporary.open('wb') as target:
            while block := source.read(1024 * 1024):
                digest.update(block)
                target.write(block)
        sha256 = digest.hexdigest()
        if companion.get('output_sha256') != sha256:
            temporary.unlink()
            raise ValueError('family index differs from its completed companion manifest')
        snapshot = snapshot_dir / (sha256 + '.jsonl')
        temporary.replace(snapshot)
        snapshot.with_suffix('.manifest.json').write_text(json.dumps(companion, indent=2) + '\n')
        args.family_links = snapshot
    entries = json.loads(args.inventory.read_text())['files']
    reports = []
    heldout = args.root / 'heldout_texts.jsonl'
    heldout.parent.mkdir(parents=True, exist_ok=True)
    # Heldouts first: evaluation identities exist before any training consumption.
    tasks = [(entry, shard(entry)) for entry in entries if shard(entry)]
    tasks.sort(key=lambda task: (task[1][2] == 'train', task[1]))
    samples = {language: [] for language in LLM_LANGUAGES}
    with heldout.open('w') as identities:
        for entry, (source, language, split) in tasks:
            if args.heldout_only and split == 'train':
                continue
            output = args.root / 'prepared' / source / language / (split + '.jsonl')
            report = args.root / 'reports' / source / language / (split + '.json')
            command = [str(args.binary), '--source', source, '--language', language, '--split', split,
                       '--input', str(args.root / 'raw' / source / entry['path']), '--output', str(output), '--report', str(report)]
            native_index = report.with_suffix('.heldout.jsonl')
            if split != 'train':
                command += ['--heldout-index', str(native_index)]
            if source == 'sredfm':
                command += ['--relations', str(args.root / 'raw/sredfm/relations.tsv')]
            if split == 'train':
                identities.flush()
                command += ['--exclude-heldouts', str(heldout)]
                command += ['--exclude-families', str(args.family_links)]
            subprocess.run(command, check=True)
            summary = json.loads(report.read_text())
            summary['local_path'] = str(output)
            summary['revision'] = entry['revision']
            reports.append(summary)
            if split != 'train':
                with native_index.open() as stream:
                    for line in stream:
                        identities.write(json.dumps(identity(json.loads(line)), ensure_ascii=False) + '\n')
                with output.open() as stream:
                    for line in stream:
                        record = json.loads(line)
                        if source == 'sredfm' and split == 'test' and language in samples:
                            # Stable hash bottom-k: deterministic uniform sample, independent of source order.
                            sample = samples[language]
                            rank = hashlib.sha256(('dre-llm-eval-2026-10-14:' + language + ':' + record['id']).encode()).hexdigest()
                            sample.append((rank, record))
                            if len(sample) > 400:
                                sample.sort(key=lambda pair: pair[0]); del sample[200:]
    llm_dir = args.root / 'llm_eval'
    llm_dir.mkdir(exist_ok=True)
    for language, sample in samples.items():
        sample.sort(key=lambda pair: pair[0])
        with (llm_dir / (language + '.candidates.jsonl')).open('w') as out:
            for _, record in sample[:200]:
                out.write(json.dumps(record, ensure_ascii=False) + '\n')
    manifest = {'converter_version': 'relations-1', 'heldout_only': args.heldout_only, 'shards': reports,
                'decontamination': {'exact_text': 'NFC', 'source_family_keys': ['QID', 'language/page_id', 'URL', 'language/title'],
                                    'minhash': {'shingle_unit': 'Unicode scalar', 'shingle_size': 13, 'sample_size': 128,
                                                'estimator': 'bottom-k union Jaccard', 'threshold': 0.8}}}
    if args.family_links:
        digest = hashlib.sha256()
        with args.family_links.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        manifest['decontamination']['family_links'] = {'local_path': str(args.family_links),
            'bytes': args.family_links.stat().st_size, 'sha256': digest.hexdigest(),
            'licence': companion['metadata_license'],
            'snapshot_date': '2026-10-14', 'metadata_dump_snapshot': companion['snapshot'],
            'source_manifest_sha256': hashlib.sha256(args.family_links.with_suffix('.manifest.json').read_bytes()).hexdigest()}
    (args.root / 'conversion_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
