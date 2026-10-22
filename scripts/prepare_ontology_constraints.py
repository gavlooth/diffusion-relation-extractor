#!/usr/bin/env python3
"""Snapshot Wikidata property constraints and derive inactive train-only candidates.

Input is the already decontaminated prepared corpus; no validation/test files are opened.
Network requests identify this application and start at most once per second.
"""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

MANDATORY = 'Q21502408'
# Q21510862 is symmetric, not asymmetric. No antisymmetry is inferred from it.
KINDS = {'Q19474404': 'cardinality', 'Q21503250': 'domain', 'Q21510865': 'range',
         'Q21502838': 'mutual_exclusion'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ids(snaks):
    return [s.get('datavalue', {}).get('value', {}).get('id') for s in snaks
            if isinstance(s.get('datavalue', {}).get('value'), dict)
            and s['datavalue']['value'].get('id')]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-root', type=Path, required=True)
    parser.add_argument('--relations', type=Path, required=True, help='Pinned SREDFM relations.tsv')
    parser.add_argument('--output', type=Path, default=Path('data/ontology_constraints'))
    parser.add_argument('--min-support', type=int, default=1000)
    parser.add_argument('--min-opportunities', type=int, default=100)
    args = parser.parse_args()
    output = args.output
    source_map = {s: collections.defaultdict(set) for s in ('sredfm', 'redfm', 'redocred', 'webred', 'klue')}
    inventory = args.relations.read_bytes()
    for row in inventory.decode().splitlines():
        prop, name, *_ = row.split('\t')
        source_map['sredfm'][prop].add('sredfm:' + name)
    provenance = []
    derived = {s: [] for s in source_map}
    # Silver positive-only data does not support absence-based structural derivation. Its
    # 400-property inventory supplies names without scanning 12 million silver documents.
    for source in ('redfm', 'redocred', 'webred', 'klue'):
        support = collections.Counter()
        opportunities = collections.Counter()
        reverse = collections.Counter()
        functional = collections.Counter()
        domains = collections.defaultdict(set)
        ranges = collections.defaultdict(set)
        typed = collections.Counter()
        complete_support = collections.Counter()
        cooccurrence = collections.Counter()
        for path in sorted((args.prepared_root / source).glob('*/train.jsonl')):
            digest = hashlib.sha256()
            records = 0
            with path.open('rb') as handle:
                for line in handle:
                    digest.update(line)
                    record = json.loads(line)
                    if record['split'] != 'train':
                        raise ValueError(f'non-training record in {path}')
                    records += 1
                    by_label = collections.defaultdict(set)
                    for relation in record['relations']:
                        label = relation['label']
                        metadata = relation.get('metadata') or {}
                        prop = metadata.get('predicate_id')
                        if source == 'redocred':
                            prop = label.split(':', 1)[1] if ':' in label else None
                        if source == 'webred':
                            candidate = metadata.get('candidate_label', label)
                            prop = candidate.split(':', 1)[1] if ':' in candidate else None
                            if prop:
                                source_map[source][prop].add(candidate)
                        elif prop and label != 'NO_RELATION':
                            source_map[source][prop].add(label)
                        if label == 'NO_RELATION':
                            continue
                        by_label[label].add((relation['subject'], relation['object']))
                    if source == 'redocred':
                        observed = sorted(by_label)
                        for index, label in enumerate(observed):
                            complete_support[label] += len(by_label[label])
                            for other in observed[index + 1:]:
                                cooccurrence[label, other] += len(by_label[label] & by_label[other])
                    for label, pairs in by_label.items():
                        support[label] += len(pairs)
                        for s, o in pairs:
                            # Dataset NER tags are useful observed candidates but are never
                            # silently equated with the Wikidata class system.
                            st = record['entities'][s]['entity_type']
                            ot = record['entities'][o]['entity_type']
                            if st not in ('', 'unknown') and ot not in ('', 'unknown'):
                                typed[label] += 1
                                domains[label].add(st)
                                ranges[label].add(ot)
                        if source == 'redocred':
                            groups = collections.defaultdict(set)
                            for s, o in pairs:
                                groups[s].add(o)
                            opportunities[label] += len(groups)
                            reverse[label] += sum((o, s) in pairs for s, o in pairs)
                            functional[label] += sum(len(v) > 1 for v in groups.values())
            provenance.append({'path': str(path), 'sha256': digest.hexdigest(), 'records': records, 'split': 'train'})
        for label, n in sorted(support.items()):
            if n < args.min_support:
                continue
            def candidate(rule, count):
                return {'rule': rule, 'support': n, 'opportunities': count, 'violations': 0,
                        'active': False, 'source': 'decontaminated training only; ontology review required'}
            if typed[label] == n:
                derived[source].append(candidate({'kind': 'type_domain_range', 'label': label,
                    'domain': sorted(domains[label]), 'range': sorted(ranges[label])}, n))
            if opportunities[label] >= args.min_opportunities:
                if reverse[label] == 0:
                    derived[source].append(candidate({'kind': 'antisymmetric', 'label': label}, opportunities[label]))
                if functional[label] == 0:
                    derived[source].append(candidate({'kind': 'cardinality', 'label': label,
                        'anchor': 'subject', 'maximum': 1}, opportunities[label]))
        for index, label in enumerate(sorted(complete_support)):
            for other in sorted(complete_support)[index + 1:]:
                n = min(complete_support[label], complete_support[other])
                pair_opportunities = complete_support[label] + complete_support[other]
                if n >= args.min_support and pair_opportunities >= args.min_opportunities and cooccurrence[label, other] == 0:
                    derived[source].append({'rule': {'kind': 'mutual_exclusion', 'labels': [label, other], 'scope': 'directed_pair'},
                        'support': n, 'opportunities': pair_opportunities, 'violations': 0, 'active': False,
                        'source': 'exhaustive decontaminated training same-pair label sets; ontology review required'})
    properties = sorted(set().union(*(set(m) for m in source_map.values())), key=lambda p: int(p[1:]))
    snapshots = []
    declarations = collections.defaultdict(list)
    last_start = 0.0
    for number, prop in enumerate(properties, 1):
        if not prop.startswith('P') or not prop[1:].isdigit():
            raise ValueError(f'invalid property {prop!r}')
        path = output / 'wikidata' / (prop + '.json')
        url = f'https://www.wikidata.org/wiki/Special:EntityData/{prop}.json'
        if path.exists():
            raw = path.read_bytes()
        else:
            time.sleep(max(0.0, 1.0 - (time.monotonic() - last_start)))
            request = urllib.request.Request(url, headers={'User-Agent': 'DiffusionRelationExtractor/0.1 (ontology constraint snapshot; research)'})
            last_start = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    raw = response.read()
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                snapshots.append({'property': prop, 'url': url, 'status': 'http_404_no_rules'})
                print(f'{prop}: unavailable (HTTP 404), no rules imported', flush=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        entity = json.loads(raw)['entities'][prop]
        entry = {'property': prop, 'url': url, 'file': str(path.relative_to(output)),
                 'sha256': sha(raw), 'bytes': len(raw), 'revision': entity['lastrevid'],
                 'modified': entity['modified'], 'untranslated': []}
        for statement in entity.get('claims', {}).get('P2302', []):
            if statement.get('rank') == 'deprecated':
                continue
            constraint = statement.get('mainsnak', {}).get('datavalue', {}).get('value', {}).get('id')
            qualifiers = statement.get('qualifiers', {})
            kind = KINDS.get(constraint)
            mandatory = MANDATORY in ids(qualifiers.get('P2316', []))
            allowed_qualifiers = {'P2316', 'P2303', 'P2308', 'P2309', 'P6607', 'P4680'}
            if kind == 'mutual_exclusion':
                allowed_qualifiers.add('P2306')
            # Qualifier-dependent constraints (e.g. single-value separated by date or role)
            # cannot be translated into document-global cardinality without changing meaning.
            unknown = set(qualifiers) - allowed_qualifiers
            scope = ids(qualifiers.get('P4680', []))
            classes = ids(qualifiers.get('P2308', []))
            conflicts = ids(qualifiers.get('P2306', []))
            unsupported_conflict = kind == 'mutual_exclusion' and (len(conflicts) != 1 or conflicts[0] == prop)
            if not kind or unknown or unsupported_conflict or (scope and 'Q54828448' not in scope) or (kind in ('domain', 'range') and not classes):
                entry['untranslated'].append({'statement': statement['id'], 'constraint': constraint,
                    'mandatory': mandatory, 'reason': 'unsupported kind, qualifier, scope, or missing class'})
                continue
            for source, mapping in source_map.items():
                for label in sorted(mapping.get(prop, [])):
                    declaration = {'id': statement['id'] + ':' + source + ':' + label,
                        'hard': mandatory, 'source': url + '?revision=' + str(entity['lastrevid']),
                        'exceptions': ids(qualifiers.get('P2303', []))}
                    if kind == 'mutual_exclusion':
                        # No P2305 value condition: this is an unconditional property-level
                        # exclusion for the subject, not a guessed real-world incompatibility.
                        for other_label in sorted(mapping.get(conflicts[0], [])):
                            exclusion = dict(declaration)
                            exclusion['id'] += ':' + other_label
                            exclusion.update(kind='mutual_exclusion', labels=[label, other_label], scope='subject')
                            declarations[source].append(exclusion)
                        continue
                    if kind == 'cardinality':
                        declaration.update(kind='cardinality', label=label, anchor='subject', maximum=1)
                    else:
                        declaration.update(kind='type_domain_range', label=label,
                            domain=classes if kind == 'domain' else [],
                            range=classes if kind == 'range' else [])
                    declarations[source].append(declaration)
        snapshots.append(entry)
        if number % 25 == 0:
            print(f'Wikidata {number}/{len(properties)}', flush=True)
    notes = ['Only P2302 declarations with P2316=Q21502408 are hard; listed P2303 exceptions are retained.',
             'Nonmandatory translated declarations supply soft energy features, never hard masks.',
             'Unknown qualifier-dependent declarations remain untranslated in the snapshot manifest.',
             'Type masks require both endpoints gold/provided with complete compatible type closure; predicted types never hard-exclude.',
             'Training candidates are inactive; zero observed violations are not proof of an ontology rule.']
    for source in source_map:
        source_notes = notes if source != 'klue' else ['KLUE has no published mandatory ontology rules; empirical candidates remain inactive.']
        if source == 'sredfm':
            source_notes = notes + ['Positive-only SREDFM is not used for absence-based candidate derivation.']
        save(output / (source + '.json'), {'version': 1, 'namespace': source,
            'rules': declarations[source], 'candidates': derived[source], 'notes': source_notes})
    manifest = {'version': 1, 'fetched_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'licence': 'Wikidata structured data CC0; source datasets retain their original licences',
        'inventory_sha256': sha(inventory), 'training_shards': provenance,
        'thresholds': {'minimum_support': args.min_support, 'minimum_opportunities': args.min_opportunities,
                       'maximum_violations': 0, 'type_coverage': 1.0, 'candidate_activation': False},
        'properties': snapshots,
        'label_properties': {s: {p: sorted(v) for p, v in sorted(mapping.items())} for s, mapping in source_map.items()},
        'outputs': {s: sha((output / (s + '.json')).read_bytes()) for s in source_map}}
    save(output / 'manifest.json', manifest)
    print(json.dumps({s: {'hard': sum(r['hard'] for r in declarations[s]),
                            'soft': sum(not r['hard'] for r in declarations[s]),
                            'candidates': len(derived[s])} for s in source_map}), flush=True)


if __name__ == '__main__':
    main()
