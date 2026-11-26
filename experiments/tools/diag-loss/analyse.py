import json, sys, collections
run, out = sys.argv[1], sys.argv[2]
labels = json.load(open('/tmp/diag/config.json'))['ontology']['labels']
records = {r['id']: r for r in map(json.loads, open('/tmp/diag/diag-records.jsonl'))}
trusted = {r['id']: r for r in json.load(open('/home/heefoo/Documents/code/dre-slots-born/data/h070-trusted-facts.json'))['records']}
lines = [json.loads(l) for l in open(f'{run}/eval.err') if l.startswith('{') and ('"terminal_slot"' in l or '"extract_readout"' in l)]
# Segment: terminal_slot lines belong to the document whose readout line follows them; the last readout per document is the final one.
docs = collections.OrderedDict(); pending = []
for l in lines:
    if l['kind'] == 'terminal_slot': pending.append(l)
    else:
        d = docs.setdefault(l['document'], {'slots': [], 'readout': None})
        d['slots'] += pending; pending = []; d['readout'] = l
report = json.load(open(f'{run}/report.json'))
scored = {d['id']: d for d in report['modes']['proposed_entities']['documents']}
result = {}
for doc, d in docs.items():
    rec = records[doc]; text = rec['text'].encode()
    ents = [[(m['start'], m['end']) for m in e['mentions']] for e in rec['entities']]
    norm = lambda lab: None if lab is None else lab.split(':')[-1]
    facts = {(s, o, norm(lab)) for s, o, lab in trusted[doc]['facts']}
    def exact(span): return {i for i, ms in enumerate(ents) if span in ms}
    def overlap(span): return {i for i, ms in enumerate(ents) if span[0] is not None and span[1] is not None and any(a < span[1] and span[0] < b for a, b in ms)}
    def match(subj, lab, obj):
        lab = norm(lab)
        if lab is None or None in subj or None in obj: return (False, False)
        strict = any((s, o, lab) in facts for s in exact(tuple(subj)) for o in exact(tuple(obj)))
        lenient = any((s, o, lab) in facts for s in overlap(tuple(subj)) for o in overlap(tuple(obj)))
        return (strict, lenient)
    def txt(span): return None if None in span else text[span[0]:span[1]].decode(errors='replace')
    rows = []
    for s in d['slots']:
        ends = [e[0] for e in s['endpoints']]; probs = [e[1] for e in s['endpoints']]
        lab = labels[s['relation']] if s['relation'] is not None else None
        subj, obj = [ends[0], ends[1]], [ends[2], ends[3]]
        p_fact = s['p_relation'] * probs[0] * probs[1] * probs[2] * probs[3]
        dr = s['draw']; dlab = labels[dr['relation']]
        drawn = dlab != 'NO_RELATION' and None not in dr['subject'] and None not in dr['object']
        rows.append({'row': s['row'], 'slot': s['slot'], 'p_empty': s['p_no_relation'], 'answer': s['p_no_relation'] < 0.5,
            'likely': [txt(subj), lab, txt(obj)], 'p_relation': s['p_relation'], 'p_endpoints': probs, 'p_fact_product': p_fact,
            'hidden_fields': sum(s['hidden']), 'hidden': s['hidden'],
            'likely_match': match(subj, lab, obj), 'candidate': drawn,
            'draw': [txt(dr['subject']), dlab, txt(dr['object'])], 'draw_match': match(dr['subject'], dlab, dr['object']) if drawn else (False, False)})
    pooled = [{'fact': [txt(p[0]), p[1], txt(p[2])], 'probability': p[3], 'legal': p[4], 'emitted': p[5], 'match': match(p[0], p[1], p[2])} for p in d['readout']['pooled']]
    tp, fp, fn = scored[doc]['counts']['tp'], scored[doc]['counts']['fp'], scored[doc]['counts']['fn_']
    answer = [r for r in rows if r['answer']]
    table = collections.OrderedDict([
        ('slots at the stop (4 trajectories)', len(rows)),
        ('answer slots (P(EMPTY) < 1/2)', len(answer)),
        ('answer slots whose most likely fact is correct: strict / lenient', [sum(r['likely_match'][0] for r in answer), sum(r['likely_match'][1] for r in answer)]),
        ('distinct correct most-likely facts over answer slots: strict / lenient', [len({tuple(r['likely']) for r in answer if r['likely_match'][0]}), len({tuple(r['likely']) for r in answer if r['likely_match'][1]})]),
        ('candidates (joint draw non-EMPTY with both spans)', sum(r['candidate'] for r in rows)),
        ('candidates correct: strict / lenient', [sum(r['draw_match'][0] for r in rows), sum(r['draw_match'][1] for r in rows)]),
        ('pooled distinct facts', len(pooled)),
        ('pooled correct: strict / lenient', [sum(p['match'][0] for p in pooled), sum(p['match'][1] for p in pooled)]),
        ('pooled legal', sum(p['legal'] for p in pooled)),
        ('emitted', sum(p['emitted'] for p in pooled)),
        ('emitted correct: strict / lenient', [sum(p['emitted'] and p['match'][0] for p in pooled), sum(p['emitted'] and p['match'][1] for p in pooled)]),
        ('right (scorer)', tp), ('trusted facts', len(facts)),
    ])
    result[doc] = {'table': table, 'slots': rows, 'pooled': pooled, 'termination': scored[doc]['diffusion']['termination']}
json.dump(result, open(out, 'w'), indent=1)
for doc, r in result.items():
    print(f'== {doc} ({r["termination"]})')
    for k, v in r['table'].items(): print(f'  {k}: {v}')
