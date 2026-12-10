"""Clean alias events, partial labels and source-ordered one-to-one placement."""

from dataclasses import dataclass
from itertools import product

from dre.circuit.evidence import ChainEvidence, Hidden, Point, Points, TupleSet, Values
from dre.head.keep import GoldFact


@dataclass(frozen=True)
class Fact:
    identity: tuple[int, int, int]
    label: int
    subjects: tuple
    objects: tuple
    canonical: GoldFact

    @property
    def alias_count(self):
        return len(self.subjects) * len(self.objects)

    def assignment(self, alias):
        # Compare tokens before bytes, without materialising the role product.
        from itertools import groupby
        token_key = lambda pair: (pair[0].token, pair[1].token)
        for _, subject_group in groupby(self.subjects, key=token_key):
            subjects = tuple(subject_group)
            size = len(subjects) * len(self.objects)
            if alias >= size:
                alias -= size
                continue
            for _, object_group in groupby(self.objects, key=token_key):
                objects = tuple(object_group)
                size = len(subjects) * len(objects)
                if alias >= size:
                    alias -= size
                    continue
                return self.label, *subjects[alias // len(objects)], *objects[alias % len(objects)]
        raise IndexError('gold alias outside the role product')


def span_pairs(tokens, start, end, first=0):
    """Every exact token/byte representation, with endpoint tokens enclosing the span."""
    starts = [Point(i + first, start - int(a)) for i, (a, b) in enumerate(zip(tokens.raw_start, tokens.raw_end))
              if a <= start <= b]
    ends = [Point(i + first, end - int(a)) for i, (a, b) in enumerate(zip(tokens.raw_start, tokens.raw_end))
            if a <= end <= b]
    return tuple(sorted({(a, b) for a, b in product(starts, ends) if a.token <= b.token}))


def gold_facts(document, support, document_index, first=0, no_relation=0):
    record = document.record
    triples = document.trusted_facts if document.fully_labelled else {
        (g.subject, g.object, g.label) for g in document.gold if g.label != no_relation}
    alias_map = support.alias[document_index].tolist()
    def canonical(pair):
        return tuple(alias_map[p.token][p.byte] for p in pair)
    def entity_pairs(entity):
        pairs = set()
        for mention in record['entities'][entity]['mentions']:
            pairs.update(span_pairs(document.tokens, mention['start'], mention['end'], first))
        if not pairs:
            raise ValueError(f"{record['id']}: labelled fact has no exact source representation")
        return tuple(sorted(pairs))
    facts = []
    for subject, object_, label in set(map(tuple, triples)):
        subjects, objects = entity_pairs(subject), entity_pairs(object_)
        facts.append(Fact((subject, object_, label), label, subjects, objects,
                          GoldFact(label, tuple(sorted({canonical(p) for p in subjects})),
                                   tuple(sorted({canonical(p) for p in objects})))))
    return sorted(facts, key=lambda f: (*min(f.subjects), *min(f.objects), f.label, *f.identity[:2]))


def placed_facts(held, facts, survivors=None, supplied=None):
    """Keep maximum matching of showing slots, then fill hidden/newborn slots first."""
    supplied = supplied if supplied is not None else [[None] * 5 for _ in held]
    holders = [None] * len(held)
    if survivors is not None:
        for slot, survivor in enumerate(survivors):
            holders[slot] = survivor.fact
        ranked = list(range(len(survivors), len(held)))
        constraints = {slot: supplied[slot] for slot in ranked}
    else:
        showing = [slot for slot, values in enumerate(held) if any(v is not None for v in values)]
        def retain(slot, seen):
            for fact, value in enumerate(facts):
                if fact in seen or not value.canonical.agrees(held[slot]):
                    continue
                seen.add(fact)
                previous = next((s for s in showing if holders[s] == fact), None)
                if previous is None or retain(previous, seen):
                    holders[slot] = fact
                    return True
            return False
        for slot in showing:
            retain(slot, set())
        free = [slot for slot in range(len(held)) if holders[slot] is None]
        ranked = sorted(free, key=lambda slot: any(v is not None for v in held[slot]))
        ranked += [slot for slot in range(len(held)) if holders[slot] is not None]
        constraints = {slot: held[slot] if holders[slot] is not None else supplied[slot] for slot in ranked}
    used = {value for value in holders if value is not None}
    def augment(fact, seen):
        for slot in ranked:
            if slot in seen or not facts[fact].canonical.agrees(constraints[slot]):
                continue
            seen.add(slot)
            if holders[slot] is None or augment(holders[slot], seen):
                holders[slot] = fact
                return True
        return False
    for fact in range(len(facts)):
        if fact in used:
            continue
        direct = next((slot for slot in ranked if holders[slot] is None
                       and facts[fact].canonical.agrees(constraints[slot])), None)
        if direct is not None:
            holders[direct] = fact
            used.add(fact)
        elif augment(fact, set()):
            used.add(fact)
    return holders


def _allows(evidence, point):
    return (isinstance(evidence, Hidden) or isinstance(evidence, Values) and point.token in evidence.values
            or isinstance(evidence, Points) and point in evidence.points)


def content_target(condition, placement, facts, absent, complete, no_relation):
    target = condition.copy()
    target.absent = list(absent)
    positive_fields = empties = 0
    for slot, fact in enumerate(placement):
        if fact is None:
            if complete:
                target.fields[slot][0] = Values((no_relation,))
                empties += 1
            continue
        fact = facts[fact]
        relation = condition.fields[slot][0]
        if not isinstance(relation, Hidden) and fact.label not in relation.values:
            raise ValueError('placed fact contradicts a supplied relation')
        positive_fields += isinstance(relation, Hidden)
        target.fields[slot][0] = Values((fact.label,))
        for role, aliases in enumerate((fact.subjects, fact.objects)):
            fields = (1 + 2 * role, 2 + 2 * role)
            retained = condition.endpoint_pairs(slot, role)
            pairs = tuple(pair for pair in aliases if
                          (retained is None or pair in retained) and
                          (condition.supplied_endpoint_mentions is None or pair in condition.supplied_endpoint_mentions) and
                          all(_allows(condition.fields[slot][f], point) for f, point in zip(fields, pair)))
            if not pairs:
                raise ValueError('placed fact has no compatible exact role alias')
            positive_fields += sum(isinstance(condition.fields[slot][f], Hidden) for f in fields)
            starts, ends = (tuple(sorted({pair[side] for pair in pairs})) for side in range(2))
            if len(starts) * len(ends) == len(pairs):
                for f, values in zip(fields, (starts, ends)):
                    target.fields[slot][f] = Points(values)
            else:
                target.set_slot_endpoint_pairs(slot, role, pairs)
    return target, positive_fields, empties


def forward_target(condition, target, survivors):
    """Project B without changing C or the soft evidence selected by C (D4)."""
    projected = condition.copy()
    fields = 0
    for slot in range(survivors):
        for f in range(5):
            if isinstance(condition.fields[slot][f], Hidden) and not isinstance(target.fields[slot][f], Hidden):
                projected.fields[slot][f] = target.fields[slot][f]
                fields += 1
        for role in range(2):
            pairs = target.endpoint_pairs(slot, role)
            if pairs is None or pairs == condition.endpoint_pairs(slot, role):
                continue
            role_fields = (1 + 2 * role, 2 + 2 * role)
            hidden = [isinstance(condition.fields[slot][f], Hidden) for f in role_fields]
            if all(hidden):
                projected.set_slot_endpoint_pairs(slot, role, pairs)
            elif any(hidden):
                side = hidden.index(True)
                projected.fields[slot][role_fields[side]] = Points(tuple(sorted({p[side] for p in pairs})))
            fields += sum(hidden)
    return projected, fields


def absent_sets(document, config, facts, first=0, checked=()):
    """Known-false sets never include a labelled positive; unlabelled is not false."""
    record = document.record
    owners = {}
    for entity, value in enumerate(record['entities']):
        for mention in value['mentions']:
            owners.setdefault((mention['start'], mention['end']), set()).add(entity)
    def aliases(entity):
        return {pair for m in record['entities'][entity]['mentions']
                if len(owners[m['start'], m['end']]) == 1
                for pair in span_pairs(document.tokens, m['start'], m['end'], first)}
    schema = next(s for s in config['output_schemas'] if s['id'] == record['source'])
    indices = {label: i for i, label in enumerate(config['ontology']['labels'])}
    groups = {}
    if record['source'] in ('klue', 'webred'):
        for subject, object_ in document.candidate_pairs:
            ratings = [r for r in record['relations'] if (r['subject'], r['object']) == (subject, object_)]
            positive = {r['label'] for r in ratings}
            false = {(r.get('metadata') or {}).get('candidate_label') for r in ratings if r['label'] == 'NO_RELATION'}
            for native, canonical in schema['label_mapping'].items():
                if native == 'NO_RELATION' or native in positive:
                    continue
                if record['source'] == 'webred' and native not in false:
                    continue
                label = indices[canonical]
                for pair in aliases(subject):
                    groups.setdefault((label, pair), set()).update(aliases(object_))
    for ss, se, os, oe, label in checked:
        subjects = span_pairs(document.tokens, ss, se, first)
        objects = span_pairs(document.tokens, os, oe, first)
        if not subjects or not objects:
            raise ValueError('checked negative has no exact source representation')
        for pair in subjects:
            groups.setdefault((label, pair), set()).update(objects)
    for fact in facts:
        for pair in fact.subjects:
            if (fact.label, pair) in groups:
                groups[fact.label, pair].difference_update(fact.objects)
    return [TupleSet((label,), (subject,), tuple(sorted(objects)))
            for (label, subject), objects in sorted(groups.items()) if objects]
