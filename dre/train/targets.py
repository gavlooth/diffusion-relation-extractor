"""Clean alias events, partial labels and source-ordered one-to-one placement."""

from dataclasses import dataclass
from itertools import groupby, product

import numpy as np

from dre.circuit.evidence import Hidden, Point, Points, TupleSet, Values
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


def boundary_points(tokens, raw_byte, first=0):
    """Every (token, byte offset) alias of one raw source position (`SourcePointerContext::endpoints`)."""
    at = np.nonzero((tokens.raw_start <= raw_byte) & (raw_byte <= tokens.raw_end))[0]
    return [Point(int(token) + first, raw_byte - int(tokens.raw_start[token])) for token in at]


def span_pairs(tokens, start, end, first=0):
    """Every exact token/byte representation of an increasing raw span (`span_endpoints`)."""
    if start >= end:
        return ()
    return tuple(sorted(product(boundary_points(tokens, start, first), boundary_points(tokens, end, first))))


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
        # Tokens before bytes: the keyed alias rank walks token-pair groups (`GoldTriplet::new`).
        return tuple(sorted(pairs, key=lambda pair: (pair[0].token, pair[1].token, pair[0].byte, pair[1].byte)))
    facts = []
    for subject, object_, label in set(map(tuple, triples)):
        subjects, objects = entity_pairs(subject), entity_pairs(object_)
        facts.append(Fact((subject, object_, label), label, subjects, objects,
                          GoldFact(label, tuple(sorted({canonical(p) for p in subjects})),
                                   tuple(sorted({canonical(p) for p in objects})))))
    return sorted(facts, key=lambda f: (*min(f.subjects), *min(f.objects), f.label, *f.identity[:2]))


def placed_facts(held, facts, survivors=None, supplied=None):
    """Which fact each slot is taught (`placed_facts`): the forward draw and the shown values decide,
    never a model probability.

    `held[slot]` are the slot's five shown canonical values (None: hidden), `facts` the labelled
    facts in source order, `supplied[slot]` the values a caller supplied there.

    - Forward row (`survivors`): slot i holds survivor i; the slots after them take the deleted
      facts in source order.
    - Own-trajectory row: a slot that shows a value and agrees with a fact keeps one (a maximum
      one-to-one assignment, slots in order, each trying its facts in source order). A slot that
      shows values, keeps no fact and still shows part of an uncovered fact (its relation, or a
      role's shown endpoints as one alias pair) then takes the uncovered fact it shares most units
      with, so a wrong guess is taught its nearest correction (D4) instead of a blank slot taking
      that fact while the guess is left without a target. Then the fully hidden slots take the
      remaining uncovered facts in source order; the other slots that show values come after them.
    - A free slot can hold only a fact that agrees with what was supplied there; a fact that finds
      no free slot may move facts placed before it, and a fact that has a slot never loses one.

    The chain reads its slots in order, so the likelihood of the clean event depends on this
    placement; it is not summed over the orders of the slots.
    """
    slots = range(len(held))
    nothing = [None] * 5
    holders = [None] * len(held)
    memo = {}

    def agrees(fact, values):
        key = (fact, tuple(values))
        if key not in memo:
            memo[key] = facts[fact].canonical.agrees(values)
        return memo[key]

    if survivors is not None:
        for slot, survivor in enumerate(survivors):
            holders[slot] = survivor.fact
        ranked = list(range(len(survivors), len(held)))
        kept = set()
    else:
        showing = [slot for slot in slots if any(value is not None for value in held[slot])]
        keeper = {}  # fact → the showing slot that keeps it

        def keep(slot, seen):
            for fact in range(len(facts)):
                if fact in seen or not agrees(fact, held[slot]):
                    continue
                seen.add(fact)
                if fact not in keeper or keep(keeper[fact], seen):
                    keeper[fact] = slot
                    return True
            return False

        for slot in showing:
            keep(slot, set())
        for fact, slot in keeper.items():
            holders[slot] = fact
        kept = set(keeper.values())
        shown = set(showing)
        ranked = ([slot for slot in slots if slot not in shown] + [slot for slot in showing if slot not in kept]
                  + [slot for slot in slots if slot in kept])
    constraint = {slot: held[slot] if slot in kept else nothing if supplied is None else supplied[slot] for slot in ranked}
    if survivors is None:
        _nearest_corrections(held, facts, holders, [slot for slot in showing if slot not in kept], constraint, agrees)

    def move(fact, seen):
        for slot in ranked:
            if slot in seen or not agrees(fact, constraint[slot]):
                continue
            seen.add(slot)
            if holders[slot] is None or move(holders[slot], seen):
                holders[slot] = fact
                return True
        return False

    placed = {fact for fact in holders if fact is not None}
    empty = sum(holders[slot] is None for slot in ranked)
    for fact in range(len(facts)):
        if empty == 0:
            break
        if fact in placed:
            continue
        direct = next((slot for slot in ranked if holders[slot] is None and agrees(fact, constraint[slot])), None)
        if direct is not None:
            holders[direct] = fact
        elif not move(fact, set()):
            continue
        empty -= 1
    return holders


def shared_units(fact, shown):
    """Shown units of a slot that agree with a fact: the relation, and each role whose shown
    endpoints match one of its alias pairs (a role's two pointers count once, D11)."""
    units = int(shown[0] is not None and shown[0] == fact.label)
    for fields, aliases in (((1, 2), fact.subjects), ((3, 4), fact.objects)):
        held = [(side, shown[field]) for side, field in enumerate(fields) if shown[field] is not None]
        units += bool(held) and any(all(pair[side] == value for side, value in held) for pair in aliases)
    return units


def _nearest_corrections(held, facts, holders, wrong, constraint, agrees):
    """Give each wrong showing slot the uncovered fact it shares most shown units with (greedy,
    highest share first, then slot and source order); slots sharing nothing are left free."""
    uncovered = set(range(len(facts))) - {fact for fact in holders if fact is not None}
    if not wrong or not uncovered:
        return
    by_value = {}
    for fact in uncovered:
        canonical = facts[fact].canonical
        by_value.setdefault((0, canonical.label), set()).add(fact)
        for fields, aliases in (((1, 2), canonical.subjects), ((3, 4), canonical.objects)):
            for pair in aliases:
                for field, value in zip(fields, pair):
                    by_value.setdefault((field, value), set()).add(fact)
    choices = []
    for slot in wrong:
        values = held[slot]
        candidates = set().union(*(by_value.get((field, value), ()) for field, value in enumerate(values)
                                   if value is not None))
        for fact in candidates:
            if agrees(fact, constraint[slot]):
                units = shared_units(facts[fact].canonical, values)
                if units:
                    choices.append((-units, slot, fact))
    taken = set()
    for _, slot, fact in sorted(choices):
        if holders[slot] is None and fact not in taken:
            holders[slot] = fact
            taken.add(fact)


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
    """Facts known to be false, as tuple sets that hold no labelled fact (`absent_sets`).

    Only KLUE and WebRED judge other predicates of an annotated pair (KLUE: every other label of
    the pair; WebRED: the predicate of an explicit NO_RELATION vote), on unambiguous mentions; and
    checked negatives name exact spans. Anything else unlabelled is unknown, not false.
    """
    record = document.record
    if not checked and record['source'] not in ('klue', 'webred'):
        return []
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
