"""The document answer read from the circuit's draws, and its scoring against labelled facts.

From `rust/src/extract/{decision,selection,terminal}.rs`, the readout parts of `rust/src/extract.rs`
and the scoring of `rust/src/eval/{modes,diffusion,loss_stages}.rs`.

Facts and their scores come only from the circuit (D8 of `docs/references/soft_diffusion.md`): a fact
is a slot's drawn values, its score the exact circuit probability of that slot's drawn tuple.

Output choice: Dembczyński, Waegeman, Cheng, Hüllermeier, "An Exact Algorithm for F-Measure
Maximization", NeurIPS 2011, Algorithm 1 (Eq. (6)-(8)), over the facts pooled from the trajectories
of a document. For an output h of size k >= 1, E[F1(h)] = 2 Σ_{i∈h} Σ_s p_is / (s + k) with
p_is = P(i ∈ Y, |Y| = s), and E[F1(∅)] = P(Y = ∅).

Departures of the trained Rust model from that paper, ported as they are:
- the trajectories are the paper's samples of Y, but a fact's weight in a sample is its drawn slot's
  circuit probability instead of 1 (`SizeJoint::from_scored_samples`);
- the output is no larger than the largest sampled document (`max_output_size`);
- a choice that breaks a hard ontology rule is replaced by the best feasible one, searched per
  component of facts and, beyond the settings' budgets, only over the prefixes of one greedy set
  (Rust simplification X05; the report marks it `fallback_size_limit`).

Departure of this port from Rust: the spans that stand for a pooled fact are the earliest in the
source among its occurrences, not those of the first trajectory that held it, so that pooling does
not depend on the order of the trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Hashable, Sequence

from dre.extract.ontology import EntityFacts, NO_RELATION, Ontology

Span = tuple[int, int]
#: A function from sorted distinct byte spans to one entity group identifier per span.
Grouping = Callable[[Sequence[Span]], Sequence[Hashable]]


@dataclass(frozen=True)
class Fact:
    """One drawn fact in raw byte spans. In a pooled fact, `probability` is its trajectory frequency."""

    subject: Span
    relation: int
    object: Span
    probability: float = 1.0
    query: int = 0


# ---------------------------------------------------------------------------------------------
# Expected-F1 choice (`decision.rs`)


@dataclass(frozen=True)
class SizeJoint:
    """`joint[i][s]` = P(fact i in the document, the document has s facts); `empty` = P(no fact)."""

    joint: tuple[tuple[float, ...], ...]
    empty: float
    max_output_size: int

    @classmethod
    def from_samples(cls, samples: Sequence[dict[int, float]], facts: int) -> "SizeJoint":
        """`samples[t]` maps the facts of trajectory t to their circuit probability."""
        largest = max(map(len, samples), default=0)
        weight = 1.0 / max(len(samples), 1)
        cells = [[[] for _ in range(largest + 1)] for _ in range(facts)]
        for sample in samples:
            for fact, probability in sample.items():
                if not 0 <= fact < facts or not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError("invalid sampled fact or circuit probability")
                cells[fact][len(sample)].append(weight * probability)
        # Sorted exact sums: the law does not depend on the order of the trajectories.
        return cls(tuple(tuple(math.fsum(sorted(cell)) for cell in row) for row in cells),
                   weight * sum(not sample for sample in samples), largest)

    def probability(self, fact: int) -> float:
        return math.fsum(self.joint[fact])

    def column(self, fact: int, size: int) -> float:
        """f_ik = Σ_s p_is / (s + k), k >= 1 (paper Eq. (8))."""
        return math.fsum(p / (s + size) for s, p in enumerate(self.joint[fact]) if s)

    def expected_f1(self, chosen: Sequence[int]) -> float:
        return 2 * math.fsum(self.column(i, len(chosen)) for i in chosen) if chosen else self.empty

    def ranks(self) -> dict[int, int]:
        """Ties in f_ik go to the larger marginal, then to the lower fact index."""
        order = sorted(range(len(self.joint)), key=lambda i: (-self.probability(i), i))
        return {fact: rank for rank, fact in enumerate(order)}


@dataclass(frozen=True)
class Decision:
    chosen: tuple[int, ...]
    expected_f1: float


def decide(law: SizeJoint, allowed: Sequence[bool]) -> Decision:
    """The allowed output of largest expected F1; an exact tie keeps the smaller output."""
    if len(allowed) != len(law.joint):
        raise ValueError("legality mask does not match the facts")
    pool = [i for i, legal in enumerate(allowed) if legal and law.probability(i) > 0]
    ranks = law.ranks()
    best = Decision((), law.empty)
    for size in range(1, min(len(pool), law.max_output_size) + 1):
        chosen = sorted(pool, key=lambda i: (-law.column(i, size), ranks[i]))[:size]
        value = law.expected_f1(chosen)
        if value > best.expected_f1:
            best = Decision(tuple(sorted(chosen)), value)
    return best


# ---------------------------------------------------------------------------------------------
# Choice under the hard rules (`selection.rs`)


@dataclass(frozen=True)
class SolverLimits:
    """The settings' search budgets (`guidance.max_component_slots`, `max_assignments`, `max_total_assignments`)."""

    max_component_slots: int
    max_assignments: int
    max_total_assignments: int


@dataclass
class Selection:
    chosen: tuple[int, ...]
    #: The choice before the hard rules.
    decision: Decision
    components: list[dict]

    @property
    def repaired(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.decision.chosen) - set(self.chosen)))


def _components(facts: Sequence[int], keys: Sequence[Sequence[Hashable]]) -> list[list[int]]:
    parents = {i: i for i in facts}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen: dict[Hashable, int] = {}
    for i in facts:
        for key in keys[i]:
            if key in seen:
                parents[root(seen[key])] = root(i)
            else:
                seen[key] = i
    groups: dict[int, list[int]] = {}
    for i in facts:
        groups.setdefault(root(i), []).append(i)
    return [groups[key] for key in sorted(groups)]


def select(law: SizeJoint, allowed: Sequence[bool], keys: Sequence[Sequence[Hashable]],
           feasible: Callable[[Sequence[int]], bool], limits: SolverLimits) -> Selection:
    """`decide`, and when `feasible` refuses it, the feasible output of largest expected F1.

    Facts that share a key form a component. For every output size, one feasible subset per
    component is combined to the largest Σ f_ik (a knapsack over the components).
    """
    decision = decide(law, allowed)
    if feasible(decision.chosen):
        return Selection(decision.chosen, decision, [dict(slots=component, status="exact", assignments=1)
                                                     for component in _components(decision.chosen, keys)])
    size = len(decision.chosen)
    pool = [i for i, legal in enumerate(allowed) if legal and law.probability(i) > 0]
    ranks, remaining = law.ranks(), limits.max_total_assignments
    reports, families = [], []
    for component in _components(pool, keys):
        component.sort(key=lambda i: (-law.column(i, size), ranks[i]))
        count = 1 << len(component)
        exact = len(component) <= limits.max_component_slots and count <= min(limits.max_assignments, remaining)
        family, assignments = [], 0
        if exact:
            remaining -= count
            for code in range(count):
                members = tuple(i for bit, i in enumerate(component) if code >> bit & 1)
                assignments += 1
                if feasible(members):
                    family.append(members)
        else:
            budget, grown = min(limits.max_assignments, remaining), []
            for i in component:
                if assignments >= budget or len(grown) >= law.max_output_size:
                    break
                assignments += 1
                if feasible((*grown, i)):
                    grown.append(i)
            remaining -= assignments
            family = [tuple(grown[:length]) for length in range(len(grown) + 1)]
        reports.append(dict(slots=component, status="exact" if exact else "fallback_size_limit", assignments=assignments))
        families.append(family)
    best = Decision((), law.empty)
    for target in range(1, min(len(pool), law.max_output_size) + 1):
        table: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
        for family in families:
            following: dict[int, tuple[float, tuple[int, ...]]] = {}
            for total, (value, members) in table.items():
                for subset in family:
                    filled = total + len(subset)
                    if filled > target:
                        continue
                    gain = value + math.fsum(law.column(i, target) for i in subset)
                    previous = following.get(filled)
                    if previous is not None and gain < previous[0]:
                        continue
                    joined = tuple(sorted((*members, *subset), key=ranks.__getitem__))
                    if previous is None or gain > previous[0] or \
                            [ranks[i] for i in joined] < [ranks[i] for i in previous[1]]:
                        following[filled] = gain, joined
            table = following
        if target in table and 2 * table[target][0] > best.expected_f1:
            best = Decision(tuple(sorted(table[target][1])), 2 * table[target][0])
    if not feasible(best.chosen):
        raise ValueError("the chosen facts break a hard ontology rule")
    return Selection(best.chosen, decision, reports)


# ---------------------------------------------------------------------------------------------
# Pooling over the trajectories of a document (`terminal.rs`, `Extractor::pool`)


@dataclass(frozen=True)
class Pooled:
    facts: tuple[Fact, ...]
    #: Actual drawn span pairs for each pooled fact, not a product of the linked aliases.
    grounded: tuple[tuple[tuple[Span, Span], ...], ...]
    law: SizeJoint
    mentions: tuple[Span, ...]


def drawn_facts(drawn: Sequence[Sequence[int]], scores: Sequence[float], boundaries: Sequence[int],
                source: str, ontology: Ontology, dataset: str) -> tuple[list[Fact], int]:
    """The valid facts of one trajectory's draw, and the number of slots that hold no valid fact.

    `drawn[q]` = (relation, subject start, subject end, object start, object end) of slot q, the
    endpoints as indices into `boundaries` (raw byte offsets). A fact is valid when its relation is
    legal for the dataset and both spans are nonempty spans of whole characters of the source.
    Necessary adaptation (Rust X27): an invalid drawn slot is dropped and counted, not drawn again.
    """
    if len(drawn) != len(scores):
        raise ValueError("one circuit probability is required per drawn slot")
    allowed = set(ontology.allowed_relations(dataset))
    characters, offset = {0}, 0
    for character in source:
        offset += len(character.encode("utf-8"))
        characters.add(offset)
    facts, invalid = [], 0
    for query, (values, probability) in enumerate(zip(drawn, scores)):
        relation, *endpoints = values
        if relation == ontology.no_relation:
            continue
        spans = None
        if relation in allowed and math.isfinite(probability) and 0 <= probability <= 1 \
                and all(0 <= point < len(boundaries) for point in endpoints):
            a, b, c, d = (int(boundaries[point]) for point in endpoints)
            if a < b and c < d and characters.issuperset((a, b, c, d)):
                spans = (a, b), (c, d)
        if spans is None:
            invalid += 1
        else:
            facts.append(Fact(spans[0], relation, spans[1], float(probability), query))
    return facts, invalid


def pool_trajectories(samples: Sequence[Sequence[Fact]], groups: dict[Span, Hashable] | None = None) -> Pooled:
    """One fact per (subject entity, relation, object entity) over all trajectories.

    Within a trajectory, a fact held by several slots or aliases counts once, with the largest
    circuit probability among them (their events are dependent, so they are not summed).
    """
    mentions = tuple(sorted({span for sample in samples for fact in sample for span in (fact.subject, fact.object)}))
    groups = {span: span for span in mentions} if groups is None else groups
    entity: dict[Hashable, Span] = {}
    for span in mentions:
        entity.setdefault(groups[span], span)
    representatives: dict[tuple, Fact] = {}
    grounded: dict[tuple, set[tuple[Span, Span]]] = {}
    scored = []
    for sample in samples:
        current: dict[tuple, float] = {}
        for fact in sample:
            key = entity[groups[fact.subject]], fact.relation, entity[groups[fact.object]]
            grounded.setdefault(key, set()).add((fact.subject, fact.object))
            held = representatives.get(key)
            if held is None or (fact.subject, fact.object, fact.query) < (held.subject, held.object, held.query):
                representatives[key] = fact
            current[key] = max(current.get(key, 0.0), fact.probability)
        scored.append(current)
    order = sorted(representatives)
    index = {key: i for i, key in enumerate(order)}
    facts = tuple(replace(representatives[key], probability=sum(key in sample for sample in scored) / len(scored))
                  for key in order)
    law = SizeJoint.from_samples([{index[key]: value for key, value in sample.items()} for sample in scored], len(facts))
    return Pooled(facts, tuple(tuple(sorted(grounded[key])) for key in order), law, mentions)


# ---------------------------------------------------------------------------------------------
# The answer of a document (`Extractor::legal_readout`, `Extractor::project`, `terminal::output`)


@dataclass
class Readout:
    pooled: Pooled
    #: Per pooled fact: no hard rule excludes it on its own.
    legal: tuple[bool, ...]
    selection: Selection
    output: dict
    #: One row per chosen fact; `emitted` is false for a duplicate of an earlier row.
    slots: list[dict]
    diagnostics: dict


def make_output(facts: Sequence[Fact], source_id: str, dataset: str, ontology: Ontology,
                grouping: Grouping, provided: Sequence[dict] | None = None) -> tuple[dict, list[dict]]:
    """Entities (groups of mentions) and relations of the given facts.

    Of several facts with the same entities and relation, the first stands in the answer.
    """
    spans = sorted({span for fact in facts for span in (fact.subject, fact.object)})
    groups = dict(zip(spans, grouping(spans)))
    ids: dict[Hashable, str] = {}
    members: dict[Hashable, list[dict]] = {}
    for span in spans:
        group = groups[span]
        if group not in ids:
            ids[group] = provided[group]["id"] if provided is not None else f"entity_{len(ids)}"
        members.setdefault(group, []).append(dict(start_byte=span[0], end_byte=span[1]))
    entities = [dict(id=ids[group], span=mentions[0], mentions=mentions, confidence=None, raw_score=None)
                for group, mentions in members.items()]
    slots, relations, seen = [], [], set()
    for fact in facts:
        row = dict(subject_entity_id=ids[groups[fact.subject]], object_entity_id=ids[groups[fact.object]],
                   predicate_id=ontology.native_label(dataset, fact.relation),
                   subject_span=dict(start_byte=fact.subject[0], end_byte=fact.subject[1]),
                   object_span=dict(start_byte=fact.object[0], end_byte=fact.object[1]))
        key = row["subject_entity_id"], row["predicate_id"], row["object_entity_id"]
        slots.append(dict(row, emitted=key not in seen, fact_probability=fact.probability, query=fact.query))
        if key not in seen:
            # Rust X09: the answer names no evidence spans.
            relations.append(dict(row, fact_probability=None, confidence=None, raw_score=fact.probability, evidence=[],
                                  fields_resolved_from_masks=["subject", "predicate", "object"]))
        seen.add(key)
    output = dict(source_id=source_id, source_text_unchanged=True, calibration_status="uncalibrated_trajectory_frequency",
                  entities=entities, relations=relations, constraints=[])
    return output, slots


def readout(samples: Sequence[Sequence[Fact]], source_id: str, dataset: str, ontology: Ontology,
            limits: SolverLimits, grouping: Grouping, provided: Sequence[dict] | None = None,
            entity_facts: Sequence[EntityFacts] | None = None, queries: int = 0, boundary_no_answer: int = 0) -> Readout:
    """Pool the trajectories' facts, choose the output and write the answer.

    `grouping` links mentions into entities; it is asked again for the mentions of each candidate
    output, because leaving a fact out can change the groups. With proposed entities every fact is
    therefore in one component. `provided`: the supplied entities (`id`, `mentions`), whose index is
    then the group of each of their mentions.
    """
    mentions = sorted({span for sample in samples for fact in sample for span in (fact.subject, fact.object)})
    pooled = pool_trajectories(samples, dict(zip(mentions, grouping(mentions))))
    facts = pooled.facts
    spans = sorted({span for fact in facts for span in (fact.subject, fact.object)})
    if provided is None:
        entities = [EntityFacts(f"mention_{i}") for i in range(len(spans))]
        position = {span: i for i, span in enumerate(spans)}
    else:
        entities = list(entity_facts) if entity_facts is not None else [EntityFacts(entity["id"]) for entity in provided]
        position = {(mention["start_byte"], mention["end_byte"]): i
                    for i, entity in enumerate(provided) for mention in entity["mentions"]}
    ends = [(position.get(fact.subject), position.get(fact.object)) for fact in facts]
    known = [s is not None and o is not None for s, o in ends]
    legal = tuple(ok and ontology.unary_legal(dataset, fact.relation, entities[s], entities[o])
                  for fact, (s, o), ok in zip(facts, ends, known))

    def feasible(selected: Sequence[int]) -> bool:
        active = sorted({span for i in selected for span in (facts[i].subject, facts[i].object)})
        group = dict(zip(active, grouping(active)))
        triples = {(group[facts[i].subject], facts[i].relation, group[facts[i].object]) for i in selected}
        if len(triples) != len(selected):
            return False
        if provided is not None:
            return ontology.feasible(dataset, [(ends[i][0], facts[i].relation, ends[i][1]) for i in selected],
                                     entities, list(range(len(entities))))
        local = {span: i for i, span in enumerate(active)}
        return ontology.feasible(dataset, [(local[facts[i].subject], facts[i].relation, local[facts[i].object])
                                           for i in selected],
                                 [EntityFacts(f"mention_{i}") for i in range(len(active))], [group[span] for span in active])

    identity = [entity.canonical_id if entity.canonical_id is not None else entity.id for entity in entities]
    keys = [[identity[s], identity[o]] if provided is not None and ok else [0] for (s, o), ok in zip(ends, known)]
    selection = select(pooled.law, legal, keys, feasible, limits)
    output, slots = make_output([facts[i] for i in selection.chosen], source_id, dataset, ontology, grouping, provided)
    output["constraints"] = [dict(namespace=dataset, fallback=any(c["status"] != "exact" for c in selection.components),
                                  components=selection.components)]
    diagnostics = dict(queries=queries, boundary_no_answer=boundary_no_answer, hard_repaired=len(selection.repaired))
    return Readout(pooled, legal, selection, output, slots, diagnostics)


def recorded_output(tuples: Sequence[dict], source_id: str) -> dict:
    """The answer held by the tuple file the evaluator writes beside its report."""
    members: dict[str, set[Span]] = {}
    relations = []
    for item in tuples:
        for role in ("subject", "object"):
            members.setdefault(item[role]["entity_id"], set()).add((item[role]["start_byte"], item[role]["end_byte"]))
        relations.append(dict(subject_entity_id=item["subject"]["entity_id"], object_entity_id=item["object"]["entity_id"],
                              predicate_id=item["predicate_id"],
                              subject_span={key: item["subject"][key] for key in ("start_byte", "end_byte")},
                              object_span={key: item["object"][key] for key in ("start_byte", "end_byte")}))
    entities = []
    for name, spans in members.items():
        mentions = [dict(start_byte=start, end_byte=end) for start, end in sorted(spans)]
        entities.append(dict(id=name, span=mentions[0], mentions=mentions))
    return dict(source_id=source_id, entities=entities, relations=relations)


def output_tuples(output: dict) -> list[dict]:
    """The rows of the evaluator's tuple file for one answer."""
    return [dict(subject=dict(entity_id=relation["subject_entity_id"], **relation["subject_span"]),
                 predicate_id=relation["predicate_id"],
                 object=dict(entity_id=relation["object_entity_id"], **relation["object_span"]))
            for relation in output["relations"]]


# ---------------------------------------------------------------------------------------------
# Scoring against the labelled facts (`eval/modes.rs` `score`)

COUNT_FIELDS = ("tp", "fp", "fn_", "span_matched", "span_gold", "decoded_spans", "pair_covered", "pair_gold",
                "missing_span", "wrong_boundary_or_no_answer", "wrong_relation", "no_readout_misses", "query_slots",
                "boundary_no_answer", "hard_repaired", "emitted_positive_slots", "unscored_positive_slots", "tokens")


def relation_judgement(record: dict, subject: int, object_: int, label: str) -> bool | None:
    """True, false or unknown for one directed assertion (Rust X12).

    Absence is a negative only where the dataset says so: every pair of Re-DocRED, an annotated pair
    of KLUE, and a WebRED vote of NO_RELATION on this very label.
    """
    negative = record["source"] == "redocred"
    for relation in record["relations"]:
        if (relation["subject"], relation["object"]) != (subject, object_):
            continue
        if label != NO_RELATION and relation["label"] == label:
            return True
        negative |= record["source"] == "klue" or (
            record["source"] == "webred" and relation["label"] == NO_RELATION
            and (relation.get("metadata") or {}).get("candidate_label") == label)
    return False if negative else None


def reference_facts(record: dict, trusted_facts: Sequence[tuple[int, int, str]] | None = None) -> set[tuple[int, int, str]]:
    """The labelled facts (subject entity, object entity, native label): the trusted complete list if there is one."""
    if trusted_facts is not None:
        return {tuple(fact) for fact in trusted_facts}
    return {(r["subject"], r["object"], r["label"]) for r in record["relations"] if r["label"] != NO_RELATION}


def _native_mentions(record: dict) -> dict[Span, set[int]]:
    """Labelled entities by exact raw byte span of a mention (Rust X18: no overlap or text matching)."""
    native: dict[Span, set[int]] = {}
    for index, entity in enumerate(record["entities"]):
        for mention in entity["mentions"]:
            native.setdefault((mention["start"], mention["end"]), set()).add(index)
    return native


def _span(value: dict) -> Span:
    return value["start_byte"], value["end_byte"]


def score(record: dict, output: dict, slots: Sequence[dict] | None = None,
          trusted_facts: Sequence[tuple[int, int, str]] | None = None, diagnostics: dict | None = None,
          tokens: int = 0, provided: bool = False) -> dict:
    """Right (`tp`), wrong (`fp`) and missed (`fn_`) facts of one answer, with the reasons for a miss.

    A fact is judged on its own two mentions, each matched to labelled entities by exact byte span;
    entity links never lend an identity. On a record with a trusted complete list every answered
    fact counts: one whose mentions match no labelled entity is wrong. On other records only pairs
    with a known judgement are scored (Rust X23); the rest are counted as unscored.
    `slots` defaults to the answer's relations.
    """
    counts = dict.fromkeys(COUNT_FIELDS, 0)
    counts["tokens"] = tokens
    if diagnostics is not None:
        counts.update(query_slots=diagnostics["queries"], boundary_no_answer=diagnostics["boundary_no_answer"],
                      hard_repaired=diagnostics["hard_repaired"])
    gold = reference_facts(record, trusted_facts)
    native = _native_mentions(record)
    decoded: set[Span] = set()
    bank: dict[str, set[int]] = {}
    for entity in output["entities"]:
        mentions = {_span(entity["span"]), *map(_span, entity.get("mentions") or ())}
        decoded |= mentions
        if provided:
            index = int(entity["id"][1:])
            bank[entity["id"]] = {index} if index < len(record["entities"]) else set()
        else:
            bank[entity["id"]] = set().union(*(native.get(mention, ()) for mention in mentions))
    present = set().union(*bank.values())
    pairs = {(s, o) for s, o, _ in gold}
    counts.update(span_gold=len(native), decoded_spans=len(decoded), span_matched=len(decoded & native.keys()),
                  pair_gold=len(pairs), pair_covered=sum(s in present and o in present for s, o in pairs))
    if slots is None:
        slots = [dict(relation, emitted=True) for relation in output["relations"]]
    rated = {(r["subject"], r["object"]) for r in record["relations"]}
    predicted, endpoints, linked_mapped = set(), set(), {}
    for slot in slots:
        label = slot["predicate_id"]
        subjects = bank.get(slot["subject_entity_id"], ()) if provided else native.get(_span(slot["subject_span"]), ())
        objects = bank.get(slot["object_entity_id"], ()) if provided else native.get(_span(slot["object_span"]), ())
        scored = False
        for s in subjects:
            for o in objects:
                endpoints.add((s, o))
                if trusted_facts is not None or ((s, o) in rated and relation_judgement(record, s, o, label) is not None):
                    scored = True
                    if slot["emitted"] and label != NO_RELATION:
                        predicted.add((s, o, label))
        if slot["emitted"] and label != NO_RELATION:
            counts["emitted_positive_slots"] += 1
            if trusted_facts is not None:
                key = slot["subject_entity_id"], label, slot["object_entity_id"]
                linked_mapped[key] = linked_mapped.get(key, False) or scored
            elif not scored:
                counts["unscored_positive_slots"] += 1
    counts.update(tp=len(predicted & gold), fp=len(predicted - gold) + sum(not mapped for mapped in linked_mapped.values()),
                  fn_=len(gold - predicted))
    for s, o, _ in gold - predicted:
        counts["missing_span" if s not in present or o not in present
               else "wrong_boundary_or_no_answer" if (s, o) not in endpoints else "wrong_relation"] += 1
    return counts


def f1(tp: int, fp: int, missed: int) -> float:
    """F1 of judged counts; nothing answered and nothing to find is a perfect answer."""
    return 2 * tp / (2 * tp + fp + missed) if 2 * tp + fp + missed else 1.0


def metrics(counts: dict) -> dict:
    """The evaluator's eight headline numbers; a ratio with a zero denominator is zero."""
    tp, fp, missed = counts["tp"], counts["fp"], counts["fn_"]
    ratio = lambda n, d: n / d if d else 0.0
    return dict(tp=float(tp), fp=float(fp), fn=float(missed), precision=ratio(tp, tp + fp), recall=ratio(tp, tp + missed),
                f1=ratio(2 * tp, 2 * tp + fp + missed), span_recall=ratio(counts["span_matched"], counts["span_gold"]),
                relation_pair_coverage=ratio(counts["pair_covered"], counts["pair_gold"]))


# ---------------------------------------------------------------------------------------------
# One readout as a row of the first-call / last-call tables (`eval/diffusion.rs` `OutputStep`)

#: Bins of the report's calibration table: trajectory frequency in tenths (report format).
CALIBRATION_BINS = 10
_BIN_FIELDS = ("candidates", "emitted", "right", "wrong", "mixed", "unjudged", "probability_sum")
_STEP_SUMS = (
    "documents", "slots", "emitted_slots", "distinct_raw_facts", "right_slots", "wrong_slots", "mixed_slots",
    "unjudged_slots", "exhaustive_documents", "labelled_log_p_sum", "labelled_facts",
    "gold_likelihood_unavailable_documents", "failed_documents", "completed_ms", "distinct_predicted_entity_facts",
    "duplicate_entity_facts", "trusted_exact_counts", "trusted_absolute_error_sum", "trusted_available_predictions",
    "reference_targets", "rematched_assigned", "rematched_log_p_sum", "rematched_moved_targets", "fixed_missing_targets",
    "rematched_missing_targets", "fixed_zero_probability_targets", "rematched_zero_probability_targets", "cost_matched_assigned",
    "cost_matched_log_p_sum", "reveal_targets", "wrong_soft_relation_inputs", "recovered_soft_relation_inputs",
    "matched_volume_documents", "matched_volume_facts", "matched_volume_true_positives", "pooled_facts", "drawn_facts",
    "pooled_drawn_facts", "chosen_size_sum", "expected_f1_sum", "realised_f1_sum")
_STEP_FLOATS = {"labelled_log_p_sum", "completed_ms", "rematched_log_p_sum", "cost_matched_log_p_sum", "expected_f1_sum",
                "realised_f1_sum"}
METRICS = ("judged_only_precision", "recall", "f1", "fixed_target_gold_log_p", "matched_volume_recall",
           "exhaustive_precision", "rematched_gold_log_p", "trusted_exact_count_accuracy",
           "trusted_mean_absolute_count_error", "fixed_assignment_coverage", "rematched_assignment_coverage",
           "cost_matched_gold_log_p")
#: The sums the twelve metrics are computed from, for cheap resampling.
_METRIC_SUMS = ("documents", "exhaustive_documents", "labelled_facts", "matched_volume_documents",
                "matched_volume_true_positives", "rematched_assigned", "trusted_exact_counts",
                "trusted_absolute_error_sum", "trusted_available_predictions", "reference_targets",
                "cost_matched_assigned", "cost_matched_log_p_sum")
GOLD_SCORE_SUMS = ("labelled_facts", "labelled_log_p_sum", "rematched_assigned", "rematched_log_p_sum")


def new_step(step: int = 0) -> dict:
    row = {name: 0.0 if name in _STEP_FLOATS else 0 for name in _STEP_SUMS}
    row.update(step=step, counts=[0, 0, 0], exhaustive_counts=[0, 0, 0], gold_call=None,
               reveal_probability_sum=[0.0] * 5, reveal_max_normalization_error=0.0,
               calibration=[dict.fromkeys(_BIN_FIELDS, 0) for _ in range(CALIBRATION_BINS)])
    return row


def add_step(total: dict, row: dict) -> None:
    for name in _STEP_SUMS:
        total[name] += row[name]
    for name in ("counts", "exhaustive_counts", "reveal_probability_sum"):
        total[name] = [a + b for a, b in zip(total[name], row[name])]
    for a, b in zip(total["calibration"], row["calibration"]):
        for name in _BIN_FIELDS:
            a[name] += b[name]
    total["reveal_max_normalization_error"] = max(total["reveal_max_normalization_error"], row["reveal_max_normalization_error"])


def metric_sums(row: dict, likelihood: tuple | None = None) -> tuple:
    if likelihood is None:
        likelihood = tuple(row[name] for name in GOLD_SCORE_SUMS)
    return (*row["counts"], *row["exhaustive_counts"][:2], *(row[name] for name in _METRIC_SUMS), *likelihood)


def metrics_of_sums(sums: Sequence[float]) -> list[float | None]:
    """`METRICS` in order; None where the quantity was not measured."""
    (tp, fp, missed, exhaustive_tp, exhaustive_fp, documents, exhaustive_documents, labelled, volume_documents,
     volume_tp, rematched, exact, absolute_error, available, references, cost_matched, cost_sum,
     fixed_scored, fixed_sum, rematched_scored, rematched_sum) = sums
    ratio = lambda n, d: n / d if d else 0.0
    mean = lambda total, n: total / n if n > 0 and math.isfinite(total) else None
    return [ratio(tp, tp + fp), ratio(tp, tp + missed), f1(tp, fp, missed), mean(fixed_sum, fixed_scored),
            ratio(volume_tp, tp + missed) if documents > 0 and volume_documents == documents else None,
            ratio(exhaustive_tp, exhaustive_tp + exhaustive_fp) if exhaustive_documents else None,
            mean(rematched_sum, rematched_scored),
            exact / exhaustive_documents if exhaustive_documents else None,
            absolute_error / available if available else None,
            ratio(labelled, references) if references else None,
            ratio(rematched, references) if references else None,
            mean(cost_sum, cost_matched)]


def step_metrics(row: dict) -> list[float | None]:
    return metrics_of_sums(metric_sums(row))


def step_report(row: dict, values: list | None = None) -> dict:
    """A summed row as the report shows it: the sums under `counts`, the per-document means and `METRICS`."""
    if values is None:
        values = step_metrics(row)
    documents = max(row["documents"], 1)
    targets = row["reveal_targets"]
    calibration = []
    for index, bin_ in enumerate(row["calibration"]):
        judged = bin_["right"] + bin_["wrong"] + bin_["mixed"]
        calibration.append(dict(probability=[index / CALIBRATION_BINS, (index + 1) / CALIBRATION_BINS], counts=bin_,
                                mean_probability=bin_["probability_sum"] / bin_["candidates"] if bin_["candidates"] else None,
                                judged=judged, judged_right_fraction=bin_["right"] / judged if judged else None))
    report = dict(
        step=row["step"], counts=dict(row),
        fixed_hidden_relation_probe=dict(
            targets=targets,
            mean_p_after_each_endpoint_reveal=[total / targets if targets else None for total in row["reveal_probability_sum"]],
            maximum_normalization_error=row["reveal_max_normalization_error"] if targets else None,
            wrong_soft_relation_inputs=row["wrong_soft_relation_inputs"],
            gold_unique_argmax_without_extra_reveals=row["recovered_soft_relation_inputs"]),
        matched_volume_facts_per_document=row["matched_volume_facts"] / documents if values[4] is not None else None,
        emitted_facts_per_document=row["emitted_slots"] / documents,
        distinct_raw_facts_per_document=row["distinct_raw_facts"] / documents,
        judged_emitted_facts=row["right_slots"] + row["wrong_slots"] + row["mixed_slots"],
        unjudged_emitted_facts=row["unjudged_slots"],
        pooled_facts_per_drawn_fact=row["pooled_facts"] / row["pooled_drawn_facts"] if row["pooled_drawn_facts"] else None,
        chosen_size_per_document=row["chosen_size_sum"] / documents,
        expected_f1_per_document=row["expected_f1_sum"] / documents,
        realised_f1_per_document=row["realised_f1_sum"] / documents, calibration=calibration)
    report.update(zip(METRICS, values))
    return report


def step_summary(record: dict, result: Readout, ontology: Ontology,
                 trusted_facts: Sequence[tuple[int, int, str]] | None = None, provided: bool = False,
                 call: int = 0) -> tuple[dict, list[dict], list]:
    """One readout judged fact by fact (`DiffusionDocument::from_extraction`).

    Returns the row, one entry per answered fact with its judgement, and the answered raw facts with
    the labelled facts each recovers, most frequent first (for `matched_volume`). Every legal pooled
    fact, answered or not, enters the calibration table by its trajectory frequency.
    """
    dataset, exhaustive = record["source"], trusted_facts is not None
    gold, native = reference_facts(record, trusted_facts), _native_mentions(record)
    rated = {(r["subject"], r["object"]) for r in record["relations"]}
    predictions = [(r["subject_entity_id"], r["predicate_id"], r["object_entity_id"]) for r in result.output["relations"]]
    distinct = len(set(predictions))
    row = new_step(call)
    row.update(documents=1, reference_targets=len(gold), distinct_predicted_entity_facts=distinct,
               duplicate_entity_facts=len(predictions) - distinct, pooled_facts=sum(result.legal),
               chosen_size_sum=len(result.selection.decision.chosen), expected_f1_sum=result.selection.decision.expected_f1)
    answered, chosen = iter(predictions), set(result.selection.chosen)
    rows, raw, predicted, linked_mapped = [], {}, set(), {}
    for index, fact in enumerate(result.pooled.facts):
        if not result.legal[index]:
            continue
        label = ontology.native_label(dataset, fact.relation)
        linked = next(answered, None) if index in chosen else None
        if index in chosen and (linked is None or linked[1] != label):
            raise ValueError("the answer's relations differ from the chosen facts")
        if provided and linked is not None:
            subjects, objects = ({int(linked[axis][1:])} & set(range(len(record["entities"]))) for axis in (0, 2))
        else:
            subjects, objects = native.get(fact.subject, set()), native.get(fact.object, set())
        unmapped = not subjects or not objects
        if exhaustive and linked is not None:
            linked_mapped[linked] = linked_mapped.get(linked, False) or not unmapped
        right, wrong = set(), set()
        for s in subjects:
            for o in objects:
                if exhaustive or ((s, o) in rated and relation_judgement(record, s, o, label) is not None):
                    (right if (s, o, label) in gold else wrong).add((s, o, label))
        bin_ = row["calibration"][min(int(fact.probability * CALIBRATION_BINS), CALIBRATION_BINS - 1)]
        bin_["candidates"] += 1
        bin_["emitted"] += index in chosen
        bin_["probability_sum"] += fact.probability
        is_wrong = bool(wrong) or (exhaustive and unmapped)
        judgement = ("mixed" if is_wrong else "right") if right else ("wrong" if is_wrong else "unjudged")
        bin_[judgement] += 1
        if index not in chosen:
            continue
        row[judgement + "_slots"] += 1
        row["emitted_slots"] += 1
        predicted |= right | wrong
        key = (*fact.subject, fact.relation, *fact.object)
        frequency, recovered = raw.get(key, (fact.probability, set()))
        raw[key] = max(frequency, fact.probability), recovered | right
        triples = lambda facts: [[s, o, ontology.relation_index(dataset, name)] for s, o, name in sorted(facts)]
        rows.append(dict(source=dataset, language=record["language"], document=record["id"], slot=fact.query, step=call,
                         subject=list(fact.subject), predicate_id=label, object=list(fact.object),
                         fact_probability=fact.probability, judgement=judgement,
                         judged_right=triples(right), judged_wrong=triples(wrong)))
    if next(answered, None) is not None:
        raise ValueError("the answer holds a relation that is no chosen fact")
    tp, missed = len(predicted & gold), len(gold - predicted)
    fp = len(predicted - gold) + sum(not mapped for mapped in linked_mapped.values())
    row.update(distinct_raw_facts=len(raw), counts=[tp, fp, missed], realised_f1_sum=f1(tp, fp, missed))
    if exhaustive:
        row.update(exhaustive_documents=1, exhaustive_counts=[tp, fp, missed], trusted_exact_counts=int(distinct == len(gold)),
                   trusted_available_predictions=1, trusted_absolute_error_sum=abs(distinct - len(gold)))
    ranked = sorted(raw.items(), key=lambda item: (-item[1][0], item[0]))
    return row, rows, ranked


def matched_volume(steps: Sequence[dict], ranked: Sequence[list]) -> None:
    """Labelled facts each of a pair's readouts recovers with as many facts as the smaller answer holds (D9)."""
    if not ranked:
        return
    volume = min(len(ranked[0]), len(ranked[-1]))
    for step, facts in ((steps[0], ranked[0]), (steps[-1], ranked[-1])):
        recovered = set().union(*(right for _, (_, right) in facts[:volume]))
        step.update(matched_volume_documents=1, matched_volume_facts=volume, matched_volume_true_positives=len(recovered))


def gold_call(measured: list[dict] | None, call: int) -> dict:
    """The fields of a row that hold the labelled facts' log-probability at one circuit call.

    `measured`: `dre.train.diagnostics.gold_log_probabilities` of one document; None when not measured.
    `labelled_*` use the slots the facts were placed in at the comparison's anchor call,
    `rematched_*` use this call's placement. Missing placements and zero-mass events have distinct counts.
    """
    if measured is None:
        return dict(gold_likelihood_unavailable_documents=1)

    fixed = [target["fixed_log_p"] for target in measured if target["fixed_log_p"] is not None]
    rematched = [target["rematched_log_p"] for target in measured if target["rematched_log_p"] is not None]
    # JSON uses null for both missing scores and −inf, so retain whether the fixed slot was scored.
    targets = [dict(target, fixed_slot_available=target["fixed_log_p"] is not None) for target in measured]
    return dict(gold_call=call, gold_likelihood_targets=targets, labelled_log_p_sum=math.fsum(fixed), labelled_facts=len(fixed),
                rematched_log_p_sum=math.fsum(rematched), rematched_assigned=len(rematched),
                fixed_missing_targets=len(measured) - len(fixed), rematched_missing_targets=len(measured) - len(rematched),
                fixed_zero_probability_targets=fixed.count(-math.inf), rematched_zero_probability_targets=rematched.count(-math.inf),
                rematched_moved_targets=sum(target["rematched_slot"] is not None and target["rematched_slot"] != target["fixed_slot"]
                                            for target in measured))


def paired_gold_sums(first: dict, last: dict) -> tuple[tuple, tuple]:
    """The two endpoints' sums in `GOLD_SCORE_SUMS` order, over shared scored fact events."""
    paired = [[], []]
    earlier = {target["fact"]: target for target in first.get("gold_likelihood_targets", ())}
    later = {target["fact"]: target for target in last.get("gold_likelihood_targets", ())}
    if "gold_likelihood_targets" in first and "gold_likelihood_targets" in last:
        if earlier.keys() != later.keys() or any(earlier[fact]["fixed_slot"] != target["fixed_slot"] for fact, target in later.items()):
            raise ValueError("gold likelihood endpoints have different anchor facts or slots")
    for key in ("fixed_log_p", "rematched_log_p"):
        scores = [(earlier[fact][key], target[key]) for fact, target in later.items()
                  if fact in earlier and earlier[fact][key] is not None and target[key] is not None]
        for side in (0, 1):
            paired[side].extend((len(scores), math.fsum(pair[side] for pair in scores)))
    return tuple(paired[0]), tuple(paired[1])


# ---------------------------------------------------------------------------------------------
# Where each labelled fact is lost (`eval/loss_stages.rs`)

#: Byte-length bins 1, 2-3, 4-7, ..., >= 1024 of the report's width tables (report format).
WIDTH_BINS = 11
_LOST_AT = ("output", "pair_not_in_pool", "relation_not_in_pool", "only_illegal_in_pool", "outside_top_k",
                "removed_by_document_selection", "lost_after_selection")


def lost_facts(record: dict, result: Readout, counts_slots: Sequence[dict], ontology: Ontology,
                trusted_facts: Sequence[tuple[int, int, str]] | None = None, provided: bool = False) -> dict:
    """Each labelled fact counted once (`stages` of the report): answered, or at the first step of the readout that lost it."""
    dataset = record["source"]
    gold, native = reference_facts(record, trusted_facts), _native_mentions(record)
    rated = {(r["subject"], r["object"]) for r in record["relations"]}
    judged = lambda s, o, label: trusted_facts is not None or (
        (s, o) in rated and relation_judgement(record, s, o, label) is not None)
    predicted = set()
    for slot in counts_slots:
        if not slot["emitted"]:
            continue
        if provided:
            subjects, objects = ({int(slot[name][1:])} for name in ("subject_entity_id", "object_entity_id"))
        else:
            subjects, objects = (native.get(_span(slot[name]), ()) for name in ("subject_span", "object_span"))
        predicted |= {(s, o, slot["predicate_id"]) for s in subjects for o in objects if judged(s, o, slot["predicate_id"])}
    facts = result.pooled.facts
    allowed = set(ontology.allowed_relations(dataset))
    labels = [ontology.native_label(dataset, fact.relation) if fact.relation in allowed else None for fact in facts]
    endpoints = [(native.get(fact.subject, set()), native.get(fact.object, set())) for fact in facts]
    grounded_pairs: dict[tuple[int, int], set[int]] = {}
    for i, aliases in enumerate(result.pooled.grounded):
        for subject, object_ in aliases:
            for subj in native.get(subject, ()):
                for obj in native.get(object_, ()):
                    grounded_pairs.setdefault((subj, obj), set()).add(i)
    chosen, decided = set(result.selection.chosen), set(result.selection.decision.chosen)
    stages = dict.fromkeys(_LOST_AT, 0)
    for s, o, label in gold:
        pair = grounded_pairs.get((s, o), ())
        holders = [i for i in pair if labels[i] == label]
        lost_at = ("output" if (s, o, label) in predicted else
                   ("relation_not_in_pool" if pair else "pair_not_in_pool") if not holders else
                   "only_illegal_in_pool" if not any(result.legal[i] for i in holders) else
                   "outside_top_k" if not decided.intersection(holders) else
                   "lost_after_selection" if chosen.intersection(holders) else "removed_by_document_selection")
        stages[lost_at] += 1

    def widths(spans):
        bins = [0] * WIDTH_BINS
        for start, end in spans:
            bins[min(max(end - start, 1).bit_length() - 1, WIDTH_BINS - 1)] += 1
        return bins

    pool_spans = [span for fact in facts for span in (fact.subject, fact.object)]
    stages = dict(documents=1, gold=len(gold), **stages, gold_mentions=len(native),
                  gold_mentions_in_pool=len(native.keys() & set(result.pooled.mentions)), pool_facts=len(facts),
                  pool_legal_facts=sum(result.legal), decided_facts=len(decided), chosen_facts=len(chosen),
                  pool_endpoint_widths=widths(pool_spans),
                  chosen_endpoint_widths=widths(span for i in sorted(chosen) for span in (facts[i].subject, facts[i].object)),
                  gold_mention_widths=widths(native))
    index = lambda triples: [[s, o, ontology.relation_index(dataset, label)] for s, o, label in sorted(triples)]
    sweep = [dict(probability=fact.probability,
                  rated=index({(s, o, labels[i]) for s in endpoints[i][0] for o in endpoints[i][1] if judged(s, o, labels[i])}))
             for i, fact in enumerate(facts) if result.legal[i]]
    return dict(id=record["id"], source=dataset, language=record["language"], stages=stages,
                gold_triples=index(gold), sweep_facts=sweep)
