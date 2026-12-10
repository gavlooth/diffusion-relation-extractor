"""The relation inventory, the relations legal for each dataset, and the hard ontology rules.

From `rust/src/ontology.rs`, `rust/src/schema_domain.rs`, `rust/src/guidance.rs` and
`rust/crates/dre-relations/src/{factor_constraints.rs,relation_domains.rs}`.

- Inventory: `data/ontology_constraints/canonical_relations.json`, the file Rust embeds. A relation
  has one canonical identity; each dataset names it by its own native label.
- Legal relations of a dataset: the native labels of that dataset and NO_RELATION (EMPTY). A
  document's dataset is given, never guessed from a label's text (Rust X22).
- Hard rules: the rules marked `hard` of `data/ontology_constraints/<dataset>.json`. A snapshot's
  configuration carries its own copy of those files (`guidance.constraint_specs`) and its own label
  order and schemas; when a configuration is given, they are used, as the trained model does.
  Rules that are only regularities of the training data (`candidates`) are never applied.

A type rule excludes a relation only when both entities have complete types from the labels or the
user. Unknown, incomplete or predicted types exclude nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Hashable, Sequence

NO_RELATION = "NO_RELATION"
ONTOLOGY_VERSION = "audited-directed-637-v2"
_DATA = Path(__file__).resolve().parents[2] / "data" / "ontology_constraints"


@lru_cache(maxsize=1)
def canonical_inventory() -> dict:
    """`relations` (id, name, description) and `native_labels` (label, canonical, source) of the tracked file."""
    inventory = json.loads((_DATA / "canonical_relations.json").read_text())
    if inventory["version"] != ONTOLOGY_VERSION:
        raise ValueError("unsupported canonical ontology version")
    return inventory


@lru_cache(maxsize=None)
def constraint_spec(dataset: str) -> dict:
    """The tracked rule file of one dataset."""
    if dataset not in {row["source"] for row in canonical_inventory()["native_labels"]}:
        raise ValueError(f"unknown dataset {dataset}")
    return json.loads((_DATA / f"{dataset}.json").read_text())


@dataclass(frozen=True)
class EntityFacts:
    """What is known of one entity: its identifier, a trusted ontology identity, and its types."""

    id: Hashable
    canonical_id: str | None = None
    types: frozenset[str] = field(default_factory=frozenset)
    #: "gold", "provided", "predicted" or "unknown".
    provenance: str = "unknown"
    #: True only for a complete list of types with their ancestors.
    types_complete: bool = False

    @property
    def certain(self) -> bool:
        return self.types_complete and self.provenance in ("gold", "provided")

    @property
    def identity(self) -> Hashable:
        return self.id if self.canonical_id is None else self.canonical_id


@dataclass(frozen=True)
class _Rule:
    declaration: dict
    labels: tuple[int, ...]

    @property
    def kind(self) -> str:
        return self.declaration["kind"]

    def excepted(self, subject: EntityFacts, object_: EntityFacts) -> bool:
        exceptions = self.declaration.get("exceptions") or ()
        return subject.identity in exceptions or object_.identity in exceptions


class Ontology:
    """Relation indices of the model, their native labels per dataset, and the hard rules per dataset."""

    def __init__(self, config: dict | None = None):
        if config is None:
            inventory = canonical_inventory()
            self.labels = tuple(row["id"] for row in inventory["relations"])
            index = {label: i for i, label in enumerate(self.labels)}
            schemas: dict[str, dict[str, int]] = {}
            for row in inventory["native_labels"]:
                schemas.setdefault(row["source"], {NO_RELATION: index[NO_RELATION]})[row["label"]] = index[row["canonical"]]
            self._specs = None
        else:
            self.labels = tuple(config["ontology"]["labels"])
            index = {label: i for i, label in enumerate(self.labels)}
            schemas = {schema["id"]: {alias: index[schema["label_mapping"][alias]] for alias in schema["labels"]}
                       for schema in config["output_schemas"]}
            self._specs = {}
            for spec in config["guidance"]["constraint_specs"]:
                self._specs.setdefault(spec["namespace"], []).append(spec)
        if len(index) != len(self.labels) or config is not None and config["ontology"]["no_relation"] != NO_RELATION:
            raise ValueError("the ontology needs distinct relations and the NO_RELATION identity")
        self.no_relation = index[NO_RELATION]
        self.schemas = schemas
        self._native: dict[str, dict[int, str]] = {}
        for name, aliases in schemas.items():
            # Sorted, so that the first alias in label order names a relation (Rust `native_label`).
            native = {relation: alias for alias, relation in sorted(aliases.items(), reverse=True)}
            if aliases.get(NO_RELATION) != self.no_relation or len(native) != len(aliases):
                raise ValueError(f"schema {name} needs distinct labels including NO_RELATION")
            self._native[name] = native
        self._rules: dict[str, tuple[_Rule, ...]] = {}

    def allowed_relations(self, dataset: str) -> list[int]:
        """Relation indices legal for a document of `dataset`, ascending, NO_RELATION among them."""
        return sorted(self._native[dataset])

    def native_label(self, dataset: str, relation: int) -> str:
        try:
            return self._native[dataset][relation]
        except KeyError:
            raise ValueError(f"relation {relation} is not legal for {dataset}") from None

    def relation_index(self, dataset: str, native_label: str) -> int:
        return self.schemas[dataset][native_label]

    def rules(self, dataset: str) -> tuple[_Rule, ...]:
        """The hard rules of `dataset` whose labels the schema holds (`OntologyConstraints::compile`)."""
        if dataset not in self._rules:
            specs = [constraint_spec(dataset)] if self._specs is None else self._specs.get(dataset, [])
            aliases, rules = self.schemas[dataset], []
            for spec in specs:
                if spec["version"] != 1 or spec["namespace"] != dataset:
                    raise ValueError("unsupported rule file version or dataset")
                seen = set()
                for declaration in spec["rules"]:
                    if not declaration["hard"]:
                        continue
                    if declaration["id"] in seen:
                        raise ValueError(f"duplicate rule {declaration['id']}")
                    seen.add(declaration["id"])
                    names = declaration["labels"] if declaration["kind"] == "mutual_exclusion" else [declaration["label"]]
                    if not names or any(not name.startswith(dataset + ":") for name in names):
                        raise ValueError(f"rule {declaration['id']} has no labels or labels of another dataset")
                    if all(name in aliases for name in names):
                        rules.append(_Rule(declaration, tuple(aliases[name] for name in names)))
            self._rules[dataset] = tuple(rules)
        return self._rules[dataset]

    def unary_legal(self, dataset: str, relation: int, subject: EntityFacts, object_: EntityFacts) -> bool:
        """Whether a fact with this relation between these entities breaks no rule on its own."""
        if relation == self.no_relation or relation not in self._native[dataset]:
            return False
        for rule in self.rules(dataset):
            if rule.labels[0] != relation or rule.excepted(subject, object_):
                continue
            declaration = rule.declaration
            if rule.kind == "cardinality" and declaration["maximum"] == 0:
                return False
            # Both entities must be known, also for a rule on one side only.
            if rule.kind == "type_domain_range" and subject.certain and object_.certain:
                for required, entity in ((declaration["domain"], subject), (declaration["range"], object_)):
                    if required and not entity.types.intersection(required):
                        return False
        return True

    def feasible(self, dataset: str, facts: Sequence[tuple[int, int, int]], entities: Sequence[EntityFacts],
                 groups: Sequence[Hashable] | None = None) -> bool:
        """Whether a complete answer breaks no hard rule (`ConstraintSolver::validate_assignments`).

        `facts`: (subject entity index, relation, object entity index). Two entities are the same for
        the rules between facts when they share a group of `groups` or a trusted identity; exceptions
        and types are read from each fact's own entities.
        """
        parent = list(range(len(entities)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        linked: dict[Hashable, int] = {}
        for i, entity in enumerate(entities):
            for key in (("group", groups[i]) if groups is not None else None,
                        ("identity", entity.canonical_id) if entity.canonical_id is not None else None):
                if key is None:
                    continue
                if key in linked:
                    a, b = root(i), root(linked[key])
                    parent[max(a, b)] = min(a, b)
                linked[key] = i
        if not all(self.unary_legal(dataset, r, entities[s], entities[o]) for s, r, o in facts):
            return False
        for rule in self.rules(dataset):
            if rule.kind == "type_domain_range":
                continue
            active = [(root(s), r, root(o)) for s, r, o in facts
                      if r in rule.labels and not rule.excepted(entities[s], entities[o])]
            declaration = rule.declaration
            if rule.kind == "cardinality":
                others: dict[int, set[int]] = {}
                for s, _, o in active:
                    anchor, other = (s, o) if declaration["anchor"] == "subject" else (o, s)
                    others.setdefault(anchor, set()).add(other)
                if any(len(distinct) > declaration["maximum"] for distinct in others.values()):
                    return False
            for position, (s, r, o) in enumerate(active):
                for t, q, u in active[position + 1:]:
                    if rule.kind == "antisymmetric":
                        if (s, o) == (u, t):
                            return False
                    elif rule.kind == "mutual_exclusion" and r != q:
                        scope = declaration["scope"]
                        if (s == t and o == u if scope == "directed_pair" else
                                (s == t and o == u) or (s == u and o == t) if scope == "unordered_pair" else
                                s == t if scope == "subject" else o == u):
                            return False
        return True
