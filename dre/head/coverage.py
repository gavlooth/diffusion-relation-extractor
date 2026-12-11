"""One-to-one compatibility of frozen slots with distinct labelled facts."""


def compatibility(held, facts, no_relation):
    by_label = {}
    for i, fact in enumerate(facts):
        by_label.setdefault(fact.label, []).append(i)
    all_facts = tuple(range(len(facts)))
    agreeing = {}
    edges = []
    for values in held:
        relation = values[0]
        if relation == no_relation:
            edges.append(())
            continue
        key = tuple(values)
        if key not in agreeing:
            candidates = all_facts if relation is None else by_label.get(relation, ())
            agreeing[key] = (tuple(i for i in candidates if facts[i].agrees(values))
                             if any(value is not None for value in values[1:]) else candidates)
        edges.append(agreeing[key])
    return edges


def maximum_matching(edges, fact_count):
    """Immutable input edges; return the slot for each fact and the matched count."""
    owners, seen = [-1] * fact_count, [-1] * fact_count

    def place(slot, key):
        for fact in edges[slot]:
            if seen[fact] == key:
                continue
            seen[fact] = key
            if owners[fact] < 0 or place(owners[fact], key):
                owners[fact] = slot
                return True
        return False

    covered = 0
    for slot in range(len(edges)):
        if covered == fact_count:
            break
        covered += place(slot, slot)
    return owners, covered
