"""The training objective of one microbatch (`rollout` of `rust/src/train/production_triplet.rs`).

Every document is one row of the head and one chain of the circuit. A document's occurrence is
either a forward row (clean fields corrupted at its drawn noise level, D4) or an own-trajectory row
(the detached reverse process run from all-hidden down to that level, D4 and D6). Both kinds meet in
one `FieldState` that the attached prepass, the soft feedback and the attached content call read
exactly as extraction does (D6); clean identities are supervision only and never an input.

The clean event places the labelled facts in source order on the ordered chain slots; the
likelihood therefore depends on that placement and is not a sum over slot permutations
(`placed_facts`, lines 576-659 of the Rust file).
"""

from contextlib import nullcontext
from dataclasses import dataclass, fields, replace

import torch
from torch.nn import functional

from dre.data.packing import shape_bucket
from dre.extract.reverse import ReverseProcess
from dre.head.count import CountContext, CountRecord, DocumentCountKey, count_target
from dre.head.linker import LinkBatch, LinkMention
from dre.head.keep import slots_that_can_close
from dre.head.revision import RevisionRecord, revision_loss, revision_target
from dre.head.relation import schema_label_indices
from dre.head.state import FieldState, SlotLayout, SoftMask, SourceSupport
from dre.layout import BatchLayout
from dre.train.corruption import draw_corruption, forward_extra_weight, own_probability
from dre.train.keep import label_call, replay_keep_loss
from dre.train.labels_clock import clock_stop_loss, clock_stop_targets
from dre.train.loss import LossTerms, count_loss, event_loss, flow_update, role_pointer_loss
from dre.train.targets import absent_sets, content_target, forward_target, gold_facts, placed_facts


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return type(value)(item.detach() for item in value)
    return value


def detached_source(encoded):
    """The same source banks without their graph, for the detached own-trajectory calls."""
    def plain(part):
        return replace(part, **{item.name: _plain(getattr(part, item.name)) for item in fields(part)})
    return replace(plain(encoded), banks=plain(encoded.banks), span_prior=plain(encoded.span_prior))


def document_support(documents, width, device):
    """One document per row: its tokens' raw covers, legal UTF-8 byte offsets and raw boundaries."""
    offsets, legal_offsets, boundaries = [], [], []
    for document in documents:
        covers = list(zip(document.tokens.raw_start.tolist(), document.tokens.raw_end.tolist(), strict=True))
        character_starts, cursor = {0}, 0
        for character in document.record["text"]:
            cursor += len(character.encode("utf-8"))
            character_starts.add(cursor)
        legal = [[offset for offset in range(end - start + 1) if start + offset in character_starts]
                 for start, end in covers]
        offsets.append(covers)
        legal_offsets.append(legal)
        boundaries.append(sorted({start + offset for (start, _), own in zip(covers, legal) for offset in own}))
    layout = BatchLayout.one_document_per_row([document.token_count for document in documents], width, device)
    # The byte axis is padded to its power-of-two bucket of at least 32, as the extractor pads it.
    classes = shape_bucket(max(32, max(end - start + 1 for row in offsets for start, end in row)))
    support = SourceSupport.from_layout(layout, offsets, classes, device, legal_offsets)
    return layout, support, offsets, boundaries


def encode_microbatch(model, documents, physical, relations, pad_id, profile):
    """The packed encoder call, then one document per row for the head (`rollout`, lines 1620-1650)."""
    rows = [row for row in physical.placement if row]
    order = [index for row in rows for index in row]
    selected = [documents[index] for index in order]
    layout = BatchLayout.packed([[documents[index].token_count for index in row] for row in rows],
                                physical.tokens, model.device)
    ids = torch.full((len(rows), physical.tokens), pad_id, dtype=torch.long)
    for row, indices in enumerate(rows):
        first = 0
        for index in indices:
            own = torch.from_numpy(documents[index].tokens.ids)
            ids[row, first:first + len(own)] = own
            first += len(own)
    freeze = model.config["train"]["freeze_encoder"]
    with profile("encoder"), torch.no_grad() if freeze else nullcontext():
        raw = model.encoder_bank_projection(model.encoder(ids.to(model.device), layout))
    width = max(document.token_count for document in selected)

    def unpacked(bank):
        parts = []
        for row, indices in enumerate(rows):
            first = 0
            for index in indices:
                length = documents[index].token_count
                parts.append(functional.pad(bank[row, first:first + length], (0, 0, 0, width - length)))
                first += length
        return torch.stack(parts)

    own_layout, support, offsets, boundaries = document_support(selected, width, model.device)
    with profile("source_banks"):
        encoded = model.prepare_encoded(unpacked(raw.h_early), unpacked(raw.h_final), own_layout, support, relations)
    return encoded, order, selected, offsets, boundaries


def _soft_fill(name):
    return -torch.inf if name.startswith("evidence_") else 0


def _resized(process, counts):
    """The process state on slot axes of `counts` slots per row; new slots are hidden."""
    old = process.state
    width = max(counts, default=0)
    kept = min(old.values.shape[1], width)
    values = old.values.new_full((process.rows, width, 5), -1)
    supplied = torch.zeros_like(values, dtype=torch.bool)
    values[:, :kept], supplied[:, :kept] = old.values[:, :kept], old.supplied[:, :kept]
    soft = None
    if old.soft is not None:
        parts = {}
        for item in fields(old.soft):
            value = getattr(old.soft, item.name)
            grown = value.new_full((process.rows, width, *value.shape[2:]), _soft_fill(item.name))
            grown[:, :kept] = value[:, :kept]
            parts[item.name] = grown
        soft = SoftMask(**parts)
    process.state = FieldState(values, supplied, soft)
    process.counts = list(counts)
    process.slots = SlotLayout.from_rows([[(0, slot) for slot in range(count)] for count in counts], process.encoded.layout)
    process.legal = process._legal()


def _keep_soft_rows(process, before, rows):
    """Rows that did not take the call keep the soft input they had before it."""
    soft = process.state.soft
    if soft is None or not rows:
        return
    index = torch.tensor(rows, device=process.state.values.device)
    for item in fields(soft):
        value = getattr(soft, item.name)
        kept = value.new_full((len(rows), *value.shape[1:]), _soft_fill(item.name))
        if before.soft is not None:
            earlier = getattr(before.soft, item.name)
            kept[:, :earlier.shape[1]] = earlier[index]
        setattr(soft, item.name, value.index_copy(0, index, kept))


def own_rollout(process, draws, documents, facts, max_calls):
    """Detached reverse calls of the own rows until each reaches its drawn level (lines 1689-1888).

    A row whose next call would be its last stops before it and keeps that state, its soft input and
    its count context; the attached pass then makes that call. Returns each row's labelled keep
    records, call by call (fully labelled documents only).
    """
    rows = range(process.rows)
    exposed = [draw.own for draw in draws]
    trajectories = [[] for _ in rows]
    process.revision_records = []
    while True:
        for row in rows:
            exposed[row] = (exposed[row] and process.calls[row] + 1 < max_calls
                            and process.levels[row] > draws[row].level)
        process.done = [not flag for flag in exposed]
        if not any(exposed):
            break
        before = process.state
        prepared = process.prepare_call()
        for row in rows:
            if exposed[row] and prepared.births[row].last:
                exposed[row] = False
        process.done = [not flag for flag in exposed]
        held = process.state.values.tolist()
        for row in rows:
            if exposed[row]:
                own = [[None if value < 0 else value for value in slot]
                       for slot in held[row][:process.counts[row]]]
                missing = len(facts[row]) - covered_facts(own, facts[row], process.model.no_relation)
                target = count_target(missing, documents[row].fully_labelled, prepared.count_inputs[row].support())
                process.count_history[row].append(CountRecord.capture(prepared.count_inputs[row], target))
        if not any(exposed):
            break
        content = process.apply_openings(prepared)
        _record_revision(process.revision_examples, documents, facts, process.revision_records, process.model.no_relation)
        results = process.refine(content, prepared)
        _record_keep(results, documents, facts, trajectories)
        stopped = [row for row in rows if not exposed[row]]
        _keep_soft_rows(process, before, stopped)
    return trajectories


def _record_keep(results, documents, facts, trajectories):
    examples = next((result.keep for result in results if result is not None and result.keep is not None), None)
    if examples is None:
        return
    device = examples.inputs.device
    for row, result in enumerate(results):
        if result is None or not documents[row].fully_labelled:
            continue
        at = [index for index, (owner, _) in enumerate(examples.slots) if owner == row]
        if not at:
            continue
        index = torch.tensor(at, device=device)
        # The state the call drew from, every slot of the row.
        held = [[None if value < 0 else value for value in slot]
                for slot in result.frame.state.values[row, :len(result.drawn)].tolist()]
        trajectories[row].append(label_call(
            slots=torch.tensor([examples.slots[i][1] for i in at], device=device), inputs=examples.inputs[index],
            held=held, drawn=[examples.drawn[i] for i in at], alone=[examples.alone[i] for i in at],
            prefixes=examples.prefixes[index], checked=examples.checked[index],
            facts=[fact.canonical for fact in facts[row]], no_relation=result.frame.circuit.no_relation))


def _record_revision(examples, documents, facts, records, no_relation):
    if examples is None:
        return
    coverage, gold = {}, {}
    indices, targets = [], []
    for index, (row, slot) in enumerate(examples.slots):
        if not documents[row].fully_labelled:
            continue
        if row not in gold:
            gold[row] = [fact.canonical for fact in facts[row]]
        fits = True
        if examples.held[row][slot][0] == no_relation:
            if row not in coverage:
                coverage[row] = slots_that_can_close(examples.held[row], gold[row], no_relation)[1]
            fits = coverage[row]
        target = revision_target(examples.held[row][slot], examples.supplied[row][slot], gold[row], no_relation,
                                 fully_labelled=True, facts_fit=fits)
        if target is not None:
            indices.append(index)
            targets.append(target)
    if indices:
        index = torch.tensor(indices, device=examples.inputs.device)
        records.append(RevisionRecord(examples.inputs[index], examples.masks[index],
                                      torch.tensor(targets, dtype=torch.bool, device=index.device),
                                      torch.tensor([examples.slots[at][0] for at in indices], device=index.device)))


def covered_facts(held, facts, no_relation):
    """Distinct facts an own row's slots cover before the opening decision (`own_coverage`).

    Every slot not closed EMPTY, a fully hidden one included, may cover any fact its held values
    agree with; the count is the size of a maximum one-to-one assignment, slots in order.
    """
    agreeing = {}
    wanted = []
    for values in held:
        if values[0] == no_relation:
            continue
        key = tuple(values)
        if key not in agreeing:
            agreeing[key] = [index for index, fact in enumerate(facts) if fact.canonical.agrees(values)]
        wanted.append(agreeing[key])
    holders = {}

    def take(slot, seen):
        for fact in wanted[slot]:
            if fact in seen:
                continue
            seen.add(fact)
            if fact not in holders or take(holders[fact], seen):
                holders[fact] = slot
                return True
        return False

    for slot in range(len(wanted)):
        if len(holders) == len(facts):
            break
        take(slot, set())
    return len(holders)


def linker_identities(record):
    """Per entity its linker identity (`linker_identities`): REDFM and SREDFM release one entity entry
    per mention with the Wikidata identity in `source_id`; other sources keep their own clusters."""
    canonical, result = {}, []
    for index, entity in enumerate(record["entities"]):
        identity = None
        if record["source"] in ("redfm", "sredfm") and entity.get("source_id"):
            name = entity["source_id"]
            for prefix in ("http://www.wikidata.org/entity/", "https://www.wikidata.org/entity/"):
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    break
            number = name[1:]
            if name.startswith("Q") and number.isascii() and number.isdigit() and number[0] != "0":
                identity = name
        result.append(index if identity is None else canonical.setdefault(identity, index))
    return result


def linker_loss(model, encoded, documents, offsets):
    """Per document the mean binary cross-entropy of its mention pairs, on the linker's own
    parameters over the detached encoder output (`linker_losses_batched`) `[D]`."""
    mentions, identities = [], []
    for row, document in enumerate(documents):
        record = document.record
        own = linker_identities(record)
        owners = {}
        for entity, item in enumerate(record["entities"]):
            for mention in item["mentions"]:
                owners.setdefault((mention["start"], mention["end"]), set()).add(entity)
        for span in sorted(owners):
            if len(owners[span]) != 1:
                continue  # a span shared by several entities has no known identity
            mention = LinkMention.from_raw_span(row, 0, 0, record["text"], offsets[row], span)
            if mention is None:
                raise ValueError(f"{record['id']}: mention {span} has no overlapping source token")
            mentions.append(mention)
            identities.append(own[next(iter(owners[span]))])
    result = encoded.h_final.new_zeros(len(documents))
    pairs = LinkBatch.within_documents(mentions).pairs
    if not pairs:
        return result
    logits = model.same_entity_linker(encoded.h_final.detach(), mentions, pairs)
    labels = logits.new_tensor([float(identities[a] == identities[b]) for a, b in pairs])
    rows = torch.tensor([mentions[a].row for a, _ in pairs], device=logits.device)
    losses = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    counts = torch.zeros_like(result).index_add(0, rows, torch.ones_like(losses))
    return result.index_add(0, rows, losses) / counts.clamp_min(1)


@dataclass
class BatchObjective:
    loss: torch.Tensor
    terms: LossTerms
    keep: dict
    event: object
    call: object
    scored: list
    metrics: dict

    def flows(self):
        """The microbatch's Eq. (9) flows; call after `loss.backward()`. None without a scored document."""
        if not any(self.scored):
            return None
        return flow_update(self.event, self.call, self.scored, self.metrics["target_variables"],
                           self.metrics["logical_documents"])


def batch_objective(model, documents, physical, relations, options, *, step, seed, pad_id,
                    negatives=None, profile=None, logical_documents=None):
    """The loss of the documents `physical` places, scaled by the whole logical batch."""
    logical_documents = len(documents) if logical_documents is None else logical_documents
    profile = (lambda name: nullcontext()) if profile is None else profile
    max_slots, max_calls = options["max_slots"], options["max_calls"]
    encoded, order, selected, offsets, boundaries = encode_microbatch(model, documents, physical, relations, pad_id, profile)
    rows = range(len(selected))
    with profile("targets"):
        facts = [gold_facts(document, encoded.support, row, no_relation=model.no_relation)
                 for row, document in enumerate(selected)]
        absent = [absent_sets(document, model.config, gold,
                              checked=() if negatives is None else negatives.for_document(document))
                  for document, gold in zip(selected, facts, strict=True)]
    draws = [draw_corruption(document, [fact.alias_count for fact in gold], seed=seed, step=step, occurrence=index,
                             max_slots=max_slots, soft_probability=model.config["train"]["soft_mask_probability"],
                             own_probability=own_probability(options, step))
             for index, document, gold in zip(order, selected, facts, strict=True)]
    keys = [DocumentCountKey.from_document(document.record["source"], document.record["language"],
                                           len(document.record["text"].encode("utf-8"))) for document in selected]
    allowed = [schema_label_indices(model.config, document.record["source"]) for document in selected]
    process = ReverseProcess(model, detached_source(encoded), keys, [draw.key & ((1 << 63) - 1) for draw in draws],
                             allowed, max_slots, max_calls, offsets, boundaries)
    with profile("own_trajectory"), torch.no_grad():
        trajectories = own_rollout(process, draws, selected, facts, max_calls)

    # One state for both kinds of row: an own row's saved state, a forward row's corrupted clean fields.
    process.encoded = encoded
    process.done = [False] * len(selected)
    before = [process.counts[row] if draw.own else len(draw.survivors) for row, draw in enumerate(draws)]
    _resized(process, before)
    forward_rows = [row for row, draw in enumerate(draws) if not draw.own]
    _keep_soft_rows(process, FieldState(process.state.values, process.state.supplied), forward_rows)
    alias = encoded.boundary_alias_host
    shown = []  # (row, slot, field, canonical value) of every revealed field of a forward survivor
    for row in forward_rows:
        draw = draws[row]
        process.contexts[row] = CountContext()
        process.document_memory[row] = model.document_memory.initial(1, model.device)[0].detach()
        process.levels[row], process.calls[row] = draw.level, 0
        process.previous_actions[row] = [0, 0, 0]
        for slot, survivor in enumerate(draw.survivors):
            relation, *points = facts[row][survivor.fact].assignment(survivor.alias)
            clean = [relation] + [alias[row][point.token][point.byte] for point in points]
            shown.extend((row, slot, field, value) for field, (value, revealed)
                         in enumerate(zip(clean, survivor.revealed, strict=True)) if revealed)
    if shown:
        at_row, at_slot, at_field, value = (torch.tensor(column, device=model.device) for column in zip(*shown))
        process.state.values[at_row, at_slot, at_field] = value
    levels = list(process.levels)

    # The pre-opening call: the count law, the opening decision and the soft feedback (S1 Algorithm 1).
    # Only a complete inventory supervises the count, so without one the call needs no graph.
    counted = any(document.fully_labelled for document in selected)
    process.document_memory, historical_count, historical_labels = model.count.replay(process.count_history)
    with profile("denoiser_prepass"), nullcontext() if counted else torch.no_grad():
        pre = process.prepare_call()
    count_targets, beyond_capacity = [], []
    held = process.state.values.tolist()
    for row, (document, draw) in enumerate(zip(selected, draws, strict=True)):
        own = [[None if value < 0 else value for value in slot] for slot in held[row][:before[row]]]
        covered = covered_facts(own, facts[row], model.no_relation) if draw.own else len(draw.survivors)
        missing = len(facts[row]) - covered
        beyond = missing >= pre.count_inputs[row].support()
        count_targets.append(count_target(missing, document.fully_labelled, pre.count_inputs[row].support()))
        beyond_capacity.append(draw.overflow or document.fully_labelled and beyond)
    count = count_loss(pre.count_log_probabilities, count_targets) + historical_count
    labels = count.new_tensor([previous + int(target is not None)
                               for previous, target in zip(historical_labels, count_targets, strict=True)])
    count = count / labels.clamp_min(1)
    with profile("clock_stop_labels"):
        clock_labels, stop_labels = clock_stop_targets(process, pre, facts, draws, selected)
    decision_losses = clock_stop_loss(pre, levels, clock_labels, stop_labels)
    with profile("soft_feedback"), torch.no_grad():
        process.apply_openings(pre, soft_feedback=[draw.soft for draw in draws], retry_rows=[draw.own for draw in draws])
        _record_revision(process.revision_examples, selected, facts, process.revision_records, model.no_relation)
    openings = [after - start for after, start in zip(process.counts, before, strict=True)]
    # H173: a partly labelled row gets a slot for each labelled fact, as far as the slot limit reaches.
    scoring = [slots if document.fully_labelled else max(slots, min(len(gold), max_slots))
               for slots, document, gold in zip(process.counts, selected, facts, strict=True)]
    _resized(process, scoring)

    with profile("denoiser_content"):
        frame = model.denoise(encoded, process.state, process.slots, process.legal)
    with profile("targets"):
        state = process.state
        conditions = frame.evidence()
        # A generated value is a prediction to revise: it stays in the neural state but only a
        # supplied value conditions the clean event of an own row (`supplied_condition`).
        supplied_only = frame.evidence(FieldState(state.values.masked_fill(~state.supplied, -1), state.supplied))
        held = state.values.tolist()
        placements, targets, forward, variables, positive_fields, empties, forward_hidden = [], [], [], [], [], [], []
        for row, (document, draw, gold) in enumerate(zip(selected, draws, facts, strict=True)):
            if draw.own:
                conditions[row] = supplied_only[row]
            own = [[None if value < 0 else value for value in slot] for slot in held[row][:scoring[row]]]
            placed = placed_facts(own, gold, None if draw.own else draw.survivors)
            target, fields_scored, empty_slots = content_target(conditions[row], placed, gold, absent[row],
                                                                document.fully_labelled, model.no_relation)
            projected, hidden_fields = forward_target(conditions[row], target, len(draw.survivors))
            placements.append(placed)
            targets.append(target)
            forward.append(projected if hidden_fields else None)
            forward_hidden.append(hidden_fields)
            positive_fields.append(fields_scored)
            empties.append(empty_slots)
            # A checked absence over no slot is a certain event (`ContentTarget::variables`).
            variables.append(fields_scored + empty_slots + int(bool(absent[row]) and scoring[row] > 0))
    scored = [count > 0 for count in variables]
    weights = [forward_extra_weight(level, draw.own) for level, draw in zip(levels, draws, strict=True)]
    zero = count * 0
    if any(scoring):
        with profile("circuit_likelihood"):
            event = event_loss(frame.circuit, targets, conditions, forward, scored)
        with profile("role_arguments"):
            role = role_pointer_loss(frame, facts, placements)
        content, hidden = event.content, event.forward_hidden
    else:
        event, content, hidden, role = None, zero, zero, zero
        scored = [False] * len(selected)
    with profile("linker"):
        linker = linker_loss(model, encoded, selected, offsets)
    with profile("keep_replay"):
        keep = replay_keep_loss(model.keep, trajectories)
        revision, retry_sum, retry_count = revision_loss(model.revision, process.revision_records, len(selected))
        keep["revision"] = revision.sum()
        keep["revision_sum"], keep["revision_labelled"] = retry_sum, retry_count
    terms = LossTerms(content, hidden, hidden * hidden.new_tensor(weights), count, linker, role)
    # Each document's auxiliary label mean has the same weight as its denoising terms.
    # A document with many policy labels no longer outweighs one with few.
    loss = (terms.total(logical_documents)
            + (keep["keep"] + keep["revision"] + decision_losses["level_clock"].sum()
               + decision_losses["trajectory_stop"].sum()) / logical_documents)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite objective: {terms.report()}")
    partial = [row for row in rows if not selected[row].fully_labelled]
    metrics = {
        "documents": len(selected), "logical_documents": logical_documents, "order": order,
        "tokens": [document.token_count for document in selected],
        "own": [draw.own for draw in draws], "soft": [draw.soft for draw in draws], "levels": levels,
        "exposure_calls": list(process.calls), "pre_opening_slots": before, "openings": openings, "slots": scoring,
        "fully_labelled": [document.fully_labelled for document in selected],
        "labelled_facts": [len(gold) for gold in facts],
        "placed_facts": [sum(fact is not None for fact in placed) for placed in placements],
        "partial_labelled_facts": sum(len(facts[row]) for row in partial),
        "partial_placed_facts": sum(sum(fact is not None for fact in placements[row]) for row in partial),
        "partial_facts_beyond_capacity": sum(max(len(facts[row]) - max_slots, 0) for row in partial),
        "target_variables": variables, "target_fields": positive_fields, "empty_targets": empties,
        "absent_sets": [len(sets) for sets in absent], "count_targets": count_targets,
        "missing_beyond_capacity": beyond_capacity, "forward_weights": weights, "loss_terms": terms.report(),
        "forward_hidden_fields": sum(forward_hidden),
        # Without supplied values every placed fact has a subject and an object pointer target.
        "role_targets": 2 * sum(fact is not None for placed in placements for fact in placed),
        "keep_loss_sum": float((keep["keep_fields"] + keep["keep_sets"]).detach()),
        "revision_loss_sum": float(retry_sum.detach()), "revision_labelled": retry_count,
        "keep_labelled": keep["keep_labelled"],
        "level_clock_loss": float(decision_losses["level_clock"].sum().detach()) / logical_documents,
        "trajectory_stop_loss": float(decision_losses["trajectory_stop"].sum().detach()) / logical_documents,
        "clock_labelled": decision_losses["clock_labelled"], "stop_labelled": decision_losses["stop_labelled"],
        "stop_right_added": sum(len(label.added) for label in stop_labels if label is not None),
        "stop_right_lost": sum(len(label.lost) for label in stop_labels if label is not None),
        "stop_false_added": sum(len(label.false_added) for label in stop_labels if label is not None),
        "stop_false_removed": sum(len(label.false_removed) for label in stop_labels if label is not None),
    }
    return BatchObjective(loss, terms, keep, event, frame.circuit, scored, metrics)
