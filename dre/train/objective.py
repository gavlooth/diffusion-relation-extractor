"""The training objective of one microbatch (`rollout` of `rust/src/train/production_triplet.rs`).

Every document is one row of the head and one chain of the circuit. A document's occurrence is
either a forward row (clean fields corrupted at its drawn noise level, D4) or an own-trajectory row
(one uniformly sampled call of the detached reverse process from all-hidden, D4 and D6). Both kinds meet in
one `FieldState` that the attached prepass, the soft feedback and the attached content call read
exactly as extraction does (D6); clean identities are supervision only and never an input.

The clean event places the labelled facts in source order on the ordered chain slots; the
likelihood therefore depends on that placement and is not a sum over slot permutations
(`placed_facts`, lines 576-659 of the Rust file).
"""

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, fields, replace
from functools import cached_property
from random import Random
from time import perf_counter

import torch
from torch.nn import functional

from dre.circuit.evidence import Point
from dre.data.packing import shape_bucket
from dre.extract.ontology import Ontology
from dre.extract.reverse import ReverseProcess, random_key
from dre.extract.run import _limits, source_projector
from dre.head.count import CountContext, CountRecord, DocumentCountKey, count_target
from dre.head.coverage import compatibility, maximum_matching
from dre.head.linker import LinkBatch, LinkMention
from dre.head.revision import RevisionRecord, revision_loss, revision_targets
from dre.head.relation import schema_label_indices
from dre.head.state import FieldState, SlotLayout, SoftMask, SourceSupport
from dre.layout import BatchLayout
from dre.model import ModelCall
from dre.train.corruption import draw_corruption, forward_extra_weight, own_probability
from dre.train.keep import label_call, replay_keep_loss
from dre.train.labels_clock import (ActionProbe, action_label, clock_label, clock_loss, finish_suffix,
                                    ordinary_call, run_call)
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
    detached = plain(encoded)
    return replace(detached, banks=plain(encoded.banks), span_prior=plain(encoded.span_prior),
                   revealed_endpoints=encoded.revealed_endpoints.select_rows(
                       encoded.source_values, encoded.offset_features,
                       detached.source_values, detached.offset_features, detached.support.endpoint_aliases))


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


def _resize_state(old, width):
    rows = old.values.shape[0]
    kept = min(old.values.shape[1], width)
    values = old.values.new_full((rows, width, 5), -1)
    supplied = torch.zeros_like(values, dtype=torch.bool)
    values[:, :kept], supplied[:, :kept] = old.values[:, :kept], old.supplied[:, :kept]
    soft = None
    if old.soft is not None:
        parts = {}
        for item in fields(old.soft):
            value = getattr(old.soft, item.name)
            grown = value.new_full((rows, width, *value.shape[2:]), SoftMask.fill(item.name))
            grown[:, :kept] = value[:, :kept]
            parts[item.name] = grown
        soft = SoftMask(**parts)
    return FieldState(values, supplied, soft)


def _resized(process, counts):
    """The process state on slot axes of `counts` slots per row; new slots are hidden."""
    process.state = _resize_state(process.state, max(counts, default=0))
    process.counts = list(counts)
    process.slots = SlotLayout.from_counts(counts, process.encoded.layout)
    process.legal = process._legal()


_ROLLOUT_ROW_LISTS = (
    "keys", "seeds", "allowed_relations", "token_offsets", "boundaries", "generators", "contexts",
    "levels", "calls", "done", "previous_actions", "exits", "capacity_reached", "counts", "count_history",
)
_ROLLOUT_SLOT_TENSORS = ("keep_memory", "keep_feedback", "revision_probabilities", "keep_fresh",
                         "keep_decisions", "retry_values", "retry_fields", "retry_accepted")


def _rollout_source(source, rows, index, boundaries):
    """Keep the original head's token canvas, but compact the circuit's NONE column."""
    layout = BatchLayout.packed([source.layout.documents_per_row[row] for row in rows], source.layout.tokens, index.device)
    start, size = rows[0], len(rows)

    def take(value):
        return value.narrow(0, start, size) if rows[-1] == start + size - 1 else value.index_select(0, index)
    support = source.support.select_documents(take, layout)
    banks = replace(source.banks, early=tuple(map(take, source.banks.early)), final=tuple(map(take, source.banks.final)))
    prior = replace(source.span_prior, band=take(source.span_prior.band),
                    token_priors=list(map(take, source.span_prior.token_priors)))
    alias = take(source.boundary_alias)
    alias_host = [source.boundary_alias_host[row] for row in rows]
    points = [source.boundary_points[row] for row in rows]
    width = max(length for (length,) in layout.documents_per_row) + 1
    if width != alias.shape[1]:
        alias = torch.cat((alias[:, :width - 1], alias[:, -1:]), dim=1)
        alias_host = [own[:width - 1] + own[-1:] for own in alias_host]
        # The new NONE position is still past every live source's real tokens.
        # The unpacked source has zeros there, so held NONE still pools to zero.
        points = [own | {len(bounds): (Point(width - 1, 0),)}
                  for own, bounds in zip(points, boundaries, strict=True)]
    values = take(source.source_values)
    return replace(source, h_early=take(source.h_early), h_final=take(source.h_final), layout=layout, support=support,
                   banks=banks, source_values=values, span_prior=prior,
                   byte_outside=take(source.byte_outside), start_byte_outside=take(source.start_byte_outside),
                   count_pool=take(source.count_pool),
                   boundary_alias=alias, boundary_alias_host=alias_host, boundary_points=points,
                   revealed_endpoints=source.revealed_endpoints.select_rows(
                       source.source_values, source.offset_features,
                       values, source.offset_features, support.endpoint_aliases))


def _rollout_rows(process, rows, index):
    """Continue just these rows, moving their existing generators and history with them."""
    result = copy(process)
    for name in _ROLLOUT_ROW_LISTS:
        original = getattr(process, name)
        setattr(result, name, [original[row] for row in rows])
    result.rows = len(rows)
    result.encoded = _rollout_source(process.encoded, rows, index, result.boundaries)
    width = max(result.counts)
    canonical = max(map(len, result.boundaries)) + 2
    take = lambda value: value[:, :width].index_select(0, index)
    old = process.state
    soft = None
    if old.soft is not None:
        soft = SoftMask(**{item.name: take(getattr(old.soft, item.name)[..., :canonical]
                                          if item.name == "evidence_canonical" else getattr(old.soft, item.name))
                           for item in fields(old.soft)})
    result.state = FieldState(take(old.values), take(old.supplied), soft)
    result.slots = SlotLayout.from_counts(result.counts, result.encoded.layout)
    result.legal = result._legal()
    for name in _ROLLOUT_SLOT_TENSORS:
        setattr(result, name, take(getattr(process, name)))
    result.document_memory = process.document_memory.index_select(0, index)
    result.stop_memory = process.stop_memory.index_select(0, index)
    result.previous_progress = process.previous_progress.index_select(0, index)
    if process.stop_history is not None:
        result.stop_history = [process.stop_history[row] for row in rows]
    return result


class _OpeningFrame:
    """The already computed prepass, viewed only by rows that will take the call."""

    def __init__(self, frame, process, rows, index):
        self._frame, self._index = frame, index
        self.encoded, self.state, self.slots = process.encoded, process.state, process.slots
        self.documents = [replace(frame.documents[old], row=new) for new, old in enumerate(rows)]
        self._width = self.state.values.shape[1]
        self._canonical = max(map(len, process.boundaries)) + 2

    def _take(self, value):
        return value.index_select(0, self._index)

    @property
    def hidden(self):
        return self._take(self._frame.hidden[:, :self._width])

    evidence = ModelCall.evidence
    observations = ModelCall.observations

    field_laws = ModelCall.field_laws
    soft_mask = ModelCall.soft_mask

    @cached_property
    def circuit(self):
        """Gather only the live rows when feedback or revision needs the prepass circuit."""
        old = self._frame.circuit
        slots = self._width
        width = self.encoded.boundary_alias.shape[1]

        def compact(value, dim):
            if value.shape[dim] == width:
                return value
            return torch.cat((value.narrow(dim, 0, width - 1), value.narrow(dim, value.shape[dim] - 1, 1)), dim)

        def potentials(values):
            return [self._take(values[0][:, :slots])] + [compact(self._take(x[:, :slots]), 2) for x in values[1:]]

        return replace(old, counts=[len(doc.slots) for doc in self.documents], potentials=potentials(old.potentials),
                       tables=[old.tables[0]] + [compact(self._take(x), 1) for x in old.tables[1:]],
                       gates=self._take(old.gates[:, :slots]), initial_gates=self._take(old.initial_gates),
                       byte_query=old.byte_query[:, :, :slots].index_select(1, self._index),
                       byte_source=compact(self._take(old.byte_source), 1),
                       byte_outside=compact(self._take(old.byte_outside), 1),
                       soft=None if old.soft is None else potentials(old.soft),
                       canonical=None if old.canonical is None else
                       old.canonical[:, :, :slots, :self._canonical].index_select(1, self._index),
                       canonical_alias=self.encoded.boundary_alias,
                       canonical_alias_host=self.encoded.boundary_alias_host,
                       end_band=None if old.end_band is None else compact(self._take(old.end_band), 1),
                       end_prior=None if old.end_prior is None else compact(self._take(old.end_prior), 2),
                       end_feedback_key=None if old.end_feedback_key is None else
                       self._take(old.end_feedback_key[:, :slots]))


@dataclass
class _OpeningCall:
    """The inputs to opening and refinement; count supervision was saved at the prepass."""
    frame: _OpeningFrame
    births: list
    decisions: list
    document_memory: torch.Tensor
    stop_memory: torch.Tensor
    decision_scalars: torch.Tensor
    next_levels: torch.Tensor
    stop_inputs: tuple
    prepass: object = None


def _compact(process, rows):
    index = torch.tensor(rows, device=process.state.values.device)
    return _rollout_rows(process, rows, index), index


def _opening_call(process, prepared, rows, index):
    return _OpeningCall(_OpeningFrame(prepared.frame, process, rows, index),
                        [prepared.births[row] for row in rows], [prepared.decisions[row] for row in rows],
                        prepared.document_memory.index_select(0, index),
                        prepared.stop_memory.index_select(0, index),
                        prepared.decision_scalars.index_select(0, index),
                        prepared.next_levels.index_select(0, index),
                        tuple(value.index_select(0, index) for value in prepared.stop_inputs)
                        if process.stop_history is not None else ())


def _copy_probe_row(process, row):
    """Keep a pre-call state and independent mutable histories and draw stream."""
    own, _ = _compact(process, [row])
    own.contexts = [copy(own.contexts[0])]
    own.generators = [own.generators[0].clone_state()]
    own.count_history = [list(own.count_history[0])]
    own.stop_history = [list(own.stop_history[0])]
    own.previous_actions = [list(own.previous_actions[0])]
    return own


def _clock_targets(process, prepared, facts, draws, documents):
    rows = [row for row, (document, gold, call) in enumerate(zip(documents, facts, process.calls, strict=True))
            if document.fully_labelled and gold and call + 2 <= process.max_calls]
    labels = [None] * process.rows
    if rows:
        own, index = _compact(process, rows)
        own.contexts = [copy(context) for context in own.contexts]
        own.generators = [generator.clone_state() for generator in own.generators]
        opening = ordinary_call(own, _opening_call(own, prepared, rows, index))
        run_call(own, opening)
        held, supplied = own.state.values.tolist(), own.state.supplied.tolist()
        for i, row in enumerate(rows):
            count = own.counts[i]
            labels[row] = clock_label(held=held[i][:count], supplied=supplied[i][:count], facts=facts[row],
                                      lifetimes=draws[row].lifetimes, level=process.levels[row], fully_labelled=True)
    return labels


def _score_probe(process, probe, document):
    """Run each independent sibling once; both arms see the same completions."""
    row, model = probe.owner, process.model
    index = torch.tensor([row], device=process.state.values.device)
    encoded = _rollout_source(process.encoded, [row], index, [process.boundaries[row]])
    began = perf_counter()
    siblings = []
    for i in range(1, model.config['guidance']['readout_trajectories']):
        seed = random_key(process.seeds[row], 'action sibling', i)
        sibling = ReverseProcess(model, encoded, [process.keys[row]], [seed], [process.allowed_relations[row]],
                                 process.max_slots, process.max_calls, [process.token_offsets[row]],
                                 [process.boundaries[row]])
        siblings.append(finish_suffix(sibling, sibling.prepare_call()))
    ontology = Ontology(model.config)
    projector = source_projector(model, ontology, _limits(model.config), 'proposed_entities')
    project = projector(document.record, document.tokens, encoded.h_final, process.boundaries[row])
    label = action_label(document, ontology, project, probe.finish_now, probe.continue_at_mode, siblings,
                         probe.continue_again)
    return label, perf_counter() - began


def _save_rollout_rows(full, process, owners, selected):
    """Save candidate states on the attached call's original row and padding axes."""
    rows = [owners[row] for row in selected]
    device = process.state.values.device
    source = None if len(selected) == process.rows else torch.tensor(selected, device=device)
    target = torch.tensor(rows, device=device)
    counts = full.counts
    for row, owner in zip(selected, rows, strict=True):
        counts[owner] = process.counts[row]
        for name in ("levels", "calls", "previous_actions", "capacity_reached"):
            getattr(full, name)[owner] = getattr(process, name)[row]
        full.contexts[owner] = copy(process.contexts[row])
        full.generators[owner] = process.generators[row].clone_state()
    slots = max(counts)
    if slots != full.state.values.shape[1]:
        full.state = _resize_state(full.state, slots)

    def take(value):
        return value if source is None else value.index_select(0, source)

    def scatter(out, value):
        width = min(out.shape[1], value.shape[1])
        out[:, :width].index_copy_(0, target, take(value[:, :width]))

    scatter(full.state.values, process.state.values)
    scatter(full.state.supplied, process.state.supplied)
    if full.state.soft is not None:
        for item in fields(full.state.soft):
            getattr(full.state.soft, item.name).index_fill_(0, target, SoftMask.fill(item.name))
    if process.state.soft is not None:
        boundary_width = max(map(len, full.boundaries)) + 2
        if full.state.soft is None:
            parts = {}
            for item in fields(process.state.soft):
                tensor = getattr(process.state.soft, item.name)
                tail = (*tensor.shape[2:-1], boundary_width) if item.name == "evidence_canonical" else tensor.shape[2:]
                parts[item.name] = tensor.new_full((*full.state.values.shape[:2], *tail), SoftMask.fill(item.name))
            full.state.soft = SoftMask(**parts)
        for item in fields(full.state.soft):
            dst, src = getattr(full.state.soft, item.name), getattr(process.state.soft, item.name)
            if item.name == "evidence_canonical":
                dst = dst[..., :src.shape[-1]]
            scatter(dst, src)
    full._grow_decision_memory(full.state.values.shape[1])
    for name in _ROLLOUT_SLOT_TENSORS:
        scatter(getattr(full, name), getattr(process, name))
    full.document_memory.index_copy_(0, target, take(process.document_memory))
    full.stop_memory.index_copy_(0, target, take(process.stop_memory))
    full.previous_progress.index_copy_(0, target, take(process.previous_progress))


def _own_call_candidates(key, cap):
    """Nested uniform choices, from the cap down to the initial state (call index zero)."""
    rng = Random(random_key(key, "own exposure"))
    candidates = []
    while (cap := rng.randrange(cap)):
        candidates.append(cap)
    return candidates

# H182 divides the inherited 6.37 s/update allowance by the mean complete own
# rows (101 in 37 logical updates) and the slower focused GPU-host timing.
# This estimates the calibration average. See docs/references/level_clock_and_stop.md.
_ACTION_PROBES_PER_COMPLETE_OWN_ROW = 6.37 / ((101 / 37) * 14.678727341990452)


def training_call_limit(options):
    # Operational budget including completion. Update 13187 reached 121 calls
    # and cost 151 s. Reserve about ten seconds for extra calls at ~0.9 s each.
    return options.get("max_training_calls", min(10, options["max_calls"]))


def training_call_floor(options):
    """Calls an own training trajectory takes at least, its last call included. Before then the
    rollout continues past a stop so that refinement trains on later calls' states; the owner set
    7 to 15 on 2026-12-13 ("the network should train between 7 and 15"). Without the option there
    is no floor."""
    return options.get("min_training_calls", 1)


def _select_action_probe(documents, order, draws, options, step, seed):
    """Make one split-independent choice for the logical update, before any rollout."""
    cap = training_call_limit(options)
    # The first call opens the inventory. The last allowed call must complete it.
    if cap < 3:
        return None
    complete = [index for index, document in enumerate(documents) if document.fully_labelled]
    if not complete:
        return None
    lottery = Random(random_key(seed, "action document", step))
    if lottery.random() >= len(complete) * _ACTION_PROBES_PER_COMPLETE_OWN_ROW:
        return None
    selected = lottery.choice(complete)
    if selected not in order:
        return None
    row = order.index(selected)
    draw = draws[row]
    if not draw.own:
        return None
    return ActionProbe(row, Random(random_key(draw.key, "action call")))


def own_rollout(full, draws, documents, facts, probe=None, min_calls=1):
    """Save the prepass state at a call sampled uniformly through the natural stop or cap.

    A trajectory takes at least `min_calls` calls: before then a stop chosen by the stop readout
    or the quiet-call rule is replaced by an ordinary call with the count law's openings. The
    first stop decision is still recorded as the readout chose it.

    Draw an index below the cap. If the trajectory stops before that index, the next
    uniform choice uses only smaller indices. The largest choice the trajectory actually
    reaches is therefore uniform over its calls. Walk the candidates in ascending order,
    saving only the latest; after the largest choice there is no need to run farther.
    Only the probe's row walks to its natural stop or cap when exposure ends earlier.
    """
    rows = range(full.rows)
    candidates = [_own_call_candidates(draw.key, full.max_calls) if draw.own else [] for draw in draws]
    trajectories = [[] for _ in rows]
    revision_records = [[] for _ in rows]
    keep_lengths, revision_lengths, rollout_calls = ([0] * full.rows for _ in range(3))
    first_stops = [None] * full.rows
    owners = [row for row in rows if candidates[row] or probe is not None and row == probe.owner]
    if not owners:
        return trajectories, revision_records, rollout_calls, first_stops

    process, _ = _compact(full, owners)
    # The attached initial state must keep its own context and untouched draw stream.
    process.contexts = [copy(context) for context in process.contexts]
    process.generators = [generator.clone_state() for generator in process.generators]
    if probe is not None:
        process.stop_history = [[] if owner == probe.owner else None for owner in owners]
    while True:
        selected, active = [], []
        for row, owner in enumerate(owners):
            choices = candidates[owner]
            if choices and process.calls[row] == choices[-1]:
                choices.pop()
                selected.append(row)
                keep_lengths[owner] = len(trajectories[owner])
                revision_lengths[owner] = len(revision_records[owner])
            if choices or probe is not None and owner == probe.owner:
                active.append(row)
        if selected:
            _save_rollout_rows(full, process, owners, selected)
        if not active:
            break
        if len(active) != process.rows:
            process, _ = _compact(process, active)
            owners = [owners[row] for row in active]

        prepared = process.prepare_call()
        for row, owner in enumerate(owners):
            # A sampled training prefix can end before the first legal stop decision.
            if process.calls[row] == 1 and process.counts[row] and process.calls[row] + 1 < process.max_calls:
                first_stops[owner] = prepared.births[row].last
        early = [row for row, birth in enumerate(prepared.births) if birth.last and process.calls[row] + 1 < min_calls]
        if early:
            prepared = ordinary_call(process, prepared, early)
        if probe is not None and probe.owner in owners:
            row = owners.index(probe.owner)
            if probe.select(process, row):
                probe.selected = _copy_probe_row(process, row)
            if prepared.births[row].last and probe.selected is not None:
                # The trajectory already followed the mode up to this terminal call.
                probe.complete(probe.selected, _copy_probe_row(process, row), prepared.births[row], _copy_probe_row)
                probe.selected = None
        continuing = [row for row, birth in enumerate(prepared.births) if not birth.last]
        if len(continuing) != process.rows:
            # The search may have continued past this row's selected prefix.
            for row, birth in enumerate(prepared.births):
                if birth.last:
                    owner = owners[row]
                    del full.count_history[owner][full.calls[owner]:]
                    del trajectories[owner][keep_lengths[owner]:]
                    del revision_records[owner][revision_lengths[owner]:]
        if not continuing:
            break
        held = process.state.values.tolist() if any(documents[owners[row]].fully_labelled for row in continuing) else None
        for row in continuing:
            owner = owners[row]
            inputs = prepared.count_inputs[row]
            target = None
            if documents[owner].fully_labelled:
                own = [[None if value < 0 else value for value in slot]
                       for slot in held[row][:process.counts[row]]]
                missing = len(facts[owner]) - covered_facts(own, facts[owner], process.model.no_relation)
                target = count_target(missing, True, inputs.support())
            process.count_history[row].append(CountRecord.capture(inputs, target))
            rollout_calls[owner] += 1
        if len(continuing) != process.rows:
            process, index = _compact(process, continuing)
            owners = [owners[row] for row in continuing]
            prepared = _opening_call(process, prepared, continuing, index)
        process.apply_openings(prepared)
        with torch.no_grad():
            content = process.content_frame()
        _record_revision(process.revision_examples, documents, facts, revision_records, process.model.no_relation,
                         owners)
        results = process.refine(content, prepared)
        _record_keep(results, documents, facts, trajectories, owners)
        del prepared, content, results

    full.slots = SlotLayout.from_counts(full.counts, full.encoded.layout)
    full.legal = full._legal()
    return trajectories, revision_records, rollout_calls, first_stops


def _record_keep(results, documents, facts, trajectories, owners):
    examples = next((result.keep for result in results if result is not None and result.keep is not None), None)
    if examples is None:
        return
    device = examples.inputs.device
    for row, (owner, result) in enumerate(zip(owners, results, strict=True)):
        if result is None or not documents[owner].fully_labelled:
            continue
        at = [index for index, (owner, _) in enumerate(examples.slots) if owner == row]
        if not at:
            continue
        index = torch.tensor(at, device=device)
        # The state the call drew from, every slot of the row.
        held = [[None if value < 0 else value for value in slot]
                for slot in result.frame.state.values[row, :len(result.drawn)].tolist()]
        trajectories[owner].append(label_call(
            slots=[examples.slots[i][1] for i in at], inputs=examples.inputs[index],
            held=held, drawn=[examples.drawn[i] for i in at], offered=[examples.offered[i] for i in at],
            scores=[examples.scores[i] for i in at], prefixes=examples.prefixes[index], checked=examples.checked[index],
            facts=[fact.canonical for fact in facts[owner]], no_relation=result.frame.circuit.no_relation))


def _record_revision(examples, documents, facts, records, no_relation, owners):
    if examples is None:
        return
    indices, targets, rows, counts, leave = [], [], [], [], []
    current = None
    for index, (row, slot) in enumerate(examples.slots):
        owner = owners[row]
        if not documents[owner].fully_labelled:
            continue
        if row != current:
            current = row
            gold = [fact.canonical for fact in facts[owner]]
            target = revision_targets(examples.held[row], examples.supplied[row], gold, no_relation)
            rows.append(owner)
            counts.append(0)
            leave.append(not any(any(right) for right in target))
        counts[-1] += 1
        indices.append(index)
        targets.append(target[slot])
    if indices:
        index = torch.tensor(indices, device=examples.inputs.device)
        inputs, masks = examples.inputs[index], examples.masks[index]
        right = torch.tensor(targets, dtype=torch.bool, device=index.device)
        row_ids = torch.tensor(rows, device=index.device)
        can_leave = torch.tensor(leave, dtype=torch.bool, device=index.device)
        start = 0
        for group, (owner, count) in enumerate(zip(rows, counts, strict=True)):
            end = start + count
            records[owner].append(RevisionRecord(inputs[start:end], masks[start:end], right[start:end],
                                                 row_ids[group:group + 1], (count,), can_leave[group:group + 1]))
            start = end


def covered_facts(held, facts, no_relation):
    """Count distinct labelled facts assignable to the held slots before opening."""
    edges = compatibility(held, [fact.canonical for fact in facts], no_relation)
    return maximum_matching(edges, len(facts))[1]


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
        if self.event is None:
            return None
        return flow_update(self.event, self.call, self.scored, self.metrics["target_variables"],
                           self.metrics["logical_documents"])


def batch_objective(model, documents, physical, relations, options, *, step, seed, pad_id,
                    negatives=None, profile=None, logical_documents=None):
    """The loss of the documents `physical` places, scaled by the whole logical batch."""
    logical_documents = len(documents) if logical_documents is None else logical_documents
    profile = (lambda name: nullcontext()) if profile is None else profile
    max_slots = options["max_slots"]
    max_calls = training_call_limit(options)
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
    probe = _select_action_probe(documents, order, draws, options, step, seed)
    keys = [DocumentCountKey.from_document(document.record["source"], document.record["language"],
                                           len(document.record["text"].encode("utf-8"))) for document in selected]
    allowed = [schema_label_indices(model.config, document.record["source"]) for document in selected]
    process = ReverseProcess(model, detached_source(encoded), keys, [draw.key & ((1 << 63) - 1) for draw in draws],
                             allowed, max_slots, max_calls, offsets, boundaries)
    with profile("own_trajectory"), torch.no_grad():
        trajectories, revision_records, rollout_calls, first_stops = own_rollout(
            process, draws, selected, facts, probe, training_call_floor(options))
    action_metrics, action_error = None, encoded.h_final.new_zeros(())
    if probe is not None and probe.eligible_calls:
        with profile("action_readout"), torch.no_grad():
            advantage, readout_seconds = _score_probe(process, probe, selected[probe.owner])
        action_error = probe.loss(model, advantage)
        action_metrics = probe.report(advantage) | {"pool_seconds": readout_seconds, "row": probe.owner}

    # One state for both kinds of row: an own row's saved state, a forward row's corrupted clean fields.
    process.encoded = encoded
    before = [process.counts[row] if draw.own else len(draw.survivors) for row, draw in enumerate(draws)]
    _resized(process, before)
    forward_rows = [row for row, draw in enumerate(draws) if not draw.own]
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
    with profile("denoiser_prepass"), nullcontext() if counted else torch.no_grad():
        process.document_memory, historical_count, historical_labels = model.count.replay(process.count_history)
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
    with profile("clock_labels"), torch.no_grad():
        clock_labels = _clock_targets(process, pre, facts, draws, selected)
    clock_error = clock_loss(pre.next_levels, levels, clock_labels).sum()
    with profile("soft_feedback"), torch.no_grad():
        process.apply_openings(pre, soft_feedback=[draw.soft for draw in draws], retry_rows=[draw.own for draw in draws])
        forced_completions = sum(birth.cap_terminal for birth in pre.births)
        del pre
        _record_revision(process.revision_examples, selected, facts, revision_records, model.no_relation, rows)
    opened = process.counts
    openings = [after - start for after, start in zip(opened, before, strict=True)]
    # H173 and H181: give each labelled fact a slot within capacity in the attached scoring frame.
    facts_within_capacity = [min(len(gold), max_slots) for gold in facts]
    scoring = [max(slots, count) for slots, count in zip(opened, facts_within_capacity, strict=True)]
    _resized(process, scoring)

    with profile("denoiser_content"):
        frame = process.content_frame()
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
    with profile("circuit_likelihood"):
        event = event_loss(frame.circuit, targets, conditions, forward, scored)
    zero = count.new_zeros(len(selected))
    content, hidden = (zero, zero) if event is None else (event.content, event.forward_hidden)
    role, role_targets = zero, 0
    if any(scoring):
        with profile("role_arguments"):
            role, role_targets = role_pointer_loss(
                frame, targets, conditions, placements, None if event is None else event.conditioned)
    with profile("linker"):
        linker = linker_loss(model, encoded, selected, offsets)
    with profile("keep_replay"):
        keep = replay_keep_loss(model.keep, trajectories)
        revision, retry_sum, retry_count = revision_loss(
            model.revision, [record for path in revision_records for record in path], len(selected))
        keep["revision"] = revision.sum()
        keep["revision_sum"], keep["revision_labelled"] = retry_sum, retry_count
    terms = LossTerms(content, hidden, hidden * hidden.new_tensor(weights), count, linker, role)
    # Each document's auxiliary label mean has the same weight as its denoising terms.
    # A document with many policy labels no longer outweighs one with few.
    loss = (terms.total(logical_documents)
            + (keep["keep"] + keep["revision"] + clock_error + action_error) / logical_documents)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite objective: {terms.report()}")
    partial = [row for row in rows if not selected[row].fully_labelled]
    placed_counts = [sum(fact is not None for fact in placed) for placed in placements]
    facts_beyond_capacity = [len(gold) - count for gold, count in zip(facts, facts_within_capacity, strict=True)]
    metrics = {
        "documents": len(selected), "logical_documents": logical_documents, "order": order,
        "tokens": [document.token_count for document in selected],
        "own": [draw.own for draw in draws], "soft": [draw.soft for draw in draws], "levels": levels,
        "exposure_calls": list(process.calls), "rollout_calls": rollout_calls,
        "forced_completions": forced_completions,
        "first_stop_decisions": sum(stop is not None for stop in first_stops),
        "first_stops": first_stops.count(True),
        "pre_opening_slots": before, "openings": openings, "post_opening_slots": opened, "slots": scoring,
        "scoring_slots_added": [slots - count for slots, count in zip(scoring, opened, strict=True)],
        "fully_labelled": [document.fully_labelled for document in selected],
        "labelled_facts": [len(gold) for gold in facts],
        "placed_facts": placed_counts,
        "facts_beyond_slot_capacity": facts_beyond_capacity,
        "unplaced_facts_within_capacity": [count - placed for count, placed in zip(
            facts_within_capacity, placed_counts, strict=True)],
        "partial_labelled_facts": sum(len(facts[row]) for row in partial),
        "partial_placed_facts": sum(placed_counts[row] for row in partial),
        "partial_facts_beyond_capacity": sum(facts_beyond_capacity[row] for row in partial),
        "target_variables": variables, "target_fields": positive_fields, "empty_targets": empties,
        "absent_sets": [len(sets) for sets in absent], "count_targets": count_targets,
        "missing_beyond_capacity": beyond_capacity, "forward_weights": weights, "loss_terms": terms.report(),
        "forward_hidden_fields": sum(forward_hidden),
        "role_targets": role_targets,
        "keep_loss_sum": float((keep["keep_units"] + keep["keep_sets"]).detach()),
        "revision_loss_sum": float(retry_sum.detach()), "revision_labelled": retry_count,
        "keep_labelled": keep["keep_labelled"],
        "level_clock_loss": float(clock_error.detach()) / logical_documents,
        "action_loss": float(action_error.detach()) / logical_documents,
        "clock_labelled": sum(label is not None for label in clock_labels),
        "action_eligible_documents": sum(draw.own and doc.fully_labelled for draw, doc in zip(draws, selected)),
        "selected_action_call": None if action_metrics is None else action_metrics["call"],
        "action_labelled": int(action_metrics is not None), "action_probe": action_metrics,
    }
    return BatchObjective(loss, terms, keep, event, frame.circuit, scored, metrics)
