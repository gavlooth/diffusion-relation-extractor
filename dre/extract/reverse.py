"""The trained two-pass reverse call, shared by extraction and own-state training.

One learned choice per document can revise held predictions. The circuit
draws replacements and compares their probabilities. Hidden ends read the
previous circuit law at a held or sampled start through S1 soft masks (D2, D3, D5).
"""

from dataclasses import dataclass, fields
import hashlib
import math
from weakref import ref

import torch

from dre.circuit.draws import per_document
from dre.circuit.evidence import field_conjunction
from dre.circuit.queries import ProposalSource, SlotQuery, condition_pass, proposal_log_probabilities, slot_queries
from dre.head.actions import choose_opening_actions
from dre.head.count import CountContext
from dre.head.keep import (KEEP_UNITS, SourceSpans, keep_inputs, keep_label_scores,
                           keep_slot_scalars, law_summaries)
from dre.head.revision import chosen_scopes, revision_inputs
from dre.head.rules import OpeningDecision, conditional_log_probability, retry_held_values, sample_listed, slot_birth_plan
from dre.head.state import FieldState, SlotLayout, SoftMask
from dre.head.trajectory import decision_scalars, refinement_progress


def random_key(seed, *parts):
    """Stable keys independent of batch position and Python's randomized hash."""
    digest = hashlib.sha256(str(seed).encode())
    for part in parts:
        data = str(part).encode('utf-8')
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)
    return int.from_bytes(digest.digest()[:8], 'little') & ((1 << 63) - 1)


@dataclass
class PreparedCall:
    frame: object
    count_inputs: list
    measures: list
    count_log_probabilities: torch.Tensor
    prepass: object
    births: list
    #: The selected opening count, or the inventory mode for an immediate finish.
    decisions: list
    document_memory: torch.Tensor
    decision_scalars: torch.Tensor
    next_levels: torch.Tensor
    count_law: torch.Tensor
    stop_memory: torch.Tensor
    stop_inputs: tuple


@dataclass
class KeepExamples:
    inputs: torch.Tensor
    slots: list[tuple[int, int]]
    drawn: list[list[int]]
    offered: list[int]  # relation and role-pair unit masks, in slot order
    scores: list[list[float]]  # detached keep loss savings for the unit masks
    prefixes: torch.Tensor
    checked: torch.Tensor


@dataclass
class StepResult:
    call: int
    level: float
    drawn: list[list[int]]
    scores: list[float]
    frame: object
    condition: list
    births: object
    keep: KeepExamples | None
    committed: int
    accepted_revisions: int
    decision: object
    row: int


class ReverseProcess:
    """One independent document/trajectory per row, with its own generator and stop."""

    def __init__(self, model, encoded, keys, seeds, allowed_relations, max_slots, max_calls,
                 token_offsets, boundaries, supplied_mentions=None, *, retry_observer=None):
        if any(len(row) != 1 for row in encoded.layout.documents_per_row):
            raise ValueError('reverse rows hold one document each')
        if max_slots <= 0 or max_calls <= 0:
            raise ValueError('extraction needs positive operational limits')
        self.model, self.encoded = model, encoded
        self.keys, self.seeds = keys, seeds
        self.allowed_relations = allowed_relations
        self.max_slots, self.max_calls = max_slots, max_calls
        self.token_offsets, self.boundaries = token_offsets, boundaries
        self.supplied_mentions = supplied_mentions
        self.retry_observer = retry_observer
        self.rows = encoded.layout.batch
        self.generators = [torch.Generator().manual_seed(seed) for seed in seeds]
        self.contexts = [CountContext() for _ in seeds]
        self.levels, self.calls = [1.] * self.rows, [0] * self.rows
        self.done = [False] * self.rows
        self.previous_actions = [[0, 0, 0] for _ in seeds]
        self.exits = [None] * self.rows
        # A row that began a call with no slot left ends for capacity, whichever rule then stops it.
        self.capacity_reached = [False] * self.rows
        self.counts = [0] * self.rows
        self.slots = SlotLayout.from_counts(self.counts, encoded.layout)
        self.state = FieldState(torch.full((self.rows, 0, 5), -1, dtype=torch.long, device=model.device),
                                torch.zeros(self.rows, 0, 5, dtype=torch.bool, device=model.device))
        self.legal = self._legal()
        self.keep_memory = encoded.h_final.new_zeros(self.rows, 0, model.keep.width)
        # Last offered field laws (17 statistics) and three keep probabilities.
        self.keep_feedback = encoded.h_final.new_zeros(self.rows, 0, 20)
        self.revision_probabilities = encoded.h_final.new_zeros(self.rows, 0, 4)
        self.keep_fresh = torch.ones(self.rows, 0, dtype=torch.bool, device=model.device)
        self.keep_decisions = encoded.h_final.new_zeros(self.rows, 0, 5)
        self.retry_values = self.state.values.clone()
        self.retry_fields = self.state.supplied.clone()
        self.retry_accepted = encoded.h_final.new_zeros(self.rows, 0)
        self.revision_examples = None
        # Host trajectory memory never enters FieldState, the denoiser, or the circuit.
        self.document_memory = model.document_memory.initial(self.rows, model.device).detach().clone()
        self.count_history = [[] for _ in seeds]
        self.stop_memory = torch.zeros_like(self.document_memory)
        self.previous_progress = self.document_memory.new_zeros(self.rows, 4)
        self.stop_history = None

    def _legal(self):
        labels = self.encoded.relations.shape[0]
        legal = torch.tensor([[label in allowed for label in range(labels)] for allowed in self.allowed_relations],
                             device=self.model.device)
        return legal.unsqueeze(1).expand(-1, self.slots.slot_valid.shape[1], -1)

    def _source(self):
        # A compacted rollout or an attached pass can install new source rows.
        cached = getattr(self, '_source_cache', None)
        if cached is None or cached[0]() is not self.encoded:
            encoded = self.encoded
            cached = (ref(encoded), ProposalSource(encoded.boundary_alias_host, encoded.boundary_points),
                      SourceSpans(encoded.h_final, self.token_offsets, self.boundaries, encoded.boundary_points))
            self._source_cache = cached
        return cached[1:]

    def _evidence(self, frame):
        evidence = frame.evidence()
        if self.supplied_mentions is not None:
            for own, pairs in zip(evidence, self.supplied_mentions, strict=True):
                own.supplied_endpoint_mentions = pairs
        return evidence

    def _feedback_generators(self, site):
        return [torch.Generator(device=self.model.device).manual_seed(random_key(seed, site, call))
                for seed, call in zip(self.seeds, self.calls, strict=True)]

    def prepare_call(self):
        """Differentiable prepass and count pools; query-derived readings stay detached."""
        # Training can install a forward-corrupted state and its slot layout here.
        if self.slots.prefix_counts is None:
            self.counts = self.slots.slot_valid.sum(-1).tolist()
        if self.legal.shape[:2] != self.slots.slot_valid.shape:
            self.legal = self._legal()
        frame = self.model.denoise(self.encoded, self.state, self.slots, self.legal)
        prepass = condition_pass(frame.circuit, self._evidence(frame)) if any(self.counts) else None
        for context, level, call in zip(self.contexts, self.levels, self.calls, strict=True):
            context.at_call(level, call)
        inputs, measures = self.model.count_inputs(frame, self.keys, self.contexts, self.max_slots,
                                                    [len(x) for x in self.allowed_relations], prepass)
        logs, memory, current = self.model.count.read(inputs, self.document_memory)
        scalars, expected, law = decision_scalars(self.state, self.slots.slot_valid, self.counts, self.levels,
            self.calls, logs, self.previous_actions, self.max_slots, self.model.no_relation)
        scalars = refinement_progress(scalars.to(memory.dtype), self.previous_progress, self.calls)
        remaining_calls = torch.tensor([self.max_calls - call for call in self.calls], device=memory.device)
        existing_counts = torch.tensor(self.counts, device=memory.device)
        next_levels, clock_hidden = self.model.level_clock(memory, current, self.levels, scalars, law, remaining_calls)
        with torch.no_grad():
            valid = self.slots.slot_valid
            width = valid.shape[1]
            self._grow_decision_memory(width)
            keep_slots = self.model.keep.previous_states(self.keep_memory[:, :width], self.keep_fresh[:, :width])
            feedback = torch.cat((self.keep_feedback[:, :width], self.keep_decisions[:, :width],
                                  self.revision_probabilities[:, :width], self.retry_fields[:, :width],
                                  self.retry_accepted[:, :width, None]), -1)
            stop_inputs = (memory, current, scalars, law, clock_hidden, next_levels, keep_slots, feedback, valid)
            advantage, stop_memory = self.model.actions(*stop_inputs, self.stop_memory)
            openings, finish = choose_opening_actions(advantage, law, existing_counts,
                                                      self.max_slots)
        readouts = torch.stack((next_levels, finish, expected, openings), -1).detach().tolist()
        births, decisions = [], []
        for row, (next_level, last, mean, count) in enumerate(readouts):
            existing = self.counts[row]
            self.capacity_reached[row] |= existing == self.max_slots
            if not 0 < next_level < self.levels[row] <= 1:
                raise ValueError("diffusion levels must satisfy 0 < next_level < level <= 1")
            if not math.isfinite(mean):
                raise ValueError("count law is not normalized")
            decision = OpeningDecision(mean, int(count), next_level)
            decisions.append(decision)
            births.append(slot_birth_plan(existing_slots=existing, decision=decision, last=bool(last),
                                          at_call_cap=self.calls[row] + 1 >= self.max_calls))
        return PreparedCall(frame, inputs, measures, logs, prepass, births, decisions, memory,
                            scalars, next_levels, law, stop_memory, stop_inputs)

    def _grow_decision_memory(self, width):
        memory_width = self.keep_memory.shape[1]
        if width <= memory_width:
            return
        def grow(value, fill):
            out = value.new_full((self.rows, width, *value.shape[2:]), fill)
            out[:, :memory_width] = value
            return out
        self.keep_memory, self.keep_fresh = grow(self.keep_memory, 0), grow(self.keep_fresh, True)
        self.keep_feedback = grow(self.keep_feedback, 0)
        self.revision_probabilities = grow(self.revision_probabilities, 0)
        self.keep_decisions = grow(self.keep_decisions, 0)
        self.retry_values, self.retry_fields = grow(self.retry_values, -1), grow(self.retry_fields, False)
        self.retry_accepted = grow(self.retry_accepted, 0)

    @torch.no_grad()
    def apply_openings(self, prepared, *, soft_feedback=True, retry_rows=None):
        """Apply revisions, soft feedback and new slots to the current state."""
        frame = prepared.frame
        self._grow_decision_memory(self.slots.slot_valid.shape[1])
        advancing = torch.tensor([not done and not birth.last for done, birth in zip(self.done, prepared.births, strict=True)],
                                 device=self.model.device).unsqueeze(-1)
        self.document_memory = torch.where(advancing, prepared.document_memory.detach(), self.document_memory)
        self.stop_memory = torch.where(advancing, prepared.stop_memory, self.stop_memory)
        observations = prepared.decision_scalars[:, [7, 4, -4, -3]]
        self.previous_progress = torch.where(advancing, observations, self.previous_progress)
        if self.stop_history is not None:
            for row, birth in enumerate(prepared.births):
                if self.stop_history[row] is not None and not self.done[row] and not birth.last:
                    self.stop_history[row].append(tuple(value[row:row + 1].detach().clone() for value in
                        prepared.stop_inputs))
        next_values = self.state.values
        revisions = [0] * self.rows
        source, spans = self._source()
        examples = revision_inputs(self, frame, prepared.document_memory, spans) if any(self.counts) else None
        self.revision_examples = examples
        self.revision_probabilities.zero_()
        if examples is not None:
            logits = self.model.revision(examples.inputs, examples.masks)
            rows, slots = torch.tensor(examples.slots, device=logits.device).unbind(1)
            self.revision_probabilities[rows, slots] = logits.softmax(-1).to(self.revision_probabilities)
            scopes = chosen_scopes(logits, examples.masks, examples.slots, self.rows)
            if retry_rows is not None:
                scopes = [scope if enabled else None for scope, enabled in zip(scopes, retry_rows, strict=True)]
        else:
            scopes = [None] * self.rows
        if any(scopes):
            streams = [None if scope is None else torch.rand(per_document(count),
                generator=torch.Generator().manual_seed(random_key(seed, 'revision', call)), dtype=torch.float64).tolist()
                for scope, count, seed, call in zip(scopes, self.counts, self.seeds, self.calls, strict=True)]
            retried = retry_held_values(frame.circuit, self._evidence(frame), scopes, streams, source)
            if self.retry_observer is not None:
                self.retry_observer(retried)
            revisions = [int(result is not None and result.accepted) for result in retried]
            packed = torch.tensor([(row, result.scope.slot, result.accepted, *result.scope.fields,
                                    *result.proposed, *result.returned)
                                   for row, result in enumerate(retried) if result is not None],
                                  device=self.model.device)
            rows, slots, accepted = packed[:, :3].unbind(1)
            selected, drawn, returned = packed[:, 3:8].bool(), packed[:, 8:13], packed[:, 13:].bool()
            self.retry_values[rows, slots] = drawn
            self.retry_fields[rows, slots] = selected
            self.retry_accepted[rows, slots] = accepted.to(self.retry_accepted.dtype)
            if any(revisions):
                next_values = next_values.clone()
                next_values[rows, slots] = torch.where(selected & accepted[:, None].bool(),
                    drawn.masked_fill(~returned, -1), next_values[rows, slots])
        self.accepted_revisions = revisions
        soft = None
        feedback_rows = [not done and (soft_feedback if isinstance(soft_feedback, bool) else soft_feedback[row])
                         for row, done in enumerate(self.done)]
        if any(count and enabled for count, enabled in zip(self.counts, feedback_rows, strict=True)):
            prepass = prepared.prepass
            if prepass is None:
                prepass = condition_pass(frame.circuit, self._evidence(frame))
            enabled = torch.tensor(feedback_rows, dtype=torch.bool, device=self.model.device)
            keys = None
            if not all(feedback_rows):
                keys = torch.where(enabled[:, None, None], -2, -1).expand(-1, prepass.call.slots, 2)
            soft = frame.soft_mask(frame.field_laws(
                prepass, start_keys=keys, generator=self._feedback_generators('opening feedback')))
            if keys is not None:
                for item in fields(soft):
                    value = getattr(soft, item.name)
                    mask = enabled.reshape(-1, *([1] * (value.ndim - 1)))
                    setattr(soft, item.name, value.masked_fill(~mask, SoftMask.fill(item.name)))
        for row, (context, birth) in enumerate(zip(self.contexts, prepared.births, strict=True)):
            if not self.done[row] and not birth.last:
                context.newborn = (birth.first_newborn_id, birth.first_newborn_id + birth.newborn_count)
        old_width = self.slots.slot_valid.shape[1]
        counts = [count + (0 if self.done[row] else birth.newborn_count)
                  for row, (count, birth) in enumerate(zip(self.counts, prepared.births, strict=True))]
        width = max(counts, default=0)
        if counts != self.counts or width != old_width:
            self.slots = SlotLayout.from_counts(counts, self.encoded.layout)
            self.legal = self._legal()
            self.counts = counts
        if width != old_width:
            values = next_values.new_full((self.rows, width, 5), -1)
            supplied = torch.zeros_like(values, dtype=torch.bool)
            values[:, :old_width], supplied[:, :old_width] = next_values, self.state.supplied
            if soft is not None:
                parts = {}
                for item in fields(soft):
                    value = getattr(soft, item.name)
                    grown = value.new_full((self.rows, width, *value.shape[2:]), SoftMask.fill(item.name))
                    grown[:, :old_width] = value
                    parts[item.name] = grown
                soft = SoftMask(**parts)
            next_values, fixed = values, supplied
        else:
            fixed = self.state.supplied
        self.state = FieldState(next_values, fixed, soft)
        # Forward-corrupted rows and newborn slots share the same logical-slot memory.
        self._grow_decision_memory(width)

    def content_frame(self):
        return self.model.denoise(self.encoded, self.state, self.slots, self.legal)

    def _proposal_queries(self, frame, pass_, samples, source, drawn, drawn_host, held, offered, active, terminal):
        """Score the sampled fact and the complete offered set by exact circuit queries."""
        empty = drawn[..., 0] == self.model.no_relation
        pairs = drawn[..., 1:].unflatten(-1, (2, 2))
        sizes = torch.tensor(list(map(len, self.boundaries)))[:, None, None, None]
        fact = active & ~empty & (pairs < sizes).all((2, 3)) & (pairs[..., 0] < pairs[..., 1]).all(-1)
        joint = (offered.sum(-1) >= 2) & ~terminal
        joint_is_fact = joint & fact & (offered | (held >= 0)).all(-1)
        addresses = torch.stack((joint & ~joint_is_fact, fact), -1).nonzero()
        queries = [[] for _ in self.counts]
        masks = offered.tolist()
        endpoint_classes = frame.circuit.classes(1)
        for row, slot, kind in addresses.tolist():
            condition = pass_.condition[row].fields[slot]
            values = drawn_host[row][slot]
            mask = masks[row][slot] if kind == 0 else None
            target = source.events(row, values, samples[row].endpoints[slot], endpoint_classes,
                                   values[0] == self.model.no_relation, mask)
            if mask is not None:
                target = [old if event is None else field_conjunction(old, event)
                          for old, event in zip(condition, target, strict=True)]
            queries[row].append(SlotQuery(slot, target, condition))
        log_probabilities = frame.hidden.new_zeros((*drawn.shape[:2], 2), dtype=torch.float64)
        if len(addresses):
            answers = slot_queries(pass_, queries)
            at = addresses.to(self.model.device).unbind(1)
            counts = at[0].new_tensor(self.counts)
            log_probabilities[at] = conditional_log_probability(
                answers.log_evidence, answers.log_condition[at[0]], counts[at[0]], require_mass=at[2].bool())
        scores = log_probabilities[..., 1].exp().masked_fill(~fact.to(self.model.device), 0.)
        together = torch.where(joint_is_fact.to(self.model.device), log_probabilities[..., 1], log_probabilities[..., 0])
        return together, scores, joint, log_probabilities.isnan().any().reshape(1)

    @torch.no_grad()
    def refine(self, frame, prepared):
        evidence = self._evidence(frame)
        pass_ = condition_pass(frame.circuit, evidence)
        streams = [None if done else torch.rand(per_document(count), generator=generator, dtype=torch.float64).tolist()
                   for done, count, generator in zip(self.done, self.counts, self.generators, strict=True)]
        samples = sample_listed(pass_, streams)
        source, spans = self._source()
        width = self.state.values.shape[1]
        drawn = source.draws(samples, width, self.model.no_relation)
        drawn_host = drawn.tolist()
        held, supplied = frame.observations
        slots = torch.arange(width)
        active = (slots < torch.tensor(self.counts)[:, None]) & ~torch.tensor(self.done)[:, None]
        terminal = torch.tensor([birth.last for birth in prepared.births])[:, None]
        starts = torch.tensor([birth.first_newborn_id for birth in prepared.births])[:, None]
        empty = drawn[..., 0] == self.model.no_relation
        closed = held[..., 0] == self.model.no_relation
        offered = active.unsqueeze(-1) & (held < 0)
        offered[..., 0] &= ~empty | (slots < starts) | terminal
        offered[..., 1:] &= ~(empty | closed).unsqueeze(-1)
        # A released pair is not offered again on the same call. If revision
        # changed a held start, leave its still-hidden end due next time.
        # The terminal draw must instead complete the pair at its revised start.
        if any(self.accepted_revisions):
            old = prepared.frame.observations[0][..., 1:]
            current = held[:, :old.shape[1], 1:]
            ordinary = ~terminal.unsqueeze(-1)
            offered[:, :old.shape[1], 1:] &= ~((old >= 0) & (current < 0) & ordinary)
            changed_start = (old[..., ::2] >= 0) & (current[..., ::2] != old[..., ::2])
            offered[:, :old.shape[1], 2::2] &= ~(changed_start & ordinary)
        offered[..., 2::2] &= (held[..., 1::2] >= 0) | offered[..., 1::2]
        joint, scores, has_joint, invalid_scores = self._proposal_queries(
            frame, pass_, samples, source, drawn, drawn_host, held, offered, active, terminal)

        addresses = (active & ~terminal & (offered | ((held >= 0) & ~supplied)).any(-1)).nonzero()
        device = self.model.device
        offered_device = offered.to(device)
        commit = offered_device & terminal.to(device).unsqueeze(-1)
        examples = None
        drawn_device = drawn.to(device)
        laws = None
        if any(self.counts):
            # A positive joint draw already provides an exact sample of each start
            # given a positive relation. On an EMPTY draw, sample a start for feedback only.
            keys = drawn[..., 1::2].masked_fill(empty.unsqueeze(-1), -2).masked_fill(~active.unsqueeze(-1), -1)
            laws = frame.field_laws(pass_, start_keys=keys.to(device),
                                    generator=self._feedback_generators('refinement feedback'))
        if len(addresses):
            row_at, slot_at = addresses.to(device).unbind(1)
            proposed = drawn_device[row_at, slot_at]
            relation_law = laws.relation[row_at, slot_at]
            endpoint_law = laws.endpoints[row_at, slot_at]
            field_logs = proposal_log_probabilities(relation_law, endpoint_law, proposed).double()
            inactive = frame.encoded.support.boundary_counts[row_at] + 1
            end_law = laws.conditional_ends(row_at, slot_at, inactive)
            end_logs = end_law.gather(-1, proposed[:, 2::2].clamp_min(0).unsqueeze(-1)).squeeze(-1)
            field_logs[:, 2::2] = end_logs
            offered_tensor = offered_device[row_at, slot_at]
            starts_due, ends_due = offered_tensor[..., 1::2], offered_tensor[..., 2::2]
            offered_units = torch.cat((offered_tensor[:, :1], starts_due | ends_due), -1)
            pair_logs = field_logs[:, 1::2] + field_logs[:, 2::2]
            # When only the end is due, its event still belongs to the positive branch.
            unit_logs = torch.cat((field_logs[:, :1], torch.where(
                ends_due, pair_logs, field_logs[:, 1::2])), -1)
            relation = proposed[:, 0]
            pooled, first, end = spans.pool_spans(row_at, proposed[:, 1:].unflatten(-1, (2, 2)),
                                                  relation != self.model.no_relation)
            lengths = end - first
            distance = torch.maximum(first[:, 0] - end[:, 1], first[:, 1] - end[:, 0]).clamp_min(0)
            distance = distance.masked_fill(~(lengths > 0).all(-1), 0)
            # A positive complete held tuple contributes once, in its own row only.
            duplicates = (self.state.values[row_at] == proposed.unsqueeze(1)).all(-1).sum(-1)
            duplicates = duplicates.masked_fill((relation == self.model.no_relation) | (proposed < 0).any(-1), 0)
            level = field_logs.new_tensor([math.log1p(-math.log2(birth.next_level)) for birth in prepared.births])[row_at]
            before, after = keep_slot_scalars(
                held=self.state.values[row_at, slot_at] >= 0, offered=offered_tensor, logits=field_logs,
                pair_logits=pair_logs,
                previous=self.keep_decisions[row_at, slot_at], empty=relation == self.model.no_relation,
                lengths=lengths, distance=distance, level=level, duplicates=duplicates,
                joint=joint[row_at, slot_at], has_joint=has_joint.to(device)[row_at, slot_at],
                unit_log_sum=unit_logs.masked_fill(~offered_units, 0).sum(-1))
            subject_start, object_start = endpoint_law[:, ::2].unbind(1)
            subject_end, object_end = end_law.unbind(1)
            summaries = law_summaries([relation_law, subject_start, subject_end, object_start, object_end],
                                      self.model.no_relation, offered_units)
            inputs = keep_inputs(frame.hidden[row_at, slot_at], self.encoded.relations[relation],
                                 pooled[:, 0], pooled[:, 1], before, summaries, after)
            previous = self.model.keep.previous_states(self.keep_memory[row_at, slot_at], self.keep_fresh[row_at, slot_at])
            read = self.model.keep.read_call(self.model.keep(inputs, previous, row_at), offered_units)
            kept = torch.cat((read.kept[:, :1], read.kept[:, 1:].repeat_interleave(2, -1)), -1)
            commit[row_at, slot_at] = offered_tensor & kept
            self.keep_memory[row_at, slot_at] = read.step.state
            # The stop readout reads each unit's keep probability: raw logits reach about ±20.
            keep_probability = read.step.logits.sigmoid().masked_fill(~offered_units, 0)
            self.keep_feedback[row_at, slot_at] = torch.cat((summaries, keep_probability), -1).to(self.keep_feedback)
            self.keep_fresh[row_at, slot_at] = False
            self.keep_decisions[row_at, slot_at] = torch.where(offered_tensor, kept.to(frame.hidden.dtype) * 2 - 1, 0)
        totals = commit.sum((1, 2))
        payload = [totals, scores.flatten()]
        if len(addresses):
            savings = keep_label_scores(read.step.logits, read.prefixes, read.checked, read.set_logits)
            payload.append(savings.flatten())
        readouts = torch.cat([*payload, invalid_scores]).tolist()
        if readouts.pop():
            raise ValueError("invalid canonical sampled-event score or condition")
        if len(addresses):
            first = self.rows + scores.numel()
            size = 1 << KEEP_UNITS
            label_scores = [readouts[i:i + size] for i in range(first, len(readouts), size)]
            own_addresses = [tuple(address) for address in addresses.tolist()]
            offers = [rel | (sub << 1) | (obj << 2) for rel, sub, obj in offered_units.tolist()]
            examples = KeepExamples(inputs, own_addresses, [drawn_host[row][slot] for row, slot in own_addresses],
                                    offers, label_scores, read.prefixes, read.checked)
        values = torch.where(commit, drawn_device, self.state.values) if any(readouts[:self.rows]) else self.state.values
        results = []
        for row, birth in enumerate(prepared.births):
            committed = int(readouts[row])
            at = self.rows + row * width
            drawn_row = drawn_host[row][:self.counts[row]]
            row_scores = readouts[at:at + self.counts[row]]
            if not self.done[row]:
                results.append(StepResult(self.calls[row] + 1, self.levels[row], drawn_row, row_scores, frame,
                    evidence, birth, examples, committed, self.accepted_revisions[row],
                    prepared.decisions[row], row))
                self.previous_actions[row] = [birth.newborn_count, committed, self.accepted_revisions[row]]
                self.levels[row] = birth.next_level
                self.calls[row] += 1
                self.done[row] = birth.last
                if birth.last:
                    self.exits[row] = ('capacity' if self.capacity_reached[row] else
                                       'call_cap' if birth.cap_terminal else 'natural_stop')
            else:
                results.append(None)
        soft = frame.soft_mask(laws) if laws is not None else None
        self.state = FieldState(values, self.state.supplied, soft)
        return results

    @torch.no_grad()
    def step(self):
        prepared = self.prepare_call()
        self.apply_openings(prepared)
        return self.refine(self.content_frame(), prepared)
