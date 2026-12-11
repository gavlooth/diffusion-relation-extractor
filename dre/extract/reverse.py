"""The trained two-pass reverse call, shared by extraction and own-state training.

Held predictions can be revised by one learned pre-draw choice. The circuit
draws replacements and compares their probabilities. Hidden fields read the
full previous circuit law through S1 soft masks (D2, D3, D5).
"""

from dataclasses import dataclass, fields
import hashlib
import math
from weakref import ref

import torch

from dre.circuit.draws import per_document, sample
from dre.circuit.evidence import field_conjunction
from dre.circuit.queries import ProposalSource, SlotQuery, condition_pass, proposal_log_probabilities, slot_queries
from dre.head.count import CountContext
from dre.head.keep import KEEP_UNITS, SourceSpans, keep_inputs, keep_slot_scalars, marginal_summaries
from dre.head.revision import chosen_scopes, revision_inputs
from dre.head.rules import OpeningDecision, conditional_log_probability, retry_held_values, slot_birth_plan
from dre.head.state import FieldState, SlotLayout, SoftMask
from dre.head.trajectory import decision_scalars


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
    laws: object
    births: list
    #: The count network's own integer opening decision for each row.
    decisions: list
    document_memory: torch.Tensor
    decision_scalars: torch.Tensor
    next_levels: torch.Tensor
    stop_logits: torch.Tensor


@dataclass
class KeepExamples:
    inputs: torch.Tensor
    previous: torch.Tensor
    groups: torch.Tensor
    read: object
    slots: list[tuple[int, int]]
    held: list[list[int | None]]
    drawn: list[list[int]]
    alone: list[list[float | None]]  # one log mass per offered relation or role unit
    offered: torch.Tensor
    supplied: list[list[bool]]

    @property
    def prefixes(self):
        return self.read.prefixes

    @property
    def checked(self):
        return self.read.checked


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
        self.keep_fresh = torch.ones(self.rows, 0, dtype=torch.bool, device=model.device)
        self.keep_decisions = encoded.h_final.new_zeros(self.rows, 0, 5)
        self.retry_values = self.state.values.clone()
        self.retry_fields = self.state.supplied.clone()
        self.retry_accepted = encoded.h_final.new_zeros(self.rows, 0)
        self.revision_examples = None
        # Host trajectory memory never enters FieldState, the denoiser, or the circuit.
        self.document_memory = model.document_memory.initial(self.rows, model.device).detach().clone()
        self.count_history = [[] for _ in seeds]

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

    def _laws(self, frame):
        return frame.field_laws(condition_pass(frame.circuit, self._evidence(frame)))

    def prepare_call(self):
        """Differentiable prepass and count pools; query-derived readings stay detached."""
        # Training can install a forward-corrupted state and its slot layout here.
        if self.slots.prefix_counts is None:
            self.counts = self.slots.slot_valid.sum(-1).tolist()
        if self.legal.shape[:2] != self.slots.slot_valid.shape:
            self.legal = self._legal()
        frame = self.model.denoise(self.encoded, self.state, self.slots, self.legal)
        laws = self._laws(frame) if any(self.counts) else None
        for context, level, call in zip(self.contexts, self.levels, self.calls, strict=True):
            context.at_call(level, call)
        inputs, measures = self.model.count_inputs(frame, self.keys, self.contexts, self.max_slots,
                                                    [len(x) for x in self.allowed_relations], laws)
        logs, memory = self.model.count.read(inputs, self.document_memory)
        scalars, expected, openings = decision_scalars(self.state, self.slots.slot_valid, self.counts, self.levels,
            self.calls, logs, self.previous_actions, self.max_slots, self.model.no_relation)
        scalars = scalars.to(memory.dtype)
        next_levels = self.model.level_clock(memory, self.levels, scalars,
                                             [self.max_calls - call for call in self.calls])
        stop_logits = self.model.trajectory_stop(memory, scalars)
        readouts = torch.stack((next_levels, stop_logits, expected, openings), -1).detach().tolist()
        births, decisions = [], []
        for row, (next_level, last_logit, mean, count) in enumerate(readouts):
            existing = self.counts[row]
            self.capacity_reached[row] |= existing == self.max_slots
            if not 0 < next_level < self.levels[row] <= 1:
                raise ValueError("diffusion levels must satisfy 0 < next_level < level <= 1")
            if not math.isfinite(mean):
                raise ValueError("count law is not normalized")
            decision = OpeningDecision(mean, int(count), next_level)
            decisions.append(decision)
            births.append(slot_birth_plan(existing_slots=existing, decision=decision, last=last_logit > 0,
                                          at_call_cap=self.calls[row] + 1 >= self.max_calls))
        return PreparedCall(frame, inputs, measures, logs, laws, births, decisions, memory,
                            scalars, next_levels, stop_logits)

    def _grow_decision_memory(self, width):
        memory_width = self.keep_memory.shape[1]
        if width <= memory_width:
            return
        def grow(value, fill):
            out = value.new_full((self.rows, width, *value.shape[2:]), fill)
            out[:, :memory_width] = value
            return out
        self.keep_memory, self.keep_fresh = grow(self.keep_memory, 0), grow(self.keep_fresh, True)
        self.keep_decisions = grow(self.keep_decisions, 0)
        self.retry_values, self.retry_fields = grow(self.retry_values, -1), grow(self.retry_fields, False)
        self.retry_accepted = grow(self.retry_accepted, 0)

    @torch.no_grad()
    def apply_openings(self, prepared, *, soft_feedback=True, retry_rows=None):
        frame = prepared.frame
        self._grow_decision_memory(self.slots.slot_valid.shape[1])
        advancing = torch.tensor([not done and not birth.last for done, birth in zip(self.done, prepared.births, strict=True)],
                                 device=self.model.device).unsqueeze(-1)
        self.document_memory = torch.where(advancing, prepared.document_memory.detach(), self.document_memory)
        next_values = self.state.values
        revisions = [0] * self.rows
        source, spans = self._source()
        examples = revision_inputs(self, frame, prepared.document_memory, spans) if any(self.counts) else None
        self.revision_examples = examples
        if examples is not None:
            logits = self.model.revision(examples.inputs, examples.masks)
            scopes = chosen_scopes(logits, examples.masks, examples.slots, self.rows)
            if retry_rows is not None:
                scopes = [choices if enabled else [] for choices, enabled in zip(scopes, retry_rows, strict=True)]
        else:
            scopes = [[] for _ in range(self.rows)]
        if any(scopes):
            streams = [torch.rand(per_document(count), generator=torch.Generator().manual_seed(
                random_key(seed, 'revision', call)), dtype=torch.float64).tolist()
                for count, seed, call in zip(self.counts, self.seeds, self.calls, strict=True)]
            retry_evidence = self._evidence(frame)
            retried = retry_held_values(frame.circuit, retry_evidence, scopes, streams, source)
            if self.retry_observer is not None:
                self.retry_observer(frame.circuit, retry_evidence, retried)
            revisions = [sum(own) for own in retried.accepted]
            attempts = torch.tensor([(row, choice.slot, accepted, *choice.fields)
                                     for row, choices in enumerate(retried.selected)
                                     for choice, accepted in zip(choices, retried.accepted[row], strict=True)])
            returned = retried.drawn[attempts[:, 0], attempts[:, 1]]
            packed = torch.cat((attempts, returned), -1).to(self.model.device)
            rows, slots, accepted = packed[:, :3].unbind(1)
            selected, returned = packed[:, 3:8].bool(), packed[:, 8:]
            self.retry_values[rows, slots] = returned
            self.retry_fields[rows, slots] = selected
            self.retry_accepted[rows, slots] = accepted.to(self.retry_accepted.dtype)
            if any(revisions):
                replacement = returned.clone()
                replacement[:, 1:].masked_fill_(replacement[:, :1] == self.model.no_relation, -1)
                next_values = next_values.clone()
                next_values[rows, slots] = torch.where(selected & accepted[:, None].bool(), replacement,
                                                     next_values[rows, slots])
        self.accepted_revisions = revisions
        soft = frame.soft_mask(prepared.laws) if prepared.laws is not None and soft_feedback is not False else None
        if soft is not None and not isinstance(soft_feedback, bool):
            enabled = torch.tensor(soft_feedback, dtype=torch.bool, device=self.model.device)
            for item in fields(soft):
                value = getattr(soft, item.name)
                mask = enabled.reshape(-1, *([1] * (value.ndim - 1)))
                fill = -torch.inf if item.name.startswith('evidence_') else 0
                setattr(soft, item.name, value.masked_fill(~mask, fill))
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
                    fill = -torch.inf if item.name.startswith('evidence_') else 0
                    grown = value.new_full((self.rows, width, *value.shape[2:]), fill)
                    grown[:, :old_width] = value
                    parts[item.name] = grown
                soft = SoftMask(**parts)
            next_values, fixed = values, supplied
        else:
            fixed = self.state.supplied
        self.state = FieldState(next_values, fixed, soft)
        # Forward-corrupted rows and newborn slots share the same logical-slot memory.
        self._grow_decision_memory(width)
        return self.model.denoise(self.encoded, self.state, self.slots, self.legal)

    def _proposal_queries(self, frame, pass_, samples, source, drawn, drawn_host, held, offered, active, terminal):
        """Score the sampled fact, the offered set, and complete offered role pairs."""
        empty = drawn[..., 0] == self.model.no_relation
        pairs = drawn[..., 1:].unflatten(-1, (2, 2))
        sizes = torch.tensor(list(map(len, self.boundaries)))[:, None, None, None]
        fact = active & ~empty & (pairs < sizes).all((2, 3)) & (pairs[..., 0] < pairs[..., 1]).all(-1)
        joint = (offered.sum(-1) >= 2) & ~terminal
        paired = offered[..., 1:].unflatten(-1, (2, 2)).all(-1) & ~terminal.unsqueeze(-1)
        lone_pair = offered.sum(-1, keepdim=True) == 2  # A lone pair is already the whole offered set.
        joint_is_fact = joint & fact & (offered | (held >= 0)).all(-1)
        addresses = torch.cat((torch.stack((joint & ~joint_is_fact, fact), -1), paired & ~lone_pair), -1).nonzero()
        queries = [[] for _ in self.counts]
        masks = offered.tolist()
        pair_masks = ((False, True, True, False, False), (False, False, False, True, True))
        endpoint_classes = frame.circuit.classes(1)
        for row, slot, kind in addresses.tolist():
            condition = pass_.condition[row].fields[slot]
            values = drawn_host[row][slot]
            mask = masks[row][slot] if kind == 0 else None if kind == 1 else pair_masks[kind - 2]
            target = source.events(row, values, samples[row].endpoints[slot], endpoint_classes,
                                   values[0] == self.model.no_relation, mask)
            if mask is not None:
                target = [old if event is None else field_conjunction(old, event)
                          for old, event in zip(condition, target, strict=True)]
            queries[row].append(SlotQuery(slot, target, condition))
        log_probabilities = frame.hidden.new_zeros((*drawn.shape[:2], 4), dtype=torch.float64)
        if len(addresses):
            answers = slot_queries(pass_, queries)
            at = addresses.to(self.model.device).unbind(1)
            counts = at[0].new_tensor(self.counts)
            log_probabilities[at] = conditional_log_probability(
                answers.log_evidence, answers.log_condition[at[0]], counts[at[0]], require_mass=at[2].bool())
        scores = log_probabilities[..., 1].exp().masked_fill(~fact.to(self.model.device), 0.)
        together = torch.where(joint_is_fact.to(self.model.device), log_probabilities[..., 1], log_probabilities[..., 0])
        pairs = torch.where((paired & lone_pair).to(self.model.device), together.unsqueeze(-1), log_probabilities[..., 2:])
        return together, pairs, scores, joint, log_probabilities.isnan().any().reshape(1)

    @torch.no_grad()
    def refine(self, frame, prepared):
        evidence = self._evidence(frame)
        pass_ = condition_pass(frame.circuit, evidence)
        streams = [torch.rand(per_document(count), generator=generator, dtype=torch.float64).tolist()
                   for count, generator in zip(self.counts, self.generators, strict=True)]
        samples = sample(pass_, streams)
        source, spans = self._source()
        width = self.state.values.shape[1]
        drawn = source.draws(samples, width, self.model.no_relation)
        drawn_host = drawn.tolist()
        laws = frame.field_laws(pass_) if any(self.counts) else None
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
        if any(self.accepted_revisions):
            old = prepared.frame.observations[0][..., 1:]
            current = held[:, :old.shape[1], 1:]
            offered[:, :old.shape[1], 1:] &= ~((old >= 0) & (current < 0))
            changed_start = (old[..., ::2] >= 0) & (current[..., ::2] != old[..., ::2])
            offered[:, :old.shape[1], 2::2] &= ~changed_start
        offered[..., 2::2] &= (held[..., 1::2] >= 0) | offered[..., 1::2]
        joint, pairs, scores, has_joint, invalid_scores = self._proposal_queries(
            frame, pass_, samples, source, drawn, drawn_host, held, offered, active, terminal)

        addresses = (active & ~terminal & (offered | ((held >= 0) & ~supplied)).any(-1)).nonzero()
        device = self.model.device
        offered_device = offered.to(device)
        commit = offered_device & terminal.to(device).unsqueeze(-1)
        examples = None
        drawn_device = drawn.to(device)
        if len(addresses):
            row_at, slot_at = addresses.to(device).unbind(1)
            proposed = drawn_device[row_at, slot_at]
            relation_law = laws[2][row_at, slot_at]
            endpoint_law = laws[3][row_at, slot_at]
            field_logs = proposal_log_probabilities(relation_law, endpoint_law, proposed).double()
            offered_tensor = offered_device[row_at, slot_at]
            starts_due, ends_due = offered_tensor[..., 1::2], offered_tensor[..., 2::2]
            pair_due = starts_due & ends_due
            offered_units = torch.cat((offered_tensor[:, :1], starts_due | ends_due), -1)
            pair_logs = pairs[row_at, slot_at]
            # The end's confidence in a pair is P(end | drawn start, condition),
            # not its marginal. The total log mass still sums one term per unit.
            field_logs[:, 2::2] = torch.where(pair_due, (pair_logs - field_logs[:, 1::2]).clamp_max(0),
                                              field_logs[:, 2::2])
            unit_logs = torch.cat((field_logs[:, :1], torch.where(
                pair_due, pair_logs, torch.where(starts_due, field_logs[:, 1::2], field_logs[:, 2::2]))), -1)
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
                previous=self.keep_decisions[row_at, slot_at], empty=relation == self.model.no_relation,
                lengths=lengths, distance=distance, level=level, duplicates=duplicates,
                joint=joint[row_at, slot_at], has_joint=has_joint.to(device)[row_at, slot_at],
                unit_log_sum=unit_logs.masked_fill(~offered_units, 0).sum(-1))
            summaries = marginal_summaries([relation_law, *endpoint_law.unbind(1)], self.model.no_relation)
            inputs = keep_inputs(frame.hidden[row_at, slot_at], self.encoded.relations[relation],
                                 pooled[:, 0], pooled[:, 1], before, summaries, after)
            previous = self.model.keep.previous_states(self.keep_memory[row_at, slot_at], self.keep_fresh[row_at, slot_at])
            read = self.model.keep.read_call(self.model.keep(inputs, previous, row_at), offered_units)
            kept = torch.cat((read.kept[:, :1], read.kept[:, 1:].repeat_interleave(2, -1)), -1)
            commit[row_at, slot_at] = offered_tensor & kept
            self.keep_memory[row_at, slot_at] = read.step.state
            self.keep_fresh[row_at, slot_at] = False
            self.keep_decisions[row_at, slot_at] = torch.where(offered_tensor, kept.to(frame.hidden.dtype) * 2 - 1, 0)
        totals = commit.sum((1, 2))
        payload = [totals, scores.flatten()]
        if len(addresses):
            payload.append(unit_logs.flatten())
        readouts = torch.cat([*payload, invalid_scores]).tolist()
        if readouts.pop():
            raise ValueError("invalid canonical sampled-event score or condition")
        if len(addresses):
            first = self.rows + scores.numel()
            logs = [readouts[i:i + KEEP_UNITS] for i in range(first, len(readouts), KEEP_UNITS)]
            own_addresses = [tuple(address) for address in addresses.tolist()]
            mask = offered_units.tolist()
            alone_host = [[v if yes else None for v, yes in zip(row, eligible, strict=True)]
                          for row, eligible in zip(logs, mask, strict=True)]
            held_host = held[addresses[:, 0], addresses[:, 1]].tolist()
            examples = KeepExamples(inputs, previous, row_at, read, own_addresses,
                [[None if v < 0 else v for v in slot] for slot in held_host],
                [drawn_host[row][slot] for row, slot in own_addresses], alone_host, offered_units,
                supplied[addresses[:, 0], addresses[:, 1]].tolist())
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
        return self.refine(self.apply_openings(prepared), prepared)
