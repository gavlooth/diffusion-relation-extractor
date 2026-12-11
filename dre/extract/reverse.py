"""The trained two-pass reverse call, shared by extraction and own-state training.

Held predictions can be revised by one learned pre-draw choice. The circuit
draws replacements and compares their probabilities. Hidden fields read the
full previous circuit law through S1 soft masks (D2, D3, D5).
"""

from collections import Counter
from dataclasses import dataclass, fields
import hashlib
import math

import torch

from dre.circuit.draws import per_document, sample
from dre.circuit.evidence import HIDDEN, Hidden, Points, Values, field_conjunction
from dre.circuit.queries import (SlotQuery, condition_pass, proposal_event,
                                 proposal_log_probabilities, slot_queries)
from dre.head.count import CountContext
from dre.head.keep import keep_inputs, keep_slot_scalars, marginal_summaries, pool_spans
from dre.head.revision import chosen_scopes, revision_inputs
from dre.head.rules import opening_decision, retry_held_values, slot_birth_plan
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
    alone: list[list[float | None]]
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
        self.slots = SlotLayout.from_rows([[] for _ in seeds], encoded.layout)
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
        legal = torch.zeros(*self.slots.slot_valid.shape, self.encoded.relations.shape[0],
                            dtype=torch.bool, device=self.model.device)
        for row, labels in enumerate(self.allowed_relations):
            legal[row, :, labels] = True
        return legal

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
        self.counts = self.slots.slot_valid.sum(-1).tolist()
        self.legal = self._legal()
        frame = self.model.denoise(self.encoded, self.state, self.slots, self.legal)
        laws = self._laws(frame) if any(self.counts) else None
        for context, level, call in zip(self.contexts, self.levels, self.calls, strict=True):
            context.at_call(level, call)
        inputs, measures = self.model.count_inputs(frame, self.keys, self.contexts, self.max_slots,
                                                    [len(x) for x in self.allowed_relations], laws)
        logs, memory = self.model.count.read(inputs, self.document_memory)
        probabilities = logs.detach().double().softmax(-1).cpu().tolist()
        values = self.state.values.tolist()
        scalar_values = decision_scalars(values=values, supplied=self.state.supplied.tolist(), counts=self.counts,
            levels=self.levels, calls=self.calls, probabilities=probabilities, previous=self.previous_actions,
            max_slots=self.max_slots, no_relation=self.model.no_relation)
        scalars = memory.new_tensor(scalar_values)
        next_levels = self.model.level_clock(memory, self.levels, scalars,
                                             [self.max_calls - call for call in self.calls])
        stop_logits = self.model.trajectory_stop(memory, scalars)
        readouts = torch.stack((next_levels, stop_logits.double()), -1).detach().cpu().tolist()
        births, decisions = [], []
        for row, own in enumerate(probabilities):
            self.capacity_reached[row] |= self.counts[row] == self.max_slots
            probability = own[:self.max_slots - self.counts[row] + 1]
            total = sum(probability)
            probability = [p / total for p in probability]
            next_level, last_logit = readouts[row]
            decision = opening_decision(probabilities=probability, existing_slots=self.counts[row],
                                        max_slots=self.max_slots, level=self.levels[row], next_level=next_level)
            decisions.append(decision)
            last = last_logit > 0
            births.append(slot_birth_plan(existing_slots=self.counts[row], decision=decision, last=last,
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
        next_values = self.state.values.clone()
        revisions = [0] * self.rows
        held = [[[None if x < 0 else x for x in slot] for slot in row[:count]]
                for row, count in zip(self.state.values.tolist(), self.counts, strict=True)]
        fixed = self.state.supplied.tolist()
        examples = revision_inputs(self, frame, held, fixed, prepared.document_memory)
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
            retried = retry_held_values(frame.circuit, retry_evidence, scopes, streams)
            if self.retry_observer is not None:
                self.retry_observer(frame.circuit, retry_evidence, retried)
            returned = self._canonical_draws(frame, retried.samples)
            alias = self.encoded.boundary_alias_host
            for row, choices in enumerate(retried.selected):
                for selected, accepted in zip(choices, retried.accepted[row], strict=True):
                    self.retry_values[row, selected.slot] = next_values.new_tensor(returned[row][selected.slot])
                    self.retry_fields[row, selected.slot] = next_values.new_tensor(selected.fields, dtype=torch.bool)
                    self.retry_accepted[row, selected.slot] = float(accepted)
                    if not accepted:
                        continue
                    revisions[row] += 1
                    for field, free in enumerate(selected.fields):
                        if free:
                            event = retried.evidence[row].fields[selected.slot][field]
                            if isinstance(event, Hidden):
                                value = -1
                            elif isinstance(event, Values):
                                value = event.values[0] if field == 0 else len(self.boundaries[row]) + 1
                            else:
                                point = event.points[0]
                                value = alias[row][point.token][point.byte]
                            next_values[row, selected.slot, field] = value
        self.accepted_revisions = revisions
        soft = frame.soft_mask(prepared.laws) if prepared.laws is not None and soft_feedback is not False else None
        if soft is not None and not isinstance(soft_feedback, bool):
            enabled = torch.tensor(soft_feedback, dtype=torch.bool, device=self.model.device)
            for item in fields(soft):
                value = getattr(soft, item.name)
                mask = enabled.reshape(-1, *([1] * (value.ndim - 1)))
                fill = -torch.inf if item.name.startswith('evidence_') else 0
                setattr(soft, item.name, value.masked_fill(~mask, fill))
        self.state = FieldState(next_values, self.state.supplied, soft)
        for row, (context, birth) in enumerate(zip(self.contexts, prepared.births, strict=True)):
            if not self.done[row] and not birth.last:
                context.newborn = (birth.first_newborn_id, birth.first_newborn_id + birth.newborn_count)
        old_width = self.slots.slot_valid.shape[1]
        counts = [count + (0 if self.done[row] else birth.newborn_count)
                  for row, (count, birth) in enumerate(zip(self.counts, prepared.births, strict=True))]
        width = max(counts, default=0)
        if counts != self.counts or width != old_width:
            self.slots = SlotLayout.from_rows([[(0, q) for q in range(count)] for count in counts], self.encoded.layout)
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
            self.state = FieldState(values, supplied, soft)
        # Forward-corrupted rows and newborn slots share the same logical-slot memory.
        self._grow_decision_memory(width)
        self.legal = self._legal()
        return self.model.denoise(self.encoded, self.state, self.slots, self.legal)

    def _canonical_draws(self, frame, samples):
        alias = self.encoded.boundary_alias_host
        drawn = []
        for row, sample_ in enumerate(samples):
            values = []
            for slot, fact in enumerate(sample_.facts):
                if fact[0] == self.model.no_relation:
                    values.append([fact[0]] + [len(self.boundaries[row]) + 1] * 4)
                else:
                    values.append([fact[0]] + [alias[row][point.token][point.byte]
                                               for point in sample_.endpoints[slot]])
            drawn.append(values)
        return drawn

    def _span(self, row, pair):
        boundaries = self.boundaries[row]
        if any(value < 0 or value >= len(boundaries) for value in pair):
            return None
        start, end = [boundaries[v] for v in pair]
        if start >= end:
            return None
        overlap = [i for i, (a, b) in enumerate(self.token_offsets[row])
                   if (start <= a < end if a == b else a < end and b > start)]
        return (row, overlap[0], overlap[-1] + 1) if overlap else None

    @torch.no_grad()
    def refine(self, frame, prepared):
        evidence = self._evidence(frame)
        pass_ = condition_pass(frame.circuit, evidence)
        streams = [torch.rand(per_document(count), generator=generator, dtype=torch.float64).tolist()
                   for count, generator in zip(self.counts, self.generators, strict=True)]
        samples = sample(pass_, streams)
        drawn = self._canonical_draws(frame, samples)
        laws = frame.field_laws(pass_) if any(self.counts) else None
        offered, requested = [], []
        held_values = self.state.values.tolist()
        for row, (sample_, birth) in enumerate(zip(samples, prepared.births, strict=True)):
            masks, request = [], []
            for slot, fact in enumerate(sample_.facts):
                empty = fact[0] == self.model.no_relation
                closed = held_values[row][slot][0] == self.model.no_relation
                mask = [not self.done[row] and held_values[row][slot][f] < 0 and not (f and closed)
                        and not (empty and (f != 0 or slot >= birth.first_newborn_id and not birth.last))
                        for f in range(5)]
                masks.append(mask)
                if not birth.last:
                    request.extend((slot, f) for f in range(5) if mask[f])
            offered.append(masks)
            requested.append(request)
        alone = proposal_log_probabilities(pass_, laws[1], samples, requested) if laws is not None else [[] for _ in samples]
        scores, joints = [], []
        for row, birth in enumerate(prepared.births):
            if self.done[row]:
                scores.append([])
                joints.append({})
                continue
            queries, identities = [], []
            for slot, mask in enumerate(offered[row]):
                if sum(mask) >= 2 and not birth.last:
                    target = [field_conjunction(old, proposal_event(pass_, row, slot, f, samples[row])) if mask[f] else old
                              for f, old in enumerate(evidence[row].fields[slot])]
                    queries.append(SlotQuery(slot, target, evidence[row].fields[slot]))
                    identities.append(('joint', slot))
                fact = drawn[row][slot]
                if fact[0] != self.model.no_relation and all(v < len(self.boundaries[row]) for v in fact[1:]) and fact[1] < fact[2] and fact[3] < fact[4]:
                    target = [proposal_event(pass_, row, slot, f, samples[row]) for f in range(5)]
                    queries.append(SlotQuery(slot, target, evidence[row].fields[slot]))
                    identities.append(('fact', slot))
            logs = slot_queries(pass_, row, queries, []).log_evidence if queries else []
            total = float(pass_.forward.log_evidence[row])
            row_scores, row_joint = [0.] * self.counts[row], {}
            for (kind, slot), log in zip(identities, logs, strict=True):
                log_p = min(log - total, 0.)
                if kind == 'fact':
                    row_scores[slot] = math.exp(log_p)
                else:
                    row_joint[slot] = log_p
            scores.append(row_scores)
            joints.append(row_joint)
        addresses, spans, before, after = [], [[], []], [], []
        prior, keep_held, keep_drawn, keep_alone, keep_supplied = [], [], [], [], []
        fixed = self.state.supplied.tolist()
        for row, birth in enumerate(prepared.births):
            if self.done[row] or birth.last:
                continue
            duplicates = Counter(tuple(slot) for slot in held_values[row][:self.counts[row]]
                                 if all(v >= 0 for v in slot) and slot[0] != self.model.no_relation)
            for slot, mask in enumerate(offered[row]):
                held = [v >= 0 for v in held_values[row][slot]]
                if not any(mask) and not any(h and not s for h, s in zip(held, fixed[row][slot], strict=True)):
                    continue
                addresses.append((row, slot))
                fact = drawn[row][slot]
                pair = [self._span(row, fact[1:3]), self._span(row, fact[3:5])] if fact[0] != self.model.no_relation else [None, None]
                spans[0].append(pair[0]); spans[1].append(pair[1])
                lengths = [None if span is None else span[2] - span[1] for span in pair]
                distance = max(0, pair[0][1] - pair[1][2], pair[1][1] - pair[0][2]) if all(x is not None for x in pair) else 0
                logs = alone[row][slot]
                a, b = keep_slot_scalars(held=held, offered=logs, previous=self.keep_decisions[row, slot].tolist(),
                    empty=fact[0] == self.model.no_relation, spans=lengths, distance=distance, next_level=birth.next_level,
                    duplicates=duplicates[tuple(fact)], joint=joints[row].get(slot))
                before.append(a); after.append(b)
                prior.append(self.keep_decisions[row, slot].tolist())
                keep_held.append([None if v < 0 else v for v in held_values[row][slot]])
                keep_drawn.append(fact); keep_alone.append(logs)
                keep_supplied.append(fixed[row][slot])
        kept = torch.zeros_like(self.state.supplied)
        examples = None
        if addresses:
            row_at = torch.tensor([r for r, _ in addresses], device=self.model.device)
            slot_at = torch.tensor([q for _, q in addresses], device=self.model.device)
            relation_rows = self.encoded.relations[torch.tensor([x[0] for x in keep_drawn], device=self.model.device)]
            summaries = marginal_summaries([laws[2][row_at, slot_at]] +
                [laws[3][row_at, slot_at, f] for f in range(4)], self.model.no_relation)
            inputs = keep_inputs(frame.hidden[row_at, slot_at], relation_rows,
                pool_spans(self.encoded.h_final, spans[0]), pool_spans(self.encoded.h_final, spans[1]),
                frame.hidden.new_tensor(before), summaries, frame.hidden.new_tensor(after))
            previous = self.model.keep.previous_states(self.keep_memory[row_at, slot_at], self.keep_fresh[row_at, slot_at])
            read = self.model.keep.read_call(self.model.keep(inputs, previous, row_at),
                torch.tensor([[v is not None for v in own] for own in keep_alone], device=self.model.device))
            kept[row_at, slot_at] = read.kept
            self.keep_memory[row_at, slot_at] = read.step.state
            self.keep_fresh[row_at, slot_at] = False
            offered_tensor = torch.tensor([[v is not None for v in own] for own in keep_alone], device=self.model.device)
            self.keep_decisions[row_at, slot_at] = torch.where(offered_tensor & ~read.kept, -1.,
                torch.where(offered_tensor, 1., 0.)).to(frame.hidden.dtype)
            examples = KeepExamples(inputs, previous, row_at, read, addresses, keep_held, keep_drawn, keep_alone,
                                    offered_tensor, keep_supplied)
        values = self.state.values.clone()
        results = []
        for row, birth in enumerate(prepared.births):
            committed = 0
            for slot, mask in enumerate(offered[row]):
                for f, eligible in enumerate(mask):
                    if eligible and (birth.last or bool(kept[row, slot, f])):
                        values[row, slot, f] = drawn[row][slot][f]
                        committed += 1
            if not self.done[row]:
                results.append(StepResult(self.calls[row] + 1, self.levels[row], drawn[row], scores[row], frame,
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
