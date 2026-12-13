"""Document extraction with immutable source banks and independently keyed trajectories."""

from dataclasses import dataclass, replace
from itertools import repeat
import time

import torch

from dre.circuit.evidence import Point
from dre.extract.reverse import ReverseProcess, StepResult, random_key
from dre.head.count import DocumentCountKey
from dre.head.relation import schema_label_indices
from dre.head.state import SourceSupport
from dre.layout import BatchLayout


@dataclass
class TrajectoryResult:
    first: StepResult
    last: StepResult
    steps: list[StepResult]
    exit: str
    capacity_reached: bool


@dataclass
class DocumentExtraction:
    record: dict
    tokenized: object
    source: torch.Tensor
    boundaries: list[int]
    trajectories: list[TrajectoryResult]
    seconds: float
    peak_memory_bytes: int
    supplied_mentions: tuple[tuple[Point, Point], ...] | None
    project: object
    readouts: dict


def source_support(tokenized, texts, device):
    """Pad each immutable UTF-8 byte support to the batch's token and byte widths."""
    covers = [list(zip(tokens.raw_start.tolist(), tokens.raw_end.tolist(), strict=True)) for tokens in tokenized]
    valid, boundaries = [], []
    for own, text in zip(covers, texts, strict=True):
        character_boundaries, cursor = {0}, 0
        for char in text:
            cursor += len(char.encode('utf-8'))
            character_boundaries.add(cursor)
        offsets = [[offset for offset in range(end - start + 1) if start + offset in character_boundaries]
                   for start, end in own]
        valid.append(offsets)
        boundaries.append(sorted({start + offset for (start, _), legal in zip(own, offsets, strict=True) for offset in legal}))
    classes = max(32, max(end - start + 1 for own in covers for start, end in own))
    classes = 1 << (classes - 1).bit_length()
    lengths = list(map(len, tokenized))
    layout = BatchLayout.one_document_per_row(lengths, max(lengths), device)
    support = SourceSupport.from_layout(layout, covers, classes, device, valid)
    return layout, support, covers, boundaries


def provided_pairs(record, alias, boundaries):
    raw_ids = {value: index for index, value in enumerate(boundaries)}
    aliases = {}
    for token, offsets in enumerate(alias):
        for byte, boundary in enumerate(offsets):
            if 0 <= boundary < len(boundaries):
                aliases.setdefault(boundary, []).append(Point(token, byte))
    pairs = set()
    owners = {}
    for entity in record['entities']:
        for mention in entity['mentions']:
            start = mention.get('start', mention.get('start_byte'))
            end = mention.get('end', mention.get('end_byte'))
            if start not in raw_ids or end not in raw_ids or start >= end:
                raise ValueError('supplied mention is not a nonempty source interval')
            identity = (start, end)
            if identity in owners and owners[identity] != entity['id']:
                raise ValueError('a supplied mention belongs to multiple entities')
            owners[identity] = entity['id']
            pairs.update((a, b) for a in aliases[raw_ids[start]] for b in aliases[raw_ids[end]])
    return tuple(sorted(pairs))


def trajectory_sources(encoded, trajectories):
    """Repeat the prepared banks, never the source encoder or the span scorer."""
    if trajectories == 1:
        return encoded
    own = [row for row in range(encoded.layout.batch) for _ in range(trajectories)]
    index = torch.tensor(own, device=encoded.h_final.device)
    layout = BatchLayout.packed([encoded.layout.documents_per_row[row] for row in own],
                                encoded.layout.tokens, index.device)

    def rows(tensor):
        return tensor.index_select(0, index)

    support = encoded.support.select_documents(rows, layout)
    banks = replace(encoded.banks, early=tuple(map(rows, encoded.banks.early)),
                    final=tuple(map(rows, encoded.banks.final)))
    priors = replace(encoded.span_prior, band=rows(encoded.span_prior.band),
                     token_priors=list(map(rows, encoded.span_prior.token_priors)))
    values = rows(encoded.source_values)
    return replace(encoded, h_early=rows(encoded.h_early), h_final=rows(encoded.h_final), layout=layout,
                   support=support, banks=banks, source_values=values, span_prior=priors,
                   byte_outside=rows(encoded.byte_outside), start_byte_outside=rows(encoded.start_byte_outside),
                   count_pool=rows(encoded.count_pool),
                   boundary_alias=rows(encoded.boundary_alias), boundary_alias_host=[encoded.boundary_alias_host[i] for i in own],
                   boundary_points=[encoded.boundary_points[i] for i in own],
                   revealed_endpoints=encoded.revealed_endpoints.select_rows(
                       encoded.source_values, encoded.offset_features, values, encoded.offset_features,
                       support.endpoint_aliases))


@dataclass
class _Document:
    record: dict
    tokens: object
    labels: tuple[int, ...]
    timeout: float | None
    tokenization_seconds: float


class Extractor:
    def __init__(self, model, tokenizer, options: dict, relations=None, retry_observer=None):
        self.model, self.tokenizer, self.options = model, tokenizer, options
        self.relations = relations
        self.retry_observer = retry_observer

    def _labels(self, record, allowed_relations):
        if allowed_relations is None:
            # Native extraction requires the dataset's schema, never an unrestricted classifier.
            source = record['source']
            schemas = self.model.config['output_schemas']
            selected = [s for s in schemas if s['id'] == source or s['id'].startswith(source + ':')]
            if len(selected) != 1:
                raise ValueError('supply the explicit output schema for this document')
            allowed_relations = schema_label_indices(self.model.config, selected[0]['id'])
        if self.model.no_relation not in allowed_relations:
            raise ValueError('output schema must include EMPTY')
        return tuple(allowed_relations)

    def extract_documents(self, records, allowed_relations=None, mode='proposed_entities', *, timeouts=None, projector=None):
        """Yield document-ordered results; timed documents must complete a pooled legal projection."""
        if mode not in ('proposed_entities', 'provided_entities'):
            raise ValueError('unknown extraction mode')
        if timeouts is not None and projector is None:
            raise ValueError('timed extraction needs a legal readout')
        count = self.model.config['guidance']['readout_trajectories']
        token_limit = self.options.get('max_padded_tokens', self.model.encoder.max_tokens)
        slot_limit = self.options.get('max_padded_slots', float('inf'))
        allowed = repeat(None, len(records)) if allowed_relations is None else allowed_relations
        timeouts = repeat(None, len(records)) if timeouts is None else timeouts
        batch, width = [], 0
        for document, labels, timeout in zip(records, allowed, timeouts, strict=True):
            began = time.monotonic()
            record = document.record if hasattr(document, 'record') else document
            labels = self._labels(record, labels)
            tokens = document.tokens if hasattr(document, 'tokens') else self.tokenizer.encode(record['text'])
            if not len(tokens):
                raise ValueError('cannot extract an empty document')
            own = _Document(record, tokens, labels, timeout, time.monotonic() - began)
            rows = (len(batch) + 1) * count
            if batch and (rows * max(width, len(tokens)) > token_limit or rows * self.options['max_slots'] > slot_limit):
                yield from self._extract_batch(batch, count, mode, projector)
                batch, width = [], 0
            # A document is indivisible, even when its trajectory rows alone exceed a padding limit.
            batch.append(own)
            width = max(width, len(tokens))
        if batch:
            yield from self._extract_batch(batch, count, mode, projector)

    @torch.no_grad()
    def _extract_batch(self, documents, trajectories, mode, projector):
        model, device = self.model, self.model.device
        if self.relations is None:
            self.relations = model.encode_relations(model.config['ontology']['relations'], self.tokenizer)
        cuda = device.type == 'cuda'
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        tokenized = [own.tokens for own in documents]
        texts = [own.record['text'] for own in documents]
        layout, support, covers, boundaries = source_support(tokenized, texts, device)
        input_ids = torch.zeros(layout.batch, layout.tokens, dtype=torch.long)
        for row, tokens in enumerate(tokenized):
            input_ids[row, :len(tokens)] = torch.as_tensor(tokens.ids)
        encoded = model.encode(input_ids.to(device), layout, support, self.relations)
        supplied = None if mode == 'proposed_entities' else [
            provided_pairs(own.record, alias, limits)
            for own, alias, limits in zip(documents, encoded.boundary_alias_host, boundaries, strict=True)]
        keys = [DocumentCountKey.from_document(own.record['source'], own.record['language'], len(text.encode('utf-8')))
                for own, text in zip(documents, texts, strict=True)]
        seed = self.options.get('seed', model.config['train']['sampling_seed'])
        seeds = [random_key(seed, own.record['id'], text, own.labels, trajectory)
                 for own, text in zip(documents, texts, strict=True) for trajectory in range(trajectories)]

        def by_row(values):
            return [value for value in values for _ in range(trajectories)]

        process = ReverseProcess(model, trajectory_sources(encoded, trajectories), by_row(keys), seeds,
                                 by_row([own.labels for own in documents]), self.options['max_slots'],
                                 self.options['max_calls'], by_row(covers), by_row(boundaries),
                                 None if supplied is None else by_row(supplied), retry_observer=self.retry_observer)
        sources = [encoded.h_final[doc:doc + 1, :len(own.tokens)] for doc, own in enumerate(documents)]
        projects = [None if projector is None else projector(own.record, tokens, source, limits)
                    for own, tokens, source, limits in zip(documents, tokenized, sources, boundaries, strict=True)]
        steps = [[] for _ in seeds]
        document_rows = [range(i, i + trajectories) for i in range(0, len(seeds), trajectories)]
        finished = [None] * len(documents)
        settled = [None] * len(documents)
        completed_at = [None] * len(documents)
        readouts = [{} for _ in documents]
        deadlines = [None if own.timeout is None else started + own.timeout - own.tokenization_seconds
                     for own in documents]

        def expire(doc, now, batch=None):
            deadline = deadlines[doc]
            if deadline is None or now < deadline:
                return False
            for row in document_rows[doc]:
                if not process.done[row] or (batch is not None and batch[row] is not None):
                    process.done[row] = True
                    process.exits[row] = 'deadline'
            finished[doc] = now
            return True

        def discard_frame(step):
            step.frame = None
            step.condition = []
            step.keep = None

        while not all(process.done):
            now = time.monotonic()
            for doc in range(len(documents)):
                if finished[doc] is None:
                    expire(doc, now)
            if all(process.done):
                break
            batch = process.step()
            drawn_at = time.monotonic()
            for doc, rows in enumerate(document_rows):
                if finished[doc] is not None:
                    continue
                own_readouts = readouts[doc]
                completed = drawn_at
                if deadlines[doc] is not None:
                    if expire(doc, time.monotonic(), batch):
                        continue
                    latest = [batch[row] if batch[row] is not None else steps[row][-1] for row in rows]
                    legal = projects[doc](latest)
                    if cuda:
                        torch.cuda.synchronize(device)
                    completed = time.monotonic()
                    if expire(doc, completed, batch):
                        continue
                    completed_at[doc] = completed
                    own_readouts.setdefault('first', legal)
                    own_readouts['last'] = legal

                for row in rows:
                    step = batch[row]
                    if step is None:
                        continue
                    own = steps[row]
                    # Preserve the first, current and growth-free anchor frames, not the intervening workspaces.
                    if len(own) > 1 and own[-1] is not settled[doc]:
                        discard_frame(own[-1])
                    own.append(step)
                    if row == rows.start:
                        if step.births.newborn_count:
                            if settled[doc] is not None and settled[doc] is not own[0]:
                                discard_frame(settled[doc])
                            settled[doc] = None
                            own_readouts.pop('settled', None)
                        elif settled[doc] is None:
                            settled[doc] = step
                            if deadlines[doc] is not None:
                                own_readouts['settled'] = legal
                if all(process.done[row] for row in rows):
                    finished[doc] = completed
        if cuda:
            torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        return [
            DocumentExtraction(own.record, own.tokens, sources[doc], boundaries[doc],
                               [TrajectoryResult(steps[row][0], steps[row][-1], steps[row], process.exits[row],
                                                 process.capacity_reached[row])
                                for row in rows if steps[row]],
                               own.tokenization_seconds + (completed_at[doc] if completed_at[doc] is not None
                                                           else finished[doc]) - started,
                               peak, None if supplied is None else supplied[doc], projects[doc], readouts[doc])
            for doc, (own, rows) in enumerate(zip(documents, document_rows, strict=True))]
