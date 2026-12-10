"""Document extraction with immutable source banks and independently keyed trajectories."""

from dataclasses import dataclass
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


@dataclass
class DocumentExtraction:
    record: dict
    tokenized: object
    encoded: object
    boundaries: list[int]
    trajectories: list[TrajectoryResult]
    seconds: float
    peak_memory_bytes: int
    mode: str


def source_support(tokenized, text, device):
    """The Rust UTF-8 byte support, padded only for execution to its power-of-two bucket."""
    covers = list(zip(tokenized.raw_start.tolist(), tokenized.raw_end.tolist(), strict=True))
    character_boundaries, cursor = {0}, 0
    for char in text:
        cursor += len(char.encode('utf-8'))
        character_boundaries.add(cursor)
    valid = [[offset for offset in range(end - start + 1) if start + offset in character_boundaries]
             for start, end in covers]
    classes = max(32, max(end - start + 1 for start, end in covers))
    classes = 1 << (classes - 1).bit_length()
    layout = BatchLayout.one_document_per_row([len(tokenized)], len(tokenized), device)
    support = SourceSupport.from_layout(layout, [covers], classes, device, [valid])
    boundaries = sorted({start + offset for (start, _), offsets in zip(covers, valid, strict=True) for offset in offsets})
    return layout, support, covers, boundaries


def provided_pairs(record, support, width, boundaries):
    alias = support.boundary_alias(width)[0]
    raw_ids = {value: index for index, value in enumerate(boundaries)}
    aliases = {}
    for token, byte in (alias >= 0).nonzero().tolist():
        aliases.setdefault(int(alias[token, byte]), []).append(Point(token, byte))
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


class Extractor:
    def __init__(self, model, tokenizer, options: dict, relations=None, retry_observer=None):
        self.model, self.tokenizer, self.options = model, tokenizer, options
        self.relations = relations
        self.retry_observer = retry_observer

    @torch.no_grad()
    def extract_document(self, record, allowed_relations=None, mode='proposed_entities'):
        if hasattr(record, 'record'):
            record = record.record
        if mode not in ('proposed_entities', 'provided_entities'):
            raise ValueError('unknown extraction mode')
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
        if self.relations is None:
            self.relations = self.model.encode_relations(self.model.config['ontology']['relations'], self.tokenizer)
        device = self.model.device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        deadline = self.options.get('deadline')
        tokenized = self.tokenizer.encode(record['text'])
        if not len(tokenized):
            raise ValueError('cannot extract an empty document')
        layout, support, covers, boundaries = source_support(tokenized, record['text'], device)
        input_ids = torch.as_tensor(tokenized.ids, dtype=torch.long, device=device).unsqueeze(0)
        encoded = self.model.encode(input_ids, layout, support, self.relations)
        supplied = None if mode == 'proposed_entities' else [provided_pairs(record, support, len(tokenized) + 1, boundaries)]
        key = DocumentCountKey.from_document(record['source'], record['language'], len(record['text'].encode('utf-8')))
        seed = self.options.get('seed', self.model.config['train']['sampling_seed'])
        trajectories = []
        for trajectory in range(self.model.config['guidance']['readout_trajectories']):
            if deadline is not None and time.monotonic() >= deadline:
                if trajectories:
                    break
                raise TimeoutError('extraction deadline before the first readout')
            process = ReverseProcess(self.model, encoded, [key],
                [random_key(seed, record['id'], record['text'], tuple(allowed_relations), trajectory)],
                [allowed_relations], self.options['max_slots'], self.options['max_calls'], [covers], [boundaries], supplied,
                retry_observer=self.retry_observer)
            steps = []
            while not process.done[0]:
                if deadline is not None and time.monotonic() >= deadline:
                    if not steps:
                        raise TimeoutError('extraction deadline before the first readout')
                    process.exits[0] = 'deadline'
                    break
                step = process.step()[0]
                if deadline is not None and time.monotonic() >= deadline:
                    if not steps:
                        raise TimeoutError('extraction deadline before the first readout')
                    process.exits[0] = 'deadline'
                    break
                # Retain exact first/last frames for D9, not every intermediate circuit workspace.
                if len(steps) > 1:
                    steps[-1].frame = None
                    steps[-1].condition = []
                    steps[-1].keep = None
                steps.append(step)
            trajectories.append(TrajectoryResult(steps[0], steps[-1], steps, process.exits[0]))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
        return DocumentExtraction(record, tokenized, encoded, boundaries, trajectories, elapsed, peak, mode)

    def extract_documents(self, records, allowed_relations=None, mode='proposed_entities'):
        """Document keys do not depend on the batch; no cross-document state or random stream."""
        allowed = [None] * len(records) if allowed_relations is None else allowed_relations
        return [self.extract_document(record, labels, mode) for record, labels in zip(records, allowed, strict=True)]
