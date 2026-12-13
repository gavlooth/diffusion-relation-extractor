"""The trained source encoder, relation definitions, denoiser, and exact circuit.

The source cache is independent of slot births. Annotation fields, never source
values, are the changing state (D1–D3). The head's Grassmann layer is deliberately
absent; snapshot 12400 is used as a warm start without that layer.
"""

from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
import math
from pathlib import Path

import torch
from torch import nn

from dre.circuit.call import ChainCall
from dre.circuit.circuit import ChainCircuit, ChainDocument, HeadOutputs, endpoints_to_rows, to_rows
from dre.circuit.evidence import ChainEvidence, Point, Points, Values
from dre.circuit.log_space import log_sum
from dre.circuit.queries import canonical_marginals, condition_pass, keyed_posterior, relation_posterior
from dre.encoder.encoder import Encoder, EncoderBankProjection, EncoderSettings, retired_rust_encoder_tensors
from dre.encoder.rust_weights import copy_tensor, tensors_under
from dre.head.actions import ActionValues
from dre.head.clock import LevelClock
from dre.head.count import (CountContext, CountLawInput, CountNetwork, DocumentCountKey,
                            count_conditioning, count_scalars, retired_rust_count_tensors, state_measures)
from dre.head.denoiser import Denoiser, DenoiserCall, TextBanks
from dre.head.expand_weights import expand_weights, keep_document_memory_columns, upgrade_decision_inputs
from dre.head.keep import KEEP_PAIR_INPUT_WEIGHT, KeepNetwork, add_pair_input_weights, migrate_keep_tensors
from dre.head.linker import SameEntityLinker
from dre.head.pointer import PointerHead, position_features
from dre.head.revealed_endpoints import RevealedEndpointCache
from dre.head.relation import GateScores, RelationDefinitionPool, RelationScores, encode_relation_definitions
from dre.head.revision import RevisionNetwork
from dre.head.span import SpanBand, SpanPrior, SpanPriorOutput
from dre.head.state import FieldState, SlotLayout, SoftMask, SourceSupport
from dre.layout import BatchLayout


AVERAGED_SPAN_PARAMETERS = {"span_band.strength", "span_band.before", "span_band.wide"}
KEEP_SCORE_WEIGHT = "keep." + KEEP_PAIR_INPUT_WEIGHT


@dataclass
class LoadReport:
    used: tuple[str, ...]
    ignored: tuple[str, ...]
    filled: tuple[str, ...]
    initialized: tuple[str, ...]


@dataclass
class EncodedSource:
    h_early: torch.Tensor
    h_final: torch.Tensor
    layout: BatchLayout
    support: SourceSupport
    relations: torch.Tensor
    banks: TextBanks
    source_values: torch.Tensor
    span_prior: SpanPriorOutput
    byte_outside: torch.Tensor
    start_byte_outside: torch.Tensor
    offset_features: torch.Tensor
    count_pool: torch.Tensor
    boundary_alias: torch.Tensor
    boundary_alias_host: list
    boundary_points: list[dict[int, tuple[Point, ...]]]
    revealed_endpoints: RevealedEndpointCache


@dataclass
class FieldLaws:
    relation: torch.Tensor
    endpoints: torch.Tensor
    aliases: torch.Tensor
    end_key: torch.Tensor
    end_estimated: torch.Tensor
    positive: torch.Tensor  # [B,Q], log mass of a positive relation

    def conditional_ends(self, rows, slots, inactive):
        """Read one already requested end row per role, without the EMPTY branch."""
        law = self.endpoints[rows, slots, 1::2]
        return law.masked_fill(torch.arange(law.shape[-1], device=law.device) == inactive[:, None, None], -torch.inf)


@dataclass
class ModelCall:
    circuit: ChainCall
    core: DenoiserCall
    heads: HeadOutputs
    documents: list[ChainDocument]
    state: FieldState
    slots: SlotLayout
    encoded: EncodedSource

    @property
    def hidden(self):
        return self.core.slot_vectors

    @cached_property
    def observations(self):
        """One host read for object evidence and the host-side policy addresses."""
        state = self.state
        if state.values.device.type == 'cpu':
            return state.values, state.supplied
        values, supplied = torch.stack((state.values, state.supplied), -1).cpu().unbind(-1)
        return values, supplied.bool()

    def evidence(self, state=None):
        """Canonical held values to exact compact circuit events, including all aliases."""
        values = (self.observations[0] if state is None else state.values).tolist()
        counts = [len(points) - 1 for points in self.encoded.boundary_points]
        result = []
        for d, document in enumerate(self.documents):
            own = ChainEvidence.hidden(len(document.slots))
            points = self.encoded.boundary_points[d]
            for k, slot in enumerate(document.slots):
                for field, value in enumerate(values[document.row][slot]):
                    if value >= 0:
                        if field == 0:
                            own.fields[k][field] = Values((value,))
                        elif value == counts[d] + 1:
                            own.fields[k][field] = Values((self.circuit.classes(field),))
                        else:
                            own.fields[k][field] = Points(tuple(points[value]))
            result.append(own)
        return result

    def field_laws(self, pass_, *, start_keys=None, generator=None):
        """Exact relation and start laws, plus only the requested conditional end laws."""
        law = keyed_posterior(pass_, start_keys, generator)
        support, layout = self.encoded.support, self.encoded.layout
        largest = max(map(len, self.encoded.boundary_points))
        empty = self.circuit.no_relation
        # Project the conditional end rows before restoring their positive mass.
        # A very small positive mass could otherwise erase the end law's contrasts.
        canonical = canonical_marginals(replace(law, end_key=None), self.encoded.boundary_alias, largest, empty)
        # Move the rectangular inactive column to each document's local ID.
        endpoints = torch.stack(canonical.log_endpoints, -2)
        inactive_at = (support.boundary_counts + 1)[:, None, None, None].expand(*endpoints.shape[:-1], 1)
        inactive = endpoints[..., -1:].clone()
        endpoints[..., -1] = -torch.inf
        endpoints.scatter_(-1, inactive_at, inactive)
        b, q = self.slots.slot_valid.shape
        relation = to_rows(law.log_relation, self.documents, b, q, -torch.inf)
        endpoints = to_rows(endpoints, self.documents, b, q, -torch.inf)
        aliases = endpoints_to_rows(torch.stack(canonical.log_aliases, -2), self.documents, b, q,
                                    layout.tokens + 1, -torch.inf).transpose(2, 3)
        end_key = to_rows(law.end_key, self.documents, b, q, -1)
        end_estimated = to_rows(law.end_estimated, self.documents, b, q, False)
        if start_keys is not None:
            # An explicitly requested key from a draw is still an estimate where the start was hidden.
            end_estimated |= (end_key >= 0) & ~self.state.revealed[..., 1::2]
        positive = relation.clone()
        positive[..., empty] = -torch.inf
        return FieldLaws(relation, endpoints, aliases, end_key, end_estimated, log_sum(positive, -1))

    def soft_mask(self, laws):
        return SoftMask.from_marginals(laws.relation, laws.aliases, laws.endpoints, self.encoded.support, self.slots,
                                       self.encoded.offset_features, self.encoded.source_values,
                                       end_key=laws.end_key, end_estimated=laws.end_estimated, positive_log=laws.positive)


class RelationExtractor(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        settings = EncoderSettings.from_rust(config)
        head = config['denoiser']
        hidden = head['hidden']
        self.no_relation = config['ontology']['labels'].index(config['ontology']['no_relation'])
        self.encoder = Encoder(settings)
        self.encoder_bank_projection = EncoderBankProjection(settings.width, hidden)
        self.relation_definitions = RelationDefinitionPool(hidden)
        self.denoiser = Denoiser(hidden, head['heads'], head['head_dim'], head['graph_hidden'])
        self.pointer = PointerHead(hidden)
        self.relation = RelationScores(hidden)
        self.gates = GateScores(hidden, head['gate_groups'])
        self.span_band = SpanBand()
        self.chain_circuit = ChainCircuit(hidden, head['circuit_states'], head['gate_groups'])
        self.mention_head = SpanPrior.from_rust(config)
        self.same_entity_linker = SameEntityLinker(hidden)
        self.keep = KeepNetwork(hidden)
        self.count = CountNetwork(hidden)
        self.revision = RevisionNetwork(hidden, self.keep.width, self.document_memory.width)
        self.level_clock = LevelClock(self.document_memory.width, self.document_memory.raw_read_width)
        self.actions = ActionValues(self.document_memory.width, self.document_memory.raw_read_width, self.keep.width)

    @property
    def device(self):
        return self.pointer.none.device

    @property
    def document_memory(self):
        return self.count.document_memory

    def checkpoint_keep_upgrade(self, tensors):
        """Warm-start new keep inputs and the three decisions of a legacy five-field head."""
        bias = tensors.get("keep.decision_output.bias")
        paired = migrate_keep_tensors(tensors) if bias is not None and bias.shape == (5,) else {}
        scores = tensors.get(KEEP_SCORE_WEIGHT)
        if scores is not None and scores.shape[-1] + 2 == self.get_parameter(KEEP_SCORE_WEIGHT).shape[-1]:
            paired[KEEP_SCORE_WEIGHT] = add_pair_input_weights(scores)
        for name, value in paired.items():
            if value.shape != self.get_parameter(name).shape:
                raise ValueError(f"the pointer-pair keep warm start has a different shape: {name}")
        return paired

    def fresh_decision_tensors(self):
        """Fresh clock, stop and revision weights from the sampling seed, so that extraction and a
        resumed run draw the same values for tensors a checkpoint cannot supply."""
        width, read, keep = self.document_memory.width, self.document_memory.raw_read_width, self.keep.width
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.config["train"]["sampling_seed"])
            modules = (("level_clock.", LevelClock(width, read)), ("actions.", ActionValues(width, read, keep)),
                       ("revision.", RevisionNetwork(self.revision.hidden, keep, width)))
            return {prefix + name: value for prefix, module in modules for name, value in module.state_dict().items()}

    def prepare_checkpoint_weights(self, tensors):
        """Validate and translate the full checkpoint before loading any weights."""
        expected = self.state_dict()
        fresh = self.checkpoint_keep_upgrade(tensors)
        obsolete = AVERAGED_SPAN_PARAMETERS & tensors.keys()
        if obsolete == AVERAGED_SPAN_PARAMETERS and "span_band.tail" not in tensors:
            fresh["span_band.tail"] = torch.zeros_like(self.span_band.tail)
        renamed = {}
        prepared = copy(tensors)
        if "span_band.tail" in fresh:
            for name in obsolete:
                del prepared[name]
        recurrent_names = {name for name in expected if name.startswith((
            "actions.readout.recurrent.", "actions.readout.next_level_lift.",
        ))}
        expanded = "level_clock.readout.norm.weight" in tensors
        if expanded:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.config["train"]["sampling_seed"])
                fresh.update(expand_weights(tensors, expected))
                width, current = self.document_memory.width, self.document_memory.raw_read_width
                clock = LevelClock(width, current)
                actions = ActionValues(width, current, self.keep.width)
            for prefix, module in (("level_clock.", clock), ("actions.", actions)):
                source = ("trajectory_stop." if prefix == "actions." and
                          "trajectory_stop.readout.norm.weight" in tensors else prefix)
                for layer in ["norm", *(f"scalar_lifts.{i}" for i in range(12))]:
                    for part in ("weight", "bias"):
                        name = source + "readout." + layer + "." + part
                        shape = (width, 1) if part == "weight" and layer != "norm" else (width,)
                        if name not in prepared or prepared.pop(name).shape != shape:
                            raise ValueError(f"incomplete previous decision inputs: {name}")
                for name, value in module.state_dict().items():
                    if name.startswith(("readout.scalar_groups.", "readout.law_lift.", "readout.slot_query.")):
                        if source + name in prepared:
                            raise ValueError("the checkpoint mixes decision layouts")
                        fresh[prefix + name] = value
                        prepared[source + name] = value
            for name, layer in (("level_clock.readout.first.weight", clock.readout.first.weight),
                                ("actions.readout.recurrent.weight_ih", actions.readout.recurrent.weight_ih)):
                if name.startswith("actions.") and not recurrent_names & tensors.keys():
                    continue
                if name not in tensors or tensors[name].shape != (layer.shape[0], width):
                    raise ValueError(f"invalid previous decision matrix: {name}")
                fresh[name] = keep_document_memory_columns(tensors[name], layer.shape, width)
        if not recurrent_names & tensors.keys():
            prior_stop = any(name.startswith("trajectory_stop.") for name in tensors)
            prefix = "trajectory_stop." if prior_stop else "actions."
            prior_readout = prefix + "readout."
            fresh_actions = recurrent_names | {"actions.readout.output.weight"}
            retained = {name for name in expected if name.startswith("actions.")} - fresh_actions
            old_readout = {prefix + name.removeprefix("actions.") for name in retained}
            retired = {prior_readout + name for name in (
                "first.weight", "first.bias", "second.weight", "second.bias", "output.weight",
            )}
            if not prior_stop:
                retired.update("actions." + name for name in (
                    "count_basis.0.weight", "count_basis.0.bias", "count_basis.2.weight", "count_basis.2.bias",
                    "posterior_lift.weight", "posterior_lift.bias", "count_coefficients.weight",
                    "count_coefficients.bias", "local_coefficients.weight", "local_coefficients.bias",
                ))
                retired.update({"level_clock.opening_lift.weight", "level_clock.opening_lift.bias"})
            prior_actions = {name for name in prepared if name.startswith((
                "trajectory_stop.", "actions.", "level_clock.opening_lift.",
            ))}
            if prior_actions != old_readout | retired:
                raise ValueError("the checkpoint mixes action layouts or lacks the complete prior action readout")
            for name in retired:
                del prepared[name]
            if prior_stop:
                renamed = {prefix + name.removeprefix("actions."): name for name in retained}
                for old, new in renamed.items():
                    prepared[new] = prepared.pop(old)
                renamed = {old: new for old, new in renamed.items() if old in tensors}
            # Use identical fresh weights for extraction and resume, independent of other draws.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.config["train"]["sampling_seed"])
                initialized = ActionValues(self.document_memory.width, self.document_memory.raw_read_width, self.keep.width).state_dict()
            fresh.update({name: initialized[name.removeprefix("actions.")] for name in fresh_actions})
        prepared.update(fresh)
        fresh.update(upgrade_decision_inputs(prepared, expected, self.document_memory.width,
                                             self.fresh_decision_tensors))
        if prepared.keys() != expected.keys():
            missing = sorted(expected.keys() - prepared.keys())
            unknown = sorted(prepared.keys() - expected.keys())
            raise ValueError(f"checkpoint parameter inventory differs: missing={missing}, unknown={unknown}")
        for name, value in prepared.items():
            if value.shape != expected[name].shape:
                raise ValueError(f"checkpoint tensor has a different shape: {name}")
        return prepared, renamed, fresh.keys()

    def load_checkpoint_weights(self, tensors):
        """Strictly load current weights or translate a complete legacy layout."""
        tensors, _, fresh = self.prepare_checkpoint_weights(tensors)
        self.load_state_dict(tensors)
        return tuple(sorted(fresh))

    def load_rust(self, tensors: dict[str, torch.Tensor] | str | Path) -> LoadReport:
        """Load retained Rust weights; report inserted blocks and replacement operators as initialized."""
        if isinstance(tensors, (str, Path)):
            from safetensors.torch import load_file
            tensors = load_file(str(tensors), device='cpu')
        retired = retired_rust_encoder_tensors(self.config) | {"denoiser.relay_readout.weight", "denoiser.relay_readout.bias"}
        retired.update({"denoiser.keep_network.reopen_output.weight", "denoiser.keep_network.reopen_output.bias"})
        retired.update(retired_rust_count_tensors())
        retired.update('denoiser.' + name for name in
                       ('span_pair_strength', 'span_pair_oob_before', 'span_pair_oob_wide'))
        retired.update("denoiser.grassmann_flow." + name for name in (
            "delta_ridge", "init_skew", "norm.gamma", "retract_step", "subspace_bias", "subspace_temp",
            *(f"{layer}.{part}" for layer in ("key_proj", "output", "query_proj", "value_proj", "write_gate")
              for part in ("weight", "bias")),
        ))
        ignored = retired.intersection(tensors)
        if empty := sorted(name for name, value in tensors.items() if not value.numel() and name not in ignored):
            raise ValueError(f'empty retained snapshot tensors: {empty}')
        tensors = {name: value for name, value in tensors.items() if name not in ignored}
        initialized = {"encoder." + name for name in self.encoder.new_parameter_names()}
        initialized.add("keep.other_slots_query.weight")
        initialized.update("revision." + name for name, _ in self.revision.named_parameters())
        linker_initialized = {"same_entity_linker." + name for name in self.same_entity_linker.new_parameter_names()}
        initialized.update(linker_initialized)
        initialized.update("count." + name for name in self.count.new_parameter_names())
        initialized.update(name for name, _ in self.named_parameters() if name.startswith(('level_clock.', 'actions.')))
        before = {name: p._version for name, p in self.named_parameters()}
        used = set()

        def load(module, prefix):
            own = tensors_under(tensors, prefix)
            module.load_rust(own)
            used.update(prefix + name for name in own)

        load(self.encoder, 'encoder.')
        load(self.encoder_bank_projection, 'encoder_bank_projection.')
        load(self.relation_definitions, 'relation_definition_')
        field_initialized = {"denoiser.field_query." + name
                             for name in self.denoiser.field_query.new_parameter_names()}
        initialized.update(field_initialized)
        # FieldQuery's original tensor names are flat; take its exact declared names through its loader.
        score_roots = ('pointer_head.', 'relation_head.', 'gate_head.', 'chain_circuit.', 'keep_network.', 'count_', 'span_pair_')
        core = {name[len('denoiser.'):]: value for name, value in tensors.items()
                if name.startswith('denoiser.')
                and not name[len('denoiser.'):].startswith(score_roots)}
        self.denoiser.load_rust(core)
        used.update('denoiser.' + name for name in core)
        load(self.pointer, 'denoiser.pointer_head.')
        load(self.relation, 'denoiser.relation_head.')
        load(self.gates, 'denoiser.gate_head.')
        circuit_prefix = 'denoiser.chain_circuit.'
        circuit = tensors_under(tensors, circuit_prefix)
        if 'tail_offset' in circuit:
            copy_tensor(self.span_band.tail, circuit, 'tail_offset')
            del circuit['tail_offset']
            used.add(circuit_prefix + 'tail_offset')
        else:
            initialized.add('span_band.tail')
        self.chain_circuit.load_rust(circuit)
        used.update(circuit_prefix + name for name in circuit)
        load(self.mention_head, 'mention_head.')
        load(self.same_entity_linker, 'same_entity_linker.')
        keep_shrinkage = self.keep.load_rust_weights(tensors)
        used.update(name for name in tensors if name.startswith('denoiser.keep_network.'))
        self.count.load_rust_weights(tensors)
        used.update(name for name in tensors if name.startswith('denoiser.count_'))
        extra = set(tensors) - used
        # The linker's new connections and exponents are initialized by its loader, not copied.
        missing = {name for name, p in self.named_parameters() if p._version == before[name]} | linker_initialized
        unexpectedly_filled = initialized - missing - field_initialized
        if extra or missing - initialized or unexpectedly_filled:
            raise ValueError(f'weight coverage differs: unused={sorted(extra)}, unfilled={sorted(missing - initialized)}, '
                             f'unexpectedly filled={sorted(unexpectedly_filled)}')
        filled = dict((name, p) for name, p in self.named_parameters() if name not in initialized)
        if (sum(tensors[name].numel() for name in used) + self.denoiser.field_query.embedded_parameter_growth()
                - keep_shrinkage
                != sum(p.numel() for p in filled.values())):
            raise ValueError('snapshot and retained model parameter counts differ')
        return LoadReport(tuple(sorted(used)), tuple(sorted(ignored)), tuple(filled), tuple(sorted(initialized)))

    def encode_relations(self, definitions, tokenizer):
        return encode_relation_definitions(self.encoder, self.encoder_bank_projection, self.relation_definitions,
                                           definitions, tokenizer, min(self.encoder.max_tokens, 512), self.device)

    def encode(self, input_ids, layout, support, relations):
        raw = self.encoder_bank_projection(self.encoder(input_ids, layout))
        return self.prepare_encoded(raw.h_early, raw.h_final, layout, support, relations)

    def prepare_encoded(self, h_early, h_final, layout, support, relations):
        """Prepare projected banks, including rows unpacked by the training batch reader."""
        banks = self.denoiser.prepare(h_early, h_final, layout)
        values = self.pointer.source_values(h_final, layout)
        priors = self.mention_head(h_final, layout)
        offset = position_features(support.byte_classes, h_final.shape[-1], h_final.dtype, self.device)
        pooled = []
        for row, first, last in zip(layout.document_rows.tolist(), layout.document_start.tolist(), layout.document_end.tolist(), strict=True):
            items = h_final[row, first:last + 1].unsqueeze(0)
            pooled.append(self.count.pool(items, torch.ones(items.shape[:2], dtype=torch.bool, device=self.device)))
        width = max((last - first + 2 for first, last in zip(layout.document_start.tolist(), layout.document_end.tolist())), default=1)
        alias = support.boundary_alias(width)
        alias_host = alias.cpu().tolist()
        boundary_points = []
        for document in alias_host:
            points = {}
            for token, offsets in enumerate(document):
                for byte, boundary in enumerate(offsets):
                    if boundary >= 0:
                        points.setdefault(boundary, []).append(Point(token, byte))
            boundary_points.append({boundary: tuple(values) for boundary, values in points.items()})
        return EncodedSource(h_early, h_final, layout, support, relations, banks,
                             values, priors, support.byte_outside(layout), support.byte_outside(layout, starts_only=True),
                             offset, torch.cat(pooled), alias, alias_host, boundary_points,
                             RevealedEndpointCache(values, offset, support.endpoint_aliases))


    def denoise(self, encoded: EncodedSource, state: FieldState, slots: SlotLayout, relation_legal):
        core = self.denoiser(state, slots, encoded.banks, encoded.support, encoded.relations,
                             encoded.source_values, encoded.offset_features, self.pointer.masks, self.no_relation,
                             endpoint_cache=encoded.revealed_endpoints)
        token, byte, source, values, _ = self.pointer(core.slot_vectors, encoded.h_final, encoded.layout,
            slots.slot_document, core.start_embeddings, tuple(x.to(core.slot_vectors.dtype) for x in core.start_revealed),
            core.start_token_revealed, encoded.byte_outside, encoded.span_prior.token_priors,
            start_byte_outside=encoded.start_byte_outside)
        end_priors = encoded.span_prior.token_priors[1::2]
        band = encoded.span_prior.band[..., :encoded.layout.tokens]
        relation = self.relation(core.slot_vectors, encoded.relations, relation_legal)
        transition, initial = self.gates(core.slot_vectors)
        max_boundary = max(map(len, encoded.boundary_points)) + 1
        endpoint_legal = torch.arange(max_boundary, device=self.device).reshape(1, 1, 1, -1) <= encoded.support.boundary_counts[
            slots.document_index.clamp_min(0)].reshape(*slots.slot_valid.shape, 1, 1)
        endpoint_legal = endpoint_legal.expand(-1, -1, 4, -1)
        relation_soft, canonical = self.denoiser.evidence_factors(state, core, relation_legal, endpoint_legal, self.no_relation)
        heads = HeadOutputs(encoded.relations, relation, token, byte, source, transition, initial, self.no_relation,
                            relation_soft, canonical, end_band=band, end_prior=torch.stack(end_priors, dim=1),
                            end_tail=self.span_band.tail,
                            end_strength=torch.nn.functional.softplus(self.mention_head.prior_strengths[1::2]),
                            end_feedback_key=None if state.soft is None else state.soft.end_key)
        if slots.prefix_counts is not None:
            documents = [ChainDocument(row, 0, length - 1, tuple(range(count)))
                         for row, ((length,), count) in enumerate(zip(
                             encoded.layout.documents_per_row, slots.prefix_counts, strict=True))]
        else:
            documents = []
            for d, (row, first, last) in enumerate(zip(encoded.layout.document_rows.tolist(),
                    encoded.layout.document_start.tolist(), encoded.layout.document_end.tolist(), strict=True)):
                own = (slots.document_index[row] == d).nonzero().flatten().tolist()
                documents.append(ChainDocument(row, first, last, tuple(own)))
        if slots.slot_valid.shape[1]:
            circuit = self.chain_circuit.call(heads, values, encoded.byte_outside, documents, core.slot_vectors,
                encoded.boundary_alias, boundary_alias_host=encoded.boundary_alias_host)
        else:
            d, width, c = len(documents), max(x.length for x in documents) + 1, encoded.support.byte_classes
            tables = self.chain_circuit.tables(values, encoded.relations, documents)
            circuit = ChainCall([0] * d, [relation.new_empty(d, 0, encoded.relations.shape[0])] +
                [relation.new_empty(d, 0, width) for _ in range(4)], tables,
                relation.new_empty(d, 0, 5, self.chain_circuit.gate_groups, self.chain_circuit.gate_groups),
                relation.new_zeros(d, self.chain_circuit.states), self.chain_circuit.initial.detach(),
                self.chain_circuit.transition.detach(), self.chain_circuit.gate_groups, self.no_relation,
                relation.new_empty(4, d, 0, c), relation.new_zeros(d, width, c),
                torch.ones(d, width, c, dtype=torch.bool, device=self.device),
                canonical_alias=encoded.boundary_alias, canonical_alias_host=encoded.boundary_alias_host)
        return ModelCall(circuit, core, heads, documents, state, slots, encoded)

    def count_inputs(self, frame: ModelCall, keys: list[DocumentCountKey], contexts: list[CountContext],
                     max_slots: int, legal_counts: list[int], pass_=None):
        """The same pre-opening count features in extraction and own-trajectory training."""
        if any(frame.circuit.counts):
            pass_ = condition_pass(frame.circuit, frame.evidence()) if pass_ is None else pass_
            relation = relation_posterior(pass_).exp()
        else:
            relation = frame.hidden.new_empty(len(frame.documents), 0, frame.encoded.relations.shape[0])
        inputs, measures = [], []
        width = relation.shape[1]
        values = frame.state.values
        if frame.slots.prefix_counts is None:
            at = [[doc.row * values.shape[1] + slot for slot in doc.slots] + [0] * (width - len(doc.slots))
                  for doc in frame.documents]
            grouped = values.flatten(0, 1)[torch.tensor(at, device=self.device, dtype=torch.long)]
        else:
            grouped = values
        sizes = frame.circuit.counts
        valid = torch.arange(width, device=self.device) < torch.tensor(sizes, device=self.device)[:, None]
        reads = count_conditioning(relation, grouped, self.no_relation, valid).tolist()
        observed = frame.observations[0].tolist()
        labels = frame.encoded.relations.shape[0]
        for d, (document, key, context) in enumerate(zip(frame.documents, keys, contexts, strict=True)):
            held = [[None if v < 0 else v for v in observed[document.row][q]] for q in document.slots]
            count = sizes[d]
            empty = reads[d][:count]
            measured = state_measures(held, empty, context.newborn)
            collisions, partial = reads[d][-2:]
            pairs = count * (count - 1) / 2
            extra = [math.log1p(document.length), max(legal_counts[d] - 1, 0) / (labels - 1) if labels > 1 else 0.,
                     collisions / pairs if pairs else 0., partial / count if count else 0.]
            hidden = frame.hidden[document.row, :count].unsqueeze(0) if frame.slots.prefix_counts is not None else (
                frame.hidden[document.row, list(document.slots)].unsqueeze(0))
            pooled = self.count.pool(hidden, torch.ones(hidden.shape[:2], dtype=torch.bool, device=self.device), slots=True)
            pooled = torch.cat((frame.encoded.count_pool[d:d + 1], pooled, hidden.new_tensor([extra])), -1)
            inputs.append(CountLawInput(pooled, count_scalars(measured, context), measured.answer_expected,
                                       context.level, key, len(held), max_slots))
            measures.append(measured)
        return inputs, measures
