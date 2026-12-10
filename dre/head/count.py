"""Missing-fact likelihood and document memory over the forward-thinning posterior.

Extra adaptations to S1/S2: fractional circuit occupancy replaces observed
survivors (H108); document memory and a Fourier count readout predict missing
facts. Legal canvas counts are normalised exactly. The recurrence never enters
the denoiser or circuit. Collision readings are retained until a fit supports
removing them.
"""

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from dre.encoder.rust_weights import copy_tensor
from dre.head.keep import load_linear
from dre.head.memory import DocumentMemory

LANGUAGES = ("ar", "ca", "de", "el", "en", "es", "fr", "hi", "it", "ja", "ko", "nl", "pl", "pt", "ru", "sv", "vi", "zh")
SOURCE_TERMS = ((2.5658692641076377, .8121482078580676, -.015330603530144846),
                (3.4394604315922774, 1.0306011544877407, -.08637255771493926),
                (2.9733204268080007, 1.3617281788779798, 0.), (3.147351227225754, 1.2407167215436288, 0.))
LANGUAGE_TERMS = (-.0023641604914946815, .10505609859977683, .17445664084764015, -.262136262831428,
                  .18843272533364938, .25731758021144824, .024976004695852972, -.5119425988304728,
                  .01728496801432882, .07553758599568842, -.18493460036757564, .05974840430749766,
                  .2340517883407406, .3707071576020317, -.3536956728711419, -.2556996598013642,
                  .05775399253831833, .005450008706419931)


@dataclass
class StateMeasures:
    answer_expected: float = 0.
    occupancy_variance: float = 0.
    opened: float = 0.
    opened_expected: float = 0.
    resolved_expected: float = 0.
    resolved: float = 0.
    unresolved: float = 0.
    slots: float = 0.
    empty_mass: float = 0.


@dataclass
class CountContext:
    level: float = 1.
    call: int = 0
    newborn: tuple[int, int] | None = None

    def at_call(self, level: float, call: int):
        self.level, self.call = level, call


def state_measures(observed, slot_empty, newborn=None):
    first, last = newborn if newborn is not None else (0, 0)
    result = StateMeasures(slots=float(len(observed)), opened=float(last - first))
    for i, held in enumerate(observed):
        empty = min(1., max(0., slot_empty[i])) if i < len(slot_empty) else None
        present = 1 - empty if empty is not None else 0.
        result.empty_mass += empty or 0.
        result.answer_expected += present
        result.occupancy_variance += present * (empty or 0.)
        if first <= i < last:
            result.opened_expected += present
        if all(x is not None for x in held):
            result.resolved += 1
            result.resolved_expected += present
    result.unresolved = result.slots - result.resolved
    return result


def count_scalars(measures: StateMeasures, context: CountContext):
    m = measures
    log = lambda x: math.log1p(max(x, 0.))
    ratio = lambda a, b: a / b if b > 0 else 0.
    return [ratio(m.answer_expected - m.occupancy_variance, m.answer_expected), log(m.occupancy_variance), ratio(m.answer_expected, m.slots),
            log(m.opened), log(m.opened_expected), ratio(m.opened_expected, m.opened), log(m.resolved_expected),
            log(m.resolved), log(m.unresolved), log(m.slots), log(m.empty_mass), context.level, math.log1p(context.call)]


def count_conditioning(tokens, legal_labels, labels, observed, slot_empty, relation_collisions):
    partial = 0.
    for right, empty in enumerate(slot_empty):
        present = 1 - empty
        if present <= 0:
            continue
        for other, previous_empty in zip(observed[:right], slot_empty[:right]):
            matching = 0
            for a, b in zip(observed[right], other):
                if a is not None and b is not None:
                    if a != b:
                        matching = 0
                        break
                    matching += 1
            partial += matching / 5 * present * max(1 - previous_empty, 0.)
    slots = len(slot_empty)
    pairs = slots * (slots - 1) / 2
    return [math.log1p(tokens), max(legal_labels - 1, 0) / (labels - 1) if labels > 1 else 0.,
            relation_collisions / pairs if pairs else 0., partial / slots if slots else 0.]


def count_relation_features(relation, document, documents, no_relation):
    """Flat slot relation probabilities; `documents` is a discarded owner for padding."""
    positive = relation.clone()
    positive[:, no_relation] = 0
    total = relation.new_zeros((documents + 1, relation.shape[-1])).index_add(0, document, positive)
    squares = relation.new_zeros(documents + 1).index_add(0, document, positive.square().sum(-1))
    return relation[:, no_relation], ((total.square().sum(-1) - squares) * .5).clamp_min(0)[:documents]


@dataclass(frozen=True)
class DocumentCountKey:
    source: int | None
    language: int | None
    log_bytes: float

    @classmethod
    def from_document(cls, source: str, language: str, raw_utf8_bytes: int):
        return cls({"redfm": 0, "sredfm": 1, "redocred": 2, "klue": 3, "webred": 3}.get(source),
                   LANGUAGES.index(language) if language in LANGUAGES else None, math.log(max(raw_utf8_bytes, 1)))


@dataclass
class CountLawInput:
    pooled: torch.Tensor  # [1, 2 * pool_heads * hidden + 4]
    scalars: list[float]  # 13 current-state numbers, without previous-call differences
    filled: float
    level: float
    key: DocumentCountKey
    slots: int
    max_slots: int

    def support(self):
        if self.slots > self.max_slots:
            raise ValueError("existing slots exceed the slot limit")
        return self.max_slots - self.slots + 1


@dataclass
class CountRecord:
    inputs: CountLawInput
    target: int | None

    @classmethod
    def capture(cls, inputs, target):
        return cls(replace(inputs, pooled=inputs.pooled.detach()), target)


def count_target(missing: int, fully_labelled: bool, support: int):
    """Partial inventories and counts outside the legal canvas have no label."""
    return missing if fully_labelled and missing < support else None


def missing_count_prior_logits(prior, filled, level, support):
    """NegBin(m; k + n, t * mu/(k+mu)), exact zeros outside legal counts."""
    width = int(support.max())
    before = torch.arange(width - 1, dtype=prior.dtype, device=prior.device).unsqueeze(0)
    mean, dispersion = prior[:, :1], prior[:, 1:]
    log_ratio = F.logsigmoid(mean.log() - dispersion.log())
    log_level = torch.where(level > 0, level, torch.ones_like(level)).log().unsqueeze(-1)
    increments = (dispersion + filled.unsqueeze(-1) + before).log() - (before + 1).log() + log_ratio + log_level
    logits = torch.cat((prior.new_zeros((len(prior), 1)), increments.cumsum(-1)), -1)
    counts = torch.arange(width, device=prior.device).unsqueeze(0)
    outside = (counts >= support.unsqueeze(-1)) | ((level == 0).unsqueeze(-1) & (counts != 0))
    return logits.masked_fill(outside, -torch.inf)


class CountNetwork(nn.Module):
    def __init__(self, hidden: int, pool_heads: int = 4, pooled_width: int = 256,
                 value_dim: int = 64, latent: int = 64, value_width: int = 256):
        super().__init__()
        self.document_memory = DocumentMemory(pooled_width, hidden)
        self.hidden, self.pool_heads, self.value_dim = hidden, pool_heads, value_dim
        self.count_doc_pool = nn.Linear(hidden, pool_heads)
        self.count_slot_pool = nn.Linear(hidden, pool_heads)
        self.count_document = nn.Linear(pool_heads * hidden, pooled_width)
        self.count_slot = nn.Linear(pool_heads * hidden, pooled_width)
        # The two hidden layers are as wide as their actual concatenated read.
        read_width = self.document_memory.input_width + self.document_memory.width
        self.count_readout_first = nn.Linear(read_width, read_width)
        self.count_readout_second = nn.Linear(read_width, read_width)
        self.count_readout_output = nn.Linear(read_width, latent)
        self.count_value_in = nn.Linear(value_dim, value_width)
        self.count_value_out = nn.Linear(value_width, latent)
        self.count_prior_sources = nn.Parameter(torch.tensor(SOURCE_TERMS))
        self.count_prior_languages = nn.Parameter(torch.tensor(LANGUAGE_TERMS))
        self.count_prior_length = nn.Parameter(torch.tensor((6.571259329415561, .7309000592728985, .3541344639073885)))
        nn.init.zeros_(self.count_readout_output.weight)
        nn.init.zeros_(self.count_readout_output.bias)

    def pool(self, values: torch.Tensor, valid: torch.Tensor, *, slots=False):
        """Per-document attention pools; empty slot sets return zero, including padded rows."""
        layer = self.count_slot_pool if slots else self.count_doc_pool
        if values.shape[1] == 0:
            return values.new_zeros((len(values), self.pool_heads * self.hidden))
        scores = layer(values).transpose(1, 2).masked_fill(~valid.unsqueeze(1), -torch.inf)
        any_valid = valid.any(-1).reshape(-1, 1, 1)
        weights = scores.masked_fill(~any_valid, 0).softmax(-1).masked_fill(~valid.unsqueeze(1), 0)
        return (weights @ values).flatten(1)

    def document_count_prior(self, keys):
        source = torch.stack([self.count_prior_sources[k.source] if k.source is not None else self.count_prior_sources.mean(0) for k in keys])
        language = torch.stack([self.count_prior_languages[k.language] if k.language is not None else self.count_prior_languages.mean() for k in keys])
        length = self.count_prior_length
        log_bytes = source.new_tensor([k.log_bytes for k in keys])
        log_mean = source[:, 0] + language + (log_bytes - length[0]) / length[1] * length[2] + source[:, 2]
        return torch.stack((log_mean.exp(), source[:, 1].exp()), -1)

    def memory_inputs(self, inputs):
        pooled = torch.cat([x.pooled for x in inputs])
        p = self.pool_heads * self.hidden
        document, slots = self.count_document(pooled[:, :p]), self.count_slot(pooled[:, p:2*p])
        scalars = pooled.new_tensor([x.scalars + [math.log1p(x.filled)] for x in inputs])
        return self.document_memory.inputs(document, slots, torch.cat((scalars, pooled[:, 2*p:]), -1))

    def read(self, inputs: list[CountLawInput], previous):
        current = self.memory_inputs(inputs)
        memory = self.document_memory.advance_inputs(previous, current)
        pooled = inputs[0].pooled
        filled = pooled.new_tensor([x.filled for x in inputs])
        # The learned clock retains positive levels beyond FP32's smallest value.
        level = torch.tensor([x.level for x in inputs], dtype=torch.float64, device=pooled.device)
        if ((level < 0) | (level > 1)).any():
            raise ValueError("diffusion level must be in [0,1]")
        support = torch.tensor([x.support() for x in inputs], device=pooled.device)
        state = self.count_readout_output(F.gelu(self.count_readout_second(F.gelu(self.count_readout_first(
            torch.cat((memory, current), -1))))))
        channel = torch.arange(self.value_dim, device=pooled.device)
        frequency = 10000. ** ((2 * (channel // 2)).double() / self.value_dim)
        angle = torch.arange(int(support.max()), device=pooled.device).double().unsqueeze(-1) / frequency
        fourier = torch.where(channel % 2 == 0, angle.sin(), angle.cos()).to(pooled.dtype)
        values = self.count_value_out(F.gelu(self.count_value_in(fourier)))
        prior = self.document_count_prior([x.key for x in inputs])
        logits = missing_count_prior_logits(prior, filled, level, support) + state @ values.t()
        return logits.log_softmax(-1), memory

    def forward(self, inputs: list[CountLawInput], previous=None):
        if not inputs:
            return self.count_prior_sources.new_zeros((0, 0))
        if previous is None:
            previous = self.document_memory.initial(len(inputs), inputs[0].pooled.device)
        return self.read(inputs, previous)[0]

    def replay(self, trajectories):
        """Rebuild each executed history with gradient, independently by occurrence."""
        states, losses, labelled = [], [], []
        for records in trajectories:
            state = self.document_memory.initial(1, self.count_prior_sources.device)
            loss, count = state.sum() * 0, 0
            for record in records:
                logs, state = self.read([record.inputs], state)
                if record.target is not None:
                    loss = loss - logs[0, record.target]
                    count += 1
            states.append(state)
            losses.append(loss)
            labelled.append(count)
        return torch.cat(states), torch.stack(losses), labelled

    def load_rust_weights(self, tensors, prefix="denoiser."):
        for name in ("count_doc_pool", "count_slot_pool", "count_document", "count_slot", "count_value_in", "count_value_out"):
            load_linear(getattr(self, name), tensors, prefix + name)
        for name, parameter in self.named_parameters(recurse=False):
            copy_tensor(parameter, tensors, prefix + name)

    def new_parameter_names(self):
        return {name for name, _ in self.named_parameters()
                if name.startswith(("document_memory.", "count_readout_"))}


def retired_rust_count_tensors():
    return {"denoiser." + name for name in ("count_gates", *(f"{layer}.{part}" for layer in
            ("count_first", "count_second", "count_output") for part in ("weight", "bias")))}
