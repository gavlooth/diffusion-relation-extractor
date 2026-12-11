"""The source's span scores and how they enter the pointer scores.

`SpanPrior` (`rust/crates/dre-relations/src/span_prior.rs`, weights `mention_head.*`): an imported interval
scorer over the encoder's final bank. One pre-norm local attention block and one SwiGLU block turn the bank
into span features; every interval `[s, s + o]` of one document with `o < max_width` gets a logit from a
three-layer MLP over (first token, last token, mean of the tokens strictly inside, width embedding). From the
logits it gives

- the band `[B, T, W]`: entry `[b, s, o]` is the logit of the inclusive interval `[s, s + o]`, 0 where no
  interval is scored (`SpanPriorOutput::banded_scores`);
- two token priors `[B, T + 1]`: the log mean of `exp(logit)` over the scored intervals starting (ending) at
  a token, 0 at NONE and padding (`SpanPriorOutput::token_priors`); each endpoint field takes its own learned
  positive multiple of one of them (`RelationExtractor::source_token_priors`).

The circuit reads the interval score at a canonical start key (H135), rather than averaging pair
scores over the starts. The band sets where interval scores are available, not which spans are legal.

Not ported: the Rust interval list, tiling, prefix sums and hand-written backward passes; here the band is
computed densely over `[B, T, W]` with masks, and the first scorer layer is split by input group so that the
`[B, T, W, 3H + E]` feature tensor is never formed (the same linear map).
"""

from dataclasses import dataclass

import math
import torch
from torch import nn
from torch.nn import functional

from dre.encoder.attention import LocalAttention
from dre.encoder.kron_hola import RmsNorm
from dre.encoder.mlp import SwiGlu
from dre.encoder.rust_weights import copy_linear_weight, copy_tensor, tensors_under
from dre.encoder.streams import zero_padding
from dre.layout import BatchLayout

#: Epsilon of both scorer LayerNorms (`SCORER_NORM_EPSILON`, `span_prior.rs`, the imported scorer's setting).
SCORER_NORM_EPSILON = 1e-5
#: Epsilon of the two RmsNorms: Burn's `RmsNormConfig` default, which `SpanPriorConfig::init` uses.
RMS_NORM_EPSILON = 1e-5


@dataclass
class SpanPriorOutput:
    #: `[B, T, W]` interval logits by start and width offset; 0 where no interval is scored.
    band: torch.Tensor
    #: four `[B, T + 1]` endpoint priors in field order subject start, subject end, object start, object end.
    token_priors: list[torch.Tensor]


def masked_log_mean_exp(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`log(mean(exp(scores)))` over the last axis where `valid`; 0 where nothing is valid, with a finite gradient."""
    count = valid.sum(-1)
    some = count > 0
    masked = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
    masked = torch.where(some.unsqueeze(-1), masked, torch.zeros_like(scores))
    mean = torch.logsumexp(masked, -1) - count.clamp_min(1).to(scores.dtype).log()
    return torch.where(some, mean, torch.zeros_like(mean))


class SpanPrior(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, feedforward_hidden: int, scorer_width: int,
                 width_embedding: int, max_width: int, attention_radius: int):
        super().__init__()
        if max_width <= 0:
            raise ValueError("the span band needs a positive width")
        self.hidden, self.max_width = hidden, max_width
        self.attention_norm = RmsNorm(hidden, RMS_NORM_EPSILON)
        self.attention = LocalAttention(hidden, heads, head_dim, attention_radius)
        self.feedforward_norm = RmsNorm(hidden, RMS_NORM_EPSILON)
        self.feedforward = SwiGlu(hidden, feedforward_hidden)
        self.width_embedding = nn.Embedding(max_width, width_embedding)
        self.first = nn.Linear(3 * hidden + width_embedding, scorer_width)
        self.first_norm = nn.LayerNorm(scorer_width, eps=SCORER_NORM_EPSILON)
        self.second = nn.Linear(scorer_width, scorer_width)
        self.second_norm = nn.LayerNorm(scorer_width, eps=SCORER_NORM_EPSILON)
        self.output = nn.Linear(scorer_width, 1)
        # Raw strengths; each endpoint's multiplier is softplus of its own (start at softplus = 0.1).
        start = math.log(math.expm1(0.1))
        self.prior_strengths = nn.Parameter(torch.full((4,), start))

    @classmethod
    def from_rust(cls, config: dict) -> "SpanPrior":
        """From a snapshot's `config.json` (`span_prior` and `local_attention_radius`)."""
        settings = config["span_prior"]
        return cls(settings["source_hidden"], settings["heads"], settings["head_dim"], settings["feedforward_hidden"],
                   settings["scorer_width"], settings["width_embedding"], settings["max_width"],
                   config["local_attention_radius"])

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        """From `weights("mention_head.")`."""
        copy_tensor(self.attention_norm.gamma, tensors, "attention_norm.gamma")
        self.attention.load_rust(tensors_under(tensors, "attention."))
        copy_tensor(self.feedforward_norm.gamma, tensors, "feedforward_norm.gamma")
        self.feedforward.load_rust(tensors_under(tensors, "feedforward."))
        copy_tensor(self.width_embedding.weight, tensors, "width_embedding.weight")
        for name in ("first", "second", "output"):
            copy_linear_weight(getattr(self, name), tensors, f"{name}.weight")
            copy_tensor(getattr(self, name).bias, tensors, f"{name}.bias")
        for name in ("first_norm", "second_norm"):
            copy_tensor(getattr(self, name).weight, tensors, f"{name}.gamma")
            copy_tensor(getattr(self, name).bias, tensors, f"{name}.beta")
        names = ("start_prior_strength", "end_prior_strength", "object_start_prior_strength", "object_end_prior_strength")
        for field, name in enumerate(names):
            copy_tensor(self.prior_strengths[field:field + 1], tensors, name)

    def source_features(self, h_final: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """The pre-norm attention and feedforward residual blocks over the bank; padding selected to 0."""
        source = zero_padding(h_final, layout)
        source = zero_padding(source + self.attention(self.attention_norm(source), layout), layout)
        return zero_padding(source + self.feedforward(self.feedforward_norm(source), layout), layout)

    def interval_valid(self, layout: BatchLayout) -> torch.Tensor:
        """`[B, T, W]`: `[s, s + o]` lies in one document (padding starts have none)."""
        offsets = torch.arange(self.max_width, device=layout.doc_end.device)
        positions = torch.arange(layout.tokens, device=layout.doc_end.device)
        return layout.valid.bool() & ((positions[None, :, None] + offsets) <= layout.doc_end.unsqueeze(-1))

    def band_logits(self, source: torch.Tensor) -> torch.Tensor:
        """`[B, T, W]` logits of every `[s, s + o]` (meaningful only where `interval_valid`)."""
        batch, tokens, hidden = source.shape
        width = self.max_width
        weight = self.first.weight  # [F, 3H + E]: first token, last token, interior mean, width embedding
        first_part, last_part, inner_part = (source @ weight[:, k * hidden:(k + 1) * hidden].T for k in range(3))
        width_part = self.width_embedding.weight @ weight[:, 3 * hidden:].T  # [W, F]

        def by_offset(values):  # [B, T, F] -> [B, T, W, F], entry [s, o] = values[s + o] (0 past the row)
            padded = functional.pad(values, (0, 0, 0, width - 1))
            return padded.unfold(1, width, 1).transpose(-1, -2)

        last = by_offset(last_part)
        inner = by_offset(inner_part)
        inner = inner.masked_fill((torch.arange(width, device=source.device) == 0)[None, None, :, None], 0.0)
        # Sum of the tokens s + 1 .. s + o - 1, over max(o - 1, 1).
        denominator = (torch.arange(width, device=source.device, dtype=source.dtype) - 1).clamp_min(1)
        inside = (inner.cumsum(2) - inner) / denominator[None, None, :, None]
        layer = first_part.unsqueeze(2) + last + inside + width_part + self.first.bias
        layer = self.first_norm(functional.gelu(layer))
        layer = self.second_norm(functional.gelu(self.second(layer)))
        return self.output(layer).squeeze(-1)

    def forward(self, h_final: torch.Tensor, layout: BatchLayout) -> SpanPriorOutput:
        valid = self.interval_valid(layout)
        logits = self.band_logits(self.source_features(h_final, layout))
        band = torch.where(valid, logits, torch.zeros_like(logits))
        width = self.max_width
        # Intervals ending at token t: [t - o, t], entry [t, o] = logits[t - o, o].
        tokens = layout.tokens
        starts = torch.arange(tokens, device=logits.device)[:, None] - torch.arange(width, device=logits.device)
        reachable = starts >= 0
        index = starts.clamp_min(0)
        ending = logits[:, index, torch.arange(width, device=logits.device)]
        ending_valid = valid[:, index, torch.arange(width, device=logits.device)] & reachable
        none = logits.new_zeros(logits.shape[0], 1)
        start_prior = torch.cat([masked_log_mean_exp(logits, valid), none], 1)
        end_prior = torch.cat([masked_log_mean_exp(ending, ending_valid), none], 1)
        strengths = functional.softplus(self.prior_strengths)
        priors = [start_prior, end_prior, start_prior, end_prior]
        return SpanPriorOutput(band, [prior * strengths[field] for field, prior in enumerate(priors)])


class SpanBand(nn.Module):
    """H135's learned score for spans wider than the scored band, one per role."""

    def __init__(self):
        super().__init__()
        self.tail = nn.Parameter(torch.zeros(2))
