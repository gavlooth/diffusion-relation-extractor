"""Learned keeps for the relation and the two role pairs, with one recurrent slot memory.

Architectural deviation from S2 Algorithm 3: a recurrent network and a learned
set check replace the paper's fixed dependence cut. Its state never enters the
circuit, and its inputs are detached from the denoiser.
"""

from dataclasses import dataclass
from functools import cached_property
import math

import torch
from torch import nn
import torch.nn.functional as F

from dre.encoder.kron_hola import RmsNorm
from dre.encoder.rust_weights import copy_linear_weight, copy_tensor

KEEP_KINDS = (("flags", 17), ("drawn_log_probabilities", 12),
              ("law_summaries", 17), ("lengths_counts_level", 6), ("joint_evidence", 5))
KEEP_SCALARS = sum(width for _, width in KEEP_KINDS)
KEEP_HOST_BEFORE = sum(width for _, width in KEEP_KINDS[:2])
KEEP_HOST_AFTER = 11
KEEP_WIDTH = 512
KEEP_DIGEST = 1024
KEEP_SCALAR_WIDTH = 256
LOG_FLOOR = math.log(torch.finfo(torch.float32).tiny)
KEEP_FIELDS = ((0,), (1, 2), (3, 4))
KEEP_UNITS = len(KEEP_FIELDS)


def migrate_keep_tensors(tensors, prefix="keep."):
    """Warm-start three unit heads from a native five-field keep network."""
    weight, bias, sets = (prefix + name for name in
                          ("decision_output.weight", "decision_output.bias", "set_check_first.weight"))
    width = tensors[weight].shape[-1]
    if (tensors[weight].shape != (5, width) or tensors[bias].shape != (5,)
            or tensors[sets].shape != (width, width + 5)):
        raise ValueError("the five-field keep tensors have incompatible shapes")
    # Keep the relation and earlier (start) decisions; sum the columns of a
    # pair so the old set check sees exactly the same masks for full pairs.
    masks = tensors[sets][..., -5:]
    paired = torch.stack((masks[..., 0], masks[..., 1] + masks[..., 2], masks[..., 3] + masks[..., 4]), -1)
    return {weight: tensors[weight][[0, 1, 3]], bias: tensors[bias][[0, 1, 3]],
            sets: torch.cat((tensors[sets][..., :-5], paired), -1)}


KEEP_PAIR_INPUT_WEIGHT = "widen_first.1.weight"


def add_pair_input_weights(weight):
    """Keep the saved field columns and initially ignore the two new pair scores."""
    if weight.shape[-1] != KEEP_KINDS[1][1] - 2:
        raise ValueError(f"saved keep scores have the wrong input width: {weight.shape[-1]}")
    return F.pad(weight, (0, 2))


def keep_input_width(hidden: int) -> int:
    return 4 * hidden + KEEP_SCALARS


def keep_input_hidden(width: int) -> int:
    if width < KEEP_SCALARS or (width - KEEP_SCALARS) % 4:
        raise ValueError(f"invalid keep input width {width}")
    return (width - KEEP_SCALARS) // 4


def keep_level_column(hidden: int) -> int:
    return 4 * hidden + KEEP_HOST_BEFORE + 17


def load_linear(layer, tensors, prefix):
    copy_linear_weight(layer, tensors, prefix + ".weight")
    if layer.bias is not None:
        copy_tensor(layer.bias, tensors, prefix + ".bias")


@dataclass
class KeepStep:
    logits: torch.Tensor
    state: torch.Tensor
    decided: torch.Tensor


@dataclass
class KeepRead:
    step: KeepStep
    kept: torch.Tensor
    prefixes: torch.Tensor  # [N, KEEP_UNITS, KEEP_UNITS] boolean unit masks, in ranked order
    set_logits: torch.Tensor
    checked: torch.Tensor  # prefixes used as training examples, including nonpositive units


class KeepNetwork(nn.Module):
    def __init__(self, hidden: int, width: int = KEEP_WIDTH, digest: int = KEEP_DIGEST,
                 scalar_width: int = KEEP_SCALAR_WIDTH):
        super().__init__()
        self.hidden, self.width = hidden, width
        for name in ("slot_norm", "relation_norm", "subject_norm", "object_norm"):
            setattr(self, name, RmsNorm(hidden, 1e-5))
        self.widen_first = nn.ModuleList(nn.Linear(size, scalar_width) for _, size in KEEP_KINDS)
        self.widen_second = nn.ModuleList(nn.Linear(scalar_width, scalar_width) for _ in KEEP_KINDS)
        self.digest_first = nn.Linear(6 * hidden + len(KEEP_KINDS) * scalar_width + KEEP_SCALARS, digest)
        self.digest_second = nn.Linear(digest, width)
        self.memory = nn.GRUCell(width, width)
        self.initial = nn.Parameter(torch.zeros(width))
        self.other_slots_query = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.other_slots_query.weight)
        self.decision_first = nn.Linear(3 * width, width)
        self.decision_second = nn.Linear(width, width)
        self.decision_output = nn.Linear(width, KEEP_UNITS)
        self.set_check_first = nn.Linear(width + KEEP_UNITS, width)
        self.set_check_second = nn.Linear(width, width)
        self.set_check_output = nn.Linear(width, 1)
        for layer in (self.decision_output, self.set_check_output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def previous_states(self, states: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
        """Stored rows, replacing newborn rows with the learned initial vector."""
        return torch.where(fresh.unsqueeze(-1), self.initial, states)

    def attend_to_other_slots(self, digest, previous, groups):
        """Read previous states from other slots in the same document/trajectory."""
        if not len(previous):
            return previous
        ordered, order = groups.sort(stable=True)
        sizes = ordered.unique_consecutive(return_counts=True)[1].tolist()
        queries = self.other_slots_query(digest)[order]
        blocks = []
        for query, states in zip(queries.split(sizes), previous[order].split(sizes), strict=True):
            if len(states) == 1:
                blocks.append(torch.zeros_like(states))
                continue
            other_slots = ~torch.eye(len(states), device=states.device, dtype=torch.bool)
            states = states[None, None]
            pooled = F.scaled_dot_product_attention(query[None, None], states, states, attn_mask=other_slots)
            blocks.append(pooled[0, 0].to(previous.dtype))
        return torch.empty_like(previous).index_copy(0, order, torch.cat(blocks))

    def forward(self, inputs: torch.Tensor, previous: torch.Tensor, groups: torch.Tensor) -> KeepStep:
        inputs = inputs.detach()
        norms = (self.slot_norm, self.relation_norm, self.subject_norm, self.object_norm)
        blocks = [norm(block) for norm, block in zip(norms, inputs[:, :4 * self.hidden].split(self.hidden, -1))]
        scalars = inputs[:, 4 * self.hidden:]
        both = scalars[:, 16:17]
        blocks.extend((blocks[2] * blocks[3] * both, (blocks[2] - blocks[3]).abs() * both))
        kinds = scalars.split([size for _, size in KEEP_KINDS], -1)
        blocks.extend(F.gelu(second(F.gelu(first(kind))))
                      for first, second, kind in zip(self.widen_first, self.widen_second, kinds))
        blocks.append(scalars)
        digest = F.gelu(self.digest_second(F.gelu(self.digest_first(torch.cat(blocks, -1)))))
        state = self.memory(digest, previous)
        decision = torch.cat((state, self.attend_to_other_slots(digest, previous, groups), digest), -1)
        decided = F.gelu(self.decision_second(F.gelu(self.decision_first(decision))))
        return KeepStep(self.decision_output(decided), state, decided)

    def check_sets(self, read: KeepStep, rows: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        features = torch.cat((read.decided[rows], masks.to(read.decided.dtype)), -1)
        return self.set_check_output(F.gelu(self.set_check_second(F.gelu(self.set_check_first(features))))).squeeze(-1)

    def read_call(self, read: KeepStep, offered: torch.Tensor) -> KeepRead:
        """Rank the offered relation/role units once; stop at the first nonpositive unit or set."""
        offered = offered.bool()
        logits = read.logits
        if torch.isnan(logits[offered]).any():
            raise ValueError("invalid keep unit logit")
        order = logits.argsort(dim=-1, descending=True, stable=True)
        # Offered -inf units still precede unoffered units with the same score.
        offered_order = offered.gather(-1, order).to(torch.int64).argsort(dim=-1, descending=True, stable=True)
        order = order.gather(-1, offered_order)
        sorted_offered = offered.gather(-1, order)
        prefixes = F.one_hot(order, KEEP_UNITS).bool() & sorted_offered.unsqueeze(-1)
        prefixes = prefixes.to(torch.int64).cumsum(1).bool()
        rows = torch.arange(len(logits), device=logits.device).repeat_interleave(KEEP_UNITS)
        set_logits = self.check_sets(read, rows, prefixes.flatten(0, 1)).reshape(-1, KEEP_UNITS)
        count = offered.sum(-1)
        checked = torch.arange(KEEP_UNITS, device=logits.device) < count.unsqueeze(-1)
        checked = checked & (count > 1).unsqueeze(-1)
        valid = sorted_offered & (logits.gather(-1, order) > 0)
        if torch.isnan(set_logits[valid & (count > 1).unsqueeze(-1)]).any():
            raise ValueError("invalid set keep logit")
        accepted = valid & ((set_logits > 0) | (count == 1).unsqueeze(-1))
        accepted = accepted.to(torch.int64).cumprod(-1).bool()
        kept = (prefixes & accepted.unsqueeze(-1)).any(1)
        return KeepRead(read, kept, prefixes, set_logits, checked)

    def load_rust_weights(self, tensors, prefix="denoiser.keep_network."):
        names = ("decision_output.weight", "decision_output.bias", "set_check_first.weight")
        rust = {prefix + name: tensors[prefix + name].t() for name in names}
        paired = migrate_keep_tensors(rust, prefix)
        for name, module in self.named_modules():
            if name in ("decision_output", "set_check_first"):
                copy_tensor(module.weight, paired, prefix + name + ".weight")
                copy_tensor(module.bias, paired if name == "decision_output" else tensors, prefix + name + ".bias")
            elif name == "digest_first":
                key = prefix + name + ".weight"
                copy_tensor(module.weight, {key: F.pad(tensors[key].T, (0, KEEP_SCALARS))}, key)
                copy_tensor(module.bias, tensors, prefix + name + ".bias")
            elif name == "widen_first.1":
                copy_tensor(module.weight, {KEEP_PAIR_INPUT_WEIGHT: add_pair_input_weights(
                    tensors[prefix + KEEP_PAIR_INPUT_WEIGHT].T)}, KEEP_PAIR_INPUT_WEIGHT)
                copy_tensor(module.bias, tensors, prefix + name + ".bias")
            elif isinstance(module, nn.Linear) and name != "other_slots_query":
                load_linear(module, tensors, prefix + name)
            elif isinstance(module, RmsNorm):
                copy_tensor(module.gamma, tensors, prefix + name + ".gamma")
        copy_tensor(self.initial, tensors, prefix + "initial")
        # Both libraries use reset-after, with packed PyTorch gate order reset, update, new.
        for part, transform in (("ih", "input_transform"), ("hh", "hidden_transform")):
            weights, biases = [], []
            for gate in ("reset_gate", "update_gate", "new_gate"):
                stem = prefix + "memory." + gate + "." + transform
                w = tensors[stem + ".weight"]
                b = tensors[stem + ".bias"]
                if w.shape != (self.width, self.width) or b.shape != (self.width,):
                    raise ValueError(f"{stem}: invalid GRU shape")
                weights.append(w.t())
                biases.append(b)
            with torch.no_grad():
                getattr(self.memory, "weight_" + part).copy_(torch.cat(weights))
                getattr(self.memory, "bias_" + part).copy_(torch.cat(biases))
        removed = sum(tensors[name].numel() - value.numel() for name, value in paired.items())
        return removed - 2 * self.widen_first[1].out_features - KEEP_SCALARS * self.digest_first.out_features


def keep_loss(logits, labels, weights):
    return (-F.logsigmoid(logits * (2 * labels - 1)) * weights).sum()


def keep_loss_term(logit: float, right: bool) -> float:
    wrong = -logit if right else logit
    return max(wrong, 0.0) + math.log1p(math.exp(-abs(wrong)))


def set_loss(read: KeepRead, right: torch.Tensor) -> torch.Tensor:
    """`right[N,8]` labels unit masks; train only the ranked prefixes."""
    bits = 1 << torch.arange(KEEP_UNITS, device=read.prefixes.device)
    masks = (read.prefixes * bits).sum(-1)
    labels = right.gather(-1, masks).to(read.set_logits.dtype)
    offered = read.prefixes[:, -1].sum(-1)
    weights = read.checked * (offered / read.checked.sum(-1).clamp_min(1)).unsqueeze(-1)
    return keep_loss(read.set_logits, labels, weights)


@dataclass(frozen=True)
class GoldFact:
    """One labelled identity with legal canonical endpoint-pair aliases for each role."""
    label: int
    subjects: tuple[tuple[int, int], ...]
    objects: tuple[tuple[int, int], ...]

    def agrees(self, shown):
        return (shown[0] in (None, self.label)
                and all(any(all(shown[f] is None or shown[f] == value for f, value in zip(fields, pair))
                            for pair in aliases)
                        for fields, aliases in (((1, 2), self.subjects), ((3, 4), self.objects))))


def keep_label_scores(logits, prefixes, checked, set_logits):
    """Detached loss savings from each possible positive unit mask, relative to deferring."""
    bits = 1 << torch.arange(KEEP_UNITS, device=logits.device)
    units = (torch.arange(1 << KEEP_UNITS, device=logits.device)[:, None] & bits) != 0
    unit_gain = logits.float()[:, None].masked_fill(~units, 0).sum(-1)
    subsets = (~prefixes[:, None] | units[None, :, None]).all(-1) & checked[:, None]
    weight = prefixes[:, -1].sum(-1) / checked.sum(-1).clamp_min(1)
    return unit_gain + set_logits.float()[:, None].masked_fill(~subsets, 0).sum(-1) * weight[:, None]


def keep_mask(fact, proposal, offered):
    """The offered additions that agree with this slot's assigned fact."""
    mask = int(proposal[0] == fact.label)
    for unit, aliases in enumerate((fact.subjects, fact.objects), 1):
        if offered >> unit & 1:
            start, end = KEEP_FIELDS[unit]
            mask |= ((proposal[start], proposal[end]) in aliases) << unit
    return mask & offered


def keep_slot_scalars(*, held, offered, logits, pair_logits, previous, empty, lengths, distance,
                      level, duplicates, joint, has_joint, unit_log_sum):
    """Scalar features for field, role-pair and complete-set proposals."""
    clipped = logits.clamp_min(LOG_FLOOR).float().double().clamp_min(LOG_FLOOR)
    pair_offered = (offered[:, 1::2] | offered[:, 2::2]) & ~empty[:, None]
    score_read = torch.cat((offered[:, :1], pair_offered.repeat_interleave(2, -1)), -1)
    pair_scores = pair_logits.clamp_min(LOG_FLOOR).abs().log1p().masked_fill(~pair_offered, 0)
    before = torch.cat((held, offered, previous, empty[:, None], (lengths > 0).all(-1, keepdim=True),
                        clipped.exp().masked_fill(~score_read, 0), clipped.abs().log1p().masked_fill(~score_read, 0),
                        pair_scores), -1)
    length_features = torch.cat((offered.sum(-1, keepdim=True), lengths, distance[:, None],
                                 duplicates[:, None]), -1).double().log1p()
    difference = joint - unit_log_sum
    clipped_joint = joint.clamp_min(LOG_FLOOR)
    joint_features = torch.stack((has_joint, clipped_joint.exp(), clipped_joint.abs().log1p(),
                                  (difference > 0).int() - (difference < 0).int(), difference.abs().log1p()), -1)
    after = torch.cat((level[:, None], length_features, joint_features.masked_fill(~has_joint[:, None], 0.)), -1)
    return before.to(previous.dtype), after.to(previous.dtype)


def law_summaries(laws, no_relation: int, offered_units):
    """Exact relation and start summaries, and end summaries given each offered role's start."""
    entropy = torch.stack([-(law.exp() * law.masked_fill(~torch.isfinite(law), 0)).sum(-1) for law in laws], -1)
    largest = torch.stack([law.max(-1).values.clamp_min(LOG_FLOOR) for law in laws], -1)
    empty = laws[0][:, no_relation:no_relation + 1].clamp_min(LOG_FLOOR)
    masked = torch.cat((torch.zeros_like(offered_units[:, :1]), ~offered_units[:, 1:].repeat_interleave(2, -1)), -1)
    return torch.cat((entropy.log1p().masked_fill(masked, 0), largest.exp().masked_fill(masked, 0),
                      largest.abs().log1p().masked_fill(masked, 0), empty.exp(), empty.abs().log1p()), -1)


class SourceSpans:
    """Read immutable source means for batched canonical spans and boundary aliases."""

    def __init__(self, source, token_offsets, boundaries, points):
        self.source = source.detach()
        self.boundaries = boundaries
        self.offsets = token_offsets
        self.points = points

    @cached_property
    def _covers(self):
        source = self.source
        width = source.shape[1]
        limits = torch.tensor([len(row) for row in self.boundaries], device=source.device)
        raw_width = max(map(len, self.boundaries))
        raw = torch.tensor([row + [-1] * (raw_width - len(row)) for row in self.boundaries],
                           device=source.device)
        cover = torch.tensor([list(row) + [(-1, -1)] * (width - len(row)) for row in self.offsets],
                             device=source.device)
        return limits, raw, cover, torch.arange(width, device=source.device)

    @cached_property
    def _prefix(self):
        # A long prefix must not lose the precision of a short span's sum.
        return F.pad(self.source.cumsum(1, dtype=torch.float64), (0, 0, 1, 0))

    def pool_spans(self, rows, values, nonempty):
        """Return the mean and [first, end) token interval of each canonical span."""
        limits, raw, cover, positions = self._covers
        valid = ((values >= 0) & (values < limits[rows, None, None])).all(-1) & nonempty[:, None]
        start, end = raw[rows[:, None, None], values.clamp(0, raw.shape[1] - 1)].unbind(-1)
        a, b = cover[rows].unbind(-1)
        start, end = start.unsqueeze(-1), end.unsqueeze(-1)
        overlap = ((a[:, None] < end) & ((b[:, None] > start) |
                   ((a == b)[:, None] & (a[:, None] == start))))
        overlap = overlap & (start < end) & valid.unsqueeze(-1)
        first = torch.where(overlap, positions, len(positions)).amin(-1)
        end = torch.where(overlap, positions + 1, 0).amax(-1)
        first = torch.minimum(first, end)
        means = (self._prefix[rows[:, None], end] - self._prefix[rows[:, None], first]) / (end - first).clamp_min(1).unsqueeze(-1)
        return means.to(self.source.dtype), first, end

    @cached_property
    def _boundary_tokens(self):
        source = self.source
        width = source.shape[1]
        by_row = [{boundary: sorted({p.token for p in aliases if p.token < width})
                   for boundary, aliases in own.items()} for own in self.points]
        boundaries = max((max(own, default=-1) + 1 for own in by_row), default=0)
        multiplicity = max((len(tokens) for own in by_row for tokens in own.values()), default=0)
        if not boundaries or not multiplicity:
            return None
        return torch.tensor([[tokens + [-1] * (multiplicity - len(tokens))
                              for boundary in range(boundaries)
                              for tokens in (own.get(boundary, []),)] for own in by_row], device=source.device)

    def boundary_means(self, rows, values, present):
        tokens = self._boundary_tokens
        if tokens is None:
            return self.source.new_zeros(*values.shape, self.source.shape[-1])
        at = tokens[rows[:, None], values.clamp(0, tokens.shape[1] - 1)]
        valid = (at >= 0) & present.unsqueeze(-1) & (values < tokens.shape[1]).unsqueeze(-1)
        vectors = self.source[rows[:, None, None], at.clamp_min(0)].masked_fill(~valid.unsqueeze(-1), 0)
        return vectors.mean(-2) if at.shape[-1] == 1 else (
            vectors.sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1))


def keep_inputs(slot_states, relations, subject, object_, before, marginals, after):
    """Four vectors and the fixed-order scalar blocks, detached from the head."""
    return torch.cat((slot_states, relations, subject, object_, before, marginals, after), -1).detach()

