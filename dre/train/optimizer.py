"""Neural AdamW groups and Codpula's separate, unclipped Eq. (27) update."""

from dataclasses import dataclass
import math
import re

import torch


@dataclass(frozen=True)
class Schedule:
    settings: dict
    end: int
    phase: str

    def progress(self, step, end=None):
        start = self.settings['schedule_start']
        length = max(1, (self.end if end is None else end) - start)
        return min(max(step - start, 0), length), length

    def cosine_progress(self, step):
        continuation = self.settings.get('schedule_continuation')
        if continuation is None:
            return self.progress(step)
        at, former_end = continuation
        offset, length = self.progress(min(step, at), former_end)
        elapsed = min(max(step - at, 0), max(self.end - at, 0))
        return offset + elapsed / max(self.end - at, 1) * (length - offset), length

    def network_rate(self, step):
        value, length = self.cosine_progress(step)
        warmup = min(self.settings['warmup_steps'], length)
        rate = self.settings['learning_rate']
        if value < warmup:
            return rate * (value + 1) / warmup
        progress = min((value - warmup) / max(length - warmup, 1), 1.)
        final = self.settings['final_learning_rate_fraction']
        return rate * (final + (1 - final) * .5 * (1 + math.cos(math.pi * progress)))

    def constant_rate(self, rate, step):
        value, length = self.progress(step)
        warmup = min(self.settings['warmup_steps'], length)
        return rate * (value + 1) / warmup if value < warmup else rate

    def circuit_step(self, step):
        first, last = (.3, .03) if self.phase == 'CircuitFirst' else (.2, .1)  # S2 Table 5
        value, length = self.cosine_progress(step)
        flat = math.ceil(.1 * length)
        if value < flat:
            return first
        progress = min((value - flat) / max(length - flat, 1), 1.)
        return last + (first - last) * .5 * (1 + math.cos(math.pi * progress))

    @property
    def accumulation_targets(self):
        return 64 * 32 if self.phase == 'CircuitFirst' else 400 * 32  # S2 Table 5


def parameter_kind(name):
    if name.endswith(('circuit.initial', 'circuit.transition')):
        return 'intrinsic'
    if '.soft_mask_' in name or name.endswith('.soft_evidence'):
        return 'soft_mask'
    if name.startswith('keep.'):
        return 'keep'
    if name.startswith(('count.', 'same_entity_linker.')):
        return 'auxiliary'
    if 'gate_head.' in name or 'transition_gate_delta.' in name or name.startswith('gates.'):
        return 'gate'
    if re.search(r'(\.bias$|\.gamma$|_(bias|scale|scales|offsets|gate|sink|prior_strength)$|\.cache\.(gate|sink)$|\.embedding\.table\.weight$|\.span_pair_[^.]+$)', name):
        return 'no_decay'
    # Python RMSNorm calls its scale `weight`, unlike Burn's `gamma`.
    if re.search(r'(?:^|\.)(?:[^.]*norm)\.weight$', name):
        return 'no_decay'
    return 'network'


def neural_optimizer(model, schedule):
    settings = schedule.settings
    grouped = {}
    for name, parameter in model.named_parameters():
        kind = parameter_kind(name)
        if kind == 'intrinsic' or not parameter.requires_grad:
            continue
        if schedule.phase == 'CircuitFirst' and not (
                'circuit.relation_projection' in name or 'circuit.endpoint_projection' in name
                or name.startswith(('relation.', 'pointer.'))):
            parameter.requires_grad_(False)
            continue
        if settings['lngram_tables_reference_rule'] and '.tables.' in name:
            kind = 'lngram'
        grouped.setdefault(kind, []).append(parameter)
    groups = [{'params': parameters, 'kind': kind,
               'weight_decay': settings['weight_decay'] if kind == 'network' else 0.,
               'clipped': kind in ('network', 'no_decay', 'lngram')}
              for kind, parameters in grouped.items()]
    return torch.optim.AdamW(groups, lr=settings['learning_rate'], betas=(settings['beta_1'], settings['beta_2']),
                             eps=settings['epsilon'])


def set_learning_rates(optimizer, schedule, step):
    rate = schedule.network_rate(step)
    for group in optimizer.param_groups:
        kind = group['kind']
        if kind == 'soft_mask':
            group['lr'] = schedule.constant_rate(schedule.settings['soft_mask_learning_rate'], step)
        elif kind in ('gate', 'keep'):
            group['lr'] = schedule.constant_rate(1e-3, step)  # S2 Table 5 Router LR
        else:
            group['lr'] = rate * (5 if kind == 'lngram' else 1)  # Lngram reference rule


def clip_gradients(optimizer, maximum):
    parameters = [p for g in optimizer.param_groups if g['clipped'] for p in g['params'] if p.grad is not None]
    others = [p for g in optimizer.param_groups if not g['clipped'] for p in g['params'] if p.grad is not None]
    if others and not torch.isfinite(torch.stack([p.grad.norm() for p in others])).all():
        raise FloatingPointError('non-finite auxiliary gradient')
    return torch.nn.utils.clip_grad_norm_(parameters, maximum, error_if_nonfinite=True)


@dataclass
class FlowUpdate:
    positive: tuple[torch.Tensor, torch.Tensor]
    negative: tuple[torch.Tensor, torch.Tensor]
    reach: tuple[torch.Tensor, torch.Tensor]
    documents: int
    targets: int

    def add(self, other):
        for name in ('positive', 'negative', 'reach'):
            setattr(self, name, tuple(a + b for a, b in zip(getattr(self, name), getattr(other, name))))
        self.documents += other.documents
        self.targets += other.targets


def update_rows(weights, positive, negative, reach, alpha):
    """Eq. (27) in log space, including Rust's least-positive-f32 floor."""
    if alpha == 0:
        return weights
    base = weights + reach.log()
    numerator = torch.logaddexp(base, positive.log() + math.log(alpha))
    denominator = torch.logaddexp(base, negative.log() + math.log(alpha))
    absent = weights.isneginf()
    proposal = weights + (numerator - denominator).masked_fill(absent, 0)
    normalized = proposal - proposal.logsumexp(-1, keepdim=True)
    floor = math.log(2 ** -149)
    normalized = normalized.maximum(weights.clamp_max(floor))
    unchanged = ((positive + negative).sum(-1, keepdim=True) == 0) | (reach == 0)
    return torch.where(unchanged, weights, normalized)


class CircuitOptimizer:
    """Pending flows and bias-corrected Anemone momentum are ordinary torch-save state."""
    def __init__(self, circuit, schedule):
        self.circuit, self.schedule = circuit, schedule
        self.steps = 0
        self.pending = None
        self.momentum = None

    @torch.no_grad()
    def accumulate(self, update, step):
        for family in (update.positive, update.negative, update.reach):
            if any(not torch.isfinite(t).all() or (t < 0).any() for t in family):
                raise FloatingPointError('non-finite or negative circuit flow')
        if self.pending is None:
            self.pending = update
        else:
            self.pending.add(update)
        if self.pending.targets < self.schedule.accumulation_targets:
            return False
        pending, self.pending = self.pending, None
        values = {name: tuple(t / pending.documents for t in getattr(pending, name))
                  for name in ('positive', 'negative', 'reach')}
        beta = .9  # S2 A.1 Anemone momentum
        if self.momentum is None:
            self.momentum = {name: tuple(t * (1 - beta) for t in pair) for name, pair in values.items()}
        else:
            self.momentum = {name: tuple(old * beta + value * (1 - beta)
                                        for old, value in zip(self.momentum[name], pair)) for name, pair in values.items()}
        self.steps += 1
        corrected = {name: tuple(t / (1 - beta ** self.steps) for t in pair)
                     for name, pair in self.momentum.items()}
        p, n, r = (corrected[name] for name in ('positive', 'negative', 'reach'))
        alpha = self.schedule.circuit_step(step)
        self.circuit.initial.copy_(update_rows(self.circuit.initial.unsqueeze(0), p[0].unsqueeze(0),
                                              n[0].unsqueeze(0), r[0].sum().reshape(1, 1), alpha).squeeze(0))
        self.circuit.transition.copy_(update_rows(self.circuit.transition, p[1], n[1],
                                                 r[1].sum(-1, keepdim=True), alpha))
        return True

    def state_dict(self):
        return {'steps': self.steps, 'pending': self.pending, 'momentum': self.momentum}

    def load_state_dict(self, state):
        self.steps, self.pending, self.momentum = state['steps'], state['pending'], state['momentum']
