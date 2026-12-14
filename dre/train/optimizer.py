"""The network's AdamW with its parameter groups and schedule, and the circuit's own update.

Ports `OptimizerConfig` of `rust/src/config.rs` (the rates), `production_optimizer_with_rates` and
`unclipped_parameters` of `rust/src/train/production_loop.rs` (the groups),
`clip_neural_gradients` of `production_gradient.rs` and `production_circuit_optimizer.rs` (Codpula
Eq. (9) in the S2 F.2 Eq. (27) form, with Anemone momentum).

Every rate, count and threshold is read from the snapshot's `config.json` (`train.optimizer`) or is
a constant of the ported code, named where it is used with its Rust constant and source.
"""

from dataclasses import dataclass
import math
import re

import torch
from torch import nn

#: `config::GATE_LEARNING_RATE`: S2 Table 5 "Router LR 10⁻³".
GATE_LEARNING_RATE = 1e-3
#: `config::LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER` (the Lngram reference rule).
LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER = 5.0
#: `config::CIRCUIT_FLOW_MOMENTUM`: S2 A.1 "Anemone EM with momentum 0.9".
CIRCUIT_FLOW_MOMENTUM = 0.9
#: `config::CIRCUIT_STEP`: Eq. (9) step α, first and last, per phase (S2 Table 5).
CIRCUIT_STEP = {"CircuitFirst": (0.3, 0.03), "Joint": (0.2, 0.1)}
#: `config::CIRCUIT_STEP_FLAT_FRACTION`.
CIRCUIT_STEP_FLAT_FRACTION = 0.1
#: `config::CIRCUIT_ACCUMULATION`: target variables before one Eq. (9) step (S2 Table 5 block
#: thresholds 64 and 400, times 32 positions).
CIRCUIT_ACCUMULATION = {"CircuitFirst": 64 * 32, "Joint": 400 * 32}
#: ln 2⁻¹⁴⁹, the log of the smallest positive 32-bit float (`least_log_weight`).
LEAST_LOG_WEIGHT = -149 * math.log(2)


def schedule_end(settings: dict, stored_end: int, options: dict) -> int:
    """The step the schedule ends at (`schedule_end`): an indefinite run whose stored end leaves no
    more than the warm-up gets a schedule of `options.steps` from its start."""
    remaining = max(stored_end - settings["schedule_start"], 0)
    if options["train_indefinitely"] and remaining <= settings["warmup_steps"]:
        return settings["schedule_start"] + max(options["steps"], settings["warmup_steps"] + 1)
    return stored_end


@dataclass(frozen=True)
class Schedule:
    """`train.optimizer` of a snapshot's `config.json`, the schedule's end and the training phase."""

    settings: dict
    end: int
    phase: str

    def progress(self, step, end=None):
        """The step inside `[schedule_start, end)` and that schedule's length."""
        start = self.settings["schedule_start"]
        length = max(1, (self.end if end is None else end) - start)
        return min(max(step - start, 0), length), length

    def cosine_progress(self, step):
        """As `progress`, with the remaining cosine stretched from a recorded continuation point."""
        continuation = self.settings.get("schedule_continuation")
        if continuation is None:
            return self.progress(step)
        at, former_end = continuation
        offset, length = self.progress(min(step, at), former_end)
        elapsed = min(max(step - at, 0), max(self.end - at, 0))
        return offset + elapsed / max(self.end - at, 1) * (length - offset), length

    def network_rate(self, step):
        """Linear warm-up, then cosine to `final_learning_rate_fraction` (`learning_rate_at`)."""
        value, length = self.cosine_progress(step)
        warmup = min(self.settings["warmup_steps"], length)
        rate = self.settings["learning_rate"]
        if value < warmup:
            return rate * (value + 1) / warmup
        progress = min((value - warmup) / max(length - warmup, 1), 1.0)
        final = self.settings["final_learning_rate_fraction"]
        return rate * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress)))

    def constant_rate(self, rate, step):
        """Warm-up, then constant (`constant_rate_at`): the soft-mask scalars, gates and keep network."""
        value, length = self.progress(step)
        warmup = min(self.settings["warmup_steps"], length)
        return rate * (value + 1) / warmup if value < warmup else rate

    def circuit_step(self, step):
        """Eq. (9) step α: flat for the first tenth, then cosine to the last (`circuit_step_at`)."""
        first, last = CIRCUIT_STEP[self.phase]
        value, length = self.cosine_progress(step)
        flat = math.ceil(CIRCUIT_STEP_FLAT_FRACTION * length)
        if value < flat:
            return first
        progress = min((value - flat) / max(length - flat, 1), 1.0)
        return last + (first - last) * 0.5 * (1 + math.cos(math.pi * progress))

    @property
    def accumulation_targets(self):
        return CIRCUIT_ACCUMULATION[self.phase]


_NO_DECAY_NAME = re.compile(
    r"(\.(gamma|bias|bias_ih|bias_hh)$|_(bias|scale|scales|offsets|gate|sink|prior_strength)$|\.cache\.(gate|sink)$"
    r"|\.embedding\.table\.weight$)")
INTRINSIC_PARAMETERS = ("chain_circuit.initial", "chain_circuit.transition")
#: Auxiliary heads trained at the network rate without weight decay, clipped per module (H197).
AUXILIARY_NETWORKS = ("count.", "same_entity_linker.", "level_clock.", "revision.")


def parameter_kinds(model) -> dict[str, str]:
    """The group of every parameter, by the Rust build's rules on the Rust build's names.

    - `intrinsic`: the circuit's log ρ and log W; Eq. (9), no gradient step.
    - `soft_mask`: S1's six Eq. (3) scalars and the soft-evidence strengths.
    - `gate`: the gate head and the per-edge gate residual.
    - `keep`: the keep network (gate head's rate, S2 Table 5, 10⁻³, no weight decay, outside the clip).
    - `auxiliary`: the count network, the same-entity linker, the level clock and the revision scope
      network. Each learns only from its own label loss, without weight decay, at the network rate,
      clipped independently per module at `gradient_clip_norm` (H197): under the shared network clip
      their moments fell below AdamW's epsilon, while unclipped count spikes (norm 47-50) on
      complete-heavy batches drove a 25-step slot/emission oscillation.
    - `no_decay`: norm scales, biases (GRU `bias_ih`/`bias_hh` included), scale and offset
      scalars, the token embedding table, the span-band scalars, the span prior strengths.
    - `network`: everything else.

    Where a Python parameter is named differently from its Rust tensor, the Rust name decides: a norm
    scale (`<norm>.weight`, `..norm_gain`) is `gamma` in Rust (no decay); a `LayerNorm` shift is
    `beta` in Rust, which the Rust rule does not list, so it is decayed like a weight. The test
    against snapshot 12400 compares the number of weights of every group with the Rust rule's.
    """
    scales, shifts = set(), set()
    for name, module in model.named_modules():
        if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            scales.add(f"{name}.weight")
            shifts.add(f"{name}.bias")
    return {name: _parameter_kind(name, scales, shifts) for name, _ in model.named_parameters()}


def _parameter_kind(name, scales, shifts):
    if name in INTRINSIC_PARAMETERS:
        return "intrinsic"
    if ".soft_mask_relation." in name or ".soft_mask_endpoint." in name or name == "denoiser.soft_evidence":
        return "soft_mask"
    if name.startswith("gates.") or name.startswith("chain_circuit.transition_gate_delta."):
        return "gate"
    if name.startswith("keep."):
        return "keep"
    if name.startswith(AUXILIARY_NETWORKS):
        return "auxiliary"
    if name in shifts:
        return "network"
    if (name in scales or _NO_DECAY_NAME.search(name) or name.endswith("norm_gain")
            or name.startswith("span_band.") or name == "mention_head.prior_strengths"):
        return "no_decay"
    return "network"


def _neural_groups(named, kinds, lngram):
    grouped = {}
    for name, value in named:
        kind = kinds[name]
        if kind == "intrinsic":
            continue
        if lngram and re.search(r"\.tables\.[0-9]+\.weight$", name):
            kind = "lngram"
        grouped.setdefault(kind, []).append(value)
    return grouped


def adamw_names(model, optimizer):
    """Names in the order the optimizer serializes each group's parameter IDs."""
    names = {parameter: name for name, parameter in model.named_parameters()}
    return {group["kind"]: [names[parameter] for parameter in group["params"]] for group in optimizer.param_groups}


def _adamw_ids(optimizer, names, expected):
    by_name = {}
    ids = set()
    groups = optimizer["param_groups"]
    if len(groups) != len(names) or set(names) != {group["kind"] for group in groups}:
        raise ValueError("migration cannot match the AdamW parameter groups to names")
    for group in optimizer["param_groups"]:
        group_names, group_ids = names[group["kind"]], group["params"]
        if len(group_names) != len(group_ids):
            raise ValueError(f"migration cannot match the AdamW group {group['kind']} to names")
        for name, index in zip(group_names, group_ids, strict=True):
            if name in by_name or index in ids:
                raise ValueError("migration found a duplicate AdamW parameter name or ID")
            by_name[name] = index
            ids.add(index)
    if by_name.keys() != expected or not optimizer["state"].keys() <= ids:
        raise ValueError("migration cannot match the AdamW state to the model's parameter inventory")
    return by_name


def _snapshot_adamw_names(snapshot):
    names = snapshot.get("neural_parameter_names")
    if names is None:
        raise ValueError("the snapshot does not name its AdamW parameters")
    return names


def _snapshot_adamw_ids(snapshot, names):
    return _adamw_ids(snapshot["neural_optimizer"], names, snapshot["model"].keys() - INTRINSIC_PARAMETERS)


def migrate_adamw(model, optimizer, snapshot, retained, retired, fresh):
    """Attach retained AdamW moments by name; the group options come from the current rule.

    A moment is kept only while its parameter's gradient reaches AdamW scaled the same way: a
    parameter moved into or out of the global clip starts unstepped, because its saved moments
    describe gradients of another size. A group that existed before keeps its saved learning rate
    until the next update sets it.
    """
    source = snapshot["neural_optimizer"]
    target = optimizer.state_dict()
    source_names = _snapshot_adamw_names(snapshot)
    target_names = adamw_names(model, optimizer)
    source_ids = _snapshot_adamw_ids(snapshot, source_names)
    target_ids = _adamw_ids(target, target_names,
                           set(retained.values()).union(fresh).difference(INTRINSIC_PARAMETERS))
    old_groups = {group["kind"]: group for group in source["param_groups"]}
    new_groups = {group["kind"]: group for group in target["param_groups"]}
    source_kind = {name: kind for kind, names in source_names.items() for name in names}
    target_kind = {name: kind for kind, names in target_names.items() for name in names}
    target["state"] = {}
    restored, rescaled = {}, []
    for old_name, new_name in retained.items():
        if (old_name in source_ids) != (new_name in target_ids):
            raise ValueError(f"migration maps parameters of different optimizer types: {old_name} -> {new_name}")
        if old_name not in source_ids:
            continue
        if source_ids[old_name] not in source["state"]:
            continue
        old_group = old_groups[source_kind[old_name]]
        state = source["state"][source_ids[old_name]]
        moments = ("exp_avg", "exp_avg_sq")
        if old_group.get("amsgrad", False):
            moments += ("max_exp_avg_sq",)
        if not isinstance(state, dict) or state.keys() != {"step", *moments}:
            raise ValueError(f"migration found an incomplete AdamW state: {old_name}")
        if not isinstance(state["step"], torch.Tensor) or state["step"].ndim != 0:
            raise ValueError(f"migration found an incompatible AdamW step: {old_name}")
        parameter = snapshot["model"][old_name]
        for moment in moments:
            value = state[moment]
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError(f"migration found an incompatible AdamW moment: {old_name} {moment}")
        if "clipped" not in old_group:
            raise ValueError(f"the saved AdamW group {old_group['kind']} does not record its clipping")
        if old_group["clipped"] != new_groups[target_kind[new_name]]["clipped"]:
            rescaled.append(new_name)
            continue
        target["state"][target_ids[new_name]] = state
        restored[old_name] = new_name
    for group in target["param_groups"]:
        if group["kind"] in old_groups:
            group["lr"] = old_groups[group["kind"]]["lr"]
    optimizer.load_state_dict(target)
    return dict(retained=restored, retired=sorted(retired & source_ids.keys()), fresh=sorted(fresh & target_ids.keys()),
                moments_reset=sorted(rescaled))


def neural_optimizer(model, schedule: Schedule) -> torch.optim.AdamW:
    """One AdamW with a group per kind; each group records whether the global clip covers it.

    The joint phase only: the circuit-first phase of the Rust trainer (leaf projections and count
    network trained, gates held at zero) is not ported.
    """
    if schedule.phase != "Joint":
        raise ValueError(f"training phase {schedule.phase} is not ported; snapshot 12400 trains in the joint phase")
    settings = schedule.settings
    grouped = _neural_groups(model.named_parameters(), parameter_kinds(model), settings["lngram_tables_reference_rule"])
    groups = [{"params": parameters, "kind": kind,
               "weight_decay": settings["weight_decay"] if kind == "network" else 0.0,
               "clipped": (True if kind in ("network", "no_decay", "lngram")
                           else "per_module" if kind == "auxiliary" else False)}
              for kind, parameters in grouped.items()]
    return torch.optim.AdamW(groups, lr=settings["learning_rate"], betas=(settings["beta_1"], settings["beta_2"]),
                             eps=settings["epsilon"])


def set_learning_rates(optimizer, schedule: Schedule, step: int) -> None:
    rate = schedule.network_rate(step)
    for group in optimizer.param_groups:
        kind = group["kind"]
        if kind == "soft_mask":
            group["lr"] = schedule.constant_rate(schedule.settings["soft_mask_learning_rate"], step)
        elif kind in ("gate", "keep"):
            group["lr"] = schedule.constant_rate(GATE_LEARNING_RATE, step)
        elif kind == "lngram":
            group["lr"] = rate * LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER
        else:
            group["lr"] = rate


def auxiliary_clip_buckets(model) -> dict[str, list[torch.nn.Parameter]]:
    """Per-module parameter buckets for independent auxiliary gradient clipping (H197)."""
    buckets = {prefix.rstrip("."): [] for prefix in AUXILIARY_NETWORKS}
    for name, parameter in model.named_parameters():
        for prefix in AUXILIARY_NETWORKS:
            if name.startswith(prefix):
                buckets[prefix.rstrip(".")].append(parameter)
                break
    return buckets


def _parameter_norm(parameters) -> float:
    squares = [parameter.grad.double().square().sum() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


def clip_gradients(optimizer, maximum: float, *,
                   auxiliary_buckets: dict[str, list[torch.nn.Parameter]] | None = None
                   ) -> tuple[float, float, dict[str, float]]:
    """Clip network groups jointly at `maximum`, clip each auxiliary module independently at
    `maximum` (H197), and leave `clipped is False` groups (soft_mask, gate, keep) unclipped.

    Returns `(network_norm, unclipped_norm, auxiliary_norms)` before clipping. Every norm must be
    finite: a non-finite gradient never reaches AdamW.
    """
    network = _parameter_norm(
        parameter for group in optimizer.param_groups if group["clipped"] is True for parameter in group["params"]
    )
    others = _parameter_norm(
        parameter for group in optimizer.param_groups if group["clipped"] is False for parameter in group["params"]
    )
    if not math.isfinite(network) or not math.isfinite(others):
        raise FloatingPointError(f"non-finite gradient: network norm {network}, unclipped norm {others}")
    if network > maximum:
        scale = maximum / network
        for group in optimizer.param_groups:
            if group["clipped"] is True:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
    if auxiliary_buckets is None:
        auxiliary_buckets = {
            group["kind"]: group["params"]
            for group in optimizer.param_groups if group["clipped"] == "per_module"
        }
    aux_norms: dict[str, float] = {}
    for bucket_name, parameters in auxiliary_buckets.items():
        bucket_norm = _parameter_norm(parameters)
        if not math.isfinite(bucket_norm):
            raise FloatingPointError(f"non-finite gradient: auxiliary {bucket_name} norm {bucket_norm}")
        aux_norms[bucket_name] = bucket_norm
        if bucket_norm > maximum:
            scale = maximum / bucket_norm
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
    return network, others, aux_norms


@dataclass
class FlowUpdate:
    """Flows Σ_d w(t_d)·F_d of both channels, reach Σ_d ρ_d, and the documents and target variables
    they come from (`UpdateFlows`). Each family is `(initial [S], transition [5, S, S])`."""

    positive: tuple[torch.Tensor, torch.Tensor]
    negative: tuple[torch.Tensor, torch.Tensor]
    reach: tuple[torch.Tensor, torch.Tensor]
    documents: int
    targets: int

    def add(self, other: "FlowUpdate") -> None:
        for name in ("positive", "negative", "reach"):
            setattr(self, name, tuple(a + b for a, b in zip(getattr(self, name), getattr(other, name), strict=True)))
        self.documents += other.documents
        self.targets += other.targets

    def check(self) -> None:
        for name in ("positive", "negative", "reach"):
            for flow in getattr(self, name):
                if not torch.isfinite(flow).all() or (flow < 0).any():
                    raise FloatingPointError(f"non-finite or negative {name} circuit flow")


def update_rows(weights, positive, negative, reach, alpha):
    """One Eq. (27) step on normalised log rows `[..., n, c]` with flows `[..., n, c]` and reach `[..., n, 1]`.

    ω′ ∝ ω·(ωρ + αF⁺)/(ωρ + αF⁻), in log space. A row without flow or without reach keeps its
    weights; an updated child keeps at least `LEAST_LOG_WEIGHT`, or its own log weight below it; a
    child of zero weight stays absent (`update_rows`).
    """
    if alpha == 0:
        return weights
    base = weights + reach.log()
    numerator = torch.logaddexp(base, positive.log() + math.log(alpha))
    denominator = torch.logaddexp(base, negative.log() + math.log(alpha))
    proposal = weights + (numerator - denominator).masked_fill(weights.isneginf(), 0)
    normalised = proposal - proposal.logsumexp(-1, keepdim=True)
    floored = normalised.maximum(weights.clamp_max(LEAST_LOG_WEIGHT))
    unchanged = ~((positive > 0) | (negative > 0)).any(-1, keepdim=True) | (reach == 0)
    return torch.where(unchanged, weights, floored)


class CircuitOptimizer:
    """The circuit's intrinsic parameters take Eq. (9) steps, never a gradient step and never a clip.

    Updates add their flows to pending sums. Once the pending target variables reach the phase's
    threshold, the per-document averages F_B = ΣF/D and ρ̄ = Σρ/D are folded into the momentum, and
    one step uses the bias-corrected momentum at the step α of that update (`CircuitMomentum`).
    """

    def __init__(self, circuit, schedule: Schedule):
        self.circuit, self.schedule = circuit, schedule
        self.steps = 0
        self.pending = None
        self.momentum = None

    @torch.no_grad()
    def accumulate(self, update: FlowUpdate, step: int) -> dict:
        update.check()
        reach = (update.reach[0], update.reach[1].sum(-1))  # source-state occupancy `[S]`, `[5, S]`
        update = FlowUpdate(update.positive, update.negative, reach, update.documents, update.targets)
        if self.pending is None:
            self.pending = update
        else:
            self.pending.add(update)
        report = {"documents": update.documents, "targets": update.targets, "pending_targets": self.pending.targets,
                  "threshold": self.schedule.accumulation_targets, "step_taken": False}
        if self.pending.targets < self.schedule.accumulation_targets:
            return report
        pending, self.pending = self.pending, None
        beta = CIRCUIT_FLOW_MOMENTUM
        average = {name: tuple(flow / pending.documents for flow in getattr(pending, name))
                   for name in ("positive", "negative", "reach")}
        if self.momentum is None:
            self.momentum = {name: tuple(torch.zeros_like(flow) for flow in flows) for name, flows in average.items()}
        self.momentum = {name: tuple(old * beta + new * (1 - beta) for old, new in zip(self.momentum[name], flows, strict=True))
                         for name, flows in average.items()}
        self.steps += 1
        scale = 1 - beta ** self.steps
        positive, negative, reach = (tuple(flow / scale for flow in self.momentum[name])
                                     for name in ("positive", "negative", "reach"))
        alpha = self.schedule.circuit_step(step)
        circuit = self.circuit
        if not torch.isfinite(circuit.initial).logical_or(circuit.initial.isneginf()).all() \
                or not torch.isfinite(circuit.transition).logical_or(circuit.transition.isneginf()).all():
            raise FloatingPointError("non-finite intrinsic circuit weights")
        initial = update_rows(circuit.initial.unsqueeze(0), positive[0].unsqueeze(0), negative[0].unsqueeze(0),
                              reach[0].sum().reshape(1, 1), alpha).squeeze(0)
        transition = update_rows(circuit.transition, positive[1], negative[1], reach[1].unsqueeze(-1), alpha)
        if torch.isnan(initial).any() or torch.isnan(transition).any() or (initial == torch.inf).any() \
                or (transition == torch.inf).any():
            raise FloatingPointError("non-finite circuit Eq. (9) update")
        circuit.initial.copy_(initial)
        circuit.transition.copy_(transition)
        report.update(step_taken=True, alpha=alpha)
        return report

    def state_dict(self) -> dict:
        return {"steps": self.steps, "pending": self.pending, "momentum": self.momentum}

    def load_state_dict(self, state: dict) -> None:
        self.steps, self.pending, self.momentum = state["steps"], state["pending"], state["momentum"]
