"""The loss terms of one microbatch: the clean event under one fixed joint, its inverse-noise survivor
projection, the trusted missing count and the direct role-pointer supervision.

Ports `rollout` (attached part), `supervised_count`, `role_pointer_losses` and `UpdateFlows::new` of
`rust/src/train/production_triplet.rs` and `production_circuit_optimizer.rs`.
"""

from dataclasses import dataclass
from itertools import product

import torch

from dre.circuit.call import Conditioned
from dre.circuit.circuit import local_token
from dre.circuit.evidence import ChainEvidence, Hidden, conjunction
from dre.circuit.log_space import log_sum, scatter_log_sum, sum_rows, take_rows
from dre.train.optimizer import FlowUpdate


@dataclass
class LossTerms:
    """Per document `[D]`. `content` is −log P(T | C); `forward_extra` is (w(t) − 1)·(−log P(B | C));
    `empty_extra` is w_empty·(−log P(E | T⁺ ∧ A ∧ C)) for Horvitz-Thompson EMPTY balance."""

    content: torch.Tensor
    forward_hidden: torch.Tensor
    forward_extra: torch.Tensor
    count: torch.Tensor
    linker: torch.Tensor
    role_argument: torch.Tensor
    empty_extra: torch.Tensor | None = None

    @property
    def per_document(self):
        base = self.content + self.forward_extra + self.count + self.linker + self.role_argument
        return base if self.empty_extra is None else base + self.empty_extra

    def total(self, documents):
        """The update's document mean: `documents` is the whole logical batch, not this microbatch."""
        return self.per_document.sum() / documents

    def report(self):
        return {name: value.detach().tolist() for name, value in vars(self).items() if value is not None}


def count_loss(log_probabilities, targets):
    """−log q(missing) where a complete inventory gives the missing count; zero where it is unknown."""
    result = log_probabilities.new_zeros(len(targets))
    rows = [row for row, target in enumerate(targets) if target is not None]
    if rows:
        index = torch.tensor(rows, device=log_probabilities.device)
        values = torch.tensor([targets[row] for row in rows], device=log_probabilities.device)
        result = result.index_copy(0, index, -log_probabilities[index, values])
    return result


@dataclass
class EventLoss:
    content: torch.Tensor  # [D] −log P(T | C); zero on a document without a target variable
    forward_hidden: torch.Tensor  # [D] −log P(B | C); zero on a document without forward-hidden fields
    #: Zero log-ω perturbations read by ℓ(T ∧ C) and ℓ(B ∧ C), and by ℓ(C). After the backward
    #: pass of the loss their gradients are the Eq. (9) flows.
    positive: tuple[torch.Tensor, torch.Tensor]
    negative: tuple[torch.Tensor, torch.Tensor]
    conditioned: Conditioned
    empty_conditional: torch.Tensor | None = None  # [D] −log P(E | T⁺ ∧ A ∧ C) on complete docs with EMPTY slots


def event_loss(call, targets, conditions, forward_targets, scored, positive_targets=None) -> EventLoss | None:
    """NLL(T | C), NLL(B | C), and optional conditional EMPTY NLL(E | T⁺ ∧ A ∧ C) under one joint
    and one condition C; None without scored variables.

    `forward_targets[d]` is the projected event B of document d, or None. `positive_targets[d]` is
    the positive-and-absent event T⁺ ∧ A (leaving EMPTY slots Hidden) on completely labelled
    documents that carry EMPTY targets, or None. The log evidences share the condition's leaf
    banks; a field revealed in C passes no gradient to its potential.
    """
    if not any(scored):
        return None
    conditioned = call.conditioned(conditions, fixed_without_gradient=True)
    positive, negative = call.flow_leaves(), call.flow_leaves()
    joint = [conjunction(target, condition) for target, condition in zip(targets, conditions, strict=True)]
    rows = [row for row, target in enumerate(forward_targets) if target is not None]
    pos_rows = ([] if positive_targets is None else
                [row for row, target in enumerate(positive_targets) if target is not None])
    evidence = [conditions, joint]
    fwd_index = None
    if rows:
        fwd_index = len(evidence)
        evidence.append([conjunction(target, condition) if target is not None else condition
                         for target, condition in zip(forward_targets, conditions, strict=True)])
    pos_index = None
    if pos_rows:
        pos_index = len(evidence)
        evidence.append([conjunction(target, condition) if target is not None else condition
                         for target, condition in zip(positive_targets, conditions, strict=True)])
    parts = call.prepare_partitions(evidence, conditioned)
    denominator = call.log_evidence_conditioned(conditions, conditioned, negative, programs=parts[0])
    numerator = call.log_evidence_conditioned(joint, conditioned, positive, programs=parts[1])
    content = (denominator - numerator) * denominator.new_tensor(scored)
    hidden = torch.zeros_like(content)
    if rows:
        score = denominator - call.log_evidence_conditioned(evidence[fwd_index], conditioned, positive,
                                                            programs=parts[fwd_index])
        index = torch.tensor(rows, device=score.device)
        hidden = hidden.index_copy(0, index, score[index])
    empty_conditional = torch.zeros_like(content)
    if pos_rows:
        # −log P(E | T⁺ ∧ A ∧ C) = log Z(T⁺ ∧ A ∧ C) − log Z(T⁺ ∧ E ∧ A ∧ C).
        # Positive-joint log Z enters `negative` flow leaves and `numerator` enters `positive` flow
        # leaves, preserving nonnegative balanced Eq. (9) flows.
        pos_log_z = call.log_evidence_conditioned(evidence[pos_index], conditioned, negative,
                                                  programs=parts[pos_index])
        empty_score = pos_log_z - numerator
        index = torch.tensor(pos_rows, device=empty_score.device)
        empty_conditional = empty_conditional.index_copy(0, index, empty_score[index])
    return EventLoss(content, hidden, positive, negative, conditioned, empty_conditional)


def flow_update(event: EventLoss, call, scored, target_variables, documents) -> FlowUpdate:
    """Σ_d (w(t_d) / V_d)·F_d of this microbatch, read after the loss's backward pass.

    Necessary task adaptation (H196): documents have variable target-variable counts V_d (1..1280)
    unlike S1/S2 fixed block length N. The neural loss divides each document's circuit event terms
    by `documents * max(1, V_d)`; `flow_update` multiplies out `documents` and scales `reach` by
    `1 / max(1, V_d)` so positive, negative, and reach stay dimensionally consistent in Eq. (9).
    """
    positive = tuple(-documents * leaf.grad for leaf in event.positive)
    negative = tuple(documents * leaf.grad for leaf in event.negative)
    reach_weights = [float(flag) / max(1, count) for flag, count in zip(scored, target_variables, strict=True)]
    reach = call.reach([ChainEvidence.hidden(count) for count in call.counts], reach_weights)
    return FlowUpdate(positive, negative, reach, sum(scored), sum(target_variables))


def role_pointer_loss(frame, targets, conditions, placements, conditioned=None):
    """H152: supervise head pointers directly, using the same directed pair law but no state table."""
    call = frame.circuit
    physical = frame.heads.endpoint_log_potential[0].shape[-1]
    result = call.potentials[0].new_zeros(call.documents)
    start_points = [[], []]  # (term, document, slot, token, byte)
    ends = {}  # (document, slot, role, start key) -> [(term, end token, end byte)]
    term_role, role_document = [], []
    for d, (document, target, condition, placement) in enumerate(
        zip(frame.documents, targets, conditions, placements, strict=True)
    ):
        for q, fact in enumerate(placement):
            if fact is None:
                continue
            for role, start in enumerate((1, 3)):
                end = start + 1
                score_start = isinstance(condition.fields[q][start], Hidden)
                score_end = isinstance(condition.fields[q][end], Hidden)
                if not (score_start or score_end):
                    continue
                pairs = target.endpoint_pairs(q, role)
                if pairs is None:
                    pairs = product(target.fields[q][start].points, target.fields[q][end].points)
                projected = {}
                for first, last in pairs:
                    a = local_token(document, physical, call.classes(start), first.token), first.byte
                    b = local_token(document, physical, call.classes(end), last.token), last.byte
                    key = call.alias_host[d][a[0]][a[1]]
                    projected[(*a, *b) if score_start and score_end else a if score_start else (key, *b)] = (a, b, key)
                for a, b, key in projected.values():
                    term = len(term_role)
                    term_role.append(len(role_document))
                    if score_start:
                        start_points[role].append((term, d, q, *a))
                    if score_end:
                        ends.setdefault((d, q, role, key), []).append((term, *b))
                role_document.append(d)
    if not role_document:
        return result, 0
    if conditioned is None:
        conditioned = call.conditioned(conditions, fixed_without_gradient=True)
    device = call.device
    terms = result.new_zeros(len(term_role))
    for role, points in enumerate(start_points):
        if not points:
            continue
        term, d, q, t, b = torch.tensor(points, device=device).unbind(1)
        bank = conditioned.banks[1 + 2 * role]
        potential = bank.potential
        token = take_rows(potential, d, q, t) - take_rows(log_sum(potential, -1), d, q)
        byte = bank.byte_law.base_rows(d, q, t)
        at = torch.arange(len(term), device=device)
        terms = terms.index_copy(0, term, token + byte[at, b])

    keyed = conditioned.banks[2].keyed
    if ends:
        width, classes = call.byte_source.shape[-2:]
        # End rows use no state table. Replay byte weights instead of saving every row for backward.
        row_bytes = 6 * width * classes * result.element_size()
        tile_size = max(1, call.program_workspace() // row_bytes)
        requests = list(ends)

        for first in range(0, len(requests), tile_size):
            tile = requests[first:first + tile_size]
            points = [(row, t, b, term) for row, key in enumerate(tile) for term, t, b in ends[key]]
            at = torch.tensor(tile, device=device).unbind(1)
            row, t, b, term = torch.tensor(points, device=device).unbind(1)
            scores = keyed.head_point_scores(*at, row, t, b)
            terms = terms.index_copy(0, term, terms[term] + scores)
    roles = scatter_log_sum(terms.unsqueeze(-1), torch.tensor(term_role, device=device), len(role_document)).squeeze(-1)
    owners = torch.tensor(role_document, device=device)
    # Necessary task adaptation (H196): average per coupled role-pair target (D11) so dense
    # documents do not outweigh sparse ones inside the global gradient clip.
    counts = torch.bincount(owners, minlength=call.documents).clamp_min(1).to(roles.dtype)
    return sum_rows(-roles.clamp_max(0), owners, call.documents) / counts, len(role_document)
