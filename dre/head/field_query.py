"""Field-state embeddings and the query presented to the two text reads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor


class FieldQuery(nn.Module):
    def __init__(self, hidden: int, endpoint_rank: int | None = None):
        super().__init__()
        self.hidden = hidden
        self.rank = math.isqrt(hidden) + int(math.isqrt(hidden) ** 2 != hidden) if endpoint_rank is None else endpoint_rank
        self.field_query_in = nn.Linear(5 * hidden + 20, 2 * hidden)
        self.field_query_mid = nn.Linear(2 * hidden, 2 * hidden)
        self.field_query_out = nn.Linear(2 * hidden, hidden)
        self.endpoint_interaction_out = nn.Linear(self.rank, hidden, bias=False)
        self.slot_contrast = nn.Linear(2 * hidden, hidden)
        self.source_query_position = nn.Linear(hidden, hidden, bias=False)
        self.query_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.step_bias = nn.Parameter(torch.empty(hidden))
        self.relation_mask = nn.Parameter(torch.empty(hidden))
        self.inactive_endpoint = nn.Parameter(torch.empty(4, hidden))
        for parameter in (self.step_bias, self.relation_mask, self.inactive_endpoint):
            nn.init.normal_(parameter, std=0.02)
        self.soft_mask_relation = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(3)])
        self.soft_mask_endpoint = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(3)])

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        for name in ("field_query_in", "field_query_mid", "field_query_out", "slot_contrast", "source_query_position"):
            copy_linear_weight(getattr(self, name), tensors, f"{name}.weight")
            copy_tensor(getattr(self, name).bias, tensors, f"{name}.bias") if getattr(self, name).bias is not None else None
        copy_linear_weight(self.endpoint_interaction_out, tensors, "endpoint_interaction_out.weight")
        for name in ("step_bias", "relation_mask", "inactive_endpoint"):
            copy_tensor(getattr(self, name), tensors, name)
        copy_tensor(self.query_norm.weight, tensors, "query_norm.gamma")
        for family in ("soft_mask_relation", "soft_mask_endpoint"):
            for index, parameter in enumerate(getattr(self, family)):
                copy_tensor(parameter, tensors, f"{family}.{index}")

    def soft_strength(self, entropy: torch.Tensor, revealed: torch.Tensor, present: torch.Tensor,
                      closed: torch.Tensor | None = None) -> torch.Tensor:
        params = [self.soft_mask_relation, self.soft_mask_endpoint]
        pieces = []
        for field in range(5):
            scalars = params[0 if field == 0 else 1]
            scale = torch.sigmoid(scalars[0])
            steepness = F.softplus(scalars[1])
            centre = -F.softplus(scalars[2])
            value = scale * torch.sigmoid((-entropy[..., field:field + 1] - centre) * steepness)
            pieces.append(value)
        strength = torch.cat(pieces, -1) * present * (~revealed.bool()).to(entropy.dtype)
        return strength if closed is None else strength.masked_fill(closed.unsqueeze(-1), 0)

    def field_embeddings(self, relation_values, token_values, byte_values, inactive_values, revealed_interactions,
                         relations, revealed, soft, source_values, offsets, closed):
        """Mix exact field values with the previous call's revisable marginal."""
        relation_mask = revealed[..., 0:1].to(relations.dtype)
        relation_soft = torch.zeros_like(relation_values) if soft is None else soft.relation
        relation_strength = torch.zeros_like(revealed, dtype=relation_values.dtype) if soft is None else self.soft_strength(
            soft.entropy, revealed, soft.present, closed)
        relation_lambda = relation_strength[..., 0:1]
        relation_mass = relation_values * relation_mask + relation_soft * relation_lambda
        relation = self.relation_mask.view(1, 1, -1) * (1 - relation_mask - relation_lambda)
        relation = relation + relation_mass @ relations
        endpoints = []
        # Joint token/byte moments keep endpoint aliases from losing their interaction.
        for field in range(4):
            r = revealed[..., field + 1:field + 2].to(source_values.dtype)
            token = token_values[:, :, field] * r
            byte = byte_values[:, :, field] * r
            inactive = inactive_values[:, :, field:field + 1] * r
            interaction = revealed_interactions[:, :, field] * r
            lam = relation_strength[..., field + 1:field + 2]
            if soft is not None:
                token = token + soft.token[:, :, field] * lam
                byte = byte + soft.byte[:, :, field] * lam
                inactive = inactive + soft.inactive[:, :, field:field + 1] * lam
                interaction = interaction + soft.endpoint_interactions[:, :, field] * lam
            mask = self._pointer_masks[field].view(1, 1, -1) * (1 - r - lam)
            expected = torch.einsum("bqt,bth->bqh", token, source_values)
            endpoint = mask + expected + inactive * self.inactive_endpoint[field].view(1, 1, -1)
            endpoint = endpoint + byte @ offsets + self.endpoint_interaction_out(interaction)
            endpoints.append(endpoint)
        return relation, endpoints, relation_strength

    def bind_pointer_embeddings(self, masks: torch.Tensor):
        # The masks are the pointer head's parameter. A plain attribute keeps them under that one
        # name: registered here too, a call would rename the parameter and add a state-dict key
        # that a model which has not been called yet does not have.
        object.__setattr__(self, "_pointer_masks", masks)

    def forward(self, relations, relation_values, token_values, byte_values, inactive_values, revealed_interactions,
                revealed, supplied, soft, source_values, offsets, positions, slot_document, slot_valid, closed):
        relation, endpoints, strength = self.field_embeddings(
            relation_values, token_values, byte_values, inactive_values, revealed_interactions,
            relations, revealed, soft, source_values, offsets, closed)
        s0, s1, o0, o1 = endpoints
        field_input = torch.cat((relation, s0, s1, o0, o1, revealed.to(relation.dtype), strength,
                                 supplied.to(relation.dtype), torch.zeros_like(revealed, dtype=relation.dtype) if soft is None else soft.entropy), -1)
        field = self.field_query_out(F.gelu(self.field_query_mid(F.gelu(self.field_query_in(field_input)))))
        valid = slot_valid.unsqueeze(-1).to(field.dtype)
        doc = slot_document
        same = (doc.unsqueeze(1) == doc.unsqueeze(2)) & (doc.unsqueeze(1) >= 0)
        same = same & ~torch.eye(doc.shape[1], device=doc.device, dtype=torch.bool).unsqueeze(0)
        other_sum = torch.bmm(same.to(field.dtype), field * valid)
        count = same.sum(-1, keepdim=True).clamp_min(1).to(field.dtype)
        other_mean = other_sum / count
        contrast = self.slot_contrast(torch.cat((field, field - other_mean), -1))
        query = self.query_norm(self.source_query_position(positions) + field + contrast + self.step_bias)
        return query.masked_fill(~slot_valid.unsqueeze(-1), 0), field_input, field, contrast, strength, (s0, o0)
