"""Field-state embeddings and the query presented to the two text reads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from dre.encoder.rust_weights import copy_linear_weight, copy_tensor
from dre.head.keep import KEEP_SCALAR_WIDTH


FIELD_QUERY_KINDS = ("revealed", "input_strength", "supplied", "entropy", "log_size")
FIELD_QUERY_FIELDS = 5


def field_query_width(hidden: int, kind_width: int = KEEP_SCALAR_WIDTH) -> int:
    """Five field vectors, every plain number, and one widened vector per kind."""
    return FIELD_QUERY_FIELDS * hidden + len(FIELD_QUERY_KINDS) * (FIELD_QUERY_FIELDS + kind_width)


def _project(layer, values, earlier_inputs, earlier_outputs):
    """The dense product in blocks, retaining the earlier product's reduction order."""
    earlier = F.linear(values[..., :earlier_inputs], layer.weight[:earlier_outputs, :earlier_inputs],
                       layer.bias[:earlier_outputs])
    earlier = earlier + F.linear(values[..., earlier_inputs:], layer.weight[:earlier_outputs, earlier_inputs:])
    if earlier_outputs == layer.out_features:
        return earlier
    added = F.linear(values, layer.weight[earlier_outputs:], layer.bias[earlier_outputs:])
    return torch.cat((earlier, added), -1)


class FieldQuery(nn.Module):
    def __init__(self, hidden: int, endpoint_rank: int | None = None, kind_width: int = KEEP_SCALAR_WIDTH):
        super().__init__()
        self.hidden = hidden
        self.rank = math.isqrt(hidden) + int(math.isqrt(hidden) ** 2 != hidden) if endpoint_rank is None else endpoint_rank
        # Extra adaptation of S1's input network (H174): the D3 mixtures themselves
        # stay unchanged. Only their read and the plain-number read are learned here.
        self.earlier_inputs = FIELD_QUERY_FIELDS * (hidden + len(FIELD_QUERY_KINDS) - 1)
        self.earlier_hidden = 2 * hidden  # The trained 12400 network's two hidden layers.
        width = field_query_width(hidden, kind_width)
        self.normalisation = nn.Parameter(torch.ones(FIELD_QUERY_FIELDS))
        self.widen_first = nn.ModuleList(nn.Linear(FIELD_QUERY_FIELDS, kind_width) for _ in FIELD_QUERY_KINDS)
        self.widen_second = nn.ModuleList(nn.Linear(kind_width, kind_width) for _ in FIELD_QUERY_KINDS)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.output = nn.Linear(width, hidden)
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
        self._embed_rust_query(tensors)
        for name in ("slot_contrast", "source_query_position"):
            copy_linear_weight(getattr(self, name), tensors, f"{name}.weight")
            copy_tensor(getattr(self, name).bias, tensors, f"{name}.bias") if getattr(self, name).bias is not None else None
        copy_linear_weight(self.endpoint_interaction_out, tensors, "endpoint_interaction_out.weight")
        for name in ("step_bias", "relation_mask", "inactive_endpoint"):
            copy_tensor(getattr(self, name), tensors, name)
        copy_tensor(self.query_norm.weight, tensors, "query_norm.gamma")
        for family in ("soft_mask_relation", "soft_mask_endpoint"):
            for index, parameter in enumerate(getattr(self, family)):
                copy_tensor(parameter, tensors, f"{family}.{index}")

    def new_parameter_names(self) -> set[str]:
        """Parameters with no tensor in snapshot 12400; the dense layers are embedded."""
        return {name for name, _ in self.named_parameters()
                if name == "normalisation" or name.startswith(("widen_first.", "widen_second."))}

    def embedded_parameter_growth(self) -> int:
        """Extra elements of the three enlarged tensors, excluding the new parameters."""
        earlier = self.earlier_hidden * (self.earlier_inputs + 1)
        earlier += self.earlier_hidden * (self.earlier_hidden + 1)
        earlier += self.hidden * (self.earlier_hidden + 1)
        return sum(parameter.numel() for layer in (self.first, self.second, self.output)
                   for parameter in layer.parameters()) - earlier

    @torch.no_grad()
    def _embed_rust_query(self, tensors):
        sizes = ((self.first, "field_query_in", self.earlier_inputs, self.earlier_hidden),
                 (self.second, "field_query_mid", self.earlier_hidden, self.earlier_hidden),
                 (self.output, "field_query_out", self.earlier_hidden, self.hidden))
        for layer, name, inputs, outputs in sizes:
            copy_tensor(layer.weight[:outputs, :inputs], {name + ".weight": tensors[name + ".weight"].t()},
                        name + ".weight")
            copy_tensor(layer.bias[:outputs], tensors, name + ".bias")
            # The first layer can already read the widened kinds: they start at zero.
            # Its new log-size inputs alone must be silent at conversion.
            stop = self.earlier_inputs + FIELD_QUERY_FIELDS if layer is self.first else layer.in_features
            layer.weight[:outputs, inputs:stop].zero_()
        self.normalisation.zero_()
        for layer in self.widen_second:
            layer.weight.zero_()
            layer.bias.zero_()

    def features(self, fields, plain):
        """Join five D3 vectors and the revealed, strength, supplied and entropy kinds."""
        log_sizes = tuple((vector.square().mean(-1, keepdim=True) + self.query_norm.eps).log() * .5
                          for vector in fields)
        vectors = tuple(vector * (-log_size * degree).exp()
                        for vector, log_size, degree in zip(fields, log_sizes, self.normalisation.unbind()))
        kinds = (*plain, torch.cat(log_sizes, -1))
        widened = tuple(F.gelu(second(F.gelu(first(values))))
                        for first, second, values in zip(self.widen_first, self.widen_second, kinds))
        return torch.cat((*vectors, *kinds, *widened), -1)

    def read_features(self, features):
        """Two full-width GELU layers and a head-width linear output."""
        first = F.gelu(_project(self.first, features, self.earlier_inputs, self.earlier_hidden))
        second = F.gelu(_project(self.second, first, self.earlier_hidden, self.earlier_hidden))
        return _project(self.output, second, self.earlier_hidden, self.hidden)

    def read_fields(self, fields, plain):
        return self.read_features(self.features(fields, plain))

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
        # The previous law's entropy enters at the field's soft strength, as its values do (D3): at zero
        # strength a soft row reads exactly what a row without soft feedback reads.
        plain = (revealed.to(relation.dtype), strength, supplied.to(relation.dtype),
                 torch.zeros_like(revealed, dtype=relation.dtype) if soft is None else soft.entropy * strength)
        field_input = self.features((relation, s0, s1, o0, o1), plain)
        field = self.read_features(field_input)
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
