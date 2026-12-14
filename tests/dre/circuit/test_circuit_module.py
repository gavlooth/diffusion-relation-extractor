"""The circuit module: trained weights load by name, documents packed in one row equal the same
documents in separate rows, padding changes nothing, and gradients reach every head input."""

import pytest
import torch

from dre.circuit.circuit import ChainCircuit, ChainDocument, HeadOutputs, compact_evidence, endpoints_to_rows
from dre.circuit.evidence import ChainEvidence, Point, Points, Values
from dre.testing.gradients import assert_gradients

HIDDEN, STATES, GROUPS, RELATIONS, BYTES = 6, 4, 2, 3, 2


def test_endpoint_rows_expand_the_packed_slot_axis_at_physical_token_width():
    values = torch.arange(16).reshape(2, 1, 4, 2)
    documents = [ChainDocument(0, 0, 2, (0,)), ChainDocument(1, 0, 0, (0,))]
    expected = values.new_full((2, 3, 4, 2), -1)
    expected[0, 0] = values[0, 0]
    expected[1, 0, [0, 3]] = values[1, 0, [0, 3]]
    torch.testing.assert_close(endpoints_to_rows(values, documents, 2, 3, 4, -1), expected)


def circuit(seed=0) -> ChainCircuit:
    torch.manual_seed(seed)
    module = ChainCircuit(HIDDEN, STATES, GROUPS).double()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.5)
        module.initial.copy_(torch.log_softmax(module.initial, 0))
        module.transition.copy_(torch.log_softmax(module.transition, -1))
    return module


def test_common_gate_offset_cancels_before_adding_edge_residual():
    module = circuit().float()
    hidden = torch.zeros((1, 1, HIDDEN))
    zero = torch.zeros((1, 1, GROUPS, GROUPS))
    offset = zero + torch.tensor([2**27, -2**27]).reshape(1, 1, GROUPS, 1)
    baseline = module.edge_log_gates(hidden, zero)
    shifted = module.edge_log_gates(hidden, offset)
    torch.testing.assert_close(shifted.log_softmax(-1), baseline.log_softmax(-1))


def outside_bytes(tokens: int) -> torch.Tensor:
    outside = torch.zeros(tokens + 1, BYTES, dtype=torch.bool)
    outside[::2, 1] = True
    outside[tokens, 1] = True  # NONE has the single offset 0
    return outside


def heads_for(rows: int, queries: int, tokens: int, generator) -> tuple:
    randn = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
    heads = HeadOutputs(
        relations=randn(RELATIONS, HIDDEN), relation_log_potential=randn(rows, queries, RELATIONS),
        endpoint_log_potential=[randn(rows, queries, tokens + 1) for _ in range(4)],
        byte_queries=randn(4, rows, queries, BYTES), byte_source=randn(rows, tokens + 1, BYTES),
        transition_log_gates=randn(rows, queries, GROUPS, GROUPS), initial_log_gates=randn(rows, queries, GROUPS),
        no_relation=0, relation_soft=randn(rows, queries, RELATIONS), canonical=randn(4, rows, queries, 5))
    return heads, randn(rows, tokens + 1, HIDDEN), randn(rows, queries, HIDDEN)


def alias_map(documents, width):
    """Every legal (token, byte) its own boundary, NONE last."""
    out = []
    for document in documents:
        alias = torch.full((width, BYTES), -1, dtype=torch.long)
        count = 0
        for token in range(document.length):
            for byte in range(BYTES if token % 2 else 1):
                alias[token, byte] = count
                count += 1
        alias[width - 1, 0] = 4
        out.append(alias)
    return torch.stack(out)


def evidence_pair():
    first = ChainEvidence.hidden(2)
    first.fields[0][0] = Values((1,))
    first.fields[1][1] = Points((Point(1, 1),))
    second = ChainEvidence.hidden(1)
    second.fields[0][3] = Values((0,))
    return [first, second]


def test_documents_packed_in_one_row_equal_the_documents_in_separate_rows():
    module = circuit()
    generator = torch.Generator().manual_seed(3)
    tokens, queries = 6, 4
    heads, values, hidden = heads_for(1, queries, tokens, generator)
    packed = [ChainDocument(0, 0, 2, (0, 1)), ChainDocument(0, 3, 4, (2,))]  # token 5 and slot 3 are padding
    width = 4
    call = module.call(heads, values, outside_bytes(tokens).unsqueeze(0), packed, hidden, alias_map(packed, width))
    log_z = call.log_evidence(evidence_pair())

    # The same documents, each alone in its own row of a wider batch.
    separate = [ChainDocument(0, 0, 2, (0, 1)), ChainDocument(1, 0, 1, (1,))]
    queries_map = [[0, 1, 3, 3], [3, 2, 3, 3]]  # row 1 slot 1 holds packed slot 2
    tokens_map = [[0, 1, 2, 5, 5, 5, 6], [3, 4, 5, 5, 5, 5, 6]]

    def slots_of(tensor):  # [1, Q, ...] → [2, Q, ...]
        return torch.stack([tensor[0, queries_map[r]] for r in range(2)])

    def tokens_of(tensor):  # [1, T+1, ...] → [2, T+1, ...]
        return torch.stack([tensor[0, tokens_map[r]] for r in range(2)])

    def slot_tokens(tensor):  # [1, Q, T+1]
        return torch.stack([tensor[0][queries_map[r]][:, tokens_map[r]] for r in range(2)])

    rows = HeadOutputs(
        relations=heads.relations, relation_log_potential=slots_of(heads.relation_log_potential),
        endpoint_log_potential=[slot_tokens(p) for p in heads.endpoint_log_potential],
        byte_queries=torch.stack([slots_of(q) for q in heads.byte_queries]), byte_source=tokens_of(heads.byte_source),
        transition_log_gates=slots_of(heads.transition_log_gates), initial_log_gates=slots_of(heads.initial_log_gates),
        no_relation=0, relation_soft=slots_of(heads.relation_soft), canonical=torch.stack([slots_of(c) for c in heads.canonical]))
    outside = tokens_of(outside_bytes(tokens).unsqueeze(0))
    outside[1, 2:6] = True  # padding positions of the second row
    alone = module.call(rows, tokens_of(values), outside, separate, slots_of(hidden), alias_map(separate, width))
    assert torch.allclose(alone.log_evidence(evidence_pair()), log_z, atol=1e-12, rtol=0)

    # Values at padding positions and at the unused slot change nothing.
    heads.endpoint_log_potential[0][0, 3] += 5.0
    heads.relation_log_potential[0, 3] += 5.0
    values[0, 5] += 3.0
    heads.byte_source[0, 5] += 3.0
    again = module.call(heads, values, outside_bytes(tokens).unsqueeze(0), packed, hidden, alias_map(packed, width))
    assert torch.allclose(again.log_evidence(evidence_pair()), log_z, atol=1e-12, rtol=0)


def test_gradients_reach_every_head_input():
    module = circuit(1)
    generator = torch.Generator().manual_seed(4)
    tokens, queries = 4, 3
    heads, values, hidden = heads_for(1, queries, tokens, generator)
    documents = [ChainDocument(0, 0, 1, (0, 1)), ChainDocument(0, 2, 3, (2,))]
    alias = alias_map(documents, 3)
    evidence = evidence_pair()

    def log_z(values, hidden, relations, relation, start, gates, byte_source):
        found = HeadOutputs(**{**heads.__dict__, "relations": relations, "relation_log_potential": relation,
                               "endpoint_log_potential": [start] + heads.endpoint_log_potential[1:],
                               "transition_log_gates": gates, "byte_source": byte_source})
        call = module.call(found, values, outside_bytes(tokens).unsqueeze(0), documents, hidden, alias)
        return call.log_evidence(evidence)

    assert_gradients(log_z, values, hidden, heads.relations, heads.relation_log_potential,
                     heads.endpoint_log_potential[0], heads.transition_log_gates, heads.byte_source)


def test_physical_evidence_moves_to_each_documents_own_axis():
    documents = [ChainDocument(0, 0, 2, (0,)), ChainDocument(0, 3, 4, (1,))]
    physical = 7  # six tokens and NONE
    evidence = ChainEvidence.hidden(1)
    evidence.fields[0][1] = Values((4, 6, 7))  # a token of the second document, NONE, inactive
    evidence.fields[0][2] = Points((Point(3, 1), Point(1, 0)))
    first, second = compact_evidence([evidence, evidence], documents, physical)
    assert first.fields[0][1] == Values((3, 4)) and second.fields[0][1] == Values((1, 3, 4))
    assert first.fields[0][2] == Points((Point(1, 0),)) and second.fields[0][2] == Points((Point(0, 1),))


def test_zero_slot_and_zero_query_calls_do_not_fail():
    module = circuit()
    for queries in (0, 2):
        generator = torch.Generator().manual_seed(7 + queries)
        tokens = 3
        heads, values, hidden = heads_for(1, queries, tokens, generator)
        documents = [ChainDocument(0, 0, tokens, ())]
        call = module.call(heads, values, outside_bytes(tokens).unsqueeze(0), documents, hidden,
                           alias_map(documents, tokens + 1))
        assert call.slots == 0 and call.counts == [0]
        assert call.initial_gates.shape == (1, STATES)
        assert call.initial_gates.eq(0).all()


def test_negative_field_indices_are_rejected_and_empty_categorical_returns_minus_one():
    from dre.circuit.draws import categorical

    module = circuit()
    generator = torch.Generator().manual_seed(11)
    tokens = 3
    heads, values, hidden = heads_for(1, 1, tokens, generator)
    documents = [ChainDocument(0, 0, tokens, (0,))]
    call = module.call(heads, values, outside_bytes(tokens).unsqueeze(0), documents, hidden,
                       alias_map(documents, tokens + 1))
    bad_value = ChainEvidence.hidden(1)
    bad_value.fields[0][0] = Values((-1,))
    with pytest.raises(IndexError, match="outside its support"):
        call.field_masks([bad_value], 0)
    bad_point = ChainEvidence.hidden(1)
    bad_point.fields[0][1] = Points((Point(-1, 0),))
    with pytest.raises(IndexError, match="outside its support"):
        call.field_masks([bad_point], 1)
    picked = categorical(torch.empty(2, 0), torch.tensor([0.2, 0.8]))
    assert torch.equal(picked, torch.tensor([-1, -1]))


@pytest.mark.reference(archive=True)
def test_snapshot_12400_loads_by_name_with_every_shape_checked():
    from dre.testing.reference import weights

    tensors = weights("denoiser.chain_circuit.")
    module = ChainCircuit(hidden=512, states=1024, gate_groups=32)
    module.load_rust(tensors)
    assert torch.equal(module.transition.data, tensors["transition"])
    assert torch.equal(module.relation_projection.weight.data, tensors["relation_projection.weight"].T)
    rows = torch.logsumexp(module.transition.data.double(), -1)
    assert torch.allclose(rows, torch.zeros_like(rows), atol=1e-4)
