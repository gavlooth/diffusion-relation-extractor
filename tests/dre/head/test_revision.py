"""Pre-draw repair choices, joint alias labels and isolated policy gradients."""

import math
from types import SimpleNamespace

import torch
from torch.func import functional_call

from dre.head.keep import GoldFact, SourceSpans
from dre.circuit.evidence import Point
from dre.head.state import FieldState
from dre.head.revision import (RevisionExamples, RevisionNetwork, RevisionRecord, chosen_scopes, group_masks,
                               revision_inputs, revision_loss, revision_target)


def test_legal_groups_preserve_pairs_supplied_values_and_empty():
    assert group_masks([1, 2, 3, 4, 5], [False] * 5, 0) == [0, 6, 24, 31]
    assert group_masks([1, 2, None, None, None], [True, False, False, False, False], 0) == [0, 2, -1, -1]
    assert group_masks([None, 2, 3, None, None], [False] * 5, 0) == [0, -1, -1, 6]
    assert group_masks([0, 8, 8, 8, 8], [False] * 5, 0) == [0, -1, -1, 31]
    assert group_masks([1, 2, 3, 4, 5], [True] * 5, 0) == [0, -1, -1, -1]


def test_labels_choose_all_tied_smallest_groups_and_leave_compatible_values_alone():
    first = GoldFact(1, ((2, 3), (4, 5)), ((6, 7),))
    second = GoldFact(1, ((2, 9),), ((6, 8),))
    args = dict(supplied=[False] * 5, no_relation=0, fully_labelled=True)
    assert revision_target([1, 2, 3, 6, 7], facts=[first], **args) == [True, False, False, False]
    # The retained subject/object pair fits a different labelled fact in either repair.
    assert revision_target([1, 2, 9, 6, 7], facts=[first, second], **args) == [False, True, True, False]
    # Start and end from different aliases must not form a fictitious right pair.
    assert revision_target([1, 2, 5, 6, 7], facts=[first], **args) == [False, True, False, False]
    assert revision_target([8, 2, 3, 6, 7], facts=[first], **args) == [False, False, False, True]
    assert revision_target([8, 2, 3, 6, 7], [True, False, False, False, False], [first], 0,
                           fully_labelled=True) is None
    assert revision_target([1, 2, 3, 6, 7], [False] * 5, [first], 0, fully_labelled=False) is None


def test_held_empty_label_uses_only_frozen_document_coverage():
    fact = GoldFact(1, ((2, 3),), ((6, 7),))
    for fits, target in ((True, [True, False, False, False]), (False, [False, False, False, True])):
        assert revision_target([0, 8, 8, 8, 8], [False] * 5, [fact], 0,
                               fully_labelled=True, facts_fit=fits) == target
    assert revision_target([0, 8, 8, 8, 8], [True] * 5, [fact], 0,
                           fully_labelled=True, facts_fit=False) is None


def test_policy_and_tied_choice_loss_have_correct_small_case_gradients():
    torch.manual_seed(7)
    network = RevisionNetwork(1, 1, 1).double()
    inputs = torch.randn(2, network.input_width, dtype=torch.double)
    masks = torch.tensor([[0, 6, 24, 31], [0, -1, 8, 9]])
    right = torch.tensor([[False, True, True, False], [False, False, True, False]])
    params = dict(network.named_parameters())
    flat = torch.cat([value.detach().flatten() for value in params.values()]).requires_grad_()
    sizes = [value.numel() for value in params.values()]

    def loss(values):
        own = {name: part.reshape_as(value) for (name, value), part
               in zip(params.items(), values.split(sizes), strict=True)}
        logits = functional_call(network, own, (inputs, masks))
        return (logits.logsumexp(-1) - logits.masked_fill(~right, -torch.inf).logsumexp(-1)).sum()

    assert torch.autograd.gradcheck(loss, (flat,), fast_mode=True, check_undefined_grad=False)
    means, total, count = revision_loss(network, [RevisionRecord(inputs, masks, right, torch.tensor([0, 0]))], 1)
    torch.testing.assert_close(means[0], total / count)
    torch.testing.assert_close(total, loss(flat))
    assert count == 2
    total.backward()
    assert all(value.grad is not None and torch.isfinite(value.grad).all() for value in network.parameters())


def test_document_rows_and_legal_choices_do_not_influence_one_another():
    torch.manual_seed(10)
    network = RevisionNetwork(3, 2, 2).double()
    inputs = torch.randn(3, network.input_width, dtype=torch.double)
    masks = torch.tensor([[0, 6, 24, 31], [0, -1, -1, 1], [0, 2, -1, -1]])
    joined = network(inputs, masks)
    for row in range(3):
        torch.testing.assert_close(joined[row], network(inputs[row:row + 1], masks[row:row + 1])[0])
    changed = inputs.clone()
    changed[0] += 10
    torch.testing.assert_close(network(changed, masks)[1:], joined[1:])
    assert torch.isneginf(joined[masks < 0]).all()
    choices = chosen_scopes(torch.tensor([[0., 1., 2., 3.], [1., -math.inf, -math.inf, 0.]]), masks[:2], [(0, 4), (1, 2)], 2)
    assert len(choices[0]) == 1 and choices[0][0].slot == 4 and choices[0][0].fields == (True,) * 5
    assert choices[1] == []


def test_role_specific_content_and_held_flags_distinguish_subject_and_object_groups():
    torch.manual_seed(13)
    network = RevisionNetwork(3, 2, 2).double()
    inputs = torch.randn(1, network.input_width, dtype=torch.double)
    masks = torch.tensor([[0, 6, 24, 31]])
    swapped = inputs.clone()
    swapped[:, 6:9], swapped[:, 9:12] = inputs[:, 9:12], inputs[:, 6:9]
    logits = network(inputs, masks)
    other = network(swapped, masks)
    assert not torch.allclose(logits, other)
    assert not torch.allclose(logits[:, 1] - logits[:, 2], other[:, 1] - other[:, 2])
    flags = inputs.clone()
    flags[:, sum(network.vector_widths) + 1:sum(network.vector_widths) + 5] = torch.tensor([0., 0., 1., 1.])
    assert not torch.allclose(logits, network(flags, masks))


def test_inputs_read_lone_held_endpoints_and_prior_returns_without_a_source_gradient():
    torch.manual_seed(19)
    source = torch.randn(2, 3, 3, requires_grad=True)
    keep = SimpleNamespace(width=2, initial=torch.zeros(2),
                           previous_states=lambda states, fresh: torch.where(fresh[:, None], 0., states))
    process = SimpleNamespace(
        done=[False, False], rows=2, model=SimpleNamespace(no_relation=0, keep=keep),
        encoded=SimpleNamespace(h_final=source, relations=torch.randn(2, 3),
                                boundary_points=[{i: [Point(i, 0)] for i in range(3)} for _ in range(2)]),
        boundaries=[[0, 1, 2, 3]] * 2, token_offsets=[[(0, 1), (1, 2), (2, 3)]] * 2,
        keep_memory=torch.ones(2, 1, 2), keep_fresh=torch.zeros(2, 1, dtype=torch.bool),
        keep_decisions=torch.zeros(2, 1, 5), retry_values=torch.tensor([[[1, 0, 2, 1, 3]]] * 2),
        retry_fields=torch.tensor([[[False, True, True, False, False]]] * 2),
        retry_accepted=torch.tensor([[0.], [1.]]), levels=[.5, .25], calls=[1, 2])
    process.counts = [1, 1]
    process.state = FieldState(torch.tensor([[[1, 1, -1, -1, -1]], [[1, 2, -1, -1, -1]]]),
                               torch.zeros(2, 1, 5, dtype=torch.bool))
    frame = SimpleNamespace(hidden=torch.randn(2, 1, 3), observations=(process.state.values, process.state.supplied))
    spans = SourceSpans(source, process.token_offsets, process.boundaries, process.encoded.boundary_points)
    document = torch.randn(2, 2, requires_grad=True)
    examples = revision_inputs(process, frame, document, spans)
    blocks = examples.inputs[:, :33].reshape(2, 11, 3)
    torch.testing.assert_close(blocks[0, 2], torch.zeros(3))  # no invented full subject span
    torch.testing.assert_close(blocks[0, 4], source[0, 1])  # the held start's own token
    torch.testing.assert_close(blocks[0, 9], source[0, :2].mean(0))  # actual previous returned subject
    assert not examples.inputs.requires_grad
    network = RevisionNetwork(3, 2, 2)
    network(examples.inputs, examples.masks).logsumexp(-1).sum().backward()
    assert source.grad is None and document.grad is None


def test_training_records_omit_partial_inventories_and_keep_every_tied_repair():
    from dre.train.objective import _record_revision
    first = GoldFact(1, ((2, 3),), ((6, 7),))
    second = GoldFact(1, ((2, 9),), ((6, 8),))
    held = [[[1, 2, 9, 6, 7]], [[8, 2, 3, 6, 7]]]
    examples = RevisionExamples(torch.randn(2, 7), torch.tensor([[0, 6, 24, 31]] * 2),
                                [(0, 0), (1, 0)], held, [[[False] * 5]] * 2)
    documents = [SimpleNamespace(fully_labelled=True), SimpleNamespace(fully_labelled=False)]
    facts = [[SimpleNamespace(canonical=first), SimpleNamespace(canonical=second)], [SimpleNamespace(canonical=first)]]
    records = []
    _record_revision(examples, documents, facts, records, 0, range(len(documents)))
    assert len(records) == 1
    assert records[0].right.tolist() == [[False, True, True, False]]
    torch.testing.assert_close(records[0].inputs, examples.inputs[:1])
