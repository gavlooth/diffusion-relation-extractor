"""Pre-draw repair choices, joint alias labels and isolated policy gradients."""

import math

import torch
from torch.func import functional_call

from dre.head.keep import GoldFact
from dre.head.revision import (RevisionNetwork, RevisionRecord, chosen_scopes, group_masks,
                               revision_loss, revision_target)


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
    total, count = revision_loss(network, [RevisionRecord(inputs, masks, right)])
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
