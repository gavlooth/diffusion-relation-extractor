"""Pointer, relation and span scores: document legality, gradients and snapshot loading."""

import json
import torch

from dre.head.pointer import PointerHead, pointer_masks
from dre.head.relation import GateScores, RelationDefinitionPool, RelationScores, legal_relation_mask
from dre.head.span import SpanBand, SpanPrior, banded_span_bias
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir, weights


def test_pointer_positions_are_confined_to_each_document_and_padding():
    layout = BatchLayout.packed([[2, 1]], 4)
    slot_document = torch.tensor([[0, 1]])
    outside, missing = pointer_masks(layout, slot_document)
    assert outside.shape == (1, 2, 5)
    assert not outside[0, 0, :2].any()
    assert outside[0, 0, 2:4].all()
    assert not outside[0, 1, 2].item()
    assert outside[0, 1, :2].all() and outside[0, 1, 3].item()
    assert not outside[..., 4].any()
    assert not missing.any()


def test_pointer_owners_count_documents_within_each_row():
    layout = BatchLayout.packed([[2], [1, 2]], 4)
    outside, missing = pointer_masks(layout, torch.tensor([[0, -1], [0, 1]]))
    assert torch.equal(outside[0, 0], torch.tensor([False, False, True, True, False]))
    assert torch.equal(outside[1, 0], torch.tensor([False, True, True, True, False]))
    assert torch.equal(outside[1, 1], torch.tensor([True, False, False, True, False]))
    assert missing[0, 1, 0] and outside[0, 1, :-1].all() and not outside[0, 1, -1]


def test_difference_report_separates_masks_from_finite_errors():
    from dre.testing.head_scores_report import _difference

    actual = torch.tensor([float("-inf"), float("-inf"), 3.0, 5.0])
    expected = torch.tensor([float("-inf"), 2.0, float("-inf"), 4.0])
    assert _difference(actual, expected) == (1.0, 0.25, 2)


def test_pointer_scores_never_assign_mass_to_other_documents_or_padding():
    torch.manual_seed(11)
    layout = BatchLayout.packed([[2, 1]], 4)
    head = PointerHead(hidden=4).double()
    hidden = torch.randn(1, 2, 4, dtype=torch.float64)
    source = torch.randn(1, 4, 4, dtype=torch.float64)
    slot_document = torch.tensor([[0, 1]])
    byte_outside = torch.tensor([[[False, True, True], [False, True, True], [False, True, True],
                                 [True, True, True], [False, True, True]]])
    starts = (torch.zeros(1, 2, 4, dtype=torch.float64),) * 2
    revealed = (torch.zeros(1, 2, 1, dtype=torch.float64),) * 2
    token_revealed = (torch.zeros(1, 2, 5, dtype=torch.float64),) * 2
    token, _, _, _, outside = head(hidden, source, layout, slot_document, starts, revealed, token_revealed, byte_outside)
    for score in token:
        probability = score.softmax(-1)
        assert probability[0, 0, 2:4].sum() == 0
        assert probability[0, 1, :2].sum() == 0
        assert probability[0, :, 3].sum() == 0
        assert probability[0, :, 4].gt(0).all()
        assert torch.isneginf(score[outside]).all()


def test_pointer_score_gradients():
    torch.manual_seed(7)
    layout = BatchLayout.packed([[2]], 2)
    head = PointerHead(hidden=2).double()
    slots = torch.tensor([[0]])
    starts = (torch.zeros(1, 1, 2, dtype=torch.float64),) * 2
    revealed = (torch.zeros(1, 1, 1, dtype=torch.float64),) * 2
    token_revealed = (torch.zeros(1, 1, 3, dtype=torch.float64),) * 2
    byte_outside = torch.tensor([[[False, False], [False, False], [False, True]]])

    def score(hidden, source):
        potentials, queries, byte_source, *_ = head(hidden, source, layout, slots, starts, revealed, token_revealed, byte_outside)
        return torch.cat([value.flatten() for value in potentials] + [queries.flatten(), byte_source.flatten()])

    assert_gradients(score, torch.randn(1, 1, 2, dtype=torch.float64), torch.randn(1, 2, 2, dtype=torch.float64))


def test_legal_relation_support_masks_other_dataset_labels():
    slot_document = torch.tensor([[0, 1, -1]])
    legal = legal_relation_mask(slot_document, [[[0, 2], [0, 3]]], labels=5, no_relation=0)
    scorer = RelationScores(hidden=2).double()
    logits = scorer(torch.ones(1, 3, 2, dtype=torch.float64), torch.ones(5, 2, dtype=torch.float64), legal)
    probability = logits.softmax(-1)
    assert probability[0, 0, 1] == 0 and probability[0, 0, 3] == 0
    assert probability[0, 1, 2] == 0 and probability[0, 1, 4] == 0
    assert probability[0, 2, 1:].sum() == 0
    assert torch.isfinite(logits[0, :, 0]).all()


def test_span_band_bias_matches_direct_start_marginal():
    start = torch.tensor([[[0.2, 0.3, 0.1, 0.4]]], dtype=torch.float64).log()
    band = torch.tensor([[[0.4, -0.2], [0.1, 0.7], [-0.3, 0.2]]], dtype=torch.float64)
    legal = torch.ones(1, 1, 3, dtype=torch.bool)
    actual = banded_span_bias(start, band, torch.tensor(0.5), torch.tensor(-0.1), legal)
    expected = []
    probabilities = start.exp()[0, 0]
    for end in range(3):
        terms = []
        for start_token in range(3):
            if start_token > end:
                terms.append(probabilities[start_token] * torch.tensor(0.5).exp())
            elif end - start_token < 2:
                terms.append(probabilities[start_token] * band[0, start_token, end - start_token].exp())
            else:
                terms.append(probabilities[start_token] * torch.tensor(-0.1).exp())
        terms.append(probabilities[3] * torch.tensor(-0.1).exp())
        expected.append(torch.stack(terms).sum().log())
    torch.testing.assert_close(actual[0, 0], torch.stack(expected))


def test_span_prior_keeps_intervals_inside_each_document():
    torch.manual_seed(19)
    layout = BatchLayout.packed([[2, 1]], 4)
    prior = SpanPrior(hidden=4, heads=2, head_dim=2, feedforward_hidden=5,
                      scorer_width=6, width_embedding=2, max_width=2, attention_radius=1)
    output = prior(torch.randn(1, 4, 4), layout)
    assert output.band.shape == (1, 4, 2)
    assert output.token_priors[0].shape == (1, 5)
    assert torch.isfinite(output.band[0, 0, 1])
    assert torch.equal(output.band[0, 1, 1], torch.tensor(0.0))
    assert torch.equal(output.band[0, 2, 1], torch.tensor(0.0))
    assert torch.equal(output.band[0, 3], torch.zeros(2))
    assert all(torch.equal(value[0, -1], torch.tensor(0.0)) for value in output.token_priors)


def test_banded_span_bias_gradient():
    band = torch.tensor([[[0.2, -0.3], [0.1, 0.4]]], dtype=torch.float64)
    before = torch.tensor(0.1, dtype=torch.float64)
    wide = torch.tensor(-0.2, dtype=torch.float64)
    legal = torch.ones(1, 1, 2, dtype=torch.bool)
    assert_gradients(lambda start, b, x, y: banded_span_bias(start.log_softmax(-1), b, x, y, legal),
                     torch.randn(1, 1, 3, dtype=torch.float64), band, before, wide)


def test_definition_pool_gradient_and_shape():
    pool = RelationDefinitionPool(hidden=4, heads=2).double()
    tokens = torch.randn(5, 4, dtype=torch.float64)
    owners = torch.tensor([0, 0, 1, 1, 1])
    output = pool(tokens, owners, 2)
    assert output.shape == (2, 4)
    assert_gradients(lambda values: pool(values, owners, 2), tokens)


def test_relation_and_gate_gradients():
    torch.manual_seed(23)
    relation, gates = RelationScores(2).double(), GateScores(2, 2).double()
    legal = torch.ones(1, 2, 3, dtype=torch.bool)
    hidden = torch.randn(1, 2, 2, dtype=torch.float64)
    definitions = torch.randn(3, 2, dtype=torch.float64)
    assert_gradients(lambda h, r: relation(h, r, legal), hidden, definitions)
    assert_gradients(lambda h: torch.cat([value.flatten() for value in gates(h)]), hidden)


def test_span_prior_gradients_with_document_and_padding_edges():
    torch.manual_seed(29)
    layout = BatchLayout.packed([[2, 1]], 4)
    prior = SpanPrior(hidden=2, heads=1, head_dim=2, feedforward_hidden=3,
                      scorer_width=3, width_embedding=2, max_width=2, attention_radius=1).double()

    def scores(source):
        output = prior(source, layout)
        return torch.cat([output.band.flatten()] + [value.flatten() for value in output.token_priors])

    assert_gradients(scores, torch.randn(1, 4, 2, dtype=torch.float64))


def test_snapshot_12400_weights_load_into_every_score_part():
    config = json.loads((reference_dir() / "config.json").read_text())
    pointer = PointerHead(config["denoiser"]["hidden"])
    pointer.load_rust(weights("denoiser.pointer_head."))
    relation = RelationScores(config["denoiser"]["hidden"])
    relation.load_rust(weights("denoiser.relation_head."))
    gates = GateScores(config["denoiser"]["hidden"], config["denoiser"]["gate_groups"])
    gates.load_rust(weights("denoiser.gate_head."))
    definitions = RelationDefinitionPool(config["denoiser"]["hidden"])
    definitions.load_rust({name.removeprefix("relation_definition_"): value for name, value in weights("relation_definition_").items()})
    prior = SpanPrior.from_rust(config)
    prior.load_rust(weights("mention_head."))
    band = SpanBand()
    band.load_rust(weights("denoiser."))
    assert pointer.hidden == relation.projection.in_features == definitions.hidden == config["denoiser"]["hidden"]
    assert gates.groups == config["denoiser"]["gate_groups"] and prior.max_width == config["span_prior"]["max_width"]
