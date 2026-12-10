from types import SimpleNamespace

import pytest
import torch

from dre.head.linker import (
    LinkBatch,
    LinkMention,
    LinkProbabilityCache,
    SameEntityLinker,
    _distance_bucket,
    group_mentions,
    mention_vectors,
    pair_text_features,
)
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir, weights


def mention(start, end, text, *, row=0, document=0, byte_start=None, byte_end=None):
    return LinkMention(row, document, start, end, start if byte_start is None else byte_start,
                       end if byte_end is None else byte_end, text)


def test_mention_vectors_start_end_and_strict_interior():
    source = torch.tensor([[[1.0], [3.0], [5.0], [7.0], [11.0], [13.0]]], requires_grad=True)
    mentions = [mention(0, 1, "a"), mention(1, 3, "bc"), mention(0, 4, "abcd")]
    actual = mention_vectors(source, mentions)
    torch.testing.assert_close(actual, torch.tensor([[1, 1, 0], [3, 5, 0], [1, 7, 4.0]]))
    actual[-1, -1].backward()
    torch.testing.assert_close(source.grad.flatten(), torch.tensor([0, .5, .5, 0, 0, 0]))


def test_raw_byte_span_maps_to_all_overlapping_tokens():
    actual = LinkMention.from_raw_span(2, 1, 4, "a🙂b", [(0, 1), (1, 1), (1, 5), (5, 6)], (1, 5))
    assert actual == LinkMention(2, 1, 5, 7, 1, 5, "🙂")
    assert LinkMention.from_raw_span(0, 0, 0, "a🙂b", [(0, 1), (1, 5), (5, 6)], (2, 3)) is None


def test_text_features_match_written_out_latin_korean_and_mixed_examples():
    ibm_mentions = (mention(0, 3, "International Business Machines"), mention(8, 9, "IBM"))
    ibm = pair_text_features(*ibm_mentions)
    expected_ibm = [0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3 / 14]
    assert ibm == pytest.approx(expected_ibm)
    assert pair_text_features(*reversed(ibm_mentions)) == pytest.approx(expected_ibm)

    korean = pair_text_features(mention(0, 1, "삼성전자"), mention(4, 5, "삼성 전자"))
    expected_korean = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]
    assert korean == pytest.approx(expected_korean)

    mixed = pair_text_features(mention(0, 2, "Cafe 東京"), mention(4, 6, "CAFÉ 東京"))
    expected_mixed = [0, 0, .25, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 3, 5 / 7]
    assert mixed == pytest.approx(expected_mixed)


def test_gap_buckets_follow_rust_boundaries():
    assert [_distance_bucket(n) for n in (0, 4, 5, 7, 8, 512, 1024, 2048)] == [0, 4, 5, 5, 6, 12, 13, 13]


def test_pair_validation_rejects_cross_document_and_duplicates():
    mentions = [mention(0, 1, "a"), mention(2, 3, "b", document=1)]
    with pytest.raises(ValueError, match="crosses documents"):
        LinkBatch.with_pairs(mentions, [(0, 1)])
    with pytest.raises(ValueError, match="repeated pair"):
        LinkBatch.with_pairs([mention(0, 1, "a"), mention(2, 3, "b")], [(0, 1), (1, 0)])
    assert LinkBatch.within_documents(mentions).pairs == ()


def test_pair_score_is_symmetric_and_documents_are_isolated():
    torch.manual_seed(19)
    linker = SameEntityLinker(source_hidden=3, hidden_width=8).double().eval()
    source = torch.randn(2, 8, 3, dtype=torch.double)
    mentions = [mention(1, 4, "New York", row=0), mention(5, 7, "NY", row=0),
                mention(0, 2, "changed other doc", row=1)]
    forward = linker(source, mentions, [(0, 1)])
    reverse = linker(source, mentions, [(1, 0)])
    torch.testing.assert_close(forward, reverse)
    altered = source.clone()
    altered[1] = torch.randn_like(altered[1]) * 100
    torch.testing.assert_close(linker(altered, mentions, [(0, 1)]), forward)


def test_linker_gradient_check_includes_source_and_parameters():
    torch.manual_seed(3)
    linker = SameEntityLinker(source_hidden=2, hidden_width=3).double().eval()
    mentions = [mention(0, 3, "Alpha Beta"), mention(4, 6, "AB")]
    def score(source):
        return linker(source, mentions, [(0, 1)])
    assert_gradients(score, torch.randn(1, 7, 2, dtype=torch.double))


def test_grouping_uses_positive_summed_gains():
    # p_ab=.95, p_ac=.01, p_bc=.70; after merging ab, the summed gain to c is negative.
    probabilities = [.95, .01, .70]
    gains = [2 * p - 1 for p in probabilities]
    assert group_mentions(3, gains) == [0, 0, 1]
    assert group_mentions(3, [0.5, 0.5, -1.0]) == [0, 0, 1]


def test_training_deduplicates_spans_skips_unknowns_and_detaches_encoder():
    from dre.train.objective import linker_loss

    torch.manual_seed(7)
    linker = SameEntityLinker(source_hidden=2, hidden_width=4).double().train()
    source = torch.randn(1, 8, 2, dtype=torch.double, requires_grad=True)
    one = {"start": 0, "end": 3, "text": "one"}
    two = {"start": 4, "end": 7, "text": "two"}
    unknown = {"start": 8, "end": 15, "text": "unknown"}
    record = {"source": "redocred", "text": "one two unknown", "entities": [
        {"mentions": [one, one, two]}, {"mentions": [unknown]}, {"mentions": [unknown]}]}
    offsets = [[(0, 1), (1, 3), (3, 4), (4, 5), (5, 7), (7, 8), (8, 11), (11, 15)]]
    loss = linker_loss(SimpleNamespace(same_entity_linker=linker), SimpleNamespace(h_final=source),
                       [SimpleNamespace(record=record)], offsets)
    known = [mention(0, 2, "one", byte_start=0, byte_end=3), mention(3, 5, "two", byte_start=4, byte_end=7)]
    expected = torch.nn.functional.softplus(-linker(source.detach(), known, [(0, 1)]))
    torch.testing.assert_close(loss, expected)
    loss.sum().backward()
    assert source.grad is None


def test_link_probability_cache_scores_new_pairs_and_groups_them():
    torch.manual_seed(8)
    linker = SameEntityLinker(source_hidden=2, hidden_width=4).eval()
    source = torch.randn(1, 8, 2)
    mentions = [mention(0, 1, "a", byte_start=0, byte_end=1),
                mention(2, 3, "b", byte_start=2, byte_end=3),
                mention(4, 5, "c", byte_start=4, byte_end=5)]
    cache = LinkProbabilityCache()
    cache.prepare(linker, source, mentions[:2])
    assert len(cache.probabilities) == 1
    cache.prepare(linker, source, mentions)
    assert len(cache.probabilities) == 3
    probabilities = [cache.probabilities[pair] for pair in (((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)))]
    expected = group_mentions(3, [2 * probability - 1 for probability in probabilities])
    assert cache.groups([(0, 1), (2, 3), (4, 5)]) == expected


def test_snapshot_12400_weights_load_with_checked_shapes():
    if not (reference_dir() / "weights.safetensors").exists():
        pytest.skip("snapshot 12400 is available on dgx only")
    tensors = weights("same_entity_linker.")
    linker = SameEntityLinker(source_hidden=512)
    linker.load_rust(tensors)
    assert linker.mlp.first.weight.shape == (512, 4632)
    assert linker.mlp.second.weight.shape == (512, 512)
    assert linker.mlp.output.weight.shape == (1, 512)
