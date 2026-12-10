"""H176 warm-load equivalence, numerical scale readings, and learning of the added units."""

import json
from pathlib import Path
import time

import pytest
import torch
from torch.nn import functional as F

from dre.head.linker import LinkBatch, LinkMention, SameEntityLinker, mention_vectors, pair_text_features
from dre.testing.reference import reference_dir, weights


def earlier_tensors(hidden, width, dtype=torch.double):
    tensors = {}
    for layer, inputs, outputs in (("mlp.first", 9 * hidden + 24, width),
                                   ("mlp.second", width, width), ("output", width, 1)):
        tensors[layer + ".weight"] = torch.randn(inputs, outputs, dtype=dtype) / inputs ** 0.5
        tensors[layer + ".bias"] = torch.randn(outputs, dtype=dtype) / inputs ** 0.5
    for norm in ("mlp.first_norm", "mlp.second_norm"):
        tensors[norm + ".gamma"] = torch.ones(width, dtype=dtype)
        tensors[norm + ".beta"] = torch.zeros(width, dtype=dtype)
    return tensors


def earlier_logits(tensors, source, mentions, pairs):
    """The snapshot's two-layer equation, independent of the wider trunk's implementation."""
    vectors = mention_vectors(source, mentions)
    a, b = zip(*pairs)
    left, right = vectors[list(a)], vectors[list(b)]
    lexical = source.new_tensor([pair_text_features(mentions[a], mentions[b]) for a, b in pairs])
    x = torch.cat((left + right, (left - right).abs(), left * right, lexical), -1)
    for layer, norm in (("mlp.first", "mlp.first_norm"), ("mlp.second", "mlp.second_norm")):
        x = F.gelu(F.linear(x, tensors[layer + ".weight"].T, tensors[layer + ".bias"]), approximate="none")
        x = F.layer_norm(x, (x.shape[-1],), tensors[norm + ".gamma"], tensors[norm + ".beta"], 1e-5)
    return F.linear(x, tensors["output.weight"].T, tensors["output.bias"]).squeeze(-1)


def small_mentions():
    return [LinkMention(0, 0, 0, 1, 0, 1, "A"), LinkMention(0, 0, 2, 4, 3, 5, "AB"),
            LinkMention(0, 0, 4, 8, 6, 20, "Alpha Beta")]


def test_warm_load_is_float64_exact_and_has_no_training_dropout():
    torch.manual_seed(31)
    tensors = earlier_tensors(2, 3)
    linker = SameEntityLinker(2, hidden_width=3).double()
    linker.load_rust(tensors)
    source = torch.randn(1, 8, 2, dtype=torch.double)
    mentions = small_mentions()
    pairs = LinkBatch.within_documents(mentions).pairs
    expected = earlier_logits(tensors, source, mentions, pairs)
    for mode in (linker.train, linker.eval):
        mode()
        actual = linker(source, mentions, pairs)
        assert torch.equal(actual, expected)
        assert torch.equal(actual.sigmoid(), expected.sigmoid())
    assert linker.block_exponent.tolist() == [0, 0, 0]


@pytest.mark.parametrize("dtype, magnitude", [(torch.double, 1e-300), (torch.double, 1e300),
                                             (torch.float32, 1e-30), (torch.float32, 1e30)])
@pytest.mark.parametrize("exponent", [0, 1])
def test_block_reading_keeps_tiny_large_and_empty_blocks_finite(dtype, magnitude, exponent):
    linker = SameEntityLinker(2, hidden_width=2).to(dtype)
    with torch.no_grad():
        linker.block_exponent.fill_(exponent)
    vectors = torch.tensor([[magnitude, -magnitude, magnitude / 2, magnitude, 0, 0]], dtype=dtype, requires_grad=True)
    scaled, sizes = linker._read_vectors(vectors)
    assert torch.isfinite(scaled).all() and torch.isfinite(sizes).all()
    assert torch.equal(scaled[:, -2:], torch.zeros_like(scaled[:, -2:]))
    assert sizes[0, 2] == 0 and sizes[0, 5] == 1
    if exponent == 0:
        assert torch.equal(scaled, vectors)
    else:
        torch.testing.assert_close(scaled[:, :4].unflatten(-1, (2, 2)).square().mean(-1), torch.ones(1, 2, dtype=dtype))
    (scaled.sum() + sizes.sum()).backward()
    assert torch.isfinite(vectors.grad).all()
    assert torch.isfinite(linker.block_exponent.grad).all()


def test_scale_exponents_and_lexical_reading_pass_numerical_gradients():
    torch.manual_seed(43)
    linker = SameEntityLinker(2, hidden_width=3).double().eval()
    with torch.no_grad():
        linker.block_exponent.fill_(0.5)
        linker.mlp.kind_to_first.weight.normal_()
        linker.mlp.new_to_second.weight.normal_()
        linker.mlp.output_new.weight.normal_()
    mentions = small_mentions()
    pairs = LinkBatch.within_documents(mentions).pairs
    source = torch.randn(1, 8, 2, dtype=torch.double, requires_grad=True)
    exponent = linker.block_exponent.detach().requires_grad_()
    lexical = linker.widen_first["overlap"].weight.detach().requires_grad_()

    def score(source, exponent, lexical):
        return torch.func.functional_call(linker, {"block_exponent": exponent, "widen_first.overlap.weight": lexical},
                                          (source, mentions, pairs))

    assert torch.autograd.gradcheck(score, (source, exponent, lexical), check_undefined_grad=False)


def test_new_readings_receive_gradients_after_one_warm_start_update():
    torch.manual_seed(47)
    linker = SameEntityLinker(2, hidden_width=3).double().train()
    linker.load_rust(earlier_tensors(2, 3))
    source = torch.randn(1, 8, 2, dtype=torch.double)
    mentions = small_mentions()
    pairs = LinkBatch.within_documents(mentions).pairs
    labels = source.new_tensor([0, 1, 0])
    optimizer = torch.optim.SGD(linker.parameters(), lr=0.1)
    loss = F.binary_cross_entropy_with_logits(linker(source, mentions, pairs), labels)
    loss.backward()
    assert linker.mlp.kind_to_first.weight.grad.abs().sum() > 0
    assert linker.mlp.output_new.weight.grad.abs().sum() > 0
    optimizer.step()
    linker.project_exponents()
    optimizer.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(linker(source, mentions, pairs), labels).backward()
    for name, parameter in linker.named_parameters():
        if name in linker.new_parameter_names():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name
    assert ((linker.block_exponent >= 0) & (linker.block_exponent <= 1)).all()


def test_optimizer_projection_keeps_endpoints_trainable():
    torch.manual_seed(59)
    linker = SameEntityLinker(2, hidden_width=3).double()
    linker.load_rust(earlier_tensors(2, 3))
    source = torch.randn(1, 8, 2, dtype=torch.double)
    mentions = small_mentions()
    pairs = LinkBatch.within_documents(mentions).pairs
    initial = F.binary_cross_entropy_with_logits(linker(source, mentions, pairs), source.new_tensor([0, 1, 0]))
    initial.backward()
    gradient = linker.block_exponent.grad.detach().clone()
    # A real loss drives a step past an endpoint; projection must not replace the Parameter.
    optimizer = torch.optim.SGD([linker.block_exponent], lr=2 / gradient.abs().min().item())
    parameter = linker.block_exponent
    optimizer.step()
    assert ((parameter < 0) | (parameter > 1)).any()
    linker.project_exponents()
    assert parameter is linker.block_exponent
    assert ((parameter >= 0) & (parameter <= 1)).all()
    optimizer.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(linker(source, mentions, pairs), source.new_tensor([1, 0, 1])).backward()
    assert torch.isfinite(parameter.grad).all() and (parameter.grad != 0).all()


def real_mentions():
    from safetensors import safe_open

    root = reference_dir()
    needed = [root / "weights.safetensors", root / "cases/head/call0.json",
              root / "cases/encoder/three-documents.safetensors", root / "cases/extraction/final-facts.json"]
    if not all(path.exists() for path in needed):
        pytest.skip("recorded real mentions are available on dgx only")
    documents = json.loads(needed[-1].read_text())["documents"]
    settings = json.loads(needed[1].read_text())
    records = {}
    for source, language in {(doc["source"], doc["language"]) for doc in documents}:
        path = Path.home() / "data/dre/relations/prepared" / source / language / "validation.jsonl"
        if not path.exists():
            pytest.skip("the recorded documents' source records are available on dgx only")
        ids = {doc["id"] for doc in documents if doc["source"] == source and doc["language"] == language}
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                if record["id"] in ids:
                    records[(source, language, record["id"])] = record
                    ids.remove(record["id"])
                    if not ids:
                        break
        assert not ids
    mentions = []
    rows_per_document = len(settings["token_offsets"]) // len(documents)
    for row, doc in enumerate(documents):
        record = records[(doc["source"], doc["language"], doc["id"])]
        covers = [(item["start"], item["end"]) for item in settings["token_offsets"][row * rows_per_document] if item]
        spans = sorted({(fact[role]["start_byte"], fact[role]["end_byte"]) for fact in doc["tuples"] for role in ("subject", "object")})
        for span in spans:
            mention = LinkMention.from_raw_span(row, 0, 0, record["text"], covers, span)
            assert mention is not None
            mentions.append(mention)
    with safe_open(str(needed[2]), framework="pt") as fixture:
        source = fixture.get_tensor("projected.h_final")
    return source, mentions


@pytest.mark.reference
@torch.no_grad()
def test_snapshot_probabilities_and_groups_on_recorded_real_mentions():
    from dre.head.linker import LinkProbabilityCache

    source, mentions = real_mentions()
    tensors = weights("same_entity_linker.")
    linker = SameEntityLinker(source.shape[-1]).eval()
    linker.load_rust(tensors)
    pairs = LinkBatch.within_documents(mentions).pairs
    started = time.perf_counter()
    expected = earlier_logits(tensors, source, mentions, pairs).sigmoid()
    baseline_seconds = time.perf_counter() - started
    started = time.perf_counter()
    actual = linker(source, mentions, pairs).sigmoid()
    candidate_seconds = time.perf_counter() - started
    error = (actual - expected).abs().max().item()
    print(json.dumps({"pairs": len(pairs), "maximum_probability_error": error,
                      "previous_seconds": baseline_seconds, "H176_seconds": candidate_seconds}))
    torch.testing.assert_close(actual, expected)
    for row in sorted({mention.row for mention in mentions}):
        own = [mention for mention in mentions if mention.row == row]
        cache = LinkProbabilityCache()
        cache.prepare(linker, source, own)
        expected_cache = LinkProbabilityCache()
        own_pairs = LinkBatch.within_documents(own).pairs
        probabilities = earlier_logits(tensors, source, own, own_pairs).sigmoid().tolist()
        expected_cache.probabilities = {((own[a].byte_start, own[a].byte_end), (own[b].byte_start, own[b].byte_end)): p
                                        for (a, b), p in zip(own_pairs, probabilities)}
        spans = [(mention.byte_start, mention.byte_end) for mention in own]
        assert cache.groups(spans) == expected_cache.groups(spans)


@pytest.mark.reference
def test_full_model_load_reports_the_new_linker_parameters_as_initialized():
    from dre.model import RelationExtractor

    root = reference_dir()
    if not (root / "weights.safetensors").exists():
        pytest.skip("snapshot 12400 is available on dgx only")
    model = RelationExtractor(json.loads((root / "config.json").read_text()))
    report = model.load_rust(root / "weights.safetensors")
    expected = {"same_entity_linker." + name for name in model.same_entity_linker.new_parameter_names()}
    assert expected <= set(report.initialized)
    assert {name for name in report.initialized if name.startswith("same_entity_linker.")} == expected
    assert "same_entity_linker.mlp.first.weight" in report.filled
