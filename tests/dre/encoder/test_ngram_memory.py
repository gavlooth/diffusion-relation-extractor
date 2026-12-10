import math

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.func import functional_call

from dre.encoder.ngram_memory import NgramMemory, OneBitSurrogate, full_ngram, gram_addresses
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import reference_dir, weights

# Settings of the n-gram stages of snapshot 12400 (`encoder.backbone.lngram` in its `config.json`).
SNAPSHOT = dict(width=640, routes=64, bits_per_route=4, memory_width=8, orders=(2, 3))
SMALL = dict(width=8, routes=3, bits_per_route=2, memory_width=2, orders=(2, 3))


def random_module(seed, **settings):
    """A module whose parameters are all random, tables and smoothing taps included (they start at zero)."""
    torch.manual_seed(seed)
    module = NgramMemory(**settings).double()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 1.0 if parameter.dim() == 1 else 0.3)
    return module


# The trained weights of snapshot 12400 as a warm start.


@pytest.mark.reference
@pytest.mark.skipif(not (reference_dir() / "weights.safetensors").exists(), reason="no snapshot weights")
def test_the_three_ngram_stages_of_the_snapshot_load_by_name_and_shape():
    with safe_open(reference_dir() / "weights.safetensors", "pt") as stored:
        stages = sorted({int(name.split(".")[3]) for name in stored.keys() if ".operator.Lngram." in name})
    assert len(stages) == 3
    layout = BatchLayout.packed([[5, 9], [16]], tokens=16)
    torch.manual_seed(1)
    u = torch.randn(2, 16, SNAPSHOT["width"])
    for stage in stages:
        module = NgramMemory(**SNAPSHOT)
        module.load_rust(weights(f"encoder.backbone.stages.{stage}.operator.Lngram."))
        assert module.tables[1].abs().sum() > 0, "trained tables are not all zero"
        with torch.no_grad():
            assert torch.isfinite(module(u, layout)).all()


# The surrogate gradient of the discretiser.


def test_one_bit_surrogate_equals_the_rust_unit_case():
    # `wave4c_route_and_counterfactual_gradients_cube_cpu` in rust/crates/dre-lngram/src/lib.rs: symbol 3 of a
    # one-symbol gram, rows [0, 2, 3, 7], upstream gradient 2. Clearing bit 0 reads 3, clearing bit 1 reads 2:
    # ∂L/∂p = 2 · (7 − 3, 7 − 2) = (8, 10).
    layout = BatchLayout.packed([[1]], tokens=1)
    symbols = torch.tensor([[[3]]])
    rows = gram_addresses(symbols, 1, 4)
    table = torch.tensor([[0.0], [2.0], [3.0], [7.0]])
    probabilities = torch.tensor([[[[0.25, 0.5]]]], requires_grad=True)
    memory = F.embedding(rows, table).requires_grad_(True)
    output = OneBitSurrogate.apply(memory, probabilities, table, symbols, rows, full_ngram(layout, 1), 1, 4, 1.0)
    (output * 2.0).sum().backward()
    assert output.item() == 7.0
    assert probabilities.grad.flatten().tolist() == [8.0, 10.0]
    assert memory.grad.item() == 2.0


def oracle_logit_gradient(logits, layout, tables, upstream, orders, alphabet, temperature, scale):
    """Paper App. A.3 one-bit term, written out gram by gram as in rust/crates/dre-lngram/tests/lngram/oracle.rs,
    with the gram ending at `t` (paper §2.3) instead of the oracle's central placement."""
    batch, tokens, routes, bits = logits.shape
    flat = logits.reshape(batch * tokens, routes, bits).tolist()
    starts, ends = layout.doc_start.flatten().tolist(), layout.doc_end.flatten().tolist()
    symbols = [[sum(1 << j for j in range(bits) if flat[p][r][j] > 0) for r in range(routes)] for p in range(len(flat))]
    gradient = torch.zeros(batch * tokens, routes, bits, dtype=torch.float64)
    for table, order, upstream_order in zip(tables, orders, upstream):
        g_flat = upstream_order.reshape(batch * tokens, routes, -1)
        for p in range(batch * tokens):
            t = p % tokens
            if not (ends[p] >= starts[p] and t - (order - 1) >= starts[p]):
                continue
            first = p - (order - 1)
            for r in range(routes):
                g = g_flat[p, r]
                slots = [symbols[first + i][r] for i in range(order)]

                def project(slots):
                    row = r * alphabet**order + sum(a * alphabet**i for i, a in enumerate(slots))
                    return float((g * table[row]).sum())

                for i in range(order):
                    s = first + i
                    for j in range(bits):
                        one, zero = list(slots), list(slots)
                        one[i] |= 1 << j
                        zero[i] &= ~(1 << j)
                        pj = 1.0 / (1.0 + math.exp(-temperature * flat[s][r][j]))
                        gradient[s, r, j] += scale * temperature * pj * (1.0 - pj) * (project(one) - project(zero))
    return gradient.reshape(batch, tokens, routes, bits)


def test_one_bit_surrogate_equals_the_written_out_formula_on_packed_documents():
    # Sizes and packing of `lngram_matches_f64_oracle_one_bit_surrogate` (rust tests/lngram/main.rs): four routes,
    # rows `[[4, 1, 6], [7]]` with padding; τ and λ away from 1 so that each is seen.
    torch.manual_seed(3)
    layout = BatchLayout.packed([[4, 1, 6], [7]], tokens=12)
    routes, bits, memory_width, orders, temperature, scale = 4, 3, 3, (2, 3), 0.7, 1.3
    alphabet = 1 << bits
    logits = torch.randn(2, 12, routes, bits, dtype=torch.float64, requires_grad=True)
    tables = [torch.randn(routes * alphabet**order, memory_width, dtype=torch.float64) for order in orders]
    # Nonzero upstream gradient at incomplete grams too: the surrogate must not read it there.
    upstream = [torch.randn(2, 12, routes, memory_width, dtype=torch.float64) for _ in orders]
    symbols = ((logits.detach() > 0).long() * (1 << torch.arange(bits))).sum(-1)
    probabilities = torch.sigmoid(logits * temperature)
    loss = 0.0
    for table, order, g in zip(tables, orders, upstream):
        fits = full_ngram(layout, order)
        rows = torch.arange(routes) * alphabet**order + gram_addresses(symbols, order, alphabet)
        memory = torch.where(fits[:, :, None, None], F.embedding(rows, table), 0.0)
        output = OneBitSurrogate.apply(memory, probabilities, table, symbols, rows, fits, order, alphabet, scale)
        assert torch.equal(output, memory)
        loss = loss + (output * g).sum()
    loss.backward()
    expected = oracle_logit_gradient(logits.detach(), layout, tables, upstream, orders, alphabet, temperature, scale)
    assert expected.abs().max() > 0
    torch.testing.assert_close(logits.grad, expected, rtol=1e-12, atol=1e-12)


# Gradients of the parts that have a derivative.


def test_gradients_of_everything_but_the_discretisation_equal_numerical_differences():
    # With the surrogate scaled to zero the discretiser receives nothing, and every gradient is the true derivative
    # of the forward pass at fixed bits. Two documents share the first row; both rows end in padding.
    layout = BatchLayout.packed([[3, 2], [4]], tokens=6)
    module = random_module(5, **SMALL, surrogate_scale=0.0)
    names = [name for name, _ in module.named_parameters()]
    u = torch.randn(2, 6, SMALL["width"], dtype=torch.float64)

    def function(u, *parameters):
        return functional_call(module, dict(zip(names, parameters)), (u, layout))

    assert_gradients(function, u, *(parameter.detach() for parameter in module.parameters()))


# Documents, padding and limits.


def test_suffix_grams_stay_in_their_document_and_incomplete_grams_read_the_biases():
    # One route of one bit, order 2: the gram ending at `t` reads row `a[t-1] + 2 a[t]` of [10, 20, 30, 40]; a bit is
    # set where the input is positive. The query is zero, so every gate is σ(0) = 1/2; the value is `e + 2`.
    # Documents of 3 and 2 tokens, then padding. Symbols 1 0 1 | 0 1: positions 1, 2 and 4 read rows 1, 2, 2;
    # positions 0 and 3 start a document and read only the bias (paper: e = 0 there).
    module = NgramMemory(width=1, routes=1, bits_per_route=1, memory_width=1, orders=(2,), smoothing=False)
    with torch.no_grad():
        module.discretizer.weight.fill_(1.0)
        module.tables[0].copy_(torch.tensor([[10.0], [20.0], [30.0], [40.0]]))
        module.query_norm.weight.fill_(0.0)
        module.value.weight.fill_(1.0)
        module.value.bias.fill_(2.0)
    layout = BatchLayout.packed([[3, 2]], tokens=6)
    output = module(torch.tensor([[[1.0], [-1.0], [1.0], [-1.0], [1.0], [5.0]]]), layout)
    assert output.flatten().tolist() == [1.0, 11.0, 16.0, 1.0, 16.0, 0.0]
    output.sum().backward()
    assert module.value.bias.grad.item() == 2.5
    assert module.tables[0].grad.flatten().tolist() == [0.0, 0.5, 1.0, 0.0]


def run(module, u, layout, weight):
    u = u.clone().requires_grad_(True)
    module.zero_grad()
    output = module(u, layout)
    (output * weight).sum().backward()
    return output.detach(), u.grad, {name: p.grad.clone() for name, p in module.named_parameters()}


def test_packed_documents_equal_separate_documents_and_no_gram_crosses_a_document():
    # A gram reaching across the limit, a smoothing tap reading the neighbour or padding reaching a real position
    # would make the packed row differ from separate rows, in output or in any gradient (surrogate included).
    lengths, tokens = (5, 1, 7), 16
    module = random_module(7, **SNAPSHOT, surrogate_temperature=0.8, surrogate_scale=1.2)
    torch.manual_seed(8)
    width = SNAPSHOT["width"]
    documents = [torch.randn(length, width, dtype=torch.float64) for length in lengths]
    weights_ = [torch.randn(length, width, dtype=torch.float64) for length in lengths]

    packed_layout = BatchLayout.packed([lengths], tokens)
    packed_u = torch.full((1, tokens, width), float("nan"), dtype=torch.float64)
    packed_weight = torch.randn(1, tokens, width, dtype=torch.float64)
    separate_layout = BatchLayout.one_document_per_row(lengths, max(lengths) + 2)
    separate_u = torch.full((len(lengths), max(lengths) + 2, width), 1e3, dtype=torch.float64)
    separate_weight = torch.randn(len(lengths), max(lengths) + 2, width, dtype=torch.float64)
    first = 0
    for row, (document, weight) in enumerate(zip(documents, weights_)):
        span = slice(first, first + len(document))
        packed_u[0, span], packed_weight[0, span] = document, weight
        separate_u[row, : len(document)], separate_weight[row, : len(document)] = document, weight
        first += len(document)

    packed, packed_du, packed_grads = run(module, packed_u, packed_layout, packed_weight)
    separate, separate_du, separate_grads = run(module, separate_u, separate_layout, separate_weight)

    assert torch.all(packed[packed_layout.invalid.expand_as(packed)] == 0)
    assert torch.all(packed_du[packed_layout.invalid.expand_as(packed_du)] == 0)
    first = 0
    for row, length in enumerate(lengths):
        span = slice(first, first + length)
        torch.testing.assert_close(packed[0, span], separate[row, :length])
        torch.testing.assert_close(packed_du[0, span], separate_du[row, :length])
        first += length
    assert packed_grads["discretizer.weight"].abs().max() > 0
    for name, gradient in packed_grads.items():
        torch.testing.assert_close(gradient, separate_grads[name], msg=name)


def test_unread_table_rows_cannot_reach_outputs_or_gradients():
    # `exp004_lngram_incomplete_ngrams_select_poisoned_lookup_rows_before_surrogate_arithmetic_cpu`: no document is
    # three tokens long, so no row of the order-3 table is read. Filled with NaN, it changes nothing.
    layout = BatchLayout.packed([[2, 1], [2]], tokens=3)
    clean = random_module(11, **SMALL)
    poisoned = random_module(11, **SMALL)
    with torch.no_grad():
        poisoned.tables[1].fill_(float("nan"))
    torch.manual_seed(12)
    u = torch.randn(2, 3, SMALL["width"], dtype=torch.float64)
    weight = torch.randn(2, 3, SMALL["width"], dtype=torch.float64)
    clean_output, clean_du, clean_grads = run(clean, u, layout, weight)
    output, du, grads = run(poisoned, u, layout, weight)
    assert torch.equal(output, clean_output)
    assert torch.equal(du, clean_du)
    assert torch.all(grads["tables.1"] == 0)
    for name, gradient in grads.items():
        assert torch.equal(gradient, clean_grads[name]), name
