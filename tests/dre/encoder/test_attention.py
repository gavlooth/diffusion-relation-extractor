"""Document-local attention is retained by the span prior, not by an encoder block."""

import torch

from dre.encoder.attention import LocalAttention
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients

WIDTH, HEADS, HEAD_DIM, RADIUS = 8, 2, 4, 2


def small(seed=0):
    """A 64-bit block with weights large enough that the softmax is far from uniform."""
    torch.manual_seed(seed)
    module = LocalAttention(WIDTH, HEADS, HEAD_DIM, radius=RADIUS).double()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.7)
    return module


def inputs(layout, seed=1):
    torch.manual_seed(seed)
    return torch.randn(layout.batch, layout.tokens, WIDTH, dtype=torch.float64)


# Two documents share row 0 and leave padding; row 1 holds one document and padding.
PACKED = BatchLayout.packed([[3, 4], [5]], 9)


def per_query(module, u, rows):
    """The block written out one document, head and query at a time, from the reference notes' equations."""
    width = HEAD_DIM

    def rotate(x, position):
        turned = x.clone()
        for i in range(width // 2):
            angle = torch.tensor(position * 10000.0 ** (-2 * i / width), dtype=torch.float64)
            turned[2 * i] = x[2 * i] * angle.cos() - x[2 * i + 1] * angle.sin()
            turned[2 * i + 1] = x[2 * i + 1] * angle.cos() + x[2 * i] * angle.sin()
        return turned

    def attend(query, keys, values):
        return torch.softmax(torch.stack([query @ key for key in keys]) / width ** 0.5, 0) @ torch.stack(values)

    def heads(x):
        return x.view(x.shape[0], HEADS, width)

    out = torch.zeros_like(u)
    for row, lengths in enumerate(rows):
        first = 0
        for length in lengths:
            x = u[row, first:first + length]
            q, k, v = (heads(project(x)) for project in (module.query, module.key, module.value))
            merged = []
            for t in range(length):
                window = range(max(0, t - RADIUS), min(length, t + RADIUS + 1))
                per_head = []
                for h in range(HEADS):
                    keys = [rotate(k[j, h], j) for j in window]
                    values = [v[j, h] for j in window]
                    per_head.append(attend(rotate(q[t, h], t), keys, values))
                merged.append(torch.cat(per_head))
            out[row, first:first + length] = module.output(torch.stack(merged))
            first += length
    return out


def test_equals_the_block_written_one_query_at_a_time():
    rows = [[7, 4], [9]]
    layout = BatchLayout.packed(rows, 12)
    module = small()
    u = inputs(layout)
    with torch.no_grad():
        out = module(u, layout)
        expected = per_query(module, u, rows)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)


def test_gradients_match_numerical_differences():
    module = small()
    assert_gradients(lambda u: module(u, PACKED), inputs(PACKED))


def test_documents_packed_in_one_row_equal_documents_in_separate_rows():
    module = small()
    packed = BatchLayout.packed([[5, 7]], 16)
    apart = BatchLayout.packed([[5], [7]], 16)
    u = inputs(packed)
    separate = torch.zeros(2, 16, WIDTH, dtype=torch.float64)
    separate[0, :5], separate[1, :7] = u[0, :5], u[0, 5:12]
    together = module(u, packed)
    alone = module(separate, apart)
    torch.testing.assert_close(together[0, :5], alone[0, :5], rtol=0, atol=1e-12)
    torch.testing.assert_close(together[0, 5:12], alone[1, :7], rtol=0, atol=1e-12)


def test_padding_values_change_no_real_position_and_receive_no_gradient():
    module = small()
    u = inputs(PACKED)
    padding = PACKED.valid == 0
    clean = u.masked_fill(padding, 0.0).requires_grad_(True)
    dirty = u.masked_fill(padding, float("nan")).requires_grad_(True)
    clean_out = module(clean, PACKED)
    dirty_out = module(dirty, PACKED)
    assert torch.equal(clean_out, dirty_out)
    assert torch.all(dirty_out.masked_select(padding) == 0)
    (gradient,) = torch.autograd.grad(dirty_out.square().sum(), dirty)
    assert torch.all(gradient.masked_select(padding) == 0)
    assert torch.isfinite(gradient).all()


def test_no_attention_weight_falls_on_another_document_of_the_row():
    module = small()
    layout = BatchLayout.packed([[6, 6, 5]], 20)
    u = inputs(layout)
    changed_u = u.clone()
    changed_u[0, 6:12] += 3.0
    out = module(u, layout)
    changed_out = module(changed_u, layout)
    others = torch.cat((torch.arange(0, 6), torch.arange(12, 20)))
    assert torch.equal(out[0, others], changed_out[0, others])
    assert not torch.equal(out[0, 6:12], changed_out[0, 6:12])


def test_local_window_reaches_exactly_radius_positions():
    module = small()
    layout = BatchLayout.packed([[12]], 12)
    u = inputs(layout)
    query = 4
    out = module(u, layout)
    for distance, reaches in ((RADIUS, True), (RADIUS + 1, False)):
        for key in (query - distance, query + distance):
            changed = u.clone()
            changed[0, key] += 3.0
            moved = not torch.equal(module(changed, layout)[0, query], out[0, query])
            assert moved == reaches, f"distance {distance}, key {key}"


def test_window_sees_the_order_of_positions():
    """Without the rotary positions a window holding the whole document would only reverse with its input."""
    module = small()
    layout = BatchLayout.packed([[RADIUS + 1]], RADIUS + 1)
    u = inputs(layout)
    out = module(u, layout)
    reversed_out = module(u.flip(1), layout)
    assert (reversed_out.flip(1) - out).abs().max() > 1e-6
