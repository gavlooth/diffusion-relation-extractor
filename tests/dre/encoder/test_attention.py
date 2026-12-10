import json

import pytest
import torch

from dre.encoder.attention import LocalAttention, LocalGlobalRelaySparse
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import case, reference_dir, weights

WIDTH, HEADS, HEAD_DIM, RADIUS, RELAYS = 8, 2, 4, 2, 3


def small(kind, seed=0, **options):
    """A 64-bit block with weights large enough that the softmax is far from uniform."""
    torch.manual_seed(seed)
    module = kind(WIDTH, HEADS, HEAD_DIM, radius=RADIUS, **options).double()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.7)
    return module


def inputs(layout, seed=1):
    torch.manual_seed(seed)
    u = torch.randn(layout.batch, layout.tokens, WIDTH, dtype=torch.float64)
    relays = torch.randn(layout.document_count, RELAYS, WIDTH, dtype=torch.float64)
    return u, relays


def residual_write(relays):
    """A stand-in for the relay stream write: the fresh read is the old read plus the update."""
    return lambda update: (relays + update, update)


def run(module, u, relays, layout):
    if isinstance(module, LocalAttention):
        return module(u, layout), None
    return module(u, relays, layout, residual_write(relays))


KINDS = [LocalAttention, LocalGlobalRelaySparse]
# Two documents share row 0 and leave padding; row 1 holds one document and padding.
PACKED = BatchLayout.packed([[3, 4], [5]], 9)


def per_query(module, u, relays, rows):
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

    relay = isinstance(module, LocalGlobalRelaySparse)
    prefix = "source_" if relay else ""
    out = torch.zeros_like(u)
    updates = []
    document = 0
    for row, lengths in enumerate(rows):
        first = 0
        for length in lengths:
            x = u[row, first:first + length]
            q, k, v = (heads(getattr(module, prefix + name)(x)) for name in ("query", "key", "value"))
            if relay:
                own = relays[document]
                rq, rk, rv = (heads(getattr(module, "relay_" + name)(own)) for name in ("query", "key", "value"))
                read = torch.stack([torch.stack([
                    attend(rq[a, h], list(k[:, h]) + list(rk[:, h]), list(v[:, h]) + list(rv[:, h]))
                    for h in range(HEADS)]).flatten() for a in range(own.shape[0])])
                update = module.relay_output(read)
                updates.append(update)
                fresh = own + update
                fk, fv = heads(module.relay_key(fresh)), heads(module.relay_value(fresh))
            merged = []
            for t in range(length):
                window = range(max(0, t - RADIUS), min(length, t + RADIUS + 1))
                per_head = []
                for h in range(HEADS):
                    keys = [rotate(k[j, h], j) for j in window]
                    values = [v[j, h] for j in window]
                    scores_of = [rotate(q[t, h], t)] * len(keys)
                    if relay:
                        keys += list(fk[:, h])
                        values += list(fv[:, h])
                        scores_of += [q[t, h]] * fk.shape[0]
                    scores = torch.stack([query @ key for query, key in zip(scores_of, keys)]) / width ** 0.5
                    per_head.append(torch.softmax(scores, 0) @ torch.stack(values))
                merged.append(torch.cat(per_head))
            out[row, first:first + length] = getattr(module, prefix + "output")(torch.stack(merged))
            first += length
            document += 1
    return out, (torch.stack(updates) if updates else None)


@pytest.mark.parametrize("kind", [LocalAttention, LocalGlobalRelaySparse])
def test_equals_the_block_written_one_query_at_a_time(kind):
    rows = [[7, 4], [9]]
    layout = BatchLayout.packed(rows, 12)
    module = small(kind)
    u, relays = inputs(layout)
    with torch.no_grad():
        out, update = run(module, u, relays, layout)
        expected, expected_update = per_query(module, u, relays, rows)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
    if update is not None:
        torch.testing.assert_close(update, expected_update, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_match_numerical_differences(kind):
    module = small(kind)
    u, relays = inputs(PACKED)
    if kind is LocalAttention:
        assert_gradients(lambda u: module(u, PACKED), u)
    else:
        assert_gradients(lambda u, relays: module(u, relays, PACKED, residual_write(relays)), u, relays)


@pytest.mark.parametrize("kind", KINDS)
def test_documents_packed_in_one_row_equal_documents_in_separate_rows(kind):
    module = small(kind)
    packed = BatchLayout.packed([[5, 7]], 16)
    apart = BatchLayout.packed([[5], [7]], 16)
    u, relays = inputs(packed)
    separate = torch.zeros(2, 16, WIDTH, dtype=torch.float64)
    separate[0, :5], separate[1, :7] = u[0, :5], u[0, 5:12]
    together, together_state = run(module, u, relays, packed)
    alone, alone_state = run(module, separate, relays, apart)
    torch.testing.assert_close(together[0, :5], alone[0, :5], rtol=0, atol=1e-12)
    torch.testing.assert_close(together[0, 5:12], alone[1, :7], rtol=0, atol=1e-12)
    if together_state is not None:
        torch.testing.assert_close(together_state, alone_state, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_padding_values_change_no_real_position_and_receive_no_gradient(kind):
    module = small(kind)
    u, relays = inputs(PACKED)
    padding = PACKED.valid == 0
    clean = u.masked_fill(padding, 0.0).requires_grad_(True)
    dirty = u.masked_fill(padding, float("nan")).requires_grad_(True)
    clean_out, clean_state = run(module, clean, relays, PACKED)
    dirty_out, dirty_state = run(module, dirty, relays, PACKED)
    assert torch.equal(clean_out, dirty_out)
    assert torch.all(dirty_out.masked_select(padding) == 0)
    if dirty_state is not None:
        assert torch.equal(clean_state, dirty_state)
    loss = dirty_out.square().sum() + (0 if dirty_state is None else dirty_state.square().sum())
    (gradient,) = torch.autograd.grad(loss, dirty)
    assert torch.all(gradient.masked_select(padding) == 0)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("kind", KINDS)
def test_no_attention_weight_falls_on_another_document_of_the_row(kind):
    module = small(kind)
    layout = BatchLayout.packed([[6, 6, 5]], 20)
    u, relays = inputs(layout)
    changed_u, changed_relays = u.clone(), relays.clone()
    changed_u[0, 6:12] += 3.0
    changed_relays[1] += 3.0
    out, state = run(module, u, relays, layout)
    changed_out, changed_state = run(module, changed_u, changed_relays, layout)
    others = torch.cat((torch.arange(0, 6), torch.arange(12, 20)))
    assert torch.equal(out[0, others], changed_out[0, others])
    assert not torch.equal(out[0, 6:12], changed_out[0, 6:12])
    if state is not None:
        assert torch.equal(state[[0, 2]], changed_state[[0, 2]])
        assert not torch.equal(state[1], changed_state[1])


def test_local_window_reaches_exactly_radius_positions():
    module = small(LocalAttention)
    layout = BatchLayout.packed([[12]], 12)
    u, _ = inputs(layout)
    query = 4
    out = module(u, layout)
    for distance, reaches in ((RADIUS, True), (RADIUS + 1, False)):
        for key in (query - distance, query + distance):
            changed = u.clone()
            changed[0, key] += 3.0
            moved = not torch.equal(module(changed, layout)[0, query], out[0, query])
            assert moved == reaches, f"distance {distance}, key {key}"


@pytest.mark.parametrize("kind", KINDS)
def test_window_sees_the_order_of_positions(kind):
    """Without the rotary positions a window holding the whole document would only reverse with its input."""
    module = small(kind)
    layout = BatchLayout.packed([[RADIUS + 1]], RADIUS + 1)
    u, relays = inputs(layout)
    out, _ = run(module, u, relays, layout)
    reversed_out, _ = run(module, u.flip(1), relays, layout)
    assert (reversed_out.flip(1) - out).abs().max() > 1e-6


@pytest.mark.parametrize("kind", KINDS)
def test_silenced_block_contributes_exactly_zero(kind):
    module = small(kind)
    silenced = small(kind, silenced=True)
    u, relays = inputs(PACKED)
    written = []

    def write(update):
        written.append(update)
        return relays + update, ("state", len(written))

    if kind is LocalAttention:
        assert module(u, PACKED).abs().sum() > 0
        assert torch.equal(silenced(u, PACKED), torch.zeros_like(u))
        return
    out, _ = module(u, relays, PACKED, write)
    assert out.abs().sum() > 0 and written[0].abs().sum() > 0
    out, state = silenced(u, relays, PACKED, write)
    assert torch.equal(out, torch.zeros_like(u))
    assert torch.equal(written[1], torch.zeros_like(relays))
    assert state == ("state", 2)


# Recorded encoder cases of snapshot 12400.

ATTENTION = {"LocalAttention": LocalAttention, "LocalGlobalRelaySparse": LocalGlobalRelaySparse}


def attention_stages():
    """`(case, stage, operator)` for every attention stage of every recorded encoder case."""
    found = []
    for path in sorted((reference_dir() / "cases" / "encoder").glob("*.json")):
        for stage in json.loads(path.read_text())["stages"]:
            if stage["operator"] in ATTENTION:
                found.append((path.stem, stage["stage"], stage["operator"]))
    return found


def snapshot_block(stage, kind):
    """The block's settings in the snapshot's configuration (`config.json` beside the weights)."""
    config = json.loads((reference_dir() / "config.json").read_text())
    block = config["encoder"]["backbone"]["block_configs"][stage][kind]
    module = ATTENTION[kind](block["d"], block["heads"], block["head_dim"])
    module.load_rust(weights(f"encoder.backbone.stages.{stage}.operator.{kind}."))
    return module.double()


def snapshot_attention_blocks():
    path = reference_dir() / "config.json"
    if not path.exists():
        return []
    blocks = json.loads(path.read_text())["encoder"]["backbone"]["block_configs"]
    return [(stage, kind) for stage, block in enumerate(blocks) for kind in block if kind in ATTENTION]


@pytest.mark.reference
@pytest.mark.parametrize(("stage", "kind"), snapshot_attention_blocks())
def test_snapshot_weights_load_by_name_with_their_shapes(stage, kind):
    snapshot_block(stage, kind)


def precise(recorded, name):
    return recorded.get(f"{name}.f64", recorded[name]).double()


def compare(actual, recorded, name):
    """Print the largest absolute and relative difference from the Rust output; fail only when the output is
    plainly different (a wrong formula, a transposed weight or a missing term changes it at order one).
    Owner, 2026-12-10: exact agreement with the Rust build is not required, the weights are a warm start."""
    expected = precise(recorded, name)
    absolute = (actual - expected).abs().max().item()
    relative = absolute / expected.abs().max().item()
    print(f"{name}: largest absolute difference {absolute:.3e}, relative to the largest value {relative:.3e}")
    assert relative < 1e-2, f"{name} differs plainly from the Rust output"


@pytest.mark.reference
@pytest.mark.parametrize(("name", "stage", "kind"), attention_stages())
def test_recorded_encoder_case(name, stage, kind):
    recorded, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    module = snapshot_block(stage, kind)
    read = precise(recorded, f"stage{stage}.read")
    with torch.no_grad():
        if kind == "LocalAttention":
            compare(module(read, layout), recorded, f"stage{stage}.operator_out")
            return
        # The relay stream write belongs to the stream mixer; its recorded result stands in for it here.
        fresh = precise(recorded, f"stage{stage}.relay_fresh_read")
        updates = []

        def write(update):
            updates.append(update)
            return fresh, None

        out, _ = module(read, precise(recorded, f"stage{stage}.relay_read"), layout, write)
    compare(updates[0], recorded, f"stage{stage}.relay_update")
    compare(out, recorded, f"stage{stage}.operator_out")
