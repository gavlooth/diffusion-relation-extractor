import json

import pytest
import torch

from dre.encoder.attention import LocalAttention, LocalGlobalRelaySparse
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import assert_matches, case, reference_dir, weights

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


def precise(recorded, name):
    return recorded.get(f"{name}.f64", recorded[name]).double()


@pytest.mark.reference
@pytest.mark.parametrize(("name", "stage", "kind"), attention_stages())
def test_recorded_encoder_case(name, stage, kind):
    recorded, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    module = snapshot_block(stage, kind)
    read = precise(recorded, f"stage{stage}.read")
    with torch.no_grad():
        if kind == "LocalAttention":
            assert_matches(module(read, layout), recorded, f"stage{stage}.operator_out")
            return
        # The relay stream write belongs to the stream mixer; its recorded result stands in for it here.
        fresh = precise(recorded, f"stage{stage}.relay_fresh_read")
        updates = []

        def write(update):
            updates.append(update)
            return fresh, None

        out, _ = module(read, precise(recorded, f"stage{stage}.relay_read"), layout, write)
    assert_matches(updates[0], recorded, f"stage{stage}.relay_update")
    assert_matches(out, recorded, f"stage{stage}.operator_out")
