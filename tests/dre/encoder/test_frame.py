"""The encoder frame: embedding, stream start, stream mixer (oHC), feedforward block, backbone, bank maps."""

import json
import math

import pytest
import torch
from torch import nn
from torch.func import functional_call

from dre.encoder.backbone import BackboneBlock, BackboneOutput
from dre.encoder.embedding import FactorisedEmbedding
from dre.encoder.encoder import OPERATOR_BUILDERS, Encoder, EncoderBankProjection, EncoderSettings, RELAY_NORM_EPSILON
from dre.encoder.mlp import SwiGlu
from dre.encoder.schedule import A5_SCHEDULE, OperatorKind
from dre.encoder.streams import QuaternionRotation, StreamMixer, StreamStart, zero_padding
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import assert_matches, case, reference_dir, weights

GATE_NORM_EPSILON = 8.944271909999158e-7  # snapshot 12400, encoder.backbone.ohc.gate_norm_epsilon
MIXER_NORM_EPSILON = 8e-6  # snapshot 12400, encoder.backbone.ohc.norm_epsilon


def mixer(width: int) -> StreamMixer:
    return StreamMixer(width, 0.01, 0.1, GATE_NORM_EPSILON, MIXER_NORM_EPSILON).double()


def perturb(module: nn.Module, generator: torch.Generator) -> nn.Module:
    """Moves every parameter away from its initial value, so that gates and rotations depend on the input."""
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(0.5 * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype))
    return module


def hamilton(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = p.unbind(-1)
    w2, x2, y2, z2 = q.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        -1,
    )


def test_rotation_equals_the_quaternion_product_q_x_conjugate_r():
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(5, 8, generator=generator, dtype=torch.float64)
    x = torch.randn(5, 4, generator=generator, dtype=torch.float64)
    rotation = QuaternionRotation().double()(logits)

    raw = logits + torch.tensor([1.0, 0, 0, 0, 1.0, 0, 0, 0], dtype=torch.float64)
    q = raw[:, :4] / raw[:, :4].norm(dim=-1, keepdim=True)
    r = raw[:, 4:] / raw[:, 4:].norm(dim=-1, keepdim=True)
    conjugate_r = r * torch.tensor([1.0, -1, -1, -1], dtype=torch.float64)
    expected = hamilton(hamilton(q, x), conjugate_r)

    torch.testing.assert_close((rotation @ x.unsqueeze(-1)).squeeze(-1), expected)
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(5, dtype=torch.float64))
    assert torch.equal(QuaternionRotation()(torch.zeros(1, 8)), torch.eye(4).unsqueeze(0))


def linked_gate_input_gradient(x: torch.Tensor, upstream: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Gradient of `upstream · (x / (‖x‖/√K + ε))` by `x`, written out; at `x = 0` it is `upstream / ε`."""
    width = x.shape[-1]
    rms = x.norm(dim=-1, keepdim=True) / math.sqrt(width)
    direct = upstream / (rms + epsilon)
    safe_rms = torch.where(rms == 0, 1.0, rms)
    radial = x * (x * upstream).sum(-1, keepdim=True) / (width * safe_rms * (rms + epsilon) ** 2)
    return direct - torch.where(rms == 0, 0.0, radial)


def test_mixer_gate_gradient_equals_the_linked_formula_from_zero_to_unit_scale():
    # A real position whose streams are all exactly 0: the gates' derivative there is W / ε_g (ohc.md,
    # "Controller zero-input derivative"); the epsilon outside the root makes it finite.
    generator = torch.Generator().manual_seed(2)
    width = 3
    block = perturb(mixer(width), generator)
    scales = torch.tensor([0.0, 1e-7, 1e-5, 1e-3, 1.0], dtype=torch.float64)
    streams = (scales.view(1, -1, 1, 1) * torch.randn(1, 5, 4, width, generator=generator, dtype=torch.float64))
    streams.requires_grad_(True)
    upstream = torch.randn(1, 5, 16, generator=generator, dtype=torch.float64)

    (gradient,) = torch.autograd.grad((block.gates(streams) * upstream).sum(), streams)

    through_projection = upstream @ block.gate_projection.weight
    expected = linked_gate_input_gradient(streams.detach().flatten(-2), through_projection, GATE_NORM_EPSILON)
    torch.testing.assert_close(gradient.flatten(-2), expected)
    torch.testing.assert_close(gradient[0, 0].flatten(), through_projection[0, 0] / GATE_NORM_EPSILON)


def test_mixer_at_an_all_zero_position_reads_zero_and_writes_only_the_operator_output():
    generator = torch.Generator().manual_seed(3)
    block = perturb(mixer(3), generator)
    streams = torch.zeros(1, 1, 4, 3, dtype=torch.float64, requires_grad=True)
    read = block.read(streams)
    output = torch.randn(1, 1, 3, generator=generator, dtype=torch.float64)
    written = block.write(read, output)

    assert torch.equal(read.work, torch.zeros_like(read.work))
    expected = (read.write_weights * block.write_scale).unsqueeze(-1) * output.unsqueeze(-2)
    torch.testing.assert_close(written, expected)
    (gradient,) = torch.autograd.grad(written.square().sum() + read.work.sum(), streams)
    assert torch.isfinite(gradient).all()


class DocumentMeanRelay(nn.Module):
    """A relay operator for tests: each relay reads the mean of its own document, each position its own relays."""

    def __init__(self, width: int):
        super().__init__()
        self.source = nn.Linear(width, width)
        self.relay = nn.Linear(width, width)

    def forward(self, u, relay_work, layout, write_relays):
        valid = layout.valid.squeeze(-1) > 0
        document = layout.document_id[valid]
        sums = u.new_zeros(layout.document_count, u.shape[-1]).index_add(0, document, u[valid])
        counts = torch.bincount(document, minlength=layout.document_count).to(u.dtype).unsqueeze(-1)
        update = torch.tanh(self.relay(relay_work) + self.source(sums / counts).unsqueeze(1))
        fresh_work, state = write_relays(update)
        relay_summary = fresh_work.mean(1)[layout.document_id.clamp(min=0)]
        return zero_padding(u * torch.sigmoid(relay_summary), layout), state

    def load_rust(self, tensors):
        raise AssertionError("a test operator has no snapshot weights")


TWO_DOCUMENTS_IN_A_ROW = [[3, 2], [4]]


def test_block_gradients_with_two_documents_in_a_row_and_padding():
    generator = torch.Generator().manual_seed(4)
    width, slots = 3, 2
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    feedforward = BackboneBlock(OperatorKind.SWIGLU, SwiGlu(width, 5).double(), mixer(width), None)
    relay = BackboneBlock(OperatorKind.RELAY_ATTENTION, DocumentMeanRelay(width).double(), mixer(width), mixer(width))
    perturb(feedforward, generator)
    perturb(relay, generator)
    streams = torch.randn(2, 6, 4, width, generator=generator)
    relays = torch.randn(layout.document_count, slots, 4, width, generator=generator)

    assert_gradients(lambda x, r: feedforward(x, r, layout), streams, relays)
    assert_gradients(lambda x, r: relay(x, r, layout), streams, relays)


def test_feedforward_gradients_and_padding_that_holds_nan():
    generator = torch.Generator().manual_seed(5)
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    block = perturb(SwiGlu(3, 5).double(), generator)
    u = torch.randn(2, 6, 3, generator=generator, dtype=torch.float64)
    assert_gradients(lambda x: block(x, layout), u)

    dirty = u.masked_fill(layout.invalid, float("nan")).requires_grad_(True)
    output = block(dirty, layout)
    (gradient,) = torch.autograd.grad(output.sum(), dirty)
    assert torch.equal(output, block(u, layout))
    assert torch.equal(output.masked_select(layout.invalid), torch.zeros(3 * 3, dtype=torch.float64))
    assert torch.equal(gradient.masked_select(layout.invalid), torch.zeros(3 * 3, dtype=torch.float64))


def test_embedding_and_stream_start_gradients():
    generator = torch.Generator().manual_seed(6)
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    embedding = FactorisedEmbedding(7, 2, 3).double()
    start = StreamStart(3, 0.02).double()
    ids = torch.randint(0, 7, (2, 6), generator=generator)
    names = ("table.weight", "projection.weight")

    def streams(table, projection, scales, offsets):
        features = functional_call(embedding, dict(zip(names, (table, projection))), (ids, layout))
        return functional_call(start, {"scales": scales, "offsets": offsets}, (features, layout))

    assert_gradients(
        streams,
        embedding.table.weight,
        embedding.projection.weight,
        perturb(start, generator).scales,
        start.offsets,
    )


def small_encoder(seed: int) -> Encoder:
    """Every frame part at toy widths; relay attention is the document-mean test operator."""
    width = 6
    feedforward = (OperatorKind.SWIGLU, {"d_model": width, "d_ff": 8})
    relay = (OperatorKind.RELAY_ATTENTION, {})
    settings = EncoderSettings(
        vocabulary=11,
        embedding_width=4,
        width=width,
        max_tokens=8,
        stream_perturbation_std=0.02,
        relay_slots=3,
        relay_perturbation_std=0.02,
        mixer_gate_scale_init=0.01,
        mixer_write_scale_init=0.1,
        mixer_gate_norm_epsilon=GATE_NORM_EPSILON,
        mixer_norm_epsilon=MIXER_NORM_EPSILON,
        readout_epsilon=1e-5,
        readout_norm_epsilon=8e-6,
        blocks=(feedforward, relay, feedforward, relay, feedforward),
        early_bank_after_block=2,
    )
    builders = {**OPERATOR_BUILDERS, OperatorKind.RELAY_ATTENTION: lambda _: DocumentMeanRelay(width)}
    torch.manual_seed(seed)
    encoder = Encoder(settings, builders).double()
    return perturb(encoder, torch.Generator().manual_seed(seed))


def test_documents_packed_in_one_row_equal_the_same_documents_in_separate_rows():
    encoder = small_encoder(7)
    generator = torch.Generator().manual_seed(8)
    first, second = torch.randint(0, 11, (3,), generator=generator), torch.randint(0, 11, (2,), generator=generator)
    packed_layout = BatchLayout.packed([[3, 2]], tokens=6)
    separate_layout = BatchLayout.packed([[3], [2]], tokens=4)
    packed_ids = torch.zeros(1, 6, dtype=torch.long)
    packed_ids[0, :3], packed_ids[0, 3:5] = first, second
    separate_ids = torch.zeros(2, 4, dtype=torch.long)
    separate_ids[0, :3], separate_ids[1, :2] = first, second

    packed = encoder(packed_ids, packed_layout)
    separate = encoder(separate_ids, separate_layout)

    for name in ("h_early", "h_final"):
        torch.testing.assert_close(getattr(packed, name)[0, :3], getattr(separate, name)[0, :3])
        torch.testing.assert_close(getattr(packed, name)[0, 3:5], getattr(separate, name)[1, :2])
    torch.testing.assert_close(packed.relays_final, separate.relays_final)


def test_values_at_padding_do_not_change_real_positions():
    encoder = small_encoder(9)
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    generator = torch.Generator().manual_seed(10)
    ids = torch.randint(0, 11, (2, 6), generator=generator)
    # An id beyond the vocabulary at padding is never looked up.
    other_ids = ids.masked_fill(layout.invalid.squeeze(-1), 11 + 5)
    clean = encoder.streams(ids, layout)
    dirty = clean.masked_fill(layout.invalid.unsqueeze(-1), float("nan")).detach().requires_grad_(True)
    clean = clean.detach().requires_grad_(True)

    reference = encoder.backbone(clean, layout)
    from_dirty = encoder.backbone(dirty, layout)
    for name in BackboneOutput._fields:
        assert torch.equal(getattr(from_dirty, name), getattr(reference, name))
        assert torch.equal(getattr(encoder(other_ids, layout), name), getattr(encoder(ids, layout), name))
    assert torch.equal(reference.h_final.masked_select(layout.invalid), torch.zeros(3 * 6, dtype=torch.float64))
    loss = lambda output: sum(value.square().sum() for value in output)
    (clean_gradient,) = torch.autograd.grad(loss(reference), clean)
    (dirty_gradient,) = torch.autograd.grad(loss(from_dirty), dirty)
    assert torch.equal(dirty_gradient, clean_gradient)
    assert torch.equal(clean_gradient.masked_select(layout.invalid.unsqueeze(-1)), torch.zeros(3 * 4 * 6, dtype=torch.float64))


def test_bank_projection_starts_as_the_identity_on_the_leading_channels_and_normalises_relays():
    projection = EncoderBankProjection(5, 3, RELAY_NORM_EPSILON).double()
    generator = torch.Generator().manual_seed(11)
    bank = torch.randn(2, 4, 5, generator=generator, dtype=torch.float64)
    bank[..., 3:] = 0.0
    relays = torch.randn(2, 3, 4, 5, generator=generator, dtype=torch.float64)
    projected = projection(BackboneOutput(bank, bank, relays))

    torch.testing.assert_close(projected.h_early, bank[..., :3])
    flat = relays.flatten(-2)
    expected = flat / (flat.square().mean(-1, keepdim=True) + RELAY_NORM_EPSILON).sqrt()
    torch.testing.assert_close(projected.relays_final, expected.unflatten(-1, (4, 5)))
    assert_gradients(lambda h, r: projection(BackboneOutput(h, h, r)), bank, relays)


# Recorded cases of the Rust build on snapshot 12400.


def recorded_cases() -> list[str]:
    directory = reference_dir() / "cases" / "encoder"
    return sorted(path.stem for path in directory.glob("*.json")) if directory.exists() else []


class RecordedOperator(nn.Module):
    """Stands for a block's operator: returns the recorded output and relay update, keeps what it was given."""

    def __init__(self, output: torch.Tensor, relay_update: torch.Tensor | None = None):
        super().__init__()
        self.output = output
        self.relay_update = relay_update
        self.seen: dict[str, torch.Tensor] = {}

    def forward(self, u, *relay_arguments):
        self.seen["read"] = u
        if not relay_arguments:
            return self.output
        relay_work, _, write_relays = relay_arguments
        self.seen["relay_read"] = relay_work
        fresh_work, state = write_relays(self.relay_update)
        self.seen["relay_fresh_read"] = fresh_work
        return self.output, state

    def load_rust(self, tensors):
        pass


@pytest.fixture(scope="module")
def snapshot():
    """The 12400 encoder frame in 64-bit with its snapshot weights; operators other than SwiGLU stand empty."""
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = EncoderSettings.from_rust(config)
    assert tuple(kind for kind, _ in settings.blocks) == A5_SCHEDULE
    empty = lambda _: RecordedOperator(torch.empty(0))
    builders = {kind: (OPERATOR_BUILDERS[kind] if kind is OperatorKind.SWIGLU else empty) for kind in OperatorKind}
    encoder = Encoder(settings, builders)
    encoder.load_rust(weights("encoder."))
    projection = EncoderBankProjection(settings.width, config["denoiser"]["hidden"], RELAY_NORM_EPSILON)
    projection.load_rust(weights("encoder_bank_projection."))
    return encoder.double(), projection.double()


def recorded_case(name):
    tensors, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    return tensors, settings, layout


def as_double(recorded: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return recorded[name].double()


@pytest.mark.reference
@pytest.mark.parametrize("name", recorded_cases())
def test_every_block_reads_and_writes_the_recorded_streams(snapshot, name):
    encoder, _ = snapshot
    recorded, _, layout = recorded_case(name)
    width = encoder.backbone.relay_start.relay_vectors.shape[-1]
    no_relays = torch.zeros(layout.document_count, 1, 4, width, dtype=torch.float64)
    for index, block in enumerate(encoder.backbone.blocks):
        stage = f"stage{index}"
        has_relays = block.kind is OperatorKind.RELAY_ATTENTION
        recorded_operator = RecordedOperator(
            as_double(recorded, f"{stage}.operator_out"),
            as_double(recorded, f"{stage}.relay_update") if has_relays else None,
        )
        operator, block.operator = block.operator, recorded_operator
        try:
            relays_in = as_double(recorded, f"{stage}.relays_in") if has_relays else no_relays
            with torch.no_grad():
                streams_out, relays_out = block(as_double(recorded, f"{stage}.streams_in"), relays_in, layout)
        finally:
            block.operator = operator
        assert_matches(recorded_operator.seen["read"], recorded, f"{stage}.read")
        assert_matches(streams_out, recorded, f"{stage}.streams_out")
        if has_relays:
            assert_matches(recorded_operator.seen["relay_read"], recorded, f"{stage}.relay_read")
            assert_matches(recorded_operator.seen["relay_fresh_read"], recorded, f"{stage}.relay_fresh_read")
            assert_matches(relays_out, recorded, f"{stage}.relays_out")
        if block.kind is OperatorKind.SWIGLU:
            with torch.no_grad():
                output = block.operator(as_double(recorded, f"{stage}.read"), layout)
            assert_matches(output, recorded, f"{stage}.operator_out")


@pytest.mark.reference
@pytest.mark.parametrize("name", recorded_cases())
def test_banks_from_the_token_ids_with_the_recorded_operator_outputs(snapshot, name):
    encoder, projection = snapshot
    recorded, _, layout = recorded_case(name)
    operators = [block.operator for block in encoder.backbone.blocks]
    for index, block in enumerate(encoder.backbone.blocks):
        relay_update = f"stage{index}.relay_update"
        block.operator = RecordedOperator(
            as_double(recorded, f"stage{index}.operator_out"),
            as_double(recorded, relay_update) if relay_update in recorded else None,
        )
    try:
        with torch.no_grad():
            streams = encoder.streams(recorded["input_ids"].long(), layout)
            assert_matches(streams, recorded, "streams_init")
            banks = encoder.backbone(streams, layout)
    finally:
        for block, operator in zip(encoder.backbone.blocks, operators):
            block.operator = operator
    for name_out in BackboneOutput._fields:
        assert_matches(getattr(banks, name_out), recorded, name_out)
    if "projected.h_final" in recorded:
        recorded_banks = BackboneOutput(*(as_double(recorded, field) for field in BackboneOutput._fields))
        with torch.no_grad():
            projected = projection(recorded_banks)
        for name_out in BackboneOutput._fields:
            assert_matches(getattr(projected, name_out), recorded, f"projected.{name_out}")
