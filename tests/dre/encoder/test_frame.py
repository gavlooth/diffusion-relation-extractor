"""The encoder frame: embedding, stream start, stream mixer (oHC), feedforward block, backbone, bank maps."""

import json
import math

import pytest
import torch
from torch import nn
from safetensors.torch import load_file
from torch.func import functional_call

from dre.encoder.backbone import BackboneBlock, BackboneOutput
from dre.encoder.embedding import FactorisedEmbedding
from dre.encoder.encoder import Encoder, EncoderBankProjection, EncoderSettings, retired_rust_encoder_tensors
from dre.encoder.grassmann import GrassmannMixer
from dre.encoder.mlp import SwiGlu
from dre.encoder.rust_weights import tensors_under
from dre.encoder.schedule import A5_SCHEDULE, OperatorKind
from dre.encoder.streams import QuaternionRotation, StreamMixer, StreamStart, zero_padding
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import case, reference_dir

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


TWO_DOCUMENTS_IN_A_ROW = [[3, 2], [4]]


def test_block_gradients_with_two_documents_in_a_row_and_padding():
    generator = torch.Generator().manual_seed(4)
    width = 3
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    feedforward = BackboneBlock(OperatorKind.SWIGLU, SwiGlu(width, 5).double(), mixer(width))
    perturb(feedforward, generator)
    streams = torch.randn(2, 6, 4, width, generator=generator)

    assert_gradients(lambda x: feedforward(x, layout), streams)


def test_rust_import_skips_only_the_named_tensors_of_each_replaced_stage():
    retired = retired_rust_encoder_tensors({"encoder": {"backbone": {
        "schedule": ["LocalAttention", "KronHola", "LocalGlobalRelaySparse"], "relay_init": {},
    }}})
    first = "encoder.backbone.stages.0."
    kron = "encoder.backbone.stages.1."
    hybrid = "encoder.backbone.stages.2."
    assert first + "operator.LocalAttention.query.weight" in retired
    assert hybrid + "operator.LocalGlobalRelaySparse.relay_query.bias" in retired
    assert hybrid + "relay_ohc.stream_norm.gamma" in retired
    assert hybrid + "ohc.stream_norm.gamma" not in retired
    assert hybrid + "operator.LocalGlobalRelaySparse.relay_query.other" not in retired
    assert first + "relay_ohc.stream_norm.gamma" not in retired
    assert kron + "operator.LocalAttention.query.weight" not in retired


def test_new_grassmann_delta_preserves_the_trained_source_rotation():
    generator = torch.Generator().manual_seed(14)
    width = 4
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    source_mixer = perturb(mixer(width), generator)
    block = BackboneBlock(OperatorKind.GRASSMANN, GrassmannMixer(width, rank=3).double(), source_mixer).eval()
    streams = torch.randn(2, 6, 4, width, generator=generator, dtype=torch.float64)
    read = source_mixer.read(streams)
    expected = zero_padding(read.mix @ streams, layout)
    assert not torch.equal(expected, zero_padding(streams, layout))
    torch.testing.assert_close(block(streams, layout), expected, atol=0, rtol=0)


@pytest.mark.parametrize(("kind", "settings", "exit_name", "inner_name"), [
    (OperatorKind.GRASSMANN, {"width": 6, "rank": 3}, "output_gate", "project.weight"),
    (OperatorKind.WAVELET, dict(d_model=6, levels=2, groups=2, coarse_gate_init=0.88, detail_gate_init=0.12),
     "output.weight", "input.weight"),
    (OperatorKind.KRON_HOLA, dict(d_model=6, heads=2, key_dim=4, value_dim=5, conv_width=3, numerical_tile=3,
                                  cache_capacity=3, local_span=4, norm_epsilon=1e-5),
     "output.weight", "forward_direction.v.weight"),
    (OperatorKind.SWIGLU, {"d_model": 6, "d_ff": 8}, "output.weight", "value.weight"),
])
def test_inserted_block_is_identity_then_learns(kind, settings, exit_name, inner_name):
    torch.manual_seed(14)
    frame = EncoderSettings(vocabulary=11, embedding_width=4, width=6, max_tokens=8, stream_perturbation_std=0.02,
                            mixer_gate_scale_init=0.01, mixer_write_scale_init=0.1,
                            mixer_gate_norm_epsilon=GATE_NORM_EPSILON, mixer_norm_epsilon=MIXER_NORM_EPSILON,
                            readout_epsilon=1e-5, readout_norm_epsilon=MIXER_NORM_EPSILON,
                            blocks=((kind, settings),), early_bank_after_block=1, rust_indices=(None,))
    block = Encoder(frame).backbone.blocks[0].double().eval()
    layout = BatchLayout.packed(TWO_DOCUMENTS_IN_A_ROW, tokens=6)
    streams = zero_padding(torch.randn(2, 6, 4, 6, dtype=torch.float64), layout)
    upstream = torch.randn_like(streams)
    optimizer = torch.optim.SGD(block.parameters(), lr=0.01)
    result = block(streams, layout)
    assert torch.equal(result, streams)
    (result * upstream).sum().backward()
    exit_gradient = block.operator.get_parameter(exit_name).grad
    assert torch.isfinite(exit_gradient).all() and exit_gradient.count_nonzero()
    rotation_gradient = block.mixer.gate_projection.weight.grad[-block.mixer.mix_bias.numel():]
    assert torch.isfinite(rotation_gradient).all() and rotation_gradient.count_nonzero()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (block(streams, layout) * upstream).sum().backward()
    inner_gradient = block.operator.get_parameter(inner_name).grad
    assert torch.isfinite(inner_gradient).all() and inner_gradient.count_nonzero()
    for name in block.mixer.new_parameter_names():
        gradient = block.mixer.get_parameter(name).grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all() and gradient.count_nonzero(), name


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
    """Every frame part at toy widths, with active Grassmann updates."""
    width = 6
    feedforward = (OperatorKind.SWIGLU, {"d_model": width, "d_ff": 8})
    grassmann = (OperatorKind.GRASSMANN, {"width": width, "rank": 3})
    settings = EncoderSettings(
        vocabulary=11,
        embedding_width=4,
        width=width,
        max_tokens=8,
        stream_perturbation_std=0.02,
        mixer_gate_scale_init=0.01,
        mixer_write_scale_init=0.1,
        mixer_gate_norm_epsilon=GATE_NORM_EPSILON,
        mixer_norm_epsilon=MIXER_NORM_EPSILON,
        readout_epsilon=1e-5,
        readout_norm_epsilon=8e-6,
        blocks=(feedforward, grassmann, feedforward, grassmann, feedforward),
        early_bank_after_block=2,
    )
    torch.manual_seed(seed)
    encoder = Encoder(settings).double().eval()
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


def test_bank_projections_start_as_the_identity_on_the_leading_channels():
    projection = EncoderBankProjection(5, 3).double()
    generator = torch.Generator().manual_seed(11)
    bank = torch.randn(2, 4, 5, generator=generator, dtype=torch.float64)
    bank[..., 3:] = 0.0
    projected = projection(BackboneOutput(bank, -bank))

    torch.testing.assert_close(projected.h_early, bank[..., :3])
    torch.testing.assert_close(projected.h_final, -bank[..., :3])
    assert_gradients(lambda h, f: projection(BackboneOutput(h, f)), bank, -bank)


# Recorded cases of the Rust build on snapshot 12400.


def recorded_cases() -> list[str]:
    directory = reference_dir() / "cases" / "encoder"
    return sorted(path.stem for path in directory.glob("*.json")) if directory.exists() else []


def snapshot_frame(tensors: dict[str, torch.Tensor]) -> tuple[Encoder, EncoderBankProjection]:
    """Warm-start the actual production operators and their common source frame from snapshot 12400."""
    config = json.loads((reference_dir() / "config.json").read_text())
    settings = EncoderSettings.from_rust(config)
    encoder = Encoder(settings)
    projection = EncoderBankProjection(settings.width, config["denoiser"]["hidden"])
    before = {name: p._version for name, p in encoder.named_parameters()}
    encoder.load_rust(tensors_under(tensors, "encoder."))
    projection.load_rust(tensors_under(tensors, "encoder_bank_projection."))
    untouched = {name for name, p in encoder.named_parameters() if p._version == before[name]}
    assert untouched == encoder.new_parameter_names()
    return encoder, projection


@pytest.mark.reference(archive=True)
def test_snapshot_weights_fill_every_frame_parameter_and_use_every_frame_tensor():
    config = json.loads((reference_dir() / "config.json").read_text())
    assert tuple(kind for kind, _ in EncoderSettings.from_rust(config).blocks) == A5_SCHEDULE
    tensors = load_file(reference_dir() / "weights.safetensors")

    encoder, projection = snapshot_frame(tensors)
    # Check every source mixer at its own index, not just total coverage: swapping two
    # equal-width mixers would fill every parameter and still change the encoder.
    for index, block in enumerate(encoder.backbone.blocks):
        source = tensors_under(tensors, f"encoder.backbone.stages.{index}.ohc.")
        for name, parameter in block.mixer.named_parameters():
            if name in block.mixer.new_parameter_names():
                continue
            saved = source["stream_norm.gamma" if name == "stream_norm_gain" else name]
            assert torch.equal(parameter, saved.T if name == "gate_projection.weight" else saved)
    new = encoder.new_parameter_names()
    parameters = [p for name, p in encoder.named_parameters() if name not in new] + list(projection.parameters())
    retired = retired_rust_encoder_tensors(config)
    frame_tensors = [
        tensor
        for name, tensor in tensors.items()
        if name.startswith(("encoder.", "encoder_bank_projection."))
        and name not in retired
    ]
    assert sum(parameter.numel() for parameter in parameters) == sum(tensor.numel() for tensor in frame_tensors)


def as_double(recorded: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return recorded[name].double()


def difference(actual: torch.Tensor, recorded: dict[str, torch.Tensor], name: str) -> str:
    """Largest absolute difference from the Rust recording, and the same divided by the recording's largest value."""
    expected = recorded[name].double()
    assert actual.shape == expected.shape, f"{name}: shape {tuple(actual.shape)}, recorded {tuple(expected.shape)}"
    largest = (actual.double() - expected).abs().max().item()
    scale = expected.abs().max().item()
    return f"{name:32s} largest difference {largest:.3e}  relative {largest / scale if scale else float('nan'):.3e}"


@pytest.mark.reference
@pytest.mark.parametrize("name", recorded_cases())
def test_report_differences_from_the_recorded_rust_cases(name):
    """A sanity report, not an exactness test (owner, 2026-12-10): run with `-s` to read the differences."""
    encoder, projection = snapshot_frame(load_file(reference_dir() / "weights.safetensors"))
    projection = projection.double()
    encoder.embedding.double()
    encoder.stream_start.double()
    recorded, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    lines = []
    backbone = encoder.backbone
    for index, block in enumerate(encoder.backbone.blocks):
        stage = f"stage{index}"
        source_mixer = block.mixer.double()
        with torch.no_grad():
            read = source_mixer.read(as_double(recorded, f"{stage}.streams_in"))
            streams_out = zero_padding(source_mixer.write(read, as_double(recorded, f"{stage}.operator_out")), layout)
        lines.append(difference(read.work, recorded, f"{stage}.read"))
        lines.append(difference(streams_out, recorded, f"{stage}.streams_out"))
        if block.kind is OperatorKind.SWIGLU:
            with torch.no_grad():
                output = block.operator.double()(as_double(recorded, f"{stage}.read"), layout)
            lines.append(difference(output, recorded, f"{stage}.operator_out"))
    with torch.no_grad():
        streams = encoder.streams(recorded["input_ids"].long(), layout)
        early_stage = backbone.early_bank_after_block - 1
        last_stage = len(backbone.blocks) - 1
        banks = BackboneOutput(
            zero_padding(backbone.early_readout.double()(as_double(recorded, f"stage{early_stage}.streams_out")), layout),
            zero_padding(backbone.final_readout.double()(as_double(recorded, f"stage{last_stage}.streams_out")), layout),
        )
    lines.append(difference(streams, recorded, "streams_init"))
    lines += [difference(getattr(banks, field), recorded, field) for field in BackboneOutput._fields]
    if "projected.h_final" in recorded:
        recorded_banks = BackboneOutput(*(as_double(recorded, field) for field in BackboneOutput._fields))
        with torch.no_grad():
            projected = projection(recorded_banks)
        lines += [difference(getattr(projected, field), recorded, f"projected.{field}") for field in BackboneOutput._fields]
    print(f"\n{name} (64-bit port against the Rust recording):\n" + "\n".join(lines))
