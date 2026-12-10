"""GHC warm start, independent branch reads/writes, and learning on packed documents."""

import json
from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file
from torch.func import functional_call

from dre.encoder.backbone import BackboneBlock
from dre.encoder.encoder import Encoder, EncoderSettings, OPERATOR_BUILDERS, grown_config
from dre.encoder.rust_weights import tensors_under
from dre.encoder.schedule import OperatorKind
from dre.encoder.streams import StreamMixer, zero_padding
from dre.layout import BatchLayout
from dre.testing.reference import case, reference_dir


OPERATORS = [
    (OperatorKind.WAVELET, dict(d_model=6, levels=2, groups=2, coarse_gate_init=0.88, detail_gate_init=0.12)),
    (OperatorKind.KRON_HOLA, dict(d_model=6, heads=2, key_dim=3, value_dim=4, conv_width=2,
                                 numerical_tile=2, cache_capacity=2, local_span=2, norm_epsilon=1e-5)),
    (OperatorKind.SWIGLU, dict(d_model=6, d_ff=8)),
]


def mixer(width, groups=1):
    return StreamMixer(width, 0.01, 0.1, 8.944271909999158e-7, 8e-6, groups=groups).double()


def active_block(kind, settings):
    torch.manual_seed(73)
    operator = OPERATOR_BUILDERS[kind](settings).double().eval()
    old_mixer = mixer(settings["d_model"])
    with torch.no_grad():
        for parameter in old_mixer.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    grouped = mixer(settings["d_model"], operator.groups)
    grouped.load_state_dict(old_mixer.state_dict(), strict=False)
    return BackboneBlock(kind, operator, grouped), BackboneBlock(kind, deepcopy(operator), old_mixer)


@pytest.mark.parametrize(("kind", "settings"), OPERATORS)
def test_tied_grouped_block_equals_loaded_ohc_exactly_and_learns_after_one_update(kind, settings):
    grouped, original = active_block(kind, settings)
    layout = BatchLayout.packed([[3, 2], [4]], tokens=6)
    streams = zero_padding(torch.randn(2, 6, 4, 6, dtype=torch.float64), layout)
    upstream = torch.randn_like(streams)
    actual = grouped(streams, layout)
    assert torch.equal(actual, original(streams, layout))
    optimizer = torch.optim.SGD(grouped.parameters(), lr=0.01)
    (actual * upstream).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (grouped(streams, layout) * upstream).sum().backward()
    for name in grouped.mixer.new_parameter_names():
        gradient = grouped.mixer.get_parameter(name).grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all() and gradient.count_nonzero(), name


@pytest.mark.parametrize(("kind", "settings"), OPERATORS)
def test_grouped_block_equals_separate_group_functions_with_independent_stream_weights(kind, settings):
    grouped, _ = active_block(kind, settings)
    with torch.no_grad():
        for name in grouped.mixer.new_parameter_names():
            parameter = grouped.mixer.get_parameter(name)
            parameter.add_(0.2 * torch.randn_like(parameter))
    layout = BatchLayout.packed([[3, 2], [4]], tokens=6)
    streams = zero_padding(torch.randn(2, 6, 4, 6, dtype=torch.float64), layout)
    read = grouped.mixer.read(streams)
    expected = read.mix @ streams
    groups = grouped.mixer.groups
    output_weight = grouped.operator.output.weight
    channels = output_weight.shape[-1] // groups
    for index in range(groups):
        weight = torch.zeros_like(output_weight)
        weight[:, index * channels : (index + 1) * channels] = output_weight[:, index * channels : (index + 1) * channels]
        group_input = read.work + read.differences[index]
        output = functional_call(grouped.operator, {"output.weight": weight}, (group_input, layout))
        write = read.write_weights
        if index:
            write = write + read.write_differences[..., index - 1, :]
        expected = expected + (write * grouped.mixer.write_scale).unsqueeze(-1) * output.unsqueeze(-2)
    torch.testing.assert_close(grouped(streams, layout), zero_padding(expected, layout), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(("kind", "settings"), OPERATORS)
def test_distinct_group_reads_preserve_document_separation_and_ignore_nan_padding(kind, settings):
    block, _ = active_block(kind, settings)
    with torch.no_grad():
        block.mixer.group_projection.weight.normal_(std=0.1)
        block.mixer.group_write_bias.normal_(std=0.1)
    packed_layout = BatchLayout.packed([[3, 2]], tokens=6)
    separate_layout = BatchLayout.packed([[3], [2]], tokens=4)
    packed = torch.randn(1, 6, 4, 6, dtype=torch.float64)
    separate = torch.zeros(2, 4, 4, 6, dtype=torch.float64)
    separate[0, :3], separate[1, :2] = packed[0, :3], packed[0, 3:5]
    # Backbone normally selects padded streams before the read; exercise the same boundary here.
    dirty = packed.masked_fill(packed_layout.invalid.unsqueeze(-1), float("nan"))
    actual = block(zero_padding(dirty, packed_layout), packed_layout)
    expected = block(separate, separate_layout)
    torch.testing.assert_close(actual[0, :3], expected[0, :3], rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(actual[0, 3:5], expected[1, :2], rtol=1e-11, atol=1e-12)
    assert not actual[0, 5:].count_nonzero()


def recorded_cases():
    directory = reference_dir() / "cases" / "encoder"
    return sorted(path.stem for path in directory.glob("*.json")) if directory.exists() else []


@pytest.mark.reference
@pytest.mark.parametrize("name", recorded_cases())
def test_12400_all_thirty_tied_blocks_and_both_banks_equal_ohc_exactly(name):
    config = grown_config(json.loads((reference_dir() / "config.json").read_text()))
    encoder = Encoder(EncoderSettings.from_rust(config))
    encoder.load_rust(tensors_under(load_file(reference_dir() / "weights.safetensors"), "encoder."))
    encoder = encoder.double().eval()
    recorded, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    inputs = recorded["input_ids"].long()
    grouped_outputs = []
    handles = [block.register_forward_hook(lambda _module, _args, output: grouped_outputs.append(output.detach()))
               for block in encoder.backbone.blocks]
    with torch.no_grad():
        grouped = encoder(inputs, layout)
    for handle in handles:
        handle.remove()
    for block in encoder.backbone.blocks:
        old = mixer(encoder.embedding.projection.out_features)
        old.rotation.identity_start = block.mixer.rotation.identity_start
        old.load_state_dict({name: value for name, value in block.mixer.state_dict().items()
                             if name not in block.mixer.new_parameter_names()})
        block.mixer = old
    original_outputs = []
    handles = [block.register_forward_hook(lambda _module, _args, output: original_outputs.append(output.detach()))
               for block in encoder.backbone.blocks]
    with torch.no_grad():
        original = encoder(inputs, layout)
    for handle in handles:
        handle.remove()
    for index, (actual, expected) in enumerate(zip(grouped_outputs, original_outputs, strict=True), 1):
        assert torch.equal(actual, expected), f"block {index}"
    assert torch.equal(grouped.h_early, original.h_early)
    assert torch.equal(grouped.h_final, original.h_final)
