import functools
import json
import math

import pytest
import torch

from dre.encoder.kron_hola import BidirKronHola, Chunks, select_cache
from dre.layout import BatchLayout, RelationDefinitionChunkLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import case, reference_dir, weights

SMALL = dict(d_model=6, heads=2, key_dim=4, value_dim=5, conv_width=3, numerical_tile=3, cache_capacity=3,
             local_span=4, norm_epsilon=1e-5)


def small_layer(seed=0, **changes):
    torch.manual_seed(seed)
    layer = BidirKronHola(**{**SMALL, **changes}).double()
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            parameter.copy_(torch.randn_like(parameter) * (0.3 if "weight" in name else 1.0))
    return layer


# Plain sequential port of `rust/crates/dre-kron-hola/src/layer_reference.rs`, one position at a time.

def reference_document(x, direction, config):
    heads, keys, values = config["heads"], config["key_dim"], config["value_dim"]
    epsilon, width = config["norm_epsilon"], config["conv_width"]
    length = x.shape[0]
    sigmoid = lambda a: 1.0 / (1.0 + math.exp(-a))
    floor = lambda a: a / max(a.norm().item(), 1e-12)
    rms = lambda a, g: a * g / torch.sqrt(a.square().mean() + epsilon)

    def convolve(projected, taps):
        out = torch.zeros_like(projected)
        for position in range(length):
            for lag in range(min(width, position + 1)):
                out[position] += projected[position - lag] * taps[lag]
        return out * torch.sigmoid(out)

    raw_q = convolve(x @ direction.q.weight.T, direction.q_conv)
    raw_k = convolve(x @ direction.k.weight.T, direction.k_conv)
    raw_v = convolve(x @ direction.v.weight.T, direction.v_conv)
    decay = x @ direction.decay.weight.T
    erase = x @ direction.erase.weight.T + direction.erase.bias
    write = x @ direction.write.weight.T + direction.write.bias
    gate = x @ direction.output_gate.weight.T + direction.output_gate.bias
    result = torch.zeros(length, heads * values, dtype=x.dtype)
    for head in range(heads):
        key_range, value_range = slice(head * keys, (head + 1) * keys), slice(head * values, (head + 1) * values)
        state = torch.zeros(keys, values, dtype=x.dtype)
        scores, recurrent, cache_q, cache_k = [], [], [], []
        for position in range(length):
            q, k, v = floor(raw_q[position, key_range]), floor(raw_k[position, key_range]), floor(raw_v[position, value_range])
            cache_q.append(rms(raw_q[position, key_range], direction.cache.q_norm.gamma))
            cache_k.append(rms(raw_k[position, key_range], direction.cache.k_norm.gamma))
            for i in range(keys):
                pre = (decay[position, head * keys + i] + direction.decay_bias[head * keys + i]).item()
                softplus = max(pre, 0.0) + math.log1p(math.exp(-abs(pre)))
                state[i] *= math.exp(-math.exp(direction.decay_scale[head].item()) * softplus)
            correction = sigmoid(write[position, head].item()) - sigmoid(erase[position, head].item()) * (k @ state @ v).item()
            scores.append(math.sqrt(k.square().sum().item() * (correction * v).square().sum().item()))
            state = state + correction * torch.outer(k, v)
            recurrent.append(q @ state / math.sqrt(keys))
        cache = []
        for first in range(0, length, config["local_span"]):
            end = min(first + config["local_span"], length)
            for position in range(first, end):
                visible = cache + list(range(first, position + 1))
                logits = [(cache_q[position] @ cache_k[source]).item() / math.sqrt(keys) for source in visible]
                logits.append(direction.cache.sink[head].item())
                top = max(logits)
                total = sum(math.exp(l - top) for l in logits)
                mixed = recurrent[position].clone()
                for source, logit in zip(visible, logits):
                    mixed += torch.sigmoid(direction.cache.gate[head]) * math.exp(logit - top) / total * raw_v[source, value_range]
                mixed = mixed * torch.sigmoid(gate[position, value_range])
                result[position, value_range] = rms(mixed, direction.norm.gamma)
            cache.extend(range(first, end))
            cache.sort(key=lambda source: (-scores[source], source))
            del cache[config["cache_capacity"]:]
    return result


def reference_layer(layer, u, documents_per_row, config):
    out = torch.zeros(u.shape[0], u.shape[1], config["d_model"], dtype=u.dtype)
    for row, lengths in enumerate(documents_per_row):
        start = 0
        for length in lengths:
            x = u[row, start:start + length]
            forward = reference_document(x, layer.forward_direction, config)
            reverse = reference_document(x.flip(0), layer.reverse_direction, config).flip(0)
            out[row, start:start + length] = torch.cat([forward, reverse], -1) @ layer.output.weight.T
            start += length
    return out


@pytest.mark.parametrize(("layout_type", "documents", "span_width"), (
    (BatchLayout, [[11, 7], [14]], 4),
    (BatchLayout, [[3, 1], [2, 3], []], 4),
    (RelationDefinitionChunkLayout, [[3, 1], [2, 3], []], 3),
    (RelationDefinitionChunkLayout, [[3, 4], [4], []], 4),
))
def test_layer_equals_plain_sequential_reference(layout_type, documents, span_width):
    """Cover first-span attention and cached spans, mixed lengths and padding."""
    layer = small_layer()
    layout = layout_type.packed(documents, tokens=19)
    u = torch.randn(layout.batch, layout.tokens, SMALL["d_model"], dtype=torch.float64)
    widths = []

    def observe_span_width(_direction, args):
        widths.append(args[3].length)

    with torch.no_grad(), layer.forward_direction.register_forward_pre_hook(observe_span_width):
        actual = layer(u, layout)
        expected = reference_layer(layer, u, documents, SMALL)
    assert widths == [span_width]
    assert (actual - expected).abs().max().item() < 1e-12


def merged_cache(scores, start, end, span, capacity):
    """Rust's selection (`hola.rs` `selection_kernel`): merge the cache with each finished span."""
    cache, snapshots = [], []
    for first in range(start, end, span):
        last = min(first + span, end)
        snapshots.append(list(cache))
        cache = sorted(cache + list(range(first, last)), key=lambda p: (-scores[p], p))[:capacity]
    return snapshots


def test_cache_selection_equals_rust_merge_with_ties():
    torch.manual_seed(1)
    documents = [[23, 9], [30]]
    layout = BatchLayout.packed(documents, tokens=33)
    span, capacity = 4, 5
    # Few distinct values, so ties are common and the earlier position must win them.
    scores = torch.randint(0, 3, (2, 33, 2)).double()
    spans = Chunks.build(layout, span, "cpu")
    positions, selected = select_cache(scores, spans, capacity)
    for m in range(len(spans.row)):
        row, first, start = spans.row[m].item(), spans.first[m].item(), spans.document_start[m].item()
        end = start + next(length for s, length in zip(
            [sum(documents[row][:i]) for i in range(len(documents[row]))], documents[row]) if s == start)
        for head in range(2):
            expected = merged_cache(scores[row, :, head].tolist(), start, end, span, capacity)[(first - start) // span]
            assert positions[m, head][selected[m, head]].tolist() == expected


@pytest.mark.parametrize(("layout_type", "documents"), (
    (BatchLayout, [[9, 5], [10]]),
    (RelationDefinitionChunkLayout, [[3, 2], [1, 3], []]),
))
def test_gradients_with_two_documents_in_a_row_and_padding(layout_type, documents):
    layer = small_layer(seed=2)
    layout = layout_type.packed(documents, tokens=15)
    names = [name for name, _ in layer.named_parameters()]

    def function(u, *parameters):
        return torch.func.functional_call(layer, dict(zip(names, parameters)), (u, layout))

    u = torch.randn(layout.batch, layout.tokens, SMALL["d_model"], dtype=torch.float64)
    assert_gradients(function, u, *[parameter.detach() for parameter in layer.parameters()])


def test_packed_documents_equal_separate_rows_and_padding_is_ignored():
    layer = small_layer(seed=3)
    lengths = [13, 6, 9]
    u = torch.randn(1, 30, SMALL["d_model"], dtype=torch.float64)
    packed_layout = BatchLayout.packed([lengths], tokens=30)
    u[0, sum(lengths):] = 1e3 * torch.randn(30 - sum(lengths), SMALL["d_model"])
    u.requires_grad_(True)
    packed = layer(u, packed_layout)
    separate_input = torch.randn(3, 16, SMALL["d_model"], dtype=torch.float64) * 1e3
    start = 0
    for row, length in enumerate(lengths):
        separate_input[row, :length] = u[0, start:start + length].detach()
        start += length
    separate = layer(separate_input, BatchLayout.one_document_per_row(lengths, tokens=16))
    start = 0
    for row, length in enumerate(lengths):
        assert (packed[0, start:start + length] - separate[row, :length]).abs().max().item() < 1e-12
        start += length
    assert packed[0, sum(lengths):].abs().max().item() == 0.0
    # Nothing reaches the first document from the second or from padding.
    (gradient,) = torch.autograd.grad(packed[0, :lengths[0]].sum(), u)
    assert gradient[0, lengths[0]:].abs().max().item() == 0.0


def encoder_cases():
    directory = reference_dir() / "cases" / "encoder"
    return sorted(path.stem for path in directory.glob("*.safetensors")) if directory.exists() else []


@functools.cache
def kron_stages() -> dict[int, tuple[dict, dict[str, torch.Tensor]]]:
    """Every `KronHolaBidir` stage of snapshot 12400: its settings and its Rust tensors."""
    tensors = weights("encoder.backbone.stages.")
    blocks = json.loads((reference_dir() / "config.json").read_text())["encoder"]["backbone"]["block_configs"]
    stages = {}
    for index, block in enumerate(blocks):
        if "KronHolaBidir" in block:
            prefix = f"{index}.operator.KronHolaBidir."
            settings = {key: value for key, value in block["KronHolaBidir"].items() if key != "precision"}
            stages[index] = (settings, {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)})
    return stages


def trained_layer(stage: int) -> BidirKronHola:
    config, parameters = kron_stages()[stage]
    layer = BidirKronHola(**config)
    layer.load_rust(parameters)
    return layer


@pytest.mark.reference
def test_trained_weights_load_by_name_with_checked_shapes():
    stages = kron_stages()
    assert sorted(stages) == [3, 8, 10, 15, 17]
    for stage in stages:
        layer = trained_layer(stage)
        assert torch.equal(
            layer.forward_direction.q.weight, stages[stage][1]["forward.q.weight"].t()
        ), "a Burn [inputs, outputs] weight was not transposed"


@pytest.mark.reference
@pytest.mark.parametrize("name", encoder_cases() or [pytest.param(None, marks=pytest.mark.skip("no recorded encoder case"))])
def test_operator_output_against_rust_recording(name):
    """A sanity check, not an exactness requirement: prints the largest differences from Rust's output."""
    tensors, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    for stage in kron_stages():
        layer = trained_layer(stage).double()
        with torch.no_grad():
            out = layer(tensors[f"stage{stage}.read"].double(), layout)
        recorded = tensors[f"stage{stage}.operator_out"].double()
        assert out.shape == recorded.shape
        absolute = (out - recorded).abs().max().item()
        relative = absolute / recorded.abs().max().item()
        print(f"{name} stage {stage}: largest absolute difference {absolute:.3e}, relative to largest output {relative:.3e}")
