import re

import numpy as np
import pytest
import torch
from torch.func import functional_call

from dre.encoder.wavelet import SMOOTHING_FILTER, WaveletDyn, level_reach, undecimated_bands
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.testing.reference import assert_matches, case, reference_dir, weights

# Snapshot 12400 settings (`encoder.backbone.block_configs[i].Wavelet`); the gate values are WNet §4.2.
SNAPSHOT_SETTINGS = dict(width=640, levels=4, groups=10, coarse_gate_init=0.88, detail_gate_init=0.12)


def small_mixer(width=6, levels=3, groups=2, seed=0):
    torch.manual_seed(seed)
    mixer = WaveletDyn(width, levels, groups, coarse_gate_init=0.88, detail_gate_init=0.12).double()
    with torch.no_grad():
        mixer.gate.bias.normal_()
    return mixer


def bands_of(v: torch.Tensor, layout: BatchLayout, levels: int) -> list[torch.Tensor]:
    """`undecimated_bands` of `v: [B, T, d]`, each band back in `[B, T, d]`."""
    columns = v.reshape(-1, v.shape[-1]).t()
    return [band.t().reshape(v.shape) for band in undecimated_bands(columns, layout, levels)]


def smoothed_by_extension(document: np.ndarray, dilation: int) -> np.ndarray:
    """One level on one document `[n, d]`: numpy's symmetric padding, then the taps as Rust's `tap_sources` places
    them, tap `k` reading `t + right - k * dilation` (`docs/references/wavelet.md`, choices 1 and 2)."""
    left, right = level_reach(dilation)
    extended = np.pad(document, ((left, right), (0, 0)), mode="symmetric")
    length = document.shape[0]
    # Position `p` of the document sits at `p + left` of `extended`.
    reads = [left + right - k * dilation for k in range(len(SMOOTHING_FILTER))]
    return sum(tap * extended[read : read + length] for tap, read in zip(SMOOTHING_FILTER, reads))


def test_bands_equal_symmetric_extension_and_convolution_inside_each_document():
    # Lengths 1 and 2 and 7 are shorter than every reach; 40 is longer than the first two levels' reach.
    documents = [[1, 2, 7], [40], [3, 20]]
    layout = BatchLayout.packed(documents, tokens=45)
    levels = 4
    torch.manual_seed(1)
    v = torch.randn(3, 45, 2, dtype=torch.float64)
    bands = bands_of(v, layout, levels)

    for row, lengths in enumerate(documents):
        first = 0
        for length in lengths:
            approximation = v[row, first : first + length].numpy()
            expected_details = []
            for level in range(levels):
                smoothed = smoothed_by_extension(approximation, 1 << level)
                expected_details.append(approximation - smoothed)
                approximation = smoothed
            expected = [approximation, *reversed(expected_details)]
            for band, values in zip(expected, bands):
                np.testing.assert_allclose(values[row, first : first + length].numpy(), band, rtol=0, atol=1e-13)
            first += length


def test_a_constant_document_has_only_the_coarse_band_and_the_bands_add_up_to_the_input():
    layout = BatchLayout.packed([[5, 30], [12]], tokens=36)
    v = torch.randn(2, 36, 3, dtype=torch.float64)
    v[0, 5:35] = 2.5
    bands = bands_of(v, layout, 4)

    torch.testing.assert_close(bands[0][0, 5:35], torch.full((30, 3), 2.5, dtype=torch.float64), rtol=0, atol=1e-13)
    for detail in bands[1:]:
        torch.testing.assert_close(detail[0, 5:35], torch.zeros(30, 3, dtype=torch.float64), rtol=0, atol=1e-13)
    torch.testing.assert_close(sum(bands), v, rtol=0, atol=1e-13)


def test_coarse_band_of_an_impulse_spans_the_four_level_support():
    # 1 + 19 * (1 + 2 + 4 + 8) = 286 positions (docs/references/wavelet.md, receptive field).
    layout = BatchLayout.packed([[700]], tokens=700)
    v = torch.zeros(1, 700, 1, dtype=torch.float64)
    v[0, 350] = 1.0
    coarse = bands_of(v, layout, 4)[0][0, :, 0]
    reached = (coarse != 0).nonzero().squeeze(1)
    assert reached.max().item() - reached.min().item() + 1 == 286


def test_gradients_with_two_documents_in_one_row_and_padding():
    mixer = small_mixer()
    layout = BatchLayout.packed([[3, 5], [7]], tokens=10)
    names = [name for name, _ in mixer.named_parameters()]
    u = torch.randn(2, 10, 6, dtype=torch.float64)

    def mixed(u, *parameters):
        return functional_call(mixer, dict(zip(names, parameters)), (u, layout))

    assert_gradients(mixed, u, *mixer.parameters())


def test_packed_documents_equal_separate_rows_and_padding_never_reaches_real_positions():
    mixer = small_mixer(width=8, levels=4, groups=4)
    lengths = [9, 1, 30]
    packed = BatchLayout.packed([lengths], tokens=45)
    separate = BatchLayout.one_document_per_row(lengths, tokens=32)
    torch.manual_seed(2)
    u = torch.randn(1, 45, 8, dtype=torch.float64)
    u[0, 40:] = float("nan")
    out = mixer(u, packed)

    rows = torch.zeros(3, 32, 8, dtype=torch.float64)
    first = 0
    for row, length in enumerate(lengths):
        rows[row, :length] = u[0, first : first + length]
        rows[row, length:] = torch.randn(32 - length, 8, dtype=torch.float64) * 1e3
        first += length
    alone = mixer(rows, separate)

    first = 0
    for row, length in enumerate(lengths):
        torch.testing.assert_close(out[0, first : first + length], alone[row, :length], rtol=0, atol=1e-13)
        first += length
    assert torch.equal(out[0, 40:], torch.zeros(5, 8, dtype=torch.float64))
    assert torch.equal(alone[0, 9:], torch.zeros(23, 8, dtype=torch.float64))


def test_gate_bias_starts_at_the_paper_gate_values_band_major():
    mixer = WaveletDyn(4, 2, 2, coarse_gate_init=0.88, detail_gate_init=0.12)
    gates = torch.sigmoid(mixer.gate.bias.detach().double()).view(3, 2)
    torch.testing.assert_close(gates, torch.tensor([[0.88] * 2, [0.12] * 2, [0.12] * 2], dtype=torch.float64))


def encoder_cases():
    directory = reference_dir() / "cases" / "encoder"
    return sorted(path.stem for path in directory.glob("*.safetensors")) if directory.is_dir() else []


@pytest.fixture(scope="module")
def snapshot_mixers():
    stage_tensors = weights("encoder.backbone.stages.")
    stages = sorted({int(m.group(1)) for name in stage_tensors if (m := re.match(r"(\d+)\.operator\.Wavelet\.", name))})
    mixers = {}
    for stage in stages:
        prefix = f"{stage}.operator.Wavelet."
        mixer = WaveletDyn(**SNAPSHOT_SETTINGS)
        mixer.load_rust({name[len(prefix):]: tensor for name, tensor in stage_tensors.items() if name.startswith(prefix)})
        mixers[stage] = mixer.double()
    assert len(mixers) == 3
    return mixers


@pytest.mark.reference
@pytest.mark.parametrize("name", encoder_cases() or [pytest.param(None, marks=pytest.mark.skip("no recorded encoder cases"))])
def test_snapshot_wavelet_stages_reproduce_the_rust_operator_output(name, snapshot_mixers):
    recorded, settings = case("encoder", name)
    layout = BatchLayout.packed(settings["documents_per_row"], settings["tokens"])
    for stage, mixer in snapshot_mixers.items():
        read = recorded.get(f"stage{stage}.read.f64", recorded[f"stage{stage}.read"]).double()
        with torch.no_grad():
            out = mixer(read, layout)
        assert_matches(out, recorded, f"stage{stage}.operator_out")
