//! H157: marginalize the start law over the span band and two outside scores.
//! Start NONE participates in the wide mass. The caller adds zero bias at end NONE.

use burn::backend::{
    Backend, TensorMetadata,
    autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    backend_extension,
    fusion::custom::TensorSpec,
    ops::FloatTensorOps,
    tensor::FloatTensor,
    wgpu::{CubeBackend, CubeTensor},
};
use burn::cubecl::frontend::Tensor as View;
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Shape, Tensor};
use burn::tensor::DType;

use crate::cube_address::circuit_address_type;

fn forward_meta(
    _start: &TensorSpec,
    _band: &TensorSpec,
    _outside: &TensorSpec,
    legal: &TensorSpec,
) -> TensorSpec {
    legal.clone()
}

fn saved_meta(
    start: &TensorSpec,
    band: &TensorSpec,
    outside: &TensorSpec,
    legal: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    let masses = TensorSpec::new(
        Shape::new([legal.shape[0], legal.shape[1], legal.shape[2], 2]),
        legal.dtype,
    );
    (forward_meta(start, band, outside, legal), masses)
}

fn backward_meta(
    start: &TensorSpec,
    band: &TensorSpec,
    outside: &TensorSpec,
    _legal: &TensorSpec,
    _output: &TensorSpec,
    _outside_mass: &TensorSpec,
    _gradient: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (start.clone(), band.clone(), outside.clone())
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait SpanBandOps: Backend {
    #[fusion(meta = forward_meta)]
    fn span_band_forward(
        start: FloatTensor<Self>,
        band: FloatTensor<Self>,
        outside: FloatTensor<Self>,
        legal: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = saved_meta)]
    fn span_band_saved(
        start: FloatTensor<Self>,
        band: FloatTensor<Self>,
        outside: FloatTensor<Self>,
        legal: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = backward_meta)]
    fn span_band_backward(
        start: FloatTensor<Self>,
        band: FloatTensor<Self>,
        outside: FloatTensor<Self>,
        legal: FloatTensor<Self>,
        output: FloatTensor<Self>,
        outside_mass: FloatTensor<Self>,
        gradient: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

/// Log marginal over the normalized start law `[B,Q,T+1]` and scores `[B,T,W]`.
/// `oob = [before, wide]` scores an end before its start separately from a wide span or
/// a NONE start. Missing starts (all −∞) read the wide score. Illegal ends get zero bias.
pub(crate) fn banded_span_bias(
    start_log_probabilities: Tensor<3>,
    band: Tensor<3>,
    oob: Tensor<1>,
    legal_ends: Tensor<3, Bool>,
) -> Tensor<3> {
    let [batch, slots, tokens] = legal_ends.dims();
    let [band_batch, band_tokens, width] = band.dims();
    assert_eq!(start_log_probabilities.dims(), [batch, slots, tokens + 1]);
    assert_eq!((band_batch, band_tokens), (batch, tokens));
    assert_eq!(oob.dims(), [2]);
    if batch == 0 || slots == 0 || tokens == 0 || width == 0 {
        return Tensor::zeros([batch, slots, tokens], &start_log_probabilities.device());
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as SpanBandOps>::span_band_forward(
        start_log_probabilities.into_dispatch(),
        band.into_dispatch(),
        oob.into_dispatch(),
        legal_ends.float().into_dispatch(),
    ))
}

// Tokens scanned per lane. Chunk carries expose enough independent work when few slots are live.
const SCAN_TOKENS: usize = 32;

#[cube]
fn index3(tensor: &View<f32>, row: usize, slot: usize, token: usize) -> usize {
    row * tensor.stride(0) + slot * tensor.stride(1) + token * tensor.stride(2)
}

#[cube]
fn index4(tensor: &View<f32>, row: usize, slot: usize, token: usize, column: usize) -> usize {
    index3(tensor, row, slot, token) + column * tensor.stride(3)
}

#[cube]
fn log_add(a: f32, b: f32) -> f32 {
    if a == f32::cast_from(f32::NEG_INFINITY) {
        b
    } else if b == f32::cast_from(f32::NEG_INFINITY) {
        a
    } else {
        let hi = f32::max(a, b);
        let lo = f32::min(a, b);
        hi + (lo - hi).exp().log1p()
    }
}

#[cube]
fn signed_mass(log_p: f32, positive: f32, negative: f32) -> f32 {
    if positive == negative {
        0.0f32
    } else if positive > negative {
        (log_p + positive + (-(negative - positive).exp_m1()).ln()).exp()
    } else {
        -(log_p + negative + (-(positive - negative).exp_m1()).ln()).exp()
    }
}

#[cube]
fn scan_value(
    start: &View<f32>,
    output: &View<f32>,
    outside: &View<f32>,
    legal: &View<f32>,
    gradient: &View<f32>,
    row: usize,
    slot: usize,
    token: usize,
    sign: usize,
    outside_index: usize,
    #[comptime] signed: bool,
) -> f32 {
    if comptime!(signed) {
        let mut term = f32::cast_from(f32::NEG_INFINITY);
        if legal[index3(legal, row, slot, token)] != 0.0f32 {
            let g = gradient[index3(gradient, row, slot, token)];
            if (sign == 0usize && g > 0.0f32) || (sign == 1usize && g < 0.0f32) {
                let value = output[index3(output, row, slot, token)];
                if value != f32::cast_from(f32::NEG_INFINITY) {
                    term = g.abs().ln() + (outside[outside_index * outside.stride(0)] - value);
                }
            }
        }
        term
    } else {
        start[index3(start, row, slot, token)]
    }
}

// Each lane scans one chunk in both directions. A forward scan reads log p, an
// adjoint scan reads the two signs of g in log space.
#[cube(launch, address_type = "dynamic")]
fn scan_chunks(
    start: &View<f32>,
    output: &View<f32>,
    outside: &View<f32>,
    legal: &View<f32>,
    gradient: &View<f32>,
    local: &mut View<f32>,
    #[comptime] signed: bool,
    #[comptime] chunk_tokens: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, slots, tokens) = (local.shape(0), local.shape(1), local.shape(2));
    let signs = local.shape(3) / 2usize;
    let chunks = (tokens - 1usize) / chunk_tokens + 1usize;
    if idx >= rows * slots * chunks * signs {
        terminate!();
    }
    let sign = idx % signs;
    let chunk = idx / signs % chunks;
    let slot = idx / (signs * chunks) % slots;
    let row = idx / (signs * chunks * slots);
    let first = chunk * chunk_tokens;
    let length = usize::min(tokens - first, chunk_tokens);
    let mut prefix = f32::cast_from(f32::NEG_INFINITY);
    let mut suffix = f32::cast_from(f32::NEG_INFINITY);
    for offset in 0..length {
        let left = first + offset;
        let right = first + length - 1usize - offset;
        prefix = log_add(
            prefix,
            scan_value(
                start, output, outside, legal, gradient, row, slot, left, sign, 0usize, signed,
            ),
        );
        suffix = log_add(
            suffix,
            scan_value(
                start, output, outside, legal, gradient, row, slot, right, sign, 1usize, signed,
            ),
        );
        let dst_left = row * local.stride(0) + slot * local.stride(1) + left * local.stride(2) + (2usize * sign) * local.stride(3);
        let dst_right = row * local.stride(0) + slot * local.stride(1) + right * local.stride(2) + (2usize * sign + 1usize) * local.stride(3);
        local[dst_left] = prefix;
        local[dst_right] = suffix;
    }
}

#[cube(launch, address_type = "dynamic")]
fn scan_chunk_carries(local: &View<f32>, carry: &mut View<f32>, #[comptime] chunk_tokens: usize) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, slots, chunks, channels) = (
        carry.shape(0),
        carry.shape(1),
        carry.shape(2),
        carry.shape(3),
    );
    let signs = channels / 2usize;
    if idx >= rows * slots * signs {
        terminate!();
    }
    let sign = idx % signs;
    let slot = idx / signs % slots;
    let row = idx / (signs * slots);
    let tokens = local.shape(2);
    let mut prefix = f32::cast_from(f32::NEG_INFINITY);
    let mut suffix = f32::cast_from(f32::NEG_INFINITY);
    let a = 2usize * sign;
    let b = a + 1usize;
    for chunk in 0..chunks {
        let right = chunks - 1usize - chunk;
        let dst_a = row * carry.stride(0) + slot * carry.stride(1) + chunk * carry.stride(2) + a * carry.stride(3);
        let dst_b = row * carry.stride(0) + slot * carry.stride(1) + right * carry.stride(2) + b * carry.stride(3);
        carry[dst_a] = prefix;
        carry[dst_b] = suffix;
        let start = chunk * chunk_tokens;
        let last = start + usize::min(tokens - start, chunk_tokens) - 1usize;
        prefix = log_add(prefix, local[index4(local, row, slot, last, a)]);
        suffix = log_add(
            suffix,
            local[index4(local, row, slot, right * chunk_tokens, b)],
        );
    }
}

#[cube]
fn scan_at(
    local: &View<f32>,
    carry: &View<f32>,
    row: usize,
    slot: usize,
    token: usize,
    column: usize,
    #[comptime] chunk_tokens: usize,
) -> f32 {
    log_add(
        local[index4(local, row, slot, token, column)],
        carry[index4(carry, row, slot, token / chunk_tokens, column)],
    )
}

#[cube(launch, address_type = "dynamic")]
fn forward_kernel(
    start: &View<f32>,
    band: &View<f32>,
    outside: &View<f32>,
    legal: &View<f32>,
    local: &View<f32>,
    carry: &View<f32>,
    output: &mut View<f32>,
    outside_mass: ComptimeOption<&mut View<f32>>,
    #[comptime] chunk_tokens: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, slots, tokens) = (output.shape(0), output.shape(1), output.shape(2));
    if idx >= rows * slots * tokens {
        terminate!();
    }
    let end = idx % tokens;
    let slot = idx / tokens % slots;
    let row = idx / (slots * tokens);
    let width = band.shape(2);
    let mut before_mass = f32::cast_from(f32::NEG_INFINITY);
    let mut wide_mass = f32::cast_from(f32::NEG_INFINITY);
    let mut result = 0.0f32;
    if legal[index3(legal, row, slot, end)] != 0.0f32 {
        let none = start[index3(start, row, slot, tokens)];
        let mut wide_tokens = f32::cast_from(f32::NEG_INFINITY);
        if end + 1usize < tokens {
            before_mass = scan_at(local, carry, row, slot, end + 1usize, 1usize, chunk_tokens);
        }
        if end >= width {
            wide_tokens = scan_at(local, carry, row, slot, end - width, 0usize, chunk_tokens);
        }
        wide_mass = log_add(none, wide_tokens);
        let no_start = before_mass == f32::cast_from(f32::NEG_INFINITY)
            && wide_mass == f32::cast_from(f32::NEG_INFINITY)
            && scan_at(
                local,
                carry,
                row,
                slot,
                tokens - 1usize,
                0usize,
                chunk_tokens,
            ) == f32::cast_from(f32::NEG_INFINITY);
        if no_start {
            // A revealed inactive start has no legal alias.
            wide_mass = 0.0f32;
        }

        let before_score = outside[0usize];
        let wide_score = outside[outside.stride(0)];
        let outside_term = if no_start {
            wide_score
        } else if before_score == wide_score {
            // Identical scores retain the summation order of the tied checkpoint.
            log_add(log_add(none, before_mass), wide_tokens) + wide_score
        } else {
            log_add(before_mass + before_score, wide_mass + wide_score)
        };
        let count = usize::min(end + 1usize, width);
        let mut maximum = outside_term;
        for offset in 0..count {
            let token = end - offset;
            let p = start[index3(start, row, slot, token)];
            if p != f32::cast_from(f32::NEG_INFINITY) {
                maximum = f32::max(maximum, p + band[index3(band, row, token, offset)]);
            }
        }
        result = maximum;
        if maximum != f32::cast_from(f32::NEG_INFINITY) {
            let mut scaled = (outside_term - maximum).exp();
            for offset in 0..count {
                let token = end - offset;
                let p = start[index3(start, row, slot, token)];
                if p != f32::cast_from(f32::NEG_INFINITY) {
                    scaled += (p + band[index3(band, row, token, offset)] - maximum).exp();
                }
            }
            result = maximum + scaled.ln();
        }
    }
    let dst_out = row * output.stride(0) + slot * output.stride(1) + end * output.stride(2);
    output[dst_out] = result;
    #[comptime]
    if let ComptimeOption::Some(outside_mass) = outside_mass {
        let dst_mass = row * outside_mass.stride(0) + slot * outside_mass.stride(1) + end * outside_mass.stride(2);
        let dst_wide = dst_mass + outside_mass.stride(3);
        outside_mass[dst_mass] = before_mass;
        outside_mass[dst_wide] = wide_mass;
    }
}

#[cube(launch, address_type = "dynamic")]
fn backward_start_kernel(
    start: &View<f32>,
    band: &View<f32>,
    legal: &View<f32>,
    output: &View<f32>,
    gradient: &View<f32>,
    local: &View<f32>,
    carry: &View<f32>,
    start_gradient: &mut View<f32>,
    #[comptime] chunk_tokens: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, slots, starts) = (start.shape(0), start.shape(1), start.shape(2));
    if idx >= rows * slots * starts {
        terminate!();
    }
    let token = idx % starts;
    let slot = idx / starts % slots;
    let row = idx / (starts * slots);
    let tokens = starts - 1usize;
    let width = band.shape(2);
    let log_p = start[index3(start, row, slot, token)];
    let mut value = 0.0f32;
    if log_p != f32::cast_from(f32::NEG_INFINITY) {
        let mut positive = f32::cast_from(f32::NEG_INFINITY);
        let mut negative = f32::cast_from(f32::NEG_INFINITY);
        if token == tokens {
            positive = scan_at(local, carry, row, slot, 0usize, 1usize, chunk_tokens);
            negative = scan_at(local, carry, row, slot, 0usize, 3usize, chunk_tokens);
        } else if token > 0usize {
            positive = scan_at(
                local,
                carry,
                row,
                slot,
                token - 1usize,
                0usize,
                chunk_tokens,
            );
            negative = scan_at(
                local,
                carry,
                row,
                slot,
                token - 1usize,
                2usize,
                chunk_tokens,
            );
        }
        if token < tokens && width < tokens - token {
            positive = log_add(
                positive,
                scan_at(local, carry, row, slot, token + width, 1usize, chunk_tokens),
            );
            negative = log_add(
                negative,
                scan_at(local, carry, row, slot, token + width, 3usize, chunk_tokens),
            );
        }
        // Add log p before exponentiating either sign. NONE reads the full wide-score scan.
        value = signed_mass(log_p, positive, negative);
        let count = usize::min(tokens - token, width);
        for offset in 0..count {
            let end = token + offset;
            if legal[index3(legal, row, slot, end)] != 0.0f32 {
                let g = gradient[index3(gradient, row, slot, end)];
                let z = output[index3(output, row, slot, end)];
                if g != 0.0f32 && z != f32::cast_from(f32::NEG_INFINITY) {
                    value += g * (log_p + band[index3(band, row, token, offset)] - z).exp();
                }
            }
        }
    }
    let dst_start = row * start_gradient.stride(0) + slot * start_gradient.stride(1) + token * start_gradient.stride(2);
    start_gradient[dst_start] = value;
}

#[cube(launch, address_type = "dynamic")]
fn backward_band_kernel(
    start: &View<f32>,
    band: &View<f32>,
    legal: &View<f32>,
    output: &View<f32>,
    gradient: &View<f32>,
    band_gradient: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, tokens, width) = (band.shape(0), band.shape(1), band.shape(2));
    if idx >= rows * tokens * width {
        terminate!();
    }
    let offset = idx % width;
    let token = idx / width % tokens;
    let row = idx / (width * tokens);
    let mut value = 0.0f32;
    if offset < tokens - token {
        let end = token + offset;
        let slots = start.shape(1);
        for slot in 0..slots {
            if legal[index3(legal, row, slot, end)] != 0.0f32 {
                let p = start[index3(start, row, slot, token)];
                let g = gradient[index3(gradient, row, slot, end)];
                let z = output[index3(output, row, slot, end)];
                if p != f32::cast_from(f32::NEG_INFINITY)
                    && g != 0.0f32
                    && z != f32::cast_from(f32::NEG_INFINITY)
                {
                    value += g * (p + band[index3(band, row, token, offset)] - z).exp();
                }
            }
        }
    }
    let dst_band = row * band_gradient.stride(0) + token * band_gradient.stride(1) + offset * band_gradient.stride(2);
    band_gradient[dst_band] = value;
}

#[cube(launch, address_type = "dynamic")]
fn backward_outside_kernel(
    outside: &View<f32>,
    outside_mass: &View<f32>,
    output: &View<f32>,
    gradient: &View<f32>,
    outside_gradient: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, slots, tokens) = (output.shape(0), output.shape(1), output.shape(2));
    if idx >= rows * slots * tokens * 2usize {
        terminate!();
    }
    let channel = idx % 2usize;
    let end = idx / 2usize % tokens;
    let slot = idx / (2usize * tokens) % slots;
    let row = idx / (2usize * slots * tokens);
    let mass = outside_mass[index4(outside_mass, row, slot, end, channel)];
    let mut value = 0.0f32;
    if mass != f32::cast_from(f32::NEG_INFINITY) {
        let g = gradient[index3(gradient, row, slot, end)];
        let z = output[index3(output, row, slot, end)];
        if g != 0.0f32 && z != f32::cast_from(f32::NEG_INFINITY) {
            value = g * (mass + outside[channel * outside.stride(0)] - z).exp();
        }
    }
    let dst_outside = row * outside_gradient.stride(0) + slot * outside_gradient.stride(1) + end * outside_gradient.stride(2) + channel * outside_gradient.stride(3);
    outside_gradient[dst_outside] = value;
}

fn grid(like: &CubeTensor, count: usize, lanes: usize) -> CubeCount {
    let (max_x, max_y, _) = like.client.properties().hardware.max_cube_count;
    let blocks = count.div_ceil(lanes);
    let y = blocks.div_ceil(max_x as usize);
    let x = blocks.div_ceil(y);
    assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}

fn scan_cube(
    start: &CubeTensor,
    output: &CubeTensor,
    outside: &CubeTensor,
    legal: &CubeTensor,
    gradient: &CubeTensor,
    signed: bool,
) -> (CubeTensor, CubeTensor) {
    let [rows, slots, tokens] = legal.shape().dims();
    let signs = if signed { 2 } else { 1 };
    let chunks = tokens.div_ceil(SCAN_TOKENS);
    let alloc =
        |shape| CubeBackend::float_empty(Shape::new(shape), &legal.device, DType::F32.into());
    let local = alloc([rows, slots, tokens, signs * 2]);
    let carry = alloc([rows, slots, chunks, signs * 2]);
    let scan_lanes = 64;
    let address = circuit_address_type([start, output, outside, legal, gradient, &local, &carry]);
    scan_chunks::launch(
        &legal.client,
        grid(legal, rows * slots * chunks * signs, scan_lanes),
        CubeDim::new_1d(scan_lanes as u32),
        address,
        start.clone().into_tensor_arg(),
        output.clone().into_tensor_arg(),
        outside.clone().into_tensor_arg(),
        legal.clone().into_tensor_arg(),
        gradient.clone().into_tensor_arg(),
        local.clone().into_tensor_arg(),
        signed,
        SCAN_TOKENS,
    );
    scan_chunk_carries::launch(
        &legal.client,
        grid(legal, rows * slots * signs, scan_lanes),
        CubeDim::new_1d(scan_lanes as u32),
        address,
        local.clone().into_tensor_arg(),
        carry.clone().into_tensor_arg(),
        SCAN_TOKENS,
    );
    (local, carry)
}

fn forward_cube(
    start: CubeTensor,
    band: CubeTensor,
    outside: CubeTensor,
    legal: CubeTensor,
    save: bool,
) -> (CubeTensor, Option<CubeTensor>) {
    let output = CubeBackend::float_empty(legal.shape(), &legal.device, DType::F32.into());
    let [rows, slots, tokens] = legal.shape().dims();
    let outside_mass = save.then(|| {
        CubeBackend::float_empty(
            Shape::new([rows, slots, tokens, 2]),
            &legal.device,
            DType::F32.into(),
        )
    });
    let (local, carry) = scan_cube(&start, &start, &outside, &legal, &start, false);
    let address = circuit_address_type([&start, &band, &outside, &legal, &local, &carry, &output])
        .max(
            outside_mass
                .as_ref()
                .map_or(AddressType::U32, |mass| circuit_address_type([mass])),
        );
    forward_kernel::launch(
        &legal.client,
        grid(&legal, legal.shape().num_elements(), 256),
        CubeDim::new_1d(256),
        address,
        start.into_tensor_arg(),
        band.into_tensor_arg(),
        outside.into_tensor_arg(),
        legal.clone().into_tensor_arg(),
        local.into_tensor_arg(),
        carry.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        outside_mass
            .as_ref()
            .map(|mass| mass.clone().into_tensor_arg())
            .into(),
        SCAN_TOKENS,
    );
    (output, outside_mass)
}

impl SpanBandOps for CubeBackend {
    fn span_band_forward(
        start: CubeTensor,
        band: CubeTensor,
        outside: CubeTensor,
        legal: CubeTensor,
    ) -> CubeTensor {
        forward_cube(start, band, outside, legal, false).0
    }

    fn span_band_saved(
        start: CubeTensor,
        band: CubeTensor,
        outside: CubeTensor,
        legal: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let (output, outside_mass) = forward_cube(start, band, outside, legal, true);
        (
            output,
            outside_mass.expect("tracked span band saves the outside log mass"),
        )
    }

    fn span_band_backward(
        start: CubeTensor,
        band: CubeTensor,
        outside: CubeTensor,
        legal: CubeTensor,
        output: CubeTensor,
        outside_mass: CubeTensor,
        gradient: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (local, carry) = scan_cube(&start, &output, &outside, &legal, &gradient, true);
        let alloc =
            |like: &CubeTensor| Self::float_empty(like.shape(), &like.device, DType::F32.into());
        let (start_gradient, band_gradient, outside_gradient) =
            (alloc(&start), alloc(&band), alloc(&outside_mass));
        let client = &legal.client;
        let launch_grid = |like: &CubeTensor| grid(like, like.shape().num_elements(), 256);
        let threads = CubeDim::new_1d(256);
        backward_start_kernel::launch(
            client,
            launch_grid(&start_gradient),
            threads,
            circuit_address_type([
                &start,
                &band,
                &legal,
                &output,
                &gradient,
                &local,
                &carry,
                &start_gradient,
            ]),
            start.clone().into_tensor_arg(),
            band.clone().into_tensor_arg(),
            legal.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            gradient.clone().into_tensor_arg(),
            local.into_tensor_arg(),
            carry.into_tensor_arg(),
            start_gradient.clone().into_tensor_arg(),
            SCAN_TOKENS,
        );
        backward_band_kernel::launch(
            client,
            launch_grid(&band_gradient),
            threads,
            circuit_address_type([&start, &band, &legal, &output, &gradient, &band_gradient]),
            start.into_tensor_arg(),
            band.into_tensor_arg(),
            legal.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            gradient.clone().into_tensor_arg(),
            band_gradient.clone().into_tensor_arg(),
        );
        backward_outside_kernel::launch(
            client,
            launch_grid(&outside_gradient),
            threads,
            circuit_address_type([
                &outside,
                &outside_mass,
                &output,
                &gradient,
                &outside_gradient,
            ]),
            outside.into_tensor_arg(),
            outside_mass.into_tensor_arg(),
            output.into_tensor_arg(),
            gradient.into_tensor_arg(),
            outside_gradient.clone().into_tensor_arg(),
        );
        let locations = outside_gradient.shape().num_elements() / 2;
        let outside_gradient = Self::float_reshape(outside_gradient, Shape::new([locations, 2]));
        let outside_gradient = Self::float_sum_dim(outside_gradient, 0);
        (start_gradient, band_gradient, Self::float_reshape(outside_gradient, Shape::new([2])))
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod ndarray_impl {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    use burn::tensor::TensorData;

    fn values(tensor: &NdArrayTensor) -> Vec<f32> {
        let NdArrayTensor::F32(array) = tensor else {
            panic!("span band expects FP32");
        };
        array.view().iter().copied().collect()
    }

    fn tensor(values: Vec<f32>, shape: impl Into<Shape>) -> NdArrayTensor {
        NdArray::float_from_data(TensorData::new(values, shape), &Default::default())
    }

    fn log_add(a: f32, b: f32) -> f32 {
        if a == f32::NEG_INFINITY {
            return b;
        }
        if b == f32::NEG_INFINITY {
            return a;
        }
        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
        hi + (lo - hi).exp().ln_1p()
    }

    fn signed_mass(log_p: f32, positive: f32, negative: f32) -> f32 {
        if positive == negative {
            return 0.0;
        }
        let (hi, lo, sign) = if positive > negative {
            (positive, negative, 1.0)
        } else {
            (negative, positive, -1.0)
        };
        sign * (log_p + hi + (-(lo - hi).exp_m1()).ln()).exp()
    }

    // Exclusive prefix [0, i) and inclusive suffix [i, tokens) at each boundary.
    fn scans(tokens: usize, value: impl Fn(usize, usize) -> f32) -> (Vec<f32>, Vec<f32>) {
        let mut prefix = vec![f32::NEG_INFINITY; tokens + 1];
        let mut suffix = vec![f32::NEG_INFINITY; tokens + 1];
        for i in 0..tokens {
            let from_right = tokens - 1 - i;
            prefix[i + 1] = log_add(prefix[i], value(i, 0));
            suffix[from_right] = log_add(suffix[from_right + 1], value(from_right, 1));
        }
        (prefix, suffix)
    }

    fn forward(
        start: NdArrayTensor,
        band: NdArrayTensor,
        outside: NdArrayTensor,
        legal: NdArrayTensor,
        save: bool,
    ) -> (NdArrayTensor, Option<NdArrayTensor>) {
        let [rows, slots, tokens] = legal.shape().dims();
        let width = band.shape()[2];
        let (start, band, outside, legal) = (
            values(&start),
            values(&band),
            values(&outside),
            values(&legal),
        );
        let mut output = vec![0.0; rows * slots * tokens];
        let mut outside_mass = save.then(|| vec![f32::NEG_INFINITY; output.len() * 2]);
        for query in 0..rows * slots {
            let row = query / slots;
            let start = &start[query * (tokens + 1)..][..tokens + 1];
            let end_base = query * tokens;
            let (prefix, suffix) = scans(tokens, |i, _| start[i]);
            for end in 0..tokens {
                if legal[end_base + end] == 0.0 {
                    continue;
                }
                let first = (end + 1).saturating_sub(width);
                let before_mass = suffix[end + 1];
                let mut wide_mass = log_add(start[tokens], prefix[first]);
                let no_start = before_mass == f32::NEG_INFINITY
                    && wide_mass == f32::NEG_INFINITY
                    && prefix[tokens] == f32::NEG_INFINITY;
                if no_start {
                    wide_mass = 0.0;
                }
                if let Some(outside_mass) = &mut outside_mass {
                    let at = (end_base + end) * 2;
                    outside_mass[at..at + 2].copy_from_slice(&[before_mass, wide_mass]);
                }
                let term = |token: usize| {
                    start[token] + band[(row * tokens + token) * width + end - token]
                };
                let score = if no_start {
                    outside[1]
                } else if outside[0] == outside[1] {
                    log_add(log_add(start[tokens], before_mass), prefix[first]) + outside[1]
                } else {
                    log_add(before_mass + outside[0], wide_mass + outside[1])
                };
                let maximum = (first..=end)
                    .rev()
                    .filter(|&token| start[token] != f32::NEG_INFINITY)
                    .map(term)
                    .fold(score, f32::max);
                let result = if maximum == f32::NEG_INFINITY {
                    maximum
                } else {
                    let scaled = (first..=end)
                        .rev()
                        .filter(|&token| start[token] != f32::NEG_INFINITY)
                        .map(|token| (term(token) - maximum).exp())
                        .fold((score - maximum).exp(), |sum, term| sum + term);
                    maximum + scaled.ln()
                };
                output[end_base + end] = result;
            }
        }
        let shape = [rows, slots, tokens];
        (
            tensor(output, shape),
            outside_mass.map(|values| tensor(values, [rows, slots, tokens, 2])),
        )
    }

    impl SpanBandOps for NdArray {
        fn span_band_forward(
            start: NdArrayTensor,
            band: NdArrayTensor,
            outside: NdArrayTensor,
            legal: NdArrayTensor,
        ) -> NdArrayTensor {
            forward(start, band, outside, legal, false).0
        }

        fn span_band_saved(
            start: NdArrayTensor,
            band: NdArrayTensor,
            outside: NdArrayTensor,
            legal: NdArrayTensor,
        ) -> (NdArrayTensor, NdArrayTensor) {
            let (output, outside_mass) = forward(start, band, outside, legal, true);
            (
                output,
                outside_mass.expect("tracked span band saves the outside log mass"),
            )
        }

        fn span_band_backward(
            start: NdArrayTensor,
            band: NdArrayTensor,
            outside: NdArrayTensor,
            legal: NdArrayTensor,
            output: NdArrayTensor,
            outside_mass: NdArrayTensor,
            gradient: NdArrayTensor,
        ) -> (NdArrayTensor, NdArrayTensor, NdArrayTensor) {
            let [rows, slots, tokens] = legal.shape().dims();
            let width = band.shape()[2];
            let (start, band, outside, legal) = (
                values(&start),
                values(&band),
                values(&outside),
                values(&legal),
            );
            let (output, outside_mass, gradient) =
                (values(&output), values(&outside_mass), values(&gradient));
            let mut start_gradient = vec![0.0; start.len()];
            let mut band_gradient = vec![0.0; band.len()];
            let mut outside_gradient = vec![0.0; 2];
            for query in 0..rows * slots {
                let row = query / slots;
                let start_base = query * (tokens + 1);
                let end_base = query * tokens;
                let active_end = |i| legal[i] != 0.0 && output[i] != f32::NEG_INFINITY;
                let scan = |sign: f32| {
                    scans(tokens, |end, outside_index| {
                        let i = end_base + end;
                        if active_end(i) && gradient[i] * sign > 0.0 {
                            gradient[i].abs().ln() + (outside[outside_index] - output[i])
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                };
                let (positive_before, positive_wide) = scan(1.0);
                let (negative_before, negative_wide) = scan(-1.0);
                for token in 0..=tokens {
                    let p = start[start_base + token];
                    if p == f32::NEG_INFINITY {
                        continue;
                    }
                    let from = (token + width).min(tokens);
                    let (positive, negative) = if token == tokens {
                        (positive_wide[0], negative_wide[0])
                    } else {
                        (
                            log_add(positive_before[token], positive_wide[from]),
                            log_add(negative_before[token], negative_wide[from]),
                        )
                    };
                    let mut adjoint = signed_mass(p, positive, negative);
                    for end in token..from {
                        let i = end_base + end;
                        if !active_end(i) || gradient[i] == 0.0 {
                            continue;
                        }
                        let cell = (row * tokens + token) * width + end - token;
                        let contribution = gradient[i] * (p + band[cell] - output[i]).exp();
                        adjoint += contribution;
                        band_gradient[cell] += contribution;
                    }
                    start_gradient[start_base + token] = adjoint;
                }
                for end in 0..tokens {
                    let i = end_base + end;
                    if active_end(i) && gradient[i] != 0.0 {
                        for outside_index in 0..2 {
                            let mass = outside_mass[i * 2 + outside_index];
                            if mass != f32::NEG_INFINITY {
                                outside_gradient[outside_index] += gradient[i]
                                    * (mass + outside[outside_index] - output[i]).exp();
                            }
                        }
                    }
                }
            }
            (
                tensor(start_gradient, [rows, slots, tokens + 1]),
                tensor(band_gradient, [rows, tokens, width]),
                tensor(outside_gradient, [2]),
            )
        }
    }
}

#[derive(Debug)]
struct SpanBandBackward;

impl<B: Backend + SpanBandOps> Backward<B, 3> for SpanBandBackward {
    type State = (
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (start, band, outside, legal, output, outside_mass) = ops.state;
        let upstream = grads.consume::<B>(&ops.node);
        let (ds, db, doob) =
            B::span_band_backward(start, band, outside, legal, output, outside_mass, upstream);
        for (parent, gradient) in ops.parents.into_iter().zip([ds, db, doob]) {
            if let Some(parent) = parent {
                grads.register::<B>(parent.id, gradient);
            }
        }
    }
}

impl<B: Backend + SpanBandOps, C: CheckpointStrategy> SpanBandOps for Autodiff<B, C> {
    fn span_band_forward(
        start: FloatTensor<Self>,
        band: FloatTensor<Self>,
        outside: FloatTensor<Self>,
        legal: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let parents = [start.node(), band.node(), outside.node()];
        let (start, band, outside, legal) = (
            start.into_primitive(),
            band.into_primitive(),
            outside.into_primitive(),
            legal.into_primitive(),
        );
        match SpanBandBackward
            .prepare::<C>(parents)
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let (output, outside_mass) =
                    B::span_band_saved(start.clone(), band.clone(), outside.clone(), legal.clone());
                prep.finish(
                    (start, band, outside, legal, output.clone(), outside_mass),
                    output,
                )
            }
            OpsKind::UnTracked(prep) => {
                prep.finish(B::span_band_forward(start, band, outside, legal))
            }
        }
    }

    fn span_band_saved(
        _start: FloatTensor<Self>,
        _band: FloatTensor<Self>,
        _outside: FloatTensor<Self>,
        _legal: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        unreachable!("saved span-band values come from the plain backend")
    }

    fn span_band_backward(
        _start: FloatTensor<Self>,
        _band: FloatTensor<Self>,
        _outside: FloatTensor<Self>,
        _legal: FloatTensor<Self>,
        _output: FloatTensor<Self>,
        _outside_mass: FloatTensor<Self>,
        _gradient: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        unreachable!("second-order span-band derivatives are not used")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use burn::tensor::{TensorData, activation::log_softmax};

    struct SpanCase {
        shape: [usize; 3],
        width: usize,
        logits: Vec<f32>,
        fixed: Vec<bool>,
        observed: Vec<f32>,
        legal: Vec<bool>,
        band: Vec<f32>,
        oob: [f32; 2],
        upstream: Vec<f32>,
    }

    fn span_case() -> SpanCase {
        let (rows, slots, tokens, width) = (2, 4, 37, 5);
        let mut logits = vec![f32::NEG_INFINITY; rows * slots * (tokens + 1)];
        let mut observed = logits.clone();
        let mut legal = vec![false; rows * slots * tokens];
        let set_logits = |logits: &mut [f32], owner: usize, points: &[(usize, f32)]| {
            for &(token, logit) in points {
                logits[owner * (tokens + 1) + token] = logit;
            }
        };
        let fixed = vec![false, true, true, true, false, false, false, true];
        for (owner, range) in [0..18, 19..36, 0..18, 19..36, 0..36, 26..36, 0..0, 29..36]
            .into_iter()
            .enumerate()
        {
            legal[owner * tokens..][..tokens][range].fill(true);
        }
        set_logits(
            &mut logits,
            0,
            &[(0, -0.5), (2, 0.3), (8, 0.9), (16, -1.7), (tokens, -0.2)],
        );
        set_logits(
            &mut observed,
            1,
            &[(20, (2.0f32 / 3.0).ln()), (21, (1.0f32 / 3.0).ln())],
        );
        set_logits(&mut observed, 2, &[(tokens, 0.0)]);
        // Owner 3 is a revealed inactive start. Its alias list is empty.
        set_logits(
            &mut logits,
            4,
            &[(0, -105.0), (32, 0.0), (35, -106.0), (tokens, -110.0)],
        );
        set_logits(
            &mut logits,
            5,
            &[(30, 0.0), (31, -4.0), (34, -139.0), (tokens, -114.0)],
        );
        set_logits(&mut logits, 6, &[(0, 1.0), (tokens, 0.0)]);
        set_logits(&mut observed, 7, &[(31, 0.0)]);
        for (owner, &is_fixed) in fixed.iter().enumerate() {
            if is_fixed {
                set_logits(&mut logits, owner, &[(0, 0.4), (tokens, -0.2)]);
            }
        }
        let mut band = vec![f32::NAN; rows * tokens * width];
        for row in 0..rows {
            for start in 0..tokens {
                for offset in 0..width {
                    let end = start + offset;
                    let usable = end < tokens
                        && (0..slots).any(|slot| {
                            let query = row * slots + slot;
                            let start_at = query * (tokens + 1) + start;
                            let log = if fixed[query] {
                                observed[start_at]
                            } else {
                                logits[start_at]
                            };
                            legal[query * tokens + end] && log != f32::NEG_INFINITY
                        });
                    if usable {
                        band[(row * tokens + start) * width + offset] =
                            ((row * tokens + start * 3 + offset * 7) % 17) as f32 * 0.19 - 1.7;
                    }
                }
            }
        }
        band[(tokens + 34) * width] = 141.0;
        band[(tokens + 31) * width] = -132.0;
        let upstream = (0..rows * slots * tokens)
            .map(|i| ((i * 13 + 19) % 23) as f32 * 0.13 - 1.25)
            .collect();
        SpanCase {
            shape: [rows, slots, tokens],
            width,
            logits,
            fixed,
            observed,
            legal,
            band,
            oob: [108.0; 2],
            upstream,
        }
    }

    struct Expected {
        output: Vec<f64>,
        log_mass: Vec<f64>,
        logits: Vec<f64>,
        band: Vec<f64>,
        outside: [f64; 2],
    }

    fn oracle(case: &SpanCase, log_p: &[f64]) -> Expected {
        let [rows, slots, tokens] = case.shape;
        let width = case.width;
        let mut expected = Expected {
            output: vec![0.0; rows * slots * tokens],
            log_mass: vec![0.0; log_p.len()],
            logits: vec![0.0; log_p.len()],
            band: vec![0.0; case.band.len()],
            outside: [0.0; 2],
        };
        for query in 0..rows * slots {
            let start_base = query * (tokens + 1);
            let mut cotangent = 0.0;
            for end in 0..tokens {
                let at = query * tokens + end;
                if !case.legal[at] {
                    continue;
                }
                let g = f64::from(case.upstream[at]);
                cotangent += g;
                let pairs = (0..=tokens)
                    .filter(|&token| log_p[start_base + token].is_finite())
                    .map(|token| {
                        let cell = (token <= end && end - token < width)
                            .then(|| ((query / slots) * tokens + token) * width + end - token);
                        let outside = if token < tokens && token > end { 0 } else { 1 };
                        let score = cell.map_or(f64::from(case.oob[outside]), |at| f64::from(case.band[at]));
                        (token, cell, outside, log_p[start_base + token] + score)
                    })
                    .collect::<Vec<_>>();
                if pairs.is_empty() {
                    expected.output[at] = f64::from(case.oob[1]);
                    expected.outside[1] += g;
                    continue;
                }
                let max = pairs
                    .iter()
                    .map(|(_, _, _, score)| *score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let total = pairs
                    .iter()
                    .map(|(_, _, _, score)| (score - max).exp())
                    .sum::<f64>();
                expected.output[at] = max + total.ln();
                for (token, cell, outside, score) in pairs {
                    let derivative = g * (score - max).exp() / total;
                    expected.log_mass[start_base + token] += derivative;
                    if let Some(cell) = cell {
                        expected.band[cell] += derivative;
                    } else {
                        expected.outside[outside] += derivative;
                    }
                }
            }
            if !case.fixed[query] {
                for token in 0..=tokens {
                    let at = start_base + token;
                    expected.logits[at] = expected.log_mass[at] - log_p[at].exp() * cotangent;
                }
            }
        }
        expected
    }

    fn read<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.inner().into_data().try_into_vec::<f32>().unwrap()
    }

    fn close(name: &str, actual: &[f32], expected: &[f64]) {
        close_with_floor(name, actual, expected, |_| 0.0);
    }

    fn close_with_floor(
        name: &str,
        actual: &[f32],
        expected: &[f64],
        floor: impl Fn(usize) -> f64,
    ) {
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let error = (f64::from(a) - e).abs();
            let tolerance =
                64.0 * f64::from(f32::EPSILON) * (1.0 + e.abs()) + 16.0 * f64::from(f32::EPSILON) * floor(i);
            assert!(
                a.is_finite() && error <= tolerance,
                "{name}[{i}]: {a} versus {e}, tolerance {tolerance}"
            );
        }
    }

    #[test]
    fn h157_span_band_log_tail_forward_and_signed_vjp_match_f64_ndarray() {
        check_span_case(span_case());
    }

    #[test]
    fn h157_split_oob_forward_and_signed_vjp_match_f64_ndarray() {
        let mut case = span_case();
        case.oob = [108.0, 92.0];
        check_span_case(case);
    }

    #[test]
    fn h157_split_oob_tied_scores_preserve_forward_summation_ndarray() {
        let device = Device::ndarray();
        let [wide, before, none] = [0.2f32, 0.3, 0.5].map(f32::ln);
        let score = -0.75f32;
        let start = Tensor::<3>::from_data(
            TensorData::new(vec![wide, f32::NEG_INFINITY, before, none], [1, 1, 4]),
            &device,
        );
        let legal = Tensor::<3, Bool>::from_data(
            TensorData::new(vec![false, true, false], [1, 1, 3]),
            &device,
        );
        let output = banded_span_bias(
            start,
            Tensor::full([1, 3, 1], f32::NAN, &device),
            Tensor::from_floats([score; 2], &device),
            legal,
        );
        let log_add = |a: f32, b: f32| a.max(b) + (a.min(b) - a.max(b)).exp().ln_1p();
        let tied = log_add(log_add(none, before), wide) + score;
        assert_eq!(read(output), [0.0, tied, 0.0]);
    }

    fn check_span_case(case: SpanCase) {
        let [rows, slots, tokens] = case.shape;
        let start_shape = [rows, slots, tokens + 1];
        let device = Device::ndarray().autodiff();
        let raw =
            Tensor::<3>::from_data(TensorData::new(case.logits.clone(), start_shape), &device)
                .require_grad();
        let observed =
            Tensor::<3>::from_data(TensorData::new(case.observed.clone(), start_shape), &device);
        let fixed = Tensor::<3, Bool>::from_data(
            TensorData::new(case.fixed.clone(), [rows, slots, 1]),
            &device,
        )
        .expand(start_shape);
        let prepared = log_softmax(raw.clone(), 2).mask_where(fixed, observed);
        let independently_normalized = case
            .logits
            .chunks_exact(tokens + 1)
            .enumerate()
            .flat_map(|(owner, row)| {
                if case.fixed[owner] {
                    return case.observed[owner * (tokens + 1)..][..tokens + 1]
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect::<Vec<_>>();
                }
                let top = row
                    .iter()
                    .map(|&x| f64::from(x))
                    .fold(f64::NEG_INFINITY, f64::max);
                let log_total = top
                    + row
                        .iter()
                        .map(|&x| (f64::from(x) - top).exp())
                        .sum::<f64>()
                        .ln();
                row.iter().map(|&x| f64::from(x) - log_total).collect()
            })
            .collect::<Vec<_>>();
        let starts = read(prepared.clone());
        assert_eq!(
            starts[4 * (tokens + 1) + 32].exp(),
            1.0,
            "FP32 rounds the in-band mass to one"
        );
        assert!(
            starts[4 * (tokens + 1)].is_finite(),
            "the after-score tail still exists in log space"
        );

        for ambient in [false, true] {
            let law = if ambient {
                prepared.clone().detach().require_grad()
            } else {
                prepared.clone()
            };
            let band = Tensor::<3>::from_data(
                TensorData::new(case.band.clone(), [rows, tokens, case.width]),
                &device,
            )
            .require_grad();
            let oob = Tensor::<1>::from_floats(case.oob, &device).require_grad();
            let legal = Tensor::<3, Bool>::from_data(
                TensorData::new(case.legal.clone(), case.shape),
                &device,
            );
            let upstream =
                Tensor::<3>::from_data(TensorData::new(case.upstream.clone(), case.shape), &device);
            let expected = if ambient {
                oracle(
                    &case,
                    &starts.iter().copied().map(f64::from).collect::<Vec<_>>(),
                )
            } else {
                oracle(&case, &independently_normalized)
            };
            let output = banded_span_bias(law.clone(), band.clone(), oob.clone(), legal);
            close("end bias", &read(output.clone()), &expected.output);
            assert!(
                expected.output[4 * tokens + 32] > 1.0,
                "the scored tiny tails affect a near-certain start"
            );
            let owner_l1 = (0..rows * slots)
                .map(|owner| {
                    (0..tokens)
                        .filter(|&end| case.legal[owner * tokens + end])
                        .map(|end| f64::from(case.upstream[owner * tokens + end]).abs())
                        .sum::<f64>()
                })
                .collect::<Vec<_>>();
            let total_l1: f64 = owner_l1.iter().sum();
            let grads = (output * upstream).sum().backward();
            if ambient {
                close_with_floor(
                    "log mass",
                    &read(law.grad(&grads).unwrap()),
                    &expected.log_mass,
                    |i| owner_l1[i / (tokens + 1)],
                );
            } else {
                let actual = read(raw.grad(&grads).unwrap());
                close_with_floor("logits", &actual, &expected.logits, |i| {
                    owner_l1[i / (tokens + 1)]
                });
                for (owner, row) in actual.chunks_exact(tokens + 1).enumerate() {
                    if case.fixed[owner] || owner == 6 {
                        assert!(row.iter().all(|&x| x == 0.0));
                    }
                }
            }
            close_with_floor("band", &read(band.grad(&grads).unwrap()), &expected.band, |_| {
                total_l1
            });
            close_with_floor(
                "before and wide scores",
                &read(oob.grad(&grads).unwrap()),
                &expected.outside,
                |_| total_l1,
            );
        }
    }

    #[test]
    fn h157_span_band_zero_scores_and_no_legal_ends_ndarray() {
        let device = Device::ndarray();
        let logits = Tensor::<3>::from_data(
            TensorData::new(vec![0.0f32, -1.0, -30.0, -2.0], [1, 1, 4]),
            &device,
        );
        let normalized = log_softmax(logits, 2);
        let output = banded_span_bias(
            normalized.clone(),
            Tensor::zeros([1, 3, 2], &device),
            Tensor::zeros([2], &device),
            Tensor::<3, Bool>::from_data(TensorData::new(vec![true; 3], [1, 1, 3]), &device),
        );
        close("neutral", &read(output), &[0.0; 3]);
        let masked = banded_span_bias(
            normalized,
            Tensor::full([1, 3, 2], f32::NAN, &device),
            Tensor::full([2], f32::NAN, &device),
            Tensor::<3, Bool>::from_data(TensorData::new(vec![false; 3], [1, 1, 3]), &device),
        );
        assert_eq!(read(masked), vec![0.0; 3]);
        let empty = banded_span_bias(
            Tensor::zeros([1, 1, 1], &device),
            Tensor::zeros([1, 0, 2], &device),
            Tensor::zeros([2], &device),
            Tensor::<3, Bool>::from_data(TensorData::new(Vec::<bool>::new(), [1, 1, 0]), &device),
        );
        assert_eq!(empty.dims(), [1, 1, 0]);
    }
}
