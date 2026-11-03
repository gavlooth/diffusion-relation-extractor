//! Full-support inverse-CDF draws on detached GPU inputs.
//!
//! Small state/branch categoricals scan existing probabilities. Leaf draws read
//! source/state scores directly, retaining only two normalizer coordinates per
//! draw. Their explicit parallel normalization may round differently from the
//! former autotuned dense reduction; ascending CDF and RNG semantics are unchanged.
use burn::backend::{Backend, TensorMetadata, backend_extension,
    fusion::custom::TensorSpec, ops::{FloatTensorOps, IntTensorOps},
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::{features::Plane as PlaneFeature, frontend::Tensor as View};
use crate::circuit_log_fused::circuit_address_type;

#[cfg(any(test, feature = "cpu-oracle"))]
#[path = "circuit_sample_oracle.rs"]
mod oracle;
#[cfg(any(test, feature = "cpu-oracle"))]
use oracle::leaf_oracle;

fn output_meta(probability: &TensorSpec, _uniform: &TensorSpec, residual: &bool)
    -> (TensorSpec, TensorSpec, TensorSpec) {
    let shape = Shape::new([probability.shape[0], probability.shape[1], 1]);
    (TensorSpec::new(shape.clone(), DType::I32),
        TensorSpec::new(shape, DType::I32),
        TensorSpec::new(Shape::new([probability.shape[0], probability.shape[1], if *residual { 1 } else { 0 }]), DType::F32))
}

#[backend_extension(Cube, Fusion)]
pub(crate) trait CategoricalOps: Backend {
    #[fusion(meta = output_meta)]
    fn categorical_scan(probability: FloatTensor<Self>, uniform: FloatTensor<Self>, residual: bool)
        -> (IntTensor<Self>, IntTensor<Self>, FloatTensor<Self>);
}

#[cube(launch, address_type = "dynamic")]
fn scan_kernel(probability: &View<f32>, uniform: &View<f32>, choice: &mut View<i32>,
    valid: &mut View<i32>, residual: &mut View<f32>, #[comptime] with_residual: bool) {
    let index = ABSOLUTE_POS as usize;
    let queries = probability.shape(1);
    if index >= probability.shape(0) * queries { terminate!(); }
    let q = index % queries;
    let b = index / queries;
    let source = b * probability.stride(0) + q * probability.stride(1);
    let u = uniform[b * uniform.stride(0) + q * uniform.stride(1)];
    let mut cumulative = 0.0f32;
    let mut selected = 0usize;
    let mut mass = 0.0f32;
    let mut selected_cdf = 0.0f32;
    let mut supported = false;
    for column in 0..probability.shape(2) {
        let p = probability[source + column * probability.stride(2)];
        cumulative += p;
        // An unsupported row still selects coordinate zero, as the original
        // min/last-positive fallback did. Its residual may legitimately be NaN.
        if column == 0 {
            mass = p;
            selected_cdf = cumulative;
        }
        if p > 0.0f32 {
            supported = true;
            // Until the first strict CDF crossing, retain the last positive
            // class as the original cumulative-roundoff fallback.
            selected = column;
            mass = p;
            selected_cdf = cumulative;
            // Choice, support and the selected prefix are now fixed; even a
            // later NaN cannot affect any returned value.
            if cumulative > u { break; }
        }
    }
    // These range comparisons also reject every NaN/infinite uniform, exactly
    // like the original explicit finite/range conjunction.
    let is_valid = supported && u >= 0.0f32 && u < 1.0f32;
    let choice_index = b * choice.stride(0) + q * choice.stride(1);
    let valid_index = b * valid.stride(0) + q * valid.stride(1);
    choice[choice_index] = i32::cast_from(selected);
    valid[valid_index] = i32::cast_from(is_valid);
    if comptime!(with_residual) {
        let mut denominator = 1.0f32;
        if is_valid { denominator = mass; }
        // Do not use the previous prefix: rounded (CDF - p) is the established
        // within-bin origin, and can differ from that previous prefix.
        let before = selected_cdf - mass;
        let value = (u - before) / denominator;
        let residual_index = b * residual.stride(0) + q * residual.stride(1);
        residual[residual_index] =
            clamp_nan(value, 0.0f32, 1.0f32 - f32::EPSILON);
    }
}

fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let groups = elements.div_ceil(128);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "categorical scan exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}

impl CategoricalOps for CubeBackend {
    fn categorical_scan(probability: CubeTensor, uniform: CubeTensor, residual: bool)
        -> (CubeTensor, CubeTensor, CubeTensor) {
        let shape = Shape::new([probability.shape()[0], probability.shape()[1], 1]);
        let choice = Self::int_empty(shape.clone(), &probability.device, DType::I32.into());
        let valid = Self::int_empty(shape, &probability.device, DType::I32.into());
        let remainder = Self::float_empty(Shape::new([probability.shape()[0], probability.shape()[1], if residual { 1 } else { 0 }]),
            &probability.device, DType::F32.into());
        let elements = probability.shape()[0] * probability.shape()[1];
        if elements > 0 {
            let client = probability.client.clone();
            scan_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&probability, &uniform, &choice, &valid, &remainder]),
                probability.into_tensor_arg(), uniform.into_tensor_arg(), choice.clone().into_tensor_arg(),
                valid.clone().into_tensor_arg(), remainder.clone().into_tensor_arg(), residual);
        }
        (choice, valid, remainder)
    }
}

/// Decision-only primitive: callers provide inner-backend probabilities and
/// indexed uniforms, not attached model scores or any random generator state.
pub(crate) fn categorical(probability: Tensor<3>, uniform: Tensor<3>, residual: bool)
    -> (Tensor<3, Int>, Tensor<3, Bool>, Tensor<3>) {
    let [batch, queries, classes] = probability.dims();
    assert!(classes > 0 && classes <= i32::MAX as usize);
    assert_eq!(uniform.dims(), [batch, queries, 1]);
    assert_eq!(probability.dtype(), DType::F32);
    assert_eq!(uniform.dtype(), DType::F32);
    let (choice, valid, remainder) = <burn::backend::Dispatch as CategoricalOps>::categorical_scan(
        probability.into_dispatch(), uniform.into_dispatch(), residual);
    // Keep the unrequested residual rank-three in both fusion metadata and the
    // executed backend output; a rank-changing zero reshape is not portable.
    let remainder = Tensor::<3>::from_dispatch(remainder);
    // Boolean binary kernels do not promote U8/U32 storage. This comparison
    // produces the device's configured bool dtype, matching the old tensor
    // comparisons and the masks with which sampling combines validity.
    let valid = Tensor::<3, Int>::from_dispatch(valid).greater_elem(0);
    (Tensor::from_dispatch(choice), valid, remainder)
}

/// Detached source views for a full-support leaf draw. No sample axis is added
/// to the source bank. The alternate leaf is selected inside the GPU reader.
#[derive(Clone)]
pub(crate) struct LeafDraw {
    pub table: Tensor<3>,
    pub potential: Tensor<3>,
    pub evidence: Option<Tensor<3>>,
    pub coordinates: Tensor<3, Int>,
}

fn leaf_meta(_table: &TensorSpec, _potential: &TensorSpec, _evidence: &TensorSpec,
    _alternate_table: &TensorSpec, _alternate_potential: &TensorSpec, _alternate_evidence: &TensorSpec,
    _coordinates: &TensorSpec, _known: &TensorSpec, _values: &TensorSpec, state: &TensorSpec,
    _positive: &TensorSpec, _bias_high: &TensorSpec, _bias_low: &TensorSpec, _uniform: &TensorSpec,
    _options: &LeafOptions) -> (TensorSpec, TensorSpec, TensorSpec) {
    (TensorSpec::new(state.shape.clone(), DType::I32), TensorSpec::new(state.shape.clone(), DType::I32),
        TensorSpec::new(Shape::new([state.shape[0], state.shape[1], 2]), DType::F32))
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct LeafOptions {
    queries: usize,
    evidence: bool,
    alternate_evidence: bool,
    alternate: bool,
    supplied: bool,
    bias: bool,
    no_relation: i32,
    positive_only: bool,
}

#[backend_extension(Cube, Fusion)]
trait LeafDrawOps: Backend {
    #[fusion(meta = leaf_meta)]
    fn direct_leaf_draw(table: FloatTensor<Self>, potential: FloatTensor<Self>, evidence: FloatTensor<Self>,
        alternate_table: FloatTensor<Self>, alternate_potential: FloatTensor<Self>, alternate_evidence: FloatTensor<Self>,
        coordinates: IntTensor<Self>, known: IntTensor<Self>, values: IntTensor<Self>, state: IntTensor<Self>,
        positive: IntTensor<Self>, bias_high: FloatTensor<Self>, bias_low: FloatTensor<Self>, uniform: FloatTensor<Self>,
        options: LeafOptions) -> (IntTensor<Self>, IntTensor<Self>, FloatTensor<Self>);
}

#[cube]
fn leaf_offset(values: &View<f32>, batch: usize, query: usize, class: usize) -> usize {
    let mut at = 0usize;
    if values.shape(0) != 1 { at += batch * values.stride(0); }
    if values.shape(1) != 1 { at += query * values.stride(1); }
    if values.shape(2) != 1 { at += class * values.stride(2); }
    at
}

#[cube]
fn leaf_int(values: &View<i32>, batch: usize, query: usize, class: usize) -> i32 {
    let mut at = 0usize;
    if values.shape(0) != 1 { at += batch * values.stride(0); }
    if values.shape(1) != 1 { at += query * values.stride(1); }
    if values.shape(2) != 1 { at += class * values.stride(2); }
    values[at]
}

#[cube]
fn source_score(table: &View<f32>, potential: &View<f32>, evidence: &View<f32>,
    batch: usize, query: usize, class: usize, state: usize, #[comptime] weighted: bool)
    -> crate::circuit_log::scalar::LogPair {
    let mut owner = 0usize;
    if table.shape(0) != 1 { owner = batch; }
    let p = potential[leaf_offset(potential, batch, query, class)];
    let t = table[owner * table.stride(0) + state * table.stride(1) + class * table.stride(2)];
    let score = crate::circuit_log::scalar::add_pair(
        crate::circuit_log::scalar::LogPair { high: p, low: 0.0f32 },
        crate::circuit_log::scalar::LogPair { high: t, low: 0.0f32 });
    let mut high = score.high;
    let mut low = score.low;
    if comptime!(weighted) {
        let weighted_score = crate::circuit_log::scalar::add_pair(score,
            crate::circuit_log::scalar::LogPair { high: evidence[leaf_offset(evidence, batch, query, class)], low: 0.0f32 });
        high = weighted_score.high;
        low = weighted_score.low;
    }
    crate::circuit_log::scalar::LogPair { high, low }
}

#[cube]
fn indexed_score(table: &View<f32>, potential: &View<f32>, evidence: &View<f32>,
    alternate_table: &View<f32>, alternate_potential: &View<f32>, alternate_evidence: &View<f32>,
    coordinates: &View<i32>, known: &View<i32>, values: &View<i32>, state: &View<i32>, positive: &View<i32>,
    bias_high: &View<f32>, bias_low: &View<f32>, row: usize, sample: usize, class: usize,
    #[comptime] options: LeafOptions) -> crate::circuit_log::scalar::LogPair {
    let batch = row / comptime!(options.queries);
    let query = row % comptime!(options.queries);
    let selected = usize::cast_from(leaf_int(state, row, sample, 0));
    let mut high = 0.0f32;
    let mut low = 0.0f32;
    if comptime!(options.alternate) {
        if leaf_int(positive, row, sample, 0) == 0i32 {
            let score = source_score(alternate_table, alternate_potential, alternate_evidence,
                batch, query, class, selected, comptime!(options.alternate_evidence));
            high = score.high; low = score.low;
        } else {
            let score = source_score(table, potential, evidence, batch, query, class, selected, comptime!(options.evidence));
            high = score.high; low = score.low;
        }
    } else {
        let score = source_score(table, potential, evidence, batch, query, class, selected, comptime!(options.evidence));
        high = score.high; low = score.low;
    }
    let coordinate = leaf_int(coordinates, batch, query, class);
    if comptime!(options.supplied) {
        if leaf_int(known, batch, query, 0) != 0i32 && coordinate != leaf_int(values, batch, query, 0) {
            high = f32::NEG_INFINITY; low = 0.0f32;
        }
    }
    // A supplied mask precedes this addition in the original relation path.
    if comptime!(options.bias) {
        let mut branch = 1usize;
        if coordinate == comptime!(options.no_relation) { branch = 0usize; }
        let score = crate::circuit_log::scalar::add_pair(
            crate::circuit_log::scalar::LogPair { high, low },
            crate::circuit_log::scalar::LogPair {
                high: bias_high[leaf_offset(bias_high, row, sample, branch)],
                low: bias_low[leaf_offset(bias_low, row, sample, branch)] });
        high = score.high; low = score.low;
    }
    if comptime!(options.positive_only) {
        if coordinate == comptime!(options.no_relation) {
            high = f32::NEG_INFINITY; low = 0.0f32;
        }
    }
    crate::circuit_log::scalar::LogPair { high, low }
}

// One plane computes each normalizer. Its only global output is two FP32
// coordinates per draw. Unlike the old autotuned reduction, this schedule is
// explicit: lane-strided ascending partial sums, then a plane sum. Its FP32
// reduction-rounding differences can move CDF boundaries.
#[cube(launch, address_type = "dynamic")]
fn leaf_normalize_kernel(table: &View<f32>, potential: &View<f32>, evidence: &View<f32>,
    alternate_table: &View<f32>, alternate_potential: &View<f32>, alternate_evidence: &View<f32>,
    coordinates: &View<i32>, known: &View<i32>, values: &View<i32>, state: &View<i32>, positive: &View<i32>,
    bias_high: &View<f32>, bias_low: &View<f32>, stats: &mut View<f32>,
    #[comptime] options: LeafOptions, #[comptime] lanes: usize) {
    let slot = ABSOLUTE_POS as usize / lanes;
    let lane = UNIT_POS as usize % lanes;
    let samples = state.shape(1);
    if slot >= state.shape(0) * samples { terminate!(); }
    let row = slot / samples;
    let sample = slot % samples;
    let classes = potential.shape(2);
    let mut high = f32::cast_from(f32::NEG_INFINITY);
    let mut low = f32::cast_from(f32::NEG_INFINITY);
    let mut nan = 0u32;
    let mut class = lane;
    while class < classes {
        let score = indexed_score(table, potential, evidence, alternate_table, alternate_potential, alternate_evidence,
            coordinates, known, values, state, positive, bias_high, bias_low, row, sample, class, options);
        if score.high > high { high = score.high; low = score.low; }
        else if score.high == high { low = f32::max(low, score.low); }
        if score.high.is_nan() || score.low.is_nan() { nan = 1u32; }
        class += lanes;
    }
    let local_high = high;
    if comptime!(lanes > 1) { high = plane_max(high); nan = plane_max(nan); }
    if local_high != high { low = f32::NEG_INFINITY; }
    if comptime!(lanes > 1) { low = plane_max(low); }
    if nan != 0u32 { high = f32::NAN; low = f32::NAN; }
    let absent = high == f32::NEG_INFINITY;
    if absent { high = 0.0f32; low = 0.0f32; }
    let mut sum = 0.0f32;
    class = lane;
    while class < classes {
        let score = indexed_score(table, potential, evidence, alternate_table, alternate_potential, alternate_evidence,
            coordinates, known, values, state, positive, bias_high, bias_low, row, sample, class, options);
        sum += ((score.high - high) + (score.low - low)).exp();
        class += lanes;
    }
    if comptime!(lanes > 1) { sum = plane_sum(sum); }
    if absent { sum = 1.0f32; }
    let total = crate::circuit_log::scalar::add_pair(
        crate::circuit_log::scalar::LogPair { high, low },
        crate::circuit_log::scalar::LogPair { high: sum.ln(), low: 0.0f32 });
    let mut total_high = total.high;
    let mut total_low = total.low;
    if absent { total_high = f32::NEG_INFINITY; total_low = 0.0f32; }
    if lane == 0 {
        let at = row * stats.stride(0) + sample * stats.stride(1);
        let residual_at = at + stats.stride(2);
        stats[at] = total_high;
        stats[residual_at] = total_low;
    }
}

#[cube(launch, address_type = "dynamic")]
fn leaf_scan_kernel(table: &View<f32>, potential: &View<f32>, evidence: &View<f32>,
    alternate_table: &View<f32>, alternate_potential: &View<f32>, alternate_evidence: &View<f32>,
    coordinates: &View<i32>, known: &View<i32>, values: &View<i32>, state: &View<i32>, positive: &View<i32>,
    bias_high: &View<f32>, bias_low: &View<f32>, uniform: &View<f32>, stats: &View<f32>,
    choice: &mut View<i32>, valid: &mut View<i32>, #[comptime] options: LeafOptions) {
    let slot = ABSOLUTE_POS as usize;
    let samples = state.shape(1);
    if slot >= state.shape(0) * samples { terminate!(); }
    let row = slot / samples;
    let sample = slot % samples;
    let at = row * stats.stride(0) + sample * stats.stride(1);
    let high = stats[at];
    let low = stats[at + stats.stride(2)];
    let absent = high == f32::NEG_INFINITY;
    let u = uniform[row * uniform.stride(0) + sample * uniform.stride(1)];
    let mut cumulative = 0.0f32;
    let mut selected = 0usize;
    let mut supported = false;
    for class in 0..potential.shape(2) {
        let score = indexed_score(table, potential, evidence, alternate_table, alternate_potential, alternate_evidence,
            coordinates, known, values, state, positive, bias_high, bias_low, row, sample, class, options);
        let mut probability = 0.0f32;
        if !absent {
            let normalized = crate::circuit_log::scalar::add_pair(score,
                crate::circuit_log::scalar::LogPair { high: -high, low: -low });
            probability = (normalized.high + normalized.low).exp();
        }
        cumulative += probability;
        if probability > 0.0f32 {
            supported = true;
            selected = class;
            if cumulative > u { break; }
        }
    }
    let choice_at = row * choice.stride(0) + sample * choice.stride(1);
    let valid_at = row * valid.stride(0) + sample * valid.stride(1);
    choice[choice_at] = i32::cast_from(selected);
    valid[valid_at] = i32::cast_from(supported && u >= 0.0f32 && u < 1.0f32);
}

impl LeafDrawOps for CubeBackend {
    fn direct_leaf_draw(table: CubeTensor, potential: CubeTensor, evidence: CubeTensor,
        alternate_table: CubeTensor, alternate_potential: CubeTensor, alternate_evidence: CubeTensor,
        coordinates: CubeTensor, known: CubeTensor, values: CubeTensor, state: CubeTensor,
        positive: CubeTensor, bias_high: CubeTensor, bias_low: CubeTensor, uniform: CubeTensor,
        options: LeafOptions) -> (CubeTensor, CubeTensor, CubeTensor) {
        // A small reusable source/state-major copy makes adjacent class lanes
        // coalesced. At B4,K64,C513 this is 0.5 MiB, versus the deleted
        // BQ8192,S16,C513 per-draw bank's 256.5 MiB for EACH FP32 coordinate.
        let table = Self::float_swap_dims(table, 1, 2).copy();
        let alternate_table = if options.alternate {
            Self::float_swap_dims(alternate_table, 1, 2).copy()
        } else { table.clone() };
        let shape = Shape::from(state.shape().to_vec());
        let choice = Self::int_empty(shape.clone(), &table.device, DType::I32.into());
        let valid = Self::int_empty(shape, &table.device, DType::I32.into());
        let elements = state.shape()[0] * state.shape()[1];
        let stats = Self::float_empty(Shape::new([state.shape()[0], state.shape()[1], 2]), &table.device, DType::F32.into());
        if elements != 0 {
            let client = table.client.clone();
            let properties = client.properties();
            let lanes = if properties.features.plane.contains(PlaneFeature::Ops)
                && properties.hardware.plane_size_min == properties.hardware.plane_size_max
                && properties.hardware.plane_size_max > 1 {
                properties.hardware.plane_size_max as usize
            } else { 1 };
            let address = circuit_address_type([&table, &potential, &evidence, &alternate_table, &alternate_potential,
                &alternate_evidence, &coordinates, &known, &values, &state, &positive, &bias_high, &bias_low,
                &uniform, &stats, &choice, &valid]);
            leaf_normalize_kernel::launch(&client, dispatch(&client, elements * lanes), CubeDim::new_1d(128), address,
                table.clone().into_tensor_arg(), potential.clone().into_tensor_arg(), evidence.clone().into_tensor_arg(),
                alternate_table.clone().into_tensor_arg(), alternate_potential.clone().into_tensor_arg(), alternate_evidence.clone().into_tensor_arg(),
                coordinates.clone().into_tensor_arg(), known.clone().into_tensor_arg(), values.clone().into_tensor_arg(), state.clone().into_tensor_arg(),
                positive.clone().into_tensor_arg(), bias_high.clone().into_tensor_arg(), bias_low.clone().into_tensor_arg(),
                stats.clone().into_tensor_arg(), options.clone(), lanes);
            leaf_scan_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128), address,
                table.into_tensor_arg(), potential.into_tensor_arg(), evidence.into_tensor_arg(),
                alternate_table.into_tensor_arg(), alternate_potential.into_tensor_arg(), alternate_evidence.into_tensor_arg(),
                coordinates.into_tensor_arg(), known.into_tensor_arg(), values.into_tensor_arg(), state.into_tensor_arg(),
                positive.into_tensor_arg(), bias_high.into_tensor_arg(), bias_low.into_tensor_arg(), uniform.into_tensor_arg(),
                stats.clone().into_tensor_arg(), choice.clone().into_tensor_arg(), valid.clone().into_tensor_arg(), options);
        }
        (choice, valid, stats)
    }
}

/// Full-class indexed leaf sampling. The supplied uniform is already the
/// state sampler's rounded within-bin residual; this operation consumes no RNG.
pub(crate) fn leaf(draw: LeafDraw, alternate: Option<(LeafDraw, Tensor<3, Bool>)>,
    state: Tensor<3, Int>, uniform: Tensor<3>, queries: usize,
    supplied: Option<(Tensor<3, Bool>, Tensor<3, Int>)>,
    relation: Option<(crate::circuit_log::LogValue<3>, usize, bool)>) -> (Tensor<3, Int>, Tensor<3, Bool>) {
    let (choice, valid, _) = leaf_with_stats(draw, alternate, state, uniform, queries, supplied, relation);
    (choice, valid)
}

fn leaf_with_stats(draw: LeafDraw, alternate: Option<(LeafDraw, Tensor<3, Bool>)>,
    state: Tensor<3, Int>, uniform: Tensor<3>, queries: usize,
    supplied: Option<(Tensor<3, Bool>, Tensor<3, Int>)>,
    relation: Option<(crate::circuit_log::LogValue<3>, usize, bool)>)
    -> (Tensor<3, Int>, Tensor<3, Bool>, Tensor<3>) {
    let [rows, samples, one] = state.dims();
    assert_eq!(one, 1, "leaf states have one coordinate per draw");
    assert_eq!(uniform.dims(), [rows, samples, 1]);
    assert_eq!(uniform.dtype(), DType::F32);
    assert!(rows == 0 || queries > 0, "nonempty leaf rows require queries");
    if queries > 0 { assert_eq!(rows % queries, 0); }
    let batch = if queries == 0 { 0 } else { rows / queries };
    let classes = draw.potential.dims()[2];
    assert!(classes > 0 && classes <= i32::MAX as usize);
    let states = draw.table.dims()[2];
    assert!(states > 0);
    let broadcast = |actual: [usize; 3], expected: [usize; 3]| {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(actual == 1 || actual == expected, "leaf input dimensions do not broadcast");
        }
    };
    let source = |source: &LeafDraw| {
        assert_eq!(source.table.dtype(), DType::F32);
        assert_eq!(source.potential.dtype(), DType::F32);
        let [owners, columns, width] = source.table.dims();
        assert!(owners == 1 || owners == batch);
        assert_eq!(columns, classes);
        assert_eq!(width, states);
        broadcast(source.potential.dims(), [batch, queries, classes]);
        broadcast(source.coordinates.dims(), [batch, queries, classes]);
        if let Some(evidence) = &source.evidence {
            assert_eq!(evidence.dtype(), DType::F32);
            broadcast(evidence.dims(), [batch, queries, classes]);
        }
    };
    source(&draw);
    if let Some((other, positive)) = &alternate {
        source(other);
        broadcast(positive.dims(), [rows, samples, 1]);
    }
    if let Some((known, values)) = &supplied {
        broadcast(known.dims(), [batch, queries, 1]);
        broadcast(values.dims(), [batch, queries, 1]);
    }
    if let Some((bias, no_relation, _)) = &relation {
        assert!(*no_relation <= i32::MAX as usize);
        assert_eq!(bias.high.dtype(), DType::F32);
        assert_eq!(bias.low.dtype(), DType::F32);
        broadcast(bias.high.dims(), [rows, samples, 2]);
        broadcast(bias.low.dims(), [rows, samples, 2]);
    }
    #[cfg(any(test, feature = "cpu-oracle"))]
    if draw.potential.clone().inner().device() == burn::prelude::Device::ndarray() {
        return leaf_oracle(draw, alternate, state, uniform, queries, supplied, relation);
    }
    // Disabled compile-time options never read their bindings. Reuse existing
    // rank-three inputs instead of allocating/filling dummy scalar tensors.
    let unused_float = draw.potential.clone();
    let unused_int = state.clone();
    let options = LeafOptions { queries, evidence: draw.evidence.is_some(),
        alternate_evidence: alternate.as_ref().is_some_and(|(draw, _)| draw.evidence.is_some()),
        alternate: alternate.is_some(), supplied: supplied.is_some(), bias: relation.is_some(),
        no_relation: relation.as_ref().map_or(-1, |(_, nr, _)| *nr as i32),
        positive_only: relation.as_ref().is_some_and(|(_, _, positive)| *positive) };
    let (other, positive) = alternate.map_or_else(|| (draw.clone(), unused_int.clone()),
        |(other, positive)| (other, positive.int()));
    let (known, values) = supplied.map_or_else(|| (unused_int.clone(), unused_int.clone()), |(known, values)| (known.int(), values));
    let bias = relation.map_or_else(|| crate::circuit_log::LogValue::new(unused_float.clone(), unused_float.clone()), |(bias, _, _)| bias);
    let dispatch_int = |value: Tensor<3, Int>| value.inner().cast(IntDType::I32).into_dispatch();
    let (choice, valid, stats) = <burn::backend::Dispatch as LeafDrawOps>::direct_leaf_draw(
        draw.table.inner().into_dispatch(), draw.potential.inner().into_dispatch(), draw.evidence.unwrap_or_else(|| unused_float.clone()).inner().into_dispatch(),
        other.table.inner().into_dispatch(), other.potential.inner().into_dispatch(), other.evidence.unwrap_or(unused_float).inner().into_dispatch(),
        dispatch_int(draw.coordinates), dispatch_int(known), dispatch_int(values), dispatch_int(state), dispatch_int(positive),
        bias.high.inner().into_dispatch(), bias.low.inner().into_dispatch(), uniform.inner().into_dispatch(), options);
    (Tensor::from_dispatch(choice), Tensor::<3, Int>::from_dispatch(valid).greater_elem(0), Tensor::from_dispatch(stats))
}

fn membership_meta(_inventory: &TensorSpec, _lengths: &TensorSpec, _owners: &TensorSpec, addresses: &TensorSpec) -> TensorSpec {
    TensorSpec::new(Shape::new([addresses.shape[0], addresses.shape[1]]), DType::I32)
}

#[backend_extension(Cube, Fusion)]
trait SuppliedMembershipOps: Backend {
    #[fusion(meta = membership_meta)]
    fn supplied_membership(inventory: IntTensor<Self>, lengths: IntTensor<Self>, owners: IntTensor<Self>, addresses: IntTensor<Self>)
        -> IntTensor<Self>;
}

/// Exact lexicographic join against the immutable sorted supplied inventory.
/// One lane searches one proposed alias pair; no record × alias × inventory
/// one-hot tensor is constructed, regardless of the inventory's length.
#[cube(launch, address_type = "dynamic")]
fn membership_kernel(inventory: &View<i32>, lengths: &View<i32>, owners: &View<i32>,
    addresses: &View<i32>, output: &mut View<i32>) {
    let index = ABSOLUTE_POS as usize;
    let aliases = addresses.shape(1);
    if index >= addresses.shape(0) * aliases { terminate!(); }
    let row = index / aliases;
    let alias = index % aliases;
    let owner = usize::cast_from(owners[row * owners.stride(0)]);
    let target = row * addresses.stride(0) + alias * addresses.stride(1);
    let t0 = addresses[target];
    let t1 = addresses[target + addresses.stride(2)];
    let t2 = addresses[target + 2usize * addresses.stride(2)];
    let t3 = addresses[target + 3usize * addresses.stride(2)];
    let length = usize::cast_from(lengths[owner * lengths.stride(0)]);
    let mut first = 0usize;
    let mut last = length;
    while first < last {
        let middle = first + (last - first) / 2usize;
        let source = owner * inventory.stride(0) + middle * inventory.stride(1);
        let a0 = inventory[source];
        let a1 = inventory[source + inventory.stride(2)];
        let a2 = inventory[source + 2usize * inventory.stride(2)];
        let a3 = inventory[source + 3usize * inventory.stride(2)];
        let less = a0 < t0 || (a0 == t0 && (a1 < t1 || (a1 == t1 && (a2 < t2 || (a2 == t2 && a3 < t3)))));
        if less { first = middle + 1usize; } else { last = middle; }
    }
    let mut member = false;
    if first < length {
        let source = owner * inventory.stride(0) + first * inventory.stride(1);
        member = inventory[source] == t0 && inventory[source + inventory.stride(2)] == t1
            && inventory[source + 2usize * inventory.stride(2)] == t2 && inventory[source + 3usize * inventory.stride(2)] == t3;
    }
    let destination = row * output.stride(0) + alias * output.stride(1);
    output[destination] = i32::cast_from(member);
}

impl SuppliedMembershipOps for CubeBackend {
    fn supplied_membership(inventory: CubeTensor, lengths: CubeTensor, owners: CubeTensor, addresses: CubeTensor) -> CubeTensor {
        let shape = Shape::new([addresses.shape()[0], addresses.shape()[1]]);
        let output = Self::int_empty(shape, &inventory.device, DType::I32.into());
        let elements = addresses.shape()[0] * addresses.shape()[1];
        if elements > 0 {
            let client = inventory.client.clone();
            membership_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&inventory, &lengths, &owners, &addresses, &output]),
                inventory.into_tensor_arg(), lengths.into_tensor_arg(), owners.into_tensor_arg(), addresses.into_tensor_arg(),
                output.clone().into_tensor_arg());
        }
        output
    }
}

pub(crate) fn supplied_membership(inventory: Tensor<3, Int>, lengths: Tensor<1, Int>, owners: Tensor<1, Int>,
    addresses: Tensor<3, Int>) -> Tensor<2, Bool> {
    let [records, _, coordinates] = addresses.dims();
    assert_eq!(coordinates, 4);
    assert_eq!(owners.dims(), [records]);
    assert_eq!(lengths.dims(), [inventory.dims()[0]]);
    let result = <burn::backend::Dispatch as SuppliedMembershipOps>::supplied_membership(
        inventory.inner().cast(IntDType::I32).into_dispatch(), lengths.inner().cast(IntDType::I32).into_dispatch(),
        owners.inner().cast(IntDType::I32).into_dispatch(), addresses.inner().cast(IntDType::I32).into_dispatch());
    Tensor::<2, Int>::from_dispatch(result).greater_elem(0)
}

fn canonical_meta(_starts: &TensorSpec, _ends: &TensorSpec, _documents: &TensorSpec, _rows: &TensorSpec, _geometry: &TensorSpec, raw: &TensorSpec)
    -> (TensorSpec, TensorSpec) {
    (TensorSpec::new(raw.shape.clone(), DType::I32), TensorSpec::new(raw.shape.clone(), DType::I64))
}

#[backend_extension(Cube, Fusion)]
trait CanonicalSpanOps: Backend {
    #[fusion(meta = canonical_meta)]
    fn canonical_spans(starts: IntTensor<Self>, ends: IntTensor<Self>, documents: IntTensor<Self>, rows: IntTensor<Self>, geometry: IntTensor<Self>, raw: IntTensor<Self>)
        -> (IntTensor<Self>, IntTensor<Self>);
}

/// Search within the owner's document. Monotone starts AND ends admit binary
/// lookup; arbitrary nested/zero-width covers use the same strict local scan.
#[cube(launch, address_type = "dynamic")]
fn canonical_kernel(starts: &View<i64>, ends: &View<i64>, documents: &View<i32>, rows: &View<i32>, geometry: &View<i32>,
    raw: &View<i64>, tokens: &mut View<i32>, bytes: &mut View<i64>) {
    let index = ABSOLUTE_POS as usize;
    let proposals = raw.shape(1);
    if index >= raw.shape(0) * proposals { terminate!(); }
    let owner = index / proposals;
    let proposal = index % proposals;
    let source_row = usize::cast_from(rows[owner * rows.stride(0)]);
    let range = owner * geometry.stride(0);
    let begin_i = geometry[range];
    let end_i = geometry[range + geometry.stride(1)];
    let monotone = geometry[range + 2usize * geometry.stride(1)] != 0i32;
    let document = geometry[range + 3usize * geometry.stride(1)];
    let none = starts.shape(1) - 1usize;
    for role in 0usize..2usize {
        let field = role * 2usize;
        let raw_begin = owner * raw.stride(0) + proposal * raw.stride(1) + field * raw.stride(2);
        let raw_end = owner * raw.stride(0) + proposal * raw.stride(1) + (field + 1usize) * raw.stride(2);
        let start = raw[raw_begin];
        let end = raw[raw_end];
        let mut first = none;
        let mut last = none;
        let mut first_start = i64::cast_from(-1i32);
        let mut last_start = i64::cast_from(-1i32);
        if begin_i >= 0i32 && end_i > begin_i {
            let begin = usize::cast_from(begin_i);
            let limit = usize::cast_from(end_i);
            if monotone {
                let mut lower = begin;
                let mut upper = limit;
                while lower < upper {
                    let middle = lower + (upper - lower) / 2usize;
                    let cover_end = ends[source_row * ends.stride(0) + middle * ends.stride(1)];
                    if cover_end <= start { lower = middle + 1usize; } else { upper = middle; }
                }
                let a = lower;
                lower = begin;
                upper = limit;
                while lower < upper {
                    let middle = lower + (upper - lower) / 2usize;
                    let cover_start = starts[source_row * starts.stride(0) + middle * starts.stride(1)];
                    if cover_start < end { lower = middle + 1usize; } else { upper = middle; }
                }
                if a < lower {
                    first = a;
                    last = lower - 1usize;
                }
            } else {
                for token in begin..limit {
                    let cover_start = starts[source_row * starts.stride(0) + token * starts.stride(1)];
                    let cover_end = ends[source_row * ends.stride(0) + token * ends.stride(1)];
                    let own_document = documents[source_row * documents.stride(0) + token * documents.stride(1)] == document;
                    if own_document && cover_start < end && cover_end > start {
                        if first == none { first = token; }
                        last = token;
                    }
                }
            }
            if first != none {
                first_start = starts[source_row * starts.stride(0) + first * starts.stride(1)];
                last_start = starts[source_row * starts.stride(0) + last * starts.stride(1)];
            }
        }
        let mut start_byte = i64::cast_from(0i32);
        let mut end_byte = i64::cast_from(0i32);
        if start - first_start > 0i64 { start_byte = start - first_start; }
        if end - last_start > 0i64 { end_byte = end - last_start; }
        let token_begin = owner * tokens.stride(0) + proposal * tokens.stride(1) + field * tokens.stride(2);
        let token_end = owner * tokens.stride(0) + proposal * tokens.stride(1) + (field + 1usize) * tokens.stride(2);
        let byte_begin = owner * bytes.stride(0) + proposal * bytes.stride(1) + field * bytes.stride(2);
        let byte_end = owner * bytes.stride(0) + proposal * bytes.stride(1) + (field + 1usize) * bytes.stride(2);
        tokens[token_begin] = i32::cast_from(first);
        tokens[token_end] = i32::cast_from(last);
        bytes[byte_begin] = start_byte;
        bytes[byte_end] = end_byte;
    }
}

impl CanonicalSpanOps for CubeBackend {
    fn canonical_spans(starts: CubeTensor, ends: CubeTensor, documents: CubeTensor, rows: CubeTensor, geometry: CubeTensor, raw: CubeTensor)
        -> (CubeTensor, CubeTensor) {
        let shape = raw.shape().clone();
        let tokens = Self::int_empty(shape.clone(), &raw.device, DType::I32.into());
        let bytes = Self::int_empty(shape, &raw.device, DType::I64.into());
        let elements = raw.shape()[0] * raw.shape()[1];
        if elements > 0 {
            let client = raw.client.clone();
            canonical_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&starts, &ends, &documents, &rows, &geometry, &raw, &tokens, &bytes]),
                starts.into_tensor_arg(), ends.into_tensor_arg(), documents.into_tensor_arg(), rows.into_tensor_arg(), geometry.into_tensor_arg(), raw.into_tensor_arg(),
                tokens.clone().into_tensor_arg(), bytes.clone().into_tensor_arg());
        }
        (tokens, bytes)
    }
}

pub(crate) fn canonical_spans(starts: Tensor<2, Int>, ends: Tensor<2, Int>, documents: Tensor<2, Int>, rows: Tensor<1, Int>,
    geometry: Tensor<2, Int>, raw: Tensor<3, Int>) -> (Tensor<3, Int>, Tensor<3, Int>) {
    let [owners, _, fields] = raw.dims();
    assert_eq!(fields, 4);
    assert_eq!(starts.dims(), ends.dims());
    assert_eq!(documents.dims(), starts.dims());
    assert_eq!(rows.dims(), [owners]);
    assert_eq!(geometry.dims(), [owners, 4]);
    let (tokens, bytes) = <burn::backend::Dispatch as CanonicalSpanOps>::canonical_spans(
        starts.inner().cast(IntDType::I64).into_dispatch(), ends.inner().cast(IntDType::I64).into_dispatch(),
        documents.inner().cast(IntDType::I32).into_dispatch(), rows.inner().cast(IntDType::I32).into_dispatch(),
        geometry.inner().cast(IntDType::I32).into_dispatch(),
        raw.inner().cast(IntDType::I64).into_dispatch());
    (Tensor::from_dispatch(tokens), Tensor::from_dispatch(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::fusion::{Fusion, custom::OperationIr, inspect::FusionInspector};
    use burn::prelude::Device;
    use burn::tensor::{StreamId, TensorData};

    fn scalar_scan(probability: &[f32], uniform: f32) -> (i32, bool, f32) {
        let (mut cumulative, mut selected, mut mass, mut selected_cdf) = (0.0f32, 0i32, 0.0f32, 0.0f32);
        let mut supported = false;
        for (column, &p) in probability.iter().enumerate() {
            cumulative += p;
            if column == 0 { mass = p; selected_cdf = cumulative; }
            if p > 0.0 {
                supported = true;
                selected = column as i32;
                mass = p;
                selected_cdf = cumulative;
                if cumulative > uniform { break; }
            }
        }
        let valid = supported && uniform >= 0.0 && uniform < 1.0;
        let before = selected_cdf - mass;
        let residual = ((uniform - before) / if valid { mass } else { 1.0 }).clamp(0.0, 1.0 - f32::EPSILON);
        (selected, valid, residual)
    }

    // Frozen old algorithm: each CDF output independently recomputes its
    // ascending prefix; choice is first strict crossing or last positive class.
    fn scalar_reference(probability: &[f32], uniform: f32) -> (i32, bool, f32) {
        let cumulative: Vec<f32> = (0..probability.len()).map(|column| {
            let mut value = 0.0f32;
            for &p in &probability[..=column] { value += p; }
            value
        }).collect();
        let positive: Vec<_> = probability.iter().map(|&p| p > 0.0).collect();
        let first = (0..probability.len()).find(|&column| cumulative[column] > uniform && positive[column]);
        let selected = first.unwrap_or_else(|| (0..probability.len()).rfind(|&column| positive[column]).unwrap_or(0));
        let valid = positive.iter().any(|&p| p) && uniform.is_finite() && uniform >= 0.0 && uniform < 1.0;
        let before = cumulative[selected] - probability[selected];
        let residual = ((uniform - before) / if valid { probability[selected] } else { 1.0 }).clamp(0.0, 1.0 - f32::EPSILON);
        (selected as i32, valid, residual)
    }

    fn bits(value: f32) -> u32 { if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() } }

    #[test]
    fn circuit_categorical_scan_matches_prefix_reference_bits_cpu() {
        let mut rows = vec![vec![1.0], vec![0.25, 0.0, 0.75], vec![0.0, 0.2, 0.7], vec![0.0; 3],
            vec![f32::NAN, 0.2, 0.8], vec![0.2, f32::NAN, 0.8], vec![f32::INFINITY, 0.0, 1.0],
            vec![f32::from_bits(1), f32::from_bits(2), 1.0], vec![f32::MAX, f32::MAX, 0.0]];
        for classes in [3, 64, 769, 942] {
            rows.push((0..classes).map(|column| if column % 7 == 0 { 0.0 }
                else { ((column * 17 % 101) as f32 + 1.0) / (classes * 53) as f32 }).collect());
        }
        for (row, probability) in rows.iter().enumerate() {
            let mut uniforms = vec![-1.0, -0.0, 0.0, 0.25, 0.5, f32::from_bits(1.0f32.to_bits() - 1),
                0.99, 1.0, f32::from_bits(1.0f32.to_bits() + 1), -f32::from_bits(1),
                f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
            let mut cumulative = 0.0f32;
            for (column, &p) in probability.iter().enumerate() {
                cumulative += p;
                if cumulative > 0.0 && cumulative < 1.0 && column % probability.len().div_ceil(32) == 0 {
                    uniforms.extend([f32::from_bits(cumulative.to_bits() - 1), cumulative,
                        f32::from_bits(cumulative.to_bits() + 1)]);
                }
            }
            for uniform in uniforms {
                let actual = scalar_scan(probability, uniform);
                let expected = scalar_reference(probability, uniform);
                assert_eq!((actual.0, actual.1, bits(actual.2)), (expected.0, expected.1, bits(expected.2)),
                    "row={row}, uniform={uniform:?}");
            }
        }
    }

    fn tensor_reference(probability: Tensor<3>, uniform: Tensor<3>)
        -> (Tensor<3, Int>, Tensor<3, Bool>, Tensor<3>) {
        let [batch, queries, classes] = probability.dims();
        if batch == 0 || queries == 0 {
            // The frozen prefix oracle's expand API rejects zero extents.
            // Its empty-domain result has no numeric entries; the production
            // custom operation above still executes/materializes independently.
            let device = probability.device();
            let shape = [batch, queries, 1];
            return (
                Tensor::from_data(TensorData::new(Vec::<i32>::new(), shape), (&device, DType::I32)),
                Tensor::from_data(TensorData::new(Vec::<bool>::new(), shape), &device),
                Tensor::from_data(TensorData::new(Vec::<f32>::new(), shape), (&device, DType::F32)),
            );
        }
        let positive = probability.clone().greater_elem(0.0);
        let coordinates = Tensor::<3, Int>::from_data(TensorData::new((0..classes as i32).collect::<Vec<_>>(),
            [1, 1, classes]), &probability.device()).expand([batch, queries, classes]);
        let cumulative = probability.clone().cumsum(2);
        let after = cumulative.clone().greater(uniform.clone().expand([batch, queries, classes])).bool_and(positive.clone());
        let first = coordinates.clone().mask_fill(after.bool_not(), classes as i64).min_dim(2);
        let last = coordinates.mask_fill(positive.clone().bool_not(), 0).max_dim(2);
        let choice = first.clone().mask_where(first.equal_elem(classes as i64), last);
        let valid = positive.int().sum_dim(2).greater_elem(0).bool_and(uniform.clone().is_finite())
            .bool_and(uniform.clone().greater_equal_elem(0.0)).bool_and(uniform.clone().lower_elem(1.0));
        let mass = probability.clone().gather(2, choice.clone());
        let before = (cumulative - probability).gather(2, choice.clone());
        let residual = ((uniform - before) / mass.mask_fill(valid.clone().bool_not(), 1.0)).clamp(0.0, 1.0 - f32::EPSILON);
        (choice, valid, residual)
    }

    // Fetch every live output before inspecting shape/dtype/value. Ordinary
    // cases retain all outputs; liveness cases drop selected outputs before
    // any fetch, just as production plain categorical drops its remainder.
    fn execute_fused_case(probability: Tensor<3>, uniform: Tensor<3>, residual: bool, live: u8, context: &str) {
        let inspector = FusionInspector::install(StreamId::current());
        assert!(probability.clone().try_into_primitive::<Fusion<CubeBackend>>().is_ok(),
            "admission requires the actual fused Cube backend");
        let [batch, queries, _] = probability.dims();
        let (choice, valid, remainder) = categorical(probability.clone(), uniform.clone(), residual);
        let choice = if live & 1 != 0 { Some(choice) } else { drop(choice); None };
        let valid = if live & 2 != 0 { Some(valid) } else { drop(valid); None };
        let remainder = if live & 4 != 0 { Some(remainder) } else { drop(remainder); None };
        let actual_choice = choice.map(|value| value.to_data());
        let actual_valid = valid.map(|value| value.to_data());
        let actual_remainder = remainder.map(|value| value.to_data());
        probability.device().sync().unwrap();
        let executed_scan = inspector.drain().into_iter().flat_map(|report| report.blocks)
            .flat_map(|block| block.operations)
            .any(|operation| matches!(operation, OperationIr::Custom(op) if op.id == "categorical_scan"));
        if batch > 0 && queries > 0 && (live & 3 != 0 || (residual && live & 4 != 0)) {
            assert!(executed_scan, "production categorical_scan custom IR must execute: {context}");
        }
        drop(inspector);
        let expected = tensor_reference(probability, uniform);
        if let Some(actual) = actual_choice {
            assert_eq!(actual.shape().as_slice(), &[batch, queries, 1], "{context}");
            assert_eq!(actual.dtype(), DType::I32, "{context}");
            assert_eq!(actual.try_to_vec_as::<i32>().unwrap(), expected.0.to_data().try_to_vec_as::<i32>().unwrap(), "{context}");
        }
        if let Some(actual) = actual_valid {
            let expected = expected.1.to_data();
            assert_eq!(actual.shape().as_slice(), &[batch, queries, 1], "{context}");
            assert_eq!(actual.dtype(), expected.dtype(), "validity must use the device boolean store: {context}");
            assert_eq!(actual.try_to_vec_as::<bool>().unwrap(), expected.try_to_vec_as::<bool>().unwrap(), "{context}");
        }
        if let Some(actual) = actual_remainder {
            assert_eq!(actual.shape().as_slice(), &[batch, queries, if residual { 1 } else { 0 }], "{context}");
            assert_eq!(actual.dtype(), DType::F32, "{context}");
            let values = |data: &TensorData| data.try_to_vec_as::<f32>().unwrap().into_iter().map(bits).collect::<Vec<_>>();
            if residual { assert_eq!(values(&actual), values(&expected.2.to_data()), "{context}"); }
            else { assert!(values(&actual).is_empty(), "{context}"); }
        }
    }

    fn categorical_admission_body(device: &Device) {
        for classes in [1, 3, 64, 769, 942] { for layout in 0..3 {
            // Batch the edge cases so the opt-in gate remains a small fixture.
            let shape = [7, 6, classes];
            let probabilities: Vec<_> = (0..42 * classes).map(|index| {
                let column = index % classes;
                match index / (6 * classes) {
                    0 => if column % 7 == 0 { 0.0 } else { (((index * 17 % 101) as f32 - 50.0) / 13.0).exp() },
                    1 => 0.0,
                    2 => if column == 0 { f32::NAN } else { 0.2 },
                    3 => if column == 0 { f32::INFINITY } else { 0.2 },
                    4 => if column == 0 { 0.25 } else if column == classes - 1 { 0.75 } else { 0.0 },
                    5 => f32::MAX,
                    _ => if column == 0 { f32::from_bits(1) } else { f32::from_bits(2) },
                }
            }).collect();
            let probability = match layout {
                1 => {
                    let mut padded = vec![f32::NAN; classes * 7 * 7];
                    for b in 0..7 { for q in 0..6 { for column in 0..classes {
                        padded[(column * 7 + q) * 7 + b] = probabilities[(b * 6 + q) * classes + column];
                    }}}
                    Tensor::<3>::from_data(TensorData::new(padded, [classes, 7, 7]), device)
                        .swap_dims(0, 2).slice([0..7, 0..6])
                }
                2 => Tensor::<3>::from_data(TensorData::new(probabilities, shape), device)
                    .slice([0..7, 0..1]).expand(shape),
                _ => Tensor::<3>::from_data(TensorData::new(probabilities, shape), device),
            };
            for variant in 0..3 {
                let uniform = if variant == 2 { probability.clone().slice([0..7, 0..6, 0..1]) }
                    else {
                        let choices = if variant == 0 { [0.0f32, 0.99, -0.0, 1.0, f32::NAN, f32::INFINITY] }
                            else { [-f32::from_bits(1), f32::from_bits(1.0f32.to_bits() + 1),
                                f32::NEG_INFINITY, f32::from_bits(1), f32::MAX, f32::from_bits(1.0f32.to_bits() - 1)] };
                        Tensor::<3>::from_data(TensorData::new((0..42).map(|index| choices[index % 6]).collect::<Vec<_>>(),
                            [7, 6, 1]), device)
                    };
                for residual in [false, true] {
                    execute_fused_case(probability.clone(), uniform.clone(), residual, 7,
                        &format!("classes={classes}, layout={layout}, variant={variant}, residual={residual}"));
                }
            }
        }}
        // The custom operation still runs through Fusion when its dispatch is
        // empty; materialize all three outputs to check the backend rank too.
        for shape in [[2, 0, 3], [0, 2, 3]] { for residual in [false, true] {
            execute_fused_case(Tensor::zeros(shape, device), Tensor::zeros([shape[0], shape[1], 1], device),
                residual, 7, &format!("empty={shape:?}, residual={residual}"));
        }}
        // Keep mask/scale producers lazy until the production custom op is
        // consumed. This admits all-masked and sparse-support fusion graphs,
        // not only host-uploaded zero/sparse probability arrays.
        for masked_all in [false, true] { for residual in [false, true] {
            let shape = [2, 3, 3];
            let mask = Tensor::<3, Bool>::from_data(TensorData::new((0..18).map(|index|
                masked_all || index % 3 != 1).collect::<Vec<_>>(), shape), device);
            let probability = Tensor::<3>::ones(shape, device).mul_scalar(0.5).mask_fill(mask, 0.0);
            let uniform = Tensor::<3>::from_data(TensorData::new(
                vec![0.0f32, 0.25, 0.5, 0.75, f32::NAN, 1.0], [2, 3, 1]), device);
            execute_fused_case(probability, uniform, residual, 7,
                &format!("masked_all={masked_all}, residual={residual}"));
        }}
        for residual in [false, true] { for live in [1u8, 2, 3, 4, 5, 6] {
            let probability = Tensor::<3>::from_data(TensorData::new(
                vec![0.25f32, 0.0, 0.75, 0.0, 0.0, 0.0], [1, 2, 3]), device);
            let uniform = Tensor::<3>::from_data(TensorData::new(vec![0.25f32, 0.95], [1, 2, 1]), device);
            execute_fused_case(probability, uniform, residual, live,
                &format!("live_outputs={live}, residual={residual}"));
        }}
    }

    #[test]
    fn circuit_categorical_scan_cuda_admission_body_cpu() {
        categorical_admission_body(&Device::cpu());
    }

    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn circuit_categorical_scan_matches_tensor_prefix_bits_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        categorical_admission_body(&dre_core::gpu_device());
    }
}
