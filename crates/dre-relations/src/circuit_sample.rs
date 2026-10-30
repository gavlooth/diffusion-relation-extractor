//! Exact inverse-CDF draws without materializing every cumulative prefix.
//!
//! Burn's current cumulative kernel recomputes each ascending FP32 prefix. A
//! single lane per draw visits those same additions once, in the same order.
//! Probabilities are computed by the caller's existing `exp` operation, so this
//! does not fuse/reassociate exponentiation or change its materialization.
use burn::backend::{Backend, TensorMetadata, backend_extension,
    fusion::custom::TensorSpec, ops::{FloatTensorOps, IntTensorOps},
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Int, Shape, Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;

fn output_meta(probability: &TensorSpec, _uniform: &TensorSpec, residual: &bool)
    -> (TensorSpec, TensorSpec, TensorSpec) {
    let shape = Shape::new([probability.shape[0], probability.shape[1], 1]);
    (TensorSpec::new(shape.clone(), DType::I32),
        TensorSpec::new(shape.clone(), DType::I32),
        TensorSpec::new(if *residual { shape } else { Shape::new([0]) }, DType::F32))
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
        let valid = Self::int_empty(shape.clone(), &probability.device, DType::I32.into());
        let remainder = Self::float_empty(if residual { shape } else { Shape::new([0]) },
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
    let remainder = if residual { Tensor::<3>::from_dispatch(remainder) }
        else { Tensor::<1>::from_dispatch(remainder).reshape([batch, queries, 0]) };
    // Boolean binary kernels do not promote U8/U32 storage. This comparison
    // produces the device's configured bool dtype, matching the old tensor
    // comparisons and the masks with which sampling combines validity.
    let valid = Tensor::<3, Int>::from_dispatch(valid).greater_elem(0);
    (Tensor::from_dispatch(choice), valid, remainder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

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

    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn circuit_categorical_scan_matches_tensor_prefix_bits_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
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
                    Tensor::<3>::from_data(TensorData::new(padded, [classes, 7, 7]), &device)
                        .swap_dims(0, 2).slice([0..7, 0..6])
                }
                2 => Tensor::<3>::from_data(TensorData::new(probabilities, shape), &device)
                    .slice([0..7, 0..1]).expand(shape),
                _ => Tensor::<3>::from_data(TensorData::new(probabilities, shape), &device),
            };
            for variant in 0..3 {
                let uniform = if variant == 2 { probability.clone().slice([0..7, 0..6, 0..1]) }
                    else {
                        let choices = if variant == 0 { [0.0f32, 0.99, -0.0, 1.0, f32::NAN, f32::INFINITY] }
                            else { [-f32::from_bits(1), f32::from_bits(1.0f32.to_bits() + 1),
                                f32::NEG_INFINITY, f32::from_bits(1), f32::MAX, f32::from_bits(1.0f32.to_bits() - 1)] };
                        Tensor::<3>::from_data(TensorData::new((0..42).map(|index| choices[index % 6]).collect::<Vec<_>>(),
                            [7, 6, 1]), &device)
                    };
                let expected = tensor_reference(probability.clone(), uniform.clone());
                for residual in [false, true] {
                    let actual = categorical(probability.clone(), uniform.clone(), residual);
                    assert_eq!(actual.0.to_data().try_to_vec_as::<i32>().unwrap(), expected.0.to_data().try_to_vec_as::<i32>().unwrap(),
                        "classes={classes}, layout={layout}, variant={variant}");
                    assert_eq!(actual.1.dtype(), expected.1.dtype(), "validity must use the device boolean store");
                    assert_eq!(actual.1.to_data().try_to_vec_as::<bool>().unwrap(), expected.1.to_data().try_to_vec_as::<bool>().unwrap());
                    if residual {
                        let values = |tensor: &Tensor<3>| tensor.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(bits).collect::<Vec<_>>();
                        assert_eq!(values(&actual.2), values(&expected.2), "classes={classes}, layout={layout}, variant={variant}");
                    } else { assert_eq!(actual.2.dims(), [7, 6, 0]); }
                }
            }
        }}
    }
}
