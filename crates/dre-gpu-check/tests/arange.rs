//! CUDA range and tensor-layout values, gradients, and deferred scalar ownership.
use std::{ops::Range, panic::{AssertUnwindSafe, catch_unwind}};
use burn::{prelude::*, tensor::DType};
use burn::backend::{DispatchDevice, ops::IntTensorOps, wgpu::CubeBackend};
use dre_core::gpu_device;

fn cases() -> Vec<(Range<i64>, usize, Vec<i64>)> {
    let low = i64::MIN;
    let high = i64::MAX;
    let wide = 1i64 << 40;
    let boundary = i32::MAX as i64;
    vec![
        (0..0, 1, vec![]),
        (9..-3, 2, vec![]),
        (-9..9, 4, vec![-9, -5, -1, 3, 7]),
        (5..17, 3, vec![5, 8, 11, 14]),
        (low..low + 7, 3, vec![low, low + 3, low + 6]),
        (high - 7..high, 3, vec![high - 7, high - 4, high - 1]),
        (-wide..-wide + 11, 5, vec![-wide, -wide + 5, -wide + 10]),
        (wide..wide + 11, 5, vec![wide, wide + 5, wide + 10]),
        (low..1, 1usize << 63, vec![low, 0]),
        (low..high, usize::MAX, vec![low]),
        (-5..8, usize::MAX, vec![-5]),
        (boundary - 1..boundary + 3, 1, vec![boundary - 1, boundary, boundary + 1, boundary + 2]),
        (0..8193, 1, (0..8193).collect()),
        // Equal-shaped deferred operations must keep their distinct scalar values.
        (-3..2, 1, vec![-3, -2, -1, 0, 1]),
        (11..16, 1, vec![11, 12, 13, 14, 15]),
    ]
}

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn gpu_integer_arange_exact_boundaries_and_direct_creation() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    assert_eq!(usize::BITS, 64, "production CUDA range contract uses a 64-bit host");
    let base = gpu_device();
    let DispatchDevice::Cube(raw_device) = base.as_dispatch().clone() else {
        panic!("integer range regression requires CUDA");
    };
    for device in [base.clone(), base.autodiff()] {
        for dtype in [DType::I32, DType::I64] {
            let cases = cases();
            let pending: Vec<_> = cases.iter().map(|(range, step, _)|
                Tensor::<1, Int>::arange_step(range.clone(), *step, (&device, dtype))
            ).collect();
            for (tensor, (range, step, expected)) in pending.into_iter().zip(&cases) {
                assert_eq!(tensor.dims(), [expected.len()]);
                assert_eq!(tensor.dtype(), dtype);
                assert_eq!(tensor.device(), device);
                let expected: Vec<i64> = expected.iter().map(|&v|
                    if dtype == DType::I32 { v as i32 as i64 } else { v }).collect();
                let actual = tensor.into_data().try_to_vec_as::<i64>().unwrap();
                assert_eq!(actual, expected, "fused {range:?}, step={step}, dtype={dtype:?}");
                let native = CubeBackend::int_arange_step(range.clone(), *step, &raw_device, dtype.into());
                let actual = burn_cubecl::ops::into_data_sync(native).try_to_vec_as::<i64>().unwrap();
                assert_eq!(actual, expected, "native {range:?}, step={step}, dtype={dtype:?}");
            }
            // The ordinary arange entrypoint delegates to the same positive-step operation.
            assert_eq!(Tensor::<1, Int>::arange(-2..3, (&device, dtype)).into_data()
                .try_to_vec_as::<i64>().unwrap(), vec![-2, -1, 0, 1, 2]);
            device.sync().unwrap();
        }
        for range in [0..0, 4..-2, -2..4] {
            assert!(catch_unwind(AssertUnwindSafe(||
                Tensor::<1, Int>::arange_step(range.clone(), 0, &device))).is_err(),
                "zero step must panic even for empty ranges");
            assert!(catch_unwind(AssertUnwindSafe(||
                CubeBackend::int_arange_step(range.clone(), 0, &raw_device, DType::I64.into()))).is_err());
        }
    }
}

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn gpu_elementwise_layout_values_and_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    // Identical arithmetic graphs use transposed, sliced storage with different
    // shapes, offsets, row strides, and partial final workgroups. Repeat the first
    // layout after the others so cached execution must retain current metadata.
    let layouts: [(usize, usize, usize, usize, usize, usize); 5] = [
        (5, 8, 1, 4, 12, 20),
        (7, 8, 3, 8, 16, 24),
        (9, 12, 2, 4, 20, 24),
        (6, 12, 1, 8, 24, 28),
        (5, 8, 1, 4, 12, 20),
    ];
    for (layout_index, (rows, columns, row_start, column_start, storage_rows, storage_columns)) in layouts.into_iter().enumerate() {
        let data: Vec<f32> = (0..storage_rows * storage_columns)
            .map(|index| ((index as f64 * 0.137).sin() * 0.3) as f32).collect();
        let gains: Vec<f32> = (0..columns).map(|column| 0.7 + column as f32 * 0.02).collect();
        let biases: Vec<f32> = (0..columns).map(|column| -0.02 + column as f32 * 0.001).collect();
        let coefficients: Vec<f32> = (0..rows).flat_map(|row| (0..columns)
            .map(move |column| 0.2 + (row + 1) as f32 * 0.01 + column as f32 * 0.02)).collect();
        let storage = Tensor::<2>::from_data(TensorData::new(data.clone(),
            [storage_columns, storage_rows]), &device).require_grad();
        let gain = Tensor::<1>::from_data(TensorData::new(gains.clone(), [columns]), &device).require_grad();
        let bias = Tensor::<1>::from_data(TensorData::new(biases.clone(), [columns]), &device).require_grad();
        let input = storage.clone().swap_dims(0, 1).slice([
            row_start..row_start + rows, column_start..column_start + columns]);
        let mut output = input.clone() * gain.clone().reshape([1, columns])
            + bias.clone().reshape([1, columns]);
        // Holding the same intermediate on alternating passes changes storage
        // alias eligibility without changing the arithmetic graph.
        let shadow = (layout_index % 2 == 1).then(|| output.clone());
        for _ in 0..12 {
            output = output.clone() * 0.75
                + (output * 0.125 + input.clone() * 0.25).tanh();
        }
        // Materialize before the terminal reduction: this exercises standalone
        // elementwise execution, not only a reduce kernel's fused prefix.
        let observed = output.clone().inner().into_data().try_to_vec_as::<f32>().unwrap();
        let coefficient = Tensor::<2>::from_data(TensorData::new(coefficients.clone(), [rows, columns]), &device);
        let gradients = (output * coefficient).sum().backward();
        let storage_gradient = storage.grad(&gradients).expect("strided source gradient")
            .into_data().try_to_vec_as::<f32>().unwrap();
        let gain_gradient = gain.grad(&gradients).expect("broadcast gain gradient")
            .into_data().try_to_vec_as::<f32>().unwrap();
        let bias_gradient = bias.grad(&gradients).expect("broadcast bias gradient")
            .into_data().try_to_vec_as::<f32>().unwrap();

        // Independent scalar calculus oracle; no CPU tensor/model execution.
        let mut expected_storage = vec![0.0f64; data.len()];
        let mut expected_gain = vec![0.0f64; columns];
        let mut expected_bias = vec![0.0f64; columns];
        let close = |actual: f32, expected: f64| {
            assert!(actual.is_finite());
            assert!((f64::from(actual) - expected).abs() <= 5e-5 * (1.0 + expected.abs()),
                "{actual} != {expected}; layout={rows}x{columns}, stride={storage_rows}");
        };
        let shadow = shadow.map(|value| value.inner().into_data().try_to_vec_as::<f32>().unwrap());
        for row in 0..rows { for column in 0..columns {
            let physical = (column_start + column) * storage_rows + row_start + row;
            let x = f64::from(data[physical]); let g = f64::from(gains[column]);
            let mut value = x * g + f64::from(biases[column]);
            if let Some(shadow) = &shadow { close(shadow[row * columns + column], value); }
            let (mut dx, mut dg, mut db) = (g, x, 1.0);
            for _ in 0..12 {
                let t = (value * 0.125 + x * 0.25).tanh();
                let slope = 1.0 - t * t;
                let recurrent = 0.75 + slope * 0.125;
                dx = recurrent * dx + slope * 0.25;
                dg *= recurrent; db *= recurrent;
                value = value * 0.75 + t;
            }
            let position = row * columns + column;
            close(observed[position], value);
            let weight = f64::from(coefficients[position]);
            expected_storage[physical] = dx * weight;
            expected_gain[column] += dg * weight; expected_bias[column] += db * weight;
        }}
        for (&actual, &expected) in storage_gradient.iter().zip(&expected_storage) { close(actual, expected); }
        for (&actual, &expected) in gain_gradient.iter().zip(&expected_gain) { close(actual, expected); }
        for (&actual, &expected) in bias_gradient.iter().zip(&expected_bias) { close(actual, expected); }
        assert!(storage_gradient.iter().any(|value| value.abs() > 0.01));
        assert!(gain_gradient.iter().any(|value| value.abs() > 0.001));
        assert!(bias_gradient.iter().all(|value| value.abs() > 0.1));
        device.sync().unwrap();
    }
}
