//! Exact CUDA integer range values, boundaries and deferred scalar ownership.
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
