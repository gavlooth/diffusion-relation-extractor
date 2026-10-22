//! The production CUDA700 graph fused selects of six document gradients with
//! index lengths 1 and 7. The singleton index must broadcast, not read past its buffer.
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp};
use dre_core::gpu_device;
use burn::backend::{Backend, backend_extension, tensor::IntTensor, wgpu::{CubeBackend, CubeTensor}};

// Public slice/reshape operations currently materialize these views. Construct the legal
// rank-one stride-two view through the same extension boundary used by model kernels.
#[backend_extension(Cube, Fusion)]
trait StridedIndexViewOps: Backend {
    #[fusion(dtype = input, shape = Shape::new([input[0] / 2]))]
    fn every_other_index(input: IntTensor<Self>) -> IntTensor<Self>;
}

impl StridedIndexViewOps for CubeBackend {
    fn every_other_index(mut input: CubeTensor) -> CubeTensor {
        let length = input.meta.shape()[0];
        assert_eq!(length % 2, 0);
        input.meta.shape = Shape::new([length / 2]);
        input.meta.strides[0] *= 2;
        input
    }
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.cast(DType::F32).into_data().try_to_vec().unwrap()
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_fused_select_mixed_singleton_indices() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let a = Tensor::<1>::from_floats([1., 2., 3., 4., 5., 6.], &device);
    let b = Tensor::<1>::from_floats([-1., -2., -3., -4., -5., -6.], &device);
    let one = Tensor::<1, Int>::from_ints([3], &device);
    let many = Tensor::<1, Int>::from_ints([0, 5, 1, 4, 2, 3, 0], &device);
    // Register all four before materialization: reference output grows from 1 to 7.
    let outputs = [a.clone().select(0, one.clone()), b.clone().select(0, one),
        a.select(0, many.clone()), b.select(0, many)];
    let expected = [vec![4.], vec![-4.], vec![1., 6., 2., 5., 3., 4., 1.], vec![-1., -6., -2., -5., -3., -4., -1.]];
    for (output, expected) in outputs.into_iter().zip(expected) {
        assert_eq!(values(output), expected);
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_fused_select_backward_document_accumulation() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let one = Tensor::<1, Int>::from_ints([3], &device);
    let many = Tensor::<1, Int>::from_ints([0, 5, 1, 4, 2, 3, 0], &device);
    let a_one = Tensor::<1>::from_floats([0.25], &device).require_grad();
    let b_one = Tensor::<1>::from_floats([0.75], &device).require_grad();
    let a_many = Tensor::<1>::from_floats([1., 2., 3., 4., 5., 6., 7.], &device).require_grad();
    let b_many = Tensor::<1>::from_floats([7., 6., 5., 4., 3., 2., 1.], &device).require_grad();
    let accumulate = |single: Tensor<1>, multiple: Tensor<1>| {
        Tensor::<1>::zeros([6], &device)
            .select_assign(0, one.clone(), single, IndexingUpdateOp::Add)
            .select_assign(0, many.clone(), multiple, IndexingUpdateOp::Add)
    };
    let a = accumulate(a_one.clone(), a_many.clone());
    let b = accumulate(b_one.clone(), b_many.clone());
    let wa = Tensor::<1>::from_floats([1., 2., 3., 4., 5., 6.], &device);
    let wb = Tensor::<1>::from_floats([-1., -2., -3., -4., -5., -6.], &device);
    let grads = ((a * wa).sum() + (b * wb).sum()).backward();
    for (gradient, expected) in [
        (a_one.grad(&grads).unwrap(), vec![4.]),
        (b_one.grad(&grads).unwrap(), vec![-4.]),
        (a_many.grad(&grads).unwrap(), vec![1., 6., 2., 5., 3., 4., 1.]),
        (b_many.grad(&grads).unwrap(), vec![-1., -6., -2., -5., -3., -4., -1.]),
    ] { assert_eq!(values(gradient), expected); }
}

fn selected_reference(source: &[f32], shape: [usize; 3], dim: usize, indices: &[usize]) -> Vec<f32> {
    let mut output_shape = shape;
    output_shape[dim] = indices.len();
    (0..output_shape.iter().product()).map(|flat| {
        let mut coordinates = [flat / (output_shape[1] * output_shape[2]),
            flat / output_shape[2] % output_shape[1], flat % output_shape[2]];
        coordinates[dim] = indices[coordinates[dim]];
        source[(coordinates[0] * shape[1] + coordinates[1]) * shape[2] + coordinates[2]]
    }).collect()
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_fused_select_packed_shape_axes() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    // Actual pilot dimensions B=2,T=512; M=11 and E=89 also exercise the
    // last/nonlast-axis paths and CUDA's pitched rows with a six-element axis.
    let shape = [2, 512, 6];
    let data: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| i as f32 / 16.0).collect();
    let negative: Vec<f32> = data.iter().map(|x| -*x).collect();
    for (dim, count) in [(0, 7), (1, 11), (2, 89)] {
        let single = vec![shape[dim] - 1];
        let multiple: Vec<_> = (0..count).map(|i| i % shape[dim]).collect();
        let upload = |indices: &[usize]| Tensor::<1, Int>::from_data(
            TensorData::new(indices.iter().map(|i| *i as i32).collect::<Vec<_>>(), [indices.len()]), &device);
        let a = Tensor::<3>::from_data(TensorData::new(data.clone(), shape), &device);
        let b = Tensor::<3>::from_data(TensorData::new(negative.clone(), shape), &device);
        let one = upload(&single);
        let many = upload(&multiple);
        let outputs = [a.clone().select(dim, one.clone()), b.clone().select(dim, one),
            a.select(dim, many.clone()), b.select(dim, many)];
        let expected = [selected_reference(&data, shape, dim, &single), selected_reference(&negative, shape, dim, &single),
            selected_reference(&data, shape, dim, &multiple), selected_reference(&negative, shape, dim, &multiple)];
        for (output_index, (output, expected)) in outputs.into_iter().zip(expected).enumerate() {
            let actual = values(output);
            assert_eq!(actual.len(), expected.len(), "axis {dim}, output {output_index}");
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual, expected, "axis {dim}, count {count}, output {output_index}, flat index {index}");
            }
        }
    }
}

/// Compare the fused graph with CubeBackend operations, which bypass Fusion entirely.
fn check_strided_indices(expanded: bool) {
    use burn::backend::{
        ops::{FloatTensorOps, IntTensorOps},
        wgpu::CubeBackend,
    };
    use burn_cubecl::ops::into_data_sync;

    let device = gpu_device();
    let raw_device = device.as_dispatch().clone();
    let burn::backend::DispatchDevice::Cube(raw_device) = raw_device else {
        panic!("select regression requires a CubeCL GPU");
    };
    let shape = [2, 6, 8];
    let data: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| i as f32).collect();
    for dim in 0..3 {
        let count = if expanded { 1024 } else { 7 };
        let logical: Vec<usize> = (0..count)
            .map(|i| if expanded { shape[dim] - 1 } else { (i * 3 + 1) % shape[dim] })
            .collect();
        let (indices, raw_indices) = if expanded {
            let values = TensorData::new(vec![logical[0] as i32], [1]);
            (
                Tensor::<1, Int>::from_data(values.clone(), &device).expand([count]),
                CubeBackend::int_expand(CubeBackend::int_from_data(values, &raw_device), Shape::new([count])),
            )
        } else {
            // Interleaved entries differ to expose accidental stride-one reads.
            let storage: Vec<i32> = logical.iter()
                .flat_map(|&index| [index as i32, ((index + 1) % shape[dim]) as i32])
                .collect();
            let values = TensorData::new(storage, [count * 2]);
            let raw = CubeBackend::every_other_index(CubeBackend::int_from_data(values.clone(), &raw_device));
            let tensor = Tensor::<1, Int>::from_data(values, &device);
            let indices = Tensor::from_dispatch(
                <burn::backend::Dispatch as StridedIndexViewOps>::every_other_index(tensor.into_dispatch()),
            );
            (
                indices,
                raw,
            )
        };
        let stride = raw_indices.meta.strides()[0];
        assert!(if expanded { stride == 0 } else { stride > 1 }, "index view stride: {stride}");
        let source = Tensor::<3>::from_data(TensorData::new(data.clone(), shape), &device);
        let actual = values(source.select(dim, indices) + 1.0);
        let raw_source = CubeBackend::float_from_data(TensorData::new(data.clone(), shape), &raw_device);
        let selected = CubeBackend::float_select(raw_source, dim, raw_indices);
        let expected: Vec<f32> = into_data_sync(CubeBackend::float_add_scalar(selected, 1.0.into()))
            .try_to_vec().unwrap();
        let exact: Vec<f32> = selected_reference(&data, shape, dim, &logical)
            .into_iter().map(|value| value + 1.0).collect();
        assert_eq!(expected, exact, "unfused reference, axis {dim}");
        assert_eq!(actual, expected, "expanded={expanded}, axis {dim}");
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_fused_select_expanded_zero_stride_indices() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check_strided_indices(true);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_fused_select_nonunit_stride_indices() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check_strided_indices(false);
}
