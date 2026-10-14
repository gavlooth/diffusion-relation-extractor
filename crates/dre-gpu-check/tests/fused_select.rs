//! The production CUDA700 graph fused selects of six document gradients with
//! index lengths 1 and 7. The singleton index must broadcast, not read past its buffer.
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp};
use dre_core::gpu_device;

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.cast(DType::F32).into_data().try_to_vec().unwrap()
}

#[test]
fn gpu_fused_select_mixed_singleton_indices() {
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
fn gpu_fused_select_backward_document_accumulation() {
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
fn gpu_fused_select_packed_shape_axes() {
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
