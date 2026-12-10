//! CPU semantics and opt-in CUDA coverage for deterministic indexed addition.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;

fn data<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec_as().unwrap()
}

fn indices(values: &[usize], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(values.iter().map(|&v| v as i32).collect::<Vec<_>>(), [values.len()]), device)
}

fn coordinate(flat: usize, shape: [usize; 3]) -> [usize; 3] {
    [flat / (shape[1] * shape[2]), flat / shape[2] % shape[1], flat % shape[2]]
}

fn flat(coordinate: [usize; 3], shape: [usize; 3]) -> usize {
    (coordinate[0] * shape[1] + coordinate[1]) * shape[2] + coordinate[2]
}

fn values_and_gradients(device: &Device) {
    // Small non-index extents keep the narrow implementations; extents >=32 use
    // destination segments. Select's adjoint must follow the same dispatch.
    for (shape, axis, count) in [([2, 19, 3], 1, 4099), ([2, 19, 3], 0, 1025),
        ([2, 19, 3], 2, 1025), ([1, 992, 1], 1, 8197), ([1, 942 * 942, 1], 1, 8197),
        ([2, 70_000, 3], 1, 8197), ([1, 992, 1], 1, 4096), ([1, 942 * 942, 1], 1, 4096),
        ([19, 32, 1], 0, 4096), ([2, 19, 17], 1, 1025), ([8, 4, 19], 2, 2048),
        ([19, 512, 1], 0, 4099)] {
        let length = shape.iter().product::<usize>();
        let selected: Vec<_> = (0..count).map(|i| if i % 3 == 0 { 0 } else { (i * 37 + 7) % shape[axis] }).collect();
        let index = indices(&selected, device);
        let mut value_shape = shape;
        value_shape[axis] = count;
        let initial: Vec<_> = (0..length).map(|i| (i % 13) as f32 / 16.0).collect();
        let values: Vec<_> = (0..value_shape.iter().product::<usize>()).map(|i| (i % 17) as f32 / 16.0 - 0.5).collect();
        let weights: Vec<_> = (0..length).map(|i| (i % 7) as f32 / 4.0 - 0.75).collect();
        let source = Tensor::<3>::from_data(TensorData::new(initial.clone(), shape), device).require_grad();
        let updates = Tensor::<3>::from_data(TensorData::new(values.clone(), value_shape), device).require_grad();
        let alias = source.clone();
        let result = source.clone().select_assign(axis, index.clone(), updates.clone(), IndexingUpdateOp::Add);
        let mut expected = initial.clone();
        let mut expected_updates_grad = Vec::with_capacity(values.len());
        for (i, &value) in values.iter().enumerate() {
            let mut c = coordinate(i, value_shape);
            c[axis] = selected[c[axis]];
            let target = flat(c, shape);
            expected[target] += value;
            expected_updates_grad.push(weights[target]);
        }
        assert_eq!(data(result.clone()), expected, "shape {shape:?}, axis {axis}");
        assert_eq!(data(alias), initial, "copy-on-write must retain the source");
        let grads = (result * Tensor::from_data(TensorData::new(weights.clone(), shape), device)).sum().backward();
        assert_eq!(data(source.grad(&grads).unwrap()), weights);
        assert_eq!(data(updates.grad(&grads).unwrap()), expected_updates_grad);

        // Select's adjoint calls additive select_assign, including the large C*C vector.
        let source = Tensor::<3>::from_data(TensorData::new(initial, shape), device).require_grad();
        let picked = source.clone().select(axis, index);
        let mut expected = vec![0.0f32; length];
        let mut expected_picked = Vec::with_capacity(values.len());
        for (i, &weight) in values.iter().enumerate() {
            let mut c = coordinate(i, value_shape);
            c[axis] = selected[c[axis]];
            let target = flat(c, shape);
            expected[target] += weight;
            expected_picked.push((target % 13) as f32 / 16.0);
        }
        assert_eq!(data(picked.clone()), expected_picked);
        let grads = (picked * Tensor::from_data(TensorData::new(values, value_shape), device)).sum().backward();
        assert_eq!(data(source.grad(&grads).unwrap()), expected);
    }

    // Noncontiguous value/source views, including a non-last selected axis.
    let source = Tensor::<3>::from_data(TensorData::new((0..114).map(|i| i as f32 / 16.0).collect::<Vec<_>>(), [2, 19, 3]), device)
        .swap_dims(0, 2).require_grad();
    let selected: Vec<_> = (0..4099).map(|i| i % 19).collect();
    let values = Tensor::<3>::ones([2, 4099, 3], device).swap_dims(0, 2).require_grad();
    let result = source.clone().select_assign(1, indices(&selected, device), values.clone(), IndexingUpdateOp::Add);
    let mut expected = data(source.clone());
    for a in 0..3 { for &j in &selected { for c in 0..2 { expected[(a * 19 + j) * 2 + c] += 1.0; } } }
    assert_eq!(data(result.clone()), expected);
    let grads = result.sum().backward();
    assert!(data(source.grad(&grads).unwrap()).iter().all(|&v| v == 1.0));
    assert!(data(values.grad(&grads).unwrap()).iter().all(|&v| v == 1.0));

    // Expanded indices retain a single physical index (stride zero). Exercise both layouts.
    for length in [992, 942 * 942] {
        let source = Tensor::<1>::ones([length], device).require_grad();
        let index = Tensor::<1, Int>::from_ints([7], device).expand([8197]);
        let updates = Tensor::<1>::ones([8197], device).require_grad();
        let result = source.clone().select_assign(0, index.clone(), updates.clone(), IndexingUpdateOp::Add);
        let mut expected = vec![1.0; length]; expected[7] += 8197.0;
        assert_eq!(data(result.clone()), expected);
        let grads = result.sum().backward();
        assert!(data(source.grad(&grads).unwrap()).iter().all(|&v| v == 1.0));
        assert!(data(updates.grad(&grads).unwrap()).iter().all(|&v| v == 1.0));
        let grads = source.clone().select(0, index).sum().backward();
        let mut expected = vec![0.0; length]; expected[7] = 8197.0;
        assert_eq!(data(source.grad(&grads).unwrap()), expected);
    }

    // Gather has a different adjoint (scatter), not select_assign. Keep its existing
    // repeated-index value/gradient behavior covered while changing select's adjoint.
    let source = Tensor::<2>::from_data(TensorData::new((0..57).map(|i| i as f32).collect::<Vec<_>>(), [3, 19]), device).require_grad();
    let index: Vec<_> = (0..3 * 4099).map(|i| (i % 19) as i32).collect();
    let picked = source.clone().gather(1, Tensor::from_data(TensorData::new(index.clone(), [3, 4099]), device));
    let expected: Vec<_> = index.iter().enumerate().map(|(i, &j)| (i / 4099 * 19 + j as usize) as f32).collect();
    assert_eq!(data(picked.clone()), expected);
    let grads = picked.sum().backward();
    let mut expected = vec![0.0; 57];
    for (i, &j) in index.iter().enumerate() { expected[i / 4099 * 19 + j as usize] += 1.0; }
    assert_eq!(data(source.grad(&grads).unwrap()), expected);
}

fn zero_other_coordinates(device: &Device) {
    let selected: Vec<_> = (0..4099).map(|i| i % 19).collect();
    for shape in [[0, 19, 3], [2, 19, 0]] {
        let mut value_shape = shape; value_shape[1] = selected.len();
        let source = Tensor::<3>::from_data(TensorData::new(Vec::<f32>::new(), shape), device);
        let values = Tensor::<3>::from_data(TensorData::new(Vec::<f32>::new(), value_shape), device);
        let result = source.select_assign(1, indices(&selected, device), values, IndexingUpdateOp::Add);
        assert_eq!(result.dims(), shape);
        assert!(data(result).is_empty());
    }
}

#[cfg(feature = "cuda")]
fn strided_in_place_destination(device: &Device) {
    use burn::backend::{ops::{FloatTensorOps, IntTensorOps}, wgpu::CubeBackend, DispatchDevice};
    let DispatchDevice::Cube(raw_device) = device.as_dispatch().clone() else {
        panic!("strided destination regression requires a CubeCL GPU");
    };
    // Public views can materialize or retain aliases; the direct backend operation lets
    // this test assert exclusive ownership and the actual noncontiguous destination strides.
    for (axis_length, count, first, last) in [(19, 4096, 2, 3), (70_000, 8197, 2, 3),
        (19, 4096, 4, 8), (4096, 1025, 16, 32)] {
        let storage: Vec<_> = (0..first * last * axis_length).map(|i| i as f32 / 16.0).collect();
        let source = CubeBackend::float_from_data(TensorData::new(storage, [last, axis_length, first]), &raw_device);
        let source = CubeBackend::float_swap_dims(source, 0, 2);
        assert!(source.can_mut(), "destination must have exclusive ownership");
        assert!(source.is_nonoverlapping());
        let strides = source.meta.strides().clone();
        assert!(strides[0] < strides[2], "destination must remain transposed");
        let selected: Vec<_> = (0..count).map(|i| if i % 3 == 0 { 0 } else { (i * 37 + 7) % axis_length }).collect();
        let index = CubeBackend::int_from_data(TensorData::new(selected.iter().map(|&i| i as i32).collect::<Vec<_>>(), [count]), &raw_device);
        let values = CubeBackend::float_from_data(TensorData::new(vec![1.0f32; first * last * count], [last, count, first]), &raw_device);
        let values = CubeBackend::float_swap_dims(values, 0, 2);
        let result = CubeBackend::float_select_assign(source, 1, index, values, IndexingUpdateOp::Add);
        assert_eq!(result.meta.strides(), &strides, "indexed addition must use the in-place strided path");
        let actual = burn::tensor::try_read_sync(CubeBackend::float_into_data(result)).unwrap().unwrap().try_to_vec::<f32>().unwrap();
        let mut expected: Vec<_> = (0..first * last * axis_length).map(|i| {
            let [a, j, c] = coordinate(i, [first, axis_length, last]);
            ((c * axis_length + j) * first + a) as f32 / 16.0
        }).collect();
        for a in 0..first { for &j in &selected { for c in 0..last { expected[(a * axis_length + j) * last + c] += 1.0; } } }
        assert_eq!(actual, expected, "in-place strided destination with axis length {axis_length}");
    }
}

fn parallel_reference(initial: &[f32], selected: &[usize], values: &[f32]) -> Vec<f32> {
    let requested = values.len().div_ceil(256).min(1024);
    let chunks = requested.min((16 * 1024 * 1024 / 4) / initial.len());
    let mut result = initial.to_vec();
    if chunks >= 32 || chunks == requested {
        let size = values.len().div_ceil(chunks);
        for chunk in 0..chunks {
            let start = chunk * size;
            let mut partial = vec![0.0f32; initial.len()];
            for i in start..(start + size).min(values.len()) { partial[selected[i]] += values[i]; }
            for (sum, partial) in result.iter_mut().zip(partial) { *sum += partial; }
        }
    } else {
        let mut order: Vec<_> = (0..values.len()).collect();
        order.sort_unstable_by_key(|&i| (selected[i], i));
        let mut sums: Vec<_> = order.iter().map(|&i| values[i]).collect();
        let mut distance = 1;
        while distance < sums.len() {
            let mut next = sums.clone();
            for i in distance..sums.len() {
                if selected[order[i]] == selected[order[i - distance]] { next[i] = sums[i - distance] + sums[i]; }
            }
            sums = next;
            distance *= 2;
        }
        for i in 0..order.len() {
            if i + 1 == order.len() || selected[order[i]] != selected[order[i + 1]] { result[selected[order[i]]] += sums[i]; }
        }
    }
    result
}

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * 2.0f64.powi(-24);
    nu / (1.0 - nu)
}

fn cancellation_and_replay(device: &Device, parallel: bool, count: usize) {
    for length in [992, 942 * 942] {
        let initial = vec![0.125f32; length];
        // One destination takes almost every term: a segmented scan must still parallelize it.
        let selected: Vec<_> = (0..count).map(|i| if i % 101 == 0 { length - 1 } else { 0 }).collect();
        let values: Vec<_> = (0..count).map(|i| [16_777_216.0, 1.0, -16_777_216.0, -0.5, 0.25][i % 5]).collect();
        let reference = parallel_reference(&initial, &selected, &values);
        let run = || Tensor::<1>::from_data(TensorData::new(initial.clone(), [length]), device)
            .select_assign(0, indices(&selected, device), Tensor::from_data(TensorData::new(values.clone(), [count]), device), IndexingUpdateOp::Add);
        let actual = data(run());
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&actual), bits(&data(run())), "repeated execution must be bit-identical");
        if parallel { assert_eq!(bits(&actual), bits(&reference), "fixed FP32 addition tree"); }
        let requested = count.div_ceil(256).min(1024);
        let chunks = requested.min((16 * 1024 * 1024 / 4) / length);
        let depth = if chunks >= 32 || chunks == requested { count.div_ceil(chunks) + chunks }
            else { count.next_power_of_two().ilog2() as usize + 1 };
        let mut serial = initial.clone();
        let mut exact: Vec<f64> = initial.iter().map(|&v| f64::from(v)).collect();
        let mut absolute = exact.clone();
        let mut terms = vec![0usize; length];
        for (&target, &value) in selected.iter().zip(&values) {
            serial[target] += value;
            exact[target] += f64::from(value);
            absolute[target] += f64::from(value).abs();
            terms[target] += 1;
        }
        for i in 0..length {
            let new_error = gamma(depth) * absolute[i];
            let old_error = gamma(terms[i]) * absolute[i];
            assert!((f64::from(reference[i]) - exact[i]).abs() <= new_error, "new sum at {i}");
            assert!((f64::from(reference[i]) - f64::from(serial[i])).abs() <= new_error + old_error, "old/new difference at {i}");
            assert!((f64::from(actual[i]) - exact[i]).abs() <= if parallel { new_error } else { old_error });
        }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn wide_ordered_reference(
    initial: &[f32], shape: [usize; 3], axis: usize, selected: &[usize], values: &[f32],
) -> Vec<f32> {
    let mut value_shape = shape;
    value_shape[axis] = selected.len();
    let mut expected = initial.to_vec();
    for (i, &value) in values.iter().enumerate() {
        let mut c = coordinate(i, value_shape);
        c[axis] = selected[c[axis]];
        if c[axis] < shape[axis] { expected[flat(c, shape)] += value; }
    }
    expected
}

fn wide_segmented_reference(
    initial: &[f32], shape: [usize; 3], axis: usize, selected: &[usize], values: &[f32],
) -> Vec<f32> {
    let mut order: Vec<_> = (0..selected.len()).collect();
    order.sort_unstable_by_key(|&i| (selected[i], i));
    let starts: Vec<_> = (0..=shape[axis])
        .map(|destination| order.partition_point(|&i| selected[i] < destination)).collect();
    let mut unit_shape = shape;
    unit_shape[axis] = 1;
    let units = unit_shape.iter().product::<usize>();
    let mut value_shape = shape;
    value_shape[axis] = selected.len();
    let mut expected = initial.to_vec();
    for destination in 0..shape[axis] {
        if starts[destination] == starts[destination + 1] { continue; }
        for unit in 0..units {
            let mut c = coordinate(unit, unit_shape);
            c[axis] = destination;
            let target = flat(c, shape);
            let mut sum = expected[target];
            for &source in &order[starts[destination]..starts[destination + 1]] {
                c[axis] = source;
                sum += values[flat(c, value_shape)];
            }
            expected[target] = sum;
        }
    }
    expected
}

fn wide_cancellation_and_replay(device: &Device) {
    for (shape, axis, count) in [([19, 32, 1], 0, 4096), ([2, 19, 17], 1, 8197),
        ([8, 4, 19], 2, 4096)] {
        let selected: Vec<_> = (0..count).map(|i| if i % 101 == 0 { shape[axis] - 1 } else { 0 }).collect();
        let initial: Vec<_> = (0..shape.iter().product::<usize>()).map(|i| {
            if coordinate(i, shape)[axis] == 1 {
                f32::from_bits([0x8000_0000, 0x7fc0_0042, 0x7f80_0000, 0xff80_0000][i % 4])
            } else { 0.125 }
        }).collect();
        let mut value_shape = shape;
        value_shape[axis] = count;
        let values: Vec<_> = (0..value_shape.iter().product::<usize>())
            .map(|i| [16_777_216.0, 1.0, -16_777_216.0, -0.5, 0.25][coordinate(i, value_shape)[axis] % 5]).collect();
        let expected = wide_ordered_reference(&initial, shape, axis, &selected, &values);
        assert_eq!(bits(&wide_segmented_reference(&initial, shape, axis, &selected, &values)), bits(&expected),
            "host segmented algorithm must keep the original FP32 addition order");
        let expected_gradient = wide_ordered_reference(&vec![0.0; initial.len()], shape, axis, &selected, &values);
        let source = Tensor::<3>::from_data(TensorData::new(initial.clone(), shape), device);
        let updates = Tensor::<3>::from_data(TensorData::new(values, value_shape), device);
        let index = indices(&selected, device);
        let run = || source.clone().select_assign(axis, index.clone(), updates.clone(), IndexingUpdateOp::Add);
        let actual = data(run());
        assert_eq!(bits(&actual), bits(&expected), "ordered wide sum, shape {shape:?}, axis {axis}");
        assert_eq!(bits(&actual), bits(&data(run())), "wide repeated execution must be bit-identical");
        assert_eq!(bits(&data(source.clone())), bits(&initial), "wide copy-on-write source");
        let source = source.require_grad();
        let run_gradient = || {
            let grads = (source.clone().select(axis, index.clone()) * updates.clone()).sum().backward();
            data(source.grad(&grads).unwrap())
        };
        let actual_gradient = run_gradient();
        assert_eq!(bits(&actual_gradient), bits(&expected_gradient), "ordered wide select adjoint");
        assert_eq!(bits(&actual_gradient), bits(&run_gradient()), "wide gradient replay must be bit-identical");
    }
}

fn wide_expanded_indices_and_destination(device: &Device) {
    let source = Tensor::<2>::ones([1, 32], device).expand([19, 32]).require_grad();
    let updates = Tensor::<2>::ones([4096, 32], device).require_grad();
    let index = Tensor::<1, Int>::from_ints([7], device).expand([4096]);
    let result = source.clone().select_assign(0, index.clone(), updates.clone(), IndexingUpdateOp::Add);
    let mut expected = vec![1.0f32; 19 * 32];
    expected[7 * 32..8 * 32].fill(4097.0);
    assert_eq!(data(result.clone()), expected);
    assert_eq!(data(source.clone()), vec![1.0f32; 19 * 32], "expanded source alias");
    let grads = result.sum().backward();
    assert_eq!(data(source.grad(&grads).unwrap()), vec![1.0f32; 19 * 32]);
    assert_eq!(data(updates.grad(&grads).unwrap()), vec![1.0f32; 4096 * 32]);
    let grads = source.clone().select(0, index).sum().backward();
    let mut expected = vec![0.0f32; 19 * 32];
    expected[7 * 32..8 * 32].fill(4096.0);
    assert_eq!(data(source.grad(&grads).unwrap()), expected);
}

fn wide_shared_updates(device: &Device) {
    let selected: Vec<_> = (0..2048).map(|i| if i % 3 == 0 { 0 } else { i / 2 }).collect();
    let initial: Vec<_> = (0..2048 * 32).map(|i| (i % 13) as f32 / 16.0).collect();
    let expected = wide_ordered_reference(&initial, [2048, 32, 1], 0, &selected, &initial);
    let source = Tensor::<2>::from_data(TensorData::new(initial.clone(), [2048, 32]), device);
    let result = source.clone().select_assign(0, indices(&selected, device), source.clone(), IndexingUpdateOp::Add);
    assert_eq!(data(result), expected, "updates sharing the destination must read the original buffer");
    assert_eq!(data(source), initial);
}

fn wide_empty(device: &Device) {
    for (rows, count) in [(19, 0), (0, 0)] {
        let initial = vec![-0.0f32; rows * 32];
        let source = Tensor::<2>::from_data(TensorData::new(initial.clone(), [rows, 32]), device);
        let index = indices(&vec![0; count], device);
        let updates = Tensor::<2>::from_data(TensorData::new(vec![1.0f32; count * 32], [count, 32]), device);
        let result = source.select_assign(0, index, updates, IndexingUpdateOp::Add);
        assert_eq!(result.dims(), [rows, 32]);
        assert_eq!(bits(&data(result)), bits(&initial));
    }
}

#[test]
fn select_assign_wide_ordered_reference_cpu() {
    wide_cancellation_and_replay(&Device::ndarray().autodiff());
    wide_expanded_indices_and_destination(&Device::ndarray().autodiff());
    wide_shared_updates(&Device::ndarray());
    wide_empty(&Device::ndarray());
    // Invalid indices are not accepted by NdArray. Compare both host algorithms separately.
    let selected: Vec<_> = (0..4096).map(|i| [0, 19, usize::MAX, 18][i % 4]).collect();
    let values = vec![0.25f32; 4096 * 32];
    let initial = vec![0.125f32; 19 * 32];
    assert_eq!(wide_segmented_reference(&initial, [19, 32, 1], 0, &selected, &values),
        wide_ordered_reference(&initial, [19, 32, 1], 0, &selected, &values));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn select_assign_wide_values_gradients_and_replay_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    values_and_gradients(&device);
    wide_cancellation_and_replay(&device);
    wide_expanded_indices_and_destination(&device);
    wide_shared_updates(&device);
    wide_empty(&device);
    zero_other_coordinates(&device);
    strided_in_place_destination(&dre_core::gpu_device());
    let count = 4096;
    let selected: Vec<_> = (0..count).map(|i| [0i32, 19, -1, i32::MAX, 18][i % 5]).collect();
    let valid: Vec<_> = selected.iter().map(|&i| if i < 0 { usize::MAX } else { i as usize }).collect();
    let values = vec![0.25f32; count * 32];
    let initial = vec![0.125f32; 19 * 32];
    let expected = wide_ordered_reference(&initial, [19, 32, 1], 0, &valid, &values);
    let source = Tensor::<2>::from_data(TensorData::new(initial, [19, 32]), &device);
    let index = Tensor::<1, Int>::from_data(TensorData::new(selected, [count]), &device);
    let updates = Tensor::<2>::from_data(TensorData::new(values, [count, 32]), &device);
    assert_eq!(data(source.select_assign(0, index, updates, IndexingUpdateOp::Add)), expected);
    // A zero-length destination is a no-op even if every update index is invalid.
    let source = Tensor::<2>::from_data(TensorData::new(Vec::<f32>::new(), [0, 32]), &device);
    let result = source.select_assign(0, indices(&vec![0; 1024], &device),
        Tensor::<2>::ones([1024, 32], &device), IndexingUpdateOp::Add);
    assert_eq!(result.dims(), [0, 32]);
    assert!(data(result).is_empty());
    // The original wide kernel checks flat addresses, not selected-axis coordinates.
    // On an inner axis this invalid row aliases the following outer slice; keep that
    // behavior without introducing overlapping writers in this particular regression.
    let source = Tensor::<3>::ones([2, 19, 32], &device);
    let updates = Tensor::<3>::from_data(TensorData::new(vec![0.25f32; 2 * count * 32], [2, count, 32]), &device);
    let result = source.select_assign(1, indices(&vec![19; count], &device), updates, IndexingUpdateOp::Add);
    let mut expected = vec![1.0f32; 2 * 19 * 32];
    expected[19 * 32..20 * 32].fill(1025.0);
    assert_eq!(data(result), expected, "wide invalid inner-axis indices keep checked flat-address behavior");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1; 100000 updates x 512 units"]
fn select_assign_wide_a5_scale_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    for count in [100_000, 131_072] {
        let shape = [4096, 512, 1];
        // One case covers every row; the power-of-two case leaves most rows untouched.
        let selected: Vec<_> = (0..count).map(|i| if count == 100_000 {
            if i % 3 == 0 { 0 } else { (i * 37 + 7) % 4096 }
        } else if i % 101 == 0 { 4095 } else { 0 }).collect();
        let initial: Vec<_> = (0..4096 * 512).map(|i| (i % 13) as f32 / 16.0).collect();
        let values: Vec<_> = (0..count * 512).map(|i| (i % 17) as f32 / 16.0 - 0.5).collect();
        let expected = wide_ordered_reference(&initial, shape, 0, &selected, &values);
        let source = Tensor::<2>::from_data(TensorData::new(initial, [4096, 512]), &device);
        let updates = Tensor::<2>::from_data(TensorData::new(values, [count, 512]), &device);
        let index = indices(&selected, &device);
        let run = || source.clone().select_assign(0, index.clone(), updates.clone(), IndexingUpdateOp::Add);
        let actual = data(run());
        assert_eq!(actual, expected, "wide values at {count} updates");
        assert_eq!(bits(&actual), bits(&data(run())), "wide scale deterministic replay");
        let source = source.require_grad();
        let grads = (source.clone().select(0, index) * updates.clone()).sum().backward();
        let mut expected_gradient = expected;
        // Recompute from zero: subtracting the nonzero initial value would change rounding.
        expected_gradient.fill(0.0);
        for (i, &destination) in selected.iter().enumerate() {
            for unit in 0..512 {
                expected_gradient[destination * 512 + unit] += ((i * 512 + unit) % 17) as f32 / 16.0 - 0.5;
            }
        }
        assert_eq!(data(source.grad(&grads).unwrap()), expected_gradient, "wide select adjoint at {count} updates");
    }
}

#[test]
fn select_assign_values_and_gradients_cpu() { values_and_gradients(&Device::ndarray().autodiff()); }

#[test]
fn select_assign_fp32_error_bound_cpu() {
    for count in [4096, 8197, 262_145] {
        cancellation_and_replay(&Device::ndarray(), false, count);
    }
}

#[test]
fn select_assign_zero_other_coordinates_cpu() { zero_other_coordinates(&Device::ndarray()); }

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn select_assign_parallel_values_gradients_and_replay_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    values_and_gradients(&device);
    zero_other_coordinates(&device);
    strided_in_place_destination(&dre_core::gpu_device());
    cancellation_and_replay(&device, true, 4096);
    cancellation_and_replay(&device, true, 262_145);
    cancellation_and_replay(&device, true, 8197);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1; production-size indexed reductions"]
fn select_assign_a5_scale_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    cancellation_and_replay(&dre_core::gpu_device(), true, 2_300_003);
}
