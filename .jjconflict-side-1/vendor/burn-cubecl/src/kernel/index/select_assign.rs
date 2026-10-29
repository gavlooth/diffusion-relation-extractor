use crate::kernel::{
    AddOp, AssignOp, BinaryMaxOp, BinaryMinOp, BinaryOp, BinaryOpFamily, MulOp, OrOp,
    utils::{address_type, shape_divmod},
};
use crate::tensor::CubeTensor;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, Shape};
use crate::ops::numeric::{empty_device_dtype, zeros_client};
use cubecl::{CubeDim, calculate_cube_count_elemwise, std::tensor::layout::linear::LinearView};
use cubecl::{prelude::*, std::FastDivmod};

/// Uses checked launch mode because user-provided `indices` may contain out-of-bounds values
/// that would cause invalid writes into `tensor`. Checked mode clamps these accesses rather
/// than producing undefined behavior.
#[cube(launch, address_type = "dynamic")]
fn select_assign_kernel<F: Numeric, I: Numeric, Op: BinaryOpFamily>(
    tensor: &mut Tensor<F>,
    indices: LinearView<'_, I>,
    value: &Tensor<F>,
    value_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    #[comptime] axis: usize,
    #[define(F, I)] _dtypes: [ElemType; 2],
) {
    if ABSOLUTE_POS >= working_units {
        terminate!();
    }

    let rank = value_shape.len().comptime();

    let mut offset = ABSOLUTE_POS;
    let mut offset_tensor = 0;
    let mut offset_value = 0;

    // Calculate offsets and num_elems
    #[unroll]
    for i in 0..rank {
        let i = rank - i - 1;
        if i != axis {
            let (rem, local_pos) = value_shape[i].div_mod(offset);
            offset = rem;

            offset_tensor += local_pos * tensor.stride(i);
            offset_value += local_pos * value.stride(i);
        }
    }

    let strides_tensor_dim = tensor.stride(axis);
    let strides_value_dim = value.stride(axis);

    // Main operation
    for i in 0..value.shape(axis) {
        let index_tensor = usize::cast_from(indices.read(i)) * strides_tensor_dim + offset_tensor;
        let index_value = i * strides_value_dim + offset_value;

        let value = Op::BinaryOp::<F, Const<1>>::execute(
            Vector::cast_from(tensor[index_tensor]),
            Vector::cast_from(value[index_value]),
        );
        write_checked(tensor.as_mut_slice(), index_tensor, F::cast_from(value));
    }
}

// Each unit owns a private destination vector. Consecutive input chunks and the final
// increasing-chunk reduction make FP32 results deterministic without floating-point atomics.
#[cube(launch, address_type = "dynamic")]
fn select_add_chunks_kernel<I: Numeric>(
    partials: &mut Tensor<f32>,
    indices: LinearView<'_, I>,
    value: &Tensor<f32>,
    value_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    chunk_size: usize,
    #[comptime] axis: usize,
    #[define(I)] _dtype: ElemType,
) {
    let chunk = ABSOLUTE_POS / working_units;
    let unit = ABSOLUTE_POS % working_units;
    if chunk >= partials.shape(0) { terminate!(); }
    let mut offset = unit;
    let mut offset_value = 0;
    #[unroll]
    for i in 0..value_shape.len().comptime() {
        let i = value_shape.len().comptime() - i - 1;
        if i != axis {
            let (rem, local_pos) = value_shape[i].div_mod(offset);
            offset = rem;
            offset_value += local_pos * value.stride(i);
        }
    }
    let base = chunk * partials.stride(0) + unit * partials.stride(1);
    let end = min((chunk + 1) * chunk_size, value.shape(axis));
    for i in chunk * chunk_size..end {
        let index = usize::cast_from(indices.read(i));
        if index < partials.shape(2) {
            let target = base + index * partials.stride(2);
            partials[target] += value[offset_value + i * value.stride(axis)];
        }
    }
}

#[cube(launch, address_type = "dynamic")]
fn select_add_combine_kernel(
    tensor: &mut Tensor<f32>,
    partials: &Tensor<f32>,
    tensor_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    #[comptime] axis: usize,
) {
    let index = ABSOLUTE_POS / working_units;
    let unit = ABSOLUTE_POS % working_units;
    if index >= tensor.shape(axis) { terminate!(); }
    let mut offset = unit;
    let mut target = index * tensor.stride(axis);
    #[unroll]
    for i in 0..tensor_shape.len().comptime() {
        let i = tensor_shape.len().comptime() - i - 1;
        if i != axis {
            let (rem, local_pos) = tensor_shape[i].div_mod(offset);
            offset = rem;
            target += local_pos * tensor.stride(i);
        }
    }
    let mut sum = tensor[target];
    for chunk in 0..partials.shape(0) {
        sum += partials[chunk * partials.stride(0) + unit * partials.stride(1)
            + index * partials.stride(2)];
    }
    tensor[target] = sum;
}

#[cube(launch, address_type = "dynamic")]
fn select_add_positions_kernel(mut positions: cubecl::std::tensor::layout::linear::LinearViewMut<'_, u32>) {
    if ABSOLUTE_POS < positions.shape() {
        positions.write(ABSOLUTE_POS, u32::cast_from(ABSOLUTE_POS));
    }
}

// Merge two sorted runs by finding each element's rank in the other run. Original
// position breaks equal-index ties, so every output position has exactly one writer.
#[cube(launch, address_type = "dynamic")]
fn select_add_sort_kernel<I: Numeric>(
    positions: LinearView<'_, u32>,
    mut output: cubecl::std::tensor::layout::linear::LinearViewMut<'_, u32>,
    indices: LinearView<'_, I>,
    width: usize,
    #[define(I)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos >= positions.shape() { terminate!(); }
    let pair = pos / (2 * width) * (2 * width);
    let right = pos >= pair + width;
    let own_start = if right { pair + width } else { pair };
    let other_start = if right { pair } else { min(pair + width, positions.shape()) };
    let other_end = min(other_start + width, positions.shape());
    let source = usize::cast_from(positions.read(pos));
    let key = usize::cast_from(indices.read(source));
    let mut low = other_start;
    let mut high = other_end;
    while low < high {
        let mid = low + (high - low) / 2;
        let other = usize::cast_from(positions.read(mid));
        let other_key = usize::cast_from(indices.read(other));
        if other_key < key || (other_key == key && other < source) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    output.write(pair + pos - own_start + low - other_start, u32::cast_from(source));
}

// A lower bound for every destination also supplies the end of its previous segment.
// The final entry excludes all selected-axis indices outside the destination extent.
#[cube(launch, address_type = "dynamic")]
fn select_add_segments_kernel<I: Numeric>(
    positions: LinearView<'_, u32>,
    indices: LinearView<'_, I>,
    mut starts: cubecl::std::tensor::layout::linear::LinearViewMut<'_, u32>,
    #[define(I)] _dtype: ElemType,
) {
    let destination = ABSOLUTE_POS;
    if destination >= starts.shape() { terminate!(); }
    let mut low = 0;
    let mut high = positions.shape();
    while low < high {
        let mid = low + (high - low) / 2;
        let source = usize::cast_from(positions.read(mid));
        let key = usize::cast_from(indices.read(source));
        if key < destination {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    starts.write(destination, u32::cast_from(low));
}

// Each destination/unit pair has one writer and visits only its own contributors.
// Padding the unit extent to a block boundary keeps every block within one destination.
#[cube(launch, address_type = "dynamic")]
fn select_add_segmented_kernel<I: Numeric>(
    tensor: &mut Tensor<f32>,
    positions: LinearView<'_, u32>,
    starts: LinearView<'_, u32>,
    indices: LinearView<'_, I>,
    value: &Tensor<f32>,
    value_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    padded_units: usize,
    #[comptime] axis: usize,
    #[define(I)] _dtype: ElemType,
) {
    let destination = ABSOLUTE_POS / padded_units;
    let unit = ABSOLUTE_POS % padded_units;
    if destination >= tensor.shape(axis) || unit >= working_units { terminate!(); }
    let invalid_indices = usize::cast_from(starts.read(tensor.shape(axis))) != positions.shape();
    if invalid_indices && destination != 0 { terminate!(); }
    let start = usize::cast_from(starts.read(destination));
    let end = usize::cast_from(starts.read(destination + 1));
    // Do not even rewrite untouched values: retain signed zero and NaN payloads.
    if !invalid_indices && start == end { terminate!(); }
    let mut offset = unit;
    let mut offset_tensor = destination * tensor.stride(axis);
    let mut offset_value = 0;
    #[unroll]
    for i in 0..value_shape.len().comptime() {
        let i = value_shape.len().comptime() - i - 1;
        if i != axis {
            let (rem, local_pos) = value_shape[i].div_mod(offset);
            offset = rem;
            offset_tensor += local_pos * tensor.stride(i);
            offset_value += local_pos * value.stride(i);
        }
    }
    if invalid_indices {
        // Preserve the original checked flat-address behavior, including inner axes.
        // Only destination zero's workers run this original-order serial loop.
        for i in 0..value.shape(axis) {
            let target = usize::cast_from(indices.read(i)) * tensor.stride(axis) + offset_tensor;
            let sum = tensor[target] + value[offset_value + i * value.stride(axis)];
            write_checked(tensor.as_mut_slice(), target, sum);
        }
        terminate!();
    }
    let mut sum = tensor[offset_tensor];
    for pos in start..end {
        let source = usize::cast_from(positions.read(pos));
        sum += value[offset_value + source * value.stride(axis)];
    }
    tensor[offset_tensor] = sum;
}

#[cube(launch, address_type = "dynamic")]
fn select_add_values_kernel(
    positions: LinearView<'_, u32>,
    value: &Tensor<f32>,
    mut output: cubecl::std::tensor::layout::linear::LinearViewMut<'_, f32>,
    value_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    #[comptime] axis: usize,
) {
    if ABSOLUTE_POS >= output.shape() { terminate!(); }
    let source = usize::cast_from(positions.read(ABSOLUTE_POS / working_units));
    let mut offset = ABSOLUTE_POS % working_units;
    let mut target = source * value.stride(axis);
    #[unroll]
    for i in 0..value_shape.len().comptime() {
        let i = value_shape.len().comptime() - i - 1;
        if i != axis {
            let (rem, local_pos) = value_shape[i].div_mod(offset);
            offset = rem;
            target += local_pos * value.stride(i);
        }
    }
    output.write(ABSOLUTE_POS, value[target]);
}

// Inclusive segmented scan. At distance 2^k each addition combines disjoint adjacent
// subsequences of a sorted destination run; scheduling never changes the addition tree.
#[cube(launch, address_type = "dynamic")]
fn select_add_scan_kernel<I: Numeric>(
    positions: LinearView<'_, u32>,
    indices: LinearView<'_, I>,
    input: LinearView<'_, f32>,
    mut output: cubecl::std::tensor::layout::linear::LinearViewMut<'_, f32>,
    working_units: usize,
    distance: usize,
    #[define(I)] _dtype: ElemType,
) {
    if ABSOLUTE_POS >= input.shape() { terminate!(); }
    let pos = ABSOLUTE_POS / working_units;
    let mut sum = input.read(ABSOLUTE_POS);
    if pos >= distance {
        let key = indices.read(usize::cast_from(positions.read(pos)));
        let previous = indices.read(usize::cast_from(positions.read(pos - distance)));
        if key == previous {
            sum = input.read(ABSOLUTE_POS - distance * working_units) + sum;
        }
    }
    output.write(ABSOLUTE_POS, sum);
}

#[cube(launch, address_type = "dynamic")]
fn select_add_apply_kernel<I: Numeric>(
    tensor: &mut Tensor<f32>,
    positions: LinearView<'_, u32>,
    indices: LinearView<'_, I>,
    sums: LinearView<'_, f32>,
    tensor_shape: Sequence<FastDivmod<usize>>,
    working_units: usize,
    #[comptime] axis: usize,
    #[define(I)] _dtype: ElemType,
) {
    if ABSOLUTE_POS >= sums.shape() { terminate!(); }
    let pos = ABSOLUTE_POS / working_units;
    let key = usize::cast_from(indices.read(usize::cast_from(positions.read(pos))));
    if key >= tensor.shape(axis) { terminate!(); }
    if pos + 1 < positions.shape() {
        let next = usize::cast_from(indices.read(usize::cast_from(positions.read(pos + 1))));
        if key == next { terminate!(); }
    }
    let mut offset = ABSOLUTE_POS % working_units;
    let mut target = key * tensor.stride(axis);
    #[unroll]
    for i in 0..tensor_shape.len().comptime() {
        let i = tensor_shape.len().comptime() - i - 1;
        if i != axis {
            let (rem, local_pos) = tensor_shape[i].div_mod(offset);
            offset = rem;
            target += local_pos * tensor.stride(i);
        }
    }
    tensor[target] += sums.read(ABSOLUTE_POS);
}

fn select_add_sorted_positions(indices: &CubeTensor, updates: usize) -> CubeTensor {
    let client = &indices.client;
    let allocate = || empty_device_dtype(client.clone(), indices.device.clone(), Shape::new([updates]), DType::U32);
    let mut positions = allocate();
    let mut positions_out = allocate();
    let cube_dim = CubeDim::new(client, updates);
    let cube_count = calculate_cube_count_elemwise(client, updates, cube_dim);
    let dtype = dtype_to_storage_type(indices.dtype);
    let sort_address_type = address_type!(positions, positions_out).max(indices.required_address_type());
    select_add_positions_kernel::launch(client, cube_count.clone(), cube_dim,
        address_type!(positions), positions.clone().into_linear_view());
    let mut width = 1;
    while width < updates {
        select_add_sort_kernel::launch(client, cube_count.clone(), cube_dim,
            sort_address_type,
            positions.clone().into_linear_view(), positions_out.clone().into_linear_view(),
            indices.clone().into_linear_view(), width, dtype);
        core::mem::swap(&mut positions, &mut positions_out);
        width *= 2;
    }
    positions
}

fn select_add_wide(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    let tensor = if tensor.can_mut() && tensor.is_nonoverlapping() { tensor } else { tensor.copy() };
    let client = &tensor.client;
    let destinations = tensor.meta.shape()[dim];
    let units = tensor.meta.num_elements() / destinations;
    let positions = select_add_sorted_positions(&indices, value.meta.shape()[dim]);
    let starts = empty_device_dtype(client.clone(), tensor.device.clone(),
        Shape::new([destinations + 1]), DType::U32);
    let cube_dim = CubeDim::new(client, destinations + 1);
    let dtype = dtype_to_storage_type(indices.dtype);
    select_add_segments_kernel::launch(client,
        calculate_cube_count_elemwise(client, destinations + 1, cube_dim), cube_dim,
        address_type!(positions, indices, starts), positions.clone().into_linear_view(),
        indices.clone().into_linear_view(), starts.clone().into_linear_view(),
        dtype);
    let tile = units.min(256).next_power_of_two();
    let padded_units = units.div_ceil(tile) * tile;
    let launch_elements = destinations * padded_units;
    let address_type = address_type!(tensor, positions, starts, indices, value)
        .max(AddressType::from_len(launch_elements));
    let cube_dim = CubeDim::new_1d(tile as u32);
    select_add_segmented_kernel::launch(client,
        calculate_cube_count_elemwise(client, launch_elements, cube_dim), cube_dim,
        address_type, tensor.clone().into_tensor_arg(),
        positions.into_linear_view(), starts.into_linear_view(), indices.into_linear_view(),
        value.clone().into_tensor_arg(), shape_divmod(&value), units, padded_units, dim, dtype);
    tensor
}

fn select_add_parallel(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    let tensor = if tensor.can_mut() && tensor.is_nonoverlapping() { tensor } else { tensor.copy() };
    let client = tensor.client.clone();
    let units = tensor.meta.num_elements() / tensor.meta.shape()[dim];
    let updates = value.meta.shape()[dim];
    let requested = updates.div_ceil(256).min(1024);
    let chunks = requested.min((16 * 1024 * 1024 / size_of::<f32>()) / tensor.meta.num_elements());
    let dtype = dtype_to_storage_type(indices.dtype);
    if chunks >= 32 || chunks == requested {
        let partials = zeros_client(client.clone(), tensor.device.clone(),
            Shape::new([chunks, units, tensor.meta.shape()[dim]]), DType::F32);
        let cube_dim = CubeDim::new(&client, chunks * units);
        select_add_chunks_kernel::launch(&client,
            calculate_cube_count_elemwise(&client, chunks * units, cube_dim), cube_dim,
            address_type!(tensor, indices, value, partials),
            partials.clone().into_tensor_arg(), indices.into_linear_view(), value.clone().into_tensor_arg(),
            shape_divmod(&value), units, updates.div_ceil(chunks), dim, dtype);
        let cube_dim = CubeDim::new(&client, tensor.meta.num_elements());
        select_add_combine_kernel::launch(&client,
            calculate_cube_count_elemwise(&client, tensor.meta.num_elements(), cube_dim), cube_dim,
            address_type!(tensor, partials), tensor.clone().into_tensor_arg(), partials.into_tensor_arg(),
            shape_divmod(&tensor), units, dim);
    } else {
        let allocate = |shape, dtype| empty_device_dtype(client.clone(), tensor.device.clone(), shape, dtype);
        let positions = select_add_sorted_positions(&indices, updates);
        let elements = updates * units;
        let mut sums = allocate(Shape::new([elements]), DType::F32);
        let mut sums_out = allocate(Shape::new([elements]), DType::F32);
        let cube_dim = CubeDim::new(&client, elements);
        let cube_count = calculate_cube_count_elemwise(&client, elements, cube_dim);
        select_add_values_kernel::launch(&client, cube_count.clone(), cube_dim,
            address_type!(positions, value, sums), positions.clone().into_linear_view(),
            value.clone().into_tensor_arg(), sums.clone().into_linear_view(),
            shape_divmod(&value), units, dim);
        let mut distance = 1;
        while distance < updates {
            select_add_scan_kernel::launch(&client, cube_count.clone(), cube_dim,
                address_type!(positions, indices, sums, sums_out),
                positions.clone().into_linear_view(), indices.clone().into_linear_view(),
                sums.clone().into_linear_view(), sums_out.clone().into_linear_view(),
                units, distance, dtype);
            core::mem::swap(&mut sums, &mut sums_out);
            distance *= 2;
        }
        select_add_apply_kernel::launch(&client, cube_count, cube_dim,
            address_type!(tensor, positions, indices, sums), tensor.clone().into_tensor_arg(),
            positions.into_linear_view(), indices.into_linear_view(), sums.into_linear_view(),
            shape_divmod(&tensor), units, dim, dtype);
    }
    tensor
}

fn select_assign_op<Op: BinaryOpFamily>(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    if tensor.meta.num_elements() == 0 || value.meta.num_elements() == 0 {
        return tensor;
    }
    let tensor = match tensor.can_mut() && tensor.is_nonoverlapping() {
        true => tensor,
        false => tensor.copy(),
    };

    let working_units = tensor.meta.num_elements() / tensor.meta.shape()[dim];
    let cube_dim = CubeDim::new(&indices.client, working_units);
    let cube_count = calculate_cube_count_elemwise(&indices.client, working_units, cube_dim);

    let (tensor_dtype, indices_dtype) = (tensor.dtype, indices.dtype);

    let shape = shape_divmod(&value);
    select_assign_kernel::launch::<Op>(
        &tensor.client,
        cube_count,
        cube_dim,
        address_type!(tensor, indices, value),
        tensor.clone().into_tensor_arg(),
        indices.into_linear_view(),
        value.into_tensor_arg(),
        shape,
        working_units,
        dim,
        [
            dtype_to_storage_type(tensor_dtype),
            dtype_to_storage_type(indices_dtype),
        ],
    );

    tensor
}

pub(crate) fn select_assign(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
    is_bool: bool,
) -> CubeTensor {
    if tensor.meta.num_elements() == 0 || value.meta.num_elements() == 0 {
        return tensor;
    }
    let updates = value.meta.shape()[dim];
    let units = tensor.meta.num_elements() / tensor.meta.shape()[dim];
    if !is_bool && tensor.dtype == DType::F32 && updates >= 1024 && units > 0
        && updates <= u32::MAX as usize
        && tensor.client.properties().hardware.num_cpu_cores.is_none()
    {
        return if units >= 32 {
            select_add_wide(tensor, dim, indices, value)
        } else {
            select_add_parallel(tensor, dim, indices, value)
        };
    }
    match is_bool {
        true => select_assign_op::<OrOp>(tensor, dim, indices, value),
        false => select_assign_op::<AddOp>(tensor, dim, indices, value),
    }
}

pub(crate) fn select_assign_mul(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    select_assign_op::<MulOp>(tensor, dim, indices, value)
}

pub(crate) fn select_assign_replace(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    select_assign_op::<AssignOp>(tensor, dim, indices, value)
}

pub(crate) fn select_assign_min(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    select_assign_op::<BinaryMinOp>(tensor, dim, indices, value)
}

pub(crate) fn select_assign_max(
    tensor: CubeTensor,
    dim: usize,
    indices: CubeTensor,
    value: CubeTensor,
) -> CubeTensor {
    select_assign_op::<BinaryMaxOp>(tensor, dim, indices, value)
}
