//! Indexed compensated leaf scores with source-shaped grouped CUDA adjoints.
//!
//! Forward preserves potential + evidence + table - maximum - normalizer -
//! offset in that order. Backward stores only immutable integer event metadata,
//! then groups aliases by (owner, coordinate); no alias-expanded source gradient
//! bank is allocated. Maximum and offset are detached centering statistics.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::{FloatTensorOps, IntTensorOps},
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log::{LogValue, scalar::{LogPair, add_pair}};
use crate::circuit_log_fused::circuit_address_type;

fn forward_meta(_potential: &TensorSpec, _evidence: &TensorSpec, table: &TensorSpec,
    _maximum: &TensorSpec, _normalizer: &TensorSpec, _offset: &TensorSpec,
    _owners: &TensorSpec, coordinates: &TensorSpec, _known: &TensorSpec, _values: &TensorSpec,
    _field: &usize, _queries: &usize, _classes: &usize, _rows: &usize, _positions: &usize,
    _has_evidence: &bool) -> TensorSpec {
    TensorSpec::new(Shape::new([coordinates.shape[0], coordinates.shape[1], table.shape[1], 2]), DType::F32)
}
fn backward_meta(potential: &TensorSpec, table: &TensorSpec, normalizer: &TensorSpec,
    _owners: &TensorSpec, _coordinates: &TensorSpec, _known: &TensorSpec, _values: &TensorSpec,
    _grad: &TensorSpec, _field: &usize, _queries: &usize, _classes: &usize, _rows: &usize,
    _positions: &usize, potential_grad: &bool, table_grad: &bool, normalizer_grad: &bool)
    -> (TensorSpec, TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *potential_grad { potential.clone() } else { empty() },
        if *table_grad { table.clone() } else { empty() },
        if *normalizer_grad { normalizer.clone() } else { empty() })
}
#[backend_extension(Cube, Autodiff, Fusion)]
trait EventLeafOps: Backend {
    #[fusion(meta = forward_meta)]
    fn event_leaf(potential: FloatTensor<Self>, evidence: FloatTensor<Self>, table: FloatTensor<Self>,
        maximum: FloatTensor<Self>, normalizer: FloatTensor<Self>, offset: FloatTensor<Self>,
        owners: IntTensor<Self>, coordinates: IntTensor<Self>, known: IntTensor<Self>, values: IntTensor<Self>,
        field: usize, queries: usize, classes: usize, rows: usize, positions: usize, has_evidence: bool)
        -> FloatTensor<Self>;
    #[fusion(meta = backward_meta)]
    fn event_leaf_backward(potential: FloatTensor<Self>, table: FloatTensor<Self>, normalizer: FloatTensor<Self>,
        owners: IntTensor<Self>, coordinates: IntTensor<Self>, known: IntTensor<Self>, values: IntTensor<Self>,
        grad: FloatTensor<Self>, field: usize, queries: usize, classes: usize, rows: usize, positions: usize,
        potential_grad: bool, table_grad: bool, normalizer_grad: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}
#[cube]
fn legal(coordinates: &View<i32>, known: &View<i32>, values: &View<i32>,
    owner: usize, event: usize, alias: usize, #[comptime] field: usize, classes: usize) -> bool {
    let coordinate = coordinates[event * coordinates.stride(0) + alias * coordinates.stride(1)];
    let fixed = known[owner * known.stride(0) + field * known.stride(1)] != 0i32;
    let value = values[owner * values.stride(0) + field * values.stride(1)];
    coordinate >= 0i32 && coordinate < i32::cast_from(classes) && (!fixed || coordinate == value)
}
#[cube(launch, address_type = "dynamic")]
fn forward_kernel(potential: &View<f32>, evidence: &View<f32>, table: &View<f32>,
    maximum: &View<f32>, normalizer: &View<f32>, offset: &View<f32>,
    owners: &View<i32>, coordinates: &View<i32>, known: &View<i32>, values: &View<i32>, output: &mut View<f32>,
    #[comptime] field: usize, queries_arg: InputScalar, classes_arg: InputScalar,
    rows_arg: InputScalar, positions_arg: InputScalar, #[comptime] has_evidence: bool) {
    let queries=usize::cast_from(queries_arg.get::<u64>());
    let classes=usize::cast_from(classes_arg.get::<u64>());
    let rows=usize::cast_from(rows_arg.get::<u64>());
    let positions=usize::cast_from(positions_arg.get::<u64>());
    let index = ABSOLUTE_POS as usize;
    let states = table.shape(1);
    let aliases = coordinates.shape(1);
    if index >= coordinates.shape(0) * aliases * states { terminate!(); }
    let state = index % states;
    let alias = (index / states) % aliases;
    let event = index / (states * aliases);
    let owner = usize::cast_from(owners[event * owners.stride(0)]);
    let mut result_high = f32::cast_from(f32::NEG_INFINITY);
    let mut result_low = f32::cast_from(0.0f32);
    if legal(coordinates, known, values, owner, event, alias, field, classes) {
        let coordinate = usize::cast_from(coordinates[event * coordinates.stride(0) + alias * coordinates.stride(1)]);
        let point = owner * classes + coordinate;
        let mut high = potential[point * potential.stride(0)];
        let mut low = f32::cast_from(0.0f32);
        if comptime!(has_evidence) {
            let combined = add_pair(LogPair { high, low }, LogPair { high: evidence[point * evidence.stride(0)], low: 0.0f32 });
            high = combined.high;
            low = combined.low;
        }
        let row = if rows == 1 { usize::cast_from(0u32) } else { owner / queries };
        let weight = table[(row * positions + coordinate) * table.stride(0) + state * table.stride(1)];
        let weighted = add_pair(LogPair { high, low }, LogPair { high: weight, low: 0.0f32 });
        let centered = add_pair(weighted, LogPair { high: -maximum[owner * maximum.stride(0) + state * maximum.stride(1)], low: 0.0f32 });
        let normalized = add_pair(centered, LogPair { high: -normalizer[owner * normalizer.stride(0) + state * normalizer.stride(1)], low: 0.0f32 });
        let result = add_pair(normalized, LogPair { high: -offset[owner * offset.stride(0)], low: 0.0f32 });
        result_high = result.high;
        result_low = result.low;
    }
    let at = event * output.stride(0) + alias * output.stride(1) + state * output.stride(2);
    let low_at = at + output.stride(3);
    output[at] = result_high;
    output[low_at] = result_low;
}

// One thread owns all lists for one owner, so no atomic insertions or floating
// reductions reorder repeated events. Reverse insertion yields ascending alias
// indices in every list; masked aliases are never linked or read by the VJP.
#[cube(launch, address_type = "dynamic")]
fn groups_kernel(owners: &View<i32>, coordinates: &View<i32>, known: &View<i32>, values: &View<i32>,
    heads: &mut View<i32>, next: &mut View<i32>, #[comptime] field: usize) {
    let classes=heads.shape(1);
    let owner = ABSOLUTE_POS as usize;
    if owner >= heads.shape(0) { terminate!(); }
    for coordinate in 0..classes {
        let at = owner * heads.stride(0) + coordinate * heads.stride(1);
        heads[at] = -1i32;
    }
    for reverse_event in 0..owners.shape(0) {
        let event = owners.shape(0) - 1 - reverse_event;
        if owners[event * owners.stride(0)] == i32::cast_from(owner) {
            for reverse_alias in 0..coordinates.shape(1) {
                let alias = coordinates.shape(1) - 1 - reverse_alias;
                if legal(coordinates, known, values, owner, event, alias, field, classes) {
                    let coordinate = usize::cast_from(coordinates[event * coordinates.stride(0) + alias * coordinates.stride(1)]);
                    let at = owner * heads.stride(0) + coordinate * heads.stride(1);
                    let next_at = event * next.stride(0) + alias * next.stride(1);
                    let previous = heads[at];
                    next[next_at] = previous;
                    heads[at] = i32::cast_from(event * coordinates.shape(1) + alias);
                }
            }
        }
    }
}
#[cube]
fn upstream(grad: &View<f32>, point: usize, state: usize) -> f32 {
    let event = point / grad.shape(1);
    let alias = point % grad.shape(1);
    // Compensated addition follows LogValueAddOps: the high coordinate carries
    // the scalar adjoint; the low coordinate is a rounding residual, not a
    // second copy of that adjoint.
    grad[event * grad.stride(0) + alias * grad.stride(1) + state * grad.stride(2)]
}
#[cube]
fn next_point(next: &View<i32>, point: usize) -> i32 {
    next[(point / next.shape(1)) * next.stride(0) + (point % next.shape(1)) * next.stride(1)]
}
#[cube(launch, address_type = "dynamic")]
fn potential_backward_kernel(heads: &View<i32>, next: &View<i32>, grad: &View<f32>, output: &mut View<f32>) {
    let classes=heads.shape(1);
    let index = ABSOLUTE_POS as usize;
    if index >= heads.shape(0) * classes { terminate!(); }
    let owner = index / classes;
    let coordinate = index % classes;
    let mut point = heads[owner * heads.stride(0) + coordinate * heads.stride(1)];
    let mut total = 0.0f32;
    while point >= 0i32 {
        let p = usize::cast_from(point);
        for state in 0..grad.shape(2) { total += upstream(grad, p, state); }
        point = next_point(next, p);
    }
    let at = index * output.stride(0);
    output[at] = total;
}
#[cube(launch, address_type = "dynamic")]
fn table_backward_kernel(heads: &View<i32>, next: &View<i32>, grad: &View<f32>, output: &mut View<f32>,
    queries_arg: InputScalar, rows_arg: InputScalar, positions_arg: InputScalar) {
    let queries=usize::cast_from(queries_arg.get::<u64>());
    let rows=usize::cast_from(rows_arg.get::<u64>());
    let positions=usize::cast_from(positions_arg.get::<u64>());
    let classes=heads.shape(1);
    let index = ABSOLUTE_POS as usize;
    let states = output.shape(1);
    if index >= output.shape(0) * states { terminate!(); }
    let state = index % states;
    let coordinate = (index / states) % positions;
    let row = index / (states * positions);
    let mut total = 0.0f32;
    if coordinate < classes {
        let first = if rows == 1 { usize::cast_from(0u32) } else { row * queries };
        let last = if rows == 1 { heads.shape(0) } else { first + queries };
        for owner in first..last {
            let mut point = heads[owner * heads.stride(0) + coordinate * heads.stride(1)];
            while point >= 0i32 {
                let p = usize::cast_from(point);
                total += upstream(grad, p, state);
                point = next_point(next, p);
            }
        }
    }
    let at = (index / states) * output.stride(0) + state * output.stride(1);
    output[at] = total;
}
#[cube(launch, address_type = "dynamic")]
fn normalizer_backward_kernel(heads: &View<i32>, next: &View<i32>, grad: &View<f32>, output: &mut View<f32>) {
    let classes=heads.shape(1);
    let index = ABSOLUTE_POS as usize;
    let states = output.shape(1);
    if index >= output.shape(0) * states { terminate!(); }
    let owner = index / states;
    let state = index % states;
    let mut total = 0.0f32;
    for coordinate in 0..classes {
        let mut point = heads[owner * heads.stride(0) + coordinate * heads.stride(1)];
        while point >= 0i32 {
            let p = usize::cast_from(point);
            total -= upstream(grad, p, state);
            point = next_point(next, p);
        }
    }
    let at = owner * output.stride(0) + state * output.stride(1);
    output[at] = total;
}
// Document lengths/packing are launch metadata, not new kernel identities.
fn dimension(value:usize)->InputScalar {
    InputScalar::new(value as u64,cubecl::ir::UIntKind::U64)
}
fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let blocks = elements.div_ceil(128);
    let (mx, my, _) = client.properties().hardware.max_cube_count;
    let x = blocks.min(mx.min(u16::MAX as u32) as usize).max(1);
    let y = blocks.div_ceil(x).max(1);
    assert!(y <= my as usize, "event leaf dispatch exceeds device limits");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl EventLeafOps for CubeBackend {
    fn event_leaf(potential: CubeTensor, evidence: CubeTensor, table: CubeTensor, maximum: CubeTensor,
        normalizer: CubeTensor, offset: CubeTensor, owners: CubeTensor, coordinates: CubeTensor,
        known: CubeTensor, values: CubeTensor, field: usize, queries: usize, classes: usize,
        rows: usize, positions: usize, has_evidence: bool) -> CubeTensor {
        let shape = Shape::new([coordinates.shape()[0], coordinates.shape()[1], table.shape()[1], 2]);
        let output = Self::float_empty(shape.clone(), &potential.device, DType::F32.into());
        let elements = shape.num_elements() / 2;
        if elements > 0 {
            let client = potential.client.clone();
            forward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&potential, &evidence, &table, &maximum, &normalizer, &offset, &owners, &coordinates, &known, &values, &output]),
                potential.into_tensor_arg(), evidence.into_tensor_arg(), table.into_tensor_arg(), maximum.into_tensor_arg(),
                normalizer.into_tensor_arg(), offset.into_tensor_arg(), owners.into_tensor_arg(), coordinates.into_tensor_arg(),
                known.into_tensor_arg(), values.into_tensor_arg(), output.clone().into_tensor_arg(),
                field, dimension(queries), dimension(classes), dimension(rows), dimension(positions), has_evidence);
        }
        output
    }
    fn event_leaf_backward(potential: CubeTensor, table: CubeTensor, normalizer: CubeTensor,
        owners: CubeTensor, coordinates: CubeTensor, known: CubeTensor, values: CubeTensor, grad: CubeTensor,
        field: usize, queries: usize, classes: usize, rows: usize, positions: usize,
        potential_grad: bool, table_grad: bool, normalizer_grad: bool) -> (CubeTensor, CubeTensor, CubeTensor) {
        let client = potential.client.clone();
        let dp = Self::float_empty(if potential_grad { potential.shape() } else { Shape::new([0]) }, &potential.device, DType::F32.into());
        let dt = Self::float_empty(if table_grad { table.shape() } else { Shape::new([0]) }, &potential.device, DType::F32.into());
        let dn = Self::float_empty(if normalizer_grad { normalizer.shape() } else { Shape::new([0]) }, &potential.device, DType::F32.into());
        let owner_count = normalizer.shape()[0];
        let heads = Self::int_empty(Shape::new([owner_count, classes]), &potential.device, DType::I32.into());
        let next = Self::int_empty(coordinates.shape(), &potential.device, DType::I32.into());
        if owner_count > 0 {
            groups_kernel::launch(&client, dispatch(&client, owner_count), CubeDim::new_1d(128),
                circuit_address_type([&owners, &coordinates, &known, &values, &heads, &next]),
                owners.into_tensor_arg(), coordinates.into_tensor_arg(), known.into_tensor_arg(), values.into_tensor_arg(),
                heads.clone().into_tensor_arg(), next.clone().into_tensor_arg(), field);
        }
        if potential_grad && dp.shape().num_elements() > 0 {
            potential_backward_kernel::launch(&client, dispatch(&client, dp.shape().num_elements()), CubeDim::new_1d(128),
                circuit_address_type([&heads, &next, &grad, &dp]), heads.clone().into_tensor_arg(), next.clone().into_tensor_arg(),
                grad.clone().into_tensor_arg(), dp.clone().into_tensor_arg());
        }
        if table_grad && dt.shape().num_elements() > 0 {
            table_backward_kernel::launch(&client, dispatch(&client, dt.shape().num_elements()), CubeDim::new_1d(128),
                circuit_address_type([&heads, &next, &grad, &dt]), heads.clone().into_tensor_arg(), next.clone().into_tensor_arg(),
                grad.clone().into_tensor_arg(), dt.clone().into_tensor_arg(), dimension(queries), dimension(rows), dimension(positions));
        }
        if normalizer_grad && dn.shape().num_elements() > 0 {
            normalizer_backward_kernel::launch(&client, dispatch(&client, dn.shape().num_elements()), CubeDim::new_1d(128),
                circuit_address_type([&heads, &next, &grad, &dn]), heads.into_tensor_arg(), next.into_tensor_arg(),
                grad.into_tensor_arg(), dn.clone().into_tensor_arg());
        }
        (dp, dt, dn)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    potential: B::FloatTensorPrimitive, table: B::FloatTensorPrimitive, normalizer: B::FloatTensorPrimitive,
    owners: B::IntTensorPrimitive, coordinates: B::IntTensorPrimitive, known: B::IntTensorPrimitive, values: B::IntTensorPrimitive,
    field: usize, queries: usize, classes: usize, rows: usize, positions: usize,
}
impl<B: Backend + EventLeafOps, C: CheckpointStrategy> EventLeafOps for Autodiff<B, C> {
    fn event_leaf(potential: FloatTensor<Self>, evidence: FloatTensor<Self>, table: FloatTensor<Self>,
        maximum: FloatTensor<Self>, normalizer: FloatTensor<Self>, offset: FloatTensor<Self>,
        owners: IntTensor<Self>, coordinates: IntTensor<Self>, known: IntTensor<Self>, values: IntTensor<Self>,
        field: usize, queries: usize, classes: usize, rows: usize, positions: usize, has_evidence: bool) -> FloatTensor<Self> {
        #[derive(Debug)] struct LeafBackward;
        impl<B: Backend + EventLeafOps> Backward<B, 4> for LeafBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [np, ne, nt, nn] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { potential, table, normalizer, owners, coordinates, known, values,
                    field, queries, classes, rows, positions } = ops.state;
                let (dp, dt, dn) = B::event_leaf_backward(potential, table, normalizer, owners, coordinates, known, values,
                    grad, field, queries, classes, rows, positions, np.is_some() || ne.is_some(), nt.is_some(), nn.is_some());
                for node in [np, ne].into_iter().flatten() { grads.register::<B>(node.id, dp.clone()); }
                if let Some(node) = nt { grads.register::<B>(node.id, dt); }
                if let Some(node) = nn { grads.register::<B>(node.id, dn); }
            }
        }
        let nodes = [potential.node(), evidence.node(), table.node(), normalizer.node()];
        let (potential, evidence, table, normalizer) =
            (potential.into_primitive(), evidence.into_primitive(), table.into_primitive(), normalizer.into_primitive());
        let output = B::event_leaf(potential.clone(), evidence, table.clone(), Self::inner(maximum), normalizer.clone(), Self::inner(offset),
            owners.clone(), coordinates.clone(), known.clone(), values.clone(), field, queries, classes, rows, positions, has_evidence);
        match LeafBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(BackwardState { potential, table, normalizer, owners, coordinates, known, values,
                field, queries, classes, rows, positions }, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn event_leaf_backward(potential: FloatTensor<Self>, table: FloatTensor<Self>, normalizer: FloatTensor<Self>,
        owners: IntTensor<Self>, coordinates: IntTensor<Self>, known: IntTensor<Self>, values: IntTensor<Self>, grad: FloatTensor<Self>,
        field: usize, queries: usize, classes: usize, rows: usize, positions: usize,
        potential_grad: bool, table_grad: bool, normalizer_grad: bool) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dp, dt, dn) = B::event_leaf_backward(Self::inner(potential), Self::inner(table), Self::inner(normalizer),
            owners, coordinates, known, values, Self::inner(grad), field, queries, classes, rows, positions,
            potential_grad, table_grad, normalizer_grad);
        (Self::from_inner(dp), Self::from_inner(dt), Self::from_inner(dn))
    }
}

/// Owner indices must address the shared bank. Coordinates may be illegal;
/// illegal or hard-evidence-incompatible aliases have exactly zero support.
/// `rows == 1` broadcasts the table; otherwise table row is `owner / queries`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn event_leaf(potential: Tensor<1>, evidence: Option<Tensor<1>>, table: Tensor<2>,
    maximum: Tensor<2>, normalizer: Tensor<2>, offset: Tensor<2>, owners: Tensor<1, Int>,
    coordinates: Tensor<2, Int>, hard_known: Tensor<2, Bool>, hard_values: Tensor<2, Int>,
    field: usize, queries: usize, classes: usize, rows: usize, positions: usize) -> LogValue<3> {
    let [count, aliases] = coordinates.dims();
    let [owner_count, states] = normalizer.dims();
    assert!(field < 5 && queries > 0 && classes > 0 && states > 0 && positions >= classes);
    assert!(classes <= i32::MAX as usize && owner_count <= i32::MAX as usize);
    assert!(count.checked_mul(aliases).is_some_and(|n| n <= i32::MAX as usize));
    assert!(rows == 1 || rows.checked_mul(queries) == Some(owner_count));
    assert_eq!(potential.dims(), [owner_count.checked_mul(classes).expect("event potential extent")]);
    assert_eq!(table.dims(), [rows.checked_mul(positions).expect("event table extent"), states]);
    assert_eq!(maximum.dims(), [owner_count, states]);
    assert_eq!(offset.dims(), [owner_count, 1]);
    assert_eq!(owners.dims(), [count]);
    assert_eq!(hard_known.dims(), [owner_count, 5]);
    assert_eq!(hard_values.dims(), [owner_count, 5]);
    if let Some(value) = &evidence { assert_eq!(value.dims(), potential.dims()); assert_eq!(value.dtype(), DType::F32); }
    assert_eq!(potential.dtype(), DType::F32);
    for value in [&table, &maximum, &normalizer, &offset] { assert_eq!(value.dtype(), DType::F32); }
    if count * aliases == 0 { return LogValue::from_tensor(Tensor::zeros([count, aliases, states], &potential.device())); }
    let has_evidence = evidence.is_some();
    let evidence = evidence.unwrap_or_else(|| potential.clone().inner());
    let output = <burn::backend::Dispatch as EventLeafOps>::event_leaf(
        potential.into_dispatch(), evidence.into_dispatch(), table.into_dispatch(), maximum.inner().into_dispatch(),
        normalizer.into_dispatch(), offset.inner().into_dispatch(), owners.inner().cast(IntDType::I32).into_dispatch(),
        coordinates.inner().cast(IntDType::I32).into_dispatch(), hard_known.inner().int().cast(IntDType::I32).into_dispatch(),
        hard_values.inner().cast(IntDType::I32).into_dispatch(), field, queries, classes, rows, positions, has_evidence);
    LogValue::from_packed(Tensor::from_dispatch(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use burn::tensor::{IndexingUpdateOp, TensorData};

    fn view(values: Vec<f32>, [rows, columns]: [usize; 2], strided: bool, device: &Device) -> Tensor<2> {
        if !strided { return Tensor::from_data(TensorData::new(values, [rows, columns]), device); }
        let mut storage = vec![f32::NAN; columns * (rows + 1)];
        for row in 0..rows { for column in 0..columns {
            storage[column * (rows + 1) + row] = values[row * columns + column];
        }}
        Tensor::<2>::from_data(TensorData::new(storage, [columns, rows + 1]), device)
            .swap_dims(0, 1).slice([0..rows])
    }

    fn close<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) {
        assert_eq!(actual.dims(), expected.dims());
        let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
        let expected = expected.to_data().try_to_vec_as::<f32>().unwrap();
        for (index, (a, e)) in actual.into_iter().zip(expected).enumerate() {
            if e.is_finite() {
                assert!(a.is_finite() && (a - e).abs() <= 8.0e-5 * (1.0 + e.abs()),
                    "element {index}: {a} != {e}");
            } else { assert_eq!(a, e, "element {index}"); }
        }
    }

    fn close_gradient(actual: Tensor<2>, expected: Tensor<2>, support: Tensor<2, Bool>) {
        close(actual.clone(), expected);
        // A supported signed sum may round to zero in only one reduction
        // order. Exact zero is required by structural absence, not by the
        // rounded value of the mathematical gradient.
        let unsupported = actual.mask_fill(support, 0.0).to_data().try_to_vec_as::<f32>().unwrap();
        for (index, value) in unsupported.into_iter().enumerate() {
            assert_eq!(value, 0.0, "structurally unsupported gradient at {index}");
        }
    }

    // Test-only mathematical CUDA oracle. It intentionally expands tiny
    // gathers; production's grouped VJP never materializes these banks.
    // Cancel the fixture's common 1e8 coordinate first, independently of the
    // compensated implementation, so small evidence survives in the oracle.
    fn mathematical(input: &[Tensor<2>; 6], owners: Tensor<1, Int>, coordinates: Tensor<2, Int>,
        known: Tensor<2, Bool>, values: Tensor<2, Int>, rows: usize, has_evidence: bool) -> Tensor<3> {
        let [events, aliases] = coordinates.dims();
        let states = input[2].dims()[1];
        let bad = coordinates.clone().lower_elem(0).bool_or(coordinates.clone().greater_equal_elem(3));
        let safe = coordinates.clone().mask_fill(bad.clone(), 0);
        let owner = owners.clone().reshape([events, 1]).expand([events, aliases]).reshape([events * aliases]);
        let coordinate = safe.reshape([events * aliases]);
        let point = owner.clone() * 3 + coordinate.clone();
        let potential = input[0].clone().reshape([12]).select(0, point.clone()).reshape([events, aliases, 1]);
        let selected = |value: &Tensor<2>| value.clone().select(0, owners.clone()).reshape([events, 1, states]);
        let row = if rows == 1 { Tensor::<1, Int>::zeros([events * aliases], &coordinates.device()) } else { owner / 2 };
        let table_point = row * 4 + coordinate;
        let table = input[2].clone().select(0, table_point).reshape([events, aliases, states]);
        let mut score = potential - selected(&input[3].clone().inner().autodiff());
        if has_evidence {
            score = score + input[1].clone().reshape([12]).select(0, point).reshape([events, aliases, 1]);
        }
        score = score + table - selected(&input[4])
            - input[5].clone().inner().autodiff().select(0, owners.clone()).reshape([events, 1, 1]);
        let fixed = known.select(0, owners.clone()).slice([0..events, 2..3]);
        let supplied = values.select(0, owners).slice([0..events, 2..3]);
        let incompatible = fixed.bool_and(supplied.equal(coordinates).bool_not());
        score.mask_fill(bad.bool_or(incompatible).unsqueeze_dim::<3>(2).expand([events, aliases, states]), f32::NEG_INFINITY)
    }

    fn structural_support(reference: Tensor<3>, owners: Tensor<1, Int>, coordinates: Tensor<2, Int>,
        rows: usize) -> [Tensor<2, Bool>; 3] {
        let [events, aliases, states] = reference.dims();
        let device = reference.clone().inner().device();
        // Fixture source scores are finite before masking. Count live paths,
        // independently of signed upstream weights and their cancellation.
        let live = reference.inner().is_finite().int().cast(IntDType::I32);
        let owners = owners.inner().cast(IntDType::I32);
        let bad = coordinates.clone().lower_elem(0).bool_or(coordinates.clone().greater_equal_elem(3));
        let coordinate = coordinates.inner().mask_fill(bad, 0).reshape([events * aliases]).cast(IntDType::I32);
        let owner = owners.clone().reshape([events, 1]).expand([events, aliases]).reshape([events * aliases]);
        let point = owner.clone() * 3 + coordinate.clone();
        let potential = Tensor::<2, Int>::zeros([12, 1], &device).cast(IntDType::I32)
            .select_assign(0, point, live.clone().sum_dim(2).reshape([events * aliases, 1]), IndexingUpdateOp::Add)
            .greater_elem(0);
        let row = if rows == 1 { Tensor::<1, Int>::zeros([events * aliases], &device).cast(IntDType::I32) } else { owner / 2 };
        let table = Tensor::<2, Int>::zeros([rows * 4, states], &device).cast(IntDType::I32)
            .select_assign(0, row * 4 + coordinate, live.clone().reshape([events * aliases, states]), IndexingUpdateOp::Add)
            .greater_elem(0);
        let normalizer = Tensor::<2, Int>::zeros([4, states], &device).cast(IntDType::I32)
            .select_assign(0, owners, live.sum_dim(1).reshape([events, states]), IndexingUpdateOp::Add)
            .greater_elem(0);
        [potential, table, normalizer]
    }

    fn fixture(states: usize, rows: usize, has_evidence: bool, strided: bool, common: f32,
        tracked: usize, device: &Device) {
        let (owner_count, classes, positions, events, aliases) = (4, 3, 4, 5, 4);
        let shapes = [[owner_count * classes, 1], [owner_count * classes, 1], [rows * positions, states],
            [owner_count, states], [owner_count, states], [owner_count, 1]];
        let values: [Vec<f32>; 6] = [
            vec![common; owner_count * classes],
            (0..owner_count * classes).map(|i| (i as f32 - 6.0) / 13.0).collect(),
            (0..rows * positions * states).map(|i| (i % 19) as f32 / -17.0).collect(),
            vec![common; owner_count * states],
            (0..owner_count * states).map(|i| (i % 7) as f32 / 11.0).collect(),
            vec![0.3, -0.2, 0.7, -0.5],
        ];
        let actual: [Tensor<2>; 6] = std::array::from_fn(|i| {
            let tensor = view(values[i].clone(), shapes[i], strided, device);
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        let expected: [Tensor<2>; 6] = std::array::from_fn(|i| {
            let tensor = actual[i].clone().inner().autodiff();
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        // Unsorted repeated owners, unused owner 1, duplicate aliases, both
        // illegal directions, unknown garbage values, and incompatible hard
        // evidence. Source row padding is not in the coordinate domain.
        let owners = Tensor::<2, Int>::from_data(
            TensorData::new(vec![2i32, 0, 2, 3, 0, -9, -9, -9, -9, -9], [2, events]), device)
            .swap_dims(0, 1).slice([0..events, 0..1]).reshape([events]);
        let coordinates = Tensor::<2, Int>::from_data(TensorData::new(vec![
            1i32, 1, 0, -1, 0, 2, 0, 3, 2, 1, 1, 0, 0, 1, 2, 2, 2, 0, -1, 1,
        ], [events, aliases]), device);
        let hard_known = Tensor::<2, Int>::from_data(TensorData::new(vec![
            0i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
        ], [owner_count, 5]), device).greater_elem(0);
        let hard_values = Tensor::<2, Int>::from_data(TensorData::new(vec![
            -9i32, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, -9, 1, -9, -9, -9, -9, -9, -9, -9,
        ], [owner_count, 5]), device);
        let output = event_leaf(actual[0].clone().reshape([owner_count * classes]),
            has_evidence.then(||actual[1].clone().reshape([owner_count * classes])),
            actual[2].clone(), actual[3].clone(), actual[4].clone(), actual[5].clone(),
            owners.clone(), coordinates.clone(), hard_known.clone(), hard_values.clone(),
            2, 2, classes, rows, positions).value();
        let reference = mathematical(&expected, owners.clone(), coordinates.clone(), hard_known.clone(),
            hard_values.clone(), rows, has_evidence);
        close(output.clone(), reference.clone());
        let support = structural_support(reference.clone(), owners.clone(), coordinates.clone(), rows);
        let upstream = Tensor::<3>::from_data(TensorData::new(
            (0..events * aliases * states).map(|i| ((i * 7 % 23) as f32 - 11.0) / 7.0).collect::<Vec<_>>(),
            [events, aliases, states]), device);
        let gradients = (output.clone().mask_fill(output.equal_elem(f32::NEG_INFINITY), 0.0) * upstream.clone()).sum().backward();
        let reference_gradients = (reference.clone().mask_fill(reference.clone().equal_elem(f32::NEG_INFINITY), 0.0) * upstream).sum().backward();
        for i in 0..6 {
            let participates = tracked & (1 << i) != 0 && i != 3 && i != 5 && (i != 1 || has_evidence);
            if participates {
                let source = match i { 0 | 1 => 0, 2 => 1, 4 => 2, _ => unreachable!() };
                close_gradient(actual[i].grad(&gradients).expect("grouped leaf VJP"),
                    expected[i].grad(&reference_gradients).expect("mathematical leaf VJP"), support[source].clone());
            } else { assert!(actual[i].grad(&gradients).is_none(), "detached input {i}"); }
        }
        let detached = event_leaf(actual[0].clone().inner().reshape([owner_count * classes]),
            has_evidence.then(||actual[1].clone().inner().reshape([owner_count * classes])),
            actual[2].clone().inner(), actual[3].clone().inner(), actual[4].clone().inner(), actual[5].clone().inner(),
            owners, coordinates, hard_known, hard_values, 2, 2, classes, rows, positions);
        assert!(!detached.is_tracked());
        close(detached.value(), reference.clone().inner());
    }

    #[test]
    #[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
    fn event_leaf_values_and_grouped_gradients_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        for states in [1, 3, 64] { for rows in [1, 2] { for evidence in [false, true] {
            fixture(states, rows, evidence, true, 0.0, 63, &device);
        }}}
        fixture(3, 2, true, false, 1.0e8, 63, &device);
        for parent in [0, 1, 2, 4] { fixture(3, 2, true, true, 0.0, 1 << parent, &device); }
        for shape in [[0, 4], [5, 0]] {
            let empty = event_leaf(Tensor::zeros([12], &device), None,
                Tensor::zeros([8, 3], &device), Tensor::zeros([4, 3], &device),
                Tensor::zeros([4, 3], &device), Tensor::zeros([4, 1], &device),
                Tensor::zeros([shape[0]], &device), Tensor::zeros(shape, &device),
                Tensor::zeros([4, 5], &device), Tensor::zeros([4, 5], &device), 2, 2, 3, 2, 4);
            assert_eq!(empty.dims(), [shape[0], shape[1], 3]);
            assert!(!empty.is_tracked());
        }
    }
}
