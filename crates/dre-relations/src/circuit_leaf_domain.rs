//! Legal-domain leaf contractions with compact statistics and source-shaped VJPs.
//!
//! Owner CSR visits only legal coordinates; transposed table CSR visits only
//! owners using each source row/coordinate. Normalizer VJPs share temporary
//! adjoint-term tiles of at most64MiB, never a retained query-by-value-by-state bank.
//! Scalar state/owner sums keep their original order without floating atomics.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps, tensor::{FloatTensor, IntTensor},
    wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log::{LogValue, scalar::{LogPair, add_pair}};
use crate::circuit_log_fused::circuit_address_type;

/// Coordinates/owners are ordered owner first, then ascending legal coordinate.
/// Table points permute those entries by table row/coordinate, then owner.
#[derive(Debug, Clone)]
pub(crate) struct LeafDomain {
    pub coordinates: Tensor<1, Int>,
    pub owners: Tensor<1, Int>,
    pub owner_offsets: Tensor<1, Int>,
    pub table_offsets: Tensor<1, Int>,
    pub table_points: Tensor<1, Int>,
}

const ADJOINT_SCRATCH_BYTES:usize=64*1024*1024;
fn forward_meta(high: &TensorSpec, _low: &TensorSpec, table: &TensorSpec, _potential: &TensorSpec,
    _local_maximum: &TensorSpec, coordinates: &TensorSpec, _owners: &TensorSpec, _owner_offsets: &TensorSpec,
    _table_offsets: &TensorSpec, _table_points: &TensorSpec, normalized: &bool) -> (TensorSpec, TensorSpec) {
    let columns = if *normalized { table.shape[1] } else { table.shape[2] };
    let output = TensorSpec::new(Shape::new([high.shape[0], high.shape[1], columns]), DType::F32);
    let rows = if *normalized { coordinates.shape[0] } else { high.shape[0] * high.shape[1] * columns };
    (output, TensorSpec::new(Shape::new([rows, 3]), DType::F32))
}
fn backward_meta(high: &TensorSpec, _low: &TensorSpec, table: &TensorSpec, potential: &TensorSpec,
    _local_maximum: &TensorSpec, _coordinates: &TensorSpec, _owners: &TensorSpec, _owner_offsets: &TensorSpec,
    _table_offsets: &TensorSpec, _table_points: &TensorSpec, _stats: &TensorSpec, _grad: &TensorSpec,
    _normalized: &bool, high_grad: &bool, table_grad: &bool, potential_grad: &bool)
    -> (TensorSpec, TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *high_grad { high.clone() } else { empty() }, if *table_grad { table.clone() } else { empty() },
        if *potential_grad { potential.clone() } else { empty() })
}
#[backend_extension(Cube, Autodiff, Fusion)]
trait LeafDomainOps: Backend {
    #[fusion(meta = forward_meta)]
    fn domain_leaf(high: FloatTensor<Self>, low: FloatTensor<Self>, table: FloatTensor<Self>, potential: FloatTensor<Self>,
        local_maximum: FloatTensor<Self>, coordinates: IntTensor<Self>, owners: IntTensor<Self>, owner_offsets: IntTensor<Self>,
        table_offsets: IntTensor<Self>, table_points: IntTensor<Self>, normalized: bool) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn domain_leaf_backward(high: FloatTensor<Self>, low: FloatTensor<Self>, table: FloatTensor<Self>, potential: FloatTensor<Self>,
        local_maximum: FloatTensor<Self>, coordinates: IntTensor<Self>, owners: IntTensor<Self>, owner_offsets: IntTensor<Self>,
        table_offsets: IntTensor<Self>, table_points: IntTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        normalized: bool, high_grad: bool, table_grad: bool, potential_grad: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}
#[cube]
fn score(high: &View<f32>, low: &View<f32>, table: &View<f32>, potential: &View<f32>, local_maximum: &View<f32>,
    owner: usize, coordinate: usize, state: usize, #[comptime] normalized: bool) -> LogPair {
    let queries = high.shape(1);
    let batch = owner / queries;
    let query = owner % queries;
    let row = if table.shape(0) == 1 { 0usize } else { batch };
    let weight = table[row * table.stride(0) + coordinate * table.stride(1) + state * table.stride(2)];
    if comptime!(normalized) {
        let h = high[batch * high.stride(0) + query * high.stride(1) + state * high.stride(2)];
        let l = low[batch * low.stride(0) + query * low.stride(1) + state * low.stride(2)];
        let p = potential[batch * potential.stride(0) + query * potential.stride(1) + coordinate * potential.stride(2)];
        let m = local_maximum[batch * local_maximum.stride(0) + query * local_maximum.stride(1) + state * local_maximum.stride(2)];
        let combined = add_pair(LogPair { high: p, low: 0.0f32 }, LogPair { high: weight, low: 0.0f32 });
        add_pair(add_pair(combined, LogPair { high: -m, low: 0.0f32 }), LogPair { high: h, low: l })
    } else {
        let h = high[batch * high.stride(0) + query * high.stride(1) + coordinate * high.stride(2)];
        let l = low[batch * low.stride(0) + query * low.stride(1) + coordinate * low.stride(2)];
        add_pair(LogPair { high: h, low: l }, LogPair { high: weight, low: 0.0f32 })
    }
}
#[cube(launch, address_type = "dynamic")]
fn initialize_kernel(output: &mut View<f32>, #[comptime] absent: bool) {
    let index = ABSOLUTE_POS as usize;
    let columns = output.shape(2);
    let queries = output.shape(1);
    if index >= output.shape(0) * queries * columns { terminate!(); }
    let column = index % columns;
    let query = (index / columns) % queries;
    let batch = index / (columns * queries);
    let at = batch * output.stride(0) + query * output.stride(1) + column * output.stride(2);
    let value = if comptime!(absent) { f32::cast_from(f32::NEG_INFINITY) } else { f32::cast_from(0.0f32) };
    output[at] = value;
}
#[cube(launch, address_type = "dynamic")]
fn forward_kernel(high: &View<f32>, low: &View<f32>, table: &View<f32>, potential: &View<f32>, local_maximum: &View<f32>,
    coordinates: &View<i32>, owners: &View<i32>, offsets: &View<i32>, output: &mut View<f32>, stats: &mut View<f32>,
    #[comptime] normalized: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = table.shape(2);
    let mut owner = usize::cast_from(0u32);
    let mut coordinate = usize::cast_from(0u32);
    let mut state = usize::cast_from(0u32);
    let mut first = usize::cast_from(0u32);
    let mut last = usize::cast_from(0u32);
    if comptime!(normalized) {
        if index >= coordinates.shape(0) { terminate!(); }
        owner = usize::cast_from(owners[index * owners.stride(0)]);
        coordinate = usize::cast_from(coordinates[index * coordinates.stride(0)]);
        last = states;
    } else {
        if index >= high.shape(0) * high.shape(1) * states { terminate!(); }
        owner = index / states;
        state = index % states;
        first = usize::cast_from(offsets[owner * offsets.stride(0)]);
        last = usize::cast_from(offsets[(owner + 1) * offsets.stride(0)]);
    }
    let mut maximum = f32::cast_from(f32::NEG_INFINITY);
    let mut residual = f32::cast_from(0.0f32);
    for item in first..last {
        let i = if comptime!(normalized) { coordinate } else { usize::cast_from(coordinates[item * coordinates.stride(0)]) };
        let k = if comptime!(normalized) { item } else { state };
        let value = score(high, low, table, potential, local_maximum, owner, i, k, normalized);
        if value.high.is_nan() || value.low.is_nan() || value.high > maximum || (value.high == maximum && value.low > residual) {
            maximum = value.high;
            residual = value.low;
            if value.low.is_nan() { maximum = value.low; }
        }
    }
    let mut result = f32::cast_from(f32::NEG_INFINITY);
    let mut inverse = f32::cast_from(0.0f32);
    if maximum != f32::NEG_INFINITY {
        let mut total = 0.0f32;
        for item in first..last {
            let i = if comptime!(normalized) { coordinate } else { usize::cast_from(coordinates[item * coordinates.stride(0)]) };
            let k = if comptime!(normalized) { item } else { state };
            let value = score(high, low, table, potential, local_maximum, owner, i, k, normalized);
            total += ((value.high - maximum) + (value.low - residual)).exp();
        }
        let combined = add_pair(LogPair { high: maximum, low: residual }, LogPair { high: total.ln(), low: 0.0f32 });
        result = combined.high + combined.low;
        inverse = 1.0f32 / total;
    }
    let column = if comptime!(normalized) { coordinate } else { state };
    let batch = owner / high.shape(1);
    let query = owner % high.shape(1);
    let out = batch * output.stride(0) + query * output.stride(1) + column * output.stride(2);
    output[out] = result;
    let at = index * stats.stride(0);
    let stride = stats.stride(1);
    stats[at] = maximum;
    stats[at + stride] = residual;
    stats[at + 2 * stride] = inverse;
}
#[cube]
fn coefficient(high:&View<f32>,low:&View<f32>,table:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    owner:usize,coordinate:usize,state:usize,maximum:f32,residual:f32,inverse:f32,#[comptime] normalized:bool)->f32 {
    let value=score(high,low,table,potential,local_maximum,owner,coordinate,state,normalized);
    ((value.high-maximum)+(value.low-residual)).exp()*inverse
}

#[cube]
fn adjoint(high:&View<f32>,low:&View<f32>,table:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    stats:&View<f32>,grad:&View<f32>,owner:usize,coordinate:usize,state:usize,point:usize,
    #[comptime] normalized:bool)->f32 {
    let stat_row=if comptime!(normalized){point}else{owner*table.shape(2)+state};
    let at=stat_row*stats.stride(0);let maximum=stats[at];let mut result=0.0f32;
    // Absence must bypass upstream multiplication, including NaN upstreams.
    // Supported zeros still multiply: suppressing them would hide NaN/+inf.
    if maximum!=f32::NEG_INFINITY {
        let factor=coefficient(high,low,table,potential,local_maximum,owner,coordinate,state,maximum,
            stats[at+stats.stride(1)],stats[at+2*stats.stride(1)],normalized);
        let column=if comptime!(normalized){coordinate}else{state};
        let batch=owner/high.shape(1);let query=owner%high.shape(1);
        let upstream=grad[batch*grad.stride(0)+query*grad.stride(1)+column*grad.stride(2)];
        result=factor*upstream;
    }
    result
}

/// One point per thread keeps each scalar state sum in its original order.
/// Weighted adjoint terms transpose through a padded 32-state by 128-point
/// shared tile, then warps store contiguous states into point-major scratch.
/// The table consumer adds those exact terms without repeating source lookups.
#[cube(launch,address_type="dynamic")]
fn normalizer_high_kernel(high:&View<f32>,low:&View<f32>,table:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    coordinates:&View<i32>,owners:&View<i32>,stats:&View<f32>,grad:&View<f32>,output:&mut View<f32>,
    adjoint_terms:&mut View<f32>,point_first_arg:InputScalar,point_last_arg:InputScalar,
    state_first_arg:InputScalar,state_last_arg:InputScalar,#[comptime] cache:bool) {
    let point_first=usize::cast_from(point_first_arg.get::<u64>());
    let point_last=usize::cast_from(point_last_arg.get::<u64>());
    let state_first=usize::cast_from(state_first_arg.get::<u64>());
    let state_last=usize::cast_from(state_last_arg.get::<u64>());
    let cube=CUBE_POS as usize;let unit=UNIT_POS as usize;
    if cube>=(point_last-point_first+127)/128 {terminate!();}
    let point=point_first+cube*128+unit;let live=point<point_last;
    let mut owner=usize::cast_from(0u32);let mut coordinate=usize::cast_from(0u32);
    if live {
        owner=usize::cast_from(owners[point*owners.stride(0)]);
        coordinate=usize::cast_from(coordinates[point*coordinates.stride(0)]);
    }
    let batch=owner/high.shape(1);let query=owner%high.shape(1);let states=table.shape(2);
    let destination=batch*output.stride(0)+query*output.stride(1)+coordinate*output.stride(2);
    let mut total=0.0f32;
    if live&&state_first>0 {total=output[destination];}
    if comptime!(cache) {
        // Stride 129 avoids bank conflicts in both point-wise writes and the
        // state-wise transpose. All lanes, including point tails, cross barriers.
        let mut terms=Shared::new_slice(32usize*129usize);
        let tiles=(state_last-state_first+31)/32;
        for tile in 0..tiles {
            let state_start=state_first+tile*32;
            for column in 0..32usize {
                let state=state_start+column;let mut term=0.0f32;
                if live&&state<state_last {
                    let at=(owner*states+state)*stats.stride(0);let maximum=stats[at];
                    if maximum!=f32::NEG_INFINITY {
                        let factor=coefficient(high,low,table,potential,local_maximum,owner,coordinate,state,maximum,
                            stats[at+stats.stride(1)],stats[at+2*stats.stride(1)],false);
                        let upstream=grad[batch*grad.stride(0)+query*grad.stride(1)+state*grad.stride(2)];
                        // Keep coefficient rounding before the upstream product,
                        // and do not multiply absent terms by NaN upstreams.
                        term=factor*upstream;
                    }
                    total+=term;
                }
                terms[column*129+unit]=term;
            }
            sync_cube();
            for column in 0..32usize {
                let flat=unit+column*128;
                let point_lane=flat/32;let state_lane=flat%32;
                let stored_point=point_first+cube*128+point_lane;
                let state=state_start+state_lane;
                if stored_point<point_last&&state<state_last {
                    let index=(stored_point-point_first)*(state_last-state_first)+state-state_first;
                    let destination=index*adjoint_terms.stride(0);
                    adjoint_terms[destination]=terms[state_lane*129+point_lane];
                }
            }
            sync_cube();
        }
    }else {
        // A high-only VJP uses the same coefficient/absence arithmetic without
        // allocating shared or global adjoint-term storage.
        if live {
            for state in state_first..state_last {
                total+=adjoint(high,low,table,potential,local_maximum,stats,grad,owner,coordinate,state,point,false);
            }
        }
    }
    if live {output[destination]=total;}
}

#[cube(launch,address_type="dynamic")]
fn mixture_high_kernel(high:&View<f32>,low:&View<f32>,table:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    coordinates:&View<i32>,offsets:&View<i32>,stats:&View<f32>,grad:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;let states=table.shape(2);
    if index>=high.shape(0)*high.shape(1)*states {terminate!();}
    let owner=index/states;let state=index%states;
    let first=usize::cast_from(offsets[owner*offsets.stride(0)]);
    let last=usize::cast_from(offsets[(owner+1)*offsets.stride(0)]);let mut total=0.0f32;
    for point in first..last {
        let coordinate=usize::cast_from(coordinates[point*coordinates.stride(0)]);
        total+=adjoint(high,low,table,potential,local_maximum,stats,grad,owner,coordinate,state,point,true);
    }
    let batch=owner/high.shape(1);let query=owner%high.shape(1);
    let at=batch*output.stride(0)+query*output.stride(1)+state*output.stride(2);output[at]=total;
}

#[cube]
fn point_bound(points:&View<i32>,first:usize,last:usize,needle:usize)->usize {
    let mut lower=first;let mut upper=last;
    while lower<upper {
        let middle=lower+(upper-lower)/2;
        if usize::cast_from(points[middle*points.stride(0)])<needle {lower=middle+1;}else{upper=middle;}
    }
    lower
}

#[cube(launch,address_type="dynamic")]
fn table_backward_kernel(high:&View<f32>,low:&View<f32>,table:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    owners:&View<i32>,offsets:&View<i32>,points:&View<i32>,stats:&View<f32>,grad:&View<f32>,adjoint_terms:&View<f32>,
    output:&mut View<f32>,point_first_arg:InputScalar,point_last_arg:InputScalar,state_first_arg:InputScalar,
    state_last_arg:InputScalar,#[comptime] normalized:bool,#[comptime] cached:bool) {
    let point_first=usize::cast_from(point_first_arg.get::<u64>());
    let point_last=usize::cast_from(point_last_arg.get::<u64>());
    let state_first=usize::cast_from(state_first_arg.get::<u64>());
    let state_last=usize::cast_from(state_last_arg.get::<u64>());
    let index=ABSOLUTE_POS as usize;let state_count=state_last-state_first;let values=table.shape(1);
    if index>=table.shape(0)*values*state_count {terminate!();}
    let state=state_first+index%state_count;let group=index/state_count;
    let coordinate=group%values;let row=group/values;
    let mut first=usize::cast_from(offsets[group*offsets.stride(0)]);
    let mut last=usize::cast_from(offsets[(group+1)*offsets.stride(0)]);
    if comptime!(cached) {
        if first==last {terminate!();}
        let minimum=usize::cast_from(points[first*points.stride(0)]);
        let maximum=usize::cast_from(points[(last-1)*points.stride(0)]);
        if maximum<point_first||minimum>=point_last {terminate!();}
        first=point_bound(points,first,last,point_first);
        last=point_bound(points,first,last,point_last);
        if first==last {terminate!();}
    }
    let at=row*output.stride(0)+coordinate*output.stride(1)+state*output.stride(2);
    let mut total=0.0f32;
    if comptime!(cached) {total=output[at];}
    for entry in first..last {
        let point=usize::cast_from(points[entry*points.stride(0)]);
        if comptime!(cached) {
            // The producer already applied support and upstream multiplication.
            // Append each original term, including supported zero * NaN.
            let index=(point-point_first)*state_count+state-state_first;
            total+=adjoint_terms[index*adjoint_terms.stride(0)];
        }else {
            let owner=usize::cast_from(owners[point*owners.stride(0)]);
            total+=adjoint(high,low,table,potential,local_maximum,stats,grad,owner,coordinate,state,point,normalized);
        }
    }
    output[at]=total;
}
#[cube(launch, address_type = "dynamic")]
fn potential_backward_kernel(high: &View<f32>, coordinates: &View<i32>, owners: &View<i32>, stats: &View<f32>, grad: &View<f32>, output: &mut View<f32>) {
    let point = ABSOLUTE_POS as usize;
    if point >= coordinates.shape(0) { terminate!(); }
    let owner = usize::cast_from(owners[point * owners.stride(0)]);
    let coordinate = usize::cast_from(coordinates[point * coordinates.stride(0)]);
    let batch = owner / high.shape(1);
    let query = owner % high.shape(1);
    let maximum = stats[point * stats.stride(0)];
    let mut result = f32::cast_from(0.0f32);
    if maximum != f32::NEG_INFINITY {
        if maximum.is_nan() || maximum == f32::INFINITY { result = maximum - maximum; }
        else { result = grad[batch * grad.stride(0) + query * grad.stride(1) + coordinate * grad.stride(2)]; }
    }
    let at = batch * output.stride(0) + query * output.stride(1) + coordinate * output.stride(2);
    output[at] = result;
}
fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let blocks = elements.div_ceil(128);
    let (mx, my, _) = client.properties().hardware.max_cube_count;
    let maximum=mx.min(u16::MAX as u32) as usize;
    let y=blocks.div_ceil(maximum).max(1);
    let x=blocks.div_ceil(y).max(1);
    assert!(y <= my as usize, "leaf domain dispatch exceeds device limits");
    CubeCount::Static(x as u32, y as u32, 1)
}

fn index_arg(value:usize)->InputScalar {
    InputScalar::new(value as u64,cubecl::ir::UIntKind::U64)
}
fn initialize(tensor: &CubeTensor, absent: bool) {
    let elements = tensor.shape().num_elements();
    if elements > 0 {
        let client = &tensor.client;
        initialize_kernel::launch(client, dispatch(client, elements), CubeDim::new_1d(128),
            circuit_address_type([tensor]), tensor.clone().into_tensor_arg(), absent);
    }
}
impl LeafDomainOps for CubeBackend {
    fn domain_leaf(high: CubeTensor, low: CubeTensor, table: CubeTensor, potential: CubeTensor, local_maximum: CubeTensor,
        coordinates: CubeTensor, owners: CubeTensor, owner_offsets: CubeTensor, _table_offsets: CubeTensor, _table_points: CubeTensor,
        normalized: bool) -> (CubeTensor, CubeTensor) {
        let client = high.client.clone();
        let columns = if normalized { table.shape()[1] } else { table.shape()[2] };
        let output = Self::float_empty(Shape::new([high.shape()[0], high.shape()[1], columns]), &high.device, DType::F32.into());
        let elements = if normalized { coordinates.shape()[0] } else { high.shape()[0] * high.shape()[1] * columns };
        let stats = Self::float_empty(Shape::new([elements, 3]), &high.device, DType::F32.into());
        if normalized { initialize(&output, true); }
        if elements > 0 {
            forward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&high, &low, &table, &potential, &local_maximum, &coordinates, &owners, &owner_offsets, &output, &stats]),
                high.into_tensor_arg(), low.into_tensor_arg(), table.into_tensor_arg(), potential.into_tensor_arg(), local_maximum.into_tensor_arg(),
                coordinates.into_tensor_arg(), owners.into_tensor_arg(), owner_offsets.into_tensor_arg(),
                output.clone().into_tensor_arg(), stats.clone().into_tensor_arg(), normalized);
        }
        (output, stats)
    }
    fn domain_leaf_backward(high: CubeTensor, low: CubeTensor, table: CubeTensor, potential: CubeTensor, local_maximum: CubeTensor,
        coordinates: CubeTensor, owners: CubeTensor, owner_offsets: CubeTensor, table_offsets: CubeTensor, table_points: CubeTensor,
        stats: CubeTensor, grad: CubeTensor, normalized: bool, high_grad: bool, table_grad: bool, potential_grad: bool)
        -> (CubeTensor, CubeTensor, CubeTensor) {
        let client = high.client.clone();
        let dh = Self::float_empty(if high_grad { high.shape() } else { Shape::new([0]) }, &high.device, DType::F32.into());
        let dt = Self::float_empty(if table_grad { table.shape() } else { Shape::new([0]) }, &high.device, DType::F32.into());
        let dp = Self::float_empty(if potential_grad { potential.shape() } else { Shape::new([0]) }, &high.device, DType::F32.into());
        let points=coordinates.shape()[0];let states=table.shape()[2];
        let consume_table=|adjoint_terms:&CubeTensor,point_first:usize,point_last:usize,
            state_first:usize,state_last:usize,cached:bool| {
            let elements=table.shape()[0]*table.shape()[1]*(state_last-state_first);
            if table_grad&&elements>0 {
                table_backward_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
                    circuit_address_type([&high,&low,&table,&potential,&local_maximum,&owners,&table_offsets,&table_points,
                        &stats,&grad,adjoint_terms,&dt]),
                    high.clone().into_tensor_arg(),low.clone().into_tensor_arg(),table.clone().into_tensor_arg(),
                    potential.clone().into_tensor_arg(),local_maximum.clone().into_tensor_arg(),owners.clone().into_tensor_arg(),
                    table_offsets.clone().into_tensor_arg(),table_points.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),
                    grad.clone().into_tensor_arg(),adjoint_terms.clone().into_tensor_arg(),dt.clone().into_tensor_arg(),
                    index_arg(point_first),index_arg(point_last),index_arg(state_first),index_arg(state_last),normalized,cached);
            }
        };
        if !normalized&&high_grad {
            initialize(&dh,false);
            let produce=|adjoint_terms:&CubeTensor,point_first:usize,point_last:usize,
                state_first:usize,state_last:usize,cache:bool| {
                let threads=point_last-point_first;
                if threads>0 {
                    normalizer_high_kernel::launch(&client,dispatch(&client,threads),CubeDim::new_1d(128),
                        circuit_address_type([&high,&low,&table,&potential,&local_maximum,&coordinates,&owners,&stats,&grad,&dh,adjoint_terms]),
                        high.clone().into_tensor_arg(),low.clone().into_tensor_arg(),table.clone().into_tensor_arg(),
                        potential.clone().into_tensor_arg(),local_maximum.clone().into_tensor_arg(),coordinates.clone().into_tensor_arg(),
                        owners.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),grad.clone().into_tensor_arg(),
                        dh.clone().into_tensor_arg(),adjoint_terms.clone().into_tensor_arg(),
                        index_arg(point_first),index_arg(point_last),index_arg(state_first),index_arg(state_last),cache);
                }
            };
            if table_grad {
                initialize(&dt,false);
                if points>0 {
                    let capacity=ADJOINT_SCRATCH_BYTES/std::mem::size_of::<f32>();
                    let state_capacity=states.min(capacity);
                    let point_capacity=(capacity/state_capacity).min(points);
                    // One-dimensional storage bounds physical scratch even when
                    // the backend aligns rows. Nothing is saved in AD state.
                    let adjoint_terms=Self::float_empty(Shape::new([point_capacity*state_capacity]),&high.device,DType::F32.into());
                    let mut point_first=0;
                    while point_first<points {
                        let point_last=(point_first+point_capacity).min(points);let mut state_first=0;
                        while state_first<states {
                            let state_last=(state_first+state_capacity).min(states);
                            produce(&adjoint_terms,point_first,point_last,state_first,state_last,true);
                            // Chunks append each original owner term, not a
                            // regrouped chunk partial or an atomic reduction.
                            consume_table(&adjoint_terms,point_first,point_last,state_first,state_last,true);
                            state_first=state_last;
                        }
                        point_first=point_last;
                    }
                }
            }else {
                // The cache stores compile away: no unrequested scratch or
                // table work is allocated for a high-only normalizer VJP.
                produce(&dh,0,points,0,states,false);
            }
        }else {
            if high_grad&&high.shape().num_elements()>0 {
                mixture_high_kernel::launch(&client,dispatch(&client,high.shape().num_elements()),CubeDim::new_1d(128),
                    circuit_address_type([&high,&low,&table,&potential,&local_maximum,&coordinates,&owner_offsets,&stats,&grad,&dh]),
                    high.clone().into_tensor_arg(),low.clone().into_tensor_arg(),table.clone().into_tensor_arg(),
                    potential.clone().into_tensor_arg(),local_maximum.clone().into_tensor_arg(),coordinates.clone().into_tensor_arg(),
                    owner_offsets.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),grad.clone().into_tensor_arg(),dh.clone().into_tensor_arg());
            }
            // The same coefficient helper computes the requested table VJP
            // directly when there is no second normalizer consumer.
            consume_table(&high,0,points,0,states,false);
        }
        if potential_grad {
            initialize(&dp, false);
            if normalized && coordinates.shape()[0] > 0 {
                potential_backward_kernel::launch(&client, dispatch(&client, coordinates.shape()[0]), CubeDim::new_1d(128),
                    circuit_address_type([&high, &coordinates, &owners, &stats, &grad, &dp]), high.into_tensor_arg(), coordinates.into_tensor_arg(),
                    owners.into_tensor_arg(), stats.into_tensor_arg(), grad.into_tensor_arg(), dp.clone().into_tensor_arg());
            }
        }
        (dh, dt, dp)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    high: B::FloatTensorPrimitive, low: B::FloatTensorPrimitive, table: B::FloatTensorPrimitive, potential: B::FloatTensorPrimitive,
    local_maximum: B::FloatTensorPrimitive, coordinates: B::IntTensorPrimitive, owners: B::IntTensorPrimitive,
    owner_offsets: B::IntTensorPrimitive, table_offsets: B::IntTensorPrimitive, table_points: B::IntTensorPrimitive,
    stats: B::FloatTensorPrimitive, normalized: bool,
}
impl<B: Backend + LeafDomainOps, C: CheckpointStrategy> LeafDomainOps for Autodiff<B, C> {
    fn domain_leaf(high: FloatTensor<Self>, low: FloatTensor<Self>, table: FloatTensor<Self>, potential: FloatTensor<Self>,
        local_maximum: FloatTensor<Self>, coordinates: IntTensor<Self>, owners: IntTensor<Self>, owner_offsets: IntTensor<Self>,
        table_offsets: IntTensor<Self>, table_points: IntTensor<Self>, normalized: bool) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct DomainBackward;
        impl<B: Backend + LeafDomainOps> Backward<B, 4> for DomainBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nh, nl, nt, np] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { high, low, table, potential, local_maximum, coordinates, owners, owner_offsets,
                    table_offsets, table_points, stats, normalized } = ops.state;
                let (dh, dt, dp) = B::domain_leaf_backward(high, low, table, potential, local_maximum, coordinates, owners,
                    owner_offsets, table_offsets, table_points, stats, grad, normalized, nh.is_some() || nl.is_some(), nt.is_some(), np.is_some());
                for node in [nh, nl].into_iter().flatten() { grads.register::<B>(node.id, dh.clone()); }
                if let Some(node) = nt { grads.register::<B>(node.id, dt); }
                if let Some(node) = np { grads.register::<B>(node.id, dp); }
            }
        }
        let nodes = [high.node(), low.node(), table.node(), potential.node()];
        let (high, low, table, potential, local_maximum) =
            (high.into_primitive(), low.into_primitive(), table.into_primitive(), potential.into_primitive(), Self::inner(local_maximum));
        let (output, stats) = B::domain_leaf(high.clone(), low.clone(), table.clone(), potential.clone(), local_maximum.clone(),
            coordinates.clone(), owners.clone(), owner_offsets.clone(), table_offsets.clone(), table_points.clone(), normalized);
        let output = match DomainBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(BackwardState { high, low, table, potential, local_maximum, coordinates, owners,
                owner_offsets, table_offsets, table_points, stats: stats.clone(), normalized }, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        };
        (output, Self::from_inner(stats))
    }
    fn domain_leaf_backward(high: FloatTensor<Self>, low: FloatTensor<Self>, table: FloatTensor<Self>, potential: FloatTensor<Self>,
        local_maximum: FloatTensor<Self>, coordinates: IntTensor<Self>, owners: IntTensor<Self>, owner_offsets: IntTensor<Self>,
        table_offsets: IntTensor<Self>, table_points: IntTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>, normalized: bool,
        high_grad: bool, table_grad: bool, potential_grad: bool) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dh, dt, dp) = B::domain_leaf_backward(Self::inner(high), Self::inner(low), Self::inner(table), Self::inner(potential),
            Self::inner(local_maximum), coordinates, owners, owner_offsets, table_offsets, table_points, Self::inner(stats), Self::inner(grad),
            normalized, high_grad, table_grad, potential_grad);
        (Self::from_inner(dh), Self::from_inner(dt), Self::from_inner(dp))
    }
}
fn product(high: LogValue<3>, table: Tensor<3>, potential: Tensor<3>, local_maximum: Tensor<3>, domain: &LeafDomain,
    normalized: bool) -> (Tensor<3>, Tensor<2>) {
    let [batch, queries, inner] = high.dims();
    let [rows, values, states] = table.dims();
    let owners = batch.checked_mul(queries).expect("leaf owners");
    let points = domain.coordinates.dims()[0];
    assert!(rows == 1 || rows == batch);
    assert!(values > 0 && states > 0 && values <= i32::MAX as usize && owners <= i32::MAX as usize && points <= i32::MAX as usize);
    assert_eq!(inner, if normalized { states } else { values });
    assert_eq!(high.low.dims(), high.high.dims());
    assert_eq!(domain.owners.dims(), [points]);
    assert_eq!(domain.table_points.dims(), [points]);
    assert_eq!(domain.owner_offsets.dims(), [owners + 1]);
    assert_eq!(domain.table_offsets.dims(), [rows.checked_mul(values).expect("leaf table groups") + 1]);
    if normalized { assert_eq!(potential.dims(), [batch, queries, values]); assert_eq!(local_maximum.dims(), [batch, queries, states]); }
    for value in [&high.high, &high.low, &table, &potential, &local_maximum] { assert_eq!(value.dtype(), DType::F32); }
    let (output, stats) = <burn::backend::Dispatch as LeafDomainOps>::domain_leaf(high.high.into_dispatch(), high.low.into_dispatch(),
        table.into_dispatch(), potential.into_dispatch(), local_maximum.inner().into_dispatch(),
        domain.coordinates.clone().inner().cast(IntDType::I32).into_dispatch(), domain.owners.clone().inner().cast(IntDType::I32).into_dispatch(),
        domain.owner_offsets.clone().inner().cast(IntDType::I32).into_dispatch(), domain.table_offsets.clone().inner().cast(IntDType::I32).into_dispatch(),
        domain.table_points.clone().inner().cast(IntDType::I32).into_dispatch(), normalized);
    (Tensor::from_dispatch(output), Tensor::from_dispatch(stats))
}

/// Detached centering coordinate, attached shifted log-sum, and detached
/// support mass (zero for present states, negative infinity for absent states).
/// Keep the residual's original `low - ln(inverse)` FP32 arithmetic.
pub(crate) fn local_normalizer(potential: LogValue<3>, table: Tensor<3>, domain: &LeafDomain)
    -> (Tensor<3>, Tensor<3>, Tensor<3>) {
    let [batch, queries, _] = potential.dims();
    let states = table.dims()[2];
    if batch * queries == 0 {
        let empty = Tensor::zeros([batch, queries, states], &potential.device());
        return (empty.clone(), empty.clone(), empty);
    }
    let autodiff = potential.device().is_autodiff();
    let restore = |value: Tensor<3>| if autodiff { value.autodiff() } else { value };
    let unused = potential.high.clone().inner();
    let (total, stats) = product(potential, table, unused.clone(), unused, domain, false);
    let rows = batch * queries * states;
    let stats = stats.inner();
    let part = |column: usize| stats.clone().slice([0..rows, column..column + 1]).reshape([batch, queries, states]);
    let maximum = part(0);
    let low = part(1);
    let inverse = part(2);
    let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
    let safe_total = total.mask_fill(absent.clone(), 0.0);
    let residual = (safe_total.clone() - safe_total.detach()) + restore(low)
        - restore(inverse.mask_fill(absent.clone(), 1.0).log());
    let mass = Tensor::zeros(residual.dims(), &maximum.device()).mask_fill(absent.clone(), f32::NEG_INFINITY);
    (restore(maximum.mask_fill(absent, 0.0)), residual, restore(mass))
}
pub(crate) fn normalized_mixture(left: LogValue<3>, table: Tensor<3>, potential: Tensor<3>, local_maximum: Tensor<3>,
    domain: &LeafDomain) -> Tensor<3> {
    let [batch, queries, _] = left.dims();
    if batch * queries == 0 { return Tensor::zeros([batch, queries, table.dims()[1]], &left.device()); }
    product(left, table, potential, local_maximum.inner(), domain, true).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::{Bool, Device};
    use burn::tensor::TensorData;

    fn view(values: Vec<f32>, [a, b, c]: [usize; 3], strided: bool, device: &Device) -> Tensor<3> {
        if !strided { return Tensor::from_data(TensorData::new(values, [a, b, c]), device); }
        let mut storage = vec![f32::NAN; c * (b + 1) * a];
        for i in 0..a { for j in 0..b { for k in 0..c {
            storage[(k * (b + 1) + j) * a + i] = values[(i * b + j) * c + k];
        }}}
        Tensor::<3>::from_data(TensorData::new(storage, [c, b + 1, a]), device)
            .swap_dims(0, 2).slice([0..a, 0..b])
    }
    fn close<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) {
        assert_eq!(actual.dims(), expected.dims());
        let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
        let expected = expected.to_data().try_to_vec_as::<f32>().unwrap();
        for (i, (a, e)) in actual.into_iter().zip(expected).enumerate() {
            if e.is_finite() {
                assert!(a.is_finite() && (a - e).abs() <= 1.2e-4 * (1.0 + e.abs()), "element {i}: {a} != {e}");
            } else { assert_eq!(a, e, "element {i}"); }
        }
    }
    fn close_gradient(actual: Tensor<3>, expected: Tensor<3>, support: Tensor<3, Bool>) {
        close(actual.clone(), expected);
        let absent = actual.mask_fill(support, 0.0).to_data().try_to_vec_as::<f32>().unwrap();
        for (i, value) in absent.into_iter().enumerate() {
            assert_eq!(value, 0.0, "structurally unsupported source at {i}");
        }
    }
    fn metadata(rows: usize, all_empty: bool, device: &Device) -> (LeafDomain, Tensor<3, Bool>) {
        let legal = if all_empty { vec![vec![]; 6] }
            else { vec![vec![0, 2, 5], vec![], vec![1, 4, 6], vec![2, 3], vec![0], vec![1, 5, 6]] };
        let mut coordinates = Vec::new();
        let mut owners = Vec::new();
        let mut owner_offsets = vec![0];
        let mut mask = vec![0i32; 6 * 7];
        for (owner, values) in legal.into_iter().enumerate() {
            for value in values {
                coordinates.push(value as i32);
                owners.push(owner as i32);
                mask[owner * 7 + value] = 1;
            }
            owner_offsets.push(coordinates.len() as i32);
        }
        let mut points = (0..coordinates.len()).collect::<Vec<_>>();
        let group = |point: usize| {
            let row = if rows == 1 { 0 } else { owners[point] as usize / 3 };
            row * 7 + coordinates[point] as usize
        };
        points.sort_by_key(|&point| (group(point), owners[point]));
        let mut table_offsets = vec![0i32; rows * 7 + 1];
        for &point in &points { table_offsets[group(point) + 1] += 1; }
        for group in 0..rows * 7 { table_offsets[group + 1] += table_offsets[group]; }
        let int = |values: Vec<i32>| {
            let n = values.len();
            Tensor::<1, Int>::from_data(TensorData::new(values, [n]), device).cast(IntDType::I32)
        };
        (LeafDomain { coordinates: int(coordinates), owners: int(owners), owner_offsets: int(owner_offsets),
            table_offsets: int(table_offsets), table_points: int(points.into_iter().map(|p| p as i32).collect()) },
            Tensor::<3, Int>::from_data(TensorData::new(mask, [2, 3, 7]), device).greater_elem(0))
    }
    fn logsum(scores: Tensor<4>, dim: usize) -> Tensor<4> {
        let maximum = scores.clone().inner().max_dim(dim).autodiff();
        let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = maximum.mask_fill(absent.clone(), 0.0);
        let total = (scores - maximum.clone()).exp().sum_dim(dim).mask_fill(absent.clone(), 1.0);
        (maximum + total.log()).mask_fill(absent, f32::NEG_INFINITY)
    }
    // Independent dense CUDA oracle: test-only B*Q*V*K scores. Cancel the
    // fixture's known common coordinate before ordinary FP32 arithmetic.
    fn mathematical(input: &[Tensor<3>; 6], legal: Tensor<3, Bool>, common: f32)
        -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, [Tensor<3, Bool>; 6]) {
        let table = input[2].clone().unsqueeze_dim::<4>(1);
        let outside = legal.clone().bool_not().unsqueeze_dim::<4>(3).expand([2, 3, 7, 64]);
        let scores = ((input[0].clone() - common).unsqueeze_dim::<4>(3)
            + input[1].clone().unsqueeze_dim::<4>(3) + table.clone()).mask_fill(outside.clone(), f32::NEG_INFINITY);
        let maximum_small = scores.clone().inner().max_dim(2).reshape([2, 3, 64]).autodiff();
        let absent = maximum_small.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = (maximum_small + common).mask_fill(absent.clone(), 0.0).inner().autodiff();
        let shift = (maximum.clone() - common).mask_fill(absent.clone(), 0.0);
        let residual = (logsum(scores.clone(), 2).reshape([2, 3, 64]).mask_fill(absent.clone(), 0.0)
            - shift.clone()).mask_fill(absent.clone(), 0.0);
        let mass = Tensor::<3>::zeros([2, 3, 64], &input[0].device()).mask_fill(absent, f32::NEG_INFINITY);
        let left = input[3].clone() + input[4].clone() - residual.clone() + mass.clone();
        let mixture_scores = ((input[5].clone() - common).unsqueeze_dim::<4>(3) + table
            - shift.unsqueeze_dim::<4>(2) + left.unsqueeze_dim::<4>(2)).mask_fill(outside, f32::NEG_INFINITY);
        let mixture = logsum(mixture_scores.clone(), 3).reshape([2, 3, 7]);
        let normalizer_support = scores.inner().is_finite().int().cast(IntDType::I32);
        let mixture_support = mixture_scores.inner().is_finite().int().cast(IntDType::I32);
        let potential_support = normalizer_support.clone().sum_dim(3).reshape([2, 3, 7]).greater_elem(0);
        let left_support = mixture_support.clone().sum_dim(2).reshape([2, 3, 64]).greater_elem(0);
        let mixture_potential_support = mixture_support.clone().sum_dim(3).reshape([2, 3, 7]).greater_elem(0);
        let mut table_support = (normalizer_support + mixture_support).sum_dim(1).reshape([2, 7, 64]);
        if input[2].dims()[0] == 1 { table_support = table_support.sum_dim(0); }
        (maximum, residual, mass, mixture, [potential_support.clone(), potential_support,
            table_support.greater_elem(0), left_support.clone(), left_support, mixture_potential_support])
    }
    fn fixture(rows: usize, strided: bool, common: f32, tracked: usize, all_empty: bool, device: &Device) {
        let shapes = [[2, 3, 7], [2, 3, 7], [rows, 7, 64], [2, 3, 64], [2, 3, 64], [2, 3, 7]];
        let values: [Vec<f32>; 6] = [
            (0..42).map(|i| if i == 2 * 7 + 4 { f32::NEG_INFINITY } else { common }).collect(),
            (0..42).map(|i| (i % 7) as f32 / 31.0).collect(),
            (0..rows * 7 * 64).map(|i| if i % 64 == 63 { f32::NEG_INFINITY } else { (i % 23) as f32 / -17.0 }).collect(),
            (0..6 * 64).map(|i| (i % 13) as f32 / -11.0).collect(),
            (0..6 * 64).map(|i| (i % 11) as f32 / 37.0).collect(),
            vec![common; 42],
        ];
        let actual: [Tensor<3>; 6] = std::array::from_fn(|i| {
            let tensor = view(values[i].clone(), shapes[i], strided, device);
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        let expected: [Tensor<3>; 6] = std::array::from_fn(|i| {
            let tensor = actual[i].clone().inner().autodiff();
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        let (domain, legal) = metadata(rows, all_empty, device);
        let (maximum, residual, mass) = local_normalizer(LogValue::new(actual[0].clone(), actual[1].clone()), actual[2].clone(), &domain);
        assert!(!maximum.is_tracked() && !mass.is_tracked());
        let left = LogValue::new(actual[3].clone(), actual[4].clone()) - residual.clone() + mass.clone();
        let mixture = normalized_mixture(left, actual[2].clone(), actual[5].clone(), maximum.clone(), &domain);
        let (reference_maximum, reference_residual, reference_mass, reference_mixture, support) = mathematical(&expected, legal, common);
        close(maximum, reference_maximum);
        close(residual.clone(), reference_residual.clone());
        close(mass, reference_mass);
        close(mixture.clone(), reference_mixture.clone());
        let norm_upstream = view((0..6 * 64).map(|i| ((i * 7 % 19) as f32 - 9.0) / 11.0).collect(), [2, 3, 64], true, device);
        let mix_upstream = view((0..42).map(|i| ((i * 11 % 17) as f32 - 8.0) / 7.0).collect(), [2, 3, 7], true, device);
        let loss = (residual * norm_upstream.clone()).sum()
            + (mixture.clone().mask_fill(mixture.clone().equal_elem(f32::NEG_INFINITY), 0.0) * mix_upstream.clone()).sum();
        let reference_loss = (reference_residual * norm_upstream).sum()
            + (reference_mixture.clone().mask_fill(reference_mixture.equal_elem(f32::NEG_INFINITY), 0.0) * mix_upstream).sum();
        let gradients = loss.backward();
        let reference_gradients = reference_loss.backward();
        for i in 0..6 {
            if tracked & (1 << i) != 0 {
                close_gradient(actual[i].grad(&gradients).expect("domain leaf VJP"),
                    expected[i].grad(&reference_gradients).expect("dense mathematical VJP"), support[i].clone());
            } else { assert!(actual[i].grad(&gradients).is_none()); }
        }
        let (maximum, residual, mass) = local_normalizer(LogValue::new(actual[0].clone().inner(), actual[1].clone().inner()),
            actual[2].clone().inner(), &domain);
        let detached = normalized_mixture(LogValue::new(actual[3].clone().inner(), actual[4].clone().inner()) - residual + mass,
            actual[2].clone().inner(), actual[5].clone().inner(), maximum, &domain);
        assert!(!detached.is_tracked());
        close(detached, mixture.inner());
    }

    #[test]
    #[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
    fn leaf_domain_k64_values_and_grouped_gradients_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        for rows in [1, 2] { for strided in [false, true] {
            fixture(rows, strided, 0.0, 63, false, &device);
        }}
        fixture(2, true, 1.0e8, 63, false, &device);
        fixture(1, true, 0.0, 63, true, &device);
        for parent in 0..6 { fixture(2, true, 0.0, 1 << parent, false, &device); }
    }

    fn uniform_normalizer_backward(queries:usize,states:usize,table_grad:bool,device:&Device) {
        let points=queries*2;
        let domain=LeafDomain {
            coordinates:crate::plan::int((0..points).map(|point|(point%2) as i32).collect(),[points],device),
            owners:crate::plan::int((0..points).map(|point|(point/2) as i32).collect(),[points],device),
            owner_offsets:crate::plan::int((0..=queries).map(|owner|(owner*2) as i32).collect(),[queries+1],device),
            table_offsets:crate::plan::int(vec![0,queries as i32,points as i32],[3],device),
            table_points:crate::plan::int((0..queries).map(|owner|(owner*2) as i32)
                .chain((0..queries).map(|owner|(owner*2+1) as i32)).collect(),[points],device),
        };
        // Analytic CUDA fixture: all coefficients are exactly 1/2. Broadcast
        // views keep inputs tiny; the chunk-boundary case still allocates the
        // production 64-MiB scratch, without a test-budget override.
        let high=Tensor::<3>::zeros([1,1,2],device).expand([1,queries,2]);
        let table=Tensor::<3>::zeros([1,2,states],device);
        let stats=Tensor::<2>::from_data(TensorData::new(vec![0.0f32,0.0,0.5],[1,3]),device)
            .expand([queries*states,3]);
        let grad=Tensor::<3>::ones([1,1,states],device).expand([1,queries,states]);
        let (dh,dt,dp)=<burn::backend::Dispatch as LeafDomainOps>::domain_leaf_backward(
            high.clone().into_dispatch(),high.clone().into_dispatch(),table.into_dispatch(),high.clone().into_dispatch(),
            high.into_dispatch(),domain.coordinates.into_dispatch(),domain.owners.into_dispatch(),
            domain.owner_offsets.into_dispatch(),domain.table_offsets.into_dispatch(),domain.table_points.into_dispatch(),
            stats.into_dispatch(),grad.into_dispatch(),false,true,table_grad,false);
        assert_eq!(dp.shape().num_elements(),0);
        let dh=Tensor::<3>::from_dispatch(dh).to_data().try_to_vec_as::<f32>().unwrap();
        let dt=Tensor::<3>::from_dispatch(dt).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(dh.len(),points);
        assert!(dh.iter().all(|&value|value==states as f32*0.5),"uniform state sum must remain exact");
        if table_grad {
            assert_eq!(dt.len(),2*states);
            assert!(dt.iter().all(|&value|value==queries as f32*0.5),"table sum must append every original owner");
        }else {assert!(dt.is_empty());}
    }

    #[test]
    #[ignore="CUDA analytic chunk-boundary VJP; requires DRE_TEST_GPU=1"]
    fn leaf_domain_normalizer_chunk_boundary_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        assert_eq!(ADJOINT_SCRATCH_BYTES/std::mem::size_of::<f32>()/64,262_144);
        let queries=131_073usize;
        assert_eq!(queries*2,262_146);
        uniform_normalizer_backward(queries,64,true,&dre_core::gpu_device());
    }

    fn nonfinite_normalizer_adjoints(device:&Device) {
        let domain=LeafDomain {
            coordinates:crate::plan::int(vec![0,1,0,1],[4],device),
            owners:crate::plan::int(vec![0,0,1,1],[4],device),
            owner_offsets:crate::plan::int(vec![0,2,4],[3],device),
            table_offsets:crate::plan::int(vec![0,2,4],[3],device),
            table_points:crate::plan::int(vec![0,2,1,3],[4],device),
        };
        let high=Tensor::<3>::from_data(TensorData::new(
            vec![f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,0.0],[1,2,2]),device);
        let table=Tensor::<3>::zeros([1,2,5],device);
        let mut statistics=vec![0.0f32;10*3];
        for state in 0..10 {statistics[state*3]=f32::NEG_INFINITY;}
        // Owner zero has supported states 0,1,4. Coordinate zero's coefficient
        // is exactly zero, but multiplying it by NaN/+inf must still yield NaN.
        for state in [0,1,4] {statistics[state*3]=0.0;statistics[state*3+2]=1.0;}
        let stats=Tensor::<2>::from_data(TensorData::new(statistics,[10,3]),device);
        let grad=Tensor::<3>::from_data(TensorData::new(vec![
            f32::NAN,f32::INFINITY,f32::NAN,f32::INFINITY,2.0,
            f32::NAN,f32::NAN,f32::NAN,f32::NAN,f32::NAN],[1,2,5]),device);
        let check=|actual:Tensor<3>,expected:&[f32]| {
            let actual=actual.to_data().try_to_vec_as::<f32>().unwrap();
            assert_eq!(actual.len(),expected.len());
            for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
                if expected.is_nan() {assert!(actual.is_nan(),"expected NaN adjoint at {index}, got {actual}");}
                else {assert_eq!(actual,expected,"adjoint at {index}");}
            }
        };
        for (high_grad,table_grad) in [(true,true),(true,false),(false,true)] {
            let (dh,dt,dp)=<burn::backend::Dispatch as LeafDomainOps>::domain_leaf_backward(
                high.clone().into_dispatch(),Tensor::<3>::zeros([1,2,2],device).into_dispatch(),
                table.clone().into_dispatch(),high.clone().into_dispatch(),high.clone().into_dispatch(),
                domain.coordinates.clone().into_dispatch(),domain.owners.clone().into_dispatch(),
                domain.owner_offsets.clone().into_dispatch(),domain.table_offsets.clone().into_dispatch(),
                domain.table_points.clone().into_dispatch(),stats.clone().into_dispatch(),grad.clone().into_dispatch(),
                false,high_grad,table_grad,false);
            assert_eq!(dp.shape().num_elements(),0);
            if high_grad {check(Tensor::<3>::from_dispatch(dh),&[f32::NAN,f32::NAN,0.0,0.0]);}
            else {assert_eq!(dh.shape().num_elements(),0);}
            if table_grad {check(Tensor::<3>::from_dispatch(dt),&[
                f32::NAN,f32::NAN,0.0,0.0,0.0,f32::NAN,f32::INFINITY,0.0,0.0,2.0]);}
            else {assert_eq!(dt.shape().num_elements(),0);}
        }
    }

    #[test]
    #[ignore="CUDA analytic point/state-tail VJP; requires DRE_TEST_GPU=1"]
    fn leaf_domain_normalizer_point_state_tails_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        // 130 points exercise a second CTA with only two live point threads.
        // K33 also crosses the shared state tile with a single live state.
        for states in [1,7,33] {for table_grad in [false,true] {
            uniform_normalizer_backward(65,states,table_grad,&device);
        }}
        nonfinite_normalizer_adjoints(&device);
    }
}
