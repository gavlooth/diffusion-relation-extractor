//! Deduplicated (owner, field, token) byte conditionals and grouped CUDA VJPs.
//!
//! Normalization retains the two log-softmax stages and their FP32 order.
//! Only four statistics and two adjoint scalars are stored per unique condition;
//! no condition-by-byte scores or gradients are materialized. Source-sized alias
//! indices reduce canonical-weight VJPs independently of query/source VJPs.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps, tensor::{FloatTensor, IntTensor},
    wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;
use crate::triplet_head::gpu_byte_evidence::{canonical_index,canonical_weight,source_alias,alias_lower_bound,source_alias_order};

fn forward_meta(_query: &TensorSpec, _source: &TensorSpec, _weights: &TensorSpec,
    _aliases: &TensorSpec, _ranges: &TensorSpec, _order: &TensorSpec, _outside: &TensorSpec,
    keys: &TensorSpec, _point_offsets: &TensorSpec, _point_groups: &TensorSpec, bytes: &TensorSpec,
    _source_order: &TensorSpec, _query_offsets: &TensorSpec, _source_offsets: &TensorSpec)
    -> (TensorSpec, TensorSpec) {
    (TensorSpec::new(bytes.shape.clone(), DType::F32), TensorSpec::new(Shape::new([keys.shape[0], 4]), DType::F32))
}
fn backward_meta(query: &TensorSpec, source: &TensorSpec, weights: &TensorSpec,
    _aliases: &TensorSpec, _ranges: &TensorSpec, _order: &TensorSpec, _outside: &TensorSpec,
    _keys: &TensorSpec, _point_offsets: &TensorSpec, _bytes: &TensorSpec, _source_order: &TensorSpec,
    _query_offsets: &TensorSpec, _source_offsets: &TensorSpec, _stats: &TensorSpec, _grad: &TensorSpec,
    query_grad: &bool, source_grad: &bool, weight_grad: &bool) -> (TensorSpec, TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *query_grad { query.clone() } else { empty() }, if *source_grad { source.clone() } else { empty() },
        if *weight_grad {weights.clone()} else {empty()})
}
#[backend_extension(Cube, Autodiff, Fusion)]
trait ByteConditionOps: Backend {
    #[fusion(meta = forward_meta)]
    fn byte_conditions(query: FloatTensor<Self>, source: FloatTensor<Self>, weights: FloatTensor<Self>,
        aliases: IntTensor<Self>, ranges: IntTensor<Self>, order: IntTensor<Self>, outside: FloatTensor<Self>,
        keys: IntTensor<Self>, point_offsets: IntTensor<Self>, point_groups: IntTensor<Self>, bytes: IntTensor<Self>,
        source_order: IntTensor<Self>, query_offsets: IntTensor<Self>, source_offsets: IntTensor<Self>)
        -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn byte_conditions_backward(query: FloatTensor<Self>, source: FloatTensor<Self>, weights: FloatTensor<Self>,
        aliases: IntTensor<Self>, ranges: IntTensor<Self>, order: IntTensor<Self>, outside: FloatTensor<Self>,
        keys: IntTensor<Self>, point_offsets: IntTensor<Self>, bytes: IntTensor<Self>, source_order: IntTensor<Self>,
        query_offsets: IntTensor<Self>, source_offsets: IntTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        query_grad: bool, source_grad: bool, weight_grad: bool) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}
#[derive(CubeType)]
struct Condition { owner: usize, field: usize, batch: usize, token: usize }
#[cube]
fn decode(query: &View<f32>, source: &View<f32>, keys: &View<i64>, row: usize) -> Condition {
    let key = keys[row * keys.stride(0)];
    // Decode before narrowing: a valid encoded key can exceed U32 even when
    // every tensor address and every individual coordinate fits U32.
    let group = key / i64::cast_from(source.shape(1));
    let owner = usize::cast_from(group / 4i64);
    Condition { owner, field: usize::cast_from(group % 4i64),
        batch: owner / (query.shape(1) / source.shape(0)), token: usize::cast_from(key % i64::cast_from(source.shape(1))) }
}
#[cube]
fn legal(outside: &View<f32>, aliases:&View<i64>, ranges:&View<i64>, address: &Condition, byte: usize) -> bool {
    let mut valid=byte==0usize;
    if address.token+1usize<outside.shape(1) {
        valid=outside[address.batch * outside.stride(0) + address.token * outside.stride(1) + byte * outside.stride(2)] == 0.0f32
            &&canonical_index(aliases,ranges,address.batch,address.owner,address.token,byte)>=0i64;
    }
    valid
}
#[cube]
fn logit(query: &View<f32>, source: &View<f32>, address: &Condition, byte: usize) -> f32 {
    query[address.field * query.stride(0) + address.owner * query.stride(1) + byte * query.stride(2)]
        + source[address.batch * source.stride(0) + address.token * source.stride(1) + byte * source.stride(2)]
}
#[cube]
fn weight(weights: &View<f32>,aliases:&View<i64>,ranges:&View<i64>,address: &Condition, byte: usize) -> f32 {
    canonical_weight(weights,aliases,ranges,address.field,address.batch,address.owner,address.token,byte)
}
#[cube]
fn normalized(query: &View<f32>, source: &View<f32>, weights: &View<f32>,aliases:&View<i64>,ranges:&View<i64>,stats: &View<f32>,
    address: &Condition, row: usize, byte: usize) -> f32 {
    let at = row * stats.stride(0);
    let stride = stats.stride(1);
    let mut value=f32::cast_from(f32::NEG_INFINITY);
    if address.token+1usize==source.shape(1) {
        let factor=weight(weights,aliases,ranges,address,byte);
        if byte==0usize&&factor!=f32::cast_from(f32::NEG_INFINITY) {value=factor-factor;}
    } else if stats[at+2*stride]!=f32::cast_from(f32::NEG_INFINITY) {
        value=(((logit(query,source,address,byte)-stats[at])-stats[at+stride]
            +weight(weights,aliases,ranges,address,byte))-stats[at+2*stride])-stats[at+3*stride];
    }
    value
}
#[cube(launch, address_type = "dynamic")]
fn normalize_kernel(query: &View<f32>, source: &View<f32>, weights: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>,
    keys: &View<i64>, stats: &mut View<f32>) {
    let row = ABSOLUTE_POS as usize;
    if row >= keys.shape(0) { terminate!(); }
    let address = decode(query, source, keys, row);
    if address.token+1usize==source.shape(1) {
        let at=row*stats.stride(0);let stride=stats.stride(1);
        stats[at]=0.0;stats[at+stride]=0.0;
        stats[at+2*stride]=weight(weights,aliases,ranges,&address,0usize);stats[at+3*stride]=0.0;
        terminate!();
    }
    let mut maximum = f32::cast_from(f32::NEG_INFINITY);
    for byte in 0..query.shape(2) {
        if legal(outside,aliases,ranges,&address,byte) {
            let value = logit(query, source, &address, byte);
            maximum = f32::max(maximum, value);
            if value.is_nan() { maximum = value; }
        }
    }
    let mut total = 0.0f32;
    if maximum!=f32::cast_from(f32::NEG_INFINITY) {
        for byte in 0..query.shape(2) {
            if legal(outside,aliases,ranges,&address,byte) { total += (logit(query, source, &address, byte) - maximum).exp(); }
        }
    }
    let log_total = if maximum==f32::cast_from(f32::NEG_INFINITY) {0.0f32}else{total.ln()};
    let mut weighted_maximum = f32::cast_from(f32::NEG_INFINITY);
    for byte in 0..query.shape(2) {
        if legal(outside,aliases,ranges,&address,byte) {
            let value = (logit(query, source, &address, byte) - maximum) - log_total + weight(weights,aliases,ranges,&address,byte);
            weighted_maximum = f32::max(weighted_maximum, value);
            if value.is_nan() { weighted_maximum = value; }
        }
    }
    let mut weighted_total = 0.0f32;
    if weighted_maximum!=f32::cast_from(f32::NEG_INFINITY) {
        for byte in 0..query.shape(2) {
            if legal(outside,aliases,ranges,&address,byte) {
                let value=(logit(query,source,&address,byte)-maximum)-log_total+weight(weights,aliases,ranges,&address,byte);
                weighted_total+=(value-weighted_maximum).exp();
            }
        }
    }
    let weighted_log_total = weighted_total.ln();
    let at = row * stats.stride(0);
    let stride = stats.stride(1);
    stats[at] = maximum;
    stats[at + stride] = log_total;
    stats[at + 2 * stride] = weighted_maximum;
    stats[at + 3 * stride] = weighted_log_total;
}
#[cube(launch, address_type = "dynamic")]
fn points_kernel(query: &View<f32>, source: &View<f32>, weights: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>,
    keys: &View<i64>, groups: &View<i32>, bytes: &View<i32>, stats: &View<f32>, output: &mut View<f32>) {
    let point = ABSOLUTE_POS as usize;
    if point >= bytes.shape(0) { terminate!(); }
    let group = groups[point * groups.stride(0)];
    let choice = bytes[point * bytes.stride(0)];
    let mut value = f32::cast_from(f32::NEG_INFINITY);
    if group >= 0i32 && group < i32::cast_from(keys.shape(0)) && choice >= 0i32 && choice < i32::cast_from(query.shape(2)) {
        let row = usize::cast_from(group);
        let byte = usize::cast_from(choice);
        let address = decode(query, source, keys, row);
        if legal(outside,aliases,ranges,&address,byte) { value = normalized(query, source, weights,aliases,ranges,stats, &address, row, byte); }
    }
    let at = point * output.stride(0);
    output[at] = value;
}
#[cube(launch, address_type = "dynamic")]
fn totals_kernel(query: &View<f32>, source: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>, keys: &View<i64>,
    offsets: &View<i32>, bytes: &View<i32>, grad: &View<f32>, totals: &mut View<f32>) {
    let row = ABSOLUTE_POS as usize;
    if row >= keys.shape(0) { terminate!(); }
    let address = decode(query, source, keys, row);
    let first = usize::cast_from(offsets[row * offsets.stride(0)]);
    let last = usize::cast_from(offsets[(row + 1) * offsets.stride(0)]);
    let mut total = 0.0f32;
    let mut active = f32::cast_from(0.0f32);
    for point in first..last {
        let choice = bytes[point * bytes.stride(0)];
        if choice >= 0i32 && choice < i32::cast_from(query.shape(2)) {
            if legal(outside,aliases,ranges,&address,usize::cast_from(choice)) {
                total += grad[point * grad.stride(0)];
                active = f32::cast_from(1.0f32);
            }
        }
    }
    let at = row * totals.stride(0);
    let active_at = at + totals.stride(1);
    totals[at] = total;
    totals[active_at] = active;
}
#[cube]
fn condition_adjoint(query: &View<f32>, source: &View<f32>, weights: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>, keys: &View<i64>,
    offsets: &View<i32>, bytes: &View<i32>, stats: &View<f32>, totals: &View<f32>, grad: &View<f32>, row: usize, byte: usize) -> f32 {
    let address = decode(query, source, keys, row);
    let at = row * totals.stride(0);
    let mut result = f32::cast_from(0.0f32);
    if address.token+1usize<source.shape(1)&&legal(outside,aliases,ranges,&address,byte)&&totals[at+totals.stride(1)]!=0.0f32
        &&stats[row*stats.stride(0)+2*stats.stride(1)]!=f32::cast_from(f32::NEG_INFINITY) {
        let probability = normalized(query, source, weights,aliases,ranges,stats, &address, row, byte).exp();
        result = -probability * totals[at];
        let first = usize::cast_from(offsets[row * offsets.stride(0)]);
        let last = usize::cast_from(offsets[(row + 1) * offsets.stride(0)]);
        // Bytes are ascending within a condition, and duplicate choices retain
        // their original ordinal. Binary search skips all unrelated points.
        let mut low = first;
        let mut high = last;
        while low < high {
            let mid = low + (high - low) / 2;
            if bytes[mid * bytes.stride(0)] < i32::cast_from(byte) { low = mid + 1; } else { high = mid; }
        }
        let mut point = low;
        while point < last {
            if bytes[point * bytes.stride(0)] != i32::cast_from(byte) { break; }
            result += grad[point * grad.stride(0)];
            point += 1;
        }
    }
    result
}
#[cube(launch, address_type = "dynamic")]
fn query_backward_kernel(query: &View<f32>, source: &View<f32>, weights: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>, keys: &View<i64>,
    offsets: &View<i32>, bytes: &View<i32>, query_offsets: &View<i32>, stats: &View<f32>, totals: &View<f32>, grad: &View<f32>,
    output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let owners = query.shape(1);
    let classes = query.shape(2);
    if index >= 4 * owners * classes { terminate!(); }
    let byte = index % classes;
    let owner = (index / classes) % owners;
    let field = index / (classes * owners);
    let group = owner * 4 + field;
    let first = usize::cast_from(query_offsets[group * query_offsets.stride(0)]);
    let last = usize::cast_from(query_offsets[(group + 1) * query_offsets.stride(0)]);
    let mut total = 0.0f32;
    for row in first..last { total += condition_adjoint(query, source, weights,aliases,ranges,outside, keys, offsets, bytes, stats, totals, grad, row, byte); }
    let at = field * output.stride(0) + owner * output.stride(1) + byte * output.stride(2);
    output[at] = total;
}
#[cube(launch, address_type = "dynamic")]
fn source_backward_kernel(query: &View<f32>, source: &View<f32>, weights: &View<f32>, aliases:&View<i64>,ranges:&View<i64>,outside: &View<f32>, keys: &View<i64>,
    offsets: &View<i32>, bytes: &View<i32>, source_order: &View<i32>, source_offsets: &View<i32>, stats: &View<f32>,
    totals: &View<f32>, grad: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let tokens = source.shape(1);
    let classes = source.shape(2);
    if index >= source.shape(0) * tokens * classes { terminate!(); }
    let byte = index % classes;
    let token = (index / classes) % tokens;
    let batch = index / (classes * tokens);
    let group = batch * tokens + token;
    let first = usize::cast_from(source_offsets[group * source_offsets.stride(0)]);
    let last = usize::cast_from(source_offsets[(group + 1) * source_offsets.stride(0)]);
    let mut total = 0.0f32;
    for entry in first..last {
        let row = usize::cast_from(source_order[entry * source_order.stride(0)]);
        total += condition_adjoint(query, source, weights,aliases,ranges,outside, keys, offsets, bytes, stats, totals, grad, row, byte);
    }
    let at = batch * output.stride(0) + token * output.stride(1) + byte * output.stride(2);
    output[at] = total;
}

#[cube(launch,address_type="dynamic")]
fn weight_backward_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,order:&View<i64>,
    outside:&View<f32>,keys:&View<i64>,offsets:&View<i32>,bytes:&View<i32>,query_offsets:&View<i32>,stats:&View<f32>,
    totals:&View<f32>,grad:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;let values=weights.shape(2);let owners=weights.shape(1);
    if index>=weights.shape(0)*owners*values {terminate!();}
    let local=index%values;let owner=(index/values)%owners;let field=index/(values*owners);
    let tokens=source.shape(1);let classes=source.shape(2);let batch=owner/(owners/source.shape(0));
    let first=ranges[owner*ranges.stride(0)];let end=ranges[owner*ranges.stride(0)+ranges.stride(1)];
    let mut value=0.0f32;
    // NONE's conditional byte is deterministic: its factor enters only the
    // token leaf, so its conditional VJP (and all padding VJPs) is exactly zero.
    if i64::cast_from(local)<end-first {
        let global=first+i64::cast_from(local);let mut entry=alias_lower_bound(aliases,order,global);
        let group=owner*4usize+field;
        let first_row=usize::cast_from(query_offsets[group*query_offsets.stride(0)]);
        let last_row=usize::cast_from(query_offsets[(group+1usize)*query_offsets.stride(0)]);
        while entry<order.shape(0) {
            let ordinal=usize::cast_from(order[entry*order.stride(0)]);
            if source_alias(aliases,ordinal)!=global {break;}
            let byte=ordinal%classes;let token=(ordinal/classes)%tokens;let source_batch=ordinal/(classes*tokens);
            if source_batch==batch&&token+1usize<tokens {
                let key=i64::cast_from(group)*i64::cast_from(tokens)+i64::cast_from(token);
                let mut low=first_row;let mut high=last_row;
                while low<high {
                    let mid=low+(high-low)/2usize;
                    if keys[mid*keys.stride(0)]<key {low=mid+1usize;}else{high=mid;}
                }
                if low<last_row {
                    if keys[low*keys.stride(0)]==key {
                        value+=condition_adjoint(query,source,weights,aliases,ranges,outside,keys,offsets,bytes,stats,totals,grad,low,byte);
                    }
                }
            }
            entry+=1usize;
        }
    }
    let at=field*output.stride(0)+owner*output.stride(1)+local*output.stride(2);
    output[at]=value;
}
fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let blocks = elements.div_ceil(128);
    let (mx, my, _) = client.properties().hardware.max_cube_count;
    let x = blocks.min(mx.min(u16::MAX as u32) as usize).max(1);
    let y = blocks.div_ceil(x).max(1);
    assert!(y <= my as usize, "byte condition dispatch exceeds device limits");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl ByteConditionOps for CubeBackend {
    fn byte_conditions(query: CubeTensor, source: CubeTensor, weights: CubeTensor, aliases:CubeTensor,ranges:CubeTensor,_order:CubeTensor,outside: CubeTensor,
        keys: CubeTensor, _point_offsets: CubeTensor, point_groups: CubeTensor, bytes: CubeTensor,
        _source_order: CubeTensor, _query_offsets: CubeTensor, _source_offsets: CubeTensor) -> (CubeTensor, CubeTensor) {
        let client = query.client.clone();
        let result = Self::float_empty(bytes.shape(), &query.device, DType::F32.into());
        let stats = Self::float_empty(Shape::new([keys.shape()[0], 4]), &query.device, DType::F32.into());
        if keys.shape()[0] > 0 {
            normalize_kernel::launch(&client, dispatch(&client, keys.shape()[0]), CubeDim::new_1d(128),
                circuit_address_type([&query, &source, &weights,&aliases,&ranges, &outside, &keys, &stats]),
                query.clone().into_tensor_arg(), source.clone().into_tensor_arg(), weights.clone().into_tensor_arg(),
                aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),outside.clone().into_tensor_arg(), keys.clone().into_tensor_arg(), stats.clone().into_tensor_arg());
        }
        if bytes.shape()[0] > 0 {
            points_kernel::launch(&client, dispatch(&client, bytes.shape()[0]), CubeDim::new_1d(128),
                circuit_address_type([&query, &source, &weights,&aliases,&ranges, &outside, &keys, &point_groups, &bytes, &stats, &result]),
                query.into_tensor_arg(), source.into_tensor_arg(), weights.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(), outside.into_tensor_arg(), keys.into_tensor_arg(),
                point_groups.into_tensor_arg(), bytes.into_tensor_arg(), stats.clone().into_tensor_arg(), result.clone().into_tensor_arg());
        }
        (result, stats)
    }
    fn byte_conditions_backward(query: CubeTensor, source: CubeTensor, weights: CubeTensor, aliases:CubeTensor,ranges:CubeTensor,order:CubeTensor,outside: CubeTensor,
        keys: CubeTensor, point_offsets: CubeTensor, bytes: CubeTensor, source_order: CubeTensor, query_offsets: CubeTensor,
        source_offsets: CubeTensor, stats: CubeTensor, grad: CubeTensor, query_grad: bool, source_grad: bool,weight_grad:bool) -> (CubeTensor, CubeTensor,CubeTensor) {
        let client = query.client.clone();
        let dq = Self::float_empty(if query_grad { query.shape() } else { Shape::new([0]) }, &query.device, DType::F32.into());
        let ds = Self::float_empty(if source_grad { source.shape() } else { Shape::new([0]) }, &query.device, DType::F32.into());
        let dw = Self::float_empty(if weight_grad {weights.shape()}else{Shape::new([0])},&query.device,DType::F32.into());
        let totals = Self::float_empty(Shape::new([keys.shape()[0], 2]), &query.device, DType::F32.into());
        if keys.shape()[0] > 0 {
            totals_kernel::launch(&client, dispatch(&client, keys.shape()[0]), CubeDim::new_1d(128),
                circuit_address_type([&query, &source,&aliases,&ranges, &outside, &keys, &point_offsets, &bytes, &grad, &totals]),
                query.clone().into_tensor_arg(), source.clone().into_tensor_arg(),aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),outside.clone().into_tensor_arg(), keys.clone().into_tensor_arg(),
                point_offsets.clone().into_tensor_arg(), bytes.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), totals.clone().into_tensor_arg());
        }
        if query_grad && dq.shape().num_elements() > 0 {
            query_backward_kernel::launch(&client, dispatch(&client, dq.shape().num_elements()), CubeDim::new_1d(128),
                circuit_address_type([&query, &source, &weights,&aliases,&ranges, &outside, &keys, &point_offsets, &bytes, &query_offsets, &stats, &totals, &grad, &dq]),
                query.clone().into_tensor_arg(), source.clone().into_tensor_arg(), weights.clone().into_tensor_arg(),aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),outside.clone().into_tensor_arg(),
                keys.clone().into_tensor_arg(), point_offsets.clone().into_tensor_arg(), bytes.clone().into_tensor_arg(), query_offsets.clone().into_tensor_arg(),
                stats.clone().into_tensor_arg(), totals.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dq.clone().into_tensor_arg());
        }
        if weight_grad&&dw.shape().num_elements()>0 {
            weight_backward_kernel::launch(&client,dispatch(&client,dw.shape().num_elements()),CubeDim::new_1d(128),
                circuit_address_type([&query,&source,&weights,&aliases,&ranges,&order,&outside,&keys,&point_offsets,&bytes,&query_offsets,&stats,&totals,&grad,&dw]),
                query.clone().into_tensor_arg(),source.clone().into_tensor_arg(),weights.clone().into_tensor_arg(),aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),
                order.into_tensor_arg(),outside.clone().into_tensor_arg(),keys.clone().into_tensor_arg(),point_offsets.clone().into_tensor_arg(),bytes.clone().into_tensor_arg(),
                query_offsets.into_tensor_arg(),stats.clone().into_tensor_arg(),totals.clone().into_tensor_arg(),grad.clone().into_tensor_arg(),dw.clone().into_tensor_arg());
        }
        if source_grad && ds.shape().num_elements() > 0 {
            source_backward_kernel::launch(&client, dispatch(&client, ds.shape().num_elements()), CubeDim::new_1d(128),
                circuit_address_type([&query, &source, &weights,&aliases,&ranges, &outside, &keys, &point_offsets, &bytes, &source_order, &source_offsets, &stats, &totals, &grad, &ds]),
                query.into_tensor_arg(), source.into_tensor_arg(), weights.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(), outside.into_tensor_arg(), keys.into_tensor_arg(),
                point_offsets.into_tensor_arg(), bytes.into_tensor_arg(), source_order.into_tensor_arg(), source_offsets.into_tensor_arg(),
                stats.into_tensor_arg(), totals.into_tensor_arg(), grad.into_tensor_arg(), ds.clone().into_tensor_arg());
        }
        (dq, ds,dw)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    query: B::FloatTensorPrimitive, source: B::FloatTensorPrimitive, weights: B::FloatTensorPrimitive, outside: B::FloatTensorPrimitive,
    aliases:B::IntTensorPrimitive,ranges:B::IntTensorPrimitive,order:B::IntTensorPrimitive,
    keys: B::IntTensorPrimitive, offsets: B::IntTensorPrimitive, bytes: B::IntTensorPrimitive, source_order: B::IntTensorPrimitive,
    query_offsets: B::IntTensorPrimitive, source_offsets: B::IntTensorPrimitive, stats: B::FloatTensorPrimitive,
}
impl<B: Backend + ByteConditionOps, C: CheckpointStrategy> ByteConditionOps for Autodiff<B, C> {
    fn byte_conditions(query: FloatTensor<Self>, source: FloatTensor<Self>, weights: FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside: FloatTensor<Self>,
        keys: IntTensor<Self>, point_offsets: IntTensor<Self>, point_groups: IntTensor<Self>, bytes: IntTensor<Self>,
        source_order: IntTensor<Self>, query_offsets: IntTensor<Self>, source_offsets: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct ConditionsBackward;
        impl<B: Backend + ByteConditionOps> Backward<B, 3> for ConditionsBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nq, ns, nw] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { query, source, weights,aliases,ranges,order,outside, keys, offsets, bytes, source_order, query_offsets, source_offsets, stats } = ops.state;
                let (dq, ds,dw) = B::byte_conditions_backward(query, source, weights,aliases,ranges,order,outside, keys, offsets, bytes, source_order,
                    query_offsets, source_offsets, stats, grad, nq.is_some(), ns.is_some(),nw.is_some());
                if let Some(node) = nq {grads.register::<B>(node.id,dq);}
                if let Some(node) = ns {grads.register::<B>(node.id,ds);}
                if let Some(node) = nw {grads.register::<B>(node.id,dw);}
            }
        }
        let nodes = [query.node(), source.node(), weights.node()];
        let (query, source, weights, outside) = (query.into_primitive(), source.into_primitive(), weights.into_primitive(), Self::inner(outside));
        let (result, stats) = B::byte_conditions(query.clone(), source.clone(), weights.clone(),aliases.clone(),ranges.clone(),order.clone(), outside.clone(), keys.clone(),
            point_offsets.clone(), point_groups, bytes.clone(), source_order.clone(), query_offsets.clone(), source_offsets.clone());
        let result = match ConditionsBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(BackwardState { query, source, weights,aliases,ranges,order,outside, keys, offsets: point_offsets,
                bytes, source_order, query_offsets, source_offsets, stats: stats.clone() }, result),
            OpsKind::UnTracked(prep) => prep.finish(result),
        };
        (result, Self::from_inner(stats))
    }
    fn byte_conditions_backward(query: FloatTensor<Self>, source: FloatTensor<Self>, weights: FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside: FloatTensor<Self>,
        keys: IntTensor<Self>, point_offsets: IntTensor<Self>, bytes: IntTensor<Self>, source_order: IntTensor<Self>,
        query_offsets: IntTensor<Self>, source_offsets: IntTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        query_grad: bool, source_grad: bool,weight_grad:bool) -> (FloatTensor<Self>, FloatTensor<Self>,FloatTensor<Self>) {
        let (dq, ds,dw) = B::byte_conditions_backward(Self::inner(query), Self::inner(source), Self::inner(weights),aliases,ranges,order,Self::inner(outside),
            keys, point_offsets, bytes, source_order, query_offsets, source_offsets, Self::inner(stats), Self::inner(grad), query_grad, source_grad,weight_grad);
        (Self::from_inner(dq), Self::from_inner(ds),Self::from_inner(dw))
    }
}

/// Keys and points are sorted immutable full-inventory metadata. A condition key
/// is `(owner * 4 + field) * tokens + token`. Point groups use `keys.len()` as
/// the invalid sentinel; their invalid tail is excluded from the point CSR.
/// Bytes within each condition are ascending, with original ordinal breaking
/// ties. Source order is ascending physical-source row, then condition ordinal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_probs(query: Tensor<3>, source: Tensor<3>, weights: Tensor<3>,source_aliases:Tensor<3,Int>,owner_ranges:Tensor<2,Int>,
    outside: Tensor<3>, keys: Tensor<1, Int>,
    point_offsets: Tensor<1, Int>, point_groups: Tensor<1, Int>, sorted_bytes: Tensor<1, Int>, source_order: Tensor<1, Int>,
    query_offsets: Tensor<1, Int>, source_offsets: Tensor<1, Int>) -> Tensor<1> {
    let [fields, owners, classes] = query.dims();
    let [batch, tokens, source_classes] = source.dims();
    let unique = keys.dims()[0];
    let points = sorted_bytes.dims()[0];
    assert!(fields == 4 && batch > 0 && owners % batch == 0 && owners > 0 && classes > 0 && tokens > 0);
    assert_eq!(classes, source_classes);
    assert_eq!(weights.dims()[..2],[fields,owners]);
    assert_eq!(source_aliases.dims(),source.dims());assert_eq!(owner_ranges.dims(),[owners,2]);
    assert_eq!(outside.dims(), source.dims());
    assert_eq!(point_offsets.dims(), [unique + 1]);
    assert_eq!(point_groups.dims(), [points]);
    assert_eq!(source_order.dims(), [unique]);
    assert_eq!(query_offsets.dims(), [4usize.checked_mul(owners).expect("byte query groups") + 1]);
    assert_eq!(source_offsets.dims(), [batch.checked_mul(tokens).expect("byte source groups") + 1]);
    assert!(unique <= i32::MAX as usize && points <= i32::MAX as usize && classes <= i32::MAX as usize);
    assert!(owners.checked_mul(4).and_then(|v|v.checked_mul(tokens)).is_some_and(|v|v <= i64::MAX as usize));
    for value in [&query, &source, &weights, &outside] { assert_eq!(value.dtype(), DType::F32); }
    if unique == 0 || points == 0 { return Tensor::full([points], f32::NEG_INFINITY, &query.device()); }
    let aliases=source_aliases.inner().cast(IntDType::I64);
    let order=source_alias_order(aliases.clone(),weights.is_tracked());
    let (result, _) = <burn::backend::Dispatch as ByteConditionOps>::byte_conditions(query.into_dispatch(), source.into_dispatch(),
        weights.into_dispatch(),aliases.into_dispatch(),owner_ranges.inner().cast(IntDType::I64).into_dispatch(),order.into_dispatch(),
        outside.inner().into_dispatch(), keys.inner().cast(IntDType::I64).into_dispatch(),
        point_offsets.inner().cast(IntDType::I32).into_dispatch(), point_groups.inner().cast(IntDType::I32).into_dispatch(),
        sorted_bytes.inner().cast(IntDType::I32).into_dispatch(), source_order.inner().cast(IntDType::I32).into_dispatch(),
        query_offsets.inner().cast(IntDType::I32).into_dispatch(), source_offsets.inner().cast(IntDType::I32).into_dispatch());
    Tensor::from_dispatch(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::{Bool, Device};
    use burn::tensor::{IndexingUpdateOp, TensorData};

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

    // Independent tiny tensor oracle. Only this test expands U*C scores;
    // production normalizes each condition without storing that expansion.
    fn mathematical(input: &[Tensor<3>; 4], query_indices: Tensor<1, Int>, source_indices: Tensor<1, Int>,
        weight_indices:Tensor<2,Int>,groups: Tensor<1, Int>, bytes: Tensor<1, Int>) -> Tensor<1> {
        let unique = query_indices.dims()[0];
        let points = groups.dims()[0];
        let classes = input[0].dims()[2];
        let source_rows = input[1].dims()[0] * input[1].dims()[1];
        let outside = input[3].clone().inner().reshape([source_rows, classes]).select(0, source_indices.clone()).greater_elem(0.0);
        let logits = (input[0].clone().reshape([16, classes]).select(0, query_indices.clone())
            + input[1].clone().reshape([source_rows, classes]).select(0, source_indices))
            .mask_fill(outside.clone(), f32::NEG_INFINITY);
        let maximum = logits.clone().inner().max_dim(1).autodiff();
        let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = maximum.mask_fill(absent.clone(), 0.0);
        let total = (logits.clone() - maximum.clone()).exp().sum_dim(1).mask_fill(absent, 1.0);
        let base = (logits - maximum) - total.log();
        let weighted = base + input[2].clone().reshape([16*input[2].dims()[2]])
            .select(0,weight_indices.reshape([unique*classes])).reshape([unique,classes]);
        let maximum = weighted.clone().inner().max_dim(1).autodiff();
        let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = maximum.mask_fill(absent.clone(), 0.0);
        let total = (weighted.clone() - maximum.clone()).exp().sum_dim(1).mask_fill(absent, 1.0);
        let normalized = (weighted - maximum) - total.log();
        let bad_group = groups.clone().lower_elem(0).bool_or(groups.clone().greater_equal_elem(unique as i64));
        let bad_byte = bytes.clone().lower_elem(0).bool_or(bytes.clone().greater_equal_elem(classes as i64));
        let safe_group = groups.mask_fill(bad_group.clone(), 0);
        let safe_byte = bytes.mask_fill(bad_byte.clone(), 0);
        let index = safe_group * classes as i32 + safe_byte;
        let selected_outside = outside.reshape([unique * classes]).select(0, index.clone());
        normalized.reshape([unique * classes]).select(0, index)
            .mask_fill(bad_group.bool_or(bad_byte).bool_or(selected_outside), f32::NEG_INFINITY)
            .reshape([points])
    }
    fn structural_support(reference: Tensor<1>, outside: Tensor<3>, query_indices: Tensor<1, Int>,
        source_indices: Tensor<1, Int>, groups: Tensor<1, Int>) -> (Tensor<3, Bool>, Tensor<3, Bool>) {
        let unique = query_indices.dims()[0];
        let [batch, tokens, classes] = outside.dims();
        let device = outside.device();
        let bad = groups.clone().lower_elem(0).bool_or(groups.clone().greater_equal_elem(unique as i64));
        let live = reference.inner().is_finite().int().cast(IntDType::I32).reshape([groups.dims()[0], 1]);
        let active = Tensor::<2, Int>::zeros([unique, 1], &device).cast(IntDType::I32)
            .select_assign(0, groups.mask_fill(bad, 0), live, IndexingUpdateOp::Add).greater_elem(0).expand([unique, classes]);
        let support = outside.inner().reshape([batch * tokens, classes]).select(0, source_indices.clone())
            .equal_elem(0.0).bool_and(active).int().cast(IntDType::I32);
        let query = Tensor::<2, Int>::zeros([16, classes], &device).cast(IntDType::I32)
            .select_assign(0, query_indices, support.clone(), IndexingUpdateOp::Add)
            .greater_elem(0).reshape([4, 4, classes]);
        let source = Tensor::<2, Int>::zeros([batch * tokens, classes], &device).cast(IntDType::I32)
            .select_assign(0, source_indices, support, IndexingUpdateOp::Add)
            .greater_elem(0).reshape([batch, tokens, classes]);
        (query, source)
    }
    fn fixture(classes: usize, repeated: bool, strided: bool, tracked: usize, device: &Device) {
        let canonical=classes+3; // C+1 raw boundaries, positive NONE, unused padding.
        let shapes = [[4, 4, classes], [2, 3, classes], [4, 4, canonical], [2, 3, classes]];
        let values: [Vec<f32>; 4] = [
            (0..16 * classes).map(|i| ((i * 7 % 31) as f32 - 15.0) / 9.0).collect(),
            (0..6 * classes).map(|i| ((i * 11 % 37) as f32 - 18.0) / 13.0).collect(),
            (0..16 * canonical).map(|i| ((i * 13 % 23) as f32 - 11.0) / 7.0).collect(),
            (0..6 * classes).map(|i| {
                let row = i / classes;
                let byte = i % classes;
                if row%3==2 {if byte==0 {0.0}else{1.0}}
                else if (row == 0 && byte == 1) || (row == 1 && byte == 2) || (row == 3 && byte == 0) { 1.0 } else { 0.0 }
            }).collect(),
        ];
        let alias_values:Vec<i64>=(0..6*classes).map(|i|{
            let row=i/classes;let byte=i%classes;
            if row%3==2||values[3][i]!=0.0 {-1}else{40+(row/3*(classes+1)+byte+row%3) as i64}
        }).collect();
        let aliases=Tensor::<3,Int>::from_data(TensorData::new(alias_values.clone(),[2,3,classes]),device);
        let ranges=Tensor::<2,Int>::from_data(TensorData::new(vec![
            40i64,40+classes as i64+1,40,40+classes as i64+1,
            40+classes as i64+1,40+2*(classes as i64+1),40+classes as i64+1,40+2*(classes as i64+1)],[4,2]),device);
        let actual: [Tensor<3>; 4] = std::array::from_fn(|i| {
            let value = view(values[i].clone(), shapes[i], strided, device);
            if tracked & (1 << i) != 0 || i == 3 { value.require_grad() } else { value }
        });
        let expected: [Tensor<3>; 4] = std::array::from_fn(|i| {
            let value = actual[i].clone().inner().autodiff();
            if tracked & (1 << i) != 0 { value.require_grad() } else { value }
        });
        // Unique keys share both queries across tokens and physical sources
        // across fields/owners. The final condition has no legal point.
        let key_values = vec![0i64, 2, 3, 12, 22, 30, 41, 43];
        let unique = key_values.len();
        let query_index_values: Vec<i32> = key_values.iter().map(|&key| {
            let group = key / 3;
            ((group % 4) * 4 + group / 4) as i32
        }).collect();
        let source_index_values: Vec<i32> = key_values.iter().map(|&key| {
            let owner = key / 3 / 4;
            ((owner / 2) * 3 + key % 3) as i32
        }).collect();
        let mut weight_index_values=Vec::with_capacity(unique*classes);
        for (&query_index,&source_index) in query_index_values.iter().zip(&source_index_values) {
            for byte in 0..classes {
                let local=if source_index%3==2 {classes+1}
                    else {let alias=alias_values[source_index as usize*classes+byte];
                        if alias<0 {0}else{(alias-40-(source_index as usize/3*(classes+1)) as i64) as usize}};
                weight_index_values.push(query_index*canonical as i32+local as i32);
            }
        }
        let weight_indices=Tensor::<2,Int>::from_data(TensorData::new(weight_index_values,[unique,classes]),device);
        let rows = if repeated {
            vec![vec![-1, 0, 0, 2, 4, classes as i32], vec![0,1,3], vec![0, 2], vec![0, 4, 4],
                vec![1, 2], vec![2, 3], vec![0, 1], vec![-1, classes as i32]]
        } else {
            vec![vec![0], vec![0], vec![2], vec![4], vec![1], vec![2], vec![0], vec![classes as i32]]
        };
        let mut point_offset_values = vec![0i32];
        let mut group_values = Vec::new();
        let mut byte_values = Vec::new();
        for (row, bytes) in rows.into_iter().enumerate() {
            group_values.extend(std::iter::repeat_n(row as i32, bytes.len()));
            byte_values.extend(bytes);
            point_offset_values.push(byte_values.len() as i32);
        }
        // Invalid-condition tail is deliberately excluded from point offsets.
        group_values.extend([unique as i32, unique as i32]);
        byte_values.extend([2, 0]);
        let points = byte_values.len();
        let mut source_order_values = (0..unique).collect::<Vec<_>>();
        source_order_values.sort_by_key(|&row| (source_index_values[row], row));
        let mut query_offset_values = vec![0i32; 17];
        for group in 0..16 {
            query_offset_values[group + 1] = key_values.iter().filter(|&&key| key / 3 <= group as i64).count() as i32;
        }
        let mut source_offset_values = vec![0i32; 7];
        for group in 0..6 {
            source_offset_values[group + 1] = source_index_values.iter().filter(|&&index| index <= group as i32).count() as i32;
        }
        let keys = Tensor::<1, Int>::from_data(TensorData::new(key_values, [unique]), device).cast(IntDType::I64);
        let int = |values: Vec<i32>| {
            let n = values.len();
            Tensor::<1, Int>::from_data(TensorData::new(values, [n]), device).cast(IntDType::I32)
        };
        let point_offsets = int(point_offset_values);
        let groups = int(group_values);
        let bytes = int(byte_values);
        let source_order = int(source_order_values.into_iter().map(|v| v as i32).collect());
        let query_offsets = int(query_offset_values);
        let source_offsets = int(source_offset_values);
        let query_indices = int(query_index_values);
        let source_indices = int(source_index_values);
        let output = log_probs(actual[0].clone(), actual[1].clone(), actual[2].clone(),aliases.clone(),ranges.clone(),actual[3].clone(), keys.clone(),
            point_offsets.clone(), groups.clone(), bytes.clone(), source_order.clone(), query_offsets.clone(), source_offsets.clone());
        let reference = mathematical(&expected, query_indices.clone(), source_indices.clone(),weight_indices,groups.clone(), bytes.clone());
        close(output.clone(), reference.clone());
        let (query_support, source_support) = structural_support(reference.clone(), actual[3].clone().inner(),
            query_indices, source_indices, groups.clone());
        let upstream = Tensor::<1>::from_data(TensorData::new(
            (0..points).map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0).collect::<Vec<_>>(), [points]), device);
        let gradients = (output.clone().mask_fill(output.equal_elem(f32::NEG_INFINITY), 0.0) * upstream.clone()).sum().backward();
        let reference_gradients = (reference.clone().mask_fill(reference.clone().equal_elem(f32::NEG_INFINITY), 0.0) * upstream).sum().backward();
        for i in 0..3 {
            if tracked & (1 << i) != 0 {
                let actual_gradient=actual[i].grad(&gradients).expect("grouped byte conditional VJP");
                let expected_gradient=expected[i].grad(&reference_gradients).expect("mathematical byte conditional VJP");
                if i==2 {
                    close(actual_gradient.clone(),expected_gradient);
                    let data=actual_gradient.to_data().try_to_vec_as::<f32>().unwrap();
                    for row in 0..16 {for local in classes+1..canonical {assert_eq!(data[row*canonical+local],0.0);}}
                } else {
                    close_gradient(actual_gradient,expected_gradient,if i==1 {source_support.clone()}else{query_support.clone()});
                }
            } else { assert!(actual[i].grad(&gradients).is_none()); }
        }
        assert!(actual[3].grad(&gradients).is_none(), "legality is immutable");
        let detached = log_probs(actual[0].clone().inner(), actual[1].clone().inner(), actual[2].clone().inner(),aliases,ranges,actual[3].clone().inner(),
            keys, point_offsets, groups, bytes, source_order, query_offsets, source_offsets);
        assert!(!detached.is_tracked());
        close(detached, reference.inner());
    }

    #[test]
    fn canonical_byte_condition_values_and_vjps_cube_cpu() {
        let device=Device::cpu().autodiff();
        for repeated in [false,true] {for strided in [false,true] {fixture(5,repeated,strided,7,&device);}}
        for parent in [1,2,4] {fixture(5,true,true,parent,&device);}
    }

    #[test]
    #[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
    fn byte_condition_values_and_grouped_gradients_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        for repeated in [false, true] { for strided in [false, true] {
            fixture(5, repeated, strided, 7, &device);
        }}
        fixture(257, true, true, 7, &device);
        for parent in [1, 2, 4] { fixture(5, true, true, parent, &device); }
        for (unique, points) in [(0, 3), (0, 0), (1, 0)] {
            let output = log_probs(Tensor::zeros([4, 4, 5], &device), Tensor::zeros([2, 3, 5], &device),
                Tensor::zeros([4, 4, 8], &device),Tensor::zeros([2,3,5],&device),Tensor::zeros([4,2],&device), Tensor::zeros([2, 3, 5], &device),
                Tensor::zeros([unique], &device), Tensor::zeros([unique + 1], &device),
                Tensor::zeros([points], &device), Tensor::zeros([points], &device),
                Tensor::zeros([unique], &device), Tensor::zeros([17], &device), Tensor::zeros([7], &device));
            assert_eq!(output.dims(), [points]);
            assert!(!output.is_tracked());
            close(output, Tensor::full([points], f32::NEG_INFINITY, &device));
        }
    }

    fn singleton_none_case(device:&Device) {
        let query=Tensor::full([4,1,3],23.0,device).require_grad();
        let source=Tensor::full([1,1,3],-41.0,device).require_grad();
        let weights=Tensor::from_data(TensorData::new(vec![0.2f32,99.0,f32::NEG_INFINITY,99.0,1.0,99.0,-0.4,99.0],[4,1,2]),device).require_grad();
        let int=|v:Vec<i64>|{let n=v.len();Tensor::<1,Int>::from_data(TensorData::new(v,[n]),device)};
        let output=log_probs(query.clone(),source.clone(),weights.clone(),
            Tensor::full([1,1,3],-1,device),Tensor::from_data(TensorData::new(vec![77i64,77],[1,2]),device),
            Tensor::ones([1,1,3],device),int(vec![0,1,2,3]),int(vec![0,2,4,6,8]),
            int(vec![0,0,1,1,2,2,3,3]),int(vec![0,1,0,1,0,1,0,1]),int(vec![0,1,2,3]),
            int(vec![0,1,2,3,4]),int(vec![0,4]));
        close(output.clone(),Tensor::from_data(TensorData::new(vec![0.0f32,f32::NEG_INFINITY,
            f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY],[8]),device));
        let gradients=output.clone().mask_fill(output.equal_elem(f32::NEG_INFINITY),0.0).sum().backward();
        for gradient in [query.grad(&gradients).unwrap(),source.grad(&gradients).unwrap(),weights.grad(&gradients).unwrap()] {
            assert!(gradient.to_data().try_to_vec_as::<f32>().unwrap().into_iter().all(|v|v==0.0));
        }
    }

    #[test]
    fn singleton_none_byte_condition_and_vjp_cube_cpu() {
        singleton_none_case(&Device::cpu().autodiff());
    }

    #[test]
    #[ignore="CUDA backend; requires DRE_TEST_GPU=1"]
    fn singleton_none_byte_condition_and_vjp_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        singleton_none_case(&dre_core::gpu_device().autodiff());
    }
}
