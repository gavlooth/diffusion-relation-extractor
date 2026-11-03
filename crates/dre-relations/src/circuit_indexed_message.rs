//! Compensated reverse messages over an indexed, shared owner transition bank.
//!
//! Events retain only O(choices * states) messages and saved statistics. The
//! backward builds stable owner event lists once and reduces directly into the
//! original owner bank; it never allocates event-by-state-square adjoints.
//! When both bank adjoints are requested, normalizer rows subtract the already
//! reduced transition adjoint in ascending input order. Normalizer-only VJPs
//! recompute scalar adjoints without allocating an unrequested transition bank.
//! Forward caches a fixed 32-state by 32-input transition tile in shared
//! memory. Padded input-major storage avoids shared-bank conflicts. Four flat
//! (event, choice) slots share that bank when their owners match. Each slot
//! prepares its message + emission input tile once for all 32 output lanes,
//! reusing the transition tile's barriers and preserving both scalar passes'
//! ascending input/reduction order.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::{FloatTensorOps, IntTensorOps},
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log::LogValue;
use crate::circuit_log::scalar::{LogPair, add_pair};
use crate::circuit_log_fused::circuit_address_type;

fn forward_meta(message: &TensorSpec, _emission: &TensorSpec, _owner: &TensorSpec,
    _transition: &TensorSpec, _transition_low: &TensorSpec,
    _normalizer: &TensorSpec, _normalizer_low: &TensorSpec, save_stats: &bool)
    -> (TensorSpec, TensorSpec) {
    let stats = if *save_stats {
        TensorSpec::new(Shape::new([message.shape[0], message.shape[1], message.shape[2], 3]), DType::F32)
    } else { TensorSpec::new(Shape::new([0]), DType::F32) };
    (message.clone(), stats)
}
fn backward_meta(message: &TensorSpec, _emission: &TensorSpec, _owner: &TensorSpec,
    transition: &TensorSpec, _transition_low: &TensorSpec,
    normalizer: &TensorSpec, _normalizer_low: &TensorSpec, _stats: &TensorSpec, _grad: &TensorSpec,
    input_grad: &bool, transition_grad: &bool, normalizer_grad: &bool)
    -> (TensorSpec, TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *input_grad { message.clone() } else { empty() },
        if *transition_grad { transition.clone() } else { empty() },
        if *normalizer_grad { normalizer.clone() } else { empty() })
}

#[backend_extension(Cube, Autodiff, Fusion)]
trait IndexedMessageOps: Backend {
    #[fusion(meta = forward_meta)]
    fn indexed_message(message: FloatTensor<Self>, emission: FloatTensor<Self>, owner: IntTensor<Self>,
        transition: FloatTensor<Self>, transition_low: FloatTensor<Self>,
        normalizer: FloatTensor<Self>, normalizer_low: FloatTensor<Self>, save_stats: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn indexed_message_backward(message: FloatTensor<Self>, emission: FloatTensor<Self>, owner: IntTensor<Self>,
        transition: FloatTensor<Self>, transition_low: FloatTensor<Self>,
        normalizer: FloatTensor<Self>, normalizer_low: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        input_grad: bool, transition_grad: bool, normalizer_grad: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[cube]
fn read_pair(values: &View<f32>, event: usize, choice: usize, state: usize) -> LogPair {
    let index = event * values.stride(0) + choice * values.stride(1) + state * values.stride(2);
    LogPair { high: values[index], low: values[index + values.stride(3)] }
}
#[cube]
fn score(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer: &View<f32>, normalizer_low: &View<f32>,
    event: usize, choice: usize, owner: usize, input: usize, state: usize) -> LogPair {
    let pair = add_pair(read_pair(message, event, choice, input), read_pair(emission, event, choice, input));
    let high = transition[owner * transition.stride(0) + state * transition.stride(1) + input * transition.stride(2)];
    let low = transition_low[owner * transition_low.stride(0) + state * transition_low.stride(1) + input * transition_low.stride(2)];
    let norm_high = normalizer[owner * normalizer.stride(0) + state * normalizer.stride(1)];
    let norm_low = normalizer_low[owner * normalizer_low.stride(0) + state * normalizer_low.stride(1)];
    add_pair(add_pair(pair, LogPair { high, low }), LogPair { high: -norm_high, low: -norm_low })
}
#[cube(launch, address_type = "dynamic")]
fn forward_kernel(message: &View<f32>, emission: &View<f32>, owners: &View<i32>,
    transition: &View<f32>, transition_low: &View<f32>, normalizer: &View<f32>, normalizer_low: &View<f32>,
    output: &mut View<f32>, stats: &mut View<f32>, #[comptime] save_stats: bool) {
    let states=message.shape(2);let choices=message.shape(1);
    let state_tiles=(states+31)/32;let slots=message.shape(0)*choices;let slot_groups=(slots+3)/4;
    let cube=CUBE_POS as usize;let unit=UNIT_POS as usize;
    // This guard is uniform for the whole CTA. No lane leaves after the
    // shared-memory barriers begin, even on partial state/choice tiles.
    if cube>=state_tiles*slot_groups {terminate!();}
    let state_first=(cube%state_tiles)*32;let first_slot=(cube/state_tiles)*4;
    let slot=first_slot+unit/32;
    let event=slot/choices;let choice=slot%choices;
    let local_state=unit%32;let state=state_first+local_state;
    let active=state<states&&slot<slots;
    let cached_owner=usize::cast_from(owners[(first_slot/choices)*owners.stride(0)]);
    let mut owner=cached_owner;
    if slot<slots {owner=usize::cast_from(owners[event*owners.stride(0)]);}
    let mut norm_high=0.0f32;let mut norm_low=0.0f32;
    if active {
        norm_high=normalizer[owner*normalizer.stride(0)+state*normalizer.stride(1)];
        norm_low=normalizer_low[owner*normalizer_low.stride(0)+state*normalizer_low.stride(1)];
    }
    // A warp loads one contiguous input row, then stores its transpose with
    // stride 33. Compute warps read contiguous states for one input; neither
    // the load/store transpose nor the compute access conflicts on 32 banks.
    let mut tile_high=Shared::new_slice(32usize*33usize);
    let mut tile_low=Shared::new_slice(32usize*33usize);
    // Each warp prepares one slot's 32 inputs. Compute lanes broadcast the
    // same pair from shared memory instead of reloading and adding it 32
    // times. The existing tile barriers cover preparation and reuse, so this
    // costs only 1 KiB per CTA, with no global bank or extra launch/barrier.
    let mut prepared_high=Shared::new_slice(128usize);
    let mut prepared_low=Shared::new_slice(128usize);
    let input_tiles=(states+31)/32;
    let mut high=f32::cast_from(f32::NEG_INFINITY);let mut low=0.0f32;
    for tile in 0..input_tiles {
        let input_first=tile*32;
        let prepared_input=input_first+local_state;
        let mut pair_high=0.0f32;let mut pair_low=0.0f32;
        if slot<slots&&prepared_input<states {
            let pair=add_pair(read_pair(message,event,choice,prepared_input),read_pair(emission,event,choice,prepared_input));
            pair_high=pair.high;pair_low=pair.low;
        }
        prepared_high[unit]=pair_high;prepared_low[unit]=pair_low;
        for load in 0usize..8usize {
            let linear=unit+load*128;let row=linear/32;let column=linear%32;
            let source_state=state_first+row;let input=input_first+column;
            let mut h=0.0f32;let mut l=0.0f32;
            if source_state<states&&input<states {
                h=transition[cached_owner*transition.stride(0)+source_state*transition.stride(1)+input*transition.stride(2)];
                l=transition_low[cached_owner*transition_low.stride(0)+source_state*transition_low.stride(1)+input*transition_low.stride(2)];
            }
            let at=column*33+row;tile_high[at]=h;tile_low[at]=l;
        }
        sync_cube();
        if active {
            for column in 0usize..32usize {
                let input=input_first+column;
                if input<states {
                    let prepared_at=(unit/32)*32+column;
                    let pair=LogPair {high:prepared_high[prepared_at],low:prepared_low[prepared_at]};
                    let at=column*33+local_state;let mut h=0.0f32;let mut l=0.0f32;
                    if owner==cached_owner {h=tile_high[at];l=tile_low[at];}else {
                        h=transition[owner*transition.stride(0)+state*transition.stride(1)+input*transition.stride(2)];
                        l=transition_low[owner*transition_low.stride(0)+state*transition_low.stride(1)+input*transition_low.stride(2)];
                    }
                    let weighted=add_pair(pair,LogPair {high:h,low:l});
                    let value=add_pair(weighted,LogPair {high:-norm_high,low:-norm_low});
                    if value.high.is_nan()||value.low.is_nan()||value.high>high||(value.high==high&&value.low>low) {
                        high=value.high;low=value.low;if value.low.is_nan(){high=value.low;}
                    }
                }
            }
        }
        sync_cube();
    }
    let mut sum=0.0f32;
    for tile in 0..input_tiles {
        let input_first=tile*32;
        let prepared_input=input_first+local_state;
        let mut pair_high=0.0f32;let mut pair_low=0.0f32;
        if slot<slots&&prepared_input<states {
            let pair=add_pair(read_pair(message,event,choice,prepared_input),read_pair(emission,event,choice,prepared_input));
            pair_high=pair.high;pair_low=pair.low;
        }
        prepared_high[unit]=pair_high;prepared_low[unit]=pair_low;
        for load in 0usize..8usize {
            let linear=unit+load*128;let row=linear/32;let column=linear%32;
            let source_state=state_first+row;let input=input_first+column;
            let mut h=0.0f32;let mut l=0.0f32;
            if source_state<states&&input<states {
                h=transition[cached_owner*transition.stride(0)+source_state*transition.stride(1)+input*transition.stride(2)];
                l=transition_low[cached_owner*transition_low.stride(0)+source_state*transition_low.stride(1)+input*transition_low.stride(2)];
            }
            let at=column*33+row;tile_high[at]=h;tile_low[at]=l;
        }
        sync_cube();
        if active&&high!=f32::NEG_INFINITY {
            for column in 0usize..32usize {
                let input=input_first+column;
                if input<states {
                    let prepared_at=(unit/32)*32+column;
                    let pair=LogPair {high:prepared_high[prepared_at],low:prepared_low[prepared_at]};
                    let at=column*33+local_state;let mut h=0.0f32;let mut l=0.0f32;
                    if owner==cached_owner {h=tile_high[at];l=tile_low[at];}else {
                        h=transition[owner*transition.stride(0)+state*transition.stride(1)+input*transition.stride(2)];
                        l=transition_low[owner*transition_low.stride(0)+state*transition_low.stride(1)+input*transition_low.stride(2)];
                    }
                    let weighted=add_pair(pair,LogPair {high:h,low:l});
                    let value=add_pair(weighted,LogPair {high:-norm_high,low:-norm_low});
                    sum+=((value.high-high)+(value.low-low)).exp();
                }
            }
        }
        sync_cube();
    }
    if active {
        let mut result_high=f32::cast_from(f32::NEG_INFINITY);let mut result_low=0.0f32;
        if high!=f32::NEG_INFINITY {
            let result=add_pair(LogPair {high,low},LogPair {high:sum.ln(),low:0.0f32});
            result_high=result.high;result_low=result.low;
        }
        let at=event*output.stride(0)+choice*output.stride(1)+state*output.stride(2);
        let residual=at+output.stride(3);output[at]=result_high;output[residual]=result_low;
        if comptime!(save_stats) {
            let at=event*stats.stride(0)+choice*stats.stride(1)+state*stats.stride(2);
            let residual=at+stats.stride(3);let reciprocal=at+2*stats.stride(3);
            let mut inverse=0.0f32;if high!=f32::NEG_INFINITY {inverse=1.0f32/sum;}
            stats[at]=high;stats[residual]=low;stats[reciprocal]=inverse;
        }
    }
}
#[cube]
fn adjoint(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    event: usize, choice: usize, owner: usize, input: usize, state: usize) -> f32 {
    let at = event * stats.stride(0) + choice * stats.stride(1) + state * stats.stride(2);
    let high = stats[at];
    let mut result = 0.0f32;
    if high != f32::NEG_INFINITY {
        let low = stats[at + stats.stride(3)];
        let inverse = stats[at + 2 * stats.stride(3)];
        let value = score(message, emission, transition, transition_low, normalizer, normalizer_low, event, choice, owner, input, state);
        // Match circuit_message: high is the centering coordinate; low carries
        // the scalar adjoint of the compensated log-sum.
        let upstream = grad[event * grad.stride(0) + choice * grad.stride(1) + state * grad.stride(2) + grad.stride(3)];
        result = ((value.high - high) + (value.low - low)).exp() * inverse * upstream;
    }
    result
}
#[cube(launch, address_type = "dynamic")]
fn input_backward_kernel(message: &View<f32>, emission: &View<f32>, owners: &View<i32>,
    transition: &View<f32>, transition_low: &View<f32>, normalizer: &View<f32>, normalizer_low: &View<f32>,
    stats: &View<f32>, grad: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let choices = message.shape(1);
    if index >= message.shape(0) * choices * states { terminate!(); }
    let input = index % states;
    let choice = (index / states) % choices;
    let event = index / (states * choices);
    let owner = usize::cast_from(owners[event * owners.stride(0)]);
    let mut total = 0.0f32;
    for state in 0..states {
        total += adjoint(message, emission, transition, transition_low, normalizer, normalizer_low, stats, grad, event, choice, owner, input, state);
    }
    let at = event * output.stride(0) + choice * output.stride(1) + input * output.stride(2);
    let residual = at + output.stride(3);
    output[at] = total;
    output[residual] = total;
}

// Build ascending event lists without atomic insertion, which would reorder
// the owner reductions. This metadata scan is O(owners * events), performed
// once per backward, rather than once per owner/state-square element.
#[cube(launch, address_type = "dynamic")]
fn owner_groups_kernel(owners: &View<i32>, heads: &mut View<i32>, next: &mut View<i32>) {
    let owner = ABSOLUTE_POS as usize;
    if owner >= heads.shape(0) { terminate!(); }
    let mut first = i32::cast_from(-1i32);
    let mut previous = i32::cast_from(-1i32);
    for event in 0..owners.shape(0) {
        if owners[event * owners.stride(0)] == i32::cast_from(owner) {
            if previous < 0i32 { first = i32::cast_from(event); }
            else { next[usize::cast_from(previous)] = i32::cast_from(event); }
            previous = i32::cast_from(event);
        }
    }
    if previous >= 0i32 { next[usize::cast_from(previous)] = -1i32; }
    heads[owner] = first;
}
#[cube(launch, address_type = "dynamic")]
fn transition_backward_kernel(message: &View<f32>, emission: &View<f32>, heads: &View<i32>, next: &View<i32>,
    transition: &View<f32>, transition_low: &View<f32>, normalizer: &View<f32>, normalizer_low: &View<f32>,
    stats: &View<f32>, grad: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    if index >= transition.shape(0) * states * states { terminate!(); }
    let input = index % states;
    let state = (index / states) % states;
    let owner = index / (states * states);
    let mut event_id = heads[owner];
    let mut total = 0.0f32;
    while event_id >= 0i32 {
        let event = usize::cast_from(event_id);
        for choice in 0..message.shape(1) {
            total += adjoint(message, emission, transition, transition_low, normalizer, normalizer_low, stats, grad, event, choice, owner, input, state);
        }
        event_id = next[event];
    }
    let destination = owner * output.stride(0) + state * output.stride(1) + input * output.stride(2);
    output[destination] = total;
}
#[cube(launch, address_type = "dynamic")]
fn normalizer_backward_kernel(message: &View<f32>, emission: &View<f32>, heads: &View<i32>, next: &View<i32>,
    transition: &View<f32>, transition_low: &View<f32>, normalizer: &View<f32>, normalizer_low: &View<f32>,
    stats: &View<f32>, grad: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    if index >= transition.shape(0) * states { terminate!(); }
    let state = index % states;
    let owner = index / states;
    let mut event_id = heads[owner];
    let mut total = 0.0f32;
    while event_id >= 0i32 {
        let event = usize::cast_from(event_id);
        for choice in 0..message.shape(1) {
            for input in 0..states {
                total -= adjoint(message, emission, transition, transition_low, normalizer, normalizer_low, stats, grad, event, choice, owner, input, state);
            }
        }
        event_id = next[event];
    }
    let destination = owner * output.stride(0) + state * output.stride(1);
    output[destination] = total;
}

#[cube(launch, address_type = "dynamic")]
fn normalizer_from_transition_kernel(transition_gradient: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let states = transition_gradient.shape(1);
    if index >= transition_gradient.shape(0) * states { terminate!(); }
    let state = index % states;
    let owner = index / states;
    let source = owner * transition_gradient.stride(0) + state * transition_gradient.stride(1);
    let mut total = 0.0f32;
    for input in 0..states {
        total -= transition_gradient[source + input * transition_gradient.stride(2)];
    }
    let destination = owner * output.stride(0) + state * output.stride(1);
    output[destination] = total;
}
fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let groups = elements.div_ceil(128);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "indexed message dispatch exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl IndexedMessageOps for CubeBackend {
    fn indexed_message(message: CubeTensor, emission: CubeTensor, owner: CubeTensor,
        transition: CubeTensor, transition_low: CubeTensor, normalizer: CubeTensor, normalizer_low: CubeTensor,
        save_stats: bool) -> (CubeTensor, CubeTensor) {
        let shape = message.shape();
        let output = Self::float_empty(shape.clone(), &message.device, DType::F32.into());
        let stats = Self::float_empty(if save_stats { Shape::new([shape[0], shape[1], shape[2], 3]) }
            else { Shape::new([0]) }, &message.device, DType::F32.into());
        let elements = shape.num_elements() / 2;
        if elements > 0 {
            let client = message.client.clone();
            let cubes=shape[0].checked_mul(shape[1]).map(|value|value.div_ceil(4)).and_then(|value|value.checked_mul(shape[2].div_ceil(32)))
                .expect("indexed forward tile count fits usize");
            let threads=cubes.checked_mul(128).expect("indexed forward dispatch fits usize");
            forward_kernel::launch(&client, dispatch(&client, threads), CubeDim::new_1d(128),
                circuit_address_type([&message, &emission, &owner, &transition, &transition_low, &normalizer, &normalizer_low, &output, &stats]),
                message.into_tensor_arg(), emission.into_tensor_arg(), owner.into_tensor_arg(),
                transition.into_tensor_arg(), transition_low.into_tensor_arg(), normalizer.into_tensor_arg(), normalizer_low.into_tensor_arg(),
                output.clone().into_tensor_arg(), stats.clone().into_tensor_arg(), save_stats);
        }
        (output, stats)
    }
    fn indexed_message_backward(message: CubeTensor, emission: CubeTensor, owner: CubeTensor,
        transition: CubeTensor, transition_low: CubeTensor, normalizer: CubeTensor, normalizer_low: CubeTensor,
        stats: CubeTensor, grad: CubeTensor, input_grad: bool, transition_grad: bool, normalizer_grad: bool)
        -> (CubeTensor, CubeTensor, CubeTensor) {
        let dx = Self::float_empty(if input_grad { message.shape() } else { Shape::new([0]) }, &message.device, DType::F32.into());
        let dt = Self::float_empty(if transition_grad { transition.shape() } else { Shape::new([0]) }, &message.device, DType::F32.into());
        let dn = Self::float_empty(if normalizer_grad { normalizer.shape() } else { Shape::new([0]) }, &message.device, DType::F32.into());
        let elements = message.shape().num_elements() / 2;
        let owners = transition.shape()[0];
        let states = message.shape()[2];
        let client = message.client.clone();
        if input_grad && elements > 0 {
            input_backward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&message, &emission, &owner, &transition, &transition_low, &normalizer, &normalizer_low, &stats, &grad, &dx]),
                message.clone().into_tensor_arg(), emission.clone().into_tensor_arg(), owner.clone().into_tensor_arg(),
                transition.clone().into_tensor_arg(), transition_low.clone().into_tensor_arg(), normalizer.clone().into_tensor_arg(), normalizer_low.clone().into_tensor_arg(),
                stats.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dx.clone().into_tensor_arg());
        }
        if (transition_grad || normalizer_grad) && owners > 0 {
            let heads = Self::int_empty(Shape::new([owners]), &message.device, DType::I32.into());
            let next = Self::int_empty(Shape::new([message.shape()[0]]), &message.device, DType::I32.into());
            owner_groups_kernel::launch(&client, dispatch(&client, owners), CubeDim::new_1d(128),
                circuit_address_type([&owner, &heads, &next]), owner.into_tensor_arg(), heads.clone().into_tensor_arg(), next.clone().into_tensor_arg());
            if transition_grad {
                transition_backward_kernel::launch(&client, dispatch(&client, owners * states * states), CubeDim::new_1d(128),
                    circuit_address_type([&message, &emission, &heads, &next, &transition, &transition_low, &normalizer, &normalizer_low, &stats, &grad, &dt]),
                    message.clone().into_tensor_arg(), emission.clone().into_tensor_arg(), heads.clone().into_tensor_arg(), next.clone().into_tensor_arg(),
                    transition.clone().into_tensor_arg(), transition_low.clone().into_tensor_arg(), normalizer.clone().into_tensor_arg(), normalizer_low.clone().into_tensor_arg(),
                    stats.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dt.clone().into_tensor_arg());
            }
            if normalizer_grad {
                if transition_grad {
                    normalizer_from_transition_kernel::launch(&client, dispatch(&client, owners * states), CubeDim::new_1d(128),
                        circuit_address_type([&dt, &dn]), dt.clone().into_tensor_arg(), dn.clone().into_tensor_arg());
                } else {
                    normalizer_backward_kernel::launch(&client, dispatch(&client, owners * states), CubeDim::new_1d(128),
                        circuit_address_type([&message, &emission, &heads, &next, &transition, &transition_low, &normalizer, &normalizer_low, &stats, &grad, &dn]),
                        message.into_tensor_arg(), emission.into_tensor_arg(), heads.into_tensor_arg(), next.into_tensor_arg(),
                        transition.into_tensor_arg(), transition_low.into_tensor_arg(), normalizer.into_tensor_arg(), normalizer_low.into_tensor_arg(),
                        stats.into_tensor_arg(), grad.into_tensor_arg(), dn.clone().into_tensor_arg());
                }
            }
        }
        (dx, dt, dn)
    }
}

#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    message: B::FloatTensorPrimitive, emission: B::FloatTensorPrimitive, owner: B::IntTensorPrimitive,
    transition: B::FloatTensorPrimitive, transition_low: B::FloatTensorPrimitive,
    normalizer: B::FloatTensorPrimitive, normalizer_low: B::FloatTensorPrimitive, stats: B::FloatTensorPrimitive,
}
impl<B: Backend + IndexedMessageOps, C: CheckpointStrategy> IndexedMessageOps for Autodiff<B, C> {
    fn indexed_message(message: FloatTensor<Self>, emission: FloatTensor<Self>, owner: IntTensor<Self>,
        transition: FloatTensor<Self>, transition_low: FloatTensor<Self>, normalizer: FloatTensor<Self>, normalizer_low: FloatTensor<Self>,
        save_stats: bool) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct MessageBackward;
        impl<B: Backend + IndexedMessageOps> Backward<B, 6> for MessageBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 6>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nm, ne, nt, ntl, nn, nnl] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { message, emission, owner, transition, transition_low, normalizer, normalizer_low, stats } = ops.state;
                let (dx, dt, dn) = B::indexed_message_backward(message, emission, owner, transition, transition_low, normalizer, normalizer_low, stats, grad,
                    nm.is_some() || ne.is_some(), nt.is_some() || ntl.is_some(), nn.is_some() || nnl.is_some());
                for node in [nm, ne].into_iter().flatten() { grads.register::<B>(node.id, dx.clone()); }
                for node in [nt, ntl].into_iter().flatten() { grads.register::<B>(node.id, dt.clone()); }
                for node in [nn, nnl].into_iter().flatten() { grads.register::<B>(node.id, dn.clone()); }
            }
        }
        let nodes = [message.node(), emission.node(), transition.node(), transition_low.node(), normalizer.node(), normalizer_low.node()];
        let (message, emission, transition, transition_low, normalizer, normalizer_low) =
            (message.into_primitive(), emission.into_primitive(), transition.into_primitive(), transition_low.into_primitive(), normalizer.into_primitive(), normalizer_low.into_primitive());
        let prep = MessageBackward.prepare::<C>(nodes).compute_bound().stateful();
        let tracked = matches!(&prep, OpsKind::Tracked(_));
        let (output, stats) = B::indexed_message(message.clone(), emission.clone(), owner.clone(), transition.clone(), transition_low.clone(),
            normalizer.clone(), normalizer_low.clone(), save_stats || tracked);
        let output = match prep {
            OpsKind::Tracked(prep) => prep.finish(BackwardState { message, emission, owner, transition, transition_low, normalizer, normalizer_low, stats: stats.clone() }, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        };
        (output, Self::from_inner(stats))
    }
    fn indexed_message_backward(message: FloatTensor<Self>, emission: FloatTensor<Self>, owner: IntTensor<Self>,
        transition: FloatTensor<Self>, transition_low: FloatTensor<Self>, normalizer: FloatTensor<Self>, normalizer_low: FloatTensor<Self>,
        stats: FloatTensor<Self>, grad: FloatTensor<Self>, input_grad: bool, transition_grad: bool, normalizer_grad: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dt, dn) = B::indexed_message_backward(Self::inner(message), Self::inner(emission), owner,
            Self::inner(transition), Self::inner(transition_low), Self::inner(normalizer), Self::inner(normalizer_low), Self::inner(stats), Self::inner(grad),
            input_grad, transition_grad, normalizer_grad);
        (Self::from_inner(dx), Self::from_inner(dt), Self::from_inner(dn))
    }
}

/// Reverse transition message. Owner IDs must be valid indices into the bank;
/// their order is unrestricted and repeated IDs accumulate into that bank.
pub(crate) fn indexed_message_step_split(message: LogValue<3>, emission: LogValue<3>, owner: Tensor<1, Int>,
    transition: LogValue<3>, normalizer: LogValue<3>) -> LogValue<3> {
    let [events, choices, states] = message.dims();
    let owners = transition.dims()[0];
    assert!(states > 0);
    assert!(events <= i32::MAX as usize && owners <= i32::MAX as usize);
    assert_eq!(emission.dims(), [events, choices, states]);
    assert_eq!(owner.dims(), [events]);
    assert_eq!(transition.dims(), [owners, states, states]);
    assert_eq!(normalizer.dims(), [owners, states, 1]);
    for value in [&message, &emission, &transition, &normalizer] {
        assert_eq!(value.high.dims(), value.low.dims());
        assert_eq!(value.high.dtype(), DType::F32);
        assert_eq!(value.low.dtype(), DType::F32);
    }
    if events * choices == 0 { return message; }
    let (output, _) = <burn::backend::Dispatch as IndexedMessageOps>::indexed_message(
        message.packed().into_dispatch(), emission.packed().into_dispatch(), owner.inner().cast(IntDType::I32).into_dispatch(),
        transition.high.into_dispatch(), transition.low.into_dispatch(), normalizer.high.into_dispatch(), normalizer.low.into_dispatch(), false);
    LogValue::from_packed(Tensor::from_dispatch(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::{Bool, Device};
    use burn::tensor::{IndexingUpdateOp, TensorData};

    fn view(values: Vec<f32>, [a, b, c]: [usize; 3], layout: usize, device: &Device) -> Tensor<3> {
        match layout {
            1 => {
                let mut storage = vec![f32::NAN; c * (b + 1) * a];
                for i in 0..a { for j in 0..b { for k in 0..c {
                    storage[(k * (b + 1) + j) * a + i] = values[(i * b + j) * c + k];
                }}}
                Tensor::<3>::from_data(TensorData::new(storage, [c, b + 1, a]), device)
                    .swap_dims(0, 2).slice([0..a, 0..b])
            }
            2 => Tensor::<3>::from_data(TensorData::new(values[..b * c].to_vec(), [1, b, c]), device).expand([a, b, c]),
            _ => Tensor::from_data(TensorData::new(values, [a, b, c]), device),
        }
    }
    fn packed_view(high: &Tensor<3>, low: &Tensor<3>) -> Tensor<4> {
        Tensor::stack::<4>(vec![high.clone().inner().swap_dims(0, 2), low.clone().inner().swap_dims(0, 2)], 0)
            .swap_dims(0, 3).swap_dims(1, 2)
    }

    fn same_bits<const D: usize>(actual: Tensor<D>, expected: Tensor<D>) {
        assert_eq!(actual.dims(), expected.dims());
        let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
        let expected = expected.to_data().try_to_vec_as::<f32>().unwrap();
        for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            if expected.is_nan() {
                assert!(actual.is_nan(), "element {index}: {actual} is not NaN");
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}: {actual} != {expected}");
            }
        }
    }

    // Independent untiled CUDA implementation: same scalar operation order,
    // but no shared preparation, cooperative loads, or indexed owner cache.
    // Gather only the small fixture's owner bank; never used in production.
    fn scalar_forward(input: &[Tensor<3>; 8], owner: Tensor<1, Int>,
        message: Tensor<4>, emission: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let selected = |i: usize| input[i].clone().inner().select(0, owner.clone().inner()).unsqueeze_dim::<4>(1).into_dispatch();
        let (output, stats) = <burn::backend::Dispatch as crate::circuit_message::CircuitMessageOps>::circuit_message(
            message.into_dispatch(), emission.into_dispatch(), selected(4), selected(5), selected(6), selected(7), true, true);
        (Tensor::from_dispatch(output), Tensor::from_dispatch(stats))
    }

    fn close(actual: Tensor<3>, expected: Tensor<3>) {
        let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
        let expected = expected.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            if expected.is_finite() {
                assert!(actual.is_finite() && (actual - expected).abs() <= 1.2e-4 * (1.0 + expected.abs()),
                    "element {index}: {actual} != {expected}");
            } else if expected.is_nan() {
                assert!(actual.is_nan(), "element {index}: {actual} is not NaN");
            } else {
                assert_eq!(actual, expected, "element {index}");
            }
        }
    }

    fn close_gradient(actual: Tensor<3>, expected: Tensor<3>, support: Tensor<3, Bool>) {
        close(actual.clone(), expected);
        // A zero oracle gradient can also be signed cancellation on supported
        // paths. Require exact zero from topology, not from its rounded value.
        let unsupported = actual.mask_fill(support, 0.0).to_data().try_to_vec_as::<f32>().unwrap();
        for (index, value) in unsupported.into_iter().enumerate() {
            assert_eq!(value, 0.0, "structurally unsupported gradient at {index}");
        }
    }

    // Independent mathematical CUDA oracle. These tiny test-only broadcasts
    // intentionally materialize the score matrix; production never does.
    // Cancel the known common high offset before adding the small coordinates,
    // so the oracle also tests compensation at a 1e8 common log mass.
    fn mathematical_scores(input: &[Tensor<3>; 8], owner: Tensor<1, Int>) -> Tensor<4> {
        let message_high = input[0].clone().unsqueeze_dim::<4>(2);
        let message_low = input[1].clone().unsqueeze_dim::<4>(2);
        let emission_high = input[2].clone().unsqueeze_dim::<4>(2);
        let emission_low = input[3].clone().unsqueeze_dim::<4>(2);
        let transition_high = input[4].clone().select(0, owner.clone()).unsqueeze_dim::<4>(1);
        let transition_low = input[5].clone().select(0, owner.clone()).unsqueeze_dim::<4>(1);
        let normalizer_high = input[6].clone().select(0, owner.clone()).unsqueeze_dim::<4>(1);
        let normalizer_low = input[7].clone().select(0, owner).unsqueeze_dim::<4>(1);
        (message_high - normalizer_high) + emission_high + transition_high
            + message_low + emission_low + transition_low - normalizer_low
    }

    fn mathematical(input: &[Tensor<3>; 8], owner: Tensor<1, Int>) -> Tensor<3> {
        let [events, choices, states] = input[0].dims();
        let scores = mathematical_scores(input, owner);
        let maximum = scores.clone().inner().max_dim(3).autodiff();
        let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = maximum.mask_fill(absent.clone(), 0.0);
        let sum = (scores - maximum.clone()).exp().sum_dim(3).mask_fill(absent.clone(), 1.0);
        (maximum + sum.log()).mask_fill(absent, f32::NEG_INFINITY).reshape([events, choices, states])
    }

    fn structural_support(input: &[Tensor<3>; 8], owner: Tensor<1, Int>) -> [Tensor<3, Bool>; 3] {
        let [events, choices, states] = input[0].dims();
        let owners = input[4].dims()[0];
        let input = input.each_ref().map(|value| value.clone().inner());
        let scores = mathematical_scores(&input, owner.clone()).is_finite().int().cast(IntDType::I32);
        let vectors = scores.clone().sum_dim(2).reshape([events, choices, states]).greater_elem(0);
        let transition = Tensor::<3, Int>::zeros([owners, states, states], &input[0].device()).cast(IntDType::I32)
            .select_assign(0, owner.inner().cast(IntDType::I32),
                scores.sum_dim(1).reshape([events, states, states]), IndexingUpdateOp::Add);
        let normalizer = transition.clone().sum_dim(2).greater_elem(0);
        [vectors, transition.greater_elem(0), normalizer]
    }

    fn fixture(states:usize,choices:usize,layout:usize,common:f32,tracked:usize,device:&Device) {
        let (events,owners)=(5,4);
        let count = events * choices * states;
        // Owners are unsorted, repeated, and omit owner 1 entirely. Interleaved
        // junk indices ensure the stepped owner view's stride is respected.
        let owner = Tensor::<1, Int>::from_data(
            TensorData::new(vec![2i32, -9, 0, -9, 2, -9, 3, -9, 0, -9], [events * 2]), device)
            .slice([burn::tensor::Slice::new(0, Some((events * 2) as isize), 2)]);
        let shapes = [[events, choices, states], [events, choices, states], [events, choices, states], [events, choices, states],
            [owners, states, states], [owners, states, states], [owners, states, 1], [owners, states, 1]];
        let values: [Vec<f32>; 8] = [
            (0..count).map(|i| if i / (choices * states) == 2 { f32::NEG_INFINITY } else { common }).collect(),
            (0..count).map(|i| (i % 7) as f32 / 11.0).collect(),
            (0..count).map(|i| if states > 1 && i % states == 1 { f32::NEG_INFINITY } else { (i % 13) as f32 / -9.0 }).collect(),
            (0..count).map(|i| (i % 11) as f32 / 17.0).collect(),
            (0..owners * states * states).map(|i| if i / (states * states) == 3 || (states > 1 && i / states % states == states - 1) {
                f32::NEG_INFINITY
            } else { (i % 23) as f32 / -7.0 }).collect(),
            (0..owners * states * states).map(|i| (i % 17) as f32 / 29.0).collect(),
            vec![common; owners * states],
            (0..owners * states).map(|i| (i % 5) as f32 / 13.0).collect(),
        ];
        let actual: [Tensor<3>; 8] = std::array::from_fn(|i| {
            let tensor = view(values[i].clone(), shapes[i], layout, device);
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        // Start independent graphs on the same device, preserving every view's
        // logical values, including broadcasts. No CPU numerical model runs.
        let expected: [Tensor<3>; 8] = std::array::from_fn(|i| {
            let tensor = actual[i].clone().inner().autodiff();
            if tracked & (1 << i) != 0 { tensor.require_grad() } else { tensor }
        });
        let output = indexed_message_step_split(LogValue::new(actual[0].clone(), actual[1].clone()),
            LogValue::new(actual[2].clone(), actual[3].clone()), owner.clone(),
            LogValue::new(actual[4].clone(), actual[5].clone()), LogValue::new(actual[6].clone(), actual[7].clone())).value();
        let reference = mathematical(&expected, owner.clone());
        close(output.clone(), reference.clone());
        let support = structural_support(&expected, owner.clone());
        let upstream = view((0..count).map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0).collect(),
            [events, choices, states], 1, device);
        let gradients = (output.clone().mask_fill(output.clone().equal_elem(f32::NEG_INFINITY), 0.0) * upstream.clone()).sum().backward();
        let reference_gradients = (reference.clone().mask_fill(reference.equal_elem(f32::NEG_INFINITY), 0.0) * upstream.clone()).sum().backward();
        for i in 0..8 {
            if tracked & (1 << i) != 0 {
                let support_index = if i < 4 { 0 } else if i < 6 { 1 } else { 2 };
                close_gradient(actual[i].grad(&gradients).expect("indexed VJP"),
                    expected[i].grad(&reference_gradients).expect("mathematical VJP"), support[support_index].clone());
            } else { assert!(actual[i].grad(&gradients).is_none()); }
        }
        if layout == 1 && tracked == 255 {
            // Feed transposed packed messages directly to the kernel, including
            // K64 and state/input/slot tails, bypassing Tensor::cat's layout.
            let message = packed_view(&actual[0], &actual[1]);
            let emission = packed_view(&actual[2], &actual[3]);
            let owner_primitive = owner.clone().inner().cast(IntDType::I32).into_dispatch();
            let (strided, stats) = <burn::backend::Dispatch as IndexedMessageOps>::indexed_message(
                message.clone().into_dispatch(), emission.clone().into_dispatch(), owner_primitive.clone(),
                actual[4].clone().inner().into_dispatch(), actual[5].clone().inner().into_dispatch(),
                actual[6].clone().inner().into_dispatch(), actual[7].clone().inner().into_dispatch(), true);
            let (scalar, scalar_stats) = scalar_forward(&actual, owner.clone(), message.clone(), emission.clone());
            same_bits(Tensor::<4>::from_dispatch(strided), scalar);
            same_bits(Tensor::<4>::from_dispatch(stats.clone()), scalar_stats);
            let grad = upstream.clone().inner().unsqueeze_dim::<4>(3).expand([events, choices, states, 2]);
            // All eight request combinations remain covered on K3; larger
            // strided fixtures need one full VJP, not eight redundant scans.
            for flags in (0..8).filter(|flags| states == 3 || *flags == 7) {
                let (dx, dt, dn) = <burn::backend::Dispatch as IndexedMessageOps>::indexed_message_backward(
                    message.clone().into_dispatch(), emission.clone().into_dispatch(), owner_primitive.clone(),
                    actual[4].clone().inner().into_dispatch(), actual[5].clone().inner().into_dispatch(),
                    actual[6].clone().inner().into_dispatch(), actual[7].clone().inner().into_dispatch(),
                    stats.clone(), grad.clone().into_dispatch(), flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                if flags & 1 != 0 {
                    let dx = LogValue::from_packed(Tensor::<4>::from_dispatch(dx));
                    let expected = expected[0].grad(&reference_gradients).unwrap().inner();
                    close_gradient(dx.high, expected.clone(), support[0].clone());
                    close_gradient(dx.low, expected, support[0].clone());
                } else { assert_eq!(dx.shape().num_elements(), 0); }
                if flags & 2 != 0 {
                    assert_eq!(dt.shape(), Shape::new([owners, states, states]));
                    close_gradient(Tensor::<3>::from_dispatch(dt), expected[4].grad(&reference_gradients).unwrap().inner(), support[1].clone());
                } else { assert_eq!(dt.shape().num_elements(), 0); }
                if flags & 4 != 0 {
                    assert_eq!(dn.shape(), Shape::new([owners, states, 1]));
                    close_gradient(Tensor::<3>::from_dispatch(dn), expected[6].grad(&reference_gradients).unwrap().inner(), support[2].clone());
                } else { assert_eq!(dn.shape().num_elements(), 0); }
            }
        }
        // Detached execution omits saved statistics; compare it to the same
        // mathematical result after consuming the tracked graph.
        let detached = indexed_message_step_split(LogValue::new(actual[0].clone().inner(), actual[1].clone().inner()),
            LogValue::new(actual[2].clone().inner(), actual[3].clone().inner()), owner,
            LogValue::new(actual[4].clone().inner(), actual[5].clone().inner()),
            LogValue::new(actual[6].clone().inner(), actual[7].clone().inner()));
        assert!(!detached.is_tracked());
        close(detached.value(), output);
    }

    #[test]
    #[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
    fn indexed_message_shared_preparation_nonfinite_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        let (events, choices, states, owners) = (5, 3, 33, 4);
        let shapes = [[events, choices, states], [events, choices, states], [events, choices, states], [events, choices, states],
            [owners, states, states], [owners, states, states], [owners, states, 1], [owners, states, 1]];
        let mut values: [Vec<f32>; 8] = std::array::from_fn(|i| vec![0.0; shapes[i].iter().product()]);
        for slot in 0..events * choices {
            let first = slot * states;
            let last = first + states - 1;
            match slot % 10 {
                0 => values[0][first] = f32::NAN,
                1 => values[3][last] = f32::NAN,
                2 => values[0][first + 16] = f32::INFINITY,
                3 => values[2][first..=last].fill(f32::NEG_INFINITY),
                4 => {},
                5 => values[1][first..=last].fill(f32::NEG_INFINITY),
                6 => { values[0][last] = f32::NEG_INFINITY; values[2][last] = f32::INFINITY; },
                7 => values[3][first + 16] = f32::INFINITY,
                8 => values[1][last] = f32::NAN,
                _ => values[2][first] = f32::NAN,
            }
        }
        let input = std::array::from_fn(|i| view(values[i].clone(), shapes[i], 1, &device));
        let owner = Tensor::<1, Int>::from_data(
            TensorData::new(vec![2i32, -9, 0, -9, 2, -9, 3, -9, 0, -9], [events * 2]), &device)
            .slice([burn::tensor::Slice::new(0, Some((events * 2) as isize), 2)]);
        let message = packed_view(&input[0], &input[1]);
        let emission = packed_view(&input[2], &input[3]);
        let (output, stats) = <burn::backend::Dispatch as IndexedMessageOps>::indexed_message(
            message.clone().into_dispatch(), emission.clone().into_dispatch(), owner.clone().inner().cast(IntDType::I32).into_dispatch(),
            input[4].clone().inner().into_dispatch(), input[5].clone().inner().into_dispatch(),
            input[6].clone().inner().into_dispatch(), input[7].clone().inner().into_dispatch(), true);
        let output = Tensor::<4>::from_dispatch(output);
        let (scalar, scalar_stats) = scalar_forward(&input, owner, message, emission);
        same_bits(output.clone(), scalar);
        same_bits(Tensor::<4>::from_dispatch(stats), scalar_stats);
        // Also assert semantics independently of the scalar implementation:
        // invalid prepared pairs contaminate their own slot, not its neighbors;
        // wholly absent slots retain the exact (-inf, +0) representation.
        let values = output.to_data().try_to_vec_as::<f32>().unwrap();
        for slot in 0..events * choices { for state in 0..states {
            let at = (slot * states + state) * 2;
            match slot % 10 {
                3 | 5 => {
                    assert_eq!(values[at], f32::NEG_INFINITY);
                    assert_eq!(values[at + 1].to_bits(), 0.0f32.to_bits());
                },
                4 => {
                    assert!(values[at].is_finite() && values[at + 1].is_finite());
                },
                _ => assert!(values[at].is_nan(), "slot {slot}, state {state} lost NaN propagation"),
            }
        }}
    }

    #[test]
    #[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
    fn indexed_message_values_and_grouped_gradients_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        // K64 normalizer owner 0/state 13 has supported signed cotangents
        // +1.8, +0.2, -0.2, -1.8 at flattened indices 141, 205, 525, 589.
        // Their real sum is zero; CUDA reduction rounding can leave ~1e-6.
        // Keep the existing tolerance there, but exact zero on absent paths.
        for states in [1, 3, 64] { for layout in [0, 1, 2] {
            fixture(states,2,layout,0.0,255,&device);
        }}
        fixture(3,2,1,1.0e8,255,&device);
        // Each parent can independently be the only tracked coordinate.
        for input in 0..8 {fixture(3,2,1,0.0,1<<input,&device);}
        // Flat four-slot CTAs cross owner/event boundaries at choices=1/3;
        // K33 also exercises a partially live state/input tile.
        fixture(64,1,1,0.0,255,&device);
        fixture(33,3,1,0.0,255,&device);
        for shape in [[0, 2, 3], [5, 0, 3]] {
            let empty = indexed_message_step_split(LogValue::from_tensor(Tensor::zeros(shape, &device)),
                LogValue::from_tensor(Tensor::zeros(shape, &device)), Tensor::zeros([shape[0]], &device),
                LogValue::from_tensor(Tensor::zeros([4, 3, 3], &device)),
                LogValue::from_tensor(Tensor::zeros([4, 3, 1], &device)));
            assert_eq!(empty.dims(), shape);
            assert!(!empty.is_tracked());
        }
    }
}
