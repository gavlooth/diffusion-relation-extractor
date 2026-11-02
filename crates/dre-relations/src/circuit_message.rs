//! Compensated FP32 log-space transition messages and their first-order VJP.
//! Per-state high/residual coordinates survive rare internal paths until later
//! evidence brings them back to comparable mass. No dense score tensor is stored.
//! Tracked messages retain three FP32 statistics per output state (maximum high,
//! maximum residual, reciprocal shifted sum). Backward reuses the exact forward
//! scans instead of repeating two state-square score scans. Detached messages
//! omit the statistics allocation; no state-square scratch or adjoint is added.
//! Query-axis-one transitions/normalizers are shared across candidate aliases.
//! Their VJPs reduce directly into the original shared shapes, never expanded
//! query-by-state-square adjoints.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;
use crate::circuit_log::LogValue;
use crate::circuit_log::scalar::{LogPair,add_pair};
use crate::circuit_log_fused::circuit_address_type;

fn forward_meta(message: &TensorSpec, _emission: &TensorSpec, _transition: &TensorSpec, _transition_low: &TensorSpec,
    _normalizer_high: &TensorSpec, _normalizer_low: &TensorSpec, _reverse: &bool,
    save_stats: &bool) -> (TensorSpec, TensorSpec) {
    let stats = if *save_stats {
        TensorSpec::new(Shape::new([message.shape[0], message.shape[1], message.shape[2], 3]), DType::F32)
    } else { TensorSpec::new(Shape::new([0]), DType::F32) };
    (message.clone(), stats)
}
fn backward_meta(message: &TensorSpec, _emission: &TensorSpec, transition: &TensorSpec, _transition_low: &TensorSpec,
    normalizer_high: &TensorSpec, _normalizer_low: &TensorSpec, _stats: &TensorSpec, _grad: &TensorSpec, _reverse: &bool,
    input_grad: &bool, transition_grad: &bool, normalizer_grad: &bool) -> (TensorSpec, TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *input_grad {message.clone()} else {empty()},
        if *transition_grad {transition.clone()} else {empty()},
        if *normalizer_grad {normalizer_high.clone()} else {empty()})
}

#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait CircuitMessageOps: Backend {
    #[fusion(meta = forward_meta)]
    fn circuit_message(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>, transition_low: FloatTensor<Self>,
        normalizer_high: FloatTensor<Self>, normalizer_low: FloatTensor<Self>, reverse: bool, save_stats: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn circuit_message_backward(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>, transition_low: FloatTensor<Self>,
        normalizer_high: FloatTensor<Self>, normalizer_low: FloatTensor<Self>, stats: FloatTensor<Self>, grad: FloatTensor<Self>,
        reverse: bool, input_grad: bool, transition_grad: bool, normalizer_grad: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(CubeType)]
struct Statistics { high: f32, low: f32, sum: f32 }

#[cube]
fn read_pair(values: &View<f32>, b: usize, q: usize, state: usize) -> LogPair {
    let index = b * values.stride(0) + q * values.stride(1) + state * values.stride(2);
    LogPair { high: values[index], low: values[index + values.stride(3)] }
}
#[cube]
fn score(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>,
    b: usize, q: usize, input: usize, output: usize, #[comptime] reverse: bool) -> LogPair {
    let pair = add_pair(read_pair(message, b, q, input), read_pair(emission, b, q, input));
    let row = if comptime!(reverse) { output } else { input };
    let column = if comptime!(reverse) { input } else { output };
    let tq = if transition.shape(1) == 1 { 0usize } else { q };
    let nq = if normalizer_high.shape(1) == 1 { 0usize } else { q };
    let t = transition[b * transition.stride(0) + tq * transition.stride(1)
        + row * transition.stride(2) + column * transition.stride(3)];
    let t_low = transition_low[b * transition_low.stride(0) + tq * transition_low.stride(1)
        + row * transition_low.stride(2) + column * transition_low.stride(3)];
    let high = normalizer_high[b * normalizer_high.stride(0) + nq * normalizer_high.stride(1) + row * normalizer_high.stride(2)];
    let low = normalizer_low[b * normalizer_low.stride(0) + nq * normalizer_low.stride(1) + row * normalizer_low.stride(2)];
    add_pair(add_pair(pair, LogPair { high: t, low: t_low }), LogPair { high: -high, low: -low })
}
#[cube]
fn statistics(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>,
    b: usize, q: usize, state: usize, #[comptime] reverse: bool) -> Statistics {
    let mut high = f32::cast_from(f32::NEG_INFINITY);
    let mut low = 0.0f32;
    for input in 0..message.shape(2) {
        let value = score(message, emission, transition, transition_low, normalizer_high, normalizer_low, b, q, input, state, reverse);
        if value.high.is_nan() || value.low.is_nan() || value.high > high || (value.high == high && value.low > low) {
            high = value.high;
            low = value.low;
            if value.low.is_nan() { high = value.low; }
        }
    }
    let mut sum = 0.0f32;
    if high != f32::NEG_INFINITY {
        for input in 0..message.shape(2) {
            let value = score(message, emission, transition, transition_low, normalizer_high, normalizer_low, b, q, input, state, reverse);
            sum += ((value.high - high) + (value.low - low)).exp();
        }
    }
    Statistics { high, low, sum }
}
#[cube(launch, address_type = "dynamic")]
fn forward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, output: &mut View<f32>, saved_stats: &mut View<f32>,
    #[comptime] reverse: bool, #[comptime] save_stats: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let queries = message.shape(1);
    if index >= message.shape(0) * queries * states { terminate!(); }
    let state = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let stats = statistics(message, emission, transition, transition_low, normalizer_high, normalizer_low, b, q, state, reverse);
    let mut high = f32::cast_from(f32::NEG_INFINITY);
    let mut low = 0.0f32;
    if stats.high != f32::NEG_INFINITY {
        let result = add_pair(LogPair { high: stats.high, low: stats.low }, LogPair { high: stats.sum.ln(), low: 0.0f32 });
        high = result.high;
        low = result.low;
    }
    let destination = b * output.stride(0) + q * output.stride(1) + state * output.stride(2);
    let residual = destination + output.stride(3);
    output[destination] = high;
    output[residual] = low;
    if comptime!(save_stats) {
        // These are precisely the coordinates used by the VJP, not a rounded
        // reconstruction from the log-sum output. Reuse both ascending scans.
        let at = b * saved_stats.stride(0) + q * saved_stats.stride(1) + state * saved_stats.stride(2);
        let stride=saved_stats.stride(3);
        let mut inverse = 0.0f32;
        if stats.high != f32::NEG_INFINITY { inverse = 1.0f32 / stats.sum; }
        saved_stats[at] = stats.high;
        saved_stats[at + stride] = stats.low;
        saved_stats[at + 2 * stride] = inverse;
    }
}
#[cube]
fn adjoint(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    b: usize, q: usize, input: usize, state: usize, #[comptime] reverse: bool) -> f32 {
    let index = b * stats.stride(0) + q * stats.stride(1) + state * stats.stride(2);
    let high = stats[index];
    let mut result = 0.0f32;
    if high != f32::NEG_INFINITY {
        let low = stats[index + stats.stride(3)];
        let inverse = stats[index + 2 * stats.stride(3)];
        let value = score(message, emission, transition, transition_low, normalizer_high, normalizer_low, b, q, input, state, reverse);
        // High is a coordinate offset; the low output carries the full scalar
        // adjoint. All supported consumers use both coordinates together.
        let upstream = grad[b * grad.stride(0) + q * grad.stride(1) + state * grad.stride(2) + grad.stride(3)];
        result = ((value.high - high) + (value.low - low)).exp() * inverse * upstream;
    }
    result
}
#[cube(launch, address_type = "dynamic")]
fn backward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    input_gradient: &mut View<f32>, transition_gradient: &mut View<f32>, normalizer_gradient: &mut View<f32>,
    #[comptime] reverse: bool, #[comptime] input_grad: bool, #[comptime] transition_grad: bool,
    #[comptime] normalizer_grad: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let queries = message.shape(1);
    if index >= message.shape(0) * queries * states { terminate!(); }
    let input = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let mut total = 0.0f32;
    let mut normalizer_total = 0.0f32;
    for state in 0..states {
        let value = adjoint(message, emission, transition, transition_low, normalizer_high, normalizer_low, stats, grad, b, q, input, state, reverse);
        if comptime!(input_grad) { total += value; }
        // In the forward direction the input and normalizer VJPs traverse the
        // very same row. Keep the original ascending-state subtraction, rather
        // than negating `total` (which would change signed-zero/rounding behavior).
        if comptime!(normalizer_grad) { normalizer_total -= value; }
        if comptime!(transition_grad) {
            let row = if comptime!(reverse) {state} else {input};
            let column = if comptime!(reverse) {input} else {state};
            let destination = b * transition_gradient.stride(0) + q * transition_gradient.stride(1)
                + row * transition_gradient.stride(2) + column * transition_gradient.stride(3);
            transition_gradient[destination] = value;
        }
    }
    if comptime!(input_grad) {
        let destination = b * input_gradient.stride(0) + q * input_gradient.stride(1) + input * input_gradient.stride(2);
        let residual = destination + input_gradient.stride(3);
        input_gradient[destination] = total;
        input_gradient[residual] = total;
    }
    if comptime!(normalizer_grad) {
        let destination = b * normalizer_gradient.stride(0) + q * normalizer_gradient.stride(1)
            + input * normalizer_gradient.stride(2);
        normalizer_gradient[destination] = normalizer_total;
    }
}
#[cube(launch, address_type = "dynamic")]
fn normalizer_backward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    output: &mut View<f32>, #[comptime] reverse: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let queries = message.shape(1);
    if index >= message.shape(0) * queries * states { terminate!(); }
    let row = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let mut total = 0.0f32;
    for column in 0..states {
        let input = if comptime!(reverse) {column} else {row};
        let state = if comptime!(reverse) {row} else {column};
        total -= adjoint(message, emission, transition, transition_low, normalizer_high, normalizer_low, stats, grad, b, q, input, state, reverse);
    }
    let destination = b * output.stride(0) + q * output.stride(1) + row * output.stride(2);
    output[destination] = total;
}

#[cube(launch, address_type = "dynamic")]
fn shared_transition_backward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    output: &mut View<f32>, #[comptime] reverse: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    if index >= message.shape(0) * states * states { terminate!(); }
    let column = index % states;
    let row = (index / states) % states;
    let b = index / (states * states);
    let input = if comptime!(reverse) { column } else { row };
    let state = if comptime!(reverse) { row } else { column };
    let mut total = 0.0f32;
    for q in 0..message.shape(1) {
        total += adjoint(message, emission, transition, transition_low, normalizer_high, normalizer_low, stats, grad,
            b, q, input, state, reverse);
    }
    let destination = b * output.stride(0) + row * output.stride(2) + column * output.stride(3);
    output[destination] = total;
}

#[cube(launch, address_type = "dynamic")]
fn shared_normalizer_backward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, transition_low: &View<f32>,
    normalizer_high: &View<f32>, normalizer_low: &View<f32>, stats: &View<f32>, grad: &View<f32>,
    output: &mut View<f32>, #[comptime] reverse: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    if index >= message.shape(0) * states { terminate!(); }
    let row = index % states;
    let b = index / states;
    let mut total = 0.0f32;
    for q in 0..message.shape(1) {
        for column in 0..states {
            let input = if comptime!(reverse) { column } else { row };
            let state = if comptime!(reverse) { row } else { column };
            total -= adjoint(message, emission, transition, transition_low, normalizer_high, normalizer_low, stats, grad,
                b, q, input, state, reverse);
        }
    }
    let destination = b * output.stride(0) + row * output.stride(2);
    output[destination] = total;
}

// A reverse message's transition VJP already contains every scalar adjoint in
// the normalizer's row/column orientation. Reuse it when requested rather than
// evaluating the compensated score and exponential for a second time. Keep the
// original ascending-column subtraction, including its signed-zero behavior.
#[cube(launch, address_type = "dynamic")]
fn normalizer_from_transition_kernel(transition_gradient: &View<f32>, output: &mut View<f32>) {
    let index = ABSOLUTE_POS as usize;
    let states = transition_gradient.shape(2);
    let queries = transition_gradient.shape(1);
    if index >= transition_gradient.shape(0) * queries * states { terminate!(); }
    let row = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let source = b * transition_gradient.stride(0) + q * transition_gradient.stride(1)
        + row * transition_gradient.stride(2);
    let mut total = 0.0f32;
    for column in 0..states {
        total -= transition_gradient[source + column * transition_gradient.stride(3)];
    }
    let destination = b * output.stride(0) + q * output.stride(1) + row * output.stride(2);
    output[destination] = total;
}

fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let groups = elements.div_ceil(128);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "circuit message dispatch exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl CircuitMessageOps for CubeBackend {
    fn circuit_message(message: CubeTensor, emission: CubeTensor, transition: CubeTensor, transition_low: CubeTensor,
        normalizer_high: CubeTensor, normalizer_low: CubeTensor, reverse: bool, save_stats: bool) -> (CubeTensor, CubeTensor) {
        let shape = message.shape();
        let output = Self::float_empty(shape.clone(), &message.device, DType::F32.into());
        let stats = Self::float_empty(if save_stats { Shape::new([shape[0], shape[1], shape[2], 3]) }
            else { Shape::new([0]) }, &message.device, DType::F32.into());
        let elements = shape.num_elements() / 2;
        if elements > 0 {
            let client = message.client.clone();
            forward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&message, &emission, &transition, &transition_low, &normalizer_high, &normalizer_low, &output, &stats]),
                message.into_tensor_arg(), emission.into_tensor_arg(), transition.into_tensor_arg(), transition_low.into_tensor_arg(),
                normalizer_high.into_tensor_arg(), normalizer_low.into_tensor_arg(), output.clone().into_tensor_arg(),
                stats.clone().into_tensor_arg(), reverse, save_stats);
        }
        (output, stats)
    }
    fn circuit_message_backward(message: CubeTensor, emission: CubeTensor, transition: CubeTensor, transition_low: CubeTensor,
        normalizer_high: CubeTensor, normalizer_low: CubeTensor, stats: CubeTensor, grad: CubeTensor,
        reverse: bool, input_grad: bool, transition_grad: bool, normalizer_grad: bool) -> (CubeTensor, CubeTensor, CubeTensor) {
        let dx = Self::float_empty(if input_grad {message.shape()} else {Shape::new([0])}, &message.device, DType::F32.into());
        let dt = Self::float_empty(if transition_grad {transition.shape()} else {Shape::new([0])}, &message.device, DType::F32.into());
        let dn = Self::float_empty(if normalizer_grad {normalizer_high.shape()} else {Shape::new([0])}, &message.device, DType::F32.into());
        let elements = message.shape().num_elements() / 2;
        if elements > 0 && (input_grad || transition_grad || normalizer_grad) {
            let client = message.client.clone();
            let shared_transition = transition.shape()[1] == 1 && message.shape()[1] > 1;
            let shared_normalizer = normalizer_high.shape()[1] == 1 && message.shape()[1] > 1;
            let direct_transition = transition_grad && !shared_transition;
            let direct_normalizer = normalizer_grad && !shared_normalizer;
            if input_grad || direct_transition || (direct_normalizer && !reverse) {
                backward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                    circuit_address_type([&message, &emission, &transition, &transition_low, &normalizer_high, &normalizer_low,
                        &stats, &grad, &dx, &dt, &dn]),
                    message.clone().into_tensor_arg(), emission.clone().into_tensor_arg(), transition.clone().into_tensor_arg(), transition_low.clone().into_tensor_arg(),
                    normalizer_high.clone().into_tensor_arg(), normalizer_low.clone().into_tensor_arg(), stats.clone().into_tensor_arg(),
                    grad.clone().into_tensor_arg(), dx.clone().into_tensor_arg(), dt.clone().into_tensor_arg(),
                    dn.clone().into_tensor_arg(), reverse, input_grad, direct_transition, direct_normalizer && !reverse);
            }
            if transition_grad && shared_transition {
                let transition_elements = message.shape()[0] * message.shape()[2] * message.shape()[2];
                shared_transition_backward_kernel::launch(&client, dispatch(&client, transition_elements), CubeDim::new_1d(128),
                    circuit_address_type([&message, &emission, &transition, &transition_low, &normalizer_high, &normalizer_low,
                        &stats, &grad, &dt]),
                    message.clone().into_tensor_arg(), emission.clone().into_tensor_arg(), transition.clone().into_tensor_arg(), transition_low.clone().into_tensor_arg(),
                    normalizer_high.clone().into_tensor_arg(), normalizer_low.clone().into_tensor_arg(), stats.clone().into_tensor_arg(),
                    grad.clone().into_tensor_arg(), dt.clone().into_tensor_arg(), reverse);
            }
            if normalizer_grad && shared_normalizer {
                let normalizer_elements = message.shape()[0] * message.shape()[2];
                if transition_grad && shared_transition {
                    normalizer_from_transition_kernel::launch(&client, dispatch(&client, normalizer_elements), CubeDim::new_1d(128),
                        circuit_address_type([&dt, &dn]), dt.clone().into_tensor_arg(), dn.clone().into_tensor_arg());
                } else {
                    shared_normalizer_backward_kernel::launch(&client, dispatch(&client, normalizer_elements), CubeDim::new_1d(128),
                        circuit_address_type([&message, &emission, &transition, &transition_low, &normalizer_high, &normalizer_low,
                            &stats, &grad, &dn]),
                        message.clone().into_tensor_arg(), emission.clone().into_tensor_arg(), transition.clone().into_tensor_arg(), transition_low.clone().into_tensor_arg(),
                        normalizer_high.clone().into_tensor_arg(), normalizer_low.clone().into_tensor_arg(), stats.clone().into_tensor_arg(),
                        grad.clone().into_tensor_arg(), dn.clone().into_tensor_arg(), reverse);
                }
            }
            // Reverse messages reduce along a different axis. Their requested
            // transition VJP is already materialized; otherwise recompute the
            // adjoints without allocating an unrequested transition gradient.
            if direct_normalizer && reverse {
                if direct_transition {
                    normalizer_from_transition_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                        circuit_address_type([&dt, &dn]),
                        dt.clone().into_tensor_arg(), dn.clone().into_tensor_arg());
                } else {
                    normalizer_backward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                        circuit_address_type([&message, &emission, &transition, &transition_low, &normalizer_high, &normalizer_low,
                            &stats, &grad, &dn]),
                        message.into_tensor_arg(), emission.into_tensor_arg(), transition.into_tensor_arg(), transition_low.into_tensor_arg(),
                        normalizer_high.into_tensor_arg(), normalizer_low.into_tensor_arg(), stats.into_tensor_arg(),
                        grad.into_tensor_arg(), dn.clone().into_tensor_arg(), reverse);
                }
            }
        }
        (dx, dt, dn)
    }
}

#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    message:B::FloatTensorPrimitive, emission:B::FloatTensorPrimitive, transition:B::FloatTensorPrimitive, transition_low:B::FloatTensorPrimitive,
    normalizer_high:B::FloatTensorPrimitive, normalizer_low:B::FloatTensorPrimitive, stats:B::FloatTensorPrimitive, reverse:bool,
}
impl<B: Backend + CircuitMessageOps, C: CheckpointStrategy> CircuitMessageOps for Autodiff<B, C> {
    fn circuit_message(message:FloatTensor<Self>, emission:FloatTensor<Self>, transition:FloatTensor<Self>, transition_low:FloatTensor<Self>,
        normalizer_high:FloatTensor<Self>, normalizer_low:FloatTensor<Self>, reverse:bool, save_stats:bool)
        -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct MessageBackward;
        impl<B:Backend + CircuitMessageOps> Backward<B,6> for MessageBackward {
            type State=BackwardState<B>;
            fn backward(self,ops:Ops<Self::State,6>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let [nm,ne,nt,nt_low,nh,nl]=ops.parents;
                let grad=grads.consume::<B>(&ops.node);
                let BackwardState{message,emission,transition,transition_low,normalizer_high,normalizer_low,stats,reverse}=ops.state;
                let (dx,dt,dn)=B::circuit_message_backward(message,emission,transition,transition_low,normalizer_high,normalizer_low,stats,grad,
                    reverse,nm.is_some()||ne.is_some(),nt.is_some()||nt_low.is_some(),nh.is_some()||nl.is_some());
                for node in [nm,ne].into_iter().flatten() {grads.register::<B>(node.id,dx.clone());}
                for node in [nt,nt_low].into_iter().flatten() {grads.register::<B>(node.id,dt.clone());}
                for node in [nh,nl].into_iter().flatten() {grads.register::<B>(node.id,dn.clone());}
            }
        }
        let nodes=[message.node(),emission.node(),transition.node(),transition_low.node(),normalizer_high.node(),normalizer_low.node()];
        let (message,emission,transition,transition_low,normalizer_high,normalizer_low)=
            (message.into_primitive(),emission.into_primitive(),transition.into_primitive(),transition_low.into_primitive(),normalizer_high.into_primitive(),normalizer_low.into_primitive());
        let prep=MessageBackward.prepare::<C>(nodes).compute_bound().stateful();
        let tracked=matches!(&prep, OpsKind::Tracked(_));
        let (output,stats)=B::circuit_message(message.clone(),emission.clone(),transition.clone(),transition_low.clone(),
            normalizer_high.clone(),normalizer_low.clone(),reverse,save_stats||tracked);
        let output=match prep {
            OpsKind::Tracked(prep)=>prep.finish(BackwardState{message,emission,transition,transition_low,normalizer_high,normalizer_low,
                stats:stats.clone(),reverse},output),
            OpsKind::UnTracked(prep)=>prep.finish(output),
        };
        (output,Self::from_inner(stats))
    }
    fn circuit_message_backward(message:FloatTensor<Self>,emission:FloatTensor<Self>,transition:FloatTensor<Self>,transition_low:FloatTensor<Self>,
        normalizer_high:FloatTensor<Self>,normalizer_low:FloatTensor<Self>,stats:FloatTensor<Self>,grad:FloatTensor<Self>,reverse:bool,
        input_grad:bool,transition_grad:bool,normalizer_grad:bool)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        let (dx,dt,dn)=B::circuit_message_backward(Self::inner(message),Self::inner(emission),Self::inner(transition),Self::inner(transition_low),
            Self::inner(normalizer_high),Self::inner(normalizer_low),Self::inner(stats),Self::inner(grad),reverse,input_grad,transition_grad,normalizer_grad);
        (Self::from_inner(dx),Self::from_inner(dt),Self::from_inner(dn))
    }
}

pub(crate) fn message_step_split(message:LogValue<3>,emission:LogValue<3>,transition:LogValue<4>,
    normalizer:LogValue<4>,reverse:bool)->LogValue<3> {
    let [batch,queries,states]=message.dims();
    assert!(states>0);
    assert_eq!(emission.dims(),[batch,queries,states]);
    let transition_queries=transition.dims()[1];
    let normalizer_queries=normalizer.dims()[1];
    assert!(transition_queries==1||transition_queries==queries);
    assert!(normalizer_queries==1||normalizer_queries==queries);
    assert_eq!(transition.dims(),[batch,transition_queries,states,states]);
    assert_eq!(normalizer.dims(),[batch,normalizer_queries,states,1]);
    for value in [&message.high,&message.low,&emission.high,&emission.low] {assert_eq!(value.dtype(),DType::F32);}
    for value in [&transition.high,&transition.low,&normalizer.high,&normalizer.low] {assert_eq!(value.dtype(),DType::F32);}
    if batch*queries==0 {return message;}
    #[cfg(any(test,feature="cpu-oracle"))]
    if message.high.clone().inner().device()==burn::tensor::Device::ndarray() {
        let combined=message+emission;
        let axis=if reverse {3}else{2};
        let (high,low)=if reverse {
            (combined.high.unsqueeze_dim::<4>(2),combined.low.unsqueeze_dim::<4>(2))
        }else{(combined.high.unsqueeze_dim::<4>(3),combined.low.unsqueeze_dim::<4>(3))};
        let combined=LogValue::new(high.expand([batch,queries,states,states]),low.expand([batch,queries,states,states]));
        return (combined+transition-normalizer).logsumexp(axis).reshape([batch,queries,states]);
    }
    let (output,_stats)=<burn::backend::Dispatch as CircuitMessageOps>::circuit_message(
        message.packed().into_dispatch(),emission.packed().into_dispatch(),transition.high.into_dispatch(),transition.low.into_dispatch(),
        normalizer.high.into_dispatch(),normalizer.low.into_dispatch(),reverse,false);
    LogValue::from_packed(Tensor::from_dispatch(output))
}

/// Scalar interface for direct operator consumers/oracles. Internal circuit
/// chains retain both coordinates with `message_step_split` instead.
#[cfg(test)]
pub(crate) fn message_step(message:Tensor<3>,emission:Tensor<3>,transition:Tensor<4>,reverse:bool)->Tensor<3> {
    let [batch,queries,states]=message.dims();
    let normalizer=LogValue::from_tensor(Tensor::zeros([batch,queries,states,1],&message.device()));
    message_step_split(LogValue::from_tensor(message),LogValue::from_tensor(emission),LogValue::from_tensor(transition),normalizer,reverse).value()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use burn::prelude::Device;
    use burn::tensor::TensorData;

    fn host<const D: usize>(value: &Tensor<D>) -> Vec<f64> {
        value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
    }
    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if e.is_finite() {
                assert!(a.is_finite() && (a - e).abs() <= 8e-5 * (1.0 + e.abs()), "index {index}: {a} != {e}");
                if e == 0.0 { assert_eq!(a, 0.0, "zero support at {index}"); }
            } else { assert_eq!(a, e, "index {index}"); }
        }
    }
    fn view3(values: Vec<f32>, [batch, queries, states]: [usize; 3], layout: usize, device: &Device) -> Tensor<3> {
        match layout {
            1 => {
                let mut storage = vec![f32::NAN; states * (queries + 1) * batch];
                for b in 0..batch { for q in 0..queries { for s in 0..states {
                    storage[(s * (queries + 1) + q) * batch + b] = values[(b * queries + q) * states + s];
                }}}
                Tensor::<3>::from_data(TensorData::new(storage, [states, queries + 1, batch]), device)
                    .swap_dims(0, 2).slice([0..batch, 0..queries])
            }
            2 => Tensor::<3>::from_data(TensorData::new(values[..states].to_vec(), [1, 1, states]), device)
                .expand([batch, queries, states]),
            _ => Tensor::from_data(TensorData::new(values, [batch, queries, states]), device),
        }
    }
    fn view4(values: Vec<f32>, [batch, queries, states, _]: [usize; 4], layout: usize, device: &Device) -> Tensor<4> {
        match layout {
            1 => {
                let mut storage = vec![f32::NAN; states * states * (queries + 1) * batch];
                for b in 0..batch { for q in 0..queries { for i in 0..states { for j in 0..states {
                    storage[((j * states + i) * (queries + 1) + q) * batch + b] = values[((b * queries + q) * states + i) * states + j];
                }}}}
                Tensor::<4>::from_data(TensorData::new(storage, [states, states, queries + 1, batch]), device)
                    .swap_dims(0, 3).swap_dims(1, 2).slice([0..batch, 0..queries])
            }
            2 => Tensor::<4>::from_data(TensorData::new(values[..states * states].to_vec(), [1, 1, states, states]), device)
                .expand([batch, queries, states, states]),
            _ => Tensor::from_data(TensorData::new(values, [batch, queries, states, states]), device),
        }
    }
    // Independent FP64 scalar loops, including every VJP element. No tensor reductions,
    // fused outputs, or GPU-computed normalizers enter the oracle.
    fn reference(message: &[f64], emission: &[f64], transition: &[f64], cotangent: &[f64], states: usize, reverse: bool)
        -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut output = vec![f64::NEG_INFINITY; message.len()];
        let mut dx = vec![0.0; message.len()];
        let mut dt = vec![0.0; transition.len()];
        for row in 0..message.len() / states { for state in 0..states {
            let scores: Vec<_> = (0..states).map(|input| {
                let (i, j) = if reverse { (state, input) } else { (input, state) };
                message[row * states + input] + emission[row * states + input] + transition[(row * states + i) * states + j]
            }).collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if maximum == f64::NEG_INFINITY { continue; }
            let normalizer = maximum + scores.iter().map(|&value| (value - maximum).exp()).sum::<f64>().ln();
            output[row * states + state] = normalizer;
            for (input, &score) in scores.iter().enumerate() {
                let (i, j) = if reverse { (state, input) } else { (input, state) };
                let value = cotangent[row * states + state] * (score - normalizer).exp();
                dt[(row * states + i) * states + j] = value;
                dx[row * states + input] += value;
            }
        }}
        (output, dx, dt)
    }

    // Independent scalar form of the former backward normalization pass.
    // Check the saved coordinates/inverse themselves, not only the final VJP.
    fn reference_statistics(message: &[f64], emission: &[f64], transition: &[f64], states: usize, reverse: bool) -> Vec<f32> {
        fn two_sum(a: f32, b: f32) -> (f32, f32) {
            let high = a + b;
            let low = if high.is_finite() {
                let virtual_b = high - a;
                (a - (high - virtual_b)) + (b - virtual_b)
            } else { 0.0 };
            (high, low)
        }
        fn add(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
            let (high, low) = two_sum(a.0, b.0);
            two_sum(high, low + (a.1 + b.1))
        }
        let mut result = Vec::with_capacity(message.len() * 3);
        for owner in 0..message.len() / states { for state in 0..states {
            let score = |input| {
                let (row, column) = if reverse { (state, input) } else { (input, state) };
                let pair = add((message[owner * states + input] as f32, 0.0), (emission[owner * states + input] as f32, 0.0));
                add(add(pair, (transition[(owner * states + row) * states + column] as f32, 0.0)), (-0.0, -0.0))
            };
            let (mut high, mut low) = (f32::NEG_INFINITY, 0.0);
            for input in 0..states {
                let (h, l) = score(input);
                if h.is_nan() || l.is_nan() || h > high || (h == high && l > low) {
                    high = if l.is_nan() { l } else { h };
                    low = l;
                }
            }
            let mut sum = 0.0;
            if high != f32::NEG_INFINITY {
                for input in 0..states {
                    let (h, l) = score(input);
                    sum += ((h - high) + (l - low)).exp();
                }
            }
            result.extend([high, low, if high == f32::NEG_INFINITY { 0.0 } else { 1.0 / sum }]);
        }}
        result
    }
    /// Scalar FP32 old/new oracle for reverse normalizer reuse. The producer
    /// traverses input-major; the consumer must still subtract column-major.
    /// Include absent support, signed-zero cotangents and nonfinite propagation.
    #[test]
    fn circuit_message_reverse_normalizer_reuse_preserves_fp32_bits_cpu() {
        for states in [1, 3, 32, 64] {
            let rows = 6 * states;
            let scores: Vec<_> = (0..rows * states).map(|index| {
                let row = index / states;
                let high = if row % 7 == 1 { f32::NEG_INFINITY }
                    else if row % 7 == 2 && index % states == 0 { f32::NAN }
                    else { 1.0e8f32 };
                (high, ((index * 17 % 101) as f32 - 50.0) / 13.0)
            }).collect();
            let stats: Vec<_> = scores.chunks_exact(states).map(|values| {
                let (mut high, mut low) = (f32::NEG_INFINITY, 0.0f32);
                for &(h, l) in values {
                    if h.is_nan() || l.is_nan() || h > high || (h == high && l > low) {
                        high = if l.is_nan() { l } else { h };
                        low = l;
                    }
                }
                let mut sum = 0.0f32;
                if high != f32::NEG_INFINITY {
                    for &(h, l) in values { sum += ((h - high) + (l - low)).exp(); }
                }
                (high, low, if high == f32::NEG_INFINITY { 0.0 } else { 1.0 / sum })
            }).collect();
            let upstream = [0.0f32, -0.0, -1.75, 2.25, f32::INFINITY, f32::NAN];
            let adjoint = |row: usize, column: usize| {
                let (high, low, inverse) = stats[row];
                if high == f32::NEG_INFINITY { return 0.0f32; }
                let (h, l) = scores[row * states + column];
                ((h - high) + (l - low)).exp() * inverse * upstream[row % upstream.len()]
            };
            let mut transition = vec![0.0f32; rows * states];
            for owner in 0..6 { for column in 0..states { for state in 0..states {
                let row = owner * states + state;
                transition[row * states + column] = adjoint(row, column);
            }}}
            for row in 0..rows {
                let (mut old, mut reused) = (0.0f32, 0.0f32);
                for column in 0..states {
                    old -= adjoint(row, column);
                    reused -= transition[row * states + column];
                }
                if old.is_nan() { assert!(reused.is_nan(), "states={states}, row={row}"); }
                else { assert_eq!(reused.to_bits(), old.to_bits(), "states={states}, row={row}"); }
            }
        }
    }

    fn fixture(states: usize, queries: usize, layout: usize, reverse: bool, tracked: usize, device: &Device) {
        let shape = [2, queries, states];
        let count = 2 * queries * states;
        let m = (0..count).map(|index| if index % states == 0 && states > 1 { f32::NEG_INFINITY }
            else { ((index * 7 % 29) as f32 - 14.0) / 9.0 }).collect();
        let e = (0..count).map(|index| if index % states == 1 { f32::NEG_INFINITY }
            else { ((index * 11 % 31) as f32 - 15.0) / 13.0 }).collect();
        let t = (0..count * states).map(|index| {
            let row = index / (states * states);
            let i = index / states % states;
            let j = index % states;
            if row == 1 || (states > 1 && (if reverse { i } else { j }) == states - 1) || index % 19 == 7 {
                f32::NEG_INFINITY
            } else { ((index * 17 % 101) as f32 - 50.0) / 7.0 }
        }).collect();
        let mut message = view3(m, shape, layout, device);
        let mut emission = view3(e, shape, layout, device);
        let mut transition = view4(t, [2, queries, states, states], layout, device);
        if tracked & 1 != 0 { message = message.require_grad(); }
        if tracked & 2 != 0 { emission = emission.require_grad(); }
        if tracked & 4 != 0 { transition = transition.require_grad(); }
        let cotangent = view3((0..count).map(|index| ((index * 13 % 23) as f32 - 11.0) / 5.0).collect(), shape, 1, device);
        let (expected, dx, dt) = reference(&host(&message), &host(&emission), &host(&transition), &host(&cotangent), states, reverse);
        let output = message_step(message.clone(), emission.clone(), transition.clone(), reverse);
        close(&host(&output), &expected);
        let gradients = (output.clone().mask_fill(output.clone().equal_elem(f32::NEG_INFINITY), 0.0) * cotangent.clone()).sum().backward();
        for (bit, input) in [(1, &message), (2, &emission)] {
            if tracked & bit != 0 { close(&host(&input.grad(&gradients).expect("tracked vector VJP")), &dx); }
            else { assert!(input.grad(&gradients).is_none()); }
        }
        if tracked & 4 != 0 { close(&host(&transition.grad(&gradients).expect("tracked transition VJP")), &dt); }
        else { assert!(transition.grad(&gradients).is_none()); }
        // Direct VJP additionally exercises a strided upstream gradient, not a materialized
        // multiplication gradient. Unrequested outputs must have zero elements.
        if message.clone().inner().device() != Device::ndarray() {
            let [batch,queries,states]=message.dims();
            let zero=Tensor::<4>::zeros([1,1,1,1],device);
            let norm=zero.clone().expand([batch,queries,states,1]);
            let grad=cotangent.clone().inner().unsqueeze_dim::<4>(3).expand([batch,queries,states,2]);
            let (_, stats) = <burn::backend::Dispatch as CircuitMessageOps>::circuit_message(
                LogValue::from_tensor(message.clone().inner()).packed().into_dispatch(),
                LogValue::from_tensor(emission.clone().inner()).packed().into_dispatch(),
                transition.clone().inner().into_dispatch(),zero.clone().expand(transition.dims()).into_dispatch(),
                norm.clone().into_dispatch(),norm.clone().into_dispatch(),reverse,true);
            let expected_stats = reference_statistics(&host(&message), &host(&emission), &host(&transition), states, reverse);
            let actual_stats = Tensor::<4>::from_dispatch(stats.clone()).to_data().try_to_vec_as::<f32>().unwrap();
            for (index, (actual, expected)) in actual_stats.iter().zip(expected_stats).enumerate() {
                // GPU exp is allowed its existing backend rounding; maxima
                // and residuals are pure compensated FP32 and must match bits.
                if index % 3 == 2 { close(&[f64::from(*actual)], &[f64::from(expected)]); }
                else { assert_eq!(actual.to_bits(), expected.to_bits(), "saved coordinate {index}"); }
            }
            let (plain, unused_stats) = <burn::backend::Dispatch as CircuitMessageOps>::circuit_message(
                LogValue::from_tensor(message.clone().inner()).packed().into_dispatch(),
                LogValue::from_tensor(emission.clone().inner()).packed().into_dispatch(),
                transition.clone().inner().into_dispatch(),zero.clone().expand(transition.dims()).into_dispatch(),
                norm.clone().into_dispatch(),norm.clone().into_dispatch(),reverse,false);
            assert_eq!(unused_stats.shape(), Shape::new([0]));
            close(&host(&LogValue::from_packed(Tensor::from_dispatch(plain)).value()), &expected);
            let mut normalizer_bits = None;
            for (input_grad, transition_grad, normalizer_grad) in [(true, true, false), (true, false, false),
                (false, true, false), (true, true, true), (true, false, true), (false, true, true), (false, false, true),
                (false, false, false)] {
                let (actual_dx, actual_dt, actual_dn) = <burn::backend::Dispatch as CircuitMessageOps>::circuit_message_backward(
                    LogValue::from_tensor(message.clone().inner()).packed().into_dispatch(),
                    LogValue::from_tensor(emission.clone().inner()).packed().into_dispatch(),
                    transition.clone().inner().into_dispatch(),zero.clone().expand(transition.dims()).into_dispatch(),
                    norm.clone().into_dispatch(),norm.clone().into_dispatch(),stats.clone(),grad.clone().into_dispatch(),
                    reverse,input_grad,transition_grad,normalizer_grad);
                if input_grad {
                    let actual=LogValue::from_packed(Tensor::<4>::from_dispatch(actual_dx));
                    close(&host(&actual.high),&dx);close(&host(&actual.low),&dx);
                } else {assert_eq!(actual_dx.shape().num_elements(),0);}
                if transition_grad {close(&host(&Tensor::<4>::from_dispatch(actual_dt)),&dt);}
                else {assert_eq!(actual_dt.shape().num_elements(),0);}
                if normalizer_grad {
                    let dn=(0..count).map(|index| {
                        let mut total=0.0;
                        for column in 0..states {total-=dt[index*states+column];}
                        total
                    }).collect::<Vec<_>>();
                    let actual_dn = Tensor::<4>::from_dispatch(actual_dn);
                    close(&host(&actual_dn),&dn);
                    // A requested transition VJP exercises the reuse kernel;
                    // otherwise this exercises the recomputing kernel. Both
                    // must retain identical FP32 reduction bits on the device.
                    let bits: Vec<_> = actual_dn.to_data().try_to_vec_as::<f32>().unwrap().into_iter()
                        .map(|value| if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() }).collect();
                    if let Some(expected) = &normalizer_bits { assert_eq!(&bits, expected); }
                    else { normalizer_bits = Some(bits); }
                } else {assert_eq!(actual_dn.shape().num_elements(),0);}
            }
        }
        // Keep the forward value live across consuming the VJP's cached state.
        close(&host(&output), &expected);
        let detached = message_step(message.inner(), emission.inner(), transition.inner(), reverse);
        assert!(!detached.is_tracked());
        close(&host(&detached), &expected);
    }
    fn chain_case(device: &Device, reverse: bool) {
        let states = 64;
        let shape = [2, 3, states];
        let elements = 6 * states;
        let initial = view3((0..elements).map(|i| (i % 31) as f32 / -11.0).collect(), shape, 1, device).require_grad();
        let emissions: [Tensor<3>; 4] = std::array::from_fn(|edge| view3(
            (0..elements).map(|i| if i / states == 2 || i % 23 == 7 { f32::NEG_INFINITY }
                else { ((i * 7 + edge * 13) % 41) as f32 / -9.0 }).collect(), shape, edge % 2, device).require_grad());
        let transitions: [Tensor<4>; 4] = std::array::from_fn(|edge| view4(
            (0..elements * states).map(|i| if i % 37 == 11 { f32::NEG_INFINITY }
                else { ((i * 3 + edge * 7) % 71) as f32 / -13.0 }).collect(),
            [2, 3, states, states], (edge + 1) % 2, device).require_grad());
        let mut actual = initial.clone();
        let mut forward = vec![host(&initial)];
        let e: [_; 4] = emissions.each_ref().map(host);
        let t: [_; 4] = transitions.each_ref().map(host);
        for edge in 0..4 {
            actual = message_step(actual, emissions[edge].clone(), transitions[edge].clone(), reverse);
            let (next, _, _) = reference(&forward[edge], &e[edge], &t[edge], &vec![0.0; elements], states, reverse);
            close(&host(&actual), &next);
            forward.push(next);
        }
        let cotangent = view3((0..elements).map(|i| ((i * 7 % 19) as f32 - 9.0) / 3.0).collect(), shape, 1, device);
        let gradients = (actual.clone().mask_fill(actual.equal_elem(f32::NEG_INFINITY), 0.0) * cotangent.clone()).sum().backward();
        let mut upstream = host(&cotangent);
        for edge in (0..4).rev() {
            let (_, dx, dt) = reference(&forward[edge], &e[edge], &t[edge], &upstream, states, reverse);
            close(&host(&emissions[edge].grad(&gradients).unwrap()), &dx);
            close(&host(&transitions[edge].grad(&gradients).unwrap()), &dt);
            upstream = dx;
        }
        close(&host(&initial.grad(&gradients).unwrap()), &upstream);
    }
    fn primitive_cases(device: &Device) {
        for states in [1, 3, 32, 64] { for reverse in [false, true] {
            for layout in [0, 1, 2] { fixture(states, 3, layout, reverse, 7, device); }
        }}
        for reverse in [false, true] { for tracked in [1, 2, 4] { fixture(3, 1, 1, reverse, tracked, device); }}
        for states in [3, 64] { for reverse in [false, true] {
            let empty = message_step(Tensor::zeros([2, 0, states], device), Tensor::zeros([2, 0, states], device),
                Tensor::zeros([2, 0, states, states], device), reverse);
            assert_eq!(empty.dims(), [2, 0, states]);
            assert!(!empty.is_tracked());
        }}
        // One node can be both additive inputs; the two VJP contributions must accumulate.
        let x = view3(vec![0.1, -0.2, 0.7], [1, 1, 3], 0, device).require_grad();
        let t = view4((0..9).map(|i| i as f32 / -7.0).collect(), [1, 1, 3, 3], 0, device);
        let (_, dx, _) = reference(&host(&x), &host(&x), &host(&t), &[1.0; 3], 3, false);
        let gradients = message_step(x.clone(), x.clone(), t, false).sum().backward();
        close(&host(&x.grad(&gradients).unwrap()), &dx.into_iter().map(|v| 2.0 * v).collect::<Vec<_>>());
        for reverse in [false, true] { chain_case(device, reverse); }
    }
    fn nonfinite_cases(device: &Device) {
        for states in [3, 64] { for reverse in [false, true] { for case in 0..5 {
            let mut m = vec![0.0; states];
            let mut e = vec![0.0; states];
            let mut t = vec![0.0; states * states];
            match case {
                0 => m.fill(f32::NAN),
                1 => { m.fill(f32::NEG_INFINITY); m[0] = f32::NAN; }
                2 => { m.fill(f32::NEG_INFINITY); m[0] = f32::INFINITY; }
                3 => t.fill(f32::NAN),
                _ => { m.fill(f32::INFINITY); e.fill(f32::NEG_INFINITY); }
            }
            let m = view3(m, [1, 1, states], 1, device).require_grad();
            let e = view3(e, [1, 1, states], 1, device).require_grad();
            let t = view4(t, [1, 1, states, states], 1, device).require_grad();
            let output = message_step(m.clone(), e.clone(), t.clone(), reverse);
            assert!(host(&output).iter().all(|v| v.is_nan()), "nonfinite case {case}, reverse={reverse}, states={states}");
            let gradients = output.sum().backward();
            assert!(host(&m.grad(&gradients).unwrap()).iter().all(|v| v.is_nan()));
            assert!(host(&e.grad(&gradients).unwrap()).iter().all(|v| v.is_nan()));
            assert!(host(&t.grad(&gradients).unwrap()).iter().all(|v| v.is_nan()));
        }}}
    }
    fn large_common_score_case(device: &Device) {
        for reverse in [false, true] {
            let message = view3(vec![1.0e8, 1.0e8], [1, 1, 2], 1, device).require_grad();
            let emission = view3(vec![0.0; 2], [1, 1, 2], 1, device).require_grad();
            let transition = view4(vec![0.0; 4], [1, 1, 2, 2], 1, device).require_grad();
            let output = message_step(message.clone(), emission.clone(), transition.clone(), reverse);
            let upstream = view3(vec![1.0, 0.0], [1, 1, 2], 1, device);
            let gradients = (output * upstream).sum().backward();
            close(&host(&message.grad(&gradients).unwrap()), &[0.5, 0.5]);
            close(&host(&emission.grad(&gradients).unwrap()), &[0.5, 0.5]);
            close(&host(&transition.grad(&gradients).unwrap()),
                if reverse { &[0.5, 0.5, 0.0, 0.0] } else { &[0.5, 0.0, 0.5, 0.0] });
        }
    }

    #[test]
    fn circuit_message_large_common_score_vjp_cpu() {
        large_common_score_case(&Device::ndarray().autodiff());
    }
    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn circuit_message_large_common_score_vjp_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        large_common_score_case(&dre_core::gpu_device().autodiff());
    }
    fn split_coordinates_case(device: &Device) {
        for states in [3, 64] { for reverse in [false, true] {
            let shape = [2, 3, states];
            let count = 6 * states;
            // All-masked and sparse owners coexist with live outputs; large
            // offsets cancel only after the low coordinates have been included.
            let mh = view3((0..count).map(|i| if i / states == 1 { f32::NEG_INFINITY }
                else { 1.0e8 }).collect(), shape, 1, device).require_grad();
            let ml = view3((0..count).map(|i| (i % 7) as f32 / 11.0).collect(),
                shape, 2, device).require_grad();
            let eh = view3((0..count).map(|i| if i % states == 1 { f32::NEG_INFINITY }
                else { (i % 13) as f32 / -9.0 }).collect(), shape, 1, device).require_grad();
            let el = view3((0..count).map(|i| (i % 11) as f32 / 17.0).collect(),
                shape, 2, device).require_grad();
            let th = view4((0..count * states).map(|i| if i / (states * states) == 4 || i % 19 == 7 {
                f32::NEG_INFINITY
            } else { (i % 23) as f32 / -7.0 }).collect(), [2, 3, states, states], 1, device).require_grad();
            let tl = view4((0..count * states).map(|i| (i % 17) as f32 / 29.0).collect(),
                [2, 3, states, states], 2, device).require_grad();
            let nh = view3(vec![1.0e8; count], shape, 1, device).unsqueeze_dim::<4>(3).require_grad();
            let nl = view3((0..count).map(|i| (i % 5) as f32 / 13.0).collect(),
                shape, 2, device).unsqueeze_dim::<4>(3).require_grad();
            let (hm, lm, he, le, ht, lt, hn, ln) =
                (host(&mh), host(&ml), host(&eh), host(&el), host(&th), host(&tl), host(&nh), host(&nl));
            let message: Vec<_> = hm.iter().zip(&lm).map(|(h,l)| h+l).collect();
            let emission: Vec<_> = he.iter().zip(&le).map(|(h,l)| h+l).collect();
            let transition: Vec<_> = ht.iter().zip(&lt).enumerate().map(|(i,(h,l))| {
                let row = i / states;
                h+l-hn[row]-ln[row]
            }).collect();
            let cotangent = view3((0..count).map(|i| ((i * 7 % 19) as f32 - 9.0) / 5.0).collect(),
                shape, 1, device);
            let (expected, dx, dt) = reference(&message, &emission, &transition, &host(&cotangent), states, reverse);
            let output = message_step_split(LogValue::new(mh.clone(), ml.clone()), LogValue::new(eh.clone(), el.clone()),
                LogValue::new(th.clone(), tl.clone()), LogValue::new(nh.clone(), nl.clone()), reverse).value();
            close(&host(&output), &expected);
            let gradients = (output.clone().mask_fill(output.clone().equal_elem(f32::NEG_INFINITY), 0.0) * cotangent).sum().backward();
            for input in [&mh, &ml, &eh, &el] {
                close(&host(&input.grad(&gradients).expect("split input VJP")), &dx);
            }
            for input in [&th, &tl] {
                close(&host(&input.grad(&gradients).expect("split transition VJP")), &dt);
            }
            let dn: Vec<_> = dt.chunks_exact(states).map(|row| {
                let mut total = 0.0;
                for value in row { total -= value; }
                total
            }).collect();
            for input in [&nh, &nl] {
                close(&host(&input.grad(&gradients).expect("split normalizer VJP")), &dn);
            }
            close(&host(&output), &expected);
        }}
    }

    fn cached_statistics_admission(device: &Device) {
        use burn::backend::fusion::{custom::OperationIr, inspect::FusionInspector};
        let inspector = FusionInspector::install(burn::tensor::StreamId::current());
        assert!(Tensor::<1>::zeros([1], device).inner()
            .try_into_primitive::<burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>().is_ok(),
            "admission must execute the production fused backend");
        primitive_cases(device);
        split_coordinates_case(device);
        large_common_score_case(device);
        nonfinite_cases(device);
        device.sync().unwrap();
        let executed: std::collections::HashSet<_> = inspector.drain().into_iter().flat_map(|report| report.blocks)
            .flat_map(|block| block.operations).filter_map(|operation| match operation {
                OperationIr::Custom(op) => Some(op.id), _ => None,
            }).collect();
        for id in ["circuit_message", "circuit_message_backward"] {
            assert!(executed.contains(id), "admission must execute custom IR {id}");
        }
    }

    #[test]
    fn circuit_message_cached_statistics_full_vjp_fused_cpu() {
        cached_statistics_admission(&Device::cpu().autodiff());
    }

    #[test]
    #[ignore = "GPU window required; DRE_TEST_GPU=1"]
    fn circuit_message_cached_statistics_full_vjp_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        cached_statistics_admission(&dre_core::gpu_device().autodiff());
    }

    #[test]
    fn circuit_message_fp64_forward_full_vjp_strides_support_and_empty_cpu() {
        primitive_cases(&Device::ndarray().autodiff());
    }
    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn circuit_message_fp64_forward_full_vjp_strides_support_and_empty_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        primitive_cases(&dre_core::gpu_device().autodiff());
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn circuit_message_fp64_forward_full_vjp_strides_support_and_empty_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        primitive_cases(&device);
        nonfinite_cases(&device);
    }
    /// Tiny CUDA admission hook used by the existing raw-alias smoke. The
    /// reference is the unchanged unbroadcast operator plus Burn's expand VJP.
    pub(crate) fn broadcast_query_vjp_case(device:&Device) {
        let device=device.clone().autodiff();
        let (owners,queries,states)=(2,3,3);
        for (reverse,track_transition) in [(false,true),(true,true),(true,false)] {
            let run=|broadcast:bool| {
                let root=view3((0..owners*states).map(|i|-(i as f32)/7.0).collect(),
                    [owners,1,states],1,&device).require_grad();
                let message_low=view3((0..owners*queries*states).map(|i|(i%5) as f32/701.0).collect(),
                    [owners,queries,states],1,&device).require_grad();
                let leaf=view3((0..owners*queries*states).map(|i|((i*7%19) as f32-9.0)/11.0).collect(),
                    [owners,queries,states],1,&device).require_grad();
                let leaf_low=view3((0..owners*queries*states).map(|i|-((i%7) as f32)/907.0).collect(),
                    [owners,queries,states],1,&device).require_grad();
                let th=view4((0..owners*states*states).map(|i|((i*11%23) as f32-11.0)/13.0).collect(),
                    [owners,1,states,states],1,&device);
                let tl=view4((0..owners*states*states).map(|i|(i%11) as f32/991.0).collect(),
                    [owners,1,states,states],1,&device);
                let th=if track_transition{th.require_grad()}else{th};
                let tl=if track_transition{tl.require_grad()}else{tl};
                let nh=view3((0..owners*states).map(|i|0.2+i as f32/17.0).collect(),
                    [owners,1,states],1,&device).unsqueeze_dim::<4>(3).require_grad();
                let nl=view3((0..owners*states).map(|i|-((i%3) as f32)/883.0).collect(),
                    [owners,1,states],1,&device).unsqueeze_dim::<4>(3).require_grad();
                let transition=if broadcast{LogValue::new(th.clone(),tl.clone())}else{
                    LogValue::new(th.clone().expand([owners,queries,states,states]),tl.clone().expand([owners,queries,states,states]))
                };
                let normalizer=if broadcast{LogValue::new(nh.clone(),nl.clone())}else{
                    LogValue::new(nh.clone().expand([owners,queries,states,1]),nl.clone().expand([owners,queries,states,1]))
                };
                let output=message_step_split(LogValue::new(root.clone().expand([owners,queries,states]),message_low.clone()),
                    LogValue::new(leaf.clone(),leaf_low.clone()),transition,normalizer,reverse).value();
                let forward=host(&output);
                let cotangent=view3((0..owners*queries*states).map(|i|(1+(i*5%13)) as f32/17.0).collect(),
                    [owners,queries,states],1,&device);
                let gradients=(output*cotangent).sum().backward();
                let root_gradient=root.grad(&gradients).expect("shared root VJP");
                let nh_gradient=nh.grad(&gradients).expect("shared normalizer high VJP");
                let nl_gradient=nl.grad(&gradients).expect("shared normalizer low VJP");
                assert_eq!(root_gradient.dims(),[owners,1,states]);
                assert_eq!(nh_gradient.dims(),[owners,1,states,1]);
                assert_eq!(nl_gradient.dims(),[owners,1,states,1]);
                let mut result=vec![
                    ("root",host(&root_gradient)),
                    ("message residual",host(&message_low.grad(&gradients).expect("message residual VJP"))),
                    ("leaf",host(&leaf.grad(&gradients).expect("leaf VJP"))),
                    ("leaf residual",host(&leaf_low.grad(&gradients).expect("leaf residual VJP"))),
                    ("normalizer high",host(&nh_gradient)),
                    ("normalizer low",host(&nl_gradient)),
                ];
                if track_transition {
                    for (name,value) in [("transition high",th),("transition low",tl)] {
                        let gradient=value.grad(&gradients).expect("shared transition VJP");
                        assert_eq!(gradient.dims(),[owners,1,states,states]);
                        result.push((name,host(&gradient)));
                    }
                }
                (forward,result)
            };
            let (actual,actual_gradients)=run(true);
            let (expected,expected_gradients)=run(false);
            close(&actual,&expected);
            for ((name,actual),(expected_name,expected)) in actual_gradients.iter().zip(expected_gradients.iter()) {
                assert_eq!(name,expected_name);
                assert_eq!(actual.len(),expected.len(),"{name} gradient shape");
                assert!(actual.iter().any(|value|value.abs()>1e-12),"{name} gradient must be exercised");
                for (index,(&a,&e)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert!(a.is_finite()&&(a-e).abs()<=8e-5*(1.0+e.abs()),
                        "broadcast reverse={reverse}, tracked_transition={track_transition}, {name}[{index}]: {a} != {e}");
                }
            }
        }
        println!("gpu_circuit_shared_query_transition_root_leaf_vjp_ok");
    }
}
