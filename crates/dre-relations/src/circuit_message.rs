//! FP32 log-space transition messages and their exact transpose, without `[B,Q,S,S]`
//! score/probability temporaries. One thread owns an output state (or a reduced-input
//! state in the VJP); every matrix element has one writer, so no atomics are needed.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;

fn forward_meta(message: &TensorSpec, _emission: &TensorSpec, _transition: &TensorSpec, _reverse: &bool) -> TensorSpec {
    message.clone()
}
fn backward_meta(message: &TensorSpec, _emission: &TensorSpec, transition: &TensorSpec,
    _output: &TensorSpec, _grad: &TensorSpec, _reverse: &bool, input_grad: &bool, transition_grad: &bool) -> (TensorSpec, TensorSpec) {
    let empty = || TensorSpec::new(Shape::new([0]), DType::F32);
    (if *input_grad { message.clone() } else { empty() },
        if *transition_grad { transition.clone() } else { empty() })
}

#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait CircuitMessageOps: Backend {
    #[fusion(meta = forward_meta)]
    fn circuit_message(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>, reverse: bool) -> FloatTensor<Self>;
    #[fusion(meta = backward_meta)]
    fn circuit_message_backward(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>,
        output: FloatTensor<Self>, grad: FloatTensor<Self>, reverse: bool, input_grad: bool, transition_grad: bool) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[cube]
fn score(message: &View<f32>, emission: &View<f32>, transition: &View<f32>,
    b: usize, q: usize, input: usize, output: usize, #[comptime] reverse: bool) -> f32 {
    let m = message[b * message.stride(0) + q * message.stride(1) + input * message.stride(2)];
    let e = emission[b * emission.stride(0) + q * emission.stride(1) + input * emission.stride(2)];
    let base = b * transition.stride(0) + q * transition.stride(1);
    if comptime!(reverse) {
        // Preserve the reference association T + (emission + backward).
        transition[base + output * transition.stride(2) + input * transition.stride(3)] + (e + m)
    } else {
        (m + e) + transition[base + input * transition.stride(2) + output * transition.stride(3)]
    }
}

#[cube(launch)]
fn forward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, output: &mut View<f32>,
    #[comptime] reverse: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let queries = message.shape(1);
    if index >= message.shape(0) * queries * states { terminate!(); }
    let state = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let mut maximum = f32::cast_from(f32::NEG_INFINITY);
    for input in 0..states {
        let value = score(message, emission, transition, b, q, input, state, reverse);
        // A NaN must stay nonfinite, even if every other score is -infinity.
        if value.is_nan() || value > maximum { maximum = value; }
    }
    let mut result = f32::cast_from(f32::NEG_INFINITY);
    // An impossible row has no softmax or VJP support; never evaluate -inf - -inf.
    if maximum != f32::NEG_INFINITY {
        let mut total = 0.0f32;
        for input in 0..states {
            total += (score(message, emission, transition, b, q, input, state, reverse) - maximum).exp();
        }
        result = maximum + total.ln();
    }
    let destination = b * output.stride(0) + q * output.stride(1) + state * output.stride(2);
    output[destination] = result;
}

#[cube(launch)]
fn backward_kernel(message: &View<f32>, emission: &View<f32>, transition: &View<f32>, output: &View<f32>,
    grad: &View<f32>, input_gradient: &mut View<f32>, transition_gradient: &mut View<f32>,
    #[comptime] reverse: bool, #[comptime] input_grad: bool, #[comptime] transition_grad: bool) {
    let index = ABSOLUTE_POS as usize;
    let states = message.shape(2);
    let queries = message.shape(1);
    if index >= message.shape(0) * queries * states { terminate!(); }
    let input = index % states;
    let q = (index / states) % queries;
    let b = index / (states * queries);
    let m = message[b * message.stride(0) + q * message.stride(1) + input * message.stride(2)];
    let e = emission[b * emission.stride(0) + q * emission.stride(1) + input * emission.stride(2)];
    let combined = if comptime!(reverse) { e + m } else { m + e };
    let transition_base = b * transition.stride(0) + q * transition.stride(1);
    let mut total = 0.0f32;
    for state in 0..states {
        let normalizer = output[b * output.stride(0) + q * output.stride(1) + state * output.stride(2)];
        let mut value = 0.0f32;
        if normalizer != f32::NEG_INFINITY {
            let term = if comptime!(reverse) {
                transition[transition_base + state * transition.stride(2) + input * transition.stride(3)] + combined
            } else {
                combined + transition[transition_base + input * transition.stride(2) + state * transition.stride(3)]
            };
            value = (term - normalizer).exp() * grad[b * grad.stride(0) + q * grad.stride(1) + state * grad.stride(2)];
        }
        if comptime!(input_grad) { total += value; }
        if comptime!(transition_grad) {
            let base = b * transition_gradient.stride(0) + q * transition_gradient.stride(1);
            let destination = if comptime!(reverse) {
                base + state * transition_gradient.stride(2) + input * transition_gradient.stride(3)
            } else {
                base + input * transition_gradient.stride(2) + state * transition_gradient.stride(3)
            };
            transition_gradient[destination] = value;
        }
    }
    if comptime!(input_grad) {
        let destination = b * input_gradient.stride(0) + q * input_gradient.stride(1) + input * input_gradient.stride(2);
        input_gradient[destination] = total;
    }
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
    fn circuit_message(message: CubeTensor, emission: CubeTensor, transition: CubeTensor, reverse: bool) -> CubeTensor {
        let output = Self::float_empty(message.shape(), &message.device, DType::F32.into());
        let elements = message.shape().num_elements();
        if elements > 0 {
            let client = message.client.clone();
            forward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                message.into_tensor_arg(), emission.into_tensor_arg(), transition.into_tensor_arg(), output.clone().into_tensor_arg(), reverse);
        }
        output
    }
    fn circuit_message_backward(message: CubeTensor, emission: CubeTensor, transition: CubeTensor,
        output: CubeTensor, grad: CubeTensor, reverse: bool, input_grad: bool, transition_grad: bool) -> (CubeTensor, CubeTensor) {
        let dx = Self::float_empty(if input_grad { message.shape() } else { Shape::new([0]) }, &message.device, DType::F32.into());
        let dt = Self::float_empty(if transition_grad { transition.shape() } else { Shape::new([0]) }, &message.device, DType::F32.into());
        let elements = message.shape().num_elements();
        if elements > 0 && (input_grad || transition_grad) {
            let client = message.client.clone();
            backward_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                message.into_tensor_arg(), emission.into_tensor_arg(), transition.into_tensor_arg(),
                output.into_tensor_arg(), grad.into_tensor_arg(), dx.clone().into_tensor_arg(), dt.clone().into_tensor_arg(),
                reverse, input_grad, transition_grad);
        }
        (dx, dt)
    }
}

#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    message: B::FloatTensorPrimitive,
    emission: B::FloatTensorPrimitive,
    transition: B::FloatTensorPrimitive,
    output: B::FloatTensorPrimitive,
    reverse: bool,
}
impl<B: Backend + CircuitMessageOps, C: CheckpointStrategy> CircuitMessageOps for Autodiff<B, C> {
    fn circuit_message(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>, reverse: bool) -> FloatTensor<Self> {
        #[derive(Debug)] struct MessageBackward;
        impl<B: Backend + CircuitMessageOps> Backward<B, 3> for MessageBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nm, ne, nt] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { message, emission, transition, output, reverse } = ops.state;
                let (dx, dt) = B::circuit_message_backward(message, emission, transition, output, grad,
                    reverse, nm.is_some() || ne.is_some(), nt.is_some());
                match (nm, ne) {
                    (Some(m), Some(e)) => { grads.register::<B>(m.id, dx.clone()); grads.register::<B>(e.id, dx); }
                    (Some(n), None) | (None, Some(n)) => grads.register::<B>(n.id, dx),
                    (None, None) => {},
                }
                if let Some(n) = nt { grads.register::<B>(n.id, dt); }
            }
        }
        let nodes = [message.node(), emission.node(), transition.node()];
        let (message, emission, transition) = (message.into_primitive(), emission.into_primitive(), transition.into_primitive());
        let output = B::circuit_message(message.clone(), emission.clone(), transition.clone(), reverse);
        match MessageBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(BackwardState { message, emission, transition, output: output.clone(), reverse }, output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn circuit_message_backward(message: FloatTensor<Self>, emission: FloatTensor<Self>, transition: FloatTensor<Self>,
        output: FloatTensor<Self>, grad: FloatTensor<Self>, reverse: bool, input_grad: bool, transition_grad: bool) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dt) = B::circuit_message_backward(Self::inner(message), Self::inner(emission), Self::inner(transition),
            Self::inner(output), Self::inner(grad), reverse, input_grad, transition_grad);
        (Self::from_inner(dx), Self::from_inner(dt))
    }
}

/// Forward: `out[j] = logsumexp_i((message[i] + emission[i]) + T[i,j])`.
/// Reverse: `out[i] = logsumexp_j(T[i,j] + (emission[j] + message[j]))`.
/// Inputs retain their own strides, including broadcast, sliced and transposed views.
pub(crate) fn message_step(message: Tensor<3>, emission: Tensor<3>, transition: Tensor<4>, reverse: bool) -> Tensor<3> {
    let [batch, queries, states] = message.dims();
    assert!(states > 0);
    assert_eq!(emission.dims(), [batch, queries, states]);
    assert_eq!(transition.dims(), [batch, queries, states, states]);
    for value in [&message, &emission] { assert_eq!(value.dtype(), DType::F32, "circuit messages require FP32"); }
    assert_eq!(transition.dtype(), DType::F32, "circuit transitions require FP32");
    // Keep the existing independent tensor-math path only for the non-GPU oracle backend.
    #[cfg(any(test, feature = "cpu-oracle"))]
    if message.clone().inner().device() == burn::tensor::Device::ndarray() {
        if batch * queries == 0 { return message; }
        let (scores, axis) = if reverse {
            (transition + (emission + message).unsqueeze_dim::<4>(2).expand([batch, queries, states, states]), 3)
        } else {
            ((message + emission).unsqueeze_dim::<4>(3).expand([batch, queries, states, states]) + transition, 2)
        };
        return crate::joint_circuit::logsumexp(scores, axis).reshape([batch, queries, states]);
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as CircuitMessageOps>::circuit_message(
        message.into_dispatch(), emission.into_dispatch(), transition.into_dispatch(), reverse))
}

#[cfg(test)]
mod tests {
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
            for (input_grad, transition_grad) in [(true, true), (true, false), (false, true)] {
                let (actual_dx, actual_dt) = <burn::backend::Dispatch as CircuitMessageOps>::circuit_message_backward(
                    message.clone().inner().into_dispatch(), emission.clone().inner().into_dispatch(),
                    transition.clone().inner().into_dispatch(), output.clone().inner().into_dispatch(),
                    cotangent.clone().inner().into_dispatch(), reverse, input_grad, transition_grad);
                if input_grad { close(&host(&Tensor::<3>::from_dispatch(actual_dx)), &dx); }
                else { assert_eq!(actual_dx.shape().num_elements(), 0); }
                if transition_grad { close(&host(&Tensor::<4>::from_dispatch(actual_dt)), &dt); }
                else { assert_eq!(actual_dt.shape().num_elements(), 0); }
            }
        }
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
    #[cfg(feature = "cuda")]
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
    #[test]
    fn circuit_message_fp64_forward_full_vjp_strides_support_and_empty_cpu() {
        primitive_cases(&Device::ndarray().autodiff());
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
}
