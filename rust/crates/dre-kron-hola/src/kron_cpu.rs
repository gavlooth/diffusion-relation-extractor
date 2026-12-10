//! Actual FP32 NdArray backend extension, with the same bounded replay tape as GPU.
//! This is not the independent f64 reference and is never a GPU fallback.
use burn::backend::{NdArray, TensorMetadata, ndarray::NdArrayTensor, ops::FloatTensorOps};
use burn::tensor::TensorData;
use crate::kron_ops::KronOps;

const K: usize = 32;
const V: usize = 64;

macro_rules! view {
    ($tensor:ident) => {
        match &$tensor {
            NdArrayTensor::F32(storage) => storage.view(),
            _ => panic!("Kron NdArray scan requires f32"),
        }
    };
}

fn tensor(values: Vec<f32>, shape: impl Into<burn::prelude::Shape>) -> NdArrayTensor {
    NdArray::float_from_data(TensorData::new(values, shape), &Default::default())
}

impl KronOps for NdArray {
    fn kron_scan(
        q: NdArrayTensor, k: NdArrayTensor, v: NdArrayTensor, alpha: NdArrayTensor,
        erase: NdArrayTensor, write: NdArrayTensor, valid: NdArrayTensor,
        reset: NdArrayTensor, tile: usize,
    ) -> (NdArrayTensor, NdArrayTensor, NdArrayTensor) {
        let [batch, time, heads, _] = q.shape().dims::<4>();
        let (q, k, v, alpha) = (view!(q), view!(k), view!(v), view!(alpha));
        let (erase, write, valid, reset) = (view!(erase), view!(write), view!(valid), view!(reset));
        let chunks = time.div_ceil(tile);
        let output_len = batch * time * heads * V;
        let mut packed = vec![0.0; batch * time * heads * (V + 1)];
        let mut checkpoint = vec![0.0; batch * heads * chunks * K * V];
        let mut auxiliary = vec![0.0; batch * time * heads * 4];
        let mut state = vec![0.0f32; K * V];
        for b in 0..batch {
            for h in 0..heads {
                state.fill(0.0);
                for t in 0..time {
                    if t % tile == 0 {
                        let first = ((b * heads + h) * chunks + t / tile) * K * V;
                        checkpoint[first..first + K * V].copy_from_slice(&state);
                    }
                    if valid[[b, t]] == 0.0 {
                        continue;
                    }
                    let restarting = reset[[b, t]] != 0.0;
                    let token = (b * time + t) * heads + h;
                    let mut bilinear = 0.0f32;
                    let mut key_square = 0.0f32;
                    let mut value_square = 0.0f32;
                    for i in 0..K {
                        let key = k[[b, t, h, i]];
                        key_square += key * key;
                        for j in 0..V {
                            let at = i * V + j;
                            state[at] = if restarting { 0.0 } else { alpha[[b, t, h, i]] * state[at] };
                            bilinear += key * state[at] * v[[b, t, h, j]];
                        }
                    }
                    for j in 0..V {
                        let value = v[[b, t, h, j]];
                        value_square += value * value;
                    }
                    let correction = write[[b, t, h, 0]] - erase[[b, t, h, 0]] * bilinear;
                    let key_norm = key_square.sqrt();
                    let value_norm = value_square.sqrt();
                    for j in 0..V {
                        let mut output = 0.0f32;
                        for i in 0..K {
                            let at = i * V + j;
                            state[at] += correction * k[[b, t, h, i]] * v[[b, t, h, j]];
                            output += q[[b, t, h, i]] * state[at];
                        }
                        packed[token * V + j] = output / (K as f32).sqrt();
                    }
                    packed[output_len + token] = correction.abs() * key_norm * value_norm;
                    auxiliary[token * 4..token * 4 + 4]
                        .copy_from_slice(&[correction, bilinear, key_norm, value_norm]);
                }
            }
        }
        let packed_len = packed.len();
        let checkpoint_len = checkpoint.len();
        let auxiliary_len = auxiliary.len();
        (tensor(packed, [packed_len]), tensor(checkpoint, [checkpoint_len]), tensor(auxiliary, [auxiliary_len]))
    }

    fn kron_backward(
        q: NdArrayTensor, k: NdArrayTensor, v: NdArrayTensor, alpha: NdArrayTensor,
        erase: NdArrayTensor, upstream: NdArrayTensor, checkpoint: NdArrayTensor,
        auxiliary: NdArrayTensor, valid: NdArrayTensor, reset: NdArrayTensor, tile: usize,
    ) -> (NdArrayTensor, NdArrayTensor, NdArrayTensor, NdArrayTensor, NdArrayTensor, NdArrayTensor) {
        let q_shape = q.shape();
        let k_shape = k.shape();
        let v_shape = v.shape();
        let alpha_shape = alpha.shape();
        let erase_shape = erase.shape();
        let [batch, time, heads, _] = q_shape.dims::<4>();
        let (q, k, v, alpha) = (view!(q), view!(k), view!(v), view!(alpha));
        let (erase, upstream) = (view!(erase), view!(upstream));
        let (checkpoint, auxiliary) = (view!(checkpoint), view!(auxiliary));
        let (valid, reset) = (view!(valid), view!(reset));
        let chunks = time.div_ceil(tile);
        let output_len = batch * time * heads * V;
        let mut dq = vec![0.0f32; q_shape.num_elements()];
        let mut dk = vec![0.0f32; k_shape.num_elements()];
        let mut dv = vec![0.0f32; v_shape.num_elements()];
        let mut da = vec![0.0f32; alpha_shape.num_elements()];
        let mut de = vec![0.0f32; erase_shape.num_elements()];
        let mut dw = vec![0.0f32; erase_shape.num_elements()];
        let mut state = vec![0.0f32; K * V];
        let mut adjoint = vec![0.0f32; K * V];
        let mut replay = vec![0.0f32; tile * K * V];
        for b in 0..batch {
            for h in 0..heads {
                adjoint.fill(0.0);
                for c in (0..chunks).rev() {
                    let first = ((b * heads + h) * chunks + c) * K * V;
                    for ij in 0..K * V {
                        state[ij] = checkpoint[[first + ij]];
                    }
                    let count = tile.min(time - c * tile);
                    for r in 0..count {
                        let t = c * tile + r;
                        replay[r * K * V..(r + 1) * K * V].copy_from_slice(&state);
                        if valid[[b, t]] == 0.0 { continue; }
                        let token = (b * time + t) * heads + h;
                        let correction = auxiliary[[token * 4]];
                        let restarting = reset[[b, t]] != 0.0;
                        for i in 0..K {
                            for j in 0..V {
                                let at = i * V + j;
                                let bar = if restarting { 0.0 } else { alpha[[b, t, h, i]] * state[at] };
                                state[at] = bar + correction * k[[b, t, h, i]] * v[[b, t, h, j]];
                            }
                        }
                    }
                    for r in (0..count).rev() {
                        let t = c * tile + r;
                        if valid[[b, t]] == 0.0 { continue; }
                        let token = (b * time + t) * heads + h;
                        let restarting = reset[[b, t]] != 0.0;
                        let correction = auxiliary[[token * 4]];
                        let bilinear = auxiliary[[token * 4 + 1]];
                        let key_norm = auxiliary[[token * 4 + 2]];
                        let value_norm = auxiliary[[token * 4 + 3]];
                        let score_grad = upstream[[output_len + token]];
                        let beta = erase[[b, t, h, 0]];
                        let mut dr = 0.0f32;
                        for i in 0..K {
                            for j in 0..V {
                                let at = i * V + j;
                                let dy = upstream[[token * V + j]] / (K as f32).sqrt();
                                adjoint[at] += q[[b, t, h, i]] * dy;
                                dr += adjoint[at] * k[[b, t, h, i]] * v[[b, t, h, j]];
                            }
                        }
                        let sign = if correction > 0.0 { 1.0 } else if correction < 0.0 { -1.0 } else { 0.0 };
                        dr += score_grad * sign * key_norm * value_norm;
                        let key_scale = if key_norm > 0.0 { score_grad * correction.abs() * value_norm / key_norm } else { 0.0 };
                        let value_scale = if value_norm > 0.0 { score_grad * correction.abs() * key_norm / value_norm } else { 0.0 };
                        for i in 0..K {
                            let key = k[[b, t, h, i]];
                            let decay = alpha[[b, t, h, i]];
                            dk[token * K + i] = key_scale * key;
                            for j in 0..V {
                                let at = i * V + j;
                                let value = v[[b, t, h, j]];
                                let previous = replay[r * K * V + at];
                                let bar = if restarting { 0.0 } else { decay * previous };
                                let current = bar + correction * key * value;
                                let dy = upstream[[token * V + j]] / (K as f32).sqrt();
                                dq[token * K + i] += current * dy;
                                dk[token * K + i] += correction * adjoint[at] * value - beta * dr * bar * value;
                                dv[token * V + j] += correction * adjoint[at] * key - beta * dr * bar * key;
                                let dbar = adjoint[at] - beta * dr * key * value;
                                if restarting {
                                    adjoint[at] = 0.0;
                                } else {
                                    da[token * K + i] += dbar * previous;
                                    adjoint[at] = decay * dbar;
                                }
                            }
                        }
                        for j in 0..V {
                            dv[token * V + j] += value_scale * v[[b, t, h, j]];
                        }
                        de[token] = -dr * bilinear;
                        dw[token] = dr;
                    }
                }
            }
        }
        (
            tensor(dq, q_shape), tensor(dk, k_shape), tensor(dv, v_shape),
            tensor(da, alpha_shape), tensor(de, erase_shape.clone()), tensor(dw, erase_shape),
        )
    }
}
