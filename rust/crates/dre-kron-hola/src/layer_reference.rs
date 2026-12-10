//! Independent scalar f64 whole-layer oracle.
//!
//! KronLSTM arXiv:2610.26834 Eq. (10), key-major state; HOLA
//! arXiv:2607.02303 exact original-KV reads. Only parameter extraction touches
//! Burn. Projection, convolution, floors, scan, selection and RMS are plain loops.

use burn::{nn::Linear, prelude::*};
use crate::layer::{BidirKronHola, BidirKronHolaConfig, Direction};

pub(crate) fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

#[derive(Clone)]
pub(crate) struct Affine {
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    input: usize,
    output: usize,
}
impl Affine {
    fn capture(layer: &Linear) -> Self {
        let [input, output] = layer.weight.dims();
        Self { weight: host(layer.weight.val()),
            bias: layer.bias.as_ref().map_or_else(|| vec![0.0; output], |b| host(b.val())), input, output }
    }
    fn apply(&self, input: &[f64]) -> Vec<f64> {
        (0..self.output).map(|column| self.bias[column]
            + (0..self.input).map(|row| input[row] * self.weight[row * self.output + column]).sum::<f64>()).collect()
    }
}

#[derive(Clone)]
pub(crate) struct DirectionWeights {
    pub q: Affine, pub k: Affine, pub v: Affine, pub decay: Affine,
    pub erase: Affine, pub write: Affine, pub output_gate: Affine,
    pub q_conv: Vec<f64>, pub k_conv: Vec<f64>, pub v_conv: Vec<f64>,
    pub decay_scale: Vec<f64>, pub decay_bias: Vec<f64>, pub norm: Vec<f64>,
    pub cache_q: Vec<f64>, pub cache_k: Vec<f64>, pub cache_gate: Vec<f64>, pub sink: Vec<f64>,
}
impl DirectionWeights {
    fn capture(layer: &Direction) -> Self {
        Self { q: Affine::capture(&layer.q), k: Affine::capture(&layer.k), v: Affine::capture(&layer.v),
            decay: Affine::capture(&layer.decay), erase: Affine::capture(&layer.erase),
            write: Affine::capture(&layer.write), output_gate: Affine::capture(&layer.output_gate),
            q_conv: host(layer.q_conv.val()), k_conv: host(layer.k_conv.val()), v_conv: host(layer.v_conv.val()),
            decay_scale: host(layer.decay_scale.val()), decay_bias: host(layer.decay_bias.val()), norm: host(layer.norm.gamma.val()),
            cache_q: host(layer.cache.q_norm.gamma.val()), cache_k: host(layer.cache.k_norm.gamma.val()),
            cache_gate: host(layer.cache.gate.val()), sink: host(layer.cache.sink.val()) }
    }
}
#[derive(Clone)]
pub(crate) struct Weights {
    pub forward: DirectionWeights,
    pub reverse: DirectionWeights,
    pub output: Affine,
}
impl Weights {
    pub fn capture(layer: &BidirKronHola) -> Self {
        Self { forward: DirectionWeights::capture(&layer.forward), reverse: DirectionWeights::capture(&layer.reverse),
            output: Affine::capture(&layer.output) }
    }
}

fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f64) -> f64 { x * sigmoid(x) }
fn softplus(x: f64) -> f64 { x.max(0.0) + (-x.abs()).exp().ln_1p() }
fn floor(x: &[f64]) -> Vec<f64> {
    let denominator = x.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    x.iter().map(|x| x / denominator).collect()
}
fn rms(x: &[f64], gamma: &[f64], epsilon: f64) -> Vec<f64> {
    let denominator = (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64 + epsilon).sqrt();
    x.iter().zip(gamma).map(|(x, g)| x * g / denominator).collect()
}
fn convolve(input: &[Vec<f64>], weight: &[f64], kernel: usize) -> Vec<Vec<f64>> {
    let channels = input[0].len();
    (0..input.len()).map(|position| (0..channels).map(|channel| {
        silu((0..kernel.min(position + 1)).map(|lag|
            input[position - lag][channel] * weight[lag * channels + channel]).sum())
    }).collect()).collect()
}

/// One document in directional order; each head selects its own top-surprise cache.
fn document(input: &[Vec<f64>], weights: &DirectionWeights, config: &BidirKronHolaConfig) -> Vec<Vec<f64>> {
    let (heads, keys, values) = (config.heads, config.key_dim, config.value_dim);
    let length = input.len();
    let project = |affine: &Affine| input.iter().map(|x| affine.apply(x)).collect::<Vec<_>>();
    let raw_q = convolve(&project(&weights.q), &weights.q_conv, config.conv_width);
    let raw_k = convolve(&project(&weights.k), &weights.k_conv, config.conv_width);
    let raw_v = convolve(&project(&weights.v), &weights.v_conv, config.conv_width);
    let mut result = vec![vec![0.0; heads * values]; length];
    for head in 0..heads {
        let key_range = head * keys..(head + 1) * keys;
        let value_range = head * values..(head + 1) * values;
        let mut state = vec![0.0; keys * values];
        let mut scores = vec![0.0; length];
        let mut recurrent = vec![vec![0.0; values]; length];
        let mut cache_q = Vec::with_capacity(length);
        let mut cache_k = Vec::with_capacity(length);
        for position in 0..length {
            let q = floor(&raw_q[position][key_range.clone()]);
            let k = floor(&raw_k[position][key_range.clone()]);
            let v = floor(&raw_v[position][value_range.clone()]);
            cache_q.push(rms(&raw_q[position][key_range.clone()], &weights.cache_q, config.norm_epsilon));
            cache_k.push(rms(&raw_k[position][key_range.clone()], &weights.cache_k, config.norm_epsilon));
            let decay = weights.decay.apply(&input[position]);
            let erase = sigmoid(weights.erase.apply(&input[position])[head]);
            let write = sigmoid(weights.write.apply(&input[position])[head]);
            for i in 0..keys {
                let alpha = (-weights.decay_scale[head].exp() * softplus(decay[head * keys + i]
                    + weights.decay_bias[head * keys + i])).exp();
                for j in 0..values { state[i * values + j] *= alpha; }
            }
            let mut bilinear = 0.0;
            for i in 0..keys { for j in 0..values { bilinear += k[i] * state[i * values + j] * v[j]; } }
            let correction = write - erase * bilinear;
            scores[position] = (k.iter().map(|x| x*x).sum::<f64>()
                * v.iter().map(|x| (correction*x).powi(2)).sum::<f64>()).sqrt();
            for i in 0..keys { for j in 0..values {
                state[i * values + j] += k[i] * correction * v[j];
                recurrent[position][j] += q[i] * state[i * values + j] / (keys as f64).sqrt();
            } }
        }
        let mut cache = Vec::<usize>::new();
        for first in (0..length).step_by(config.local_span) {
            let end = (first + config.local_span).min(length);
            for position in first..end {
                let visible: Vec<_> = cache.iter().copied().chain(first..=position).collect();
                let mut logits: Vec<_> = visible.iter().map(|&source| (0..keys).map(|channel|
                    cache_q[position][channel] * cache_k[source][channel]).sum::<f64>() / (keys as f64).sqrt()).collect();
                logits.push(weights.sink[head]);
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let denominator = logits.iter().map(|x| (x - max).exp()).sum::<f64>();
                let mut mixed = recurrent[position].clone();
                for (&source, logit) in visible.iter().zip(logits.iter()) {
                    let probability = (logit - max).exp() / denominator;
                    for channel in 0..values { mixed[channel] += sigmoid(weights.cache_gate[head])
                        * probability * raw_v[source][head * values + channel]; }
                }
                let gate = weights.output_gate.apply(&input[position]);
                for channel in 0..values { mixed[channel] *= sigmoid(gate[head * values + channel]); }
                result[position][value_range.clone()].copy_from_slice(&rms(&mixed, &weights.norm, config.norm_epsilon));
            }
            cache.extend(first..end);
            cache.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]).then_with(|| left.cmp(&right)));
            cache.truncate(config.cache_capacity);
        }
    }
    result
}

pub(crate) fn forward(input: &[f64], documents: &[Vec<usize>], tokens: usize,
    weights: &Weights, config: &BidirKronHolaConfig) -> Vec<f64> {
    let width = config.d_model;
    let mut result = vec![0.0; documents.len() * tokens * width];
    for (row, documents) in documents.iter().enumerate() {
        let mut start = 0;
        for &length in documents {
            let input: Vec<Vec<f64>> = (start..start + length).map(|position|
                input[(row*tokens + position)*width..(row*tokens + position + 1)*width].to_vec()).collect();
            let forward = document(&input, &weights.forward, config);
            let reversed: Vec<_> = input.into_iter().rev().collect();
            let reverse = document(&reversed, &weights.reverse, config);
            for position in 0..length {
                let joined: Vec<_> = forward[position].iter().chain(&reverse[length-position-1]).copied().collect();
                let output = weights.output.apply(&joined);
                let offset = (row*tokens + start+position)*width;
                result[offset..offset+width].copy_from_slice(&output);
            }
            start += length;
        }
    }
    result
}
