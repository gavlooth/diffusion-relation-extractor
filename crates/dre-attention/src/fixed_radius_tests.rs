//! Fixed-policy admission against an independent f64 softmax and analytic adjoint.
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};

use crate::LOCAL_ATTENTION_RADIUS;

const HEADS: usize = 2;
const WIDTH: usize = 64;

fn host(tensor: Tensor<4>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_finite() && (f64::from(actual) - expected).abs() < 3e-5 + 6e-4 * expected.abs(),
            "{label}[{index}]: {actual} != {expected}");
        if expected == 0.0 {
            assert_eq!(actual, 0.0, "{label}[{index}] must be exactly zero");
        }
    }
}

fn check(device: Device, relays: bool, kernel: bool, lengths: &[usize]) {
    assert_eq!(LOCAL_ATTENTION_RADIUS, 24);
    // Nonmultiple-32 physical lengths, packed documents starting at offset 7,
    // a wholly padded row, and an inactive physical relay document.
    for &tokens in lengths {
        for sparse in [false, true] {
            if sparse && tokens != 67 { continue; }
            let host_layout = DocumentLayout::packed(vec![vec![7, tokens - 10], vec![tokens - 6], vec![]], tokens)
                .with_document_padding(4);
            let layout = BatchLayout::new(host_layout, &device);
            let batch = layout.host.batch();
            let documents = layout.host.document_capacity();
            let source_len = batch * HEADS * tokens * WIDTH;
            let relay_len = documents * HEADS * 16 * WIDTH;
            let source_index = |row, head, token, dim| ((row * HEADS + head) * tokens + token) * WIDTH + dim;
            let relay_index = |doc, head, slot, dim| ((doc * HEADS + head) * 16 + slot) * WIDTH + dim;
            let signal = |length: usize, salt: usize| (0..length).map(|index| {
                (((index * 37 + salt * 17) % 113) as f32 - 56.0) / 137.0
            }).collect::<Vec<_>>();
            let base = [signal(source_len, 1), signal(source_len, 2), signal(source_len, 3),
                signal(relay_len, 4), signal(relay_len, 5)];
            let mut upstream = signal(source_len, 6);
            if sparse {
                upstream.fill(0.0);
                for dim in 0..WIDTH { upstream[source_index(0, 0, 32, dim)] = 1.0 + dim as f32 / 64.0; }
            }
            let mut expected = vec![0.0f64; source_len];
            let mut gradients = [vec![0.0f64; source_len], vec![0.0; source_len], vec![0.0; source_len],
                vec![0.0; relay_len], vec![0.0; relay_len]];
            let mut document = 0;
            for (row, lengths) in layout.host.documents_per_row().iter().enumerate() {
                let mut start = 0;
                for &length in lengths {
                    for head in 0..HEADS {
                        for query in start..start + length {
                            let qb = source_index(row, head, query, 0);
                            let keys = (start..start + length)
                                .filter(|&key| query.abs_diff(key) <= LOCAL_ATTENTION_RADIUS)
                                .map(|key| (false, source_index(row, head, key, 0)))
                                .chain((0..if relays { 16 } else { 0 })
                                    .map(|slot| (true, relay_index(document, head, slot, 0))))
                                .collect::<Vec<_>>();
                            let scores = keys.iter().map(|&(relay, kb)| {
                                let k = &base[if relay { 3 } else { 1 }];
                                (0..WIDTH).map(|dim| f64::from(base[0][qb + dim]) * f64::from(k[kb + dim])).sum::<f64>() / 8.0
                            }).collect::<Vec<_>>();
                            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
                            let total = weights.iter().sum::<f64>();
                            for (&(relay, kb), &weight) in keys.iter().zip(&weights) {
                                let v = &base[if relay { 4 } else { 2 }];
                                for dim in 0..WIDTH { expected[qb + dim] += weight / total * f64::from(v[kb + dim]); }
                            }
                            let correction = (0..WIDTH).map(|dim| f64::from(upstream[qb + dim]) * expected[qb + dim]).sum::<f64>();
                            for (&(relay, kb), &weight) in keys.iter().zip(&weights) {
                                let ki = if relay { 3 } else { 1 };
                                let vi = if relay { 4 } else { 2 };
                                let value_grad = (0..WIDTH).map(|dim| f64::from(upstream[qb + dim]) * f64::from(base[vi][kb + dim])).sum::<f64>();
                                let ds = weight / total * (value_grad - correction) / 8.0;
                                for dim in 0..WIDTH {
                                    gradients[0][qb + dim] += ds * f64::from(base[ki][kb + dim]);
                                    gradients[ki][kb + dim] += ds * f64::from(base[0][qb + dim]);
                                    gradients[vi][kb + dim] += weight / total * f64::from(upstream[qb + dim]);
                                }
                            }
                        }
                    }
                    document += 1;
                    start += length;
                }
            }
            for dirty in [false, true] {
                let mut data = base.clone();
                // A foreign/padded tile may contain NaN or infinities: neither its
                // values nor its adjoints may enter the valid document's reduction.
                for (row, lengths) in layout.host.documents_per_row().iter().enumerate() {
                    for head in 0..HEADS {
                        for token in lengths.iter().sum::<usize>()..tokens {
                            for dim in 0..WIDTH {
                                for (field, values) in data[..3].iter_mut().enumerate() {
                                    values[source_index(row, head, token, dim)] = if dirty {
                                        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][field]
                                    } else { 0.0 };
                                }
                            }
                        }
                    }
                }
                for values in &mut data[3..] {
                    values[layout.host.document_count() * HEADS * 16 * WIDTH..].fill(if dirty { f32::NAN } else { 0.0 });
                }
                let inputs = std::array::from_fn::<_, 5, _>(|field| {
                    let shape = if field < 3 { [batch, HEADS, tokens, WIDTH] } else { [documents, HEADS, 16, WIDTH] };
                    Tensor::<4>::from_data(TensorData::new(data[field].clone(), shape), &device).require_grad()
                });
                let [q, k, v, rk, rv] = inputs.clone();
                let actual = match (kernel, relays) {
                    (true, false) => crate::kernel::windowed_attention(q, k, v, &layout),
                    (true, true) => crate::relay_attention_kernel::run_relay_windowed_attention(q.clone(), k, v, q, rk, rv, &layout).0,
                    (false, false) => crate::oracle::oracle_windowed_attention(q, k, v, &layout),
                    (false, true) => crate::oracle::burn_source_oracle(q.clone(), k, v, q, rk, rv, &layout),
                };
                close("output", &host(actual.clone()), &expected);
                let upstream = Tensor::from_data(TensorData::new(upstream.clone(), [batch, HEADS, tokens, WIDTH]), &device);
                let backward = (actual * upstream).sum().backward();
                for (field, input) in inputs.iter().enumerate().take(if relays { 5 } else { 3 }) {
                    let actual = host(input.grad(&backward).expect("input must stay attached"));
                    close(&format!("gradient_{field}, T={tokens}, dirty={dirty}"), &actual, &gradients[field]);
                    if sparse && matches!(field, 1 | 2) {
                        // Query 32 is at a tile boundary and belongs to the
                        // document [7,64). Check both directions at 23,24,25.
                        for distance in [23, 24, 25] {
                            for key in [32 - distance, 32 + distance] {
                                let base = source_index(0, 0, key, 0);
                                let magnitude = actual[base..base + WIDTH].iter().map(|value| value.abs()).sum::<f32>();
                                if distance <= 24 { assert!(magnitude > 1e-8, "d{field} at distance {distance} vanished"); }
                                else { assert_eq!(magnitude, 0.0, "distance 25 must be excluded"); }
                            }
                        }
                        // Adjacent physical documents still cannot share keys.
                        assert!(actual[..7 * WIDTH].iter().all(|&value| value == 0.0));
                    }
                }
                device.sync().unwrap();
            }
        }
    }
}

#[test]
fn fixed_radius_local_cpu_oracle() { check(Device::ndarray().autodiff(), false, false, &[31, 33, 67]); }

#[test]
fn fixed_radius_relay_cpu_oracle() { check(Device::ndarray().autodiff(), true, false, &[31, 33, 67]); }

#[cfg(feature = "cpu-kernel")]
#[test]
fn fixed_radius_local_cpu_kernel() { check(Device::cpu().autodiff(), false, true, &[31, 33, 67]); }

#[cfg(feature = "cpu-kernel")]
#[test]
fn fixed_radius_relay_cpu_kernel() { check(Device::cpu().autodiff(), true, true, &[31, 33, 67]); }

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1 and an exclusive GPU window"]
fn fixed_radius_local_cuda_kernel() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check(dre_core::gpu_device().autodiff(), false, true, &[31, 33, 67]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1 and an exclusive GPU window"]
fn fixed_radius_relay_cuda_kernel() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check(dre_core::gpu_device().autodiff(), true, true, &[31, 33, 67]);
}

#[test]
fn wave4c_packed_attention_values_and_gradients_ndarray() {
    for relays in [false, true] {
        check(Device::ndarray().autodiff(), relays, false, &[13]);
    }
}

#[cfg(feature = "cpu-kernel")]
#[test]
fn wave4c_packed_attention_values_and_gradients_cube_cpu() {
    for relays in [false, true] {
        check(Device::cpu().autodiff(), relays, true, &[13]);
    }
}

#[cfg(feature = "cpu-kernel")]
#[test]
fn wave5c_tiled_local_and_relay_attention_match_ndarray_cpu() {
    let time = 37;
    let docs = DocumentLayout::packed(vec![vec![3, 30], vec![4], vec![]], time).with_document_padding(4);
    let batch = docs.batch();
    let limits = docs.limits_host().1;
    let read = |device: Device, kernel: bool, relays: bool| {
        let device = device.autodiff();
        let layout = BatchLayout::new(docs.clone(), &device);
        let inputs: [Tensor<4>; 6] = std::array::from_fn(|field| {
            let relay = field >= 4;
            let (rows, length) = if relay { (docs.document_capacity(), 16) } else { (batch, time) };
            let storage = (0..rows * length * HEADS * WIDTH).map(|i| {
                let row = i / (length * HEADS * WIDTH);
                let token = i / (HEADS * WIDTH) % length;
                let active = if relay { row < docs.document_count() }
                    else { limits[row * time + token] >= token as i32 };
                if active { (((i * 13 + field * 17) % 61) as f32 - 30.0) / 47.0 } else { f32::NAN }
            }).collect::<Vec<_>>();
            Tensor::<4>::from_data(TensorData::new(storage, [rows, length, HEADS, WIDTH]), &device)
                .swap_dims(1, 2).require_grad()
        });
        let [q, k, v, cross_q, rk, rv] = inputs.clone();
        let output = match (kernel, relays) {
            (true, false) => crate::kernel::windowed_attention(q, k, v, &layout),
            (false, false) => crate::oracle::oracle_windowed_attention(q, k, v, &layout),
            (true, true) => crate::relay_attention_kernel::run_relay_windowed_attention(q, k, v, cross_q, rk, rv, &layout).0,
            (false, true) => crate::oracle::burn_source_oracle(q, k, v, cross_q, rk, rv, &layout),
        };
        let shape = output.dims();
        let upstream = Tensor::<4>::from_data(TensorData::new(
            (0..shape.iter().product::<usize>()).map(|i| (((i * 19) % 73) as f32 - 36.0) / 59.0)
                .collect::<Vec<_>>(), shape,
        ), &device);
        let grads = (output.clone() * upstream).sum().backward();
        let mut results = vec![host(output)];
        let active_inputs = if relays { 6 } else { 3 };
        for tensor in inputs.iter().take(active_inputs) {
            results.push(host(tensor.grad(&grads).expect("attention input gradient")));
        }
        results
    };
    for relays in [false, true] {
        let expected = read(Device::ndarray(), false, relays);
        let actual = read(Device::cpu(), true, relays);
        for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
            let reference = want.iter().copied().map(f64::from).collect::<Vec<_>>();
            close(&format!("tiled attention relay={relays}, result={index}"), got, &reference);
        }
    }
}
