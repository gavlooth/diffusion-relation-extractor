use crate::reference::{KEY_DIM, Token, VALUE_DIM, backward, scan};

fn token(seed: usize) -> Token {
    let val = |i: usize| (((seed * 97 + i * 31 + 13) % 101) as f64 - 50.0) / 250.0;
    Token::new(
        (0..KEY_DIM).map(val).collect(),
        (0..KEY_DIM).map(|i| val(i + 1)).collect(),
        (0..VALUE_DIM).map(|i| val(i + 2)).collect(),
        (0..KEY_DIM).map(|i| 0.85 + 0.1 * (val(i + 3) + 0.2)).collect(),
        (0..KEY_DIM).map(|i| 0.4 + val(i + 4) * 0.2).collect(),
        (0..VALUE_DIM).map(|i| 0.4 + val(i + 5) * 0.2).collect(),
    )
}

fn objective(tokens: &[Token], starts: &[i32], ends: &[i32], grad: &[Vec<f64>]) -> f64 {
    let output = scan(tokens, starts, ends).output;
    output.iter().zip(grad).flat_map(|(o, g)| o.iter().zip(g)).map(|(o, g)| o * g).sum()
}

#[test]
fn gdn2_reference_reset_padding_and_gradients() {
    let tokens = vec![token(0), token(1), token(2), token(3), token(4)];
    let starts = [0, 0, 2, 2, 4];
    let ends = [1, 1, 3, 3, 3];
    let result = scan(&tokens, &starts, &ends);
    assert!(result.output[4].iter().all(|&x| x == 0.0));
    assert!(result.states[4].iter().all(|&x| x == 0.0));

    let grad: Vec<Vec<f64>> = (0..tokens.len())
        .map(|t| (0..VALUE_DIM).map(|j| (((t * 13 + j * 7 + 1) % 23) as f64 - 11.0) / 19.0).collect())
        .collect();
    let analytic = backward(&tokens, &starts, &ends, &grad);
    let h = 1e-6;
    let mut minus = tokens.clone();
    let mut plus = tokens.clone();
    let (token_index, feature_index) = (1, 7);
    plus[token_index].q[feature_index] += h;
    minus[token_index].q[feature_index] -= h;
    let numerical = (objective(&plus, &starts, &ends, &grad) - objective(&minus, &starts, &ends, &grad)) / (2.0 * h);
    assert!((analytic[token_index].q[feature_index] - numerical).abs() < 1e-7);

    let separate = scan(&tokens[2..4], &[0, 0], &[1, 1]);
    for t in 0..2 {
        for j in 0..VALUE_DIM {
            assert!((result.output[t + 2][j] - separate.output[t][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn gdn2_scan_gpu_matches_f64_and_gradients() {
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};

    let device = gpu_device().autodiff();
    let (batch, tokens, heads) = (1usize, 4usize, 4usize);
    let data = |length: usize, shift: usize| -> Vec<f32> {
        (0..length).map(|i| (((i * 37 + shift * 19 + 11) % 97) as f32 - 48.0) / 250.0).collect()
    };
    let qd = data(batch * tokens * heads * KEY_DIM, 0);
    let kd = data(batch * tokens * heads * KEY_DIM, 1);
    let vd = data(batch * tokens * heads * VALUE_DIM, 2);
    let ad: Vec<f32> = data(batch * tokens * heads * KEY_DIM, 3).into_iter().map(|x| 0.87 + x * 0.1).collect();
    let ed: Vec<f32> = data(batch * tokens * heads * KEY_DIM, 4).into_iter().map(|x| 0.4 + x * 0.2).collect();
    let wd: Vec<f32> = data(batch * tokens * heads * VALUE_DIM, 5).into_iter().map(|x| 0.4 + x * 0.2).collect();
    let q = Tensor::<4>::from_data(TensorData::new(qd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let k = Tensor::<4>::from_data(TensorData::new(kd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let v = Tensor::<4>::from_data(TensorData::new(vd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
    let alpha = Tensor::<4>::from_data(TensorData::new(ad.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let erase = Tensor::<4>::from_data(TensorData::new(ed.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let write = Tensor::<4>::from_data(TensorData::new(wd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
    let v_readback = v.clone().into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(v_readback, vd, "input transfer changed values");
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], tokens), &device);
    let out = crate::ops::gdn2_scan(q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write.clone(), layout.doc_start.clone(), layout.doc_end.clone(), 2);
    device.sync().unwrap();
    let actual = out.clone().into_data().try_to_vec::<f32>().unwrap();
    let grads = out.clone().sum().backward();
    device.sync().unwrap();

    let starts = vec![0i32, 0, 2, 3];
    let ends = vec![1i32, 1, 2, 2];
    let mut expected = vec![0.0f64; tokens * heads * VALUE_DIM];
    let mut expected_grads = vec![
        vec![0.0f64; tokens * heads * KEY_DIM],
        vec![0.0f64; tokens * heads * KEY_DIM],
        vec![0.0f64; tokens * heads * VALUE_DIM],
        vec![0.0f64; tokens * heads * KEY_DIM],
        vec![0.0f64; tokens * heads * KEY_DIM],
        vec![0.0f64; tokens * heads * VALUE_DIM],
    ];
    let ones = vec![vec![1.0; VALUE_DIM]; tokens];
    for h in 0..heads {
        let mut host_tokens = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let key_offset = (t * heads + h) * KEY_DIM;
            let value_offset = (t * heads + h) * VALUE_DIM;
            host_tokens.push(Token::new(
                qd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                kd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                vd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
                ad[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                ed[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                wd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
            ));
        }
        let reference = scan(&host_tokens, &starts, &ends);
        let reference_grad = backward(&host_tokens, &starts, &ends, &ones);
        for t in 0..tokens {
            for j in 0..VALUE_DIM { expected[(t * heads + h) * VALUE_DIM + j] = reference.output[t][j]; }
            for i in 0..KEY_DIM {
                expected_grads[0][(t * heads + h) * KEY_DIM + i] = reference_grad[t].q[i];
                expected_grads[1][(t * heads + h) * KEY_DIM + i] = reference_grad[t].k[i];
                expected_grads[3][(t * heads + h) * KEY_DIM + i] = reference_grad[t].alpha[i];
                expected_grads[4][(t * heads + h) * KEY_DIM + i] = reference_grad[t].erase[i];
            }
            for j in 0..VALUE_DIM {
                expected_grads[2][(t * heads + h) * VALUE_DIM + j] = reference_grad[t].v[j];
                expected_grads[5][(t * heads + h) * VALUE_DIM + j] = reference_grad[t].write[j];
            }
        }
    }
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() { assert!((*a as f64 - b).abs() < 2e-5, "output[{index}] got {a}, expected {b}"); }
    let grad_q = q.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let grad_k = k.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let grad_v = v.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let grad_alpha = alpha.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let grad_erase = erase.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let grad_write = write.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
    for (actual, expected) in [grad_q, grad_k, grad_v, grad_alpha, grad_erase, grad_write].into_iter().zip(expected_grads) {
        for (a, b) in actual.iter().zip(expected) { assert!((*a as f64 - b).abs() < 4e-4); }
    }
}

#[test]
fn gdn2_m0b_warm_forward_backward_timing() {
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};
    use std::time::Instant;

    let device = gpu_device().autodiff();
    let selected_batch = std::env::var("DRE_M0B_BATCH").ok();
    let batches = match selected_batch.as_deref() {
        Some("1") => vec![1usize],
        Some("4") => vec![4usize],
        Some(_) => panic!("DRE_M0B_BATCH must be 1 or 4"),
        None => vec![1usize, 4],
    };
    for batch in batches {
        let tokens = 2048usize;
        let q = Tensor::<4>::zeros([batch, tokens, 4, KEY_DIM], &device).require_grad();
        let k = Tensor::<4>::zeros([batch, tokens, 4, KEY_DIM], &device).require_grad();
        let v = Tensor::<4>::ones([batch, tokens, 4, VALUE_DIM], &device).require_grad();
        let alpha = Tensor::<4>::full([batch, tokens, 4, KEY_DIM], 0.99, &device).require_grad();
        let erase = Tensor::<4>::full([batch, tokens, 4, KEY_DIM], 0.5, &device).require_grad();
        let write = Tensor::<4>::full([batch, tokens, 4, VALUE_DIM], 0.5, &device).require_grad();
        let layout = BatchLayout::new(
            DocumentLayout::packed(vec![vec![tokens]; batch], tokens),
            &device,
        );
        let measure = || {
            let output = crate::ops::gdn2_scan(
                q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write.clone(),
                layout.doc_start.clone(), layout.doc_end.clone(), 32,
            );
            let grads = output.sum().backward();
            let _ = q.grad(&grads).unwrap();
            device.sync().unwrap();
        };
        for _ in 0..3 { measure(); }
        let mut elapsed = Vec::with_capacity(5);
        for _ in 0..5 {
            let start = Instant::now();
            measure();
            elapsed.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        println!("GDN-2 B={batch}, T={tokens}: forward+backward {elapsed:?} ms");
    }
}

#[test]
fn gdn2_kernel_scaling_timing() {
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};
    use std::time::Instant;

    let device = gpu_device().autodiff();
    for tokens in [8usize, 32, 128] {
        let q = Tensor::<4>::zeros([1, tokens, 4, KEY_DIM], &device).require_grad();
        let k = Tensor::<4>::zeros([1, tokens, 4, KEY_DIM], &device).require_grad();
        let v = Tensor::<4>::ones([1, tokens, 4, VALUE_DIM], &device).require_grad();
        let alpha = Tensor::<4>::full([1, tokens, 4, KEY_DIM], 0.99, &device).require_grad();
        let erase = Tensor::<4>::full([1, tokens, 4, KEY_DIM], 0.5, &device).require_grad();
        let write = Tensor::<4>::full([1, tokens, 4, VALUE_DIM], 0.5, &device).require_grad();
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]], tokens), &device);
        let measure = || {
            let output = crate::ops::gdn2_scan(
                q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write.clone(),
                layout.doc_start.clone(), layout.doc_end.clone(), 32,
            );
            let grads = output.sum().backward();
            let _ = q.grad(&grads).unwrap();
            device.sync().unwrap();
        };
        measure();
        let start = Instant::now();
        measure();
        println!("GDN-2 B=1,T={tokens}: warm forward+backward {:.3} ms", start.elapsed().as_secs_f64() * 1000.0);
    }
}

#[test]
fn gdn2_scan_gpu_long_packed_rows_match_f64() {
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};

    let device = gpu_device().autodiff();
    for tokens in [33usize, 257] {
        let batch = 1usize;
        let heads = 4usize;
        let first = tokens / 2;
        let second = tokens - first - 1;
        let mut starts = vec![0i32; first];
        starts.extend(vec![first as i32; second]);
        starts.push(-1);
        let mut ends = vec![(first - 1) as i32; first];
        ends.extend(vec![(first + second - 1) as i32; second]);
        ends.push(-2);
        let data = |length: usize, shift: usize| -> Vec<f32> {
            (0..length).map(|i| (((i * 37 + shift * 19 + 11) % 97) as f32 - 48.0) / 250.0).collect()
        };
        let qd = data(batch * tokens * heads * KEY_DIM, 0);
        let kd = data(batch * tokens * heads * KEY_DIM, 1);
        let vd = data(batch * tokens * heads * VALUE_DIM, 2);
        let ad = data(batch * tokens * heads * KEY_DIM, 3).into_iter().map(|x| 0.87 + x * 0.1).collect::<Vec<_>>();
        let ed = data(batch * tokens * heads * KEY_DIM, 4).into_iter().map(|x| 0.4 + x * 0.2).collect::<Vec<_>>();
        let wd = data(batch * tokens * heads * VALUE_DIM, 5).into_iter().map(|x| 0.4 + x * 0.2).collect::<Vec<_>>();
        let q = Tensor::<4>::from_data(TensorData::new(qd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
        let k = Tensor::<4>::from_data(TensorData::new(kd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
        let v = Tensor::<4>::from_data(TensorData::new(vd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
        let alpha = Tensor::<4>::from_data(TensorData::new(ad.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
        let erase = Tensor::<4>::from_data(TensorData::new(ed.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
        let write = Tensor::<4>::from_data(TensorData::new(wd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![first, second]], tokens), &device);
        let output = crate::ops::gdn2_scan(
            q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write.clone(),
            layout.doc_start.clone(), layout.doc_end.clone(), 32,
        );
        let actual = output.clone().into_data().try_to_vec::<f32>().unwrap();
        let grads = output.sum().backward();
        let actual_grads = [
            q.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
            k.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
            v.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
            alpha.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
            erase.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
            write.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        ];
        let mut expected = vec![0.0f64; tokens * heads * VALUE_DIM];
        let mut expected_grads = [
            vec![0.0f64; tokens * heads * KEY_DIM],
            vec![0.0f64; tokens * heads * KEY_DIM],
            vec![0.0f64; tokens * heads * VALUE_DIM],
            vec![0.0f64; tokens * heads * KEY_DIM],
            vec![0.0f64; tokens * heads * KEY_DIM],
            vec![0.0f64; tokens * heads * VALUE_DIM],
        ];
        let grad = vec![vec![1.0; VALUE_DIM]; tokens];
        for h in 0..heads {
            let mut host_tokens = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let key_offset = (t * heads + h) * KEY_DIM;
                let value_offset = (t * heads + h) * VALUE_DIM;
                host_tokens.push(Token::new(
                    qd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    kd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    vd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
                    ad[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    ed[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    wd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
                ));
            }
            let forward = scan(&host_tokens, &starts, &ends);
            let backward = backward(&host_tokens, &starts, &ends, &grad);
            for t in 0..tokens {
                for j in 0..VALUE_DIM { expected[(t * heads + h) * VALUE_DIM + j] = forward.output[t][j]; }
                for i in 0..KEY_DIM {
                    let index = (t * heads + h) * KEY_DIM + i;
                    expected_grads[0][index] = backward[t].q[i];
                    expected_grads[1][index] = backward[t].k[i];
                    expected_grads[3][index] = backward[t].alpha[i];
                    expected_grads[4][index] = backward[t].erase[i];
                }
                for j in 0..VALUE_DIM {
                    let index = (t * heads + h) * VALUE_DIM + j;
                    expected_grads[2][index] = backward[t].v[j];
                    expected_grads[5][index] = backward[t].write[j];
                }
            }
        }
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((*a as f64 - b).abs() < 2e-5, "T={tokens}, output[{i}] differs");
        }
        let padding = (tokens - 1) * heads * VALUE_DIM;
        assert!(actual[padding..].iter().all(|&value| value == 0.0));
        for (gradient, (actual, expected)) in actual_grads.iter().zip(expected_grads).enumerate() {
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert!((*a as f64 - b).abs() < 4e-4, "T={tokens}, gradient {gradient}[{i}] differs");
            }
        }
    }
}

#[test]
fn gdn2_scan_partial_chunk_batched_gradients_match_f64() {
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};

    let device = gpu_device().autodiff();
    let (batch, tokens, heads) = (3usize, 45usize, 4usize);
    let data = |length: usize, shift: usize| -> Vec<f32> {
        (0..length)
            .map(|i| (((i * 37 + shift * 19 + 11) % 97) as f32 - 48.0) / 250.0)
            .collect()
    };
    let qd = data(batch * tokens * heads * KEY_DIM, 0);
    let kd = data(batch * tokens * heads * KEY_DIM, 1);
    let vd = data(batch * tokens * heads * VALUE_DIM, 2);
    let ad = data(batch * tokens * heads * KEY_DIM, 3)
        .into_iter()
        .map(|x| 0.87 + x * 0.1)
        .collect::<Vec<_>>();
    let ed = data(batch * tokens * heads * KEY_DIM, 4)
        .into_iter()
        .map(|x| 0.4 + x * 0.2)
        .collect::<Vec<_>>();
    let wd = data(batch * tokens * heads * VALUE_DIM, 5)
        .into_iter()
        .map(|x| 0.4 + x * 0.2)
        .collect::<Vec<_>>();
    let q = Tensor::<4>::from_data(TensorData::new(qd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let k = Tensor::<4>::from_data(TensorData::new(kd.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let v = Tensor::<4>::from_data(TensorData::new(vd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
    let alpha = Tensor::<4>::from_data(TensorData::new(ad.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let erase = Tensor::<4>::from_data(TensorData::new(ed.clone(), [batch, tokens, heads, KEY_DIM]), &device).require_grad();
    let write = Tensor::<4>::from_data(TensorData::new(wd.clone(), [batch, tokens, heads, VALUE_DIM]), &device).require_grad();
    let layout = BatchLayout::new(
        DocumentLayout::packed(vec![vec![17, 27]; batch], tokens),
        &device,
    );
    let output = crate::ops::gdn2_scan(
        q.clone(), k.clone(), v.clone(), alpha.clone(), erase.clone(), write.clone(),
        layout.doc_start.clone(), layout.doc_end.clone(), 32,
    );
    let actual = output.clone().into_data().try_to_vec::<f32>().unwrap();
    let grads = output.sum().backward();
    let actual_grads = [
        q.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        k.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        v.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        alpha.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        erase.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
        write.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(),
    ];
    let mut expected = vec![0.0f64; batch * tokens * heads * VALUE_DIM];
    let mut expected_grads = [
        vec![0.0f64; batch * tokens * heads * KEY_DIM],
        vec![0.0f64; batch * tokens * heads * KEY_DIM],
        vec![0.0f64; batch * tokens * heads * VALUE_DIM],
        vec![0.0f64; batch * tokens * heads * KEY_DIM],
        vec![0.0f64; batch * tokens * heads * KEY_DIM],
        vec![0.0f64; batch * tokens * heads * VALUE_DIM],
    ];
    let mut doc_starts = vec![0i32; 17];
    doc_starts.extend(vec![17i32; 27]);
    doc_starts.push(-1);
    let mut doc_ends = vec![16i32; 17];
    doc_ends.extend(vec![43i32; 27]);
    doc_ends.push(-2);
    let grad = vec![vec![1.0; VALUE_DIM]; tokens];
    for b in 0..batch {
        for h in 0..heads {
            let mut host_tokens = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let key_offset = ((b * tokens + t) * heads + h) * KEY_DIM;
                let value_offset = ((b * tokens + t) * heads + h) * VALUE_DIM;
                host_tokens.push(Token::new(
                    qd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    kd[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    vd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
                    ad[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    ed[key_offset..key_offset + KEY_DIM].iter().map(|&x| x as f64).collect(),
                    wd[value_offset..value_offset + VALUE_DIM].iter().map(|&x| x as f64).collect(),
                ));
            }
            let forward = scan(&host_tokens, &doc_starts, &doc_ends);
            let backward = backward(&host_tokens, &doc_starts, &doc_ends, &grad);
            for t in 0..tokens {
                for j in 0..VALUE_DIM {
                    let index = ((b * tokens + t) * heads + h) * VALUE_DIM + j;
                    expected[index] = forward.output[t][j];
                    expected_grads[2][index] = backward[t].v[j];
                    expected_grads[5][index] = backward[t].write[j];
                }
                for i in 0..KEY_DIM {
                    let index = ((b * tokens + t) * heads + h) * KEY_DIM + i;
                    expected_grads[0][index] = backward[t].q[i];
                    expected_grads[1][index] = backward[t].k[i];
                    expected_grads[3][index] = backward[t].alpha[i];
                    expected_grads[4][index] = backward[t].erase[i];
                }
            }
        }
    }
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((*a as f64 - b).abs() < 2e-5, "output[{i}] differs");
    }
    for (gradient, (actual, expected)) in actual_grads.iter().zip(expected_grads).enumerate() {
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((*a as f64 - b).abs() < 4e-4, "gradient {gradient}[{i}] differs");
        }
    }
}
