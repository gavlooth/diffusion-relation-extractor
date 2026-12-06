use burn::prelude::*;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};

use super::LocalGlobalRelayAttentionConfig;

use crate::oracle::burn_source_oracle;

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_attention_extreme_negative_single_effective_key_is_exact() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[1], 2), &device);
    let q = Tensor::<4>::full([1, 1, 2, 64], 1e16, &device).require_grad();
    let k = Tensor::<4>::full([1, 1, 2, 64], -1e16, &device).require_grad();
    let values: Vec<f32> = (0..128).map(|i| if i < 64 { i as f32 - 32.0 } else { 17.0 }).collect();
    let v = Tensor::<4>::from_data(TensorData::new(values.clone(), [1, 1, 2, 64]), &device).require_grad();
    // Source score -8e32, relay scores -1.6e33: all are below the old sentinel,
    // and every relay's relative weight underflows to zero, leaving exactly V_source.
    let rk = Tensor::<4>::full([1, 1, 16, 64], -2e16, &device).require_grad();
    let rv = Tensor::<4>::full([1, 1, 16, 64], 23.0, &device).require_grad();
    let (output, normalization) = crate::relay_attention_kernel::run_relay_windowed_attention(
        q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout,
    );
    let normalization = normalization.into_data().try_to_vec::<f32>().unwrap();
    assert!(normalization[0].is_finite() && normalization[0] < -1e30);
    assert_eq!(normalization[1], 1.0);
    assert_eq!(&normalization[2..], &[0.0, 1.0]);
    for (i, actual) in output.clone().into_data().try_to_vec::<f32>().unwrap().into_iter().enumerate() {
        assert_eq!(actual, if i < 64 { values[i] } else { 0.0 }, "output[{i}]");
    }
    let grads = output.sum().backward();
    for (name, gradient) in [
        ("q", q.grad(&grads).unwrap()),
        ("k", k.grad(&grads).unwrap()),
        ("v", v.grad(&grads).unwrap()),
        ("rk", rk.grad(&grads).unwrap()),
        ("rv", rv.grad(&grads).unwrap()),
    ] {
        for (i, actual) in gradient.into_data().try_to_vec::<f32>().unwrap().into_iter().enumerate() {
            let expected = if name == "v" && i < 64 { 1.0 } else { 0.0 };
            assert_eq!(actual, expected, "d{name}[{i}]");
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_attention_extreme_negative_equal_keys_preserve_backward_normalizer() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[2], 2), &device);
    // Two source keys plus sixteen relay keys have identical scores near -8e32.
    // A loss on just the first query must send exactly 1/18 to every value.
    for oracle in [false, true] {
        let q = Tensor::<4>::full([1, 1, 2, 64], 1e16, &device).require_grad();
        let k = Tensor::<4>::full([1, 1, 2, 64], -1e16, &device).require_grad();
        let v = Tensor::<4>::zeros([1, 1, 2, 64], &device).require_grad();
        let rk = Tensor::<4>::full([1, 1, 16, 64], -1e16, &device).require_grad();
        let rv = Tensor::<4>::zeros([1, 1, 16, 64], &device).require_grad();
        let output = if oracle {
            burn_source_oracle(q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout)
        } else {
            let (output, normalization) = crate::relay_attention_kernel::run_relay_windowed_attention(
                q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout,
            );
            for row in normalization.into_data().try_to_vec::<f32>().unwrap().chunks_exact(2) {
                assert!(row[0].is_finite() && row[0] < -1e30);
                assert_eq!(row[1], 18.0);
            }
            output
        };
        assert!(output.clone().into_data().try_to_vec::<f32>().unwrap().iter().all(|&value| value == 0.0));
        let gradients = output.slice([0..1, 0..1, 0..1, 0..64]).sum().backward();
        for (name, gradient) in [
            ("q", q.grad(&gradients).unwrap()),
            ("k", k.grad(&gradients).unwrap()),
            ("v", v.grad(&gradients).unwrap()),
            ("rk", rk.grad(&gradients).unwrap()),
            ("rv", rv.grad(&gradients).unwrap()),
        ] {
            let expected = if name == "v" || name == "rv" { 1.0 / 18.0 } else { 0.0 };
            for (index, value) in gradient.into_data().try_to_vec::<f32>().unwrap().into_iter().enumerate() {
                assert!((value - expected).abs() < 1e-7, "oracle={oracle}, d{name}[{index}]: {value} != {expected}");
            }
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_cube_matches_burn_and_dense_masked_forward_backward() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (tokens, documents) = (6usize, 2usize);
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 3]], tokens), &device);
    let make = |n: usize, seed: usize| -> Vec<f32> { (0..n).map(|i| ((i * 31 + seed) as f32 * 0.0021).sin()).collect() };
    let q_data = make(tokens * 64, 1);
    let k_data = make(tokens * 64, 2);
    let v_data = make(tokens * 64, 3);
    let rk_data = make(documents * 16 * 64, 4);
    let rv_data = make(documents * 16 * 64, 5);
    let tensor = |data: Vec<f32>, dims| Tensor::<4>::from_data(TensorData::new(data, dims), &device).require_grad();
    let q = tensor(q_data.clone(), [1, 1, tokens, 64]);
    let k = tensor(k_data.clone(), [1, 1, tokens, 64]);
    let v = tensor(v_data.clone(), [1, 1, tokens, 64]);
    let relay_k = tensor(rk_data.clone(), [documents, 1, 16, 64]);
    let relay_v = tensor(rv_data.clone(), [documents, 1, 16, 64]);
    let q_oracle = tensor(q_data, [1, 1, tokens, 64]);
    let k_oracle = tensor(k_data, [1, 1, tokens, 64]);
    let v_oracle = tensor(v_data, [1, 1, tokens, 64]);
    let rk_oracle = tensor(rk_data, [documents, 1, 16, 64]);
    let rv_oracle = tensor(rv_data, [documents, 1, 16, 64]);
    let q_dense = tensor(make(tokens * 64, 1), [1, 1, tokens, 64]);
    let k_dense = tensor(make(tokens * 64, 2), [1, 1, tokens, 64]);
    let v_dense = tensor(make(tokens * 64, 3), [1, 1, tokens, 64]);
    let rk_dense = tensor(make(documents * 16 * 64, 4), [documents, 1, 16, 64]);
    let rv_dense = tensor(make(documents * 16 * 64, 5), [documents, 1, 16, 64]);
    let (cube, _) = crate::relay_attention_kernel::run_relay_windowed_attention(q.clone(), k.clone(), v.clone(), q.clone(), relay_k.clone(), relay_v.clone(), &layout);
    let oracle = burn_source_oracle(q_oracle.clone(), k_oracle.clone(), v_oracle.clone(), q_oracle.clone(), rk_oracle.clone(), rv_oracle.clone(), &layout);
    let dense_k = Tensor::cat(vec![k_dense.clone(), rk_dense.clone().reshape([1, 1, documents * 16, 64])], 2);
    let dense_v = Tensor::cat(vec![v_dense.clone(), rv_dense.clone().reshape([1, 1, documents * 16, 64])], 2);
    let query_docs = [0i32, 0, 1, 1, 1, -1];
    let key_docs = [0i32, 0, 1, 1, 1, -1];
    let mask_data: Vec<bool> = (0..tokens).flat_map(|query| (0..tokens + documents * 16).map(move |key| {
        let qdoc = query_docs[query];
        if qdoc < 0 { key != 0 }
        else if key < tokens { key_docs[key] != qdoc || query.abs_diff(key) > crate::LOCAL_ATTENTION_RADIUS }
        else { ((key - tokens) / 16) as i32 != qdoc }
    })).collect();
    let dense_mask = crate::relay::materialized_attention_mask(
        Tensor::<4, Bool>::from_data(TensorData::new(mask_data, [1, 1, tokens, tokens + documents * 16]), &device),
        [1,1,tokens,tokens+documents*16]);
    let dense = attention(q_dense.clone(), dense_k, dense_v, Some(dense_mask), None, AttentionModuleOptions::default())
        * layout.valid.clone().reshape([1, 1, tokens, 1]);
    let cube_loss = cube.clone().sum();
    let oracle_loss = oracle.clone().sum();
    let dense_loss = dense.clone().sum();
    let cube_grads = cube_loss.backward();
    let oracle_grads = oracle_loss.backward();
    let dense_grads = dense_loss.backward();
    device.sync().unwrap();
    let cube_values = cube.into_data().try_to_vec::<f32>().unwrap();
    let oracle_values = oracle.into_data().try_to_vec::<f32>().unwrap();
    let dense_values = dense.into_data().try_to_vec::<f32>().unwrap();
    for ((actual, oracle), dense) in cube_values.iter().zip(&oracle_values).zip(dense_values) {
        assert!((actual - oracle).abs() < 8e-4);
        assert!((actual - dense).abs() < 8e-4);
    }
    for (cube_grad, (oracle_grad, dense_grad)) in [
        q.grad(&cube_grads).unwrap(), k.grad(&cube_grads).unwrap(), v.grad(&cube_grads).unwrap(),
        relay_k.grad(&cube_grads).unwrap(), relay_v.grad(&cube_grads).unwrap(),
    ].into_iter().zip([
        (q_oracle.grad(&oracle_grads).unwrap(), q_dense.grad(&dense_grads).unwrap()),
        (k_oracle.grad(&oracle_grads).unwrap(), k_dense.grad(&dense_grads).unwrap()),
        (v_oracle.grad(&oracle_grads).unwrap(), v_dense.grad(&dense_grads).unwrap()),
        (rk_oracle.grad(&oracle_grads).unwrap(), rk_dense.grad(&dense_grads).unwrap()),
        (rv_oracle.grad(&oracle_grads).unwrap(), rv_dense.grad(&dense_grads).unwrap()),
    ]) {
        let a = cube_grad.into_data().try_to_vec::<f32>().unwrap();
        let b = oracle_grad.into_data().try_to_vec::<f32>().unwrap();
        let c = dense_grad.into_data().try_to_vec::<f32>().unwrap();
        for ((actual, expected), dense) in a.iter().zip(b).zip(c) {
            assert!((actual - expected).abs() < 1e-3);
            assert!((actual - dense).abs() < 1e-3);
        }
    }

    let long = 260usize;
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[long], long), &device);
    let q = Tensor::<4>::from_data(TensorData::new(make(long * 64, 21), [1, 1, long, 64]), &device);
    let k = Tensor::<4>::from_data(TensorData::new(make(long * 64, 22), [1, 1, long, 64]), &device);
    let v = Tensor::<4>::from_data(TensorData::new(make(long * 64, 23), [1, 1, long, 64]), &device);
    let rk = Tensor::<4>::from_data(TensorData::new(make(16 * 64, 24), [1, 1, 16, 64]), &device);
    let rv = Tensor::<4>::from_data(TensorData::new(make(16 * 64, 25), [1, 1, 16, 64]), &device);
    let (cube, _) = crate::relay_attention_kernel::run_relay_windowed_attention(q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout);
    let dense_k = Tensor::cat(vec![k, rk], 2);
    let dense_v = Tensor::cat(vec![v, rv], 2);
    let mask_data: Vec<bool> = (0..long).flat_map(|query| (0..long + 16).map(move |key| key < long && query.abs_diff(key) > crate::LOCAL_ATTENTION_RADIUS)).collect();
    let mask = crate::relay::materialized_attention_mask(
        Tensor::<4, Bool>::from_data(TensorData::new(mask_data, [1, 1, long, long + 16]), &device),
        [1,1,long,long+16]);
    let dense = attention(q, dense_k, dense_v, Some(mask), None, AttentionModuleOptions::default());
    let actual = cube.into_data().try_to_vec::<f32>().unwrap();
    let expected = dense.into_data().try_to_vec::<f32>().unwrap();
    for (actual, expected) in actual.iter().zip(expected) { assert!((actual - expected).abs() < 8e-4); }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_backward_matches_mult_head_transposed_layout_oracle() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (tokens, heads, documents) = (6usize, 8usize, 2usize);
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 3]], tokens), &device);
    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * 31 + seed) as f32 * 0.0021).sin()).collect()
    };
    let source = |seed| Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, seed), [1, tokens, heads, 64]), &device,
    ).swap_dims(1, 2).require_grad();
    let relay = |seed| Tensor::<4>::from_data(
        TensorData::new(make(documents * 16 * heads * 64, seed), [documents, 16, heads, 64]), &device,
    ).swap_dims(1, 2).require_grad();
    let q = source(1);
    let k = source(2);
    let v = source(3);
    let rk = relay(4);
    let rv = relay(5);
    let q_ref = source(1);
    let k_ref = source(2);
    let v_ref = source(3);
    let rk_ref = relay(4);
    let rv_ref = relay(5);
    let upstream = Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, 17), [1, tokens, heads, 64]), &device,
    ).swap_dims(1, 2);
    let (actual, _) = crate::relay_attention_kernel::run_relay_windowed_attention(
        q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout,
    );
    let expected = burn_source_oracle(q_ref.clone(), k_ref.clone(), v_ref.clone(), q_ref.clone(), rk_ref.clone(), rv_ref.clone(), &layout);
    let actual_grads = (actual * upstream.clone()).sum().backward();
    let expected_grads = (expected * upstream).sum().backward();
    device.sync().unwrap();
    for (name, actual, expected) in [
        ("q", q.grad(&actual_grads).unwrap(), q_ref.grad(&expected_grads).unwrap()),
        ("k", k.grad(&actual_grads).unwrap(), k_ref.grad(&expected_grads).unwrap()),
        ("v", v.grad(&actual_grads).unwrap(), v_ref.grad(&expected_grads).unwrap()),
        ("relay_k", rk.grad(&actual_grads).unwrap(), rk_ref.grad(&expected_grads).unwrap()),
        ("relay_v", rv.grad(&actual_grads).unwrap(), rv_ref.grad(&expected_grads).unwrap()),
    ] {
        let actual = actual.into_data().try_to_vec::<f32>().unwrap();
        let expected = expected.into_data().try_to_vec::<f32>().unwrap();
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!((actual - expected).abs() < 8e-4, "{name}[{index}]: {actual} != {expected}");
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_backward_512_documents_matches_oracle_through_last_gradient() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (documents, tokens, heads) = (512usize, 1024usize, 8usize);
    let layout = BatchLayout::new(
        DocumentLayout::packed(vec![vec![2usize; documents]], tokens),
        &device,
    );
    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * 31 + seed) as f32 * 0.0021).sin()).collect()
    };
    let source = |seed| Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, seed), [1, heads, tokens, 64]),
        &device,
    ).require_grad();
    let relay = |seed| Tensor::<4>::from_data(
        TensorData::new(make(documents * heads * 16 * 64, seed), [documents, heads, 16, 64]),
        &device,
    ).require_grad();
    let q = source(1);
    let k = source(2);
    let v = source(3);
    let rk = relay(4);
    let rv = relay(5);
    let q_ref = source(1);
    let k_ref = source(2);
    let v_ref = source(3);
    let rk_ref = relay(4);
    let rv_ref = relay(5);
    let upstream = Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, 17), [1, heads, tokens, 64]),
        &device,
    );
    let (actual, _) = crate::relay_attention_kernel::run_relay_windowed_attention(
        q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout,
    );
    let expected = burn_source_oracle(
        q_ref.clone(), k_ref.clone(), v_ref.clone(), q_ref.clone(), rk_ref.clone(), rv_ref.clone(), &layout,
    );
    let actual_grads = (actual * upstream.clone()).sum().backward();
    let expected_grads = (expected * upstream).sum().backward();
    device.sync().unwrap();
    for (name, actual, expected) in [
        ("relay_k", rk.grad(&actual_grads).unwrap(), rk_ref.grad(&expected_grads).unwrap()),
        ("relay_v", rv.grad(&actual_grads).unwrap(), rv_ref.grad(&expected_grads).unwrap()),
    ] {
        let actual = actual.into_data().try_to_vec::<f32>().unwrap();
        let expected = expected.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(actual.len(), documents * heads * 16 * 64);
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!((actual - expected).abs() < 8e-4, "{name}[{index}]: {actual} != {expected}");
        }
        let last = actual.len() - 1;
        assert!((actual[last] - expected[last]).abs() < 8e-4, "{name}[{last}]: {} != {}", actual[last], expected[last]);
    }
}

#[test]
fn relay_attention_packed_documents_match_separate_and_propagate_gradients_cpu() {
    relay_attention_packed_documents_match_separate_on(Device::ndarray().autodiff());
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_attention_packed_documents_match_separate_and_propagate_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    relay_attention_packed_documents_match_separate_on(gpu_device().autodiff());
}

fn relay_attention_packed_documents_match_separate_on(device: Device) {
    device.seed(485);
    let config = LocalGlobalRelayAttentionConfig::new().with_heads(1).with_d(64);
    let width = config.d;
    let layer = config.init(&device);
    let mut source_values: Vec<f32> = (0..5 * width).map(|i| ((i * 13 + 7) as f32 * 0.001).sin()).collect();
    source_values.extend(std::iter::repeat(0.0).take(width));
    let relay_values: Vec<f32> = (0..2 * 16 * width).map(|i| ((i * 17 + 3) as f32 * 0.0007).cos()).collect();
    let source = Tensor::<3>::from_data(TensorData::new(source_values, [1, 6, width]), &device).require_grad();
    let relays = Tensor::<3>::from_data(TensorData::new(relay_values, [2, 16, width]), &device).require_grad();
    let packed_layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 3]], 6), &device);
    let (packed_source, packed_relays) = layer.forward(source.clone(), relays.clone(), &packed_layout);
    let packed_relays = packed_relays.expect("nonterminal relay update");
    let gradients = (packed_source.clone().sum() + packed_relays.clone().sum()).backward();
    assert!(source.grad(&gradients).is_some());
    assert!(relays.grad(&gradients).is_some());
    device.sync().unwrap();
    let packed_source = packed_source.into_data().try_to_vec::<f32>().unwrap();
    let packed_relays = packed_relays.into_data().try_to_vec::<f32>().unwrap();
    for (document, (start, length)) in [(0usize, 2usize), (2, 3)].into_iter().enumerate() {
        let input = Tensor::<3>::from_data(TensorData::new(source.clone().slice([0..1, start..start + length, 0..width]).into_data().try_to_vec::<f32>().unwrap(), [1, length, width]), &device);
        let relay = relays.clone().slice([document..document + 1, 0..16, 0..width]);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[length], length), &device);
        let (separate_source, separate_relays) = layer.forward(input, relay, &layout);
        let separate_relays = separate_relays.expect("nonterminal relay update");
        let separate_source = separate_source.into_data().try_to_vec::<f32>().unwrap();
        let separate_relays = separate_relays.into_data().try_to_vec::<f32>().unwrap();
        for (actual, expected) in separate_source.iter().zip((start * width..(start + length) * width).map(|i| packed_source[i])) { assert!((actual - expected).abs() < 2e-4); }
        for (actual, expected) in separate_relays.iter().zip((document * 16 * width..(document + 1) * 16 * width).map(|i| packed_relays[i])) { assert!((actual - expected).abs() < 2e-4); }
    }
}

#[test]
fn relay_stage_pair_carries_far_token_information_across_two_hops_cpu() {
    relay_stage_pair_carries_far_token_information_on(Device::ndarray());
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn relay_stage_pair_carries_far_token_information_across_two_hops() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    relay_stage_pair_carries_far_token_information_on(gpu_device());
}

fn relay_stage_pair_carries_far_token_information_on(device: Device) {
    device.seed(486);
    let config = LocalGlobalRelayAttentionConfig::new().with_heads(1).with_d(64);
    let width = config.d;
    let tokens = crate::LOCAL_ATTENTION_RADIUS + 2;
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens], tokens), &device);
    let stage_six = config.init(&device);
    let stage_eleven = config.init_source_only(&device);
    let source_a: Vec<f32> = (0..tokens * width).map(|i| ((i * 19 + 1) as f32 * 0.0013).sin()).collect();
    let mut source_b = source_a.clone();
    for value in &mut source_b[(tokens - 1) * width..] { *value += 4.0; }
    let relay: Vec<f32> = (0..16 * width).map(|i| ((i * 7 + 2) as f32 * 0.0009).cos()).collect();
    let run = |source: Vec<f32>| {
        let source = Tensor::<3>::from_data(TensorData::new(source, [1, tokens, width]), &device);
        let relay = Tensor::<3>::from_data(TensorData::new(relay.clone(), [1, 16, width]), &device);
        let (source, relay) = stage_six.forward(source, relay, &layout);
        let first = source.clone().slice([0..1, 0..1, 0..width]).into_data().try_to_vec::<f32>().unwrap();
        // The intervening source operators are identity here; the relay sidecar is passed intact.
        let (source, relay_update) = stage_eleven.forward(source, relay.expect("first stage updates relays"), &layout);
        assert!(relay_update.is_none(), "terminal stage has no task-unused relay output");
        let second = source.slice([0..1, 0..1, 0..width]).into_data().try_to_vec::<f32>().unwrap();
        (first, second)
    };
    let (a_first, a_second) = run(source_a);
    let (b_first, b_second) = run(source_b);
    assert!(a_first.iter().zip(&b_first).any(|(a, b)| (a - b).abs() > 1e-5));
    assert!(a_second.iter().zip(&b_second).any(|(a, b)| (a - b).abs() > 1e-5));
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn hybrid_source_attention_forced_split_matches_forward_and_backward_oracle() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (tokens, heads, documents) = (crate::relay_attention_kernel::QUERY_TILE_ROWS, 3usize, 1usize);
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens], tokens), &device);
    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((i * 31 + seed) as f32 * 0.0021).sin()).collect()
    };
    let source = |seed| Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, seed), [1, heads, tokens, 64]),
        &device,
    ).require_grad();
    let relay = |seed| Tensor::<4>::from_data(
        TensorData::new(make(documents * heads * 16 * 64, seed), [documents, heads, 16, 64]),
        &device,
    ).require_grad();
    let q = source(1);
    let k = source(2);
    let v = source(3);
    let rk = relay(4);
    let rv = relay(5);
    let q_ref = source(1);
    let k_ref = source(2);
    let v_ref = source(3);
    let rk_ref = relay(4);
    let rv_ref = relay(5);
    let upstream = Tensor::<4>::from_data(
        TensorData::new(make(tokens * heads * 64, 17), [1, heads, tokens, 64]),
        &device,
    );
    let expected = burn_source_oracle(
        q_ref.clone(), k_ref.clone(), v_ref.clone(), q_ref.clone(), rk_ref.clone(), rv_ref.clone(), &layout,
    );
    let dispatch = crate::attention_kernel::TestDispatchLimitGuard::new(2);
    let (actual, _) = crate::relay_attention_kernel::run_relay_windowed_attention(
        q.clone(), k.clone(), v.clone(), q.clone(), rk.clone(), rv.clone(), &layout,
    );
    let actual_grads = (actual.clone() * upstream.clone()).sum().backward();
    let expected_grads = (expected.clone() * upstream).sum().backward();
    device.sync().unwrap();

    let (split_dispatches, geometry) = dispatch.dispatch_stats();
    assert_eq!(split_dispatches, 4, "expected split launches for forward, correction, source and relay gradients");
    assert_eq!(geometry.logical_groups, 3);
    assert_eq!((geometry.x, geometry.y, geometry.excess_groups), (2, 2, 1));

    let actual_values = actual.into_data().try_to_vec::<f32>().unwrap();
    let expected_values = expected.into_data().try_to_vec::<f32>().unwrap();
    for (index, (actual, expected)) in actual_values.iter().zip(&expected_values).enumerate() {
        assert!((actual - expected).abs() < 8e-4, "output[{index}]: {actual} != {expected}");
    }
    for (name, actual, expected) in [
        ("q", q.grad(&actual_grads).unwrap(), q_ref.grad(&expected_grads).unwrap()),
        ("k", k.grad(&actual_grads).unwrap(), k_ref.grad(&expected_grads).unwrap()),
        ("v", v.grad(&actual_grads).unwrap(), v_ref.grad(&expected_grads).unwrap()),
        ("relay_k", rk.grad(&actual_grads).unwrap(), rk_ref.grad(&expected_grads).unwrap()),
        ("relay_v", rv.grad(&actual_grads).unwrap(), rv_ref.grad(&expected_grads).unwrap()),
    ] {
        let actual = actual.into_data().try_to_vec::<f32>().unwrap();
        let expected = expected.into_data().try_to_vec::<f32>().unwrap();
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!((actual - expected).abs() < 1e-3, "{name}[{index}]: {actual} != {expected}");
        }
    }
}

/// Source attention (`relay` adds the document's 16 relay keys) on `device`: the output, the
/// q/k/v (and relay) VJPs, and with the CubeCL kernel the FP32 normalizer read through its tensor
/// metadata as log-sum-exp per `[B,H,T]` query. Source inputs are `[B,T,H,64]` buffers viewed as
/// `[B,H,T,64]`, as the layers pass them.
fn source_attention_buffers(device: &Device, lengths: &[Vec<usize>], [batch, tokens, heads]: [usize; 3],
    data: &[Vec<f32>; 6], relay: bool, kernel: bool) -> Vec<Vec<f32>> {
    let layout = BatchLayout::new(DocumentLayout::packed(lengths.to_vec(), tokens), device);
    let documents = layout.host.document_capacity();
    let source = |data: &[f32]| Tensor::<4>::from_data(TensorData::new(data.to_vec(), [batch, tokens, heads, 64]), device)
        .require_grad();
    let relays = |data: &[f32]| Tensor::<4>::from_data(TensorData::new(data.to_vec(), [documents, heads, 16, 64]), device)
        .require_grad();
    let (q, k, v, rk, rv) = (source(&data[0]), source(&data[1]), source(&data[2]), relays(&data[3]), relays(&data[4]));
    let view = |x: &Tensor<4>| x.clone().swap_dims(1, 2);
    let (output, normalization) = match (relay, kernel) {
        (false, true) => { let (o, n) = crate::attention_kernel::run_attention(view(&q), view(&k), view(&v), &layout); (o, Some(n)) }
        (true, true) => {
            let (o, n) = crate::relay_attention_kernel::run_relay_windowed_attention(view(&q), view(&k), view(&v), view(&q), rk.clone(), rv.clone(), &layout);
            (o, Some(n))
        }
        (false, false) => (crate::oracle::oracle_windowed_attention(view(&q), view(&k), view(&v), &layout), None),
        (true, false) => (burn_source_oracle(view(&q), view(&k), view(&v), view(&q), rk.clone(), rv.clone(), &layout), None),
    };
    let upstream = Tensor::<4>::from_data(TensorData::new(data[5].clone(), [batch, heads, tokens, 64]), device);
    let grads = (output.clone() * upstream).sum().backward();
    let read = |x: Tensor<4>| x.into_data().try_to_vec::<f32>().unwrap();
    let mut buffers = vec![read(output), read(q.grad(&grads).unwrap()), read(k.grad(&grads).unwrap()), read(v.grad(&grads).unwrap())];
    if relay { buffers.extend([read(rk.grad(&grads).unwrap()), read(rv.grad(&grads).unwrap())]); }
    if let Some(normalization) = normalization {
        buffers.push(read(normalization).chunks(2).map(|pair| pair[0] + pair[1].ln()).collect());
    }
    buffers
}

/// CUDA pads fresh rows whose width is not a power of two (the `[B,H,T,2]` normalizer); the
/// kernels write their `[..,64]` outputs and VJPs by flat index. Both source kernels must agree
/// with the Burn oracle on NdArray, and their normalizer with an f64 log-sum-exp, on 3 heads with
/// odd lengths and on the model's shape: 4 rows of 512 tokens with 4 packed documents, 10 heads.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn source_attention_kernels_match_cpu_oracle_on_odd_and_model_shapes() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let mut failures = Vec::new();
    for (shape, lengths, [batch, tokens, heads]) in [
        ("odd", vec![vec![5, 17, 9], vec![37]], [2, 37, 3]),
        ("model", vec![vec![300, 120, 50, 35], vec![128, 384], vec![197, 270, 10, 31], vec![64, 66, 260, 121]], [4, 512, 10]),
    ] {
        let documents = lengths.iter().map(Vec::len).sum::<usize>();
        let cells = batch * tokens * heads * 64;
        let data: [Vec<f32>; 6] = std::array::from_fn(|group| {
            let n = if group == 3 || group == 4 { documents * heads * 16 * 64 } else { cells };
            (0..n).map(|i| ((i * 31 + group * 7 + 1) as f32 * 0.0021).sin()).collect()
        });
        // Document of every position, -1 on padding.
        let mut document = vec![-1isize; batch * tokens];
        let mut next = 0isize;
        for (row, row_lengths) in lengths.iter().enumerate() {
            let mut first = 0;
            for &length in row_lengths {
                document[row * tokens + first..row * tokens + first + length].fill(next);
                next += 1; first += length;
            }
        }
        for relay in [false, true] {
            let kernel = source_attention_buffers(&gpu_device().autodiff(), &lengths, [batch, tokens, heads], &data, relay, true);
            let oracle = source_attention_buffers(&Device::ndarray().autodiff(), &lengths, [batch, tokens, heads], &data, relay, false);
            // The f64 log-sum-exp of every query's eligible scores; padding keeps the kernel's (0, 1).
            let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() / 8.0;
            let mut lse = vec![0.0f32; batch * heads * tokens];
            for b in 0..batch { for h in 0..heads { for t in 0..tokens {
                let d = document[b * tokens + t];
                if d < 0 { continue; }
                let query = &data[0][((b * tokens + t) * heads + h) * 64..][..64];
                let mut scores = (t.saturating_sub(crate::LOCAL_ATTENTION_RADIUS)..(t + crate::LOCAL_ATTENTION_RADIUS + 1).min(tokens))
                    .filter(|&key| document[b * tokens + key] == d)
                    .map(|key| dot(query, &data[1][((b * tokens + key) * heads + h) * 64..][..64])).collect::<Vec<_>>();
                if relay {
                    scores.extend((0..16).map(|slot| dot(query, &data[3][((d as usize * heads + h) * 16 + slot) * 64..][..64])));
                }
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                lse[(b * heads + h) * tokens + t] = (maximum + scores.iter().map(|s| (s - maximum).exp()).sum::<f64>().ln()) as f32;
            }}}
            let mut names = vec!["output", "dq", "dk", "dv"];
            if relay { names.extend(["drelay_k", "drelay_v"]); }
            let expected = oracle.iter().chain(std::iter::once(&lse));
            for ((name, actual), expected) in names.into_iter().chain(["log_sum_exp"]).zip(&kernel).zip(expected) {
                let (mut largest, mut wrong) = (0.0f64, 0usize);
                for (&a, &e) in actual.iter().zip(expected) {
                    let error = (f64::from(a) - f64::from(e)).abs();
                    largest = largest.max(if a.is_finite() { error } else { f64::INFINITY });
                    wrong += usize::from(!a.is_finite() || error > 1e-4 + 1e-4 * f64::from(e).abs());
                }
                let kind = if relay { "relay" } else { "local" };
                eprintln!("{}", format_args!("{{\"kind\":\"attention_gpu_vs_cpu\",\"kernel\":\"{kind}\",\"shape\":\"{shape}\",\"buffer\":\"{name}\",\"entries\":{},\"max_abs_error\":{largest:e},\"wrong\":{wrong}}}", actual.len()));
                if actual.len() != expected.len() || wrong > 0 { failures.push(format!("{kind} {shape} {name}: {wrong} of {} wrong, max error {largest:e}", actual.len())); }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
