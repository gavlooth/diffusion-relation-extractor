//! `embedding_contract` (PLAN §7, spec §1.2): `[V,256]` table, `256→512` projection, features against an `f64`
//! oracle, padding exactly 0, four streams pairwise different with differences below the initial perturbation,
//! stream scales/offsets receive gradients, and the input ids are left unchanged.

use burn::prelude::*;
use dre_core::gpu_device;
use dre_ohc::{STREAMS, StreamInitConfig};

use super::{Rng, assert_close, host, host_ids, layout, random_ids, rms, tensor};
use crate::FactorizedEmbeddingConfig;

#[test]
fn embedding_contract_spec_sizes() {
    let device = Device::ndarray();
    let embedding = FactorizedEmbeddingConfig::new().init(&device);
    assert_eq!(embedding.table.weight.val().dims(), [131072, 256]);
    assert_eq!(embedding.projection.weight.val().dims(), [256, 512]);
    assert!(embedding.projection.bias.is_none());
    assert_eq!(embedding.num_params(), 131072 * 256 + 256 * 512);
    assert_eq!(embedding.num_params(), 33_685_504);

    let mut rng = Rng(1);
    let layout = layout(vec![vec![5, 4], vec![3]], 12, &device);
    let ids = random_ids(&mut rng, 2, 12, 131072, &device);
    let features = embedding.forward(&ids, &layout);
    assert_eq!(features.dims(), [2, 12, 512]);
    let streams = StreamInitConfig::new().init(&device).forward(features, &layout);
    assert_eq!(streams.dims(), [2, 12, STREAMS, 512]);
}

#[test]
fn embedding_contract_matches_f64_oracle_and_zeroes_padding() {
    embedding_matches_f64_oracle_and_zeroes_padding(Device::ndarray(), dre_core::Precision::Fp32);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn embedding_contract_matches_f64_oracle_and_zeroes_padding_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let precision = if std::env::var_os("DRE_BF16_GATE").is_some() { dre_core::Precision::Bf16Mixed } else { dre_core::Precision::Fp32 };
    embedding_matches_f64_oracle_and_zeroes_padding(gpu_device(), precision);
}

/// Non-default sizes `V = 4099`, `d_emb = 40`, `d = 24`; padded ids are random and must not matter.
fn embedding_matches_f64_oracle_and_zeroes_padding(device: Device, precision: dre_core::Precision) {
    let (vocab, d_emb, d) = (4099, 40, 24);
    let embedding =
        FactorizedEmbeddingConfig::new().with_precision(precision).with_vocab_size(vocab).with_embedding_dim(d_emb).with_d_model(d).init(&device);
    assert_eq!(embedding.table.weight.val().dims(), [vocab, d_emb]);
    assert_eq!(embedding.projection.weight.val().dims(), [d_emb, d]);

    let mut rng = Rng(2);
    let (batch, tokens) = (2, 9);
    let layout = layout(vec![vec![4, 3], vec![5]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, vocab, &device);
    let ids_before = host_ids(&ids);
    let got = host(embedding.forward(&ids, &layout));
    assert_eq!(host_ids(&ids), ids_before, "input ids must be unchanged");

    let table = host(embedding.table.weight.val());
    let projection = host(embedding.projection.weight.val());
    let valid = host(layout.valid.clone());
    let mut reference = vec![0.0; batch * tokens * d];
    for position in 0..batch * tokens {
        if valid[position] == 0.0 {
            continue;
        }
        let row = &table[ids_before[position] as usize * d_emb..][..d_emb];
        for j in 0..d {
            reference[position * d + j] = (0..d_emb).map(|k| row[k] * projection[k * d + j]).sum();
        }
    }
    assert_close("features", &got, &reference, 1.0);
    for position in (0..batch * tokens).filter(|&p| valid[p] == 0.0) {
        assert!(got[position * d..][..d].iter().all(|&x| x == 0.0), "padded position {position} must be exactly 0");
    }

    let streams = host(StreamInitConfig::new().with_d_model(d).init(&device).forward(
        tensor(&got, [batch, tokens, d], &device),
        &layout,
    ));
    for position in (0..batch * tokens).filter(|&p| valid[p] == 0.0) {
        assert!(
            streams[position * STREAMS * d..][..STREAMS * d].iter().all(|&x| x == 0.0),
            "padded streams at {position} must be exactly 0"
        );
    }
}

/// At the spec sizes, every pair of streams differs at every valid position, and by no more than the
/// perturbation of the initial scales and offsets allows: `X_i − X_j = (s_i − s_j) ⊙ e + (o_i − o_j)`, with
/// `s, o` drawn with standard deviation `σ`, has rms close to `√2 σ √(mean(e²) + 1)`; the test requires it to
/// be nonzero and at most 4 times that value.
#[test]
fn embedding_contract_streams_near_identical_but_distinct() {
    let device = Device::ndarray().autodiff();
    let config = StreamInitConfig::new();
    let sigma = config.perturbation_std;
    let embedding = FactorizedEmbeddingConfig::new().init(&device);
    let init = config.init(&device);
    let mut rng = Rng(3);
    let (batch, tokens, d) = (2, 10, 512);
    let layout = layout(vec![vec![6, 4], vec![7]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, 131072, &device);
    let ids_before = host_ids(&ids);
    let features = embedding.forward(&ids, &layout);
    let streams = init.forward(features.clone(), &layout);

    let features_host = host(features);
    let streams_host = host(streams.clone());
    let valid = host(layout.valid.clone());
    let (mut smallest, mut largest_ratio) = (f64::INFINITY, 0.0f64);
    for position in (0..batch * tokens).filter(|&p| valid[p] == 1.0) {
        let e = &features_host[position * d..][..d];
        let expected = 2.0f64.sqrt() * sigma * (rms(e).powi(2) + 1.0).sqrt();
        let x = &streams_host[position * STREAMS * d..][..STREAMS * d];
        for i in 0..STREAMS {
            for j in i + 1..STREAMS {
                let difference: Vec<f64> = (0..d).map(|c| x[i * d + c] - x[j * d + c]).collect();
                let size = rms(&difference);
                smallest = smallest.min(size);
                largest_ratio = largest_ratio.max(size / expected);
                assert!(size > 0.0, "streams {i} and {j} are identical at position {position}");
                assert!(size <= 4.0 * expected, "streams {i} and {j} differ by {size}, expected about {expected}");
            }
        }
    }
    println!("pairwise stream rms difference: smallest {smallest:.4e}, largest / expected {largest_ratio:.3}");

    let weights = rng.normals(batch * tokens * STREAMS * d, 1.0);
    let loss = (streams * tensor(&weights, [batch, tokens, STREAMS, d], &device)).sum();
    let grads = loss.backward();
    for (name, gradient) in [
        ("stream scales", init.scales.val().grad(&grads)),
        ("stream offsets", init.offsets.val().grad(&grads)),
        ("token projection", embedding.projection.weight.val().grad(&grads)),
        ("token table", embedding.table.weight.val().grad(&grads)),
    ] {
        let gradient = host(gradient.unwrap_or_else(|| panic!("{name}: no gradient")));
        assert!(gradient.iter().all(|g| g.is_finite()), "{name}: non-finite gradient");
        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        println!("{name}: ‖grad‖ = {norm:.3e}");
        assert!(norm > 0.0, "{name}: zero gradient");
    }
    assert_eq!(host_ids(&ids), ids_before, "input ids must be unchanged");
}
