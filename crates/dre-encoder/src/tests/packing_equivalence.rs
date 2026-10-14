//! `packing_equivalence` (PLAN §7, M8): the full encoder gives the same banks for documents packed into one row as
//! for the same documents in separate rows (PLAN §8.1 rule), whatever ids sit at padded positions; padded bank
//! positions are exactly 0.
//!
//! Lngram tables are drawn from `N(0, 1)` instead of the zero initialization so the n-gram memory contributes to
//! the banks. Lngram addresses are discrete: a route bit whose logit lies within rounding error of 0 could
//! differ between the two layouts. With 8 routes (32 bits per position and module) such a tie is unlikely at
//! these sizes; the default 64 routes are covered by the Lngram crate's own packing test.

use burn::nn::Initializer;
use dre_core::gpu_device;
use dre_lngram::LngramConfig;

use super::{Rng, assert_close, host, host_ids, ids_tensor, layout, rms};
use crate::{Backbone15Config, EncoderConfig, FactorizedEmbeddingConfig};

#[test]
fn packing_equivalence_full_encoder() {
    let device = gpu_device();
    let vocab = 4099;
    let config = EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(vocab))
        .with_backbone(Backbone15Config::new().with_lngram(
            LngramConfig::new().with_routes(8).with_table_initializer(Initializer::Normal { mean: 0.0, std: 1.0 }),
        ));
    let encoder = config.init(&device).expect("valid configuration");
    let d = 512;
    let tokens = 32;
    let documents = [13usize, 9, 17];

    let mut rng = Rng(41);
    let document_ids: Vec<Vec<i64>> =
        documents.iter().map(|&length| (0..length).map(|_| rng.below(vocab) as i64).collect()).collect();
    let mut padding_id = || rng.below(vocab) as i64;

    // Packed: row 0 = documents 0 and 1, row 1 = document 2; padding ids random.
    let mut packed_ids = Vec::new();
    for row in [vec![0, 1], vec![2]] {
        let mut ids: Vec<i64> = row.iter().flat_map(|&doc: &usize| document_ids[doc].clone()).collect();
        while ids.len() < tokens {
            ids.push(padding_id());
        }
        packed_ids.extend(ids);
    }
    // Separate: one document per row, padding id 0.
    let mut separate_ids = Vec::new();
    for ids in &document_ids {
        separate_ids.extend(ids.iter().copied().chain(std::iter::repeat_n(0, tokens - ids.len())));
    }

    let packed_layout = layout(vec![vec![documents[0], documents[1]], vec![documents[2]]], tokens, &device);
    let separate_layout = layout(documents.iter().map(|&length| vec![length]).collect(), tokens, &device);
    let packed_input = ids_tensor(&packed_ids, [2, tokens], &device);
    let mut packed_streams = Vec::new();
    let packed = encoder.forward_observed(&packed_input, &packed_layout, |_, streams| {
        packed_streams.push(host(streams.clone()))
    });
    assert_eq!(host_ids(&packed_input), packed_ids, "input ids must be unchanged");
    let mut separate_streams = Vec::new();
    let separate =
        encoder.forward_observed(&ids_tensor(&separate_ids, [3, tokens], &device), &separate_layout, |_, streams| {
            separate_streams.push(host(streams.clone()))
        });

    // (packed row, packed start, separate row) of each document; `width` values per position.
    let placement = [(0usize, 0usize, 0usize), (0, documents[0], 1), (1, 0, 2)];
    let gather = |packed: &[f64], separate: &[f64], width: usize| {
        let (mut got, mut reference) = (Vec::new(), Vec::new());
        for (doc, &(row, start, separate_row)) in placement.iter().enumerate() {
            let length = documents[doc];
            got.extend_from_slice(&packed[(row * tokens + start) * width..][..length * width]);
            reference.extend_from_slice(&separate[separate_row * tokens * width..][..length * width]);
        }
        (got, reference)
    };
    for (index, (packed, separate)) in packed_streams.iter().zip(&separate_streams).enumerate() {
        let (got, reference) = gather(packed, separate, 4 * d);
        assert_close(&format!("streams after stage {index:>2} packed vs separate"), &got, &reference, 1.0);
    }

    for (name, packed_bank, separate_bank) in
        [("H_early", packed.h_early, separate.h_early), ("H_final", packed.h_final, separate.h_final)]
    {
        let packed_bank = host(packed_bank);
        let separate_bank = host(separate_bank);
        let (got, reference) = gather(&packed_bank, &separate_bank, d);
        println!("{name}: rms {:.3e}", rms(&reference));
        assert_close(&format!("{name} packed vs separate"), &got, &reference, 1.0);

        let packed_padding = [(0, documents[0] + documents[1]), (1, documents[2])];
        for (row, used) in packed_padding {
            assert!(packed_bank[(row * tokens + used) * d..(row + 1) * tokens * d].iter().all(|&v| v == 0.0));
        }
        for (separate_row, &length) in documents.iter().enumerate() {
            let padding = &separate_bank[(separate_row * tokens + length) * d..(separate_row + 1) * tokens * d];
            assert!(padding.iter().all(|&v| v == 0.0), "{name}: separate row {separate_row} padding is 0");
        }
    }
    let packed_relays = host(packed.relays_final);
    let separate_relays = host(separate.relays_final);
    assert_close("relay sidecar packed vs separate", &packed_relays, &separate_relays, 1.0);
}
