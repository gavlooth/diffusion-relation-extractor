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

use super::{Rng, assert_close, host, host_ids, ids_tensor, layout, rms, tensor};
use crate::{BackboneConfig, EncoderConfig, FactorizedEmbeddingConfig};

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn packing_equivalence_full_encoder() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let vocab = 4099;
    let config = EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(vocab))
        .with_backbone(BackboneConfig::new().with_lngram(
            LngramConfig::new().with_routes(8).with_table_initializer(Initializer::Normal { mean: 0.0, std: 1.0 }),
        ).with_shared_operator_settings());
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

/// CPU coverage of the actual embedding/stream/relay-initialization boundaries; full hybrid attention
/// source/relay output and adjoint comparisons live in dre-attention's document-axis tests.
#[test]
fn exp004_encoder_empty_row_document_padding_helpers_cpu() {
    use burn::module::Param;
    use burn::prelude::*;
    use dre_core::{BatchLayout, DocumentLayout};
    use dre_ohc::{OhcReadoutConfig, OhcStageConfig, RelayStreamInitConfig, StreamInitConfig};
    use crate::SwiGluStageConfig;
    let device=Device::ndarray().autodiff();device.seed(2626);
    let embedding=FactorizedEmbeddingConfig::new().with_vocab_size(17).with_embedding_dim(3).with_d_model(4).init(&device);
    let mut stream_init=StreamInitConfig::new().with_d_model(4).init(&device);
    stream_init.offsets=Param::from_tensor(Tensor::full([4,4],0.17,&device));
    let relay_init=RelayStreamInitConfig::new().with_d_model(4).init(&device);
    let stage=OhcStageConfig::new().with_d_model(4).init(&device);
    let ffn=SwiGluStageConfig::new().with_d_model(4).with_d_ff(8).init(&device);
    let readout=OhcReadoutConfig::new().with_d_model(4).init(&device);
    let snapshot=|host_layout:DocumentLayout,ids:&[i64]| {
        let layout=BatchLayout::new(host_layout,&device);
        let input=ids_tensor(ids,[layout.host.batch(),6],&device);
        let before=host_ids(&input);
        let features=embedding.forward(&input,&layout);
        let mut streams=stream_init.forward(features,&layout);
        for _ in 0..2 {streams=stage.forward(streams,|work|ffn.forward(work,&layout));}
        let source=readout.readout(streams);
        let relays=crate::backbone::mask_relay_streams(relay_init.forward(layout.host.document_capacity()),&layout);
        let source_values=host(source.clone());
        let relay_values=host(relays.clone());
        let weights=tensor(&[0.1,0.3,-0.2,0.4],[1,1,4],&device);
        let loss=(source*weights.clone()).sum()+(relays*weights.unsqueeze_dim::<4>(2)).sum();
        let loss_value=host(loss.clone())[0];
        let gradients=loss.backward();
        macro_rules! gradient {
            ($name:literal,$tensor:expr)=>{{
                let tensor=$tensor;
                ($name,host(tensor.grad(&gradients).expect(concat!("encoder helper gradient: ",$name))))
            }};
        }
        let gradients=vec![
            gradient!("embedding table",embedding.table.weight.val()),
            gradient!("embedding projection",embedding.projection.weight.val()),
            gradient!("source stream scales",stream_init.scales.val()),
            gradient!("source stream offsets",stream_init.offsets.val()),
            gradient!("relay vectors",relay_init.relay_vectors.val()),
            gradient!("relay scales",relay_init.scales.val()),
            gradient!("relay offsets",relay_init.offsets.val()),
            gradient!("oHC gate",stage.gate_projection.weight.val()),
            gradient!("oHC write scale",stage.write_scale.val()),
            gradient!("FFN gate",ffn.gate_value.linear_inner.weight.val()),
            gradient!("FFN value",ffn.gate_value.linear_outer.weight.val()),
            gradient!("FFN output",ffn.output.weight.val()),
            gradient!("readout gate",readout.gate_projection.weight.val()),
        ];
        assert_eq!(host_ids(&input),before,"execution padding must never modify source token IDs");
        (loss_value,source_values,relay_values,gradients)
    };
    let ids=[1,2,3,4,5,14,6,7,8,9,15,16];
    let real=DocumentLayout::packed(vec![vec![2,3],vec![4]],6);
    let reference=snapshot(real,&ids);
    let padded=DocumentLayout::packed(vec![vec![2,3],vec![4],vec![],vec![]],6).with_document_padding(4);
    let mut padded_ids=ids.to_vec();
    padded_ids.extend([10,11,12,13,14,15,16,0,10,11,12,13]);
    let actual=snapshot(padded,&padded_ids);
    assert_close("empty row/document helper loss",&[actual.0],&[reference.0],1.0);
    assert_close("real source helper banks",&actual.1[..reference.1.len()],&reference.1,1.0);
    assert_close("real relay initialization",&actual.2[..reference.2.len()],&reference.2,1.0);
    assert!(actual.1[reference.1.len()..].iter().all(|&value|value==0.0),"empty source rows must read out as zero");
    assert!(actual.2[reference.2.len()..].iter().all(|&value|value==0.0),"inactive relay documents must be zero");
    for ((name,actual),(expected_name,expected)) in actual.3.iter().zip(&reference.3) {
        assert_eq!(name,expected_name);
        assert_close(name,actual,expected,1.0);
        assert!(actual.iter().any(|&value|value!=0.0),"{name} must retain real-data gradient");
    }
    let table_gradient=&actual.3[0].1;
    for id in [0,10,11,12,13,14,15,16] {
        assert!(table_gradient[id*3..id*3+3].iter().all(|&value|value==0.0),
            "source IDs present only in padding cannot train vocabulary row {id}");
    }
}

/// Actual A5 source encoder with nontrivial HOLA history in every K block.
/// The shorter logical span keeps this gate small while crossing multiple cache
/// boundaries at different packed offsets; logical256 visibility has separate layer coverage.
fn kron_hola_encoder_gate(device: burn::prelude::Device) {
    use super::parameter_gradients;
    use crate::OperatorKind;
    let config = EncoderConfig::new()
        .with_max_tokens(10)
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(23).with_embedding_dim(8))
        .with_backbone(BackboneConfig::new()
            .with_lngram(LngramConfig::new().with_routes(2).with_bits_per_route(2).with_memory_dim(2)
                .with_table_initializer(Initializer::Normal { mean: 0.0, std: 0.2 }))
            .with_kron_hola(dre_kron_hola::BidirKronHolaConfig::new().with_local_span(3).with_cache_capacity(2))
            .with_shared_operator_settings());
    let encoder = config.init(&device).unwrap();
    assert_eq!(encoder.backbone.schedule().iter().filter(|&&kind| kind==OperatorKind::KronHola).count(),5);
    let packed_ids = ids_tensor(&[1,2,3,4,5,6,7,8,9,22], [1,10], &device);
    let separate_ids = ids_tensor(&[1,2,3,4,5,22,22,22,22,22,6,7,8,9,22,22,22,22,22,22], [2,10], &device);
    let before = host_ids(&packed_ids);
    let packed_layout = layout(vec![vec![5,4]],10,&device);
    let separate_layout = layout(vec![vec![5],vec![4]],10,&device);
    let packed = encoder.forward(&packed_ids,&packed_layout);
    let separate = encoder.forward(&separate_ids,&separate_layout);
    assert_eq!(host_ids(&packed_ids),before,"Kron/HOLA cannot mutate known source IDs");
    for (name,a,b) in [("early",packed.h_early.clone(),separate.h_early),
        ("final",packed.h_final.clone(),separate.h_final)] {
        let a=host(a); let b=host(b);
        assert_close(&format!("Kron A5 {name} first document"),&a[..5*512],&b[..5*512],1.0);
        assert_close(&format!("Kron A5 {name} offset document"),&a[5*512..9*512],&b[10*512..14*512],1.0);
        assert!(a[9*512..].iter().all(|&x|x==0.0));
        assert!(b[5*512..10*512].iter().chain(&b[14*512..]).all(|&x|x==0.0));
    }
    let changed_ids=ids_tensor(&[10,11,12,13,14,6,7,8,9,22],[1,10],&device);
    let changed=encoder.forward(&changed_ids,&packed_layout);
    let reference=host(packed.h_final.clone());
    let changed=host(changed.h_final);
    assert!(reference[..5*512].iter().zip(&changed[..5*512]).any(|(a,b)|(a-b).abs()>1e-6));
    assert_close("source encoder cannot leak changed document into neighbor",
        &changed[5*512..9*512],&reference[5*512..9*512],1.0);
    let upstream: Vec<_>=(0..10*512).map(|i|((i*7+1) as f64*0.031).sin()).collect();
    let loss=(packed.h_early*tensor(&upstream,[1,10,512],&device)).sum()
        +(packed.h_final*tensor(&upstream,[1,10,512],&device)).sum();
    let gradients=parameter_gradients(&encoder,&loss.backward());
    for (index,kind) in encoder.backbone.schedule().iter().enumerate() {
        if *kind!=OperatorKind::KronHola {continue;}
        for direction in ["forward","reverse"] {
            for leaf in ["cache.q_norm.gamma","cache.k_norm.gamma","cache.gate","cache.sink","q_conv","erase.bias","write.bias"] {
                let path=format!("backbone.stages.{index}.operator.KronHolaBidir.{direction}.{leaf}");
                let gradient=gradients.iter().find(|g|g.path==path).unwrap_or_else(||panic!("missing {path}"));
                let (norm,zero)=gradient.norm.unwrap_or_else(||panic!("disconnected {path}"));
                assert!(norm.is_finite() && !zero,"{path} must receive a live actual-encoder gradient");
            }
        }
    }
}

#[test]
fn kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu() {
    kron_hola_encoder_gate(burn::prelude::Device::ndarray().autodiff());
}

#[test]
#[ignore = "requires DRE_TEST_GPU=1 and a supported GPU"]
fn kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    kron_hola_encoder_gate(gpu_device().autodiff());
}
