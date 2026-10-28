//! `backbone_contract`: corrected 15-stage schedule, 16 persistent relay slots, 3 Lngram, 3 SwiGLU, no extra FFN,
//! four-stream oHC, source-only banks and parameter subtotals.

use burn::prelude::*;
use dre_core::gpu_device;
use dre_ohc::STREAMS;

use super::{Rng, assert_close, host, layout, random_ids};
use crate::{
    EARLY_BANK_STAGE, EncoderConfig, FINAL_BANK_STAGE, OperatorKind, StageOperator, module_count, parameter_shapes,
};

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn backbone_contract_default_encoder() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let config = EncoderConfig::new();
    let encoder = config.init(&device).expect("default configuration");
    let backbone = &encoder.backbone;
    let d = 512;

    // Stage count and schedule.
    assert_eq!(backbone.stages.len(), 15);
    let letters: String = backbone.schedule().iter().map(|kind| kind.letter()).collect();
    assert_eq!(letters, "LWNKFHWNKFHWNKF");

    // Module counts on the built module tree (independent of the schedule list).
    for (type_name, count) in [
        ("Lngram", 3),
        ("SwiGlu", 3),
        ("SwiGluStage", 3),
        ("LocalAttention", 1),
        ("LocalGlobalRelayAttention", 2),
        ("WaveletDyn", 3),
        ("BidirKronHola", 3),
        ("OhcStage", 15),
        ("OhcReadout", 2),
        ("StreamInit", 1),
        ("RelayStreamInit", 1),
        ("BackboneStage", 15),
    ] {
        assert_eq!(module_count(&encoder, type_name), count, "count_modules({type_name})");
    }

    // d = 512 in every stage.
    for stage in &backbone.stages {
        assert_eq!(stage.ohc.d_model, d);
    }

    // No hidden FFN: outside the three SwiGLU stages no parameter has the d_ff = 1024 axis.
    let d_ff = config.backbone.swiglu.d_ff;
    let shapes = parameter_shapes(&encoder);
    for parameter in &shapes {
        if !parameter.path.contains(".operator.SwiGlu.") {
            assert!(!parameter.shape.contains(&d_ff), "{} has an FFN-sized axis {:?}", parameter.path, parameter.shape);
        }
    }

    // Kron channel decay and affine scalar erase/write gates are independent per direction.
    for (index, stage) in backbone.stages.iter().enumerate() {
        if let StageOperator::KronHolaBidir(_) = stage.operator {
            for direction in ["forward", "reverse"] {
                for gate in ["decay", "erase", "write"] {
                    let path = format!("backbone.stages.{index}.operator.KronHolaBidir.{direction}.{gate}.weight");
                    let shape = &shapes.iter().find(|p| p.path == path).unwrap_or_else(|| panic!("{path} missing")).shape;
                    let width = if gate == "decay" { 4 * 32 } else { 4 };
                    assert_eq!(shape.last(), Some(&width), "{path}: Kron gate width");
                }
            }
        }
    }

    // Forward at small T: 4 streams of width 512 after every stage, banks after stages 5 and 15.
    let mut rng = Rng(31);
    let (batch, tokens) = (2, 24);
    let layout = layout(vec![vec![10, 9], vec![16]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, config.embedding.vocab_size, &device);
    let mut observed = Vec::new();
    let mut kept = Vec::new();
    let output = encoder.forward_observed(&ids, &layout, |index, streams| {
        observed.push((index, streams.dims()));
        if [EARLY_BANK_STAGE - 1, EARLY_BANK_STAGE, EARLY_BANK_STAGE + 1, FINAL_BANK_STAGE].contains(&index) {
            kept.push(streams.clone());
        }
    });
    let expected: Vec<(usize, [usize; 4])> = (0..=15).map(|index| (index, [batch, tokens, STREAMS, d])).collect();
    assert_eq!(observed, expected);
    assert_eq!(output.h_early.dims(), [batch, tokens, d]);
    assert_eq!(output.h_final.dims(), [batch, tokens, d]);
    assert_eq!(output.relays_final.dims(), [3, 16, STREAMS, d]);

    let h_early = host(output.h_early);
    let h_final = host(output.h_final);
    let readout_early = |streams: &Tensor<4>| host(backbone.early_readout.readout(streams.clone()));
    assert_close("H_early = readout after stage 5", &h_early, &readout_early(&kept[1]), 1.0);
    assert_close(
        "H_final = readout after stage 15",
        &h_final,
        &host(backbone.final_readout.readout(kept[3].clone())),
        1.0,
    );
    for (neighbour, streams) in [(EARLY_BANK_STAGE - 1, &kept[0]), (EARLY_BANK_STAGE + 1, &kept[2])] {
        let other = readout_early(streams);
        let difference = h_early.iter().zip(&other).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("max |H_early − readout after stage {neighbour}| = {difference:.3e}");
        assert!(difference > 1e-3, "the early bank must be the stage-5 readout, not stage {neighbour}");
    }

    let valid = host(layout.valid.clone());
    for (name, bank) in [("H_early", &h_early), ("H_final", &h_final)] {
        assert!(bank.iter().all(|v| v.is_finite()), "{name} is finite");
        for position in (0..batch * tokens).filter(|&p| valid[p] == 0.0) {
            assert!(bank[position * d..][..d].iter().all(|&v| v == 0.0), "{name} padded position {position} is 0");
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn actual_backbone_hybrid_stages_preserve_relays_and_propagate_two_hop_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let encoder = EncoderConfig::new().init(&device).expect("default configuration");
    let backbone = &encoder.backbone;
    let tokens = 6usize;
    let layout = layout(vec![vec![tokens]], tokens, &device);
    let source = Tensor::<4>::from_data(
        TensorData::new(
            (0..tokens * STREAMS * 512).map(|i| ((i * 13 + 3) as f32 * 0.0017).sin()).collect(),
            [1, tokens, STREAMS, 512],
        ),
        &device,
    );
    let relay_init = backbone.relay_init.forward(1);
    let (streams, relay_after_six) =
        backbone.stages[5].forward_with_relays(source, relay_init.clone(), &layout);
    let stage_six_streams = streams;
    let mut streams = stage_six_streams.clone().detach();
    let captured_relay = relay_after_six.clone().detach().require_grad();
    let mut relays = captured_relay.clone();
    for stage in &backbone.stages[6..10] {
        let previous = relays.clone().into_data().try_to_vec::<f32>().unwrap();
        (streams, relays) = stage.forward_with_relays(streams, relays, &layout);
        let current = relays.clone().into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(current, previous, "stages 7–10 must preserve relay state exactly");
    }
    let (streams, _) = backbone.stages[10].forward_with_relays(streams, relays, &layout);
    let stream_weights = Tensor::<4>::from_data(
        TensorData::new(
            (0..tokens * STREAMS * 512).map(|i| ((i * 7 + 11) as f32 * 0.0031).cos()).collect(),
            [1, tokens, STREAMS, 512],
        ),
        &device,
    );
    // A relay-output loss could reach the captured state through the sidecar's residual
    // path even if stage 11 stopped reading relays into source outputs.
    let state_gradients = (streams * stream_weights.clone()).sum().backward();
    device.sync().unwrap();
    let state_gradient = captured_relay.grad(&state_gradients)
        .expect("stage-11 source-only loss reaches the detached stage-6 relay state");
    let state_gradient = state_gradient.into_data().try_to_vec::<f32>().unwrap();
    assert!(state_gradient.iter().all(|value| value.is_finite()), "stage-6 relay gradient is finite");
    assert!(state_gradient.iter().any(|value| value.abs() > 1e-10), "stage-11 source outputs depend on stage-6 relays");

    // Cut the stage-6 source path in this branch too: initialization gradients must
    // travel through the preserved relay graph, not stage-6 source outputs.
    let mut init_streams = stage_six_streams.detach();
    let mut init_relays = relay_after_six;
    for stage in &backbone.stages[6..10] {
        (init_streams, init_relays) = stage.forward_with_relays(init_streams, init_relays, &layout);
    }
    let (init_streams, _) = backbone.stages[10].forward_with_relays(init_streams, init_relays, &layout);
    let init_gradients = (init_streams * stream_weights).sum().backward();
    device.sync().unwrap();
    let initialization_gradient = backbone.relay_init.relay_vectors.val().grad(&init_gradients)
        .expect("stage-11 source-only loss reaches learned relay initialization through the relay sidecar");
    let initialization_gradient = initialization_gradient.into_data().try_to_vec::<f32>().unwrap();
    assert!(initialization_gradient.iter().all(|value| value.is_finite()), "relay initialization gradient is finite");
    assert!(initialization_gradient.iter().any(|value| value.abs() > 1e-10), "source-only loss trains relay initialization");
}

/// Spec §12.1 grounded arithmetic, recomputed from the built default encoder.
#[test]
fn backbone_contract_spec_parameter_subtotals() {
    let device = Device::ndarray();
    let encoder = EncoderConfig::new().init(&device).expect("default configuration");
    let counts = encoder.parameter_counts();
    let shapes = parameter_shapes(&encoder);
    let sum = |keep: &dyn Fn(&str) -> bool| -> usize {
        shapes.iter().filter(|p| keep(&p.path)).map(|p| p.count()).sum()
    };

    let embedding = counts.token_table + counts.token_projection;
    assert_eq!(embedding, 131072 * 256 + 256 * 512, "factorized vocabulary table + projection (33.69M)");

    let swiglu = counts.operator_total(OperatorKind::SwiGlu);
    assert_eq!(swiglu, 3 * 3 * 512 * 1024, "three SwiGLUs (4.72M)");

    let attention = sum(&|path| path.contains(".operator.LocalAttention.") && path.ends_with(".weight"));
    assert_eq!(attention, 4 * 512 * 512, "stage-1 local projections");
    assert_eq!(counts.operator_total(OperatorKind::LocalAttention), attention + 4 * 512, "plus projection biases");
    let relay_attention = sum(&|path| path.contains(".operator.LocalGlobalRelaySparse.") && path.ends_with(".weight"));
    assert_eq!(relay_attention, (8 + 6) * 512 * 512, "intermediate full hybrid plus terminal source-only hybrid");
    assert_eq!(counts.operator_total(OperatorKind::LocalGlobalRelaySparse), relay_attention + (8 + 6) * 512, "plus projection biases");

    let wavelet = sum(&|path| path.contains(".operator.Wavelet.") && path.ends_with(".weight"));
    assert_eq!(wavelet, 3 * (3 * 512 * 512 + 5 * 8 * 512), "three WNet-Dyn projections/gates (2.42M)");
    assert_eq!(counts.operator_total(OperatorKind::Wavelet), wavelet + 3 * 5 * 8, "plus the gate biases");

    let tables = sum(&|path| path.contains(".operator.Lngram.tables."));
    assert_eq!(tables, 3 * (64 * 16 * 16 * 8 + 64 * 16 * 16 * 16 * 8), "three Lngram lookup tables (6.68M)");

    let discretizers = sum(&|path| path.contains(".operator.Lngram.discretizer.weight"));
    assert_eq!(discretizers, 3 * 512 * 256, "three Lngram discretizers (0.39M)");

    // The denoiser's two global cross-attentions remain separate from encoder relay attention.
    let known = embedding + swiglu + attention + relay_attention + counts.relay_init + wavelet + tables + discretizers;
    let global_reads = 2 * 4 * 512 * 512;
    assert_eq!(known + global_reads, 54_730_752);
    assert_eq!(((known + global_reads) as f64 / 1e4).round() / 100.0, 54.73);

    print!("{counts}");
    println!("spec §12.1 known subtotal inside the encoder: {known}");
    println!(
        "not in the spec subtotals: Lngram readouts/norms {}, KronLSTM + HOLA {}, oHC {}, attention projection biases {}",
        counts.operator_total(OperatorKind::Lngram) - tables - discretizers,
        counts.operator_total(OperatorKind::KronHola),
        counts.ohc_total(),
        counts.operator_total(OperatorKind::LocalAttention) - attention
            + counts.operator_total(OperatorKind::LocalGlobalRelaySparse) - relay_attention,
    );
    assert_eq!(counts.total(), encoder.num_params());
}
