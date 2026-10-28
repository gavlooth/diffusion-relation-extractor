//! `config_contract` (PLAN §7): every spec §0 baseline dimension and §13 YAML value that the encoder owns is the
//! default of [`EncoderConfig`], and the configuration survives a JSON round trip.

use burn::config::Config;
use dre_lngram::SurrogateGradient;
use dre_ohc::{ROTATION_LOGITS, STREAMS};

use crate::{EARLY_BANK_STAGE, EncoderConfig, FINAL_BANK_STAGE, OperatorKind, STAGE_COUNT};

#[test]
fn config_contract_defaults_are_spec_values() {
    let config = EncoderConfig::new();
    let schedule = config.validate().expect("the default configuration is valid");

    // text (§13) and §0 `V`, `d_emb`, `d`.
    assert_eq!(config.max_tokens, 4096);
    assert_eq!(config.embedding.vocab_size, 131072);
    assert_eq!(config.embedding.embedding_dim, 256);
    assert_eq!(config.embedding.d_model, 512);
    assert_eq!(config.stream_init.d_model, 512);

    // backbone (§13): 15 stages, schedule, 4 oHC streams, quaternion-pair SO(4) mixer, RMSNorm read.
    let backbone = &config.backbone;
    assert_eq!(backbone.d_model, 512);
    assert_eq!(STAGE_COUNT, 15);
    assert_eq!(backbone.schedule.len(), 15);
    let names: Vec<&str> = backbone.schedule.iter().map(|kind| kind.name()).collect();
    let spec_names = [
        "local", "wavelet", "lngram", "gdn2_bidir", "swiglu",
        "local_global_relay_sparse", "wavelet", "lngram", "gdn2_bidir", "swiglu",
        "local_global_relay_sparse", "wavelet", "lngram", "gdn2_bidir", "swiglu",
    ];
    assert_eq!(names, spec_names);
    assert_eq!(schedule.letters(), "LWNDFHWNDFHWNDF");
    assert_eq!(STREAMS, 4, "residual_streams");
    assert_eq!(ROTATION_LOGITS, 8, "hyperconnections: oHC_SO4 (two unit quaternions from 8 logits)");
    assert_eq!(backbone.ohc.d_model, 512);
    assert_eq!(backbone.readout.d_model, 512);

    // local_attention: {heads: 8, head_dim: 64, radius_each_side: 128}
    assert_eq!(backbone.local_attention.heads, 8);
    assert_eq!(backbone.local_attention.head_dim, 64);
    assert_eq!(backbone.local_attention.radius, 128);
    assert_eq!(backbone.local_attention.d, 512);
    assert_eq!(backbone.relay_attention.heads, 8);
    assert_eq!(backbone.relay_attention.head_dim, 64);
    assert_eq!(backbone.relay_attention.radius, 128);
    assert_eq!(backbone.relay_attention.d, 512);
    assert_eq!(backbone.relay_init.relay_slots, 16);
    assert_eq!(backbone.relay_init.d_model, 512);

    // wavelet: {levels: 4, bands: 5, gate_groups: 8, gates: sigmoid, filter_family: db10, filter_taps: 20,
    //           transform: undecimated}; each group spans 64 channels (§0 `g_wave`).
    assert_eq!(backbone.wavelet.levels, 4);
    assert_eq!(backbone.wavelet.levels + 1, 5);
    assert_eq!(backbone.wavelet.groups, 8);
    assert_eq!(backbone.wavelet.d_model / backbone.wavelet.groups, 64);
    assert_eq!(dre_wavelet::SCALE_GATE_ACTIVATION, "sigmoid");
    assert_eq!(dre_wavelet::FILTER_TAPS, 20);
    assert_eq!(dre_wavelet::DB10_LOW_PASS.len(), 20);
    assert_eq!(dre_wavelet::TRANSFORM, "undecimated");

    // lngram: {modules: 3, orders: [2, 3], discretizer_bits: 256, bits_per_route: 4, routes: 64,
    //          symbol_alphabet: 16, vector_dim_per_table_row: 8, tables_per_order_per_module: 1,
    //          training_gradient: surrogate}
    let lngram = &backbone.lngram;
    assert_eq!(schedule.count(OperatorKind::Lngram), 3);
    assert_eq!(lngram.orders, vec![2, 3]);
    assert_eq!(lngram.routes * lngram.bits_per_route, 256);
    assert_eq!(lngram.bits_per_route, 4);
    assert_eq!(lngram.routes, 64);
    assert_eq!(lngram.alphabet(), 16);
    assert_eq!(lngram.memory_dim, 8);
    assert_eq!(lngram.table_rows(2), 64 * 16 * 16);
    assert_eq!(lngram.table_rows(3), 64 * 16 * 16 * 16);
    assert_eq!(lngram.surrogate, SurrogateGradient::OneBit, "surrogate gradient (one-bit counterfactual)");
    assert_eq!(lngram.d_model, 512);

    // gdn2: {bidirectional: true, heads_per_direction: 4, key_dim: 32, value_dim: 64}; the bidirectional
    // structure and the separate decay / erase / write gates are checked on the built module in
    // `backbone_contract`.
    assert_eq!(backbone.gdn2.heads, 4);
    assert_eq!(backbone.gdn2.key_dim, 32);
    assert_eq!(backbone.gdn2.value_dim, 64);
    assert_eq!(backbone.gdn2.d_model, 512);

    // swiglu: {count: 3, intermediate_dim: 1024}
    assert_eq!(schedule.count(OperatorKind::SwiGlu), 3);
    assert_eq!(backbone.swiglu.d_ff, 1024);
    assert_eq!(backbone.swiglu.d_model, 512);

    // denoiser.cache_early_bank_at_stage: 5, cache_final_bank_at_stage: 15
    assert_eq!(EARLY_BANK_STAGE, 5);
    assert_eq!(FINAL_BANK_STAGE, 15);
}

#[test]
fn config_contract_json_round_trip() {
    let config = EncoderConfig::new();
    let json = config.to_string();
    let loaded = EncoderConfig::load_binary(json.as_bytes()).expect("the configuration parses back");
    assert_eq!(loaded.to_string(), json);
    assert_eq!(loaded.backbone.schedule, config.backbone.schedule);
    loaded.validate().expect("the loaded configuration is valid");
}
