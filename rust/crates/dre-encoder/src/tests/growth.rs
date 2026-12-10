//! A5 config: legacy A4 configs load strictly and grow to the A5 schedule and block descriptors.

use burn::config::Config;

use crate::{Backbone15Config, BlockOperatorConfig, EncoderConfig, EncoderConfigError, FactorizedEmbeddingConfig,
    a5_schedule, spec_schedule};

fn config() -> EncoderConfig {
    EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(29).with_embedding_dim(16))
        .with_backbone(Backbone15Config::new()
            .with_lngram(dre_lngram::LngramConfig::new().with_routes(2).with_bits_per_route(2).with_memory_dim(2))
            .with_wavelet(dre_wavelet::WaveletDynConfig::new().with_levels(1).with_groups(2)))
}

#[test]
fn a5_growth_configs_load_a4_strictly_and_round_trip_mixed_dimensions() {
    let original = config();
    // Real pre-A5 configs have no descriptor field; Option deserialization keeps them A4.
    let mut legacy: serde_json::Value = serde_json::from_str(&original.to_string()).unwrap();
    legacy["backbone"].as_object_mut().unwrap().remove("block_configs");
    let loaded = EncoderConfig::load_binary(serde_json::to_string(&legacy).unwrap().as_bytes()).unwrap();
    assert_eq!(loaded.backbone.schedule, spec_schedule());
    assert!(loaded.backbone.block_configs.is_none());
    loaded.validate().unwrap();
    let grown = loaded.grow_a4().unwrap();
    assert_eq!(grown.backbone.schedule, a5_schedule());
    let json = grown.to_string();
    let round_trip = EncoderConfig::load_binary(json.as_bytes()).unwrap();
    assert_eq!(round_trip.to_string(), json);
    round_trip.validate().unwrap();
    let blocks = round_trip.backbone.block_configs.as_ref().unwrap();
    assert_eq!(blocks.len(), 20);
    for &index in &[4, 9, 16, 19] {
        match &blocks[index] {
            BlockOperatorConfig::SwiGlu(config) => assert_eq!(config.d_ff, if index == 19 { 2048 } else { 1024 }),
            _ => panic!("missing SwiGLU at {index}"),
        }
    }
    for &index in &[3, 8, 10, 15, 17] {
        match &blocks[index] {
            BlockOperatorConfig::KronHolaBidir(config) => assert_eq!((config.d_model, config.heads, config.key_dim, config.value_dim), (512, 4, 32, 64)),
            _ => panic!("missing KronLSTM + HOLA at {index}"),
        }
    }
    let mut invalid = grown.clone();
    invalid.backbone.block_configs = None;
    assert_eq!(invalid.validate().unwrap_err(), EncoderConfigError::MissingBlockConfigs);
    let mut invalid = grown.clone();
    invalid.backbone.block_configs.as_mut().unwrap().pop();
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockConfigCount { .. })));
    let mut invalid = grown.clone();
    invalid.backbone.block_configs.as_mut().unwrap().swap(0, 1);
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockKind { block: 0, .. })));
    for (index, dimension) in [(4, 2048), (19, 1024)] {
        let mut invalid = grown.clone();
        invalid.backbone.block_configs.as_mut().unwrap()[index] = BlockOperatorConfig::SwiGlu(crate::SwiGluStageConfig::new().with_d_ff(dimension));
        assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockDimension { field: "d_ff", .. })));
    }
    let mut invalid = grown.clone();
    invalid.backbone.block_configs.as_mut().unwrap()[10] = BlockOperatorConfig::KronHolaBidir(dre_kron_hola::BidirKronHolaConfig::new().with_heads(8));
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockDimension { field: "heads", .. })));
    let mut invalid = grown.clone();
    invalid.backbone.schedule.swap(10, 11);
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::Schedule(_))));
    assert!(grown.grow_a4().is_err(), "native A5 cannot be interpreted as an A4 source");
}
