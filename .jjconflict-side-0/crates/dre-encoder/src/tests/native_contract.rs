//! Native configuration descriptors, distinct parameter IDs and packed record round trips.

use std::collections::{BTreeMap, BTreeSet};

use burn::config::Config;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};

use crate::{BackboneConfig, BlockOperatorConfig, EncoderConfig,
    EncoderConfigError, FactorizedEmbeddingConfig, a5_schedule};

fn config() -> EncoderConfig {
    EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(29).with_embedding_dim(16))
        .with_backbone(BackboneConfig::new()
            .with_lngram(dre_lngram::LngramConfig::new().with_routes(2).with_bits_per_route(2).with_memory_dim(2))
            .with_wavelet(dre_wavelet::WaveletDynConfig::new().with_levels(1).with_groups(2))
            .with_shared_operator_settings())
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}


fn close(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let mut equal_bits = 0;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_finite() && expected.is_finite(), "{name}[{index}] nonfinite");
        assert!((actual - expected).abs() <= 1e-6 + 1e-5 * expected.abs(), "{name}[{index}]: {actual} != {expected}");
        equal_bits += usize::from(actual.to_bits() == expected.to_bits());
    }
    println!("{name}: {equal_bits}/{} bit-equal FP32 elements", actual.len());
}

#[test]
fn native_configs_round_trip_explicit_mixed_dimensions() {
    let native = config();
    assert_eq!(native.backbone.schedule, a5_schedule());
    let json = native.to_string();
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
    let mut invalid = native.clone();
    invalid.backbone.block_configs = None;
    assert_eq!(invalid.validate().unwrap_err(), EncoderConfigError::MissingBlockConfigs);
    let mut invalid = native.clone();
    invalid.backbone.block_configs.as_mut().unwrap().pop();
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockConfigCount { .. })));
    let mut invalid = native.clone();
    invalid.backbone.block_configs.as_mut().unwrap().swap(0, 1);
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockKind { block: 0, .. })));
    for (index, dimension) in [(4, 2048), (19, 1024)] {
        let mut invalid = native.clone();
        invalid.backbone.block_configs.as_mut().unwrap()[index] = BlockOperatorConfig::SwiGlu(crate::SwiGluStageConfig::new().with_d_ff(dimension));
        assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockDimension { field: "d_ff", .. })));
    }
    let mut invalid = native.clone();
    invalid.backbone.block_configs.as_mut().unwrap()[10] = BlockOperatorConfig::KronHolaBidir(dre_kron_hola::BidirKronHolaConfig::new().with_heads(8));
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::BlockDimension { field: "heads", .. })));
    let mut invalid = native.clone();
    invalid.backbone.schedule.swap(10, 11);
    assert!(matches!(invalid.validate(), Err(EncoderConfigError::Schedule(_))));
}

#[derive(Default)]
struct Parameters {
    path: Vec<String>,
    tensors: BTreeMap<String, (ParamId, Vec<usize>, Vec<f32>)>,
}
impl ModuleVisitor for Parameters {
    fn enter_module(&mut self, name: &str, _: &str) { self.path.push(name.into()); }
    fn exit_module(&mut self, _: &str, _: &str) { self.path.pop(); }
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        self.tensors.insert(self.path.join("."), (parameter.id, parameter.lazy_shape().to_vec(), values(parameter.val())));
    }
}
fn parameters(module: &impl Module) -> Parameters {
    let mut parameters = Parameters::default();
    module.visit(&mut parameters);
    parameters
}

#[test]
fn native_parameters_have_distinct_ids_and_survive_record_reload() {
    let device = Device::ndarray();
    let config = config();
    let encoder = config.init(&device).unwrap();
    let before = parameters(&encoder);
    let restored = config.init(&device).unwrap().load_record(encoder.into_record());
    assert_eq!(restored.backbone.schedule(), a5_schedule());
    let after = parameters(&restored);
    let mut all_ids = BTreeSet::new();
    for (id, _, _) in after.tensors.values() { assert!(all_ids.insert(id.val()), "duplicate parameter ID"); }
    assert_eq!(before.tensors, after.tensors, "record reload preserves paths, shapes, IDs and values");
}

#[test]
fn native_encoder_banks_and_relays_round_trip_on_packed_documents() {
    let device = Device::ndarray();
    let config = config();
    let encoder = config.init(&device).unwrap();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 2], vec![3]], 5).with_document_padding(4), &device);
    let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![1i32, 4, 9, 12, 0, 2, 7, 13, 0, 0], [2, 5]), &device);
    let output = encoder.forward(&ids, &layout);
    assert!(values(output.h_final.clone()).iter().any(|v| v.abs() > 0.01), "nondegenerate source fixture");
    assert!(values(output.relays_final.clone()).iter().any(|v| v.abs() > 0.01), "nondegenerate relay fixture");
    let restored = config.init(&device).unwrap().load_record(encoder.into_record());
    let actual = restored.forward(&ids, &layout);
    close("record H_early", &values(actual.h_early), &values(output.h_early));
    close("record H_final", &values(actual.h_final), &values(output.h_final));
    close("record relays", &values(actual.relays_final), &values(output.relays_final));
}

