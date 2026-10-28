//! A5 config, tensor/ID remapping, FP32 identity and initially learnable inserted blocks.

use std::collections::{BTreeMap, BTreeSet};

use burn::config::Config;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};

use crate::{A4_TO_A5_BLOCKS, A5_NEW_BLOCKS, Backbone15Config, BlockOperatorConfig, EncoderConfig,
    EncoderConfigError, FactorizedEmbeddingConfig, OperatorKind, StageOperator, a4_to_a5_parameter_path,
    a5_schedule, parameter_shapes, spec_schedule};

fn config() -> EncoderConfig {
    EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(29).with_embedding_dim(16))
        .with_backbone(Backbone15Config::new()
            .with_lngram(dre_lngram::LngramConfig::new().with_routes(2).with_bits_per_route(2).with_memory_dim(2))
            .with_wavelet(dre_wavelet::WaveletDynConfig::new().with_levels(1).with_groups(2)))
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn signal<const D: usize>(shape: [usize; D], offset: usize, device: &Device) -> Tensor<D> {
    let data = (0..shape.iter().product()).map(|index| {
        (((index * 17 + offset) as f32 * 0.013).sin() + ((index * 3 + offset) as f32 * 0.021).cos()) * 0.19
    }).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(data, shape), device)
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
fn a5_growth_preserves_original_tensors_ids_and_copies_nearest_compatible_operators() {
    let device = Device::ndarray();
    let config = config();
    let original = config.init(&device).unwrap();
    let before = parameters(&original);
    let (grown, inventory) = original.grow_a4(&config, &device).unwrap();
    assert_eq!(grown.backbone.schedule(), a5_schedule());
    let after = parameters(&grown);
    assert_eq!(inventory.retained.len(), before.tensors.len());
    let mut all_ids = BTreeSet::new();
    for (id, _, _) in after.tensors.values() { assert!(all_ids.insert(id.val()), "duplicate parameter ID"); }
    for retained in &inventory.retained {
        assert_eq!(a4_to_a5_parameter_path(&retained.old_path).unwrap(), retained.new_path);
        let old = &before.tensors[&retained.old_path];
        let new = &after.tensors[&retained.new_path];
        assert_eq!(old, new, "import changed {}", retained.old_path);
        assert_eq!(old.0, retained.id);
    }
    let old_ids: BTreeSet<_> = before.tensors.values().map(|entry| entry.0.val()).collect();
    assert_eq!(inventory.retained.len() + inventory.initialized.len(), after.tensors.len());
    for initialized in &inventory.initialized {
        assert!(!old_ids.contains(&initialized.id.val()), "new parameter reused A4 ID");
        assert_eq!(after.tensors[&initialized.path].0, initialized.id);
        if let Some(donor) = &initialized.copied_from {
            let old = &before.tensors[donor];
            let new = &after.tensors[&initialized.path];
            assert_eq!(old.1, new.1);
            assert_eq!(old.2, new.2, "copied operator value differs from {donor}");
        }
    }
    for (new, old) in [(10, 8), (11, 10), (17, 13), (18, 10)] {
        let source = format!("backbone.stages.{old}.operator.");
        let destination = format!("backbone.stages.{new}.operator.");
        let copied: Vec<_> = inventory.initialized.iter().filter(|p| p.path.starts_with(&destination)).collect();
        assert!(!copied.is_empty());
        assert!(copied.iter().all(|p| {
            let donor = p.copied_from.as_ref().unwrap();
            donor.starts_with(&source) || (new == 11 && donor.starts_with("backbone.stages.5.operator.LocalGlobalRelaySparse.relay_"))
        }));
    }
    for index in A5_NEW_BLOCKS {
        let wrapper = &grown.backbone.stages[index].ohc;
        assert_eq!(values(wrapper.write_scale.val()), vec![0.0]);
        assert!(values(wrapper.mix_bias.val()).iter().all(|&value| value == 0.0));
        assert!(values(wrapper.gate_projection.weight.val().narrow(1, 8, 8)).iter().all(|&value| value == 0.0));
        assert!(values(wrapper.gate_projection.weight.val().narrow(1, 0, 8)).iter().any(|&value| value != 0.0));
        assert_eq!(wrapper.mix_scale, 0.01);
    }
    assert!(matches!(grown.backbone.stages[0].operator, StageOperator::LocalAttention(_)));
    let widths: Vec<_> = parameter_shapes(&grown).into_iter().filter(|parameter| parameter.path.ends_with("SwiGlu.output.weight")).map(|parameter| parameter.shape[0]).collect();
    assert_eq!(widths, vec![1024, 1024, 1024, 2048]);
    assert_eq!(a4_to_a5_parameter_path("backbone.stages.15.ohc.write_scale"), None);
    assert_eq!(grown.backbone.stages.iter().filter(|block| block.operator.kind() == OperatorKind::Lngram).count(), 3);
}

#[test]
fn a5_growth_encoder_banks_streams_and_relays_match_a4_on_packed_documents() {
    let device = Device::ndarray();
    let config = config();
    let original = config.init(&device).unwrap();
    let (grown, _) = original.clone().grow_a4(&config, &device).unwrap();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 2], vec![3]], 5).with_document_padding(4), &device);
    let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![1i32, 4, 9, 12, 0, 2, 7, 13, 0, 0], [2, 5]), &device);
    let mut before = Vec::new();
    let a4 = original.forward_observed(&ids, &layout, |_, streams| before.push(values(streams.clone())));
    let mut after = Vec::new();
    let a5 = grown.forward_observed(&ids, &layout, |_, streams| after.push(values(streams.clone())));
    assert_eq!(before.len(), 16);
    assert_eq!(after.len(), 21);
    close("stream initialization", &after[0], &before[0]);
    for (old, &new) in A4_TO_A5_BLOCKS.iter().enumerate() { close(&format!("original block {} -> {}", old + 1, new + 1), &after[new + 1], &before[old + 1]); }
    for index in A5_NEW_BLOCKS {
        let actual = &after[index + 1];
        let expected = &after[index];
        assert_eq!(actual.len(), expected.len());
        for (element, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(actual.is_finite() && expected.is_finite());
            assert!(
                actual.to_bits() == expected.to_bits() || (actual == 0.0 && expected == 0.0),
                "inserted block {} element {element}: {actual} != {expected}", index + 1
            );
        }
    }
    close("H_early", &values(a5.h_early), &values(a4.h_early));
    let expected_final = values(a5.h_final.clone());
    close("H_final", &values(a5.h_final.clone()), &values(a4.h_final));
    // A5's former terminal hybrid now updates relays for a later source consumer. Only
    // source banks, not the task-unused terminal sidecar, are function-preserved by growth.
    assert_eq!(a5.relays_final.dims(), a4.relays_final.dims());
    assert!(values(a5.h_final).iter().any(|v| v.abs() > 0.01), "nondegenerate source fixture");
    assert!(values(a5.relays_final).iter().any(|v| v.abs() > 0.01), "nondegenerate relay fixture");
    let restored = config.grow_a4().unwrap().init(&device).unwrap().load_record(grown.into_record());
    let output = restored.forward(&ids, &layout);
    close("record round-trip", &values(output.h_final), &expected_final);
}

#[test]
fn a5_growth_new_write_and_mixer_parameters_learn_first_then_operator_parameters() {
    let device = Device::ndarray().autodiff();
    let config = config();
    let (mut grown, _) = config.init(&device).unwrap().grow_a4(&config, &device).unwrap();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], 4).with_document_padding(3), &device);
    let streams = signal([1, 4, 4, 512], 11, &device);
    let relays = signal([3, 16, 4, 512], 29, &device);
    for index in A5_NEW_BLOCKS {
        let block = &mut grown.backbone.stages[index];
        let loss = |block: &crate::BackboneStage| {
            let (source, _) = block.forward_with_relays(streams.clone(), relays.clone(), &layout);
            (source * signal([1, 4, 4, 512], 43, &device)).sum()
        };
        let grads = loss(block).backward();
        let gamma = values(block.ohc.write_scale.val().grad(&grads).unwrap());
        assert!(gamma.iter().all(|v| v.is_finite()) && gamma.iter().any(|&v| v != 0.0), "block {} write-scale gradient", index + 1);
        let mixer = values(block.ohc.gate_projection.weight.val().grad(&grads).unwrap().narrow(1, 8, 8));
        assert!(mixer.iter().all(|v| v.is_finite()) && mixer.iter().any(|&v| v != 0.0), "block {} mixer gradient", index + 1);
        let initial_operator = super::parameter_gradients(&block.operator, &grads);
        assert!(initial_operator.iter().all(|p| p.norm.is_none_or(|(_, zero)| zero)), "zero gamma should delay operator learning");
        block.ohc.write_scale = block.ohc.write_scale.clone().map(|value| Tensor::full(value.dims(), 0.07, &value.device()).require_grad());
        let grads = loss(block).backward();
        assert!(super::parameter_gradients(&block.operator, &grads).iter().any(|p| p.norm.is_some_and(|(norm, zero)| norm.is_finite() && norm > 0.0 && !zero)), "block {} operator learns after gamma changes", index + 1);
    }
}
