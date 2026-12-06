//! Inactive values may be non-finite; selection must protect actual trainable adjoints, not just outputs.

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::Gradients;
use dre_core::{BatchLayout, DocumentLayout};
use dre_ohc::{OhcReadoutConfig, OhcStageConfig, RelayStreamInitConfig};

use super::{assert_close, host, host_ids, ids_tensor, tensor};
use crate::backbone::{Backbone15, BackboneStage, StageOperator};
use crate::{FactorizedEmbeddingConfig, SwiGluStageConfig};

struct GradientValues<'a> {
    gradients: &'a Gradients,
    values: Vec<Option<Vec<f64>>>,
}

impl ModuleVisitor for GradientValues<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        self.values.push(parameter.val().grad(self.gradients).map(host));
    }
}

fn gradients(module: &impl Module, gradients: &Gradients) -> Vec<Option<Vec<f64>>> {
    let mut visitor = GradientValues { gradients, values: Vec::new() };
    module.visit(&mut visitor);
    visitor.values
}

fn assert_gradients(actual: &[Option<Vec<f64>>], expected: &[Option<Vec<f64>>]) {
    assert_eq!(actual.len(), expected.len());
    let mut nonzero = false;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        match (actual, expected) {
            (Some(actual), Some(expected)) => {
                assert_close(&format!("parameter {index} dirty-padding gradient"), actual, expected, 1.0);
                nonzero |= actual.iter().any(|&value| value != 0.0);
            }
            (None, None) => {}
            _ => panic!("parameter {index} gradient presence differs"),
        }
    }
    assert!(nonzero, "comparison must retain real-data parameter gradients");
}

fn padded_layout(device: &Device) -> BatchLayout {
    BatchLayout::new(DocumentLayout::packed(vec![vec![3], vec![]], 4).with_document_padding(2), device)
}

fn assert_source_padding(values: &[f64], width: usize) {
    assert!(values[3 * width..].iter().all(|&value| value == 0.0), "source padding must be exactly zero");
}

#[test]
fn exp004_embedding_dirty_padding_preserves_projection_and_table_gradients_cpu() {
    let device = Device::ndarray().autodiff();
    device.seed(2631);
    let base = FactorizedEmbeddingConfig::new().with_vocab_size(4).with_embedding_dim(3).with_d_model(4).init(&device);
    let layout = padded_layout(&device);
    let ids = ids_tensor(&[0, 1, 2, 3, 3, 3, 3, 3], [2, 4], &device);
    let before = host_ids(&ids);
    let clean_table = host(base.table.weight.val());
    let snapshot = |dirty: bool| {
        let mut model = base.clone();
        let mut table = clean_table.clone();
        // Only row 3 is poisoned, and row 3 appears exclusively at inactive positions.
        if dirty { table[9..].fill(f64::NAN); }
        model.table.weight = Param::from_tensor(tensor(&table, [4, 3], &device));
        let output = model.forward(&ids, &layout);
        let values = host(output.clone());
        let weights = tensor(&[0.2, -0.3, 0.4, 0.7], [1, 1, 4], &device);
        let backward = (output * weights).sum().backward();
        let table_gradient = host(model.table.weight.val().grad(&backward).expect("table gradient"));
        let projection_gradient = host(model.projection.weight.val().grad(&backward).expect("projection gradient"));
        assert!(projection_gradient.iter().any(|&value| value != 0.0));
        (values, table_gradient, projection_gradient)
    };
    let clean = snapshot(false);
    let dirty = snapshot(true);
    assert_eq!(host_ids(&ids), before, "source IDs must remain unchanged");
    assert_close("dirty embedding output", &dirty.0, &clean.0, 1.0);
    assert_source_padding(&dirty.0, 4);
    assert_close("dirty embedding table gradient", &dirty.1, &clean.1, 1.0);
    assert_close("dirty embedding projection gradient", &dirty.2, &clean.2, 1.0);
    assert!(dirty.1[9..].iter().all(|&value| value == 0.0), "pad-only vocabulary row must not train");
}

#[test]
fn exp004_swiglu_dirty_padding_preserves_input_and_all_projection_gradients_cpu() {
    let device = Device::ndarray().autodiff();
    device.seed(2632);
    let model = SwiGluStageConfig::new().with_d_model(4).with_d_ff(8).init(&device);
    let layout = padded_layout(&device);
    let snapshot = |dirty: bool| {
        let mut values = (0..32).map(|index| (index as f64 - 5.0) / 19.0).collect::<Vec<_>>();
        values[12..].fill(if dirty { f64::NAN } else { 0.0 });
        let input = tensor(&values, [2, 4, 4], &device).require_grad();
        let output = model.forward(input.clone(), &layout);
        let values = host(output.clone());
        let weights = tensor(&[0.2, -0.3, 0.4, 0.7], [1, 1, 4], &device);
        let backward = (output * weights).sum().backward();
        let input_gradient = host(input.grad(&backward).expect("SwiGLU input gradient"));
        let parameter_gradients = gradients(&model, &backward);
        assert_eq!(parameter_gradients.len(), 3);
        assert!(parameter_gradients.iter().all(|gradient| gradient.as_ref().is_some_and(|g| g.iter().any(|&value| value != 0.0))));
        (values, input_gradient, parameter_gradients)
    };
    let clean = snapshot(false);
    let dirty = snapshot(true);
    assert_close("dirty SwiGLU output", &dirty.0, &clean.0, 1.0);
    assert_source_padding(&dirty.0, 4);
    assert_close("dirty SwiGLU input gradient", &dirty.1, &clean.1, 1.0);
    assert_source_padding(&dirty.1, 4);
    assert!(dirty.1[..12].iter().any(|&value| value != 0.0));
    assert_gradients(&dirty.2, &clean.2);
}

#[test]
fn exp004_backbone_dirty_streams_preserve_banks_and_actual_gradients_cpu() {
    let device = Device::ndarray().autodiff();
    device.seed(2633);
    // Exercise the actual fifteen-stage wrapper and both bank readouts with the CPU-safe operator.
    // Hybrid attention's source/relay operator adjoints have separate dre-attention coverage.
    let model = Backbone15 {
        stages: (0..15).map(|_| BackboneStage {
            ohc: OhcStageConfig::new().with_d_model(4).init(&device),
            operator: StageOperator::SwiGlu(SwiGluStageConfig::new().with_d_model(4).with_d_ff(8).init(&device)),
            add_to_incoming_relays: false,
        }).collect(),
        early_readout: OhcReadoutConfig::new().with_d_model(4).init(&device),
        final_readout: OhcReadoutConfig::new().with_d_model(4).init(&device),
        relay_init: RelayStreamInitConfig::new().with_d_model(4).init(&device),
    };
    let layout = padded_layout(&device);
    let snapshot = |dirty: bool| {
        let mut source = (0..128).map(|index| ((index * 7 + 3) as f64 * 0.17).sin()).collect::<Vec<_>>();
        source[48..].fill(if dirty { f64::NAN } else { 0.0 });
        let input = tensor(&source, [2, 4, 4, 4], &device).require_grad();
        let mut relay = (0..64).map(|index| ((index * 3 + 1) as f64 * 0.13).cos()).collect::<Vec<_>>();
        relay[32..].fill(if dirty { f64::INFINITY } else { 0.0 });
        let relay_input = tensor(&relay, [2, 2, 4, 4], &device).require_grad();
        let output = model.forward_observed_with_relays(input.clone(), relay_input.clone(), &layout, |_, streams| {
            assert_source_padding(&host(streams.clone()), 16);
        });
        let early = host(output.h_early.clone());
        let final_bank = host(output.h_final.clone());
        let relays = host(output.relays_final.clone());
        let weights = tensor(&[0.2, -0.3, 0.4, 0.7], [1, 1, 4], &device);
        let loss = (output.h_early * weights.clone()).sum() + (output.h_final * weights.clone()).sum()
            + (output.relays_final * weights.unsqueeze_dim::<4>(2)).sum();
        let backward = loss.backward();
        let source_gradient = host(input.grad(&backward).expect("backbone source gradient"));
        let relay_gradient = host(relay_input.grad(&backward).expect("backbone relay gradient"));
        (early, final_bank, relays, source_gradient, relay_gradient, gradients(&model, &backward))
    };
    let clean = snapshot(false);
    let dirty = snapshot(true);
    for (name, actual, expected) in [
        ("early bank", &dirty.0, &clean.0), ("final bank", &dirty.1, &clean.1),
        ("relay streams", &dirty.2, &clean.2), ("source adjoint", &dirty.3, &clean.3),
        ("relay adjoint", &dirty.4, &clean.4),
    ] {
        assert_close(name, actual, expected, 1.0);
    }
    assert_source_padding(&dirty.0, 4);
    assert_source_padding(&dirty.1, 4);
    assert_source_padding(&dirty.3, 16);
    assert!(dirty.2[32..].iter().all(|&value| value == 0.0));
    assert!(dirty.4[32..].iter().all(|&value| value == 0.0));
    assert!(dirty.3[..48].iter().any(|&value| value != 0.0));
    assert_gradients(&dirty.5, &clean.5);
}
