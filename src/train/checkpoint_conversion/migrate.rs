//! Generic schema-aware checkpoint migration (`convert_bundle migrate`).
//!
//! Copies every target parameter that exists in the source bundle with matching `(name, shape, dtype)`
//! byte-for-byte along with its `ParamId` and AdamW moments/clock; initializes any newly added,
//! reshaped, or explicitly `--reset` parameter from a fresh target model with a non-colliding
//! `ParamId` and omitted Adam state; drops obsolete source parameters and their optimizer entries;
//! transfers widened parameters and their Adam state, converts the span and circuit laws, and
//! initializes the independent relay mixers from the resulting token mixers; optionally clears
//! unfinished `pending.*` Eq. (9) circuit flows while preserving completed circuit momentum;
//! updates policy metadata to the current binary; and validates strictly via `load_bundle`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot, burn_pack::{Reader, Tensor}};
use dre_relations::chain_circuit::CHAIN_FIELDS;
use serde_json::{Value, json};

use crate::model::RELATION_DEFINITION_HEADS;
use super::*;
use super::super::checkpoint_bundle::{
    RETIRED_TRANSITION_RESIDUAL, validate_intrinsic_rows, validate_native_circuit_momentum,
    verified_training_resume, verify_native_training_payload,
};
use super::super::production_checkpoint::{OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, RESUME_FILE};
use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;
use super::super::production_loop::{CIRCUIT_EXECUTION_IDENTITY, CONTENT_SUPERVISION_POLICY};

pub const MIGRATION_REPORT_FILE: &str = "migration_report.json";

#[path = "migrate_revision.rs"]
mod revision;

const SHARED_BANK: &str = "encoder_bank_projection.weight";
const BANK_WEIGHTS: [&str; 2] = [
    "encoder_bank_projection.early.weight",
    "encoder_bank_projection.final_bank.weight",
];
const DEFINITION_WEIGHT: &str = "relation_definition_pool.weight";
const RETIRED_DEFINITION_BIAS: &str = "relation_definition_pool.bias";
const RELAY_NORM: &str = "encoder_bank_projection.relay_norm.gamma";
const TERMINAL_RELAY: [&str; 4] = [
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_query.bias",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.weight",
    "encoder.backbone.stages.18.operator.LocalGlobalRelaySparse.relay_output.bias",
];
const COUNT_INPUT: &str = "denoiser.count_first.weight";
const FIELD_QUERY_INPUT: &str = "denoiser.field_query_in.weight";
const ENDPOINT_INTERACTION_OUT: &str = "denoiser.endpoint_interaction_out.weight";
const LINKER_INPUT: &str = "same_entity_linker.mlp.first.weight";
const STEP_BIAS: &str = "denoiser.step_bias";
const RETIRED_SOURCE_QUERY: &str = "denoiser.source_query";
const TRANSITION: &str = "denoiser.chain_circuit.transition";
const GRAPH_INPUTS: [&str; 4] = [
    "denoiser.graph.update_in.weight", "denoiser.graph.update_in.bias",
    "denoiser.graph_final.update_in.weight", "denoiser.graph_final.update_in.bias",
];
const GRAPH_OUTPUTS: [&str; 2] = [
    "denoiser.graph.update_out.weight", "denoiser.graph_final.update_out.weight",
];
const RELAY_OHC: &str = ".relay_ohc.";
const RELAY_OHC_PARAMETERS: [&str; 8] = [
    "gate_projection.weight", "read_bias", "write_bias", "mix_bias", "read_scale",
    "write_gate_scale", "write_scale", "stream_norm.gamma",
];
const SPAN_STRENGTH: &str = "denoiser.span_pair_strength";
const SPAN_TIED_OOB: &str = "denoiser.span_pair_oob";
const SPAN_SPLIT_OOB: [&str; 2] = ["denoiser.span_pair_oob_before", "denoiser.span_pair_oob_wide"];
const BYTE_SOURCE: &str = "denoiser.pointer_head.byte_source.weight";
const HIDDEN_START_BYTE_SCALE: &str = "denoiser.pointer_head.hidden_start_byte_scale";
const CIRCUIT_UPGRADE: &str = "circuit_upgrade";
const H149_CIRCUIT_IDENTITY: &str = "h149_role_indexed_edges_and_position_residual";
const H149_ZERO_TENSORS: [&str; 6] = [
    "denoiser.chain_circuit.transition_gate_delta.weight",
    "denoiser.chain_circuit.transition_gate_delta.bias",
    "denoiser.chain_circuit.endpoint_position_out.0.weight",
    "denoiser.chain_circuit.endpoint_position_out.1.weight",
    "denoiser.chain_circuit.endpoint_position_out.2.weight",
    "denoiser.chain_circuit.endpoint_position_out.3.weight",
];
const H149_FRESH_TENSORS: [&str; 2] = [
    "denoiser.chain_circuit.endpoint_position_hidden.weight",
    "denoiser.chain_circuit.endpoint_position_hidden.bias",
];
const SPAN_STRENGTH_FLOOR: f64 = f32::MIN_POSITIVE as f64;
const RETIRED_SPAN_TO_BYTE: [&str; 2] = [
    "mention_head.span_to_byte.weight",
    "mention_head.span_to_byte.bias",
];

#[derive(Clone, Copy)]
enum TensorTransfer {
    Copy,
    RepeatDefinitionHeads,
    InsertZeroInputRows { offset: usize, rows: usize },
    WidenGraphInput { width: usize },
    LiftBank { width: usize },
    SplitSpanOutOfBand,
    InvertSpanSoftplus,
}

impl TensorTransfer {
    fn check(self, source: &Tensor, target: &Tensor) -> Result<(), BundleError> {
        let shape_ok = match self {
            Self::Copy | Self::SplitSpanOutOfBand | Self::InvertSpanSoftplus => source.shape == target.shape,
            Self::RepeatDefinitionHeads => {
                let mut shape = target.shape.to_vec();
                if shape.last() != Some(&RELATION_DEFINITION_HEADS) {
                    return Err(invalid(format!("{} must have four definition heads", target.name)));
                }
                *shape.last_mut().unwrap() = 1;
                source.shape.as_slice() == shape.as_slice()
            }
            Self::InsertZeroInputRows { offset, rows } => {
                matches!((source.shape.as_slice(), target.shape.as_slice()), ([input, output], [widened, target_output])
                    if offset <= *input && input.checked_add(rows) == Some(*widened) && output == target_output)
            }
            Self::WidenGraphInput { width } => {
                (1..=2).contains(&source.shape.len()) && source.shape.len() == target.shape.len()
                    && source.shape[..source.shape.len() - 1] == target.shape[..target.shape.len() - 1]
                    && source.shape.last() == Some(&width)
                    && target.shape.last().copied() == width.checked_mul(2)
                    && width != 0
            }
            Self::LiftBank { width } => {
                matches!((source.shape.as_slice(), target.shape.as_slice()), ([input, output], [widened, target_output])
                    if *output == width && output == target_output && input.checked_add(width) == Some(*widened))
                    && width != 0 && float_dtype(source.dtype)
            }
        };
        if !shape_ok || source.dtype != target.dtype || source.param_id.is_none() || target.param_id.is_none() {
            return Err(invalid(format!("incompatible tensor transfer from {} to {}", source.name, target.name)));
        }
        Ok(())
    }

    fn bytes(self, source: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
        match self {
            Self::Copy | Self::SplitSpanOutOfBand => source.to_bytes().map_err(weights_error),
            Self::RepeatDefinitionHeads => {
                let bytes = source.to_bytes().map_err(weights_error)?;
                let mut expanded = Vec::with_capacity(bytes.len() * RELATION_DEFINITION_HEADS);
                for element in bytes.chunks_exact(source.dtype.size()) {
                    for _ in 0..RELATION_DEFINITION_HEADS {
                        expanded.extend_from_slice(element);
                    }
                }
                Ok(burn::tensor::Bytes::from_bytes_vec(expanded))
            }
            Self::InsertZeroInputRows { offset, rows } => {
                let bytes = source.to_bytes().map_err(weights_error)?;
                let row_bytes = source.shape[1] * source.dtype.size();
                let prefix = offset * row_bytes;
                let padding = rows * row_bytes;
                let mut expanded = Vec::with_capacity(bytes.len() + padding);
                expanded.extend_from_slice(&bytes[..prefix]);
                expanded.resize(prefix + padding, 0);
                expanded.extend_from_slice(&bytes[prefix..]);
                Ok(burn::tensor::Bytes::from_bytes_vec(expanded))
            }
            Self::WidenGraphInput { width } => Self::graph_input_bytes(source, width, None),
            Self::LiftBank { width } => Self::InsertZeroInputRows { offset: 0, rows: width }.bytes(source),
            Self::InvertSpanSoftplus => {
                let values = span_strengths(source)?.into_iter().map(|value| {
                    let effective = if value > 0.0 { value } else { SPAN_STRENGTH_FLOOR };
                    effective + (-(-effective).exp_m1()).ln()
                }).collect::<Vec<_>>();
                Ok(TensorData::new(values, source.shape.clone()).convert_dtype(source.dtype).into_bytes())
            }
        }
    }

    fn graph_input_bytes(
        source: &Tensor, width: usize, fresh: Option<&Tensor>,
    ) -> Result<burn::tensor::Bytes, BundleError> {
        let old = source.to_bytes().map_err(weights_error)?;
        let half_row = width * source.dtype.size();
        let mut bytes = match fresh {
            Some(fresh) => fresh.to_bytes().map_err(weights_error)?.to_vec(),
            None => vec![0; old.len() * 2],
        };
        for (row, old_row) in bytes.chunks_exact_mut(half_row * 2).zip(old.chunks_exact(half_row)) {
            row[..half_row].copy_from_slice(old_row);
        }
        Ok(burn::tensor::Bytes::from_bytes_vec(bytes))
    }

    fn parameter_bytes(self, source: &Tensor, fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
        match self {
            Self::WidenGraphInput { width } => Self::graph_input_bytes(source, width, Some(fresh)),
            Self::LiftBank { width } => {
                let mut identity = vec![0.0f32; width * width];
                for i in 0..width {
                    identity[i * width + i] = 1.0;
                }
                let mut bytes = TensorData::new(identity, [width, width]).convert_dtype(source.dtype).into_bytes().to_vec();
                bytes.extend_from_slice(&source.to_bytes().map_err(weights_error)?);
                Ok(burn::tensor::Bytes::from_bytes_vec(bytes))
            }
            _ => self.bytes(source),
        }
    }

    fn keeps_adam(self) -> bool {
        !matches!(self, Self::SplitSpanOutOfBand | Self::InvertSpanSoftplus)
    }

    fn head_method(self) -> Option<&'static str> {
        match self {
            Self::Copy | Self::RepeatDefinitionHeads | Self::LiftBank { .. } => None,
            Self::InsertZeroInputRows { .. } => Some("insert_zero_input_rows"),
            Self::WidenGraphInput { .. } => Some("widen_graph_input"),
            Self::SplitSpanOutOfBand => Some("copy_tied_out_of_band"),
            Self::InvertSpanSoftplus => Some("inverse_softplus"),
        }
    }

    fn keeps_id(self) -> bool {
        self.head_method().is_some() || matches!(self, Self::LiftBank { .. })
    }
}

fn span_strengths(source: &Tensor) -> Result<Vec<f64>, BundleError> {
    let data = bridge::to_data(source).map_err(weights_error)?;
    let values = data.iter::<f64>().collect::<Vec<_>>();
    if source.shape.as_slice() != [2] || values.iter().any(|value| !value.is_finite()) {
        return Err(invalid("span pair strength needs two finite role scalars"));
    }
    Ok(values)
}

fn head_transfers<'a>(
    source: &'a BTreeMap<String, Tensor>,
    target: &[Tensor],
    reset: &BTreeSet<&str>,
    hidden: usize,
) -> Result<BTreeMap<&'static str, (&'a Tensor, TensorTransfer)>, BundleError> {
    let find = |name| target.iter().find(|t| t.name == name)
        .ok_or_else(|| invalid(format!("target schema lacks head parameter {name}")));
    let mut lifted = BTreeMap::new();
    let mut add = |name, old, transfer: TensorTransfer| -> Result<(), BundleError> {
        if !reset.contains(name) {
            transfer.check(old, find(name)?)?;
            lifted.insert(name, (old, transfer));
        }
        Ok(())
    };
    for (name, offset, rows) in [
        (COUNT_INPUT, 2 * dre_relations::triplet_head::COUNT_POOLED_WIDTH, 4),
        (FIELD_QUERY_INPUT, 5 * hidden + 2 * CHAIN_FIELDS, 2 * CHAIN_FIELDS),
        (LINKER_INPUT, 9 * hidden + 18, 6),
    ] {
        if let Some(old) = source.get(name) {
            let fresh = find(name)?;
            if old.shape != fresh.shape || old.dtype != fresh.dtype || old.param_id.is_none() {
                add(name, old, TensorTransfer::InsertZeroInputRows { offset, rows })?;
            }
        }
    }
    for name in GRAPH_INPUTS {
        if let Some(old) = source.get(name) {
            let fresh = find(name)?;
            if old.shape != fresh.shape || old.dtype != fresh.dtype || old.param_id.is_none() {
                let width = old.shape.last().copied().unwrap_or(0);
                add(name, old, TensorTransfer::WidenGraphInput { width })?;
            }
        }
    }
    for name in GRAPH_OUTPUTS {
        if let Some(old) = source.get(name) {
            let fresh = find(name)?;
            if old.shape != fresh.shape || old.dtype != fresh.dtype || old.param_id.is_none() {
                let rows = old.shape.first().copied().unwrap_or(0);
                add(name, old, TensorTransfer::InsertZeroInputRows { offset: rows, rows })?;
            }
        }
    }
    let old_oob = source.get(SPAN_TIED_OOB);
    let split_count = SPAN_SPLIT_OOB.iter().filter(|&&name| source.contains_key(name)).count();
    if split_count == 1 || (old_oob.is_some() && split_count != 0) {
        return Err(invalid("source has an inconsistent span pair out-of-band schema"));
    }
    if let Some(old) = old_oob {
        for name in SPAN_SPLIT_OOB {
            add(name, old, TensorTransfer::SplitSpanOutOfBand)?;
        }
        let strength = source.get(SPAN_STRENGTH).ok_or_else(|| invalid("source lacks signed span pair strength"))?;
        add(SPAN_STRENGTH, strength, TensorTransfer::InvertSpanSoftplus)?;
    } else if let Some(strength) = source.get(SPAN_STRENGTH) {
        if split_count != SPAN_SPLIT_OOB.len() {
            return Err(invalid("source span pair strength has no out-of-band schema"));
        }
        if !reset.contains(SPAN_STRENGTH) {
            TensorTransfer::Copy.check(strength, find(SPAN_STRENGTH)?)?;
        }
        for name in SPAN_SPLIT_OOB {
            if !reset.contains(name) {
                TensorTransfer::Copy.check(&source[name], find(name)?)?;
            }
        }
    } else if split_count != 0 {
        return Err(invalid("source has split out-of-band parameters but lacks span pair strength"));
    }
    for name in [BYTE_SOURCE, HIDDEN_START_BYTE_SCALE] {
        if let Some(weight) = source.get(name) {
            if !reset.contains(name) {
                TensorTransfer::Copy.check(weight, find(name)?)?;
            }
        }
    }
    Ok(lifted)
}

struct H159Plan<'a> {
    lifts: BTreeMap<&'static str, (&'a Tensor, TensorTransfer)>,
    add_terminal_relay: bool,
}

impl<'a> H159Plan<'a> {
    fn new(source: &'a BTreeMap<String, Tensor>, target: &[Tensor], native: bool) -> Result<Self, BundleError> {
        let target = |name| {
            target.iter().find(|t| t.name == name)
                .ok_or_else(|| invalid(format!("target schema lacks H159 parameter {name}")))
        };
        let old_bank = source.get(SHARED_BANK);
        let count = |names: &[&str]| names.iter().filter(|&&name| source.contains_key(name)).count();
        let banks = count(&BANK_WEIGHTS);
        if source.contains_key("encoder_bank_projection.bias")
            || (old_bank.is_some() && banks != 0)
            || banks == 1
            || (native && old_bank.is_none() && banks == 0)
        {
            return Err(invalid("source has an inconsistent H159 encoder bank schema"));
        }
        let mut lifts = BTreeMap::new();
        for name in BANK_WEIGHTS {
            let fresh = target(name)?;
            if let Some(old) = old_bank {
                let transfer = TensorTransfer::LiftBank { width: fresh.shape.last().copied().unwrap_or(0) };
                transfer.check(old, fresh)?;
                lifts.insert(name, (old, transfer));
            } else if let Some(current) = source.get(name) {
                if current.shape == fresh.shape {
                    TensorTransfer::Copy.check(current, fresh)?;
                } else {
                    let transfer = TensorTransfer::LiftBank { width: fresh.shape.last().copied().unwrap_or(0) };
                    transfer.check(current, fresh)?;
                    lifts.insert(name, (current, transfer));
                }
            }
        }
        let weight = source.get(DEFINITION_WEIGHT);
        let bias = source.get(RETIRED_DEFINITION_BIAS);
        let norm = source.get(RELAY_NORM);
        let has_pool = bias.is_some() || norm.is_some();
        if weight.is_some() != has_pool || (native && weight.is_none()) {
            return Err(invalid("source has incomplete definition pooling parameters"));
        }
        if let Some(old) = weight {
            if let Some(bias) = bias {
                if old.shape.len() != 2 || bias.shape.as_slice() != [old.shape[1]] || bias.dtype != old.dtype {
                    return Err(invalid("legacy definition bias differs from its weight"));
                }
            }
            let scalar_pool = old.shape.last() == Some(&1);
            let transfer = if scalar_pool { TensorTransfer::RepeatDefinitionHeads } else { TensorTransfer::Copy };
            transfer.check(old, target(DEFINITION_WEIGHT)?)?;
            if scalar_pool {
                lifts.insert(DEFINITION_WEIGHT, (old, transfer));
            }
        }
        if let Some(current) = norm {
            TensorTransfer::Copy.check(current, target(RELAY_NORM)?)?;
        }
        let relay = count(&TERMINAL_RELAY);
        if relay != 0 && relay != TERMINAL_RELAY.len() {
            return Err(invalid("source contains an incomplete final hybrid relay update"));
        }
        let terminal_hybrid = target(TERMINAL_RELAY[0]).is_ok();
        if terminal_hybrid {
            for name in TERMINAL_RELAY {
                let fresh = target(name)?;
                if let Some(current) = source.get(name) {
                    TensorTransfer::Copy.check(current, fresh)?;
                }
            }
        }
        Ok(Self { lifts, add_terminal_relay: terminal_hybrid && relay == 0 })
    }
}

fn check_h149_schema(source: &BTreeMap<String, Tensor>, target: &[Tensor], native_h149: bool) -> Result<(), BundleError> {
    let names = H149_ZERO_TENSORS.into_iter().chain(H149_FRESH_TENSORS);
    let missing: Vec<_> = names.clone().filter(|name| !source.contains_key(*name)).collect();
    if !missing.is_empty() && (native_h149 || missing.len() != names.clone().count()) {
        return Err(invalid(format!("source has an incomplete H149 circuit parameter group: missing {}", missing.join(", "))));
    }
    for name in names {
        let fresh = target.iter().find(|t| t.name == name)
            .filter(|t| float_dtype(t.dtype) && t.param_id.is_some())
            .ok_or_else(|| invalid(format!("target schema lacks H149 parameter {name}")))?;
        if let Some(old) = source.get(name) {
            TensorTransfer::Copy.check(old, fresh)?;
        }
    }
    Ok(())
}

struct LiftedParameter<'a> {
    source: &'a Tensor,
    target_name: String,
    target_id: u64,
    target_shape: Vec<usize>,
    transfer: TensorTransfer,
}

impl<'a> LiftedParameter<'a> {
    fn tensor(&self, fresh: &Tensor) -> Result<Tensor, BundleError> {
        Ok(Tensor::new(
            self.target_name.clone(),
            self.source.dtype,
            self.target_shape.clone(),
            Some(self.target_id),
            self.transfer.parameter_bytes(self.source, fresh)?,
        ))
    }
}

fn intrinsic_transition(
    source: &BTreeMap<String, Tensor>, fresh: &Tensor,
) -> Result<(Tensor, bool), BundleError> {
    let old = source.get(TRANSITION).ok_or_else(|| invalid("source lacks the intrinsic transition law"))?;
    let [edges, states, columns] = fresh.shape.as_slice() else {
        return Err(invalid("target transition law must contain five matrices"));
    };
    if *edges != CHAIN_FIELDS || *states != *columns || *states == 0 {
        return Err(invalid("target transition law must contain five square matrices"));
    }
    let states = *states;
    let residual = source.get(RETIRED_TRANSITION_RESIDUAL);
    if old.shape == fresh.shape {
        if residual.is_some() {
            return Err(invalid("native transition law still contains the retired typed residual"));
        }
        TensorTransfer::Copy.check(old, fresh)?;
        validate_intrinsic_rows(old, states)?;
        return Ok((copy_tensor(old)?, false));
    }
    if old.shape.as_slice() != [states, states] || old.dtype != fresh.dtype {
        return Err(invalid("legacy transition law has the wrong shape or precision"));
    }
    validate_intrinsic_rows(old, states)?;
    let shared = old.to_bytes().map_err(weights_error)?;
    let mut bytes = shared.to_vec();
    if let Some(residual) = residual {
        if residual.shape.as_slice() != [CHAIN_FIELDS - 1, states, states]
            || residual.dtype != old.dtype || residual.param_id.is_none()
        {
            return Err(invalid("legacy typed transition residual has the wrong shape, precision, or ID"));
        }
        let base = bridge::to_data(old).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>();
        let delta = bridge::to_data(residual).map_err(weights_error)?;
        let mut lifted = delta.iter::<f64>().enumerate().map(|(i, value)| {
            if value.is_finite() {
                Ok(base[i % base.len()] + value)
            } else {
                Err(invalid("legacy typed transition residual contains a nonfinite value"))
            }
        }).collect::<Result<Vec<_>, _>>()?;
        for row in lifted.chunks_exact_mut(states) {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_total = row.iter().map(|value| (value - max).exp()).sum::<f64>().ln();
            for value in row {
                *value = (*value - max) - log_total;
            }
        }
        let lifted = lifted.into_iter().map(|value| value as f32).collect::<Vec<_>>();
        bytes.extend_from_slice(&TensorData::new(lifted, [CHAIN_FIELDS - 1, states, states]).into_bytes());
    } else {
        for _ in 1..CHAIN_FIELDS {
            bytes.extend_from_slice(&shared);
        }
    }
    let result = Tensor::new(fresh.name.clone(), fresh.dtype, fresh.shape.to_vec(), old.param_id,
        burn::tensor::Bytes::from_bytes_vec(bytes));
    validate_intrinsic_rows(&result, states)?;
    Ok((result, true))
}

fn fold_source_query(old: &Tensor, query: &Tensor, fresh: &Tensor) -> Result<Tensor, BundleError> {
    TensorTransfer::Copy.check(old, fresh)?;
    TensorTransfer::Copy.check(query, fresh)?;
    if old.shape.len() != 1 || old.dtype != DType::F32 {
        return Err(invalid("source query and step bias must be FP32 vectors"));
    }
    let bias = bridge::to_data(old).map_err(weights_error)?;
    let query = bridge::to_data(query).map_err(weights_error)?;
    let merged = bias.iter::<f32>().zip(query.iter::<f32>()).map(|(a, b)| a + b).collect::<Vec<_>>();
    if merged.iter().any(|value| !value.is_finite()) {
        return Err(invalid("folded step bias contains a nonfinite value"));
    }
    Ok(bridge::from_data(TensorData::new(merged, old.shape.to_vec()), old.name.clone(), old.param_id))
}

fn relay_mixer_transfers(
    source: &BTreeMap<String, Tensor>, target: &[Tensor],
) -> Result<BTreeMap<String, String>, BundleError> {
    let existing = source.keys().filter_map(|name| name.split_once(RELAY_OHC).map(|(prefix, _)| prefix))
        .collect::<BTreeSet<_>>();
    for prefix in &existing {
        if RELAY_OHC_PARAMETERS.iter().any(|suffix| !source.contains_key(&format!("{prefix}{RELAY_OHC}{suffix}"))) {
            return Err(invalid(format!("source contains an incomplete relay mixer at {prefix}")));
        }
    }
    let mut copies = BTreeMap::new();
    for fresh in target {
        if let Some((prefix, suffix)) = fresh.name.split_once(RELAY_OHC) {
            if existing.contains(prefix) {
                let old = source.get(&fresh.name).ok_or_else(|| invalid(format!("source lacks {}", fresh.name)))?;
                TensorTransfer::Copy.check(old, fresh)?;
            } else {
                copies.insert(fresh.name.clone(), format!("{prefix}.ohc.{suffix}"));
            }
        }
    }
    Ok(copies)
}

fn copy_relay_mixer_parameter(
    fresh: Tensor, mapped_source: &Tensor, next_id: &mut u64,
) -> Result<Tensor, BundleError> {
    TensorTransfer::Copy.check(mapped_source, &fresh)?;
    initialize_parameter(fresh, mapped_source.to_bytes().map_err(weights_error)?, next_id)
}

fn initial_bytes(fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
    if TERMINAL_RELAY[2..].contains(&fresh.name.as_str()) || H149_ZERO_TENSORS.contains(&fresh.name.as_str()) {
        return Ok(burn::tensor::Bytes::from_bytes_vec(vec![0; fresh.byte_len()]));
    }
    fresh.to_bytes().map_err(weights_error)
}

fn introduced_parameter_bytes(fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
    let name = fresh.name.as_str();
    let graph_gate = name.strip_prefix("denoiser.graph.")
        .or_else(|| name.strip_prefix("denoiser.graph_final."));
    let sparse_norm = name.strip_prefix("denoiser.sparse_global_attention_1.")
        .or_else(|| name.strip_prefix("denoiser.sparse_global_attention_2."));
    if name == ENDPOINT_INTERACTION_OUT || graph_gate == Some("update_gate.weight")
        || sparse_norm == Some("norm_gate")
    {
        return Ok(burn::tensor::Bytes::from_bytes_vec(vec![0; fresh.byte_len()]));
    }
    if graph_gate == Some("update_gate.bias") || matches!(sparse_norm,
        Some("query_norm.gamma" | "key_norm.gamma" | "value_norm.gamma"))
    {
        return Ok(TensorData::new(vec![1.0f32; fresh.shape.iter().product()], fresh.shape.clone())
            .convert_dtype(fresh.dtype).into_bytes());
    }
    if fresh.name == RELAY_NORM {
        if fresh.shape.len() != 1 || fresh.shape[0] == 0 || !float_dtype(fresh.dtype) {
            return Err(invalid("relay normalization requires a floating point gain vector"));
        }
        return Ok(TensorData::new(vec![1.0f32; fresh.shape[0]], fresh.shape.clone())
            .convert_dtype(fresh.dtype).into_bytes());
    }
    if fresh.name == BYTE_SOURCE {
        let [input, output] = fresh.shape.as_slice() else {
            return Err(invalid("byte source projection must be a matrix"));
        };
        if input != output || *input == 0 || !float_dtype(fresh.dtype) {
            return Err(invalid("byte source projection must be square and floating point"));
        }
        let data = bridge::to_data(fresh).map_err(weights_error)?;
        if data.iter::<f64>().enumerate().any(|(index, value)| {
            value != f64::from(u8::from(index / *input == index % *output))
        }) {
            return Err(invalid("fresh byte source projection must start at identity"));
        }
    }
    if fresh.name == HIDDEN_START_BYTE_SCALE {
        if fresh.shape.as_slice() != [2] || !float_dtype(fresh.dtype) {
            return Err(invalid("hidden start byte scale needs two floating-point role scalars"));
        }
        // A legacy checkpoint used a token-only expectation for hidden starts.
        return Ok(burn::tensor::Bytes::from_bytes_vec(vec![0; fresh.byte_len()]));
    }
    initial_bytes(fresh)
}

fn copy_tensor(source: &Tensor) -> Result<Tensor, BundleError> {
    Ok(Tensor::new(source.name.clone(), source.dtype, source.shape.to_vec(), source.param_id,
        source.to_bytes().map_err(weights_error)?))
}

/// `old` with every raw soft-evidence value rewritten by `revision::softplus_evidence_raw`; same
/// name, ID, dtype and shape.
fn softplus_evidence(old: &Tensor) -> Result<Tensor, BundleError> {
    let raw = bridge::to_data(old).map_err(weights_error)?.iter::<f64>().map(revision::softplus_evidence_raw).collect::<Vec<_>>();
    if raw.iter().any(|value| !value.is_finite()) {
        return Err(invalid("a saved soft-evidence strength has no finite softplus raw value"));
    }
    let bytes = TensorData::new(raw, old.shape.to_vec()).convert_dtype(old.dtype).into_bytes();
    Ok(Tensor::new(old.name.clone(), old.dtype, old.shape.to_vec(), old.param_id, bytes))
}

fn next_parameter_id(next: &mut u64) -> Result<u64, BundleError> {
    let id = *next;
    *next = id.checked_add(1).ok_or_else(|| invalid("parameter IDs exhausted during migration"))?;
    Ok(id)
}

fn initialize_parameter(fresh: Tensor, bytes: burn::tensor::Bytes, next_id: &mut u64) -> Result<Tensor, BundleError> {
    let id = fresh.param_id.map(|_| next_parameter_id(next_id)).transpose()?;
    Ok(Tensor::new(fresh.name, fresh.dtype, fresh.shape.to_vec(), id, bytes))
}

enum ParameterOrigin { Copied, Reshaped, Added }

fn copy_or_initialize_parameter(fresh: Tensor, source: Option<&Tensor>, next_id: &mut u64)
    -> Result<(Tensor, ParameterOrigin), BundleError> {
    match source {
        Some(source) if source.shape == fresh.shape && source.dtype == fresh.dtype
            && source.param_id.is_some() == fresh.param_id.is_some() => Ok((copy_tensor(source)?, ParameterOrigin::Copied)),
        Some(_) => {
            let bytes = initial_bytes(&fresh)?;
            Ok((initialize_parameter(fresh, bytes, next_id)?, ParameterOrigin::Reshaped))
        }
        None => {
            let bytes = introduced_parameter_bytes(&fresh)?;
            Ok((initialize_parameter(fresh, bytes, next_id)?, ParameterOrigin::Added))
        }
    }
}

fn retired_span_projection<'a>(
    source: &'a BTreeMap<String, Tensor>,
    target: &BTreeSet<String>,
) -> Vec<&'a Tensor> {
    RETIRED_SPAN_TO_BYTE.into_iter()
        .filter(|&name| !target.contains(name))
        .filter_map(|name| source.get(name))
        .collect()
}

#[derive(Default)]
struct AdamState {
    paths: BTreeMap<String, String>,
    scalars: BTreeMap<String, Scalar>,
    moments: Vec<Tensor>,
}

impl AdamState {
    fn read(path: &Path) -> Result<Self, BundleError> {
        let reader = Reader::from_file_exact(path).map_err(weights_error)?;
        Ok(Self {
            paths: reader.metadata().clone(),
            scalars: reader.scalars().clone(),
            moments: reader.into_tensors().map_err(weights_error)?,
        })
    }

    fn reject_intrinsic(&self, parameter: &Tensor) -> Result<(), BundleError> {
        let id = parameter.param_id.ok_or_else(|| invalid(format!("{} lacks a parameter ID", parameter.name)))?;
        let key = id.to_string();
        let prefix = format!("{key}.");
        if self.paths.contains_key(&key) || self.paths.values().any(|name| name == &parameter.name)
            || self.scalars.keys().any(|name| name.starts_with(&prefix))
            || self.moments.iter().any(|moment| moment.param_id == Some(id) || moment.name.starts_with(&prefix))
        {
            return Err(invalid(format!("intrinsic parameter {} has Adam state", parameter.name)));
        }
        Ok(())
    }

    fn copy_unchanged(&self, kept: &BTreeSet<u64>) -> Result<(Self, usize, usize), BundleError> {
        let mut state = Self::default();
        let mut copied = 0;
        let mut discarded = 0;
        for (key, value) in &self.paths {
            match key.parse::<u64>() {
                Ok(id) if kept.contains(&id) => {
                    copied += 1;
                    state.paths.insert(key.clone(), value.clone());
                }
                Ok(_) => discarded += 1,
                Err(_) => {
                    state.paths.insert(key.clone(), value.clone());
                }
            }
        }
        for (key, value) in &self.scalars {
            let keep = key.split_once('.').and_then(|(prefix, _)| prefix.parse::<u64>().ok())
                .is_none_or(|id| kept.contains(&id));
            if keep {
                state.scalars.insert(key.clone(), *value);
            }
        }
        for moment in &self.moments {
            if moment.param_id.is_none_or(|id| kept.contains(&id)) {
                state.moments.push(copy_tensor(moment)?);
            }
        }
        Ok((state, copied, discarded))
    }

    fn copy_lifted(&mut self, parameter: &LiftedParameter<'_>, source: &Self) -> Result<bool, BundleError> {
        let old = parameter.source.param_id.expect("validated source parameter");
        let old_key = old.to_string();
        let prefix = format!("{old}.");
        let scalars = source.scalars.iter().filter(|(key, _)| key.starts_with(&prefix));
        let moments = source.moments.iter().filter(|moment| moment.param_id == Some(old));
        let Some(old_path) = source.paths.get(&old_key) else {
            if scalars.count() != 0 || moments.count() != 0 {
                return Err(invalid(format!("incomplete Adam state for {}", parameter.source.name)));
            }
            return Ok(false);
        };
        // Check the entire source entry before lifting it, including optional AMSGrad state.
        let paths = BTreeMap::from([(old_key, old_path.clone())]);
        let scalars: BTreeMap<_, _> = scalars.map(|(key, value)| (key.clone(), *value)).collect();
        let moments = moments.cloned().collect::<Vec<_>>();
        super::super::checkpoint_bundle::validate_optimizer_inventory(
            std::slice::from_ref(parameter.source), &moments, &paths, &scalars,
        )?;
        if !parameter.transfer.keeps_adam() {
            return Ok(false);
        }
        let new_id = parameter.target_id;
        self.paths.insert(new_id.to_string(), parameter.target_name.clone());
        for (key, value) in scalars {
            self.scalars.insert(format!("{new_id}.{}", &key[prefix.len()..]), value);
        }
        for moment in moments {
            self.moments.push(Tensor::new(
                format!("{new_id}.{}", &moment.name[prefix.len()..]),
                moment.dtype,
                parameter.target_shape.clone(),
                Some(new_id),
                parameter.transfer.bytes(&moment)?,
            ));
        }
        Ok(true)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MigrateOptions {
    /// Parameter names to initialize fresh from the target model instead of copying from source.
    pub reset: Vec<String>,
    /// Optional JSON object recursively merged into source `config.json` before parsing.
    pub config_patch: Option<Value>,
    /// Clear unfinished `pending.*` Eq. (9) circuit flows while keeping completed momentum.
    pub clear_pending: bool,
}

fn merge_json(target: &mut Value, patch: &Value) {
    match (target, patch) {
        (Value::Object(t), Value::Object(p)) => {
            for (k, v) in p {
                merge_json(t.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
        (t, p) => *t = p.clone(),
    }
}

fn clear_pending(tensors: &mut [Tensor]) -> Result<bool, BundleError> {
    let mut changed = false;
    for tensor in tensors.iter_mut().filter(|t| t.name.starts_with("pending.")) {
        if tensor.to_bytes().map_err(weights_error)?.iter().all(|&byte| byte == 0) {
            continue;
        }
        *tensor = Tensor::new(
            tensor.name.clone(),
            tensor.dtype,
            tensor.shape.to_vec(),
            tensor.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; tensor.byte_len()]),
        );
        changed = true;
    }
    Ok(changed)
}

fn validate_legacy_circuit_momentum(tensors: &[Tensor], states: usize) -> Result<(), BundleError> {
    use super::super::checkpoint_bundle::CIRCUIT_FLOW_PREFIXES;

    if states == 0 || tensors.len() != 2 * CIRCUIT_FLOW_PREFIXES.len() + 2 {
        return Err(invalid("legacy circuit momentum register inventory differs"));
    }
    let mut names = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for tensor in tensors {
        let shape = tensor.shape.as_slice();
        let (valid_shape, counter) = match tensor.name.as_str() {
            "steps" => (shape == [1], true),
            "pending.counts" => (shape == [2], true),
            name => match name.rsplit_once('.') {
                Some((prefix, "initial")) if CIRCUIT_FLOW_PREFIXES.contains(&prefix) => (shape == [states], false),
                Some((prefix, "transition")) if CIRCUIT_FLOW_PREFIXES.contains(&prefix) => (shape == [states, states], false),
                _ => (false, false),
            },
        };
        if !valid_shape || !names.insert(tensor.name.as_str()) || tensor.dtype != DType::F32
            || !tensor.param_id.is_some_and(|id| ids.insert(id))
        {
            return Err(invalid(format!("invalid legacy circuit momentum register {}", tensor.name)));
        }
        let data = bridge::to_data(tensor).map_err(weights_error)?;
        if data.iter::<f64>().any(|value| !value.is_finite() || value < 0.0 || counter && value.fract() != 0.0) {
            return Err(invalid(format!("invalid legacy circuit momentum values {}", tensor.name)));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CircuitMomentumTransfer {
    Copied,
    ClearedPending,
    ResetLegacy,
    InitializedMissing,
}

impl CircuitMomentumTransfer {
    fn pending_cleared(self) -> bool {
        self != Self::Copied
    }

    fn report_name(self) -> &'static str {
        match self {
            Self::Copied => "copied",
            Self::ClearedPending => "cleared_pending",
            Self::ResetLegacy => "reset_legacy",
            Self::InitializedMissing => "initialized_missing",
        }
    }
}

fn copy_circuit_momentum(
    source: &Path,
    target: &Path,
    states: usize,
    legacy_source: bool,
    clear: bool,
    device: &burn::prelude::Device,
) -> Result<CircuitMomentumTransfer, BundleError> {
    use super::super::production_circuit_optimizer::CircuitMomentum;

    let source_path = source.join(MOMENTUM);
    match std::fs::symlink_metadata(&source_path) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            CircuitMomentum::zeros(states, device).save(target).map_err(weights_error)?;
            return Ok(CircuitMomentumTransfer::InitializedMissing);
        }
        Err(error) => return Err(io(&source_path, error)),
    }
    let target_path = target.join(MOMENTUM);
    let reader = Reader::from_file_exact(&source_path)
        .map_err(|error| weights_error(format!("circuit momentum load {}: {error}", source_path.display())))?;
    let (meta, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let mut tensors = reader.into_tensors().map_err(weights_error)?;
    if legacy_source {
        validate_legacy_circuit_momentum(&tensors, states)?;
        // Shared transition flows cannot be assigned to individual edges. Restart their
        // bias-correction counter together with the flow registers.
        CircuitMomentum::zeros(states, device).save(target).map_err(weights_error)?;
        return Ok(CircuitMomentumTransfer::ResetLegacy);
    }
    validate_native_circuit_momentum(&tensors, states)?;
    CircuitMomentum::load(source, states, device)
        .map_err(|error| weights_error(format!("{}: {error}", source_path.display())))?;
    if clear && clear_pending(&mut tensors)? {
        write_pack(&target_path, tensors, meta, scalars)?;
        return Ok(CircuitMomentumTransfer::ClearedPending);
    }
    std::fs::copy(&source_path, &target_path).map_err(|e| io(&target_path, e))?;
    Ok(CircuitMomentumTransfer::Copied)
}

fn strip_retired_encoder_depth(config: &mut Value) -> Vec<String> {
    let Some(backbone) = config.pointer_mut("/encoder/backbone") else { return Vec::new(); };
    let mut removed = Vec::new();
    let mut strip = |operator: Option<&mut Value>, path: &str| {
        if let Some(fields) = operator.and_then(Value::as_object_mut)
            && fields.remove("encoder_depth").is_some()
        {
            removed.push(format!("{path}/encoder_depth"));
        }
    };
    // The old depth only changed the fresh Kron/HOLA output initializer.
    strip(backbone.get_mut("kron_hola"), "/encoder/backbone/kron_hola");
    if let Some(blocks) = backbone.get_mut("block_configs").and_then(Value::as_array_mut) {
        for (index, block) in blocks.iter_mut().enumerate() {
            if let Some(operator) = block.get_mut("KronHolaBidir") {
                strip(Some(operator), &format!("/encoder/backbone/block_configs/{index}/KronHolaBidir"));
            }
        }
    }
    removed
}

fn migrate_lngram_dilation(config: &mut Value) -> bool {
    let Some(backbone) = config.pointer_mut("/encoder/backbone") else { return false; };
    let replace_stock_dilation = |lngram: Option<&mut Value>| {
        if let Some(dilation) = lngram.and_then(|lngram| lngram.get_mut("smoothing_dilation"))
            && dilation.as_u64() == Some(3)
        {
            *dilation = json!(1);
            return true;
        }
        false
    };
    let mut changed = replace_stock_dilation(backbone.get_mut("lngram"));
    if let Some(blocks) = backbone.get_mut("block_configs").and_then(Value::as_array_mut) {
        for block in blocks {
            changed |= replace_stock_dilation(block.get_mut("Lngram"));
        }
    }
    changed
}

fn migrate_span_prior_precision(config: &mut Value) -> bool {
    let Some(prior) = config.get_mut("span_prior").and_then(Value::as_object_mut) else { return false; };
    if prior.contains_key("precision") {
        return false;
    }
    prior.insert("precision".into(), json!(dre_core::Precision::Fp32));
    true
}

fn refresh_current_policies(config: &mut Value) {
    config["model"] = json!(crate::config::TRIPLET_MODEL);
    config["learned_output_policy"] = json!(crate::config::LEARNED_OUTPUT_POLICY);
    config["reverse_policy"] = json!(crate::config::REVERSE_POLICY);
    config["completion_policy"] = json!(crate::config::COMPLETION_POLICY);
    config["report_policy"] = json!(crate::config::REPORT_POLICY);
    if let Some(train) = config.get_mut("train").and_then(Value::as_object_mut) {
        train.insert("joint_weighting_policy".into(), json!(crate::config::JOINT_WEIGHTING_POLICY));
    }
}

fn migrate_config(
    mut value: Value, legacy: bool, patch: Option<&Value>,
) -> Result<(RelationExtractorConfig, Value), BundleError> {
    let pre_revision = value["model"].as_str() != Some(crate::config::TRIPLET_MODEL);
    let mut retired_config_keys = if legacy { strip_retired_encoder_depth(&mut value) } else { Vec::new() };
    let lngram_dilation_changed = legacy && migrate_lngram_dilation(&mut value);
    let span_prior_precision_added = legacy && migrate_span_prior_precision(&mut value);
    if let Some(patch) = patch {
        merge_json(&mut value, patch);
    }
    if pre_revision && let Some(guidance) = value.get_mut("guidance").and_then(Value::as_object_mut) {
        // H107 retired the decoding temperature; the keep network replaced the dependence threshold (H165).
        for key in ["decoding_temperature", "dependence_threshold"] {
            if guidance.remove(key).is_some() {
                retired_config_keys.push(format!("guidance.{key}"));
            }
        }
    }
    let report = json!({
        "retired_config_keys_removed": retired_config_keys,
        "lngram_dilation_changed": lngram_dilation_changed,
        "span_prior_precision_added": span_prior_precision_added,
    });
    refresh_current_policies(&mut value);
    let config = RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    Ok((config, report))
}

pub fn convert_migrate(
    source: &Path,
    target: &Path,
    expected_manifest_sha256: &str,
    options: &MigrateOptions,
) -> Result<Value, BundleError> {
    let hash = checksum(&source.join(MANIFEST_FILE))?;
    if hash != expected_manifest_sha256 {
        return Err(invalid("source manifest differs from the pinned conversion input"));
    }
    let original = closed_bundle(source)?;
    let source_config = read_json(&source.join(CONFIG_FILE))?;
    let source_model = original.ablation_switches.get("model").map(String::as_str);
    let retired_revision = revision::retired_parameters(source_model);
    let has_resume = original.files.iter().any(|entry| {
        matches!(entry.file.as_str(), OPTIMIZER_FILE | RESUME_FILE)
    });
    if retired_revision.is_some() {
        if source_config["model"].as_str() != source_model {
            return Err(invalid("revision retirement source configuration and manifest name different models"));
        }
        if options.clear_pending || !options.reset.is_empty() || options.config_patch.is_some() {
            return Err(invalid("revision retirement preserves shared parameters, configuration and pending circuit momentum"));
        }
    }
    if has_resume {
        let resume = if retired_revision.is_some() {
            verify_native_training_payload(source, &original)?
        } else {
            super::super::production_checkpoint::read_resume(source)?
        };
        if retired_revision.is_some() && resume.packing_policy != crate::train::production_packing::PACKING_POLICY {
            return Err(invalid("revision retirement source packing policy differs from the current trainer"));
        }
        if resume.next_step != original.optimizer_steps {
            return Err(invalid("source resume cursor differs from manifest"));
        }
    }

    let source_reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let source_tensors = source_reader.into_tensors().map_err(weights_error)?;
    parameter_map(&source_tensors)?;
    let source_by_name: BTreeMap<String, Tensor> = source_tensors
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    let legacy_source = source_by_name.get(TRANSITION).is_some_and(|t| t.shape.len() == 2);
    let (config, config_report) = migrate_config(
        source_config, legacy_source, options.config_patch.as_ref(),
    )?;

    let mut manifest = original.clone();
    let mut policy_changed = false;
    for (key, expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) {
            policy_changed = true;
            manifest.ablation_switches.insert(key, expected);
        }
    }

    let temporary = new_output(source, target)?;
    let mut skip = vec![CONFIG_FILE, WEIGHTS_FILE, MIGRATION_REPORT_FILE];
    if has_resume {
        skip.extend([OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM]);
    }
    copy_members(source, &temporary.0, &original, &skip)?;
    write_json(&temporary.0.join(CONFIG_FILE), &config)?;

    // Materialize target model schema via the exact same BurnpackStore path used by save_bundle.
    let device = burn::prelude::Device::ndarray();
    let fresh_model = config.init(&device).map_err(|e| BundleError::Config(e.to_string()))?;
    let fresh_pack = temporary.0.join(".fresh_schema.bpk");
    let mut store = BurnpackStore::from_file(&fresh_pack).overwrite(true);
    fresh_model.valid().save_into(&mut store).map_err(|e| weights_error(format!("{e:?}")))?;
    let fresh_reader = Reader::from_file_exact(&fresh_pack).map_err(weights_error)?;
    let (fresh_meta, fresh_scalars) = (fresh_reader.metadata().clone(), fresh_reader.scalars().clone());
    let fresh_tensors = fresh_reader.into_tensors().map_err(weights_error)?;

    let mut next_id = source_by_name.values()
        .chain(&fresh_tensors)
        .filter_map(|t| t.param_id)
        .max()
        .unwrap_or(0)
        .checked_add(1).ok_or_else(|| invalid("parameter IDs exhausted during migration"))?;
    let native = retired_revision.is_some() || source_model == Some(crate::config::TRIPLET_MODEL);
    let circuit_identity = original.ablation_switches.get(CIRCUIT_UPGRADE).map(String::as_str);
    let native_h149 = matches!(circuit_identity, Some(H149_CIRCUIT_IDENTITY | CIRCUIT_EXECUTION_IDENTITY));
    check_h149_schema(&source_by_name, &fresh_tensors, native_h149)?;
    policy_changed |= !source_by_name.contains_key(RELAY_NORM);
    let h159 = H159Plan::new(&source_by_name, &fresh_tensors, native)?;
    let reset_set: BTreeSet<&str> = options.reset.iter().map(String::as_str).collect();
    let head = head_transfers(&source_by_name, &fresh_tensors, &reset_set, config.denoiser.hidden)?;
    let target_names: BTreeSet<String> = fresh_tensors.iter().map(|t| t.name.clone()).collect();
    // A v27 source keeps its keep network and its softplus soft-evidence strengths (H172).
    let from_set_check = source_model == Some(revision::SET_CHECK_MODEL);
    let warm_fresh = revision::fresh_parameters(source_model, &source_by_name, &target_names);
    if let Some(retired_names) = retired_revision {
        revision::verify_schema(&source_by_name, &target_names, retired_names, &warm_fresh, from_set_check)?;
    }
    for unknown in reset_set.iter().filter(|name| !target_names.contains(**name)) {
        return Err(invalid(format!("reset parameter does not exist in target model: {unknown}")));
    }
    if reset_set.contains(TRANSITION) {
        return Err(invalid("cannot reset the intrinsic transition law during migration"));
    }
    let fresh_transition = fresh_tensors.iter().find(|t| t.name == TRANSITION)
        .ok_or_else(|| invalid("target lacks the intrinsic transition law"))?;
    let (transition, legacy_transition) = intrinsic_transition(&source_by_name, fresh_transition)?;
    let mut transition = Some(transition);
    let relay_mixer = relay_mixer_transfers(&source_by_name, &fresh_tensors)?;

    let mut merged_tensors = Vec::with_capacity(fresh_tensors.len());
    let mut kept_param_ids: BTreeSet<u64> = BTreeSet::new();
    let mut copied_names = Vec::new();
    let mut reset_names = Vec::new();
    let mut added_names = Vec::new();
    let mut reshaped_names = Vec::new();
    let mut h149_initialized = Vec::new();
    let mut lifted = Vec::new();
    let mut relay_parameters = Vec::new();
    let mut folded_source_query = false;
    // The fresh tensors the target model starts at zero, checked again in the published bundle.
    let zero_at_start = if retired_revision.is_some() {
        fresh_tensors.iter()
            .filter(|tensor| warm_fresh.contains(&tensor.name.as_str()))
            .filter_map(|tensor| tensor.to_bytes().map(|bytes| bytes.iter().all(|&byte| byte == 0).then(|| tensor.name.clone())).transpose())
            .collect::<Result<BTreeSet<_>, _>>().map_err(weights_error)?
    } else {
        BTreeSet::new()
    };

    for fresh in fresh_tensors {
        let name = fresh.name.clone();
        if retired_revision.is_some() {
            if warm_fresh.contains(&name.as_str()) {
                let bytes = initial_bytes(&fresh)?;
                merged_tensors.push(initialize_parameter(fresh, bytes, &mut next_id)?);
                added_names.push(name);
                continue;
            }
            let old = source_by_name.get(&name)
                .ok_or_else(|| invalid(format!("revision retirement source lacks shared tensor {name}")))?;
            if old.shape != fresh.shape || old.dtype != fresh.dtype
                || old.param_id.is_some() != fresh.param_id.is_some()
            {
                return Err(invalid(format!("revision retirement shared tensor layout differs for {name}")));
            }
            kept_param_ids.extend(old.param_id);
            merged_tensors.push(if name == revision::SOFT_EVIDENCE && !from_set_check { softplus_evidence(old)? } else { copy_tensor(old)? });
            copied_names.push(name);
            continue;
        }
        if reset_set.contains(name.as_str()) {
            let bytes = initial_bytes(&fresh)?;
            reset_names.push(name);
            merged_tensors.push(initialize_parameter(fresh, bytes, &mut next_id)?);
            continue;
        }
        if name == TRANSITION {
            let tensor = transition.take().expect("target has one transition law");
            kept_param_ids.extend(tensor.param_id);
            if legacy_transition {
                reshaped_names.push(name);
            } else {
                copied_names.push(name);
            }
            merged_tensors.push(tensor);
            continue;
        }
        if name == STEP_BIAS {
            if let Some(query) = source_by_name.get(RETIRED_SOURCE_QUERY) {
                let old = source_by_name.get(STEP_BIAS).ok_or_else(|| invalid("source query has no step bias to fold into"))?;
                let tensor = fold_source_query(old, query, &fresh)?;
                kept_param_ids.extend(tensor.param_id);
                folded_source_query = true;
                merged_tensors.push(tensor);
                continue;
            }
        }
        if let Some(source) = relay_mixer.get(&name) {
            relay_parameters.push((fresh, source));
            continue;
        }
        if let Some(&(source, transfer)) = h159.lifts.get(name.as_str()).or_else(|| head.get(name.as_str())) {
            let target_id = if transfer.keeps_id() && name == source.name {
                source.param_id.expect("validated same-name parameter")
            } else {
                next_parameter_id(&mut next_id)?
            };
            let parameter = LiftedParameter {
                source,
                target_name: name,
                target_id,
                target_shape: fresh.shape.to_vec(),
                transfer,
            };
            merged_tensors.push(parameter.tensor(&fresh)?);
            lifted.push(parameter);
            continue;
        }
        let (tensor, origin) = copy_or_initialize_parameter(fresh, source_by_name.get(&name), &mut next_id)?;
        match origin {
            ParameterOrigin::Copied => {
                if let Some(id) = tensor.param_id {
                    kept_param_ids.insert(id);
                }
                copied_names.push(name);
            }
            ParameterOrigin::Reshaped => reshaped_names.push(name),
            ParameterOrigin::Added => {
                let zero = H149_ZERO_TENSORS.contains(&name.as_str());
                if zero || H149_FRESH_TENSORS.contains(&name.as_str()) {
                    h149_initialized.push(json!({
                        "target": name,
                        "target_param_id": tensor.param_id,
                        "initialization": if zero { "zero" } else { "fresh_linear" },
                        "adam_state_transferred": false,
                    }));
                }
                added_names.push(name);
            }
        }
        merged_tensors.push(tensor);
    }
    let mut relay_mapped = Vec::new();
    if !relay_parameters.is_empty() {
        let mapped = merged_tensors.iter().map(|t| (t.name.as_str(), t)).collect::<BTreeMap<_, _>>();
        let mut relay_tensors = Vec::with_capacity(relay_parameters.len());
        for (fresh, source) in relay_parameters {
            let token = mapped.get(source.as_str()).ok_or_else(|| invalid(format!("target relay mixer lacks token mixer parameter {source}")))?;
            let tensor = copy_relay_mixer_parameter(fresh, token, &mut next_id)?;
            relay_mapped.push(json!({"source": source, "target": tensor.name, "target_param_id": tensor.param_id}));
            added_names.push(tensor.name.clone());
            relay_tensors.push(tensor);
        }
        merged_tensors.extend(relay_tensors);
    }
    let dropped_names: Vec<String> = source_by_name
        .keys()
        .filter(|name| !target_names.contains(name.as_str()))
        .cloned()
        .collect();
    let retired_span = retired_span_projection(&source_by_name, &target_names);

    write_pack(&temporary.0.join(WEIGHTS_FILE), merged_tensors, fresh_meta, fresh_scalars)?;
    let _ = std::fs::remove_file(&fresh_pack);

    let mut updated_files = vec![CONFIG_FILE, WEIGHTS_FILE, MIGRATION_REPORT_FILE];
    let mut optimizer_kept_ids = 0usize;
    let mut optimizer_dropped_ids = 0usize;
    let mut momentum_transfer = None;
    let mut lifted_adam = BTreeSet::new();
    let mut retired_span_adam = BTreeSet::new();

    if has_resume {
        let source_adam = AdamState::read(&source.join(OPTIMIZER_FILE))?;
        source_adam.reject_intrinsic(&source_by_name[TRANSITION])?;
        if let Some(initial) = source_by_name.get("denoiser.chain_circuit.initial") {
            source_adam.reject_intrinsic(initial)?;
        }

        let (mut adam, copied, discarded) = source_adam.copy_unchanged(&kept_param_ids)?;
        optimizer_kept_ids = copied;
        optimizer_dropped_ids = discarded;
        retired_span_adam.extend(retired_span.iter().filter_map(|parameter| parameter.param_id)
            .filter(|id| source_adam.paths.contains_key(&id.to_string())));
        for parameter in &lifted {
            if adam.copy_lifted(parameter, &source_adam)? {
                lifted_adam.insert(parameter.target_id);
                if parameter.source.param_id == Some(parameter.target_id) {
                    optimizer_kept_ids += 1;
                    optimizer_dropped_ids -= 1;
                }
            }
        }
        write_pack(&temporary.0.join(OPTIMIZER_FILE), adam.moments, adam.paths, adam.scalars)?;
        super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
        let mut resume_value = read_json(&temporary.0.join(RESUME_FILE))?;
        if resume_value["packing_policy"].as_str() != Some(crate::train::production_packing::PACKING_POLICY) {
            resume_value["packing_policy"] = json!(crate::train::production_packing::PACKING_POLICY);
            write_json(&temporary.0.join(RESUME_FILE), &resume_value)?;
            updated_files.push(RESUME_FILE);
        }
        momentum_transfer = Some(copy_circuit_momentum(
            source,
            &temporary.0,
            config.denoiser.circuit_states,
            legacy_transition,
            retired_revision.is_none() && (options.clear_pending || policy_changed),
            &device,
        )?);
        updated_files.extend([OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM]);
    }

    let h159_mapped = lifted.iter().filter(|parameter| parameter.transfer.head_method().is_none()).map(|parameter| json!({
        "source": parameter.source.name,
        "source_param_id": parameter.source.param_id,
        "target": parameter.target_name,
        "target_param_id": parameter.target_id,
        "adam_state_transferred": lifted_adam.contains(&parameter.target_id),
    })).collect::<Vec<_>>();
    if !h159_mapped.is_empty() || h159.add_terminal_relay {
        manifest.ablation_switches.insert("encoder_bridge_upgrade".into(), "h159_untied_banks_four_definition_heads_final_relay".into());
    }
    manifest.ablation_switches.insert(CIRCUIT_UPGRADE.into(), CIRCUIT_EXECUTION_IDENTITY.into());
    manifest.ablation_switches.insert("content_supervision_policy".into(), CONTENT_SUPERVISION_POLICY.into());
    let head_mapped = lifted.iter().filter_map(|parameter| parameter.transfer.head_method().map(|method| json!({
        "source": parameter.source.name,
        "source_param_id": parameter.source.param_id,
        "target": parameter.target_name,
        "target_param_id": parameter.target_id,
        "method": method,
        "adam_state_transferred": lifted_adam.contains(&parameter.target_id),
        "adam_state_reset": has_resume && !parameter.transfer.keeps_adam(),
    }))).collect::<Vec<_>>();
    let span_strength_clamps = match head.get(SPAN_STRENGTH) {
        Some((old, TensorTransfer::InvertSpanSoftplus)) => span_strengths(old)?.into_iter().enumerate()
            .filter(|&(_, value)| value <= 0.0)
            .map(|(role, value)| json!({"role": role, "signed_strength": value, "positive_floor": SPAN_STRENGTH_FLOOR}))
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    let new_pointer_parameters = [BYTE_SOURCE, HIDDEN_START_BYTE_SCALE].into_iter()
        .filter(|name| added_names.iter().any(|added| added.as_str() == *name))
        .collect::<Vec<_>>();
    let retired_span_receipt = retired_span.into_iter().map(|parameter| json!({
        "source": parameter.name,
        "source_param_id": parameter.param_id,
        "adam_state_removed": parameter.param_id.is_some_and(|id| retired_span_adam.contains(&id)),
    })).collect::<Vec<_>>();
    let mut report = json!({
        "source_manifest_sha256": hash,
        "optimizer_steps": manifest.optimizer_steps,
        "copied_tensors": copied_names.len(),
        "reset_tensors": reset_names,
        "added_tensors": added_names,
        "reshaped_tensors": reshaped_names,
        "dropped_tensors": dropped_names,
        "optimizer_kept_param_ids": optimizer_kept_ids,
        "optimizer_dropped_param_ids": optimizer_dropped_ids,
        "policy_changed": policy_changed,
        "pending_circuit_cleared": momentum_transfer.is_some_and(CircuitMomentumTransfer::pending_cleared),
        "circuit_momentum_transfer": momentum_transfer.map(CircuitMomentumTransfer::report_name),
        "circuit_transition_transfer": if legacy_transition {
            if source_by_name.contains_key(RETIRED_TRANSITION_RESIDUAL) { "lift_typed_residual" } else { "repeat_shared_rows" }
        } else { "copy_five_edges" },
        "folded_source_query_into_step_bias": folded_source_query,
        "relay_mixer_transfers": relay_mapped,
        "h149_new_circuit_tensors": h149_initialized,
        "relay_norm_gain_initialized_to_one": added_names.iter().any(|name| name == RELAY_NORM),
        "definition_score_bias_dropped": dropped_names.iter().any(|name| name == RETIRED_DEFINITION_BIAS),
        "h159_mapped_tensors": h159_mapped,
        "h159_new_terminal_relay_tensors": if h159.add_terminal_relay { &TERMINAL_RELAY[..] } else { &[] },
        "head_mapped_tensors": head_mapped,
        "head_new_pointer_tensors": new_pointer_parameters,
        "head_retired_span_projection": retired_span_receipt,
        "span_strength_clamps": span_strength_clamps,
    });
    if let Some(retired_names) = retired_revision {
        merge_json(&mut report, &revision::verify_transfer(
            source, &temporary.0, &source_by_name, retired_names, &warm_fresh, &zero_at_start, !from_set_check, has_resume,
        )?);
        report["model"] = json!(config.model);
        report["reverse_policy"] = json!(config.reverse_policy);
        report["report_policy"] = json!(config.report_policy);
    }
    merge_json(&mut report, &config_report);
    write_json(&temporary.0.join(MIGRATION_REPORT_FILE), &report)?;
    update_files(&temporary.0, &mut manifest, &updated_files)?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
    // The returned receipt can identify the final manifest. The checksummed report
    // stored inside that manifest cannot include this hash.
    report["target_manifest_sha256"] = json!(checksum(&temporary.0.join(MANIFEST_FILE))?);
    unchanged(source, &original, &hash)?;
    closed_bundle(&temporary.0)?;
    if has_resume {
        verified_training_resume(&temporary.0, &manifest)?;
    }
    super::super::checkpoint_bundle::load_bundle(&temporary.0, &device)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0, target)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::production_circuit_optimizer::CircuitMomentum;

    fn tensor(name: &str, id: u64, shape: &[usize], values: &[f32]) -> Tensor {
        bridge::from_data(TensorData::new(values.to_vec(), shape.to_vec()), name.into(), Some(id))
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        bridge::to_data(tensor).unwrap().to_vec::<f32>().unwrap()
    }

    fn saved_adam(weights: &[&Tensor]) -> AdamState {
        let mut state = AdamState::default();
        for weight in weights {
            let id = weight.param_id.unwrap();
            state.paths.insert(id.to_string(), weight.name.clone());
            state.scalars.insert(format!("{id}.__rank"), Scalar::from(weight.shape.len()));
            state.scalars.insert(format!("{id}.momentum.time"), Scalar::from(19usize));
            for (field, scale) in [("momentum.moment_1", 0.125), ("momentum.moment_2", 0.25)] {
                let values = values(weight).into_iter().map(|value| value.abs() * scale).collect::<Vec<_>>();
                state.moments.push(tensor(&format!("{id}.{field}"), id, &weight.shape, &values));
            }
        }
        state
    }

    fn check_warm_start(source_model: &str) {
        let root = super::super::TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let source = super::super::tests::native_bundle(&root.0, 2);
        let target = root.0.join("warm-start");
        let mut manifest = closed_bundle(&source).unwrap();
        let mut config = read_json(&source.join(CONFIG_FILE)).unwrap();
        config["model"] = json!(source_model);
        config["reverse_policy"] = json!("original_revision_fixture");
        config["report_policy"] = json!("original_report_fixture");
        config["guidance"]["dependence_threshold"] = json!(0.05);
        if source_model == revision::FIELDWISE_MODEL {
            config["guidance"]["decoding_temperature"] = json!(0.1);
        }
        write_json(&source.join(CONFIG_FILE), &config).unwrap();
        for key in ["model", "reverse_policy", "report_policy"] {
            manifest.ablation_switches.insert(key.into(), config[key].as_str().unwrap().into());
        }

        let load_owned = |path: &Path| {
            let reader = Reader::from_file_exact(path).unwrap();
            let (metadata, scalars) = (reader.metadata().clone(), reader.scalars().clone());
            let tensors = reader.into_tensors().unwrap().into_iter().map(|tensor| {
                let bytes = burn::tensor::Bytes::from_bytes_vec(tensor.to_bytes().unwrap().to_vec());
                Tensor::new(tensor.name, tensor.dtype, tensor.shape.to_vec(), tensor.param_id, bytes)
            }).collect::<Vec<_>>();
            (tensors, metadata, scalars)
        };
        let weights_path = source.join(WEIGHTS_FILE);
        let (mut weights, weight_meta, weight_scalars) = load_owned(&weights_path);
        // No earlier model holds the keep network, the count prior or Adam state for them.
        let target_names = weights.iter().map(|tensor| tensor.name.clone()).collect::<BTreeSet<_>>();
        let fresh = revision::fresh_parameters(Some(source_model), &BTreeMap::new(), &target_names);
        let keep_ids = weights.iter().filter(|tensor| fresh.contains(&tensor.name.as_str()))
            .filter_map(|tensor| tensor.param_id).collect::<BTreeSet<_>>();
        assert_eq!(keep_ids.len(), fresh.len());
        let keep_shapes = weights.iter().filter(|tensor| revision::is_keep_parameter(&tensor.name))
            .map(|tensor| (tensor.name.clone(), tensor.shape.to_vec())).collect::<BTreeMap<_, _>>();
        weights.retain(|tensor| !fresh.contains(&tensor.name.as_str()));
        let of_keep = |key: &str| key.split('.').next().and_then(|id| id.parse::<u64>().ok()).is_some_and(|id| keep_ids.contains(&id));
        let max_id = weights.iter().filter_map(|tensor| tensor.param_id).max().unwrap();
        let retired_names = revision::retired_parameters(Some(source_model)).unwrap();
        // An earlier keep network's tensor that the new one names alike has the new shape and trained
        // (nonzero) values, so a copy would pass for it.
        let old_parameters = retired_names.iter().enumerate().map(|(index, name)| match keep_shapes.get(*name) {
            Some(shape) => tensor(name, max_id + index as u64 + 1, shape, &vec![0.5; shape.iter().product()]),
            None => tensor(name, max_id + index as u64 + 1, &[2], &[0.5, 1.0]),
        }).collect::<Vec<_>>();
        let old_ids = old_parameters.iter().filter_map(|tensor| tensor.param_id).collect::<BTreeSet<_>>();
        let references = old_parameters.iter().collect::<Vec<_>>();
        let old_revision_adam = saved_adam(&references);
        weights.extend(old_parameters);
        // Saved raw strengths under the earlier form: 0 gives ln 2, 1.5 a larger strength.
        let saved_evidence = [0.0f32, 1.5];
        let evidence = weights.iter_mut().find(|tensor| tensor.name == revision::SOFT_EVIDENCE).unwrap();
        *evidence = tensor(revision::SOFT_EVIDENCE, evidence.param_id.unwrap(), &[2], &saved_evidence);
        write_pack(&weights_path, weights, weight_meta, weight_scalars).unwrap();
        let optimizer_path = source.join(OPTIMIZER_FILE);
        let (mut moments, mut paths, mut scalars) = load_owned(&optimizer_path);
        moments.retain(|tensor| !tensor.param_id.is_some_and(|id| keep_ids.contains(&id)));
        paths.retain(|key, _| !of_keep(key.as_str()));
        scalars.retain(|key, _| !of_keep(key.as_str()));
        moments.extend(old_revision_adam.moments);
        paths.extend(old_revision_adam.paths);
        scalars.extend(old_revision_adam.scalars);
        write_pack(&optimizer_path, moments, paths, scalars).unwrap();
        super::super::super::production_checkpoint::write_optimizer_inventory(&source).unwrap();

        let momentum_path = source.join(MOMENTUM);
        let (mut momentum, meta, scalars) = load_owned(&momentum_path);
        for register in momentum.iter_mut().filter(|tensor| tensor.name.starts_with("pending.")) {
            *register = tensor(&register.name, register.param_id.unwrap(), &register.shape,
                &vec![1.0; register.shape.iter().product()]);
        }
        write_pack(&momentum_path, momentum, meta, scalars).unwrap();
        update_files(&source, &mut manifest, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, MOMENTUM]).unwrap();
        write_json(&source.join(MANIFEST_FILE), &manifest).unwrap();
        let source_hash = checksum(&source.join(MANIFEST_FILE)).unwrap();

        let report = convert_migrate(&source, &target, &source_hash, &MigrateOptions::default()).unwrap();
        assert_eq!(report["source_manifest_sha256"], source_hash);
        assert_eq!(report["target_manifest_sha256"], checksum(&target.join(MANIFEST_FILE)).unwrap());
        for check in [
            "preserved_weights_adam_moments_and_clocks_verified", "preserved_shared_weights_verified",
            "loader_seed_and_schedule_verified", "preserved_circuit_momentum_verified",
            "fresh_keep_network_ids_and_empty_adam_verified", "fresh_count_prior_ids_and_empty_adam_verified",
        ] {
            assert_eq!(report[check], true, "{check}");
        }
        let mut names = retired_names.iter().copied().filter(|name| !keep_shapes.contains_key(*name)).collect::<Vec<_>>();
        names.sort_unstable();
        assert_eq!(report["dropped_tensors"], json!(names));
        let mut added = report["added_tensors"].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect::<Vec<_>>();
        added.sort_unstable();
        let mut keep = fresh.clone();
        keep.sort_unstable();
        assert_eq!(added, keep);
        assert_eq!(report["optimizer_dropped_param_ids"], retired_names.len());
        assert_eq!(report["retired_revision_adam_param_ids"].as_array().unwrap().len(), retired_names.len());
        assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(), source_hash);
        assert_eq!(checksum(&target.join(MOMENTUM)).unwrap(), checksum(&source.join(MOMENTUM)).unwrap());
        assert_eq!(checksum(&target.join(RESUME_FILE)).unwrap(), checksum(&source.join(RESUME_FILE)).unwrap());
        let config = read_json(&target.join(CONFIG_FILE)).unwrap();
        assert_eq!(config["model"], crate::config::TRIPLET_MODEL);
        assert!(config["guidance"].get("decoding_temperature").is_none());
        assert!(config["guidance"].get("dependence_threshold").is_none());
        // The fresh keep network keeps nothing on an ordinary call. Its output layers start at zero.
        let (weights, _, _) = load_owned(&target.join(WEIGHTS_FILE));
        for layer in ["decision_output", "set_check_output", "reopen_output"] {
            for part in ["weight", "bias"] {
                let name = format!("{}{layer}.{part}", revision::KEEP_NETWORK);
                let output = weights.iter().find(|tensor| tensor.name == name).unwrap();
                assert!(values(output).iter().all(|&value| value == 0.0), "{name}");
            }
        }
        // Every soft-evidence strength is the one the source gave: softplus(raw') = 9σ(raw − c).
        let evidence = weights.iter().find(|tensor| tensor.name == revision::SOFT_EVIDENCE).unwrap();
        let offset = (9.0 / std::f64::consts::LN_2 - 1.0).ln();
        for (&raw, &rewritten) in saved_evidence.iter().zip(&values(evidence)) {
            let before = 9.0 / (1.0 + (offset - f64::from(raw)).exp());
            let after = f64::from(rewritten).exp().ln_1p();
            assert!((after - before).abs() < 1e-6, "strength {before} became {after}");
        }
        assert!((f64::from(values(evidence)[0]).exp().ln_1p() - std::f64::consts::LN_2).abs() < 1e-6);
        assert_eq!(report["soft_evidence_strengths_preserved_verified"], true);
        // Every new keep and count prior tensor has a fresh ID and no Adam entry; every retired one has none left.
        let new_ids = weights.iter().filter(|tensor| fresh.contains(&tensor.name.as_str()))
            .filter_map(|tensor| tensor.param_id).collect::<BTreeSet<_>>();
        assert_eq!(new_ids.len(), fresh.len());
        assert!(new_ids.is_disjoint(&old_ids), "every keep tensor has a new ID, those named as before included");
        for name in retired_names.iter().filter(|name| keep_shapes.contains_key(**name)) {
            let fresh = weights.iter().find(|tensor| tensor.name == *name).unwrap();
            assert!(values(fresh).iter().any(|&value| value != 0.5), "{name} is fresh, not the earlier network's");
        }
        let target_adam = AdamState::read(&target.join(OPTIMIZER_FILE)).unwrap();
        let held = target_adam.paths.keys().filter_map(|key| key.parse::<u64>().ok()).collect::<BTreeSet<_>>();
        assert!(held.is_disjoint(&new_ids), "a fresh keep tensor has no Adam state");
        for name in retired_names {
            assert!(weights.iter().all(|tensor| tensor.name != *name || keep_shapes.contains_key(*name)),
                "retired tensor {name} is gone");
        }
    }

    #[test]
    fn migrate_memoryless_keep_network_is_replaced_and_everything_else_is_untouched_cpu() {
        check_warm_start(revision::MEMORYLESS_KEEP_MODEL);
    }

    #[test]
    fn migrate_recurrent_keep_network_is_replaced_whole_and_everything_else_is_untouched_cpu() {
        check_warm_start(revision::RECURRENT_KEEP_MODEL);
    }

    #[test]
    fn migrate_v26_replaces_the_whole_keep_network_cpu() {
        check_warm_start(revision::SCALED_KEEP_MODEL);
    }

    /// H172: a v27 bundle keeps its fitted keep network, count prior and soft-evidence values; the
    /// migration adds only the reopen output, at zero, with fresh IDs and no Adam state.
    #[test]
    fn migrate_v27_adds_the_reopen_output_at_zero_and_keeps_the_keep_network_cpu() {
        let root = super::super::TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let source = super::super::tests::native_bundle(&root.0, 2);
        let target = root.0.join("reopen");
        let mut manifest = closed_bundle(&source).unwrap();
        let mut config = read_json(&source.join(CONFIG_FILE)).unwrap();
        config["model"] = json!(revision::SET_CHECK_MODEL);
        write_json(&source.join(CONFIG_FILE), &config).unwrap();
        manifest.ablation_switches.insert("model".into(), revision::SET_CHECK_MODEL.into());
        let load = |path: &Path| {
            let reader = Reader::from_file_exact(path).unwrap();
            let (metadata, scalars) = (reader.metadata().clone(), reader.scalars().clone());
            let tensors = reader.into_tensors().unwrap().into_iter().map(|tensor| {
                let bytes = burn::tensor::Bytes::from_bytes_vec(tensor.to_bytes().unwrap().to_vec());
                Tensor::new(tensor.name, tensor.dtype, tensor.shape.to_vec(), tensor.param_id, bytes)
            }).collect::<Vec<_>>();
            (tensors, metadata, scalars)
        };
        let reopen = ["denoiser.keep_network.reopen_output.weight", "denoiser.keep_network.reopen_output.bias"];
        let (mut weights, meta, scalars) = load(&source.join(WEIGHTS_FILE));
        let reopen_ids = weights.iter().filter(|tensor| reopen.contains(&tensor.name.as_str())).filter_map(|tensor| tensor.param_id).collect::<BTreeSet<_>>();
        weights.retain(|tensor| !reopen.contains(&tensor.name.as_str()));
        let kept = weights.iter().find(|tensor| tensor.name == "denoiser.keep_network.decision_output.weight")
            .map(|tensor| (tensor.param_id, values(tensor))).unwrap();
        write_pack(&source.join(WEIGHTS_FILE), weights, meta, scalars).unwrap();
        let of_reopen = |key: &str| key.split('.').next().and_then(|id| id.parse::<u64>().ok()).is_some_and(|id| reopen_ids.contains(&id));
        let (mut moments, mut paths, mut scalars) = load(&source.join(OPTIMIZER_FILE));
        moments.retain(|tensor| !tensor.param_id.is_some_and(|id| reopen_ids.contains(&id)));
        paths.retain(|key, _| !of_reopen(key.as_str()));
        scalars.retain(|key, _| !of_reopen(key.as_str()));
        write_pack(&source.join(OPTIMIZER_FILE), moments, paths, scalars).unwrap();
        super::super::super::production_checkpoint::write_optimizer_inventory(&source).unwrap();
        update_files(&source, &mut manifest, &[CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE]).unwrap();
        write_json(&source.join(MANIFEST_FILE), &manifest).unwrap();
        let source_hash = checksum(&source.join(MANIFEST_FILE)).unwrap();
        let report = convert_migrate(&source, &target, &source_hash, &MigrateOptions::default()).unwrap();
        let mut added = report["added_tensors"].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect::<Vec<_>>();
        added.sort_unstable();
        assert_eq!(added, ["denoiser.keep_network.reopen_output.bias", "denoiser.keep_network.reopen_output.weight"]);
        assert_eq!(read_json(&target.join(CONFIG_FILE)).unwrap()["model"], crate::config::TRIPLET_MODEL);
        let (weights, _, _) = load(&target.join(WEIGHTS_FILE));
        for name in reopen {
            assert!(values(weights.iter().find(|tensor| tensor.name == name).unwrap()).iter().all(|&value| value == 0.0), "{name}");
        }
        let after = weights.iter().find(|tensor| tensor.name == "denoiser.keep_network.decision_output.weight").unwrap();
        assert_eq!((after.param_id, values(after)), kept, "the fitted keep network is kept");
        assert_eq!(report["preserved_shared_weights_verified"], true);
    }

    #[test]
    fn migrate_circuit_revision_adds_the_keep_network_and_strips_the_threshold_cpu() {
        check_warm_start(revision::CIRCUIT_REVISION_MODEL);
    }

    #[test]
    fn migrate_bandit_revision_keeps_shared_weights_adam_and_resume_cpu() {
        check_warm_start(revision::BANDIT_MODEL);
    }

    #[test]
    fn migrate_fieldwise_revision_keeps_shared_weights_adam_and_resume_cpu() {
        check_warm_start(revision::FIELDWISE_MODEL);
    }

    #[test]
    fn wave5_migrate_transition_rows_and_intrinsic_adam_cpu() {
        let w = [0.75f32.ln(), 0.25f32.ln(), -0.0, -100.0];
        let old = tensor(TRANSITION, 1, &[2, 2], &w);
        let fresh = tensor(TRANSITION, 11, &[CHAIN_FIELDS, 2, 2], &[0.0; CHAIN_FIELDS * 4]);
        let mut source = BTreeMap::from([(TRANSITION.into(), old.clone())]);
        let (shared, legacy) = intrinsic_transition(&source, &fresh).unwrap();
        assert!(legacy);
        let old_bytes = old.to_bytes().unwrap();
        assert!(shared.to_bytes().unwrap().chunks_exact(old_bytes.len()).all(|edge| edge == &old_bytes[..]));

        let delta = [0.0, 3.0f32.ln(), -0.25, 1.0, 0.0, 0.0, 0.0, 0.0,
            4.0, -4.0, 0.0, 0.0, -4.0, 4.0, 0.0, 0.0];
        let residual = tensor(RETIRED_TRANSITION_RESIDUAL, 2, &[CHAIN_FIELDS - 1, 2, 2], &delta);
        source.insert(RETIRED_TRANSITION_RESIDUAL.into(), residual.clone());
        let (lifted, legacy) = intrinsic_transition(&source, &fresh).unwrap();
        assert!(legacy);
        assert_eq!(lifted.param_id, old.param_id);
        assert_eq!(&lifted.to_bytes().unwrap()[..old_bytes.len()], &old_bytes[..]);
        let values = values(&lifted);
        assert!((values[4].exp() - 0.5).abs() < 1e-6);
        assert!((values[5].exp() - 0.5).abs() < 1e-6);
        assert!(values[8..10].iter().zip(&w).all(|(value, old)| (value - old).abs() < 1e-6));
        assert!(values[12] > values[13] && values[16] < values[17]);

        let residual_adam = saved_adam(&[&residual]);
        residual_adam.reject_intrinsic(&old).unwrap();
        let (adam, copied, discarded) = residual_adam.copy_unchanged(&BTreeSet::from([1])).unwrap();
        assert_eq!((copied, discarded), (0, 1));
        assert!(adam.paths.is_empty() && adam.scalars.is_empty() && adam.moments.is_empty());
        assert!(saved_adam(&[&old]).reject_intrinsic(&old).is_err());
        let mut scalar_only = AdamState::default();
        scalar_only.scalars.insert("1.momentum.time".into(), Scalar::from(2usize));
        assert!(scalar_only.reject_intrinsic(&old).is_err());

        source.insert(TRANSITION.into(), lifted.clone());
        assert!(intrinsic_transition(&source, &fresh).is_err());
        source.remove(RETIRED_TRANSITION_RESIDUAL);
        let (copy, legacy) = intrinsic_transition(&source, &fresh).unwrap();
        assert!(!legacy);
        assert_eq!(copy.param_id, lifted.param_id);
        assert_eq!(&copy.to_bytes().unwrap()[..], &lifted.to_bytes().unwrap()[..]);
    }

    #[test]
    fn wave5_migrate_head_inputs_graph_and_adam_cpu() {
        const HIDDEN: usize = 2;
        const FIELD_ROWS: usize = 5 * HIDDEN + 2 * CHAIN_FIELDS;
        const LINKER_PREFIX: usize = 9 * HIDDEN + 18;
        let shapes = [
            (FIELD_QUERY_INPUT, vec![FIELD_ROWS, 4], vec![FIELD_ROWS + 10, 4]),
            (LINKER_INPUT, vec![LINKER_PREFIX + 3, 2], vec![LINKER_PREFIX + 9, 2]),
            (GRAPH_INPUTS[0], vec![2, 2], vec![2, 4]),
            (GRAPH_INPUTS[1], vec![2], vec![4]),
            (GRAPH_INPUTS[2], vec![2, 2], vec![2, 4]),
            (GRAPH_INPUTS[3], vec![2], vec![4]),
            (GRAPH_OUTPUTS[0], vec![2, 2], vec![4, 2]),
            (GRAPH_OUTPUTS[1], vec![2, 2], vec![4, 2]),
        ];
        let mut source = BTreeMap::new();
        let mut fresh = Vec::new();
        for (i, (name, old_shape, new_shape)) in shapes.iter().enumerate() {
            let old = (0..old_shape.iter().product::<usize>()).map(|j| (j + 1) as f32).collect::<Vec<_>>();
            source.insert(name.to_string(), tensor(name, i as u64 + 1, old_shape, &old));
            let new = vec![-0.25; new_shape.iter().product()];
            fresh.push(tensor(name, i as u64 + 101, new_shape, &new));
        }
        let lifts = head_transfers(&source, &fresh, &BTreeSet::new(), HIDDEN).unwrap();
        let old_adam = saved_adam(&source.values().collect::<Vec<_>>());
        let mut adam = AdamState::default();
        let mut weights = BTreeMap::new();
        for target in &fresh {
            let (old, transfer) = lifts[target.name.as_str()];
            assert!(transfer.keeps_id());
            let parameter = LiftedParameter {
                source: old, target_name: target.name.clone(), target_id: old.param_id.unwrap(),
                target_shape: target.shape.to_vec(), transfer,
            };
            weights.insert(target.name.clone(), parameter.tensor(target).unwrap());
            assert!(adam.copy_lifted(&parameter, &old_adam).unwrap());
        }
        let actual = |name| values(&weights[name]);
        let old = |name| values(&source[name]);
        assert_eq!(actual(FIELD_QUERY_INPUT), [old(FIELD_QUERY_INPUT), vec![0.0; 40]].concat());
        let linker = old(LINKER_INPUT);
        assert_eq!(actual(LINKER_INPUT), [
            &linker[..LINKER_PREFIX * 2], &[0.0; 12], &linker[LINKER_PREFIX * 2..],
        ].concat());
        for name in GRAPH_INPUTS {
            let old_values = old(name);
            let expanded = actual(name);
            assert!(old_values.chunks_exact(2).zip(expanded.chunks_exact(4)).all(|(old, new)| {
                old == &new[..2] && new[2..] == [-0.25; 2]
            }));
            let old_id = source[name].param_id;
            let moment = adam.moments.iter().find(|t| t.param_id == old_id && t.name.ends_with("moment_1")).unwrap();
            let moment = values(moment);
            assert!(old_values.chunks_exact(2).zip(moment.chunks_exact(4)).all(|(old, new)| {
                new == &[old[0] * 0.125, old[1] * 0.125, 0.0, 0.0]
            }));
        }
        for name in GRAPH_OUTPUTS {
            assert_eq!(actual(name), [old(name), vec![0.0; 4]].concat());
        }
        assert_eq!(adam.paths, old_adam.paths);
        assert_eq!(adam.scalars, old_adam.scalars);
        for moment in &adam.moments {
            let path = &adam.paths[&moment.param_id.unwrap().to_string()];
            if !GRAPH_INPUTS.contains(&path.as_str()) {
                let old = old_adam.moments.iter().find(|old| moment.name == old.name).unwrap();
                let scale = if moment.name.ends_with("moment_1") { 0.125 } else { 0.25 };
                assert_eq!(values(moment), actual(path).into_iter().map(|value| value * scale).collect::<Vec<_>>());
                assert_eq!(old.param_id, moment.param_id);
            }
        }
        assert!(head_transfers(&weights, &fresh, &BTreeSet::new(), HIDDEN).unwrap().is_empty());
    }

    #[test]
    fn wave5_migrate_new_head_parameters_and_folded_bias_cpu() {
        let bias = tensor(STEP_BIAS, 1, &[2], &[0.5, 0.25]);
        let query = tensor(RETIRED_SOURCE_QUERY, 2, &[2], &[-0.75, 0.25]);
        let fresh = tensor(STEP_BIAS, 11, &[2], &[0.0; 2]);
        let folded = fold_source_query(&bias, &query, &fresh).unwrap();
        assert_eq!(folded.param_id, bias.param_id);
        assert_eq!(values(&folded), [-0.25, 0.5]);
        let adam = saved_adam(&[&bias, &query]);
        let (kept, copied, discarded) = adam.copy_unchanged(&BTreeSet::from([1])).unwrap();
        assert_eq!((copied, discarded), (1, 1));
        assert_eq!(kept.scalars["1.momentum.time"], adam.scalars["1.momentum.time"]);
        for moment in &kept.moments {
            let old = adam.moments.iter().find(|old| old.name == moment.name).unwrap();
            assert_eq!(&moment.to_bytes().unwrap()[..], &old.to_bytes().unwrap()[..]);
        }

        let mut next = 30;
        let mut added = vec![(ENDPOINT_INTERACTION_OUT.to_string(), vec![2, 2], 0.0)];
        for prefix in ["denoiser.graph", "denoiser.graph_final"] {
            added.push((format!("{prefix}.update_gate.weight"), vec![2, 4], 0.0));
            added.push((format!("{prefix}.update_gate.bias"), vec![4], 1.0));
        }
        for prefix in ["denoiser.sparse_global_attention_1", "denoiser.sparse_global_attention_2"] {
            added.push((format!("{prefix}.norm_gate"), vec![3], 0.0));
            for norm in ["query_norm", "key_norm", "value_norm"] {
                added.push((format!("{prefix}.{norm}.gamma"), vec![2], 1.0));
            }
        }
        for (i, (name, shape, expected)) in added.into_iter().enumerate() {
            let count = shape.iter().product();
            let fresh = tensor(&name, 12, &shape, &vec![0.75; count]);
            let (tensor, origin) = copy_or_initialize_parameter(fresh, None, &mut next).unwrap();
            assert!(matches!(origin, ParameterOrigin::Added));
            assert_eq!(tensor.param_id, Some(30 + i as u64));
            assert!(!kept.paths.contains_key(&tensor.param_id.unwrap().to_string()));
            assert_eq!(values(&tensor), vec![expected; count]);
        }
    }

    #[test]
    fn wave5_migrate_distinct_encoder_banks_and_relay_mixers_cpu() {
        let mut source = BTreeMap::new();
        let mut fresh = Vec::new();
        for (i, name) in BANK_WEIGHTS.into_iter().enumerate() {
            source.insert(name.into(), tensor(name, i as u64 + 1, &[1, 2], &[-0.0, i as f32 + 0.5]));
            fresh.push(tensor(name, i as u64 + 11, &[3, 2], &[0.0; 6]));
        }
        let banks = H159Plan::new(&source, &fresh, false).unwrap();
        let old_adam = saved_adam(&source.values().collect::<Vec<_>>());
        let mut adam = AdamState::default();
        for target in &fresh {
            let (old, transfer) = banks.lifts[target.name.as_str()];
            assert!(transfer.keeps_id());
            let parameter = LiftedParameter {
                source: old, target_name: target.name.clone(), target_id: old.param_id.unwrap(),
                target_shape: target.shape.to_vec(), transfer,
            };
            let lifted = parameter.tensor(target).unwrap();
            assert_eq!(lifted.param_id, old.param_id);
            assert_eq!(&values(&lifted)[..4], &[1.0, 0.0, 0.0, 1.0]);
            assert_eq!(&lifted.to_bytes().unwrap()[4 * size_of::<f32>()..], &old.to_bytes().unwrap()[..]);
            assert!(adam.copy_lifted(&parameter, &old_adam).unwrap());
        }
        assert_eq!(adam.paths, old_adam.paths);
        assert_eq!(adam.scalars, old_adam.scalars);
        for (new, old) in adam.moments.iter().zip(old_adam.moments.iter()) {
            assert_eq!(new.param_id, old.param_id);
            assert_eq!(values(new), [vec![0.0; 4], values(old)].concat());
        }

        for hybrid_indices in [&[5, 10][..], &[5, 11, 12, 18][..]] {
            let mut mixer_source = BTreeMap::new();
            let mut mixer_target = Vec::new();
            let mut mapped_source = BTreeMap::new();
            for &i in hybrid_indices {
                for (j, suffix) in RELAY_OHC_PARAMETERS.into_iter().enumerate() {
                    let name = format!("encoder.backbone.stages.{i}.ohc.{suffix}");
                    let relay = format!("encoder.backbone.stages.{i}{RELAY_OHC}{suffix}");
                    mixer_source.insert(name.clone(), tensor(&name, j as u64 + 1, &[2], &[0.0; 2]));
                    mapped_source.insert(name.clone(), tensor(&name, j as u64 + 11, &[2], &[-0.0, i as f32]));
                    mixer_target.push(tensor(&relay, j as u64 + 21, &[2], &[0.75; 2]));
                }
            }
            let relay = relay_mixer_transfers(&mixer_source, &mixer_target).unwrap();
            assert_eq!(relay.len(), hybrid_indices.len() * RELAY_OHC_PARAMETERS.len());
            let mut next = 100;
            for target in &mixer_target {
                let mapped = &mapped_source[&relay[&target.name]];
                let copy = copy_relay_mixer_parameter(target.clone(), mapped, &mut next).unwrap();
                assert_eq!(&copy.to_bytes().unwrap()[..], &mapped.to_bytes().unwrap()[..]);
                assert_eq!(copy.param_id, Some(next - 1));
                mixer_source.insert(copy.name.clone(), copy);
            }
            assert!(relay_mixer_transfers(&mixer_source, &mixer_target).unwrap().is_empty());
            mixer_source.remove(&mixer_target[0].name);
            assert!(relay_mixer_transfers(&mixer_source, &mixer_target).is_err());
        }
    }

    #[test]
    fn h149_migrate_rejects_partial_native_tensor_groups_cpu() {
        let target = H149_ZERO_TENSORS.into_iter().chain(H149_FRESH_TENSORS).enumerate()
            .map(|(index, name)| tensor(name, index as u64 + 1, &[2], &[0.25, 0.5]))
            .collect::<Vec<_>>();
        let mut source = BTreeMap::new();
        assert!(check_h149_schema(&source, &target, false).is_ok());
        assert!(check_h149_schema(&source, &target, true).is_err());
        source.extend(target.iter().map(|t| (t.name.clone(), t.clone())));
        assert!(check_h149_schema(&source, &target, true).is_ok());
        for fresh in &target {
            let old = source.remove(&fresh.name).unwrap();
            assert!(check_h149_schema(&source, &target, false).is_err(), "accepted missing {}", old.name);
            source.insert(old.name.clone(), old);
        }
        source.insert(H149_ZERO_TENSORS[0].into(), tensor(H149_ZERO_TENSORS[0], 91, &[1], &[0.0]));
        assert!(check_h149_schema(&source, &target, true).is_err());
    }

    #[test]
    fn h149_migrate_warm_start_preserves_circuit_and_optimizer_cpu() {
        use burn::{module::Param, prelude::{Device, Tensor as BurnTensor}, tensor::activation::log_softmax};
        use dre_relations::{chain_circuit::{ByteConditionals, ChainCircuitConfig, ChainEvidence, FieldEvidence, HeadOutputs},
            plan::SlotPlan, pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument}};

        const PREFIX: &str = "denoiser.chain_circuit.";
        const S: usize = 4;
        const H: usize = 4;
        const G: usize = 2;
        const Q: usize = 2;
        const N: usize = 2;
        const R: usize = 3;
        fn fixture<const D: usize>(shape: [usize; D], offset: usize, device: &Device) -> BurnTensor<D> {
            let values = (0..shape.iter().product::<usize>()).map(|i| (((i * 13 + offset) % 17) as f32 - 8.0) / 8.0).collect::<Vec<_>>();
            BurnTensor::from_data(TensorData::new(values, shape), device)
        }
        fn observed<const D: usize>(tensor: BurnTensor<D>) -> Vec<f32> {
            tensor.into_data().to_vec::<f32>().unwrap()
        }

        let device = Device::cpu();
        let config = ChainCircuitConfig::new(H).with_states(S).with_gate_groups(G);
        let mut old = config.init(&device);
        old.initial = Param::from_tensor(log_softmax(fixture([S], 1, &device), 0).detach());
        let shared_log_w = log_softmax(fixture([S,S], 2, &device), 1).detach();
        old.transition = Param::from_tensor(BurnTensor::stack(vec![shared_log_w.clone(); CHAIN_FIELDS], 0));
        old.relation_projection.weight = Param::from_tensor(fixture([H,S], 3, &device).detach());
        for (role, projection) in old.endpoint_projection.iter_mut().enumerate() {
            projection.weight = Param::from_tensor(fixture([H,S], 4 + role, &device).detach());
        }
        for projection in &mut old.endpoint_position_out {
            projection.weight = Param::from_tensor(BurnTensor::zeros([H,S], &device).detach());
        }

        let workspace = TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let schemas = [workspace.0.join("source-schema.bpk"), workspace.0.join("target-schema.bpk")];
        let target_model = config.init(&device);
        let mut packs = [&old, &target_model].into_iter().zip(&schemas).map(|(circuit, path)| {
            let mut store = BurnpackStore::from_file(path).overwrite(true);
            circuit.save_into(&mut store).unwrap();
            let reader = Reader::from_file_exact(path).unwrap();
            let (metadata, scalars) = (reader.metadata().clone(), reader.scalars().clone());
            let weights = reader.into_tensors().unwrap().into_iter().map(|weight| {
                Tensor::new(format!("{PREFIX}{}", weight.name), weight.dtype, weight.shape.to_vec(),
                    weight.param_id, weight.to_bytes().unwrap())
            }).collect::<Vec<_>>();
            (weights, metadata, scalars)
        });
        let (mut original, _, _) = packs.next().unwrap();
        let (mut fresh, metadata, scalars) = packs.next().unwrap();
        original.retain(|t| !H149_ZERO_TENSORS.contains(&t.name.as_str()) && !H149_FRESH_TENSORS.contains(&t.name.as_str()));
        let old_transition = original.iter_mut().find(|t| t.name == TRANSITION).unwrap();
        *old_transition = bridge::from_data(shared_log_w.into_data(), TRANSITION.into(), old_transition.param_id);
        // Check the converter's exact zero initialization independently of the fresh model.
        for weight in &mut fresh {
            if H149_ZERO_TENSORS.contains(&weight.name.as_str()) {
                *weight = tensor(&weight.name, weight.param_id.unwrap(), &weight.shape, &vec![1.0; weight.shape.iter().product::<usize>()]);
            }
        }
        let gate_parameters = [
            ("denoiser.gate_head.transition.weight", vec![H,G*G]),
            ("denoiser.gate_head.transition.bias", vec![G*G]),
            ("denoiser.gate_head.initial.weight", vec![H,G]),
            ("denoiser.gate_head.initial.bias", vec![G]),
        ];
        let mut next = original.iter().chain(&fresh).filter_map(|t| t.param_id).max().unwrap() + 1;
        for (index, (name, shape)) in gate_parameters.iter().enumerate() {
            let values = (0..shape.iter().product::<usize>()).map(|i| (i as f32 - index as f32) / 16.0).collect::<Vec<_>>();
            original.push(tensor(name, next_parameter_id(&mut next).unwrap(), shape, &values));
            fresh.push(tensor(name, next_parameter_id(&mut next).unwrap(), shape, &vec![0.0; values.len()]));
        }
        let source = original.into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_,_>>();
        check_h149_schema(&source, &fresh, false).unwrap();
        let legacy_adam = saved_adam(&source.values().filter(|t| !super::super::super::checkpoint_bundle::is_intrinsic_parameter(&t.name)).collect::<Vec<_>>());
        let before = next;
        let mut kept = BTreeSet::new();
        let converted = fresh.iter().map(|fresh| {
            if fresh.name == TRANSITION {
                let (parameter, legacy) = intrinsic_transition(&source, fresh).unwrap();
                assert!(legacy);
                assert_eq!(parameter.param_id, source[TRANSITION].param_id);
                kept.insert(parameter.param_id.unwrap());
                return parameter;
            }
            let (parameter, origin) = copy_or_initialize_parameter(fresh.clone(), source.get(&fresh.name), &mut next).unwrap();
            match origin {
                ParameterOrigin::Copied => {
                    let old = &source[&fresh.name];
                    assert_eq!(parameter.param_id, old.param_id);
                    assert_eq!(&parameter.to_bytes().unwrap()[..], &old.to_bytes().unwrap()[..]);
                    kept.insert(parameter.param_id.unwrap());
                }
                ParameterOrigin::Added => {
                    assert!(parameter.param_id.unwrap() >= before);
                    let bytes = parameter.to_bytes().unwrap();
                    if H149_ZERO_TENSORS.contains(&parameter.name.as_str()) {
                        assert!(bytes.iter().all(|&b| b == 0));
                    } else {
                        assert!(H149_FRESH_TENSORS.contains(&parameter.name.as_str()));
                        assert_eq!(&bytes[..], &fresh.to_bytes().unwrap()[..]);
                    }
                }
                ParameterOrigin::Reshaped => panic!("unexpected resized parameter {}", parameter.name),
            }
            parameter
        }).collect::<Vec<_>>();
        assert_eq!(next - before, (H149_ZERO_TENSORS.len() + H149_FRESH_TENSORS.len()) as u64);
        let (adam, copied, discarded) = legacy_adam.copy_unchanged(&kept).unwrap();
        assert_eq!((copied, discarded), (legacy_adam.paths.len(), 0));
        assert_eq!(legacy_adam.paths, adam.paths);
        assert_eq!(legacy_adam.scalars, adam.scalars);
        for (original, retained) in legacy_adam.moments.iter().zip(&adam.moments) {
            assert_eq!(original.param_id, retained.param_id);
            assert_eq!(original.name, retained.name);
            assert_eq!(&original.to_bytes().unwrap()[..], &retained.to_bytes().unwrap()[..]);
        }
        super::super::super::checkpoint_bundle::validate_native_optimizer_inventory(&converted, &adam.moments,
            &adam.paths, &adam.scalars).unwrap();

        let path = workspace.0.join("migrated-circuit.bpk");
        let circuit_weights = converted.iter().filter_map(|weight| {
            let name = weight.name.strip_prefix(PREFIX)?;
            Some(Tensor::new(name.into(), weight.dtype, weight.shape.to_vec(), weight.param_id, weight.to_bytes().unwrap()))
        }).collect();
        write_pack(&path, circuit_weights, metadata, scalars).unwrap();
        let mut migrated = config.init(&device);
        let result = migrated.load_from(&mut BurnpackStore::from_file(&path)).unwrap();
        assert!(result.errors.is_empty() && result.skipped.is_empty() && result.unused.is_empty() && result.missing.is_empty(), "{result}");

        let layout = dre_core::DocumentLayout::one_document_per_row(&[N], N);
        let plan = SlotPlan::queries(&layout, &[vec![Q]]).unwrap();
        let context = SourcePointerContext::new(&plan, fixture([1,N,H], 5, &device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0,1),(1,2)] },
        ], BurnTensor::zeros([H], &device)).unwrap();
        let hidden = fixture([1,Q,H], 6, &device);
        let heads = |data: &dyn Fn(&str) -> TensorData| {
            let affine = |name, width| {
                let weight = data(&format!("denoiser.gate_head.{name}.weight"));
                let bias = data(&format!("denoiser.gate_head.{name}.bias"));
                (hidden.clone().reshape([Q,H]).matmul(BurnTensor::from_data(weight, &device))
                    + BurnTensor::<1>::from_data(bias, &device).reshape([1,width])).reshape([1,Q,width])
            };
            HeadOutputs {
                relations: fixture([R,H], 7, &device), relation_log_potential: fixture([1,Q,R], 8, &device), no_relation: 0,
                endpoint_log_potential: std::array::from_fn(|role| fixture([1,Q,N+1], 9+role, &device)
                    .mask_fill(context.outside.clone(), f32::NEG_INFINITY)),
                byte_conditionals: ByteConditionals { queries: fixture([4,Q,context.byte_classes], 13, &device),
                    source: fixture([1,N+1,context.byte_classes], 14, &device) },
                transition_log_gates: affine("transition", G*G).reshape([1,Q,G,G]),
                initial_log_gates: affine("initial", G), virtual_evidence: None,
            }
        };
        let original_heads = heads(&|name| bridge::to_data(&source[name]).unwrap());
        let new_heads = heads(&|name| bridge::to_data(converted.iter().find(|t| t.name == name).unwrap()).unwrap());
        let legacy_call = old.call(&context, &original_heads);
        let lifted_call = migrated.call_with_slot_hidden(&context, &new_heads, &hidden);
        let mut condition = [ChainEvidence::hidden(Q)];
        condition[0].fields[0][1] = FieldEvidence::EndpointValues(vec![PointerEndpoint { token: 0, byte_offset: 1 }]);
        let mut target = condition.clone();
        target[0].fields[0][0] = FieldEvidence::Values(vec![1]);
        target[0].fields[1][0] = FieldEvidence::Values(vec![0]);
        let original_nll = observed(legacy_call.event_nll(&target, &condition));
        assert!(original_nll[0].is_finite() && original_nll[0] > 0.0);
        assert_eq!(original_nll, observed(lifted_call.event_nll(&target, &condition)));
        let before = legacy_call.marginals(&condition);
        let after = lifted_call.marginals(&condition);
        assert_eq!(observed(before.log_evidence), observed(after.log_evidence));
        assert_eq!(observed(before.empty), observed(after.empty));
        assert_eq!(observed(before.relation), observed(after.relation));
        assert_eq!(before.endpoints.map(observed), after.endpoints.map(observed));

    }

    #[test]
    fn h160_migrate_widened_count_input_preserves_logits_and_moments_cpu() {
        use burn::prelude::{Device, Tensor as BurnTensor};

        let count_prefix = 2 * dre_relations::triplet_head::COUNT_POOLED_WIDTH;
        let old_count_inputs = count_prefix + 22;
        let count_values = (0..old_count_inputs * 2).map(|i| (i % 7) as f32 * 0.125).collect::<Vec<_>>();
        let count = tensor(COUNT_INPUT, 2, &[old_count_inputs, 2], &count_values);
        let source = BTreeMap::from([(count.name.clone(), count)]);
        let target = [
            tensor(COUNT_INPUT, 12, &[old_count_inputs + 4, 2], &vec![0.5; (old_count_inputs + 4) * 2]),
        ];
        let lifts = head_transfers(&source, &target, &BTreeSet::new(), 4).unwrap();
        let old_adam = saved_adam(&[&source[COUNT_INPUT]]);
        let mut new_adam = AdamState::default();
        let mut model = Vec::new();
        let device = Device::ndarray();
        let affine = |input: Vec<f32>, weight: &Tensor| {
            let width = input.len();
            BurnTensor::<2>::from_data(TensorData::new(input, [1, width]), &device)
                .matmul(BurnTensor::<2>::from_data(bridge::to_data(weight).unwrap(), &device))
                .into_data().to_vec::<f32>().unwrap()
        };
        let fresh = &target[0];
        let (old, transfer) = lifts[COUNT_INPUT];
        let parameter = LiftedParameter {
            source: old, target_name: fresh.name.clone(), target_id: old.param_id.unwrap(),
            target_shape: fresh.shape.to_vec(), transfer,
        };
        let lifted = parameter.tensor(fresh).unwrap();
        let original_bytes = old.to_bytes().unwrap();
        let widened_bytes = lifted.to_bytes().unwrap();
        let row_bytes = 2 * std::mem::size_of::<f32>();
        let before = count_prefix * row_bytes;
        let after = before + 4 * row_bytes;
        assert_eq!(widened_bytes[..before], original_bytes[..before]);
        assert!(widened_bytes[before..after].iter().all(|&b| b == 0));
        assert_eq!(widened_bytes[after..], original_bytes[before..]);
        let input = (0..old.shape[0]).map(|index| (index % 5) as f32 * 0.25).collect::<Vec<_>>();
        let mut augmented = input[..count_prefix].to_vec();
        augmented.extend([0.75; 4]);
        augmented.extend_from_slice(&input[count_prefix..]);
        assert_eq!(affine(input, old), affine(augmented, &lifted));
        assert!(new_adam.copy_lifted(&parameter, &old_adam).unwrap());
        model.push(lifted);
        assert_eq!(old_adam.paths, new_adam.paths);
        assert_eq!(old_adam.scalars, new_adam.scalars);
        for (old, new) in old_adam.moments.iter().zip(&new_adam.moments) {
            let old = values(old);
            let new = values(new);
            assert_eq!(old[..count_prefix * 2], new[..count_prefix * 2]);
            assert_eq!(new[count_prefix * 2..(count_prefix + 4) * 2], [0.0f32; 8]);
            assert_eq!(old[count_prefix * 2..], new[(count_prefix + 4) * 2..]);
        }
        super::super::super::checkpoint_bundle::validate_optimizer_inventory(
            &model, &new_adam.moments, &new_adam.paths, &new_adam.scalars,
        ).unwrap();
        let converted = model.into_iter().map(|tensor| (tensor.name.clone(), tensor)).collect();
        assert!(head_transfers(&converted, &target, &BTreeSet::new(), 4).unwrap().is_empty());
    }

    #[test]
    fn h160_migrate_span_split_copies_bits_and_strength_converts_cpu() {
        use burn::prelude::{Device, Tensor as BurnTensor};

        let source = [
            tensor(SPAN_STRENGTH, 1, &[2], &[0.001, 25.0]),
            tensor(SPAN_TIED_OOB, 2, &[2], &[-0.0, -0.75]),
        ].into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        let fresh = [
            tensor(SPAN_STRENGTH, 11, &[2], &[0.0; 2]),
            tensor(SPAN_SPLIT_OOB[0], 12, &[2], &[0.0; 2]),
            tensor(SPAN_SPLIT_OOB[1], 13, &[2], &[0.0; 2]),
        ];
        let lifts = head_transfers(&source, &fresh, &BTreeSet::new(), 4).unwrap();
        let old_adam = saved_adam(&[&source[SPAN_STRENGTH], &source[SPAN_TIED_OOB]]);
        let mut new_adam = AdamState::default();
        let mut model = Vec::new();
        for target in &fresh {
            let (source, transfer) = lifts[target.name.as_str()];
            let parameter = LiftedParameter {
                source, target_name: target.name.clone(), target_id: target.param_id.unwrap(),
                target_shape: target.shape.to_vec(), transfer,
            };
            model.push(parameter.tensor(target).unwrap());
            assert!(!new_adam.copy_lifted(&parameter, &old_adam).unwrap());
        }
        assert!(new_adam.paths.is_empty() && new_adam.scalars.is_empty() && new_adam.moments.is_empty());
        for out_of_band in &model[1..] {
            assert_eq!(&out_of_band.to_bytes().unwrap()[..], &source[SPAN_TIED_OOB].to_bytes().unwrap()[..]);
        }
        let device = Device::ndarray();
        let raw = BurnTensor::<1>::from_data(bridge::to_data(&model[0]).unwrap(), &device);
        let effective = burn::tensor::activation::softplus(raw, 1.0).into_data().to_vec::<f32>().unwrap();
        for (actual, old) in effective.into_iter().zip(values(&source[SPAN_STRENGTH])) {
            assert!((actual - old).abs() <= old * 1e-6);
        }
        let mut converted = model.into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        assert!(head_transfers(&converted, &fresh, &BTreeSet::new(), 4).unwrap().is_empty());
        converted.remove(SPAN_SPLIT_OOB[1]);
        assert!(head_transfers(&converted, &fresh, &BTreeSet::new(), 4).is_err());
        let nonpositive = tensor(SPAN_STRENGTH, 1, &[2], &[-0.25, 0.0]);
        let finite = TensorTransfer::InvertSpanSoftplus.bytes(&nonpositive).unwrap();
        let raw = Tensor::new(SPAN_STRENGTH.into(), nonpositive.dtype, vec![2], Some(1), finite);
        for value in values(&raw) {
            assert!(value.is_finite() && value < 0.0);
            assert!((f64::from(value).exp() / SPAN_STRENGTH_FLOOR - 1.0).abs() < 1e-5);
        }
        assert!(TensorTransfer::InvertSpanSoftplus.bytes(&tensor(SPAN_STRENGTH, 1, &[2], &[f32::NAN, 1.0])).is_err());
    }

    #[test]
    fn h160_migrate_new_pointer_parameters_start_neutral_cpu() {
        let identity = tensor(BYTE_SOURCE, 11, &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let fresh_gate = tensor(HIDDEN_START_BYTE_SCALE, 12, &[2], &[1.0, 1.0]);
        assert_eq!(&introduced_parameter_bytes(&identity).unwrap()[..], &identity.to_bytes().unwrap()[..]);
        assert!(introduced_parameter_bytes(&fresh_gate).unwrap().iter().all(|&b| b == 0));
        assert_eq!(&initial_bytes(&fresh_gate).unwrap()[..], &fresh_gate.to_bytes().unwrap()[..]);
        assert!(introduced_parameter_bytes(&tensor(BYTE_SOURCE, 11, &[2, 2], &[1.0; 4])).is_err());
        assert!(introduced_parameter_bytes(&tensor(HIDDEN_START_BYTE_SCALE, 12, &[1], &[0.0])).is_err());
    }

    #[test]
    fn h160_migrate_keeps_trained_grassmann_and_auxiliary_parameters_cpu() {
        let names = [
            "denoiser.grassmann_flow.output.weight",
            "denoiser.count_output.weight",
            "same_entity_linker.output.weight",
        ];
        let source = names.into_iter().enumerate().map(|(index, name)| {
            (name.into(), tensor(name, index as u64 + 1, &[2, 2], &[-0.0, 0.5, 0.25, -0.75]))
        }).collect::<BTreeMap<_, _>>();
        let target = names.into_iter().enumerate().map(|(index, name)| {
            tensor(name, index as u64 + 11, &[2, 2], &[0.025; 4])
        }).collect::<Vec<_>>();
        assert!(head_transfers(&source, &target, &BTreeSet::new(), 4).unwrap().is_empty());
        for fresh in &target {
            let old = &source[&fresh.name];
            let kept = copy_tensor(old).unwrap();
            assert_eq!(kept.param_id, old.param_id);
            assert_eq!(&kept.to_bytes().unwrap()[..], &old.to_bytes().unwrap()[..]);
            assert_ne!(&kept.to_bytes().unwrap()[..], &fresh.to_bytes().unwrap()[..]);
        }
    }

    #[test]
    fn h160_migrate_drops_unused_span_projection_and_its_adam_state_cpu() {
        let live_name = "mention_head.output.weight";
        let source = [
            tensor(RETIRED_SPAN_TO_BYTE[0], 1, &[2, 2], &[0.5; 4]),
            tensor(RETIRED_SPAN_TO_BYTE[1], 2, &[2], &[0.25; 2]),
            tensor(live_name, 3, &[2, 1], &[-0.0, 0.75]),
        ].into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        let target = BTreeSet::from([live_name.into()]);
        let retired = retired_span_projection(&source, &target);
        assert_eq!(retired.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), RETIRED_SPAN_TO_BYTE);

        let adam = saved_adam(&[&source[RETIRED_SPAN_TO_BYTE[0]], &source[RETIRED_SPAN_TO_BYTE[1]], &source[live_name]]);
        let (kept, copied, discarded) = adam.copy_unchanged(&BTreeSet::from([3])).unwrap();
        assert_eq!((copied, discarded), (1, 2));
        assert_eq!(kept.paths.keys().cloned().collect::<Vec<_>>(), ["3"]);
        assert_eq!(kept.scalars.len(), 2);
        assert_eq!(kept.moments.len(), 2);
        let before = adam.moments.iter().filter(|t| t.param_id == Some(3));
        for (old, copied) in before.zip(&kept.moments) {
            assert_eq!(old.name, copied.name);
            assert_eq!(&old.to_bytes().unwrap()[..], &copied.to_bytes().unwrap()[..]);
        }
        super::super::super::checkpoint_bundle::validate_optimizer_inventory(
            std::slice::from_ref(&source[live_name]), &kept.moments, &kept.paths, &kept.scalars,
        ).unwrap();
    }

    #[test]
    fn wave4c_migrate_adds_unit_relay_gain_and_preserves_trained_read_bias_cpu() {
        let mut next_id = 20;
        let fresh = tensor(RELAY_NORM, 2, &[8], &[0.0; 8]);
        let (gain, origin) = copy_or_initialize_parameter(fresh, None, &mut next_id).unwrap();
        assert!(matches!(origin, ParameterOrigin::Added));
        assert_eq!(values(&gain), [1.0; 8]);
        let name = "encoder.backbone.stages.18.ohc.read_bias";
        let old = tensor(name, 3, &[4], &[-0.2, 0.1, 0.0, 0.3]);
        let fresh = tensor(name, 4, &[4], &[-3.0f32.ln(); 4]);
        let (copy, origin) = copy_or_initialize_parameter(fresh, Some(&old), &mut next_id).unwrap();
        assert!(matches!(origin, ParameterOrigin::Copied));
        assert_eq!(copy.param_id, old.param_id);
        assert_eq!(values(&copy), values(&old));
    }

    #[test]
    fn wave4c_migrate_removes_only_the_obsolete_definition_bias_cpu() {
        let mut target = vec![
            tensor(BANK_WEIGHTS[0], 1, &[3, 2], &[0.5; 6]),
            tensor(BANK_WEIGHTS[1], 2, &[3, 2], &[0.5; 6]),
            tensor(DEFINITION_WEIGHT, 3, &[2, 4], &[0.25; 8]),
            tensor(RELAY_NORM, 4, &[8], &[1.0; 8]),
        ];
        target.extend(TERMINAL_RELAY.iter().enumerate().map(|(i, name)|
            tensor(name, 10 + i as u64, &[2], &[0.125; 2])));
        let mut source = target.iter().filter(|t| t.name != RELAY_NORM)
            .map(|t| (t.name.clone(), t.clone())).collect::<BTreeMap<_, _>>();
        source.insert(RETIRED_DEFINITION_BIAS.into(), tensor(RETIRED_DEFINITION_BIAS, 20, &[4], &[0.75; 4]));
        let plan = H159Plan::new(&source, &target, true).unwrap();
        assert!(plan.lifts.is_empty());
        let target_names = target.iter().map(|t| t.name.as_str()).collect::<BTreeSet<_>>();
        let dropped = source.keys().map(String::as_str)
            .filter(|name| !target_names.contains(name)).collect::<Vec<_>>();
        assert_eq!(dropped, [RETIRED_DEFINITION_BIAS]);

        let weight = &source[DEFINITION_WEIGHT];
        let bias = &source[RETIRED_DEFINITION_BIAS];
        let adam = saved_adam(&[weight, bias]);
        let kept = BTreeSet::from([weight.param_id.unwrap()]);
        let (adam, copied, removed) = adam.copy_unchanged(&kept).unwrap();
        assert_eq!((copied, removed), (1, 1));
        assert_eq!(adam.paths.len(), 1);
        assert!(adam.paths.contains_key(&weight.param_id.unwrap().to_string()));
    }

    #[test]
    fn h159_migrate_preserves_bridge_weights_and_adam_clocks_cpu() {
        let source = [
            tensor(SHARED_BANK, 1, &[1, 2], &[-0.0, 0.75]),
            tensor(DEFINITION_WEIGHT, 2, &[2, 1], &[-0.5, 1.0]),
            tensor(RETIRED_DEFINITION_BIAS, 3, &[1], &[0.25]),
        ].into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        let target = [
            tensor(BANK_WEIGHTS[0], 11, &[3, 2], &[0.0; 6]),
            tensor(BANK_WEIGHTS[1], 12, &[3, 2], &[0.0; 6]),
            tensor(DEFINITION_WEIGHT, 13, &[2, 4], &[0.0; 8]),
            tensor(RELAY_NORM, 14, &[8], &[1.0; 8]),
            tensor(TERMINAL_RELAY[0], 15, &[2, 2], &[0.125; 4]),
            tensor(TERMINAL_RELAY[1], 16, &[2], &[0.5; 2]),
            tensor(TERMINAL_RELAY[2], 17, &[2, 2], &[0.5; 4]),
            tensor(TERMINAL_RELAY[3], 18, &[2], &[0.5; 2]),
        ];
        let plan = H159Plan::new(&source, &target, true).unwrap();
        assert!(plan.add_terminal_relay);
        assert_eq!(plan.lifts.len(), 3);
        let mut source_adam = AdamState::default();
        for name in [SHARED_BANK, DEFINITION_WEIGHT] {
            let weight = &source[name];
            let id = weight.param_id.unwrap();
            source_adam.paths.insert(id.to_string(), name.into());
            source_adam.scalars.insert(format!("{id}.__rank"), Scalar::from(weight.shape.len()));
            source_adam.scalars.insert(format!("{id}.momentum.time"), Scalar::from(id as usize + 8));
            for (field, values) in [
                ("momentum.moment_1", [0.125, -0.5]),
                ("momentum.moment_2", [0.25, 0.75]),
                ("momentum.max_moment_2", [0.5, 1.0]),
            ] {
                source_adam.moments.push(tensor(&format!("{id}.{field}"), id, &weight.shape, &values));
            }
        }

        let mut model = Vec::new();
        let mut adam = AdamState::default();
        for fresh in &target {
            let id = fresh.param_id.unwrap();
            if let Some(&(source, transfer)) = plan.lifts.get(fresh.name.as_str()) {
                let parameter = LiftedParameter {
                    source,
                    target_name: fresh.name.clone(),
                    target_id: id,
                    target_shape: fresh.shape.to_vec(),
                    transfer,
                };
                model.push(parameter.tensor(fresh).unwrap());
                assert!(adam.copy_lifted(&parameter, &source_adam).unwrap());
            } else {
                model.push(Tensor::new(fresh.name.clone(), fresh.dtype, fresh.shape.to_vec(), Some(id),
                    initial_bytes(fresh).unwrap()));
            }
        }
        let bundle = TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let path = bundle.0.join(OPTIMIZER_FILE);
        write_pack(&path, adam.moments, adam.paths, adam.scalars).unwrap();
        let reader = Reader::from_file_exact(&path).unwrap();
        let (paths, scalars) = (reader.metadata().clone(), reader.scalars().clone());
        let moments = reader.into_tensors().unwrap();
        super::super::super::checkpoint_bundle::validate_optimizer_inventory(
            &model, &moments, &paths, &scalars,
        ).unwrap();
        assert_eq!(paths.keys().cloned().collect::<Vec<_>>(), ["11", "12", "13"]);
        for (id, clock) in [(11, 9), (12, 9), (13, 10)] {
            assert_eq!(usize::try_from(scalars[&format!("{id}.momentum.time")]).unwrap(), clock);
        }
        let moment = |id, role| values(moments.iter().find(|t| t.name == format!("{id}.{role}")).unwrap());
        assert_eq!(moment(11, "momentum.moment_1"), [0.0, 0.0, 0.0, 0.0, 0.125, -0.5]);
        assert_eq!(moment(12, "momentum.moment_2"), [0.0, 0.0, 0.0, 0.0, 0.25, 0.75]);
        assert_eq!(moment(13, "momentum.max_moment_2"), [vec![0.5; 4], vec![1.0; 4]].concat());
        for map in &model[..2] {
            assert_eq!(&values(map)[..4], &[1.0, 0.0, 0.0, 1.0]);
            assert_eq!(&map.to_bytes().unwrap()[4 * size_of::<f32>()..], &source[SHARED_BANK].to_bytes().unwrap()[..]);
        }
        assert_eq!(values(&model[2]), [vec![-0.5; 4], vec![1.0; 4]].concat());
        assert_eq!(values(&model[3]), [1.0; 8]);
        for index in 4..6 {
            assert_eq!(values(&model[index]), values(&target[index]));
        }
        for output in &model[6..] {
            assert!(output.to_bytes().unwrap().iter().all(|&byte| byte == 0));
        }
        let migrated = model.into_iter().map(|t| (t.name.clone(), t)).collect();
        let second = H159Plan::new(&migrated, &target, true).unwrap();
        assert!(second.lifts.is_empty() && !second.add_terminal_relay);
    }

    #[test]
    fn h159_migrate_rejects_partial_native_tensor_groups_cpu() {
        let mut target = vec![
            tensor(BANK_WEIGHTS[0], 11, &[3, 2], &[0.0; 6]),
            tensor(BANK_WEIGHTS[1], 12, &[3, 2], &[0.0; 6]),
            tensor(DEFINITION_WEIGHT, 13, &[2, 4], &[0.0; 8]),
            tensor(RELAY_NORM, 14, &[8], &[1.0; 8]),
        ];
        target.extend(TERMINAL_RELAY.iter().enumerate().map(|(index, name)| {
            tensor(name, index as u64 + 15, &[2], &[0.0; 2])
        }));
        let mut source = target.iter().map(|t| (t.name.clone(), t.clone())).collect::<BTreeMap<_, _>>();
        for name in [BANK_WEIGHTS[0], DEFINITION_WEIGHT, TERMINAL_RELAY[0]] {
            let removed = source.remove(name).unwrap();
            assert!(H159Plan::new(&source, &target, true).is_err(), "accepted missing {name}");
            source.insert(name.into(), removed);
        }
    }

    #[test]
    fn circuit_momentum_migration_initializes_only_an_absent_file_cpu() {
        let parent = std::env::temp_dir();
        let source = TemporaryBundle::new(&parent).unwrap();
        let target = TemporaryBundle::new(&parent).unwrap();
        let device = burn::prelude::Device::ndarray();

        assert_eq!(copy_circuit_momentum(&source.0, &target.0, 2, false, false, &device).unwrap(),
            CircuitMomentumTransfer::InitializedMissing);
        assert!(CircuitMomentum::load(&target.0, 2, &device).is_ok());

        let corrupt = source.0.join(MOMENTUM);
        std::fs::write(&corrupt, b"invalid momentum pack").unwrap();
        let rejected = TemporaryBundle::new(&parent).unwrap();
        let error = copy_circuit_momentum(&source.0, &rejected.0, 2, false, false, &device).unwrap_err();
        assert!(error.to_string().contains("circuit momentum load"), "{error}");
        assert!(!rejected.0.join(MOMENTUM).exists());
        assert_eq!(std::fs::read(corrupt).unwrap().as_slice(), b"invalid momentum pack");
    }

    #[test]
    fn wave5_migrate_legacy_circuit_momentum_validates_then_resets_cpu() {
        use super::super::super::checkpoint_bundle::CIRCUIT_FLOW_PREFIXES;

        let parent = std::env::temp_dir();
        let source = TemporaryBundle::new(&parent).unwrap();
        let target = TemporaryBundle::new(&parent).unwrap();
        let device = burn::prelude::Device::ndarray();
        let mut legacy = vec![tensor("steps", 1, &[1], &[17.0]), tensor("pending.counts", 2, &[2], &[2.0, 3.0])];
        for (index, prefix) in CIRCUIT_FLOW_PREFIXES.into_iter().enumerate() {
            let id = (2 * index + 3) as u64;
            legacy.push(tensor(&format!("{prefix}.initial"), id, &[2], &[0.25, 0.5]));
            legacy.push(tensor(&format!("{prefix}.transition"), id + 1, &[2, 2], &[0.125; 4]));
        }
        validate_legacy_circuit_momentum(&legacy, 2).unwrap();
        assert!(validate_native_circuit_momentum(&legacy, 2).is_err());

        let mut corrupt = legacy.clone();
        corrupt.pop();
        assert!(validate_legacy_circuit_momentum(&corrupt, 2).is_err());
        corrupt.push(tensor("positive.initial", 14, &[2], &[0.0, 0.0]));
        assert!(validate_legacy_circuit_momentum(&corrupt, 2).is_err());
        for (index, replacement) in [
            (0, tensor("steps", 1, &[1], &[0.5])),
            (0, tensor("steps", 1, &[1], &[-1.0])),
            (0, bridge::from_data(TensorData::new(vec![1i32], [1]), "steps".into(), Some(1))),
            (1, tensor("pending.counts", 2, &[2], &[1.0, f32::INFINITY])),
            (1, tensor("pending.counts", 1, &[2], &[1.0, 2.0])),
            (2, tensor("unexpected.initial", 3, &[2], &[0.0, 0.0])),
            (2, tensor("positive.initial", 3, &[2], &[f32::NAN, 0.0])),
            (3, tensor("positive.transition", 4, &[5, 2, 2], &[0.0; 20])),
        ] {
            let mut corrupt = legacy.clone();
            corrupt[index] = replacement;
            assert!(validate_legacy_circuit_momentum(&corrupt, 2).is_err(), "accepted invalid register {index}");
        }

        let source_pack = source.0.join(MOMENTUM);
        write_pack(&source_pack, legacy, BTreeMap::new(), BTreeMap::new()).unwrap();
        let source_hash = checksum(&source_pack).unwrap();
        assert_eq!(copy_circuit_momentum(&source.0, &target.0, 2, true, false, &device).unwrap(),
            CircuitMomentumTransfer::ResetLegacy);
        let fresh = Reader::from_file_exact(target.0.join(MOMENTUM)).unwrap().into_tensors().unwrap();
        validate_native_circuit_momentum(&fresh, 2).unwrap();
        assert!(fresh.iter().all(|tensor| values(tensor).iter().all(|&value| value == 0.0)));
        assert_eq!(CircuitMomentum::load(&target.0, 2, &device).unwrap().steps(), 0);
        assert_eq!(checksum(&source_pack).unwrap(), source_hash);
    }

    #[test]
    fn wave5_migrate_native_circuit_momentum_copies_or_clears_pending_cpu() {
        use burn::{module::Param, prelude::{Device, Tensor as BurnTensor}};

        const S: usize = 2;
        let parent = std::env::temp_dir();
        let source = TemporaryBundle::new(&parent).unwrap();
        let target = TemporaryBundle::new(&parent).unwrap();
        let cleared = TemporaryBundle::new(&parent).unwrap();
        let copied_clear = TemporaryBundle::new(&parent).unwrap();
        let device = Device::ndarray();
        fn saved<const D: usize>(value: BurnTensor<D>) -> Param<BurnTensor<D>> {
            Param::from_tensor(value.detach()).set_require_grad(false)
        }
        let mut momentum = CircuitMomentum::zeros(S, &device);
        momentum.steps = saved(BurnTensor::full([1], 17.0, &device));
        momentum.positive.transition = saved(BurnTensor::full([5, S, S], 0.25, &device));
        momentum.reach.transition = saved(BurnTensor::full([5, S], 0.5, &device));
        momentum.pending.reach.transition = saved(BurnTensor::full([5, S], 0.75, &device));
        momentum.pending.counts = saved(BurnTensor::from_floats([2.0, 3.0], &device));
        momentum.save(&source.0).unwrap();

        assert_eq!(copy_circuit_momentum(&source.0, &target.0, S, false, false, &device).unwrap(),
            CircuitMomentumTransfer::Copied);
        let source_hash = checksum(&source.0.join(MOMENTUM)).unwrap();
        assert_eq!(checksum(&target.0.join(MOMENTUM)).unwrap(), source_hash);
        assert_eq!(copy_circuit_momentum(&source.0, &cleared.0, S, false, true, &device).unwrap(),
            CircuitMomentumTransfer::ClearedPending);
        assert_eq!(CircuitMomentum::load(&cleared.0, S, &device).unwrap().steps(), 17);
        let before = Reader::from_file_exact(source.0.join(MOMENTUM)).unwrap().into_tensors().unwrap();
        let after = Reader::from_file_exact(cleared.0.join(MOMENTUM)).unwrap().into_tensors().unwrap();
        validate_native_circuit_momentum(&after, S).unwrap();
        for updated in after {
            let original = before.iter().find(|tensor| tensor.name == updated.name).unwrap();
            assert_eq!(updated.param_id, original.param_id);
            assert_eq!(updated.shape, original.shape);
            assert_eq!(updated.dtype, original.dtype);
            if updated.name.starts_with("pending.") {
                assert!(updated.to_bytes().unwrap().iter().all(|&byte| byte == 0));
            } else {
                assert_eq!(&updated.to_bytes().unwrap()[..], &original.to_bytes().unwrap()[..]);
            }
        }
        assert_eq!(checksum(&source.0.join(MOMENTUM)).unwrap(), source_hash);
        assert_eq!(copy_circuit_momentum(&cleared.0, &copied_clear.0, S, false, true, &device).unwrap(),
            CircuitMomentumTransfer::Copied);
        assert_eq!(checksum(&cleared.0.join(MOMENTUM)).unwrap(), checksum(&copied_clear.0.join(MOMENTUM)).unwrap());
    }

    #[test]
    fn wave5_migrate_strips_retired_encoder_depth_keys_cpu() {
        const RETIRED_PATHS: [&str; 6] = [
            "/encoder/backbone/kron_hola/encoder_depth",
            "/encoder/backbone/block_configs/3/KronHolaBidir/encoder_depth",
            "/encoder/backbone/block_configs/8/KronHolaBidir/encoder_depth",
            "/encoder/backbone/block_configs/10/KronHolaBidir/encoder_depth",
            "/encoder/backbone/block_configs/15/KronHolaBidir/encoder_depth",
            "/encoder/backbone/block_configs/17/KronHolaBidir/encoder_depth",
        ];
        let current = serde_json::to_value(RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(), "0".repeat(64), 32),
            crate::config::OntologyConfig::synthetic(),
        )).unwrap();
        let (_, native_report) = migrate_config(current.clone(), false, None).unwrap();
        assert_eq!(native_report["retired_config_keys_removed"], json!([]));

        let mut legacy = current.clone();
        for path in RETIRED_PATHS {
            let (parent, key) = path.rsplit_once('/').unwrap();
            legacy.pointer_mut(parent).unwrap()[key] = json!(20);
        }
        let error = migrate_config(legacy.clone(), false, None).unwrap_err();
        assert!(matches!(error, BundleError::Config(message) if message.contains("undeclared fields")));

        legacy["span_prior"].as_object_mut().unwrap().remove("precision");
        let (converted, report) = migrate_config(legacy.clone(), true, None).unwrap();
        assert_eq!(report["retired_config_keys_removed"], json!(RETIRED_PATHS));
        assert_eq!(report["span_prior_precision_added"], json!(true));
        assert_eq!(report["lngram_dilation_changed"], json!(false));
        assert_eq!(serde_json::to_value(converted).unwrap(), current);

        legacy["encoder"]["backbone"]["lngram"]["encoder_depth"] = json!(20);
        let error = migrate_config(legacy, true, None).unwrap_err();
        assert!(matches!(error, BundleError::Config(message) if message.contains("undeclared fields")));
    }

    #[test]
    fn wave5_migrate_lngram_dilation_changes_only_explicit_stock_values_cpu() {
        let mut config = json!({"encoder": {"backbone": {
            "lngram": {"smoothing_dilation": 3},
            "block_configs": [
                {"Lngram": {"smoothing_dilation": 3}},
                {"Lngram": {"smoothing_dilation": 2}},
                {"Lngram": {"smoothing_dilation": null}},
                {"Lngram": {}},
                {"Wavelet": {"smoothing_dilation": 3}}
            ]
        }} });
        let mut expected = config.clone();
        expected["encoder"]["backbone"]["lngram"]["smoothing_dilation"] = json!(1);
        expected["encoder"]["backbone"]["block_configs"][0]["Lngram"]["smoothing_dilation"] = json!(1);
        assert!(migrate_lngram_dilation(&mut config));
        assert_eq!(config, expected);
        assert!(!migrate_lngram_dilation(&mut config));
    }

    #[test]
    fn wave5_migrate_span_prior_precision_preserves_legacy_fp32_and_explicit_values_cpu() {
        let mut config = json!({
            "span_prior": {"max_width": 28},
            "denoiser": {"precision": dre_core::Precision::Bf16Mixed}
        });
        assert!(migrate_span_prior_precision(&mut config));
        assert_eq!(config["span_prior"], json!({"max_width": 28, "precision": dre_core::Precision::Fp32}));
        assert!(!migrate_span_prior_precision(&mut config));
        config["span_prior"]["precision"] = json!(dre_core::Precision::Bf16Mixed);
        assert!(!migrate_span_prior_precision(&mut config));
        assert_eq!(config["span_prior"]["precision"], json!(dre_core::Precision::Bf16Mixed));
    }
}
