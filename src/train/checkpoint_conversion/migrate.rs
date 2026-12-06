//! Generic schema-aware checkpoint migration (`convert_bundle migrate`).
//!
//! Copies every target parameter that exists in the source bundle with matching `(name, shape, dtype)`
//! byte-for-byte along with its `ParamId` and AdamW moments/clock; initializes any newly added,
//! reshaped, or explicitly `--reset` parameter from a fresh target model with a non-colliding
//! `ParamId` and omitted Adam state; drops obsolete source parameters and their optimizer entries;
//! lifts the H159 bridge and definition-pool tensors with their Adam state; explicitly transfers
//! the widened head inputs and converts the span parameters; initializes the H149 circuit
//! residuals at the shared circuit law; optionally clears
//! unfinished `pending.*` Eq. (9) circuit flows while preserving completed circuit momentum;
//! updates policy metadata to the current binary; and validates strictly via `load_bundle`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot, burn_pack::{Reader, Tensor}};
use serde_json::{Value, json};

use crate::model::RELATION_DEFINITION_HEADS;
use super::*;
use super::super::checkpoint_bundle::{validate_native_circuit_momentum, verified_training_resume};
use super::super::production_checkpoint::{OPTIMIZER_FILE, OPTIMIZER_INVENTORY_FILE, RESUME_FILE};
use super::super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE as MOMENTUM;
use super::super::production_loop::{CIRCUIT_EXECUTION_IDENTITY, CONTENT_SUPERVISION_POLICY};

pub const MIGRATION_REPORT_FILE: &str = "migration_report.json";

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
const REMASK_INPUT: &str = "denoiser.remask_in.weight";
const COUNT_INPUT: &str = "denoiser.count_first.weight";
const SPAN_STRENGTH: &str = "denoiser.span_pair_strength";
const SPAN_TIED_OOB: &str = "denoiser.span_pair_oob";
const SPAN_SPLIT_OOB: [&str; 2] = ["denoiser.span_pair_oob_before", "denoiser.span_pair_oob_wide"];
const BYTE_SOURCE: &str = "denoiser.pointer_head.byte_source.weight";
const HIDDEN_START_BYTE_SCALE: &str = "denoiser.pointer_head.hidden_start_byte_scale";
const CIRCUIT_UPGRADE: &str = "circuit_upgrade";
const H149_ZERO_TENSORS: [&str; 7] = [
    "denoiser.chain_circuit.transition_log_delta",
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
            Self::InvertSpanSoftplus => {
                let values = span_strengths(source)?.into_iter().map(|value| {
                    let effective = if value > 0.0 { value } else { SPAN_STRENGTH_FLOOR };
                    effective + (-(-effective).exp_m1()).ln()
                }).collect::<Vec<_>>();
                Ok(TensorData::new(values, source.shape.clone()).convert_dtype(source.dtype).into_bytes())
            }
        }
    }

    fn keeps_adam(self) -> bool {
        !matches!(self, Self::SplitSpanOutOfBand | Self::InvertSpanSoftplus)
    }

    fn head_method(self) -> Option<&'static str> {
        match self {
            Self::Copy | Self::RepeatDefinitionHeads => None,
            Self::InsertZeroInputRows { .. } => Some("insert_zero_input_rows"),
            Self::SplitSpanOutOfBand => Some("copy_tied_out_of_band"),
            Self::InvertSpanSoftplus => Some("inverse_softplus"),
        }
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
        (REMASK_INPUT, None, 10),
        (COUNT_INPUT, Some(2 * dre_relations::triplet_head::COUNT_POOLED_WIDTH), 4),
    ] {
        if let Some(old) = source.get(name) {
            let fresh = find(name)?;
            if old.shape != fresh.shape || old.dtype != fresh.dtype || old.param_id.is_none() {
                add(name, old, TensorTransfer::InsertZeroInputRows {
                    offset: offset.unwrap_or_else(|| old.shape.first().copied().unwrap_or(0)),
                    rows,
                })?;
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
                TensorTransfer::Copy.check(old, fresh)?;
                lifts.insert(name, (old, TensorTransfer::Copy));
            } else if let Some(current) = source.get(name) {
                TensorTransfer::Copy.check(current, fresh)?;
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
        for name in TERMINAL_RELAY {
            let fresh = target(name)?;
            if let Some(current) = source.get(name) {
                TensorTransfer::Copy.check(current, fresh)?;
            }
        }
        Ok(Self { lifts, add_terminal_relay: relay == 0 })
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
    fn tensor(&self) -> Result<Tensor, BundleError> {
        Ok(Tensor::new(
            self.target_name.clone(),
            self.source.dtype,
            self.target_shape.clone(),
            Some(self.target_id),
            self.transfer.bytes(self.source)?,
        ))
    }
}

fn initial_bytes(fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
    if TERMINAL_RELAY[2..].contains(&fresh.name.as_str()) || H149_ZERO_TENSORS.contains(&fresh.name.as_str()) {
        return Ok(burn::tensor::Bytes::from_bytes_vec(vec![0; fresh.byte_len()]));
    }
    fresh.to_bytes().map_err(weights_error)
}

fn introduced_parameter_bytes(fresh: &Tensor) -> Result<burn::tensor::Bytes, BundleError> {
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

fn clear_pending(tensors: &mut [Tensor]) {
    for tensor in tensors.iter_mut().filter(|t| t.name.starts_with("pending.")) {
        *tensor = Tensor::new(
            tensor.name.clone(),
            tensor.dtype,
            tensor.shape.to_vec(),
            tensor.param_id,
            burn::tensor::Bytes::from_bytes_vec(vec![0; tensor.byte_len()]),
        );
    }
}

fn copy_circuit_momentum(source: &Path, target: &Path, states: usize, clear: bool, device: &burn::prelude::Device) -> Result<bool, BundleError> {
    use super::super::production_circuit_optimizer::CircuitMomentum;

    let source_path = source.join(MOMENTUM);
    match std::fs::symlink_metadata(&source_path) {
        Ok(_) => {
            CircuitMomentum::load(source, states, device)
                .map_err(|error| weights_error(format!("{}: {error}", source_path.display())))?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            CircuitMomentum::zeros(states, device).save(target).map_err(weights_error)?;
            return Ok(true);
        }
        Err(error) => return Err(io(&source_path, error)),
    }
    let target_path = target.join(MOMENTUM);
    let reader = Reader::from_file_exact(&source_path).map_err(weights_error)?;
    let (meta, scalars) = (reader.metadata().clone(), reader.scalars().clone());
    let mut tensors = reader.into_tensors().map_err(weights_error)?;
    validate_native_circuit_momentum(&tensors, states)?;
    let had_pending = tensors
        .iter()
        .filter(|t| t.name.starts_with("pending."))
        .map(|t| Ok(t.to_bytes().map_err(weights_error)?.iter().any(|&b| b != 0)))
        .collect::<Result<Vec<_>, BundleError>>()?
        .into_iter()
        .any(|nonzero| nonzero);
    if clear && had_pending {
        clear_pending(&mut tensors);
        write_pack(&target_path, tensors, meta, scalars)?;
        return Ok(true);
    }
    std::fs::copy(&source_path, &target_path).map_err(|e| io(&target_path, e))?;
    Ok(false)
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
    let has_resume = original.files.iter().any(|entry| {
        matches!(entry.file.as_str(), OPTIMIZER_FILE | RESUME_FILE)
    });
    if has_resume {
        let resume = super::super::production_checkpoint::read_resume(source)?;
        if resume.next_step != original.optimizer_steps {
            return Err(invalid("source resume cursor differs from manifest"));
        }
    }

    let mut config_value = read_json(&source.join(CONFIG_FILE))?;
    if let Some(patch) = &options.config_patch {
        merge_json(&mut config_value, patch);
    }
    refresh_current_policies(&mut config_value);
    let config = RelationExtractorConfig::from_bundle_value(config_value).map_err(BundleError::Config)?;
    config.validate().map_err(|e| BundleError::Config(e.to_string()))?;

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

    let source_reader = Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let source_tensors = source_reader.into_tensors().map_err(weights_error)?;
    parameter_map(&source_tensors)?;
    let mut next_id = source_tensors
        .iter()
        .chain(&fresh_tensors)
        .filter_map(|t| t.param_id)
        .max()
        .unwrap_or(0)
        .checked_add(1).ok_or_else(|| invalid("parameter IDs exhausted during migration"))?;
    let source_by_name: BTreeMap<String, Tensor> = source_tensors
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    let native = original.ablation_switches.get("model").map(String::as_str)
        == Some(crate::config::TRIPLET_MODEL);
    let native_h149 = original.ablation_switches.get(CIRCUIT_UPGRADE).map(String::as_str) == Some(CIRCUIT_EXECUTION_IDENTITY);
    check_h149_schema(&source_by_name, &fresh_tensors, native_h149)?;
    policy_changed |= !source_by_name.contains_key(RELAY_NORM);
    let h159 = H159Plan::new(&source_by_name, &fresh_tensors, native)?;
    let reset_set: BTreeSet<&str> = options.reset.iter().map(String::as_str).collect();
    let head = head_transfers(&source_by_name, &fresh_tensors, &reset_set)?;
    let target_names: BTreeSet<String> = fresh_tensors.iter().map(|t| t.name.clone()).collect();
    for unknown in reset_set.iter().filter(|name| !target_names.contains(**name)) {
        return Err(invalid(format!("reset parameter does not exist in target model: {unknown}")));
    }

    let mut merged_tensors = Vec::with_capacity(fresh_tensors.len());
    let mut kept_param_ids: BTreeSet<u64> = BTreeSet::new();
    let mut copied_names = Vec::new();
    let mut reset_names = Vec::new();
    let mut added_names = Vec::new();
    let mut reshaped_names = Vec::new();
    let mut h149_initialized = Vec::new();
    let mut lifted = Vec::new();

    for fresh in fresh_tensors {
        let name = fresh.name.clone();
        if reset_set.contains(name.as_str()) {
            let bytes = initial_bytes(&fresh)?;
            reset_names.push(name);
            merged_tensors.push(initialize_parameter(fresh, bytes, &mut next_id)?);
            continue;
        }
        if let Some(&(source, transfer)) = h159.lifts.get(name.as_str()).or_else(|| head.get(name.as_str())) {
            let target_id = if transfer.head_method().is_some() && name == source.name {
                source.param_id.expect("validated same-name head parameter")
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
            merged_tensors.push(parameter.tensor()?);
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
    let mut pending_cleared = false;
    let mut lifted_adam = BTreeSet::new();
    let mut retired_span_adam = BTreeSet::new();

    if has_resume {
        let opt_reader = Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
        let source_adam = AdamState {
            paths: opt_reader.metadata().clone(),
            scalars: opt_reader.scalars().clone(),
            moments: opt_reader.into_tensors().map_err(weights_error)?,
        };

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
        pending_cleared = copy_circuit_momentum(
            source,
            &temporary.0,
            config.denoiser.circuit_states,
            options.clear_pending || policy_changed,
            &device,
        )?;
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
    let report = json!({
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
        "pending_circuit_cleared": pending_cleared,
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
    write_json(&temporary.0.join(MIGRATION_REPORT_FILE), &report)?;
    update_files(&temporary.0, &mut manifest, &updated_files)?;
    write_json(&temporary.0.join(MANIFEST_FILE), &manifest)?;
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
        old.transition = Param::from_tensor(log_softmax(fixture([S,S], 2, &device), 1).detach());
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
        // The converter creates the seven exact zero residual tensors even if
        // the fresh model's residual initializers were to change.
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
        assert_eq!(next - before, 9);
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
        let legacy_call = old.call(&context, &original_heads, 0.65);
        let lifted_call = migrated.call_with_slot_hidden(&context, &new_heads, 0.65, &hidden);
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

        let momentum_source = TemporaryBundle::new(&workspace.0).unwrap();
        let momentum_target = TemporaryBundle::new(&workspace.0).unwrap();
        let mut momentum = CircuitMomentum::zeros(S, &device);
        momentum.steps = Param::from_tensor(BurnTensor::full([1], 17.0, &device).detach()).set_require_grad(false);
        momentum.positive.transition = Param::from_tensor(BurnTensor::full([S,S], 0.25, &device).detach()).set_require_grad(false);
        momentum.reach.initial = Param::from_tensor(BurnTensor::full([S], 0.5, &device).detach()).set_require_grad(false);
        momentum.save(&momentum_source.0).unwrap();
        assert!(!copy_circuit_momentum(&momentum_source.0, &momentum_target.0, S, false, &device).unwrap());
        assert_eq!(checksum(&momentum_source.0.join(MOMENTUM)).unwrap(), checksum(&momentum_target.0.join(MOMENTUM)).unwrap());
        assert_eq!(CircuitMomentum::load(&momentum_target.0, S, &device).unwrap().steps(), 17);
    }

    #[test]
    fn h160_migrate_widened_head_inputs_preserve_logits_and_moments_cpu() {
        use burn::prelude::{Device, Tensor as BurnTensor};

        let count_prefix = 2 * dre_relations::triplet_head::COUNT_POOLED_WIDTH;
        let old_count_inputs = count_prefix + 22;
        let remask = tensor(REMASK_INPUT, 1, &[4, 2], &[0.25, -0.5, 0.75, 0.125, -0.0, 0.0, 0.5, 0.25]);
        let count_values = (0..old_count_inputs * 2).map(|i| (i % 7) as f32 * 0.125).collect::<Vec<_>>();
        let count = tensor(COUNT_INPUT, 2, &[old_count_inputs, 2], &count_values);
        let source = [remask, count].into_iter().map(|t| (t.name.clone(), t)).collect::<BTreeMap<_, _>>();
        let target = [
            tensor(REMASK_INPUT, 11, &[14, 2], &[0.5; 28]),
            tensor(COUNT_INPUT, 12, &[old_count_inputs + 4, 2], &vec![0.5; (old_count_inputs + 4) * 2]),
        ];
        let lifts = head_transfers(&source, &target, &BTreeSet::new()).unwrap();
        let old_adam = saved_adam(&[&source[REMASK_INPUT], &source[COUNT_INPUT]]);
        let mut new_adam = AdamState::default();
        let mut model = Vec::new();
        let device = Device::ndarray();
        let affine = |input: Vec<f32>, weight: &Tensor| {
            let width = input.len();
            BurnTensor::<2>::from_data(TensorData::new(input, [1, width]), &device)
                .matmul(BurnTensor::<2>::from_data(bridge::to_data(weight).unwrap(), &device))
                .into_data().to_vec::<f32>().unwrap()
        };
        for (fresh, offset, rows) in [(&target[0], 4, 10), (&target[1], count_prefix, 4)] {
            let (old, transfer) = lifts[fresh.name.as_str()];
            let parameter = LiftedParameter {
                source: old, target_name: fresh.name.clone(), target_id: old.param_id.unwrap(),
                target_shape: fresh.shape.to_vec(), transfer,
            };
            let lifted = parameter.tensor().unwrap();
            let original_bytes = old.to_bytes().unwrap();
            let widened_bytes = lifted.to_bytes().unwrap();
            let row_bytes = 2 * std::mem::size_of::<f32>();
            let before = offset * row_bytes;
            let after = before + rows * row_bytes;
            assert_eq!(widened_bytes[..before], original_bytes[..before]);
            assert!(widened_bytes[before..after].iter().all(|&b| b == 0));
            assert_eq!(widened_bytes[after..], original_bytes[before..]);
            let input = (0..old.shape[0]).map(|index| (index % 5) as f32 * 0.25).collect::<Vec<_>>();
            let mut augmented = input[..offset].to_vec();
            augmented.extend(std::iter::repeat_n(0.75, rows));
            augmented.extend_from_slice(&input[offset..]);
            assert_eq!(affine(input, old), affine(augmented, &lifted));
            assert!(new_adam.copy_lifted(&parameter, &old_adam).unwrap());
            model.push(lifted);
        }
        assert_eq!(old_adam.paths, new_adam.paths);
        assert_eq!(old_adam.scalars, new_adam.scalars);
        for (old, new) in old_adam.moments.iter().zip(&new_adam.moments) {
            let (offset, rows) = if old.param_id == Some(1) { (4, 10) } else { (count_prefix, 4) };
            let old = values(old);
            let new = values(new);
            assert_eq!(old[..offset * 2], new[..offset * 2]);
            assert_eq!(new[offset * 2..(offset + rows) * 2], vec![0.0f32; rows * 2]);
            assert_eq!(old[offset * 2..], new[(offset + rows) * 2..]);
        }
        super::super::super::checkpoint_bundle::validate_optimizer_inventory(
            &model, &new_adam.moments, &new_adam.paths, &new_adam.scalars,
        ).unwrap();
        let converted = model.into_iter().map(|tensor| (tensor.name.clone(), tensor)).collect();
        assert!(head_transfers(&converted, &target, &BTreeSet::new()).unwrap().is_empty());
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
        let lifts = head_transfers(&source, &fresh, &BTreeSet::new()).unwrap();
        let old_adam = saved_adam(&[&source[SPAN_STRENGTH], &source[SPAN_TIED_OOB]]);
        let mut new_adam = AdamState::default();
        let mut model = Vec::new();
        for target in &fresh {
            let (source, transfer) = lifts[target.name.as_str()];
            let parameter = LiftedParameter {
                source, target_name: target.name.clone(), target_id: target.param_id.unwrap(),
                target_shape: target.shape.to_vec(), transfer,
            };
            model.push(parameter.tensor().unwrap());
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
        assert!(head_transfers(&converted, &fresh, &BTreeSet::new()).unwrap().is_empty());
        converted.remove(SPAN_SPLIT_OOB[1]);
        assert!(head_transfers(&converted, &fresh, &BTreeSet::new()).is_err());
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
        assert!(head_transfers(&source, &target, &BTreeSet::new()).unwrap().is_empty());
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
            tensor(BANK_WEIGHTS[0], 1, &[1, 2], &[0.5; 2]),
            tensor(BANK_WEIGHTS[1], 2, &[1, 2], &[0.5; 2]),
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
            tensor(BANK_WEIGHTS[0], 11, &[1, 2], &[0.0; 2]),
            tensor(BANK_WEIGHTS[1], 12, &[1, 2], &[0.0; 2]),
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
                model.push(parameter.tensor().unwrap());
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
        assert_eq!(moment(11, "momentum.moment_1"), [0.125, -0.5]);
        assert_eq!(moment(12, "momentum.moment_2"), [0.25, 0.75]);
        assert_eq!(moment(13, "momentum.max_moment_2"), [vec![0.5; 4], vec![1.0; 4]].concat());
        for map in &model[..2] {
            assert_eq!(&map.to_bytes().unwrap()[..], &source[SHARED_BANK].to_bytes().unwrap()[..]);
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
            tensor(BANK_WEIGHTS[0], 11, &[1, 2], &[0.0; 2]),
            tensor(BANK_WEIGHTS[1], 12, &[1, 2], &[0.0; 2]),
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

        assert!(copy_circuit_momentum(&source.0, &target.0, 2, false, &device).unwrap());
        assert!(CircuitMomentum::load(&target.0, 2, &device).is_ok());

        let corrupt = source.0.join(MOMENTUM);
        std::fs::write(&corrupt, b"invalid momentum pack").unwrap();
        let rejected = TemporaryBundle::new(&parent).unwrap();
        let error = copy_circuit_momentum(&source.0, &rejected.0, 2, false, &device).unwrap_err();
        assert!(error.to_string().contains("circuit momentum load"), "{error}");
        assert!(!rejected.0.join(MOMENTUM).exists());
        assert_eq!(std::fs::read(corrupt).unwrap().as_slice(), b"invalid momentum pack");
    }
}
