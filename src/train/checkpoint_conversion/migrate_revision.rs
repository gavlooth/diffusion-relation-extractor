use std::path::PathBuf;

use burn::prelude::{Device, Tensor as BurnTensor};
use burn::tensor::{Bytes, activation::softplus};
use dre_relations::triplet_head::REVISION_ACTIONS;
use sha2::{Digest, Sha256};

use super::{
    AdamState, BTreeMap, BTreeSet, BundleError, CONFIG_FILE, MOMENTUM, OPTIMIZER_FILE, Path, RESUME_FILE,
    Reader, Tensor, TensorData, Value, WEIGHTS_FILE, bridge, checksum, initialize_parameter,
    invalid, io, json, parameter_map, read_json, weights_error,
};

pub(super) const PREVIOUS_MODEL: &str = "multilingual_semantic_relation_soft_masked_slots_born_s1024_v21";
pub(super) const RETIRED_PARAMETERS: [&str; 6] = [
    "denoiser.remask_in.weight", "denoiser.remask_in.bias",
    "denoiser.remask_hidden.weight", "denoiser.remask_hidden.bias",
    "denoiser.remask_out.weight", "denoiser.remask_out.bias",
];
pub(super) const PARAMETERS: [&str; 6] = [
    "denoiser.revision_in.weight", "denoiser.revision_in.bias",
    "denoiser.revision_hidden.weight", "denoiser.revision_hidden.bias",
    "denoiser.revision_out.weight", "denoiser.revision_out.bias",
];
const OUTPUT_WEIGHT: &str = "denoiser.revision_out.weight";
const OUTPUT_BIAS: &str = "denoiser.revision_out.bias";
const ACTIONS: usize = REVISION_ACTIONS.len();

// H162 Test 1's verified choosing run. The raw receipt digest pins its observations.
const CHOOSING_STEP: usize = 11232;
const CHOOSING_MODEL: &str = "fd5c6cc3a875273ee9f7b0fd3efddddb6f6387ac22d20f9e08e0effe3739e211";
const CHOOSING_COHORT: &str = "ac3465e3b7d45f50e777ca035714b33b3b79433c9304b4c5e42c5ad79da02f31";
const CHOOSING_EVALUATOR: &str = "728ec912828a4f4c3a7e9d9818142f56aaf24daf839844325236ab24fd579f0b";
const CHOOSING_DOCUMENTS: [usize; 11] = [2, 3, 4, 5, 6, 14, 16, 17, 18, 29, 34];

#[derive(Debug, Clone)]
pub struct RevisionCalibrationInput {
    pub raw_receipts: PathBuf,
    pub sha256: String,
}

pub(super) struct RevisionCalibration {
    observations: [usize; ACTIONS],
    biases: [f32; ACTIONS],
    sha256: String,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 0 { values[mid - 1].midpoint(values[mid]) } else { values[mid] }
}

impl RevisionCalibration {
    pub(super) fn load(input: &RevisionCalibrationInput) -> Result<Self, BundleError> {
        let bytes = std::fs::read(&input.raw_receipts).map_err(|e| io(&input.raw_receipts, e))?;
        let sha256 = dre_text::source::sha256_hex(&Sha256::digest(&bytes).into());
        if sha256 != input.sha256 {
            return Err(invalid("H162 calibration receipt differs from the pinned SHA256"));
        }
        let text = std::str::from_utf8(&bytes).map_err(invalid)?;
        let mut rows = text.lines().filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str::<Value>(line).map_err(invalid));
        let header = rows.next().transpose()?.ok_or_else(|| invalid("H162 calibration receipt is empty"))?;
        if header["kind"] != "run" || header["step"] != CHOOSING_STEP
            || header["model_sha256"] != CHOOSING_MODEL || header["cohort_sha256"] != CHOOSING_COHORT
            || header["evaluator_sha256"] != CHOOSING_EVALUATOR
        {
            return Err(invalid("H162 calibration receipt is from a different choosing run"));
        }
        let action_names = REVISION_ACTIONS.map(|action| format!("{action:?}"));
        let mut documents = BTreeSet::new();
        let mut odds: [Vec<f64>; ACTIONS] = std::array::from_fn(|_| Vec::new());
        for row in rows {
            let row = row?;
            if row["kind"] != "document" {
                continue;
            }
            let index = row["document_index"].as_u64().and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| invalid("H162 choosing document index is missing"))?;
            if !CHOOSING_DOCUMENTS.contains(&index) || !documents.insert(index) {
                return Err(invalid("H162 calibration receipt has an unexpected or duplicate choosing document"));
            }
            let events = row["events"].as_array().ok_or_else(|| invalid("H162 choosing document has no events"))?;
            for event in events.iter().filter(|event| event["kind"] == "h162_content") {
                if event["temperature"].as_f64() != Some(1.0) {
                    return Err(invalid("H162 choosing observations must use unit temperature"));
                }
                let strengths = event["strengths"].as_array()
                    .ok_or_else(|| invalid("H162 choosing event has no strength rows"))?;
                for strength in strengths {
                    if strength["has_alternative"].as_bool() != Some(true) {
                        continue;
                    }
                    let (Some(old), Some(other)) =
                        (strength["event_log_p"].as_f64(), strength["complement_log_p"].as_f64())
                    else { continue; };
                    let signed = old - other;
                    if !old.is_finite() || !other.is_finite() || !signed.is_finite() {
                        continue;
                    }
                    let action = action_names.iter().position(|name| strength["unit"].as_str() == Some(name.as_str()))
                        .ok_or_else(|| invalid("H162 choosing event names an unknown revision action"))?;
                    odds[action].push(signed);
                }
            }
        }
        if documents.len() != CHOOSING_DOCUMENTS.len() {
            return Err(invalid("H162 calibration receipt is missing choosing documents"));
        }
        let mut pooled = odds.iter().flatten().copied().collect::<Vec<_>>();
        if pooled.is_empty() {
            return Err(invalid("H162 calibration has no finite supported choosing observations"));
        }
        let pooled_median = median(&mut pooled);
        let observations = std::array::from_fn(|action| odds[action].len());
        let biases = odds.each_mut().map(|action| {
            (if action.is_empty() { pooled_median } else { median(action) }) as f32
        });
        if biases.iter().any(|bias| !bias.is_finite()) {
            return Err(invalid("H162 calibration contains an unrepresentable signed bias"));
        }
        // Check the same FP32 activation runtime applies to the saved biases.
        let raw = BurnTensor::<1>::from_floats(biases, &Device::ndarray());
        let strengths = softplus(raw, 1.0).into_data().to_vec::<f32>().map_err(weights_error)?;
        if strengths.iter().any(|strength| !strength.is_finite() || *strength <= 0.0) {
            return Err(invalid("H162 calibrated strengths must be finite and positive"));
        }
        Ok(Self { observations, biases, sha256 })
    }

    fn output_bias(&self) -> [f32; 2 * ACTIONS] {
        std::array::from_fn(|i| if i < ACTIONS { 0.0 } else { self.biases[i - ACTIONS] })
    }

    pub(super) fn initialize(&self, fresh: Tensor, next_id: &mut u64) -> Result<Tensor, BundleError> {
        if fresh.param_id.is_none() {
            return Err(invalid(format!("fresh revision tensor {} has no parameter ID", fresh.name)));
        }
        let bytes = match fresh.name.as_str() {
            OUTPUT_WEIGHT => Bytes::from_bytes_vec(vec![0; fresh.byte_len()]),
            OUTPUT_BIAS => {
                if fresh.shape.as_slice() != [2 * ACTIONS] {
                    return Err(invalid("H162 revision projection bias has the wrong shape"));
                }
                TensorData::new(self.output_bias().to_vec(), [2 * ACTIONS])
                    .convert_dtype(fresh.dtype).into_bytes()
            }
            _ => fresh.to_bytes().map_err(weights_error)?,
        };
        initialize_parameter(fresh, bytes, next_id)
    }

    pub(super) fn receipt(&self) -> Value {
        json!({
            "receipt_sha256": self.sha256,
            "model_manifest_sha256": CHOOSING_MODEL,
            "cohort_sha256": CHOOSING_COHORT,
            "evaluator_sha256": CHOOSING_EVALUATOR,
            "step": CHOOSING_STEP,
            "actions": REVISION_ACTIONS.map(|action| format!("{action:?}")),
            "observations": self.observations,
            "signed_strength_biases": self.biases,
            "used_pooled_median": self.observations.map(|n| n == 0),
        })
    }
}

fn require_same_tensor(before: &Tensor, after: &Tensor) -> Result<(), BundleError> {
    if before.name != after.name || before.shape != after.shape || before.dtype != after.dtype
        || before.param_id != after.param_id
        || before.to_bytes().map_err(weights_error)?[..] != after.to_bytes().map_err(weights_error)?[..]
    {
        return Err(invalid(format!("H162 transfer changed payload for {}", before.name)));
    }
    Ok(())
}

/// Reopen the output payloads and compare them to the verified source before publication.
pub(super) fn verify_transfer(
    source: &Path,
    target: &Path,
    before: &BTreeMap<String, Tensor>,
    first_fresh_id: u64,
    calibration: &RevisionCalibration,
) -> Result<Value, BundleError> {
    let tensors = Reader::from_file_exact(target.join(WEIGHTS_FILE))
        .and_then(Reader::into_tensors).map_err(weights_error)?;
    parameter_map(&tensors)?;
    let after = tensors.iter().map(|tensor| (tensor.name.as_str(), tensor)).collect::<BTreeMap<_, _>>();
    if before.len() != after.len() {
        return Err(invalid("H162 transfer changed the shared tensor inventory"));
    }
    let mut retired = BTreeMap::new();
    for (name, tensor) in before {
        if RETIRED_PARAMETERS.contains(&name.as_str()) {
            if after.contains_key(name.as_str()) {
                return Err(invalid(format!("retired tensor {name} is still present")));
            }
            retired.insert(name.as_str(), tensor.param_id.ok_or_else(|| invalid("retired revision tensor has no ID"))?);
        } else {
            require_same_tensor(tensor, after.get(name.as_str()).ok_or_else(|| invalid(format!("missing shared tensor {name}")))?)?;
        }
    }
    let mut fresh = BTreeMap::new();
    for name in PARAMETERS {
        let tensor = after.get(name).ok_or_else(|| invalid(format!("missing fresh tensor {name}")))?;
        let id = tensor.param_id.filter(|id| *id >= first_fresh_id)
            .ok_or_else(|| invalid(format!("revision tensor {name} did not receive a fresh ID")))?;
        fresh.insert(name, id);
    }
    if retired.len() != RETIRED_PARAMETERS.len() {
        return Err(invalid("H162 source does not contain all six retired revision tensors"));
    }
    if after[OUTPUT_WEIGHT].to_bytes().map_err(weights_error)?.iter().any(|&byte| byte != 0)
        || bridge::to_data(after[OUTPUT_BIAS]).map_err(weights_error)?.iter::<f32>()
            .ne(calibration.output_bias())
    {
        return Err(invalid("H162 output projection differs from its calibrated initialization"));
    }

    let old_adam = AdamState::read(&source.join(OPTIMIZER_FILE))?;
    let new_adam = AdamState::read(&target.join(OPTIMIZER_FILE))?;
    let retired_ids = retired.values().copied().collect::<BTreeSet<_>>();
    let fresh_ids = fresh.values().copied().collect::<BTreeSet<_>>();
    let new_ids = new_adam.paths.keys().filter_map(|key| key.parse::<u64>().ok())
        .chain(new_adam.scalars.keys().filter_map(|key| key.split_once('.')?.0.parse::<u64>().ok()))
        .chain(new_adam.moments.iter().filter_map(|tensor| tensor.param_id));
    if new_ids.into_iter().any(|id| fresh_ids.contains(&id) || retired_ids.contains(&id)) {
        return Err(invalid("H162 output has Adam state for a fresh or retired revision ID"));
    }
    let keep_id = |key: &str| key.parse::<u64>().map_or(true, |id| !retired_ids.contains(&id));
    if old_adam.paths.iter().filter(|(key, _)| keep_id(key)).ne(new_adam.paths.iter())
        || old_adam.scalars.iter().filter(|(key, _)| keep_id(key.split('.').next().unwrap()))
            .ne(new_adam.scalars.iter())
    {
        return Err(invalid("H162 transfer changed shared Adam paths or clocks"));
    }
    let moments = new_adam.moments.iter().map(|tensor| (tensor.name.as_str(), tensor)).collect::<BTreeMap<_, _>>();
    let mut shared_moments = 0;
    for tensor in &old_adam.moments {
        if tensor.param_id.is_some_and(|id| retired_ids.contains(&id)) {
            continue;
        }
        require_same_tensor(tensor, moments.get(tensor.name.as_str())
            .ok_or_else(|| invalid(format!("missing shared moment {}", tensor.name)))?)?;
        shared_moments += 1;
    }
    if new_adam.moments.len() != shared_moments {
        return Err(invalid("H162 transfer changed the shared Adam moment inventory"));
    }

    for file in [RESUME_FILE, MOMENTUM] {
        if checksum(&source.join(file))? != checksum(&target.join(file))? {
            return Err(invalid(format!("H162 transfer changed {file}")));
        }
    }
    let before_config = read_json(&source.join(CONFIG_FILE))?;
    let after_config = read_json(&target.join(CONFIG_FILE))?;
    for path in ["/train/optimizer", "/train/sampling_seed"] {
        let value = before_config.pointer(path);
        if value.is_none() || value != after_config.pointer(path) {
            return Err(invalid(format!("H162 transfer changed serialized configuration {path}")));
        }
    }
    Ok(json!({
        "preserved_weights_adam_moments_and_clocks_verified": true,
        "fresh_revision_ids_and_empty_adam_verified": true,
        "loader_seed_and_schedule_verified": true,
        "preserved_circuit_momentum_verified": true,
        "retired_revision_param_ids": retired,
        "fresh_revision_param_ids": fresh,
        "retired_revision_adam_param_ids": retired_ids.into_iter()
            .filter(|id| old_adam.paths.contains_key(&id.to_string())).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
pub(super) fn choosing_receipt(observations: &[Value]) -> String {
    let mut rows = vec![json!({
        "kind": "run", "step": CHOOSING_STEP, "model_sha256": CHOOSING_MODEL,
        "cohort_sha256": CHOOSING_COHORT, "evaluator_sha256": CHOOSING_EVALUATOR,
    })];
    rows.extend(CHOOSING_DOCUMENTS.into_iter().enumerate().map(|(i, index)| json!({
        "kind": "document", "document_index": index,
        "events": if i == 0 { vec![json!({"kind": "h162_content", "temperature": 1.0,
            "strengths": observations})] } else { Vec::new() },
    })));
    rows.into_iter().map(|row| row.to_string()).collect::<Vec<_>>().join("\n")
}
