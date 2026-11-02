use super::*;
use burn::module::{Param, ParamId};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::prelude::*;

#[derive(Module, Debug)]
struct Source { encoder: Linear, baseline: Linear }
#[derive(Module, Debug)]
struct NewHead { tuple_output: Linear }
#[derive(Module, Debug)]
struct Target { encoder: Linear, denoiser: NewHead }
#[derive(Module, Debug)]
struct Replacement { encoder: Linear, baseline: Linear, denoiser: NewHead }

fn linear(device: &Device, value: f64) -> Linear {
    LinearConfig::new(1, 1).with_initializer(Initializer::Constant { value }).init(device)
}
fn contract(source: &[PackedTensor]) -> Vec<SourceTensor> {
    source.iter().map(|tensor| SourceTensor {
        name: tensor.name.clone(), shape: tensor.shape.to_vec(), dtype: format!("{:?}", tensor.dtype),
        disposition: if tensor.name.starts_with("encoder.") {
            TensorDisposition::TransferredExactly
        } else { TensorDisposition::Dropped },
    }).collect()
}
fn fresh() -> BTreeMap<String, (Vec<usize>, bool)> {
    BTreeMap::from([
        ("denoiser.tuple_output.weight".into(), (vec![1, 1], true)),
        ("denoiser.tuple_output.bias".into(), (vec![1], true)),
    ])
}
fn target(device: &Device) -> Target {
    Target { encoder: linear(device, 0.9), denoiser: NewHead { tuple_output: linear(device, 0.0) } }
}
fn temp() -> Scratch {
    let root = std::env::temp_dir().join(format!("dre-triplet-import-test-{}", ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();
    Scratch(root)
}

#[test]
fn triplet_manifest_accounts_for_all_719_live_v10_tensors() {
    let inventory = inventory();
    assert_eq!(inventory.model, V10_MODEL);
    assert_eq!(inventory.policy, V10_POLICY);
    assert_eq!(inventory.tensors.len(), 719);
    let names: BTreeSet<_> = inventory.tensors.iter().map(|tensor| &tensor.name).collect();
    assert_eq!(names.len(), 719);
    let copied = inventory.tensors.iter().filter(|tensor| tensor.disposition == TensorDisposition::TransferredExactly).count();
    assert_eq!(copied, 628);
    assert_eq!(inventory.tensors.iter().filter(|tensor| tensor.disposition == TensorDisposition::Dropped).count(), 91);
    for tensor in &inventory.tensors {
        let retained = tensor.name.starts_with("encoder.")
            || (tensor.name.starts_with("denoiser.") && !tensor.name.starts_with("denoiser.refinement_actions."))
            || tensor.name.starts_with("same_entity_linker.")
            || (tensor.name.starts_with("mention_head.")
                && tensor.name != "mention_head.start_byte_query.weight"
                && tensor.name != "mention_head.end_byte_query.weight");
        assert_eq!(tensor.disposition == TensorDisposition::TransferredExactly, retained, "{}", tensor.name);
        assert_eq!(tensor.dtype, "F32");
    }
    let fresh = fresh_parameters(512, 64, 942);
    assert_eq!(fresh.len(), 39);
    for name in fresh.keys().filter(|name| names.contains(name)) {
        assert!(name.starts_with("duplicate_fact_detector."));
        assert_eq!(inventory.tensors.iter().find(|tensor| &tensor.name == name).unwrap().disposition,
            TensorDisposition::Dropped);
    }
    assert_eq!(fresh.keys().filter(|name| names.contains(name)).count(), 2);
    assert_eq!(fresh.keys().filter(|name| name.starts_with("duplicate_fact_detector.")).count(), 6);
    assert!(!fresh.contains_key("denoiser.confidence.weight"));
    assert!(!fresh.contains_key("denoiser.remask_energy.weight"));
    assert!(!fresh.contains_key("denoiser.feedback_cap_raw"));
    assert_eq!(fresh["denoiser.field_gates"], (vec![9], true));
    assert!(!fresh.contains_key("denoiser.chosen_gate"));
    assert!(!fresh.contains_key("denoiser.tuple_output.weight"));
    assert!(!fresh.contains_key("denoiser.tuple_output.bias"));
    assert_eq!(fresh["denoiser.evidence_output.weight"], (vec![512, 512], true));
    assert_eq!(fresh["denoiser.evidence_output.bias"], (vec![512], true));
    assert_eq!(fresh["denoiser.scoring_output.weight"], (vec![512, 1], true));
    assert_eq!(fresh["denoiser.scoring_output.bias"], (vec![1], true));
    assert_eq!(fresh["denoiser.feedback_context_input.weight"], (vec![552, 32], false));
    assert_eq!(fresh["denoiser.feedback_context_output.weight"], (vec![32, 9], true));
    assert_eq!(fresh["denoiser.feedback_context_output.bias"], (vec![9], true));
    for family in ["relation_strength","token_strength","byte_strength"] {
        assert_eq!(fresh[&format!("denoiser.{family}.input.weight")],(vec![520,32],false));
        assert_eq!(fresh[&format!("denoiser.{family}.output.weight")],(vec![32,1],true));
        assert_eq!(fresh[&format!("denoiser.{family}.output.bias")],(vec![1],true));
    }
    assert_eq!(fresh["mention_head.object_start_prior_strength"], (vec![1], false));
    assert_eq!(fresh["mention_head.object_end_prior_strength"], (vec![1], false));
    assert_eq!(fresh["duplicate_fact_detector.unary.weight"], (vec![2478, 64], false));
    assert_eq!(fresh["duplicate_fact_detector.pair.weight"], (vec![197, 128], false));
    assert_eq!(fresh["duplicate_fact_detector.output.weight"], (vec![128, 1], true));
    assert_eq!(fresh["denoiser.tuple_input.weight"].0, vec![2569, 512]);
    assert_eq!(fresh["denoiser.root_input.weight"].0, vec![1040, 512]);
    assert_eq!(fresh["denoiser.root_output.weight"], (vec![512, 64], true));
    assert_eq!(fresh["denoiser.root_prior.weight"], (vec![512, 16], true));
}

#[test]
fn triplet_transfer_is_byte_exact_and_preserves_moments_and_local_clocks_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(triplet_transfer_is_byte_exact_and_preserves_moments_and_local_clocks_cpu))) { return; }
    let device = Device::ndarray().autodiff();
    let mut source = Source { encoder: linear(&device, 0.4), baseline: linear(&device, 0.5) };
    let config = OptimizerConfig::new().with_weight_decay(0.0);
    let mut optimizer = production_optimizer(&config);
    for _ in 0..3 {
        // Encoder bias is deliberately lazy: exact transfer must not fabricate its Adam history.
        let loss = source.encoder.weight.val().square().sum()
            + source.baseline.weight.val().square().sum() + source.baseline.bias.as_ref().unwrap().val().square().sum();
        let gradients = GradientsParams::from_grads(loss.backward(), &source);
        source = optimizer.step(0.01, source, gradients);
    }
    let source_tensors = source.collect(None, None, false);
    let declarations = contract(&source_tensors);
    let root = temp();
    let optimizer_file = root.0.join(OPTIMIZER_FILE);
    optimizer.to_record().save(&optimizer_file).unwrap();
    let before = Reader::from_file_exact(&optimizer_file).unwrap();
    let saved_metadata = before.metadata().clone();
    let saved_scalars = before.scalars().clone();
    let saved_moments = before.into_tensors().unwrap();
    let mut target = target(&device);
    let transfer = plan(source_tensors.clone(), target.collect(None, None, false), &declarations, &fresh()).unwrap();
    let (mut imported, kept, dropped) = optimizer_import(&optimizer_file, &config, &root.0, &transfer).unwrap();
    transfer.apply(&mut target).unwrap();
    assert_eq!(kept, vec![source.encoder.weight.id.val()]);
    assert_eq!(dropped.len(), 2);
    assert_eq!(transfer.entries.len(), source_tensors.len() + 2);
    for tensor in source_tensors.iter().filter(|tensor| tensor.name.starts_with("encoder.")) {
        let actual = target.collect(None, None, false).into_iter().find(|value| value.name == tensor.name).unwrap();
        assert_eq!(tensor.param_id, actual.param_id);
        assert_eq!(tensor.to_bytes().unwrap(), actual.to_bytes().unwrap());
    }
    let imported_file = root.0.join("imported.bpk");
    imported.to_record().save(&imported_file).unwrap();
    let actual = Reader::from_file_exact(&imported_file).unwrap();
    let retained_id = source.encoder.weight.id.val();
    assert_eq!(actual.metadata().len(), 1);
    assert_eq!(actual.metadata()[&retained_id.to_string()], saved_metadata[&retained_id.to_string()]);
    for suffix in ["__rank", "momentum.time"] {
        let key = format!("{retained_id}.{suffix}");
        assert_eq!(actual.scalars()[&key], saved_scalars[&key]);
    }
    for field in ["moment_1", "moment_2"] {
        let name = format!("{retained_id}.momentum.{field}");
        let old = saved_moments.iter().find(|tensor| tensor.name == name).unwrap();
        assert_eq!(actual.tensor_data(&name).unwrap().as_slice(), &old.to_bytes().unwrap()[..]);
    }
    let new_id = target.denoiser.tuple_output.weight.id.val();
    let lazy_id = target.encoder.bias.as_ref().unwrap().id.val();
    assert!(!actual.metadata().contains_key(&new_id.to_string()));
    assert!(!actual.metadata().contains_key(&lazy_id.to_string()));
    let loss = target.encoder.weight.val().square().sum()
        + target.encoder.bias.as_ref().unwrap().val().sum() + target.denoiser.tuple_output.weight.val().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &target);
    let updated_target = imported.step(0.01, target, gradients);
    let source_loss = source.encoder.weight.val().square().sum() + source.encoder.bias.as_ref().unwrap().val().sum();
    let source_gradients = GradientsParams::from_grads(source_loss.backward(), &source);
    let updated_source = optimizer.step(0.01, source, source_gradients);
    assert_eq!(updated_target.encoder.weight.val().into_data(), updated_source.encoder.weight.val().into_data(),
        "retained Adam state must reproduce the uninterrupted next weight update");
    assert_eq!(updated_target.encoder.bias.as_ref().unwrap().val().into_data(),
        updated_source.encoder.bias.as_ref().unwrap().val().into_data());
    let updated_file = root.0.join("updated.bpk");
    imported.to_record().save(&updated_file).unwrap();
    let updated = Reader::from_file_exact(&updated_file).unwrap();
    for (id, expected) in [(retained_id, 4), (new_id, 1), (lazy_id, 1)] {
        assert_eq!(usize::try_from(updated.scalars()[&format!("{id}.momentum.time")]).unwrap(), expected);
    }
}

#[test]
fn changed_contract_same_name_is_fresh_and_drops_source_moments_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(changed_contract_same_name_is_fresh_and_drops_source_moments_cpu))) { return; }
    let device = Device::ndarray().autodiff();
    let mut source = Source { encoder: linear(&device, 0.4), baseline: linear(&device, 0.5) };
    let config = OptimizerConfig::new().with_weight_decay(0.0);
    let mut optimizer = production_optimizer(&config);
    let loss = source.encoder.weight.val().sum() + source.baseline.weight.val().sum()
        + source.baseline.bias.as_ref().unwrap().val().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &source);
    source = optimizer.step(0.01, source, gradients);
    let source_tensors = source.collect(None, None, false);
    let declarations = contract(&source_tensors);
    let mut target = Replacement { encoder: linear(&device, 0.1), baseline: linear(&device, 0.9),
        denoiser: NewHead { tuple_output: linear(&device, 0.0) } };
    let initialized = target.baseline.weight.val().into_data();
    let source_id = source.baseline.weight.id.val();
    let target_id = target.baseline.weight.id.val();
    assert_ne!(source_id, target_id);
    let mut fresh = fresh();
    assert!(plan(source_tensors.clone(), target.collect(None, None, false), &declarations, &fresh).is_err(),
        "a source drop cannot silently keep a same-name target without a fresh declaration");
    fresh.insert("baseline.weight".into(), (vec![1, 1], false));
    fresh.insert("baseline.bias".into(), (vec![1], false));
    let mut reused_id = target.collect(None, None, false);
    reused_id.iter_mut().find(|tensor| tensor.name == "baseline.weight").unwrap().param_id = Some(source_id);
    assert!(plan(source_tensors.clone(), reused_id, &declarations, &fresh).is_err(),
        "same-name initialization must not inherit the old parameter identity");
    let transfer = plan(source_tensors, target.collect(None, None, false), &declarations, &fresh).unwrap();
    let entries: Vec<_> = transfer.entries.iter().filter(|entry| entry.name == "baseline.weight").collect();
    assert_eq!(entries.len(), 2);
    assert!(entries.iter().any(|entry| entry.disposition == TensorDisposition::Dropped
        && entry.source_param_id == Some(source_id) && entry.target_param_id.is_none()));
    assert!(entries.iter().any(|entry| entry.disposition == TensorDisposition::NewlyInitialized
        && entry.source_param_id.is_none() && entry.target_param_id == Some(target_id)));
    let root = temp();
    let path = root.0.join(OPTIMIZER_FILE);
    optimizer.to_record().save(&path).unwrap();
    let (mut imported, retained, dropped) = optimizer_import(&path, &config, &root.0, &transfer).unwrap();
    assert!(retained.contains(&source.encoder.weight.id.val()));
    assert!(dropped.contains(&source_id));
    transfer.apply(&mut target).unwrap();
    assert_eq!(target.baseline.weight.val().into_data(), initialized);
    let imported_path = root.0.join("fresh.bpk");
    imported.to_record().save(&imported_path).unwrap();
    let record = Reader::from_file_exact(&imported_path).unwrap();
    assert!(!record.metadata().contains_key(&source_id.to_string()));
    assert!(!record.metadata().contains_key(&target_id.to_string()));
    let loss = target.encoder.weight.val().sum() + target.baseline.weight.val().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &target);
    let _target = imported.step(0.01, target, gradients);
    let updated_path = root.0.join("updated.bpk");
    imported.to_record().save(&updated_path).unwrap();
    let updated = Reader::from_file_exact(&updated_path).unwrap();
    for (id, expected) in [(source.encoder.weight.id.val(), 2), (target_id, 1)] {
        assert_eq!(usize::try_from(updated.scalars()[&format!("{id}.momentum.time")]).unwrap(), expected);
    }
}

#[test]
fn triplet_import_rejects_unaccounted_tensors_shape_changes_and_nonzero_residuals_cpu() {
    let device = Device::ndarray();
    let source = Source { encoder: linear(&device, 0.4), baseline: linear(&device, 0.5) };
    let source = source.collect(None, None, false);
    let declarations = contract(&source);
    let target = target(&device).collect(None, None, false);
    assert!(plan(source.clone(), target.clone(), &declarations[..declarations.len()-1], &fresh()).is_err());
    let mut wrong = contract(&source);
    wrong[0].shape[0] += 1;
    assert!(plan(source.clone(), target.clone(), &wrong, &fresh()).is_err());
    let mut duplicate = contract(&source);
    duplicate.push(contract(&source).remove(0));
    assert!(plan(source.clone(), target.clone(), &duplicate, &fresh()).is_err());
    let mut wrong_fresh = fresh();
    wrong_fresh.insert("denoiser.unexpected.weight".into(), (vec![1], false));
    assert!(plan(source.clone(), target, &declarations, &wrong_fresh).is_err());
    let nonzero = Target { encoder: linear(&device, 0.9), denoiser: NewHead { tuple_output: linear(&device, 0.2) } };
    assert!(plan(source.clone(), nonzero.collect(None, None, false), &declarations, &fresh()).is_err());
    assert!(verify_source_inventory(&source).is_err(), "a small same-version-shaped subset is not production v10");
}

fn source_identity_fixture() -> (Value, BundleManifest, Value) {
    let policies = [
        ("commitment_policy", "learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3"),
        ("joint_weighting_policy", "a5_uniform_round_joint_nll_v1"),
        ("proposal_rng_policy", "codpula_joint_sample_logical_pair_round_field_v2"),
        ("proposal_seed_policy", "document_schema_span_or_logical_pair_global_call_field_episode_v2"),
        ("inference_proposal_seed_policy", "sampling_seed_source_schema_span_or_logical_pair_call_field_v2"),
    ];
    let mut config = serde_json::json!({"model":V10_MODEL,"learned_output_policy":V10_POLICY,
        "mixer_policy":"kron_hola_bidirectional_clean_source_v1","train":{}});
    let mut switches = BTreeMap::from([("learned_output_policy".into(), V10_POLICY.into()),
        ("circuit_policy".into(), "shared_hmm_group_width2_unrestricted_leaf_odds_v2".into())]);
    for (key, value) in policies { config["train"][key] = value.into(); switches.insert(key.into(), value.into()); }
    (config, BundleManifest { format: V10_BUNDLE_FORMAT.into(), phase: 2, optimizer_steps: 9450,
        relation_prior: "uniform".into(), ablation_switches: switches, files: Vec::new() },
        serde_json::json!({"version":5,"next_step":9450}))
}

#[test]
fn triplet_import_rejects_non_v10_sources_and_changed_policies_or_clocks() {
    let (config, manifest, resume) = source_identity_fixture();
    source_identity(&config, &manifest, &resume).unwrap();
    for model in ["v9", "triplet", "multilingual_diffusion_relation_extractor_kron_hola_diagnostic_v10"] {
        let mut wrong = config.clone(); wrong["model"] = model.into();
        assert!(source_identity(&wrong, &manifest, &resume).is_err());
    }
    let mut wrong = config.clone(); wrong["learned_output_policy"] = "learned_output_heads_v9".into();
    assert!(source_identity(&wrong, &manifest, &resume).is_err());
    for key in ["commitment_policy", "joint_weighting_policy", "proposal_rng_policy", "proposal_seed_policy", "inference_proposal_seed_policy"] {
        let mut wrong = config.clone(); wrong["train"][key] = "changed".into();
        assert!(source_identity(&wrong, &manifest, &resume).is_err());
        let mut wrong_manifest = manifest.clone(); wrong_manifest.ablation_switches.remove(key);
        assert!(source_identity(&config, &wrong_manifest, &resume).is_err());
    }
    let mut wrong_resume = resume.clone(); wrong_resume["next_step"] = 9451.into();
    assert!(source_identity(&config, &manifest, &wrong_resume).is_err());
    let mut wrong_manifest = manifest.clone(); wrong_manifest.format = super::super::checkpoint_bundle::BUNDLE_FORMAT.into();
    assert!(source_identity(&config, &wrong_manifest, &resume).is_err());
}

#[test]
fn triplet_import_rejects_malformed_even_dropped_adam_state_cpu() {
    let device = Device::ndarray();
    let source = Source { encoder: linear(&device, 0.4), baseline: linear(&device, 0.5) };
    let tensors = source.collect(None, None, false);
    let model = headers(&tensors).unwrap();
    let dropped_id = source.baseline.weight.id.val();
    let metadata = BTreeMap::from([(dropped_id.to_string(), "baseline.weight".into())]);
    let mut scalars = BTreeMap::from([(format!("{dropped_id}.__rank"), Scalar::from(2usize)),
        (format!("{dropped_id}.momentum.time"), Scalar::from(0usize))]);
    let weight = tensors.iter().find(|tensor| tensor.name == "baseline.weight").unwrap();
    let moment = |field: &str| PackedTensor::new(format!("{dropped_id}.momentum.{field}"), DType::F32,
        weight.shape.clone(), Some(dropped_id), weight.to_bytes().unwrap());
    let mut moments = vec![moment("moment_1"), moment("moment_2")];
    assert!(verify_adam(&metadata, &scalars, &moments, &model).is_err(), "zero local time must reject");
    scalars.insert(format!("{dropped_id}.momentum.time"), Scalar::from(1usize));
    verify_adam(&metadata, &scalars, &moments, &model).unwrap();
    moments[0].param_id = Some(dropped_id.wrapping_add(1));
    assert!(verify_adam(&metadata, &scalars, &moments, &model).is_err(), "dropped moment ID must still validate");
    assert!(verify_adam(&BTreeMap::from([("123".into(), "orphan".into())]), &BTreeMap::new(), &[], &model).is_err());
}

#[derive(Module, Debug)]
struct SourcePrior { start_prior_strength: Param<Tensor<1>>, end_prior_strength: Param<Tensor<1>> }
#[derive(Module, Debug)]
struct ExpandedPrior {
    start_prior_strength: Param<Tensor<1>>, end_prior_strength: Param<Tensor<1>>,
    object_start_prior_strength: Param<Tensor<1>>, object_end_prior_strength: Param<Tensor<1>>,
}
#[derive(Module, Debug)]
struct SourceWithPrior { mention_head: SourcePrior }
#[derive(Module, Debug)]
struct TargetWithPrior { mention_head: ExpandedPrior }

#[test]
fn object_prior_initialization_copies_source_values_but_not_ids_or_moments_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(object_prior_initialization_copies_source_values_but_not_ids_or_moments_cpu))) { return; }
    let device = Device::ndarray().autodiff();
    let scalar = |value: f32| Param::from_tensor(Tensor::from_floats([value], &device));
    let mut source = SourceWithPrior { mention_head: SourcePrior {
        start_prior_strength: scalar(-1.7), end_prior_strength: scalar(2.3),
    }};
    let config = OptimizerConfig::new().with_weight_decay(0.0);
    let mut optimizer = production_optimizer(&config);
    let loss = source.mention_head.start_prior_strength.val().square().sum()
        + source.mention_head.end_prior_strength.val().square().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &source);
    source = optimizer.step(0.01, source, gradients);
    let mut target = TargetWithPrior { mention_head: ExpandedPrior {
        start_prior_strength: scalar(0.0), end_prior_strength: scalar(0.0),
        object_start_prior_strength: scalar(-4.0), object_end_prior_strength: scalar(-4.0),
    }};
    let source_tensors = source.collect(None, None, false);
    let declarations: Vec<_> = source_tensors.iter().map(|tensor| SourceTensor {
        name: tensor.name.clone(), shape: tensor.shape.to_vec(), dtype: "F32".into(),
        disposition: TensorDisposition::TransferredExactly,
    }).collect();
    let fresh = BTreeMap::from([
        ("mention_head.object_start_prior_strength".into(), (vec![1], false)),
        ("mention_head.object_end_prior_strength".into(), (vec![1], false)),
    ]);
    let new_ids = [target.mention_head.object_start_prior_strength.id.val(),
        target.mention_head.object_end_prior_strength.id.val()];
    let old_ids = [source.mention_head.start_prior_strength.id.val(), source.mention_head.end_prior_strength.id.val()];
    let transfer = plan(source_tensors, target.collect(None, None, false), &declarations, &fresh).unwrap();
    assert_eq!(transfer.initialized.len(), 2);
    assert!(transfer.entries.iter().filter(|entry| entry.disposition == TensorDisposition::NewlyInitialized)
        .all(|entry| entry.initialization.as_ref().unwrap().starts_with("byte_exact_value_from_mention_head.")));
    let root = temp();
    let path = root.0.join(OPTIMIZER_FILE);
    optimizer.to_record().save(&path).unwrap();
    let (mut imported, retained, dropped) = optimizer_import(&path, &config, &root.0, &transfer).unwrap();
    assert!(dropped.is_empty()); assert_eq!(retained.len(), 2);
    transfer.apply(&mut target).unwrap();
    let actual = target.collect(None, None, false);
    for (target_name, source_name) in [
        ("mention_head.object_start_prior_strength", "mention_head.start_prior_strength"),
        ("mention_head.object_end_prior_strength", "mention_head.end_prior_strength"),
    ] {
        let original = actual.iter().find(|tensor| tensor.name == source_name).unwrap();
        let initialized = actual.iter().find(|tensor| tensor.name == target_name).unwrap();
        assert_ne!(original.param_id, initialized.param_id);
        assert_eq!(original.to_bytes().unwrap(), initialized.to_bytes().unwrap());
    }
    let imported_path = root.0.join("imported.bpk");
    imported.to_record().save(&imported_path).unwrap();
    let state = Reader::from_file_exact(&imported_path).unwrap();
    for id in new_ids { assert!(!state.metadata().contains_key(&id.to_string())); }
    let loss = target.mention_head.start_prior_strength.val().sum()
        + target.mention_head.end_prior_strength.val().sum()
        + target.mention_head.object_start_prior_strength.val().sum()
        + target.mention_head.object_end_prior_strength.val().sum();
    let gradients = GradientsParams::from_grads(loss.backward(), &target);
    let _target = imported.step(0.01, target, gradients);
    let updated_path = root.0.join("updated.bpk");
    imported.to_record().save(&updated_path).unwrap();
    let updated = Reader::from_file_exact(&updated_path).unwrap();
    for (ids, expected) in [(old_ids, 2), (new_ids, 1)] {
        for id in ids {
            assert_eq!(usize::try_from(updated.scalars()[&format!("{id}.momentum.time")]).unwrap(), expected);
        }
    }
}
