//! Import-only historical schemas never instantiate a retired controller.
use super::*;
use burn::prelude::*;
use crate::config::{OntologyConfig,TextConfig};
use super::super::checkpoint_bundle::{BundleManifest,TokenizerFiles,BUNDLE_FORMAT};

pub(super) fn fixture_config(files:&TokenizerFiles,tokenizer:&dre_text::SentencePieceTokenizer)->RelationExtractorConfig {
    let mut config=RelationExtractorConfig::for_tokenizer(
        TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),OntologyConfig::synthetic());
    config.encoder.embedding.embedding_dim=16;
    config.encoder.backbone.lngram.routes=4;
    config.encoder.backbone.lngram.bits_per_route=4;
    config.encoder.backbone.lngram.memory_dim=8;
    config.encoder.backbone.swiglu.d_ff=1024;
    config.pairs.distance_features=8;
    config.guidance.constraint_specs.clear();
    config
}

pub(super) fn resume_state()->ResumeState {
    serde_json::from_value(serde_json::json!({
        "version":5,"next_step":8700,"total_steps":10000,"phase1_steps":3,"phase1_finished_at":3,
        "elapsed_seconds":1234.5,"consumed_tokens":97268124,"rng_seed":71,"accumulation":2,"batch_documents":8,
        "packing":{"row_tokens":512,"row_slots":2048,"max_padded_tokens":8192,"max_padded_slots":8192,
            "length_bucket":32,"max_document_tokens":4096},"packing_policy":super::super::production_packing::PACKING_POLICY,
        "best_f1":0.4,"baseline_best_f1":0.1,"selection_phase":2,"selection_mode":"proposed_entities",
        "latest_f1":0.3,"loader":{"draws":159,"pending":[{"document":"queued","offset":381}],
            "readers":{"native":{"position":78312,"cycle":2}},"rng_state":"preserve-exactly"},
        "validation_identity":"fixed-native-and-checked","validation_per_shard":8,"token_budget_schedule":true,
        "batch_tokens":8192,"schedule_changes":[],"recorded_options":{"learning_rate":0.0002,
            "encoder_learning_rate":0.00002,"steps":10000,"seed":71,"historical":"preserved"}
    })).unwrap()
}

pub(super) fn source_config(config:&RelationExtractorConfig)->Value {
    let mut value=serde_json::to_value(config).unwrap();
    value["model"]=EXP004_MODEL.into();value["learned_output_policy"]=A4_LEARNED_OUTPUT_POLICY.into();
    value["denoiser"]["circuit_states"]=32.into();
    value["denoiser"]["circuit_leaf_bound"]=serde_json::json!(8.0);
    value.as_object_mut().unwrap().remove("mention_head");
    value.as_object_mut().unwrap().remove("mentions_first");
    let train=value["train"].as_object_mut().unwrap();
    for key in ["joint_weighting_policy","commitment_policy","commitment_threshold","proposal_rng_policy",
        "proposal_seed_policy","inference_proposal_seed_policy","mention_head_loss_weight"] {train.remove(key);}
    train.insert("coupling_loss_weight".into(),serde_json::json!(1.0));
    train.insert("refinement_exploration_probability".into(),serde_json::json!(0.05));
    train.insert("refinement_exploration_seed".into(),4.into());
    train.insert("refinement_exploration_seed_contract".into(),"update_example_document_slot_round_field_v1".into());
    value
}

pub(super) fn source_manifest(config:&Value)->BundleManifest {
    BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:8700,relation_prior:"uniform".into(),
        ablation_switches:BTreeMap::from([
            ("learned_output_policy".into(),A4_LEARNED_OUTPUT_POLICY.into()),
            ("entity_mode".into(),"provided_entities/proposed_source_pointers".into()),
            ("pointer_candidates".into(),"any_source_byte_boundary".into()),
            ("energy_guidance".into(),(if config["guidance"]["energy_enabled"]==true {"trained_rank_and_inference"}else{"disabled"}).into()),
            ("exact_constraints".into(),"embedded_ontology_definitions".into()),
            ("graph_neighbor_limit".into(),"none (PLAN M9: waits for a coverage measurement)".into()),
            ("refinement_updates".into(),"eight_joint_calls_retained_accept_replace_and_taken_arm_outcomes".into()),
            ("packing".into(),if config["train"]["pack_documents"]==true {
                format!("packed rows of {} tokens",config["train"]["packed_row_tokens"].as_u64().unwrap())
            }else{"one document per row".into()}),
            ("circuit_states".into(),"32".into()),("circuit_leaf_bound".into(),"8".into()),
            ("coupling_loss_weight".into(),"1".into()),("refinement_exploration_probability".into(),"0.05".into()),
            ("refinement_exploration_seed".into(),"4".into()),
            ("refinement_exploration_seed_contract".into(),"update_example_document_slot_round_field_v1".into())]),files:Vec::new()}
}

#[test]
fn original_a4_fixture_parses_only_through_import_schema() {
    let value:Value=serde_json::from_str(include_str!("../../tests/fixtures/exp004_a4_bundle_config.json")).unwrap();
    // Captured verbatim from the immutable production A4 step-8700 source, not rebuilt from importer expectations.
    let manifest:BundleManifest=serde_json::from_str(include_str!("../../tests/fixtures/exp004_a4_bundle_manifest.json")).unwrap();
    let converted=a4_source_config(value.clone(),&manifest).unwrap();
    assert_eq!(converted.model,crate::config::DIAGNOSTIC_MODEL);
    assert_eq!(converted.denoiser.circuit_states,64);
    assert_eq!(converted.train.joint_weighting_policy,crate::config::JOINT_WEIGHTING_POLICY);
    assert!(RelationExtractorConfig::from_bundle_json(&value.to_string()).is_err());
    for key in ["circuit_leaf_bound","circuit_states","coupling_loss_weight","energy_guidance","entity_mode",
        "exact_constraints","graph_neighbor_limit","learned_output_policy","packing","pointer_candidates",
        "refinement_exploration_probability","refinement_exploration_seed","refinement_exploration_seed_contract",
        "refinement_updates"] {
        let mut changed=manifest.clone();
        changed.ablation_switches.insert(key.into(),"different".into());
        assert!(a4_source_config(value.clone(),&changed).is_err(),"{key}");
    }
    for (section,key,replacement) in [
        ("denoiser","circuit_states",serde_json::json!(64)),
        ("denoiser","hidden",serde_json::json!(256)),
        ("denoiser","refinement_steps",serde_json::json!(10)),
        ("train","refinement_exploration_seed",serde_json::json!(999))] {
        let mut changed=value.clone();changed[section][key]=replacement;
        assert!(a4_source_config(changed,&manifest).is_err(),"{section}.{key}");
    }
    let mut wrong=value;wrong["learned_output_policy"]="learned_output_heads_v5".into();
    assert!(a4_source_config(wrong,&manifest).is_err());
}

#[test]
fn historical_entries_reject_before_creating_output_or_loading_legacy_inference() {
    let absent=Path::new("nonexistent-historical-source");let destination=Path::new("nonexistent-historical-target");
    for error in [import_v2_bundle(absent,destination,&Device::ndarray()).unwrap_err(),
        import_v3_bundle(absent,destination,&Device::ndarray()).unwrap_err(),
        import_exp004_bundle(absent,&Device::ndarray()).unwrap_err()] {
        assert!(error.to_string().contains("unsupported"));assert!(error.to_string().contains("8700"));
    }
    assert!(!destination.exists());
}

#[test]
fn a4_tensor_inventory_rejects_duplicate_missing_unknown_shape_dtype_and_identity() {
    let expected=BTreeMap::from([("retained.weight".into(),(vec![2,2],DType::F32)),
        ("denoiser.retained_markers".into(),(vec![4,2],DType::F32))]);
    let make=|name:&str,shape:Vec<usize>,id|PackedTensor::new(name.into(),DType::F32,shape.clone(),Some(id),
        Bytes::from_bytes_vec(vec![0;4*shape.iter().product::<usize>()]));
    let valid=vec![make("retained.weight",vec![2,2],1),make("denoiser.retained_markers",vec![4,2],2)];
    assert_eq!(validate_a4_tensors(&valid,&expected).unwrap().len(),2);
    assert!(validate_a4_tensors(&valid[..1],&expected).is_err());
    let mut invalid=valid.clone();invalid.push(invalid[0].clone());assert!(validate_a4_tensors(&invalid,&expected).is_err());
    let mut invalid=valid.clone();invalid[1].param_id=Some(1);assert!(validate_a4_tensors(&invalid,&expected).is_err());
    let mut invalid=valid.clone();invalid[1].name="unexpected.removed".into();assert!(validate_a4_tensors(&invalid,&expected).is_err());
    let mut invalid=valid.clone();invalid[1].shape=vec![2,4].into();assert!(validate_a4_tensors(&invalid,&expected).is_err());
    let mut invalid=valid;invalid[1].dtype=DType::F64;assert!(validate_a4_tensors(&invalid,&expected).is_err());
}
