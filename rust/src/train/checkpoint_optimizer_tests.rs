use super::*;
use burn::store::{bridge, burn_pack::{Scalar, Tensor as PackTensor, Writer}};
use burn::tensor::TensorData;
use dre_relations::chain_circuit::CHAIN_FIELDS;
use super::super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE};

fn tensor(name:&str,id:u64) -> PackTensor {
    bridge::from_data(TensorData::new(vec![0.0_f32;2],[2]),name.into(),Some(id))
}
fn model() -> Vec<PackTensor> { vec![tensor("encoder.weight",7),tensor("unused.weight",9)] }
fn moments() -> Vec<PackTensor> {
    vec![tensor("7.momentum.moment_1",7),tensor("7.momentum.moment_2",7)]
}
fn paths() -> BTreeMap<String,String> { BTreeMap::from([("7".into(),"encoder.weight".into())]) }
fn scalars() -> BTreeMap<String,Scalar> {
    BTreeMap::from([("7.__rank".into(),Scalar::from(1usize)),("7.momentum.time".into(),Scalar::from(3usize))])
}

#[test]
fn optimizer_inventory_rejects_partial_entries_without_requiring_unused_parameters() {
    validate_optimizer_inventory(&model(),&moments(),&paths(),&scalars()).unwrap();
    validate_optimizer_inventory(&model(),&[],&BTreeMap::new(),&BTreeMap::new()).unwrap();
    let mut zero_clock = scalars();
    zero_clock.insert("7.momentum.time".into(),Scalar::from(0usize));
    validate_optimizer_inventory(&model(),&moments(),&paths(),&zero_clock).unwrap();
    // Rank/time only, a lone ordinary moment, and an orphan recognized max moment all fail.
    for partial in [vec![],vec![tensor("7.momentum.moment_1",7)],vec![tensor("7.momentum.max_moment_2",7)]] {
        assert!(validate_optimizer_inventory(&model(),&partial,&paths(),&scalars()).is_err());
    }
    for field in ["7.__rank","7.momentum.time"] {
        let mut incomplete = scalars(); incomplete.remove(field);
        assert!(validate_optimizer_inventory(&model(),&moments(),&paths(),&incomplete).is_err());
    }
    assert!(validate_optimizer_inventory(&model(),&moments(),&BTreeMap::new(),&scalars()).is_err());
    assert!(validate_optimizer_inventory(&model(),&[],&paths(),&BTreeMap::new()).is_err());
    for wrong_paths in [BTreeMap::from([("7".into(),"unused.weight".into())]),BTreeMap::from([("99".into(),"encoder.weight".into())])] {
        assert!(validate_optimizer_inventory(&model(),&moments(),&wrong_paths,&scalars()).is_err());
    }
    for field in ["7.__rank","7.momentum.time"] {
        let mut wrong = scalars(); wrong.insert(field.into(),Scalar::from(-1i64));
        assert!(validate_optimizer_inventory(&model(),&moments(),&paths(),&wrong).is_err());
    }
    let mut wrong_rank = scalars(); wrong_rank.insert("7.__rank".into(),Scalar::from(2usize));
    assert!(validate_optimizer_inventory(&model(),&moments(),&paths(),&wrong_rank).is_err());
    let mut duplicate = moments(); duplicate.push(tensor("7.momentum.moment_1",7));
    assert!(validate_optimizer_inventory(&model(),&duplicate,&paths(),&scalars()).is_err());
    let mut wrong_shape = moments();
    wrong_shape[0] = bridge::from_data(TensorData::new(vec![0.0_f32],[1]),"7.momentum.moment_1".into(),Some(7));
    assert!(validate_optimizer_inventory(&model(),&wrong_shape,&paths(),&scalars()).is_err());
    let mut wrong_id = moments(); wrong_id[0].param_id = Some(9);
    assert!(validate_optimizer_inventory(&model(),&wrong_id,&paths(),&scalars()).is_err());
}

fn write_pack(path:&Path,moments:Vec<PackTensor>,paths:BTreeMap<String,String>,scalars:BTreeMap<String,Scalar>) {
    let mut writer = Writer::new(moments);
    for (key,value) in paths { writer = writer.with_metadata(&key,&value); }
    for (key,value) in scalars { writer = writer.with_scalar(&key,value); }
    writer.write_to_file(path).unwrap();
}

#[test]
fn optimizer_training_resume_requires_checked_members_and_matching_cursor() {
    let root = std::env::temp_dir().join(format!("dre-optimizer-inventory-{}",burn::module::ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();
    write_pack(&root.join(WEIGHTS_FILE),model(),BTreeMap::new(),BTreeMap::new());
    write_pack(&root.join(OPTIMIZER_FILE),moments(),paths(),scalars());
    let resume = serde_json::json!({"version":1,"next_step":11,"total_steps":20,"elapsed_seconds":1.0,
        "consumed_tokens":42,"rng_seed":1,"accumulation":1,"batch_documents":1,"batch_tokens":0,
        "packing":{"row_tokens":256,"row_slots":256,"max_padded_tokens":256,"max_padded_slots":256,"length_bucket":32,"max_document_tokens":512},
        "packing_policy":super::super::production_packing::PACKING_POLICY,"best_f1":null,"latest_f1":null,
        "selection_score_identity":null,"loader":null,"validation_identity":"fixture","validation_per_shard":1,
        "recorded_options":{},"tensor_transfer":null,"nonfinite_gradient_retries":0,"nonfinite_gradient_failures":0,"failed_batch":null});
    std::fs::write(root.join(RESUME_FILE),serde_json::to_vec(&resume).unwrap()).unwrap();
    for name in [CONFIG_FILE,TOKENIZER_CONFIG_FILE] { std::fs::write(root.join(name),b"{}").unwrap(); }
    let mut manifest = BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:11,
        relation_prior:"uniform".into(),ablation_switches:BTreeMap::from([
            ("model".into(),"retired_model_fixture".into())]),files:Vec::new()};
    for name in [CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,OPTIMIZER_FILE,RESUME_FILE] {
        manifest.files.push(FileChecksum{file:name.into(),sha256:checksum(&root.join(name)).unwrap()});
    }
    let publish = |manifest:&BundleManifest| {
        std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(manifest).unwrap()).unwrap();
        verified_bundle_manifest(&root).unwrap()
    };
    let verified = publish(&manifest);
    let error = verified_training_resume(&root,&verified).unwrap_err().to_string();
    assert!(error.contains("current model identity"),"{error}");
    manifest.ablation_switches.insert("model".into(), crate::config::TRIPLET_MODEL.into());
    for missing in [OPTIMIZER_FILE,RESUME_FILE] {
        let mut incomplete = manifest.clone(); incomplete.files.retain(|entry|entry.file != missing);
        assert!(verified_training_resume(&root,&publish(&incomplete)).unwrap_err().to_string().contains("missing checksum"));
    }
    manifest.optimizer_steps = 12;
    assert!(verified_training_resume(&root,&publish(&manifest)).unwrap_err().to_string().contains("resume cursor"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "Read-only real production bundle check; set DRE_INTEGRATION_BUNDLE"]
fn optimizer_real_saved_bundle_passes_training_inventory() {
    let root = PathBuf::from(std::env::var_os("DRE_INTEGRATION_BUNDLE").expect("explicit immutable real bundle"));
    let before = checksum(&root.join(MANIFEST_FILE)).unwrap();
    let manifest = verified_bundle_manifest(&root).unwrap();
    let resume = verified_training_resume(&root,&manifest).unwrap();
    assert_eq!(before,checksum(&root.join(MANIFEST_FILE)).unwrap());
    // Rechecking all listed hashes also proves the input payloads remain unchanged.
    verified_bundle_manifest(&root).unwrap();
    println!("REAL_BUNDLE path={} next_step={} manifest_sha256={before}",root.display(),resume.next_step);
}

#[test]
fn native_intrinsic_inventory_checks_every_edge_row() {
    let states=2;
    let shape=[CHAIN_FIELDS,states,states];
    let values=[0.25_f32.ln(),0.75_f32.ln()].repeat(CHAIN_FIELDS*states);
    let transition=|values|bridge::from_data(TensorData::new(values,shape),INTRINSIC_PARAMETERS[1].into(),Some(8));
    let initial=bridge::from_data(TensorData::new(vec![0.5_f32.ln();states],[states]),INTRINSIC_PARAMETERS[0].into(),Some(7));
    let mut intrinsic=vec![initial,transition(values.clone())];
    validate_intrinsic_weights(&intrinsic).unwrap();
    intrinsic.push(tensor(RETIRED_TRANSITION_RESIDUAL,9));
    assert!(validate_intrinsic_weights(&intrinsic).unwrap_err().to_string().contains("retired transition residual"));
    intrinsic.pop();
    intrinsic[1]=bridge::from_data(TensorData::new(values[..states*states].to_vec(),[states,states]),
        INTRINSIC_PARAMETERS[1].into(),Some(8));
    assert!(validate_intrinsic_weights(&intrinsic).is_err());
    let mut values=values;
    // Keep the last edge's total probability mass unchanged while breaking its two rows.
    let edge=(CHAIN_FIELDS-1)*states*states;
    values[edge]=0.5_f32.ln();
    values[edge+states+1]=0.5_f32.ln();
    intrinsic[1]=transition(values);
    assert!(validate_intrinsic_weights(&intrinsic).unwrap_err().to_string().contains("row is not normalized"));
}

#[test]
fn native_momentum_registers_match_current_optimizer_and_reject_stopped_or_partial_layouts() {
    use super::super::production_circuit_optimizer::CircuitMomentum;
    use burn::store::ModuleSnapshot;
    let momentum=CircuitMomentum::zeros(2,&Device::ndarray());
    let registers=momentum.collect(None,None,false);
    assert_eq!(registers.len(),14);
    let names=registers.iter().map(|tensor|tensor.name.as_str()).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(names,std::collections::BTreeSet::from([
        "positive.initial","positive.transition","negative.initial","negative.transition","reach.initial","reach.transition","steps",
        "pending.positive.initial","pending.positive.transition","pending.negative.initial","pending.negative.transition",
        "pending.reach.initial","pending.reach.transition","pending.counts"]));
    validate_native_circuit_momentum(&registers,2).unwrap();
    for missing in &registers {
        let partial=registers.iter().filter(|tensor|tensor.name!=missing.name).cloned().collect::<Vec<_>>();
        assert!(validate_native_circuit_momentum(&partial,2).is_err(),"missing {}",missing.name);
    }
    let mut stopped=registers.clone();
    stopped.push(tensor("positive.stop",100));
    assert!(validate_native_circuit_momentum(&stopped,2).is_err());
    let mut unknown=registers.clone();unknown[0].name="pending.extra.initial".into();
    assert!(validate_native_circuit_momentum(&unknown,2).is_err());
    let mut duplicate=registers.clone();duplicate[0].param_id=duplicate[1].param_id;
    assert!(validate_native_circuit_momentum(&duplicate,2).is_err());
    let mut anonymous=registers.clone();anonymous[0].param_id=None;
    assert!(validate_native_circuit_momentum(&anonymous,2).is_err());
    let transition=registers.iter().position(|tensor|tensor.name=="positive.transition").unwrap();
    for (name,shape) in [("positive.transition",vec![2,2]),("pending.negative.transition",vec![CHAIN_FIELDS,2]),
        ("reach.transition",vec![CHAIN_FIELDS,2,2]),("pending.reach.transition",vec![2,2])] {
        let index=registers.iter().position(|tensor|tensor.name==name).unwrap();
        let mut wrong_shape=registers.clone();
        wrong_shape[index]=bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape),
            name.into(),registers[index].param_id);
        assert!(validate_native_circuit_momentum(&wrong_shape,2).is_err(),"{name}");
    }
    let transition_shape=[CHAIN_FIELDS,2,2];
    let mut wrong_dtype=registers.clone();
    wrong_dtype[transition]=bridge::from_data(TensorData::new(vec![0.0_f32;CHAIN_FIELDS*4],transition_shape).convert_dtype(burn::tensor::DType::F16),
        registers[transition].name.clone(),registers[transition].param_id);
    assert!(validate_native_circuit_momentum(&wrong_dtype,2).is_err());
    for invalid in [-1.0_f32,f32::NAN,f32::INFINITY] {
        let mut values=registers.clone();
        values[transition]=bridge::from_data(TensorData::new(vec![invalid;CHAIN_FIELDS*4],transition_shape),
            registers[transition].name.clone(),registers[transition].param_id);
        assert!(validate_native_circuit_momentum(&values,2).is_err());
    }
    for counter in ["steps","pending.counts"] {
        let index=registers.iter().position(|tensor|tensor.name==counter).unwrap();
        let mut values=registers.clone();let shape=registers[index].shape.to_vec();
        values[index]=bridge::from_data(TensorData::new(vec![0.5_f32;shape.iter().product()],shape),
            counter.into(),registers[index].param_id);
        assert!(validate_native_circuit_momentum(&values,2).is_err());
    }
}
