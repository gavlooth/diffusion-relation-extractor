//! Explicit opt-in production replay at a separately selected weight bundle, or an isolated capture trial.
//! Run serially; GPU execution requires resource admission. Each backward owns a fresh graph/tape.
//! `DRE_DIAG_REPEATS` repeats each fixed-weight batch in one process to separate first-use from warm costs.
//!
//! `production_gold_pair_trace` is a separate, read-only proposed-mode diagnostic. Required:
//! `DRE_DIAG_WEIGHTS` (explicit pinned bundle) and `DRE_DIAG_REPORT` (new JSONL under `runs/exp/`).
//! Optional: `DRE_DIAG_BASELINE_WEIGHTS` (runs first), `DRE_DIAG_STATE` (resume directory/JSON;
//! defaults to baseline weights when supplied, otherwise current weights), or `DRE_DIAG_OPTIONS`
//! (actual ProductionOptions JSON, mutually exclusive with STATE). Options without an explicit
//! `validation_per_shard` use two, not the unrelated native-216 referee.
//! `DRE_DIAG_COUNT` defaults to eight distinct canonical record hashes. Setting it to 54 selects
//! every native row in original loader order, including duplicates, and forbids RECORD_HASHES.
//! Otherwise `DRE_DIAG_RECORD_HASHES` selects an exact comma-separated full-hash subset within
//! that cap. Both checkpoints must retain ordered native/selected row identities and input bytes.
//! Optional `DRE_DIAG_WEIGHTS_SHA256` and `DRE_DIAG_BASELINE_WEIGHTS_SHA256` pin model bytes.
//! Full-54 step-9450 replay must match [TP,FP,FN]=[28,14,259], 287 gold triples. An explicit
//! `DRE_DIAG_BASELINE_REFERENCE` JSON file may replace the baseline reference; its required keys
//! are `optimizer_steps`, `gold_triples`, `score_exact` (three exact integers, no tolerance).
//! A failed reconciliation preserves the summary/expected/actual JSONL and stops before current.
//! The CUDA byte-limit/reserve environment is inherited unchanged. No optimizer, autodiff,
//! training-state writes, threshold replay, provided mode, checked data, or test data is used.
//!
//! `production_gold_mention_representability` is CPU-only offset geometry over all 54 native rows.
//! It uses `DRE_DIAG_WEIGHTS`, `DRE_DIAG_REPORT`, and the same STATE/OPTIONS loader input.
//! It verifies saved config/tokenizer bytes, never opens model/optimizer weights, and calls the
//! existing exact pointer-offset and mention-interval enumerators with zero H=1 geometry tensors.
//! Reported W availability is not a neural score, byte-alternative rank, threshold, or top-K probe.
//!
//! `mention_proposals::production_gold_mention_proposals` is an additional encoder/H2-only probe,
//! not a changed extraction path. It uses the same pinned weights/loader and always all 54 rows.
//! Optional `DRE_DIAG_PROPOSAL_TRACE_REFERENCE` selects the full combined trace JSONL for strict
//! model/config/tokenizer/row/entity/alias replay checks. A mismatch preserves observations,
//! suppresses that row's cause fields and stops; this never tunes the saved decoder policy.
use super::*;
use super::super::production_checkpoint::NonfiniteGradientBatch;

#[path = "production_mention_proposals.rs"]
mod mention_proposals;

fn check_replay_batch(pending: &mut Option<NonfiniteGradientBatch>, offset: usize, step: usize, hash: &str)
    -> Result<(), String> {
    if offset > 0 {
        *pending = None;
    }
    if let Some(pending) = pending {
        if pending.step != step { return Err("pending batch step differs".into()); }
        if pending.batch_hash != hash { return Err("diagnosis must start at the exact pending batch".into()); }
    }
    Ok(())
}

fn diagnosis_report_path_is_allowed(report: &std::path::Path) -> bool {
    !report.components().any(|part| matches!(part, std::path::Component::ParentDir))
        && report.parent().is_some_and(|parent|
            parent.starts_with("runs/prod/diagnosis") || parent.starts_with("runs/exp"))
}

#[test]
fn diagnosis_reports_stay_out_of_production_run_directories_cpu() {
    for path in ["runs/prod/diagnosis/replay.jsonl", "runs/prod/diagnosis/nan-repro/r2/replay.jsonl",
        "runs/exp/diagnosis-replay.jsonl", "runs/exp/trial/replay.jsonl"] {
        assert!(diagnosis_report_path_is_allowed(std::path::Path::new(path)), "{path}");
    }
    for path in ["runs/prod/exp004/metrics.jsonl", "runs/prod/diagnosis-other/replay.jsonl",
        "runs/prod/diagnosis", "runs/exp", "runs/exp/../prod/exp004/metrics.jsonl",
        "runs/prod/diagnosis/../../exp004/metrics.jsonl", "/tmp/replay.jsonl"] {
        assert!(!diagnosis_report_path_is_allowed(std::path::Path::new(path)), "{path}");
    }
}

#[test]
fn replay_pending_failure_checks_only_the_first_batch_cpu() {
    let failure = NonfiniteGradientBatch {
        step: 17, batch_hash: "failed-batch".into(), failed_attempts: 1,
        plan_identity: Some("failed-plan".into()), quantity: Default::default(),
    };
    assert!(check_replay_batch(&mut Some(failure.clone()), 0, 18, "failed-batch").is_err());
    assert!(check_replay_batch(&mut Some(failure.clone()), 0, 17, "different-batch").is_err());
    let mut pending = Some(failure);
    check_replay_batch(&mut pending, 0, 17, "failed-batch").unwrap();
    assert_eq!(pending.as_ref().unwrap().plan_identity.as_deref(), Some("failed-plan"));
    check_replay_batch(&mut pending, 1, 17, "next-batch").unwrap();
    assert!(pending.is_none(), "later replay batches must not reuse the failed batch's plan or resume metadata");
}


struct GradientGroups<'a> {
    grads: &'a GradientsParams,
    path: Vec<String>,
    squared: BTreeMap<String, Tensor<1>>,
    raw: Option<BTreeMap<String, (f64, f32)>>,
}
impl ModuleVisitor for GradientGroups<'_> {
    fn enter_module(&mut self, name: &str, _container: &str) { self.path.push(name.into()); }
    fn exit_module(&mut self, _name: &str, _container: &str) { self.path.pop(); }
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        if let Some(gradient) = self.grads.get::<D>(parameter.id) {
            let group = self.path.iter().take(2).cloned().collect::<Vec<_>>().join(".");
            if let Some(raw) = &mut self.raw {
                let entry = raw.entry(group).or_default();
                for value in host(gradient) {
                    entry.0 += f64::from(value).powi(2);
                    entry.1 = entry.1.max(value.abs());
                }
                return;
            }
            let value = gradient.square().sum();
            let value = self.squared.remove(&group).map_or_else(|| value.clone(), |old| old + value.clone());
            self.squared.insert(group, value);
        }
    }
}
fn gradient_groups(model: &RelationExtractor, grads: &GradientsParams) -> Value {
    let mut visitor = GradientGroups { grads, path: vec![], squared: BTreeMap::new(),
        raw: std::env::var_os("DRE_DIAG_CPU_NORMS").map(|_|BTreeMap::new()) };
    model.visit(&mut visitor);
    if let Some(raw) = visitor.raw {
        let total = raw.values().map(|value|value.0).sum::<f64>().sqrt();
        let groups: BTreeMap<_,_> = raw.iter().map(|(name,value)|(name,value.0.sqrt())).collect();
        let maxima: BTreeMap<_,_> = raw.iter().map(|(name,value)|(name,value.1)).collect();
        return json!({"total":gradient_diagnostics::diagnostic_number(total),"groups":groups.iter().map(|(name,value)|(name,gradient_diagnostics::diagnostic_number(*value))).collect::<BTreeMap<_,_>>(),"maximum_absolute_gradient":maxima,"reduction":"host_f64_from_actual_fp32_gradient_elements"});
    }
    let mut total = 0.0;
    let groups: BTreeMap<_, _> = visitor.squared.into_iter().map(|(name, value)| {
        let square = f64::from(value.into_scalar::<f32>()); total += square;
        (name, square.sqrt())
    }).collect();
    json!({"total": total.sqrt(), "groups": groups})
}

fn evidence_head_gradients(model: &RelationExtractor, grads: &GradientsParams) -> BTreeMap<String,Vec<f32>> {
    let mut values = BTreeMap::new();
    for (name,head) in [
        ("start_key",&model.denoiser.evidence_start_key),("end_key",&model.denoiser.evidence_end_key),
        ("start_query",&model.denoiser.evidence_start_query),("end_query",&model.denoiser.evidence_end_query),
    ] {
        if let Some(gradient) = grads.get::<2>(head.weight.id) { values.insert(format!("{name}.weight"),host(gradient)); }
        if let Some(bias) = &head.bias {
            if let Some(gradient) = grads.get::<1>(bias.id) { values.insert(format!("{name}.bias"),host(gradient)); }
        }
    }
    values
}

/// Inspect serialized FP32 model/Adam tensors without constructing a GPU graph.
fn bundle_finiteness(weights:&Path)->Value {
    use burn::store::{BurnpackStore,ModuleStore};
    let mut files=serde_json::Map::new();
    for name in ["model.bpk",OPTIMIZER_FILE] {
        let mut store=BurnpackStore::from_file(weights.join(name));
        let mut tensors=0usize;let mut elements=0usize;let mut bad=Vec::new();
        for (path,tensor) in store.get_all_tensors().unwrap() {
            let data=burn::store::bridge::to_data(tensor).unwrap();
            assert_eq!(data.dtype(),burn::tensor::DType::F32,"diagnosis expects native FP32 tensors");
            let values=data.as_slice::<f32>().unwrap();
            tensors+=1;elements+=values.len();
            let nan=values.iter().filter(|x|x.is_nan()).count();
            let infinite=values.iter().filter(|x|x.is_infinite()).count();
            if nan+infinite>0 {bad.push(json!({"path":path,"nan_elements":nan,"infinite_elements":infinite}));}
        }
        files.insert(name.into(),json!({"tensors":tensors,"elements":elements,"nonfinite_tensors":bad}));
    }
    Value::Object(files)
}

/// Fills and releases CubeCL tensors before a replayed microbatch so its allocations can reuse poisoned pages.
/// The byte budget is explicit: production checkpoints may coexist with a large persistent memory pool.
#[cfg(feature = "cuda")]
fn poison_cubecl_pool(device: &Device, mebibytes: usize) {
    if mebibytes == 0 {
        return;
    }
    const CHUNK_BYTES: usize = 16 * 1024 * 1024;
    let total_bytes = mebibytes.checked_mul(1024 * 1024).expect("CubeCL poison size fits usize");
    let chunks = total_bytes.div_ceil(CHUNK_BYTES);
    let mut poison = Vec::with_capacity(chunks);
    let mut remaining = total_bytes;
    while remaining > 0 {
        let bytes = remaining.min(CHUNK_BYTES);
        assert_eq!(bytes % std::mem::size_of::<f32>(), 0);
        poison.push(Tensor::<1>::full(
            [bytes / std::mem::size_of::<f32>()],
            f32::NAN,
            device,
        ));
        remaining -= bytes;
    }
    device.sync().expect("CubeCL NaN-pool poison writes");
    drop(poison);
    device.sync().expect("CubeCL NaN-pool poison releases");
}

#[cfg(feature = "cuda")]
fn require_gpu_test_enabled() {
    assert_eq!(
        std::env::var("DRE_TEST_GPU").unwrap_or_default(),
        "1",
        "set DRE_TEST_GPU=1 only inside the approved Spark CUDA window",
    );
}

#[cfg(not(feature = "cuda"))]
fn poison_cubecl_pool(_device: &Device, mebibytes: usize) {
    assert_eq!(mebibytes, 0, "CubeCL pool poisoning requires the CUDA feature");
}

fn selected_microbatch_indices() -> Option<HashSet<usize>> {
    let raw = std::env::var("DRE_DIAG_MICROBATCH_INDICES").ok()?;
    let indices = raw
        .split(',')
        .map(|value| value.parse::<usize>().expect("DRE_DIAG_MICROBATCH_INDICES must be comma-separated indices"))
        .collect::<HashSet<_>>();
    assert!(!indices.is_empty(), "DRE_DIAG_MICROBATCH_INDICES must select at least one microbatch");
    Some(indices)
}

#[test]
#[ignore = "requires an explicitly selected immutable production bundle"]
fn production_bundle_finiteness() {
    let weights=PathBuf::from(std::env::var("DRE_DIAG_WEIGHTS").unwrap());
    let report=PathBuf::from(std::env::var("DRE_DIAG_REPORT").unwrap());
    assert!(diagnosis_report_path_is_allowed(&report), "diagnosis reports must stay under runs/prod/diagnosis/ or runs/exp/");
    let result=bundle_finiteness(&weights);
    std::fs::write(report,serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    for file in result.as_object().unwrap().values() {
        assert!(file["nonfinite_tensors"].as_array().unwrap().is_empty());
    }
}

#[test]
fn exp004_saved_tensor_finiteness_reports_nonfinite_values_without_a_device_cpu() {
    use burn::store::{BurnpackStore,ModuleSnapshot};
    #[derive(Module,Debug)]
    struct Fixture {weight:Param<Tensor<1>>}
    let device=Device::ndarray();
    let fixture=Fixture {weight:Param::from_tensor(Tensor::from_floats([1.0,f32::NAN,f32::INFINITY],&device))};
    let root=std::env::temp_dir().join(format!("dre-saved-finiteness-{}",std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for name in ["model.bpk",OPTIMIZER_FILE] {
        fixture.save_into(&mut BurnpackStore::from_file(root.join(name)).overwrite(true)).unwrap();
    }
    let report=bundle_finiteness(&root);
    for file in report.as_object().unwrap().values() {
        assert_eq!(file["tensors"],1);assert_eq!(file["elements"],3);
        assert_eq!(file["nonfinite_tensors"][0]["path"],"weight");
        assert_eq!(file["nonfinite_tensors"][0]["nan_elements"],1);
        assert_eq!(file["nonfinite_tensors"][0]["infinite_elements"],1);
    }
    std::fs::remove_dir_all(root).unwrap();
}

/// Explicit new diagnostic batch, not an attempt to restore a historical loader batch.
/// Every input record must prepare successfully; no overlength/invalid row is dropped.
fn real_record_examples(path:&Path,tokenizer:&dre_text::SentencePieceTokenizer,
    config:&RelationExtractorConfig,max_tokens:usize)->Result<(Vec<ProductionExample>,Value),String> {
    let bytes=std::fs::read(path).map_err(|error|format!("{}: {error}",path.display()))?;
    let text=std::str::from_utf8(&bytes).map_err(|error|format!("{}: {error}",path.display()))?;
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let mut examples=Vec::new();let mut identities=Vec::new();
    for (index,line) in text.split_terminator('\n').enumerate() {
        let record:crate::data::Record=serde_json::from_str(line)
            .map_err(|error|format!("{}:{}: {error}",path.display(),index+1))?;
        if record.split!="train" {return Err(format!("{}:{}: real-record action diagnosis requires native train records, got {}",path.display(),index+1,record.split));}
        let canonical=serde_json::to_vec(&record).map_err(|error|error.to_string())?;
        let id=record.id.clone();
        let example=super::super::production_data::prepare_example(record,tokenizer,&labels,max_tokens)?
            .ok_or_else(||format!("{}:{}: {id} exceeds declared {max_tokens}-token capacity; refusing a subset",path.display(),index+1))?;
        identities.push(json!({"line":index+1,"id":example.record.id,"source":example.record.source,
            "source_id":example.record.source_id,"schema":example.output_schema,"language":example.record.language,
            "split":example.record.split,"tokens":example.tokenized.len(),
            "line_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(line.as_bytes())),
            "canonical_record_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&canonical)),
            "source_text_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(example.record.text.as_bytes()))}));
        examples.push(example);
    }
    if examples.is_empty() {return Err(format!("{}: real-record diagnostic file is empty",path.display()));}
    let origin=json!({"kind":"explicit_real_records_not_historical_loader_batch","path":path,
        "file_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes)),
        "records":identities,"documents":examples.len(),"selection":"all supplied records, original file order; no subsets",
        "provenance":"operator supplies native source provenance; file/record/source hashes bind the exact input",
        "annotation_semantics":"production prepare_example with bundle tokenizer/ontology; source schema and unknown annotations unchanged"});
    Ok((examples,origin))
}

fn complete_real_record_plans(plans:&[PlannedMicrobatch],documents:usize)->Result<(),String> {
    let mut seen=vec![false;documents];
    for &index in plans.iter().flat_map(|plan|plan.placement.iter().flatten()) {
        let visited=seen.get_mut(index).ok_or_else(||format!("real-record physical plan references absent document {index}"))?;
        if *visited {return Err(format!("real-record physical plans repeat document {index}"));}
        *visited=true;
    }
    if let Some(index)=seen.iter().position(|visited|!*visited) {
        return Err(format!("real-record physical plans omit document {index}; refusing a subset"));
    }
    Ok(())
}

#[test]
fn explicit_real_record_diagnosis_preserves_all_bytes_schema_and_unknown_pairs_cpu() {
    let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(vec!["NO_RELATION".into(),"klue:works".into()],"NO_RELATION".into()));
    let first=super::review_regressions::fixture_record("train",0);
    let second=super::review_regressions::fixture_record("train",1);
    let first_line=serde_json::to_string(&first).unwrap();let second_line=serde_json::to_string(&second).unwrap();
    let bytes=format!("{first_line}\r\n{second_line}\n");
    let path=std::env::temp_dir().join(format!("dre-real-record-diagnostic-{}.jsonl",std::process::id()));
    std::fs::write(&path,&bytes).unwrap();
    let (examples,origin)=real_record_examples(&path,&tokenizer,&config,4096).unwrap();
    assert_eq!(examples.len(),2);
    assert_eq!(examples[0].record,first);assert_eq!(examples[1].record,second);
    for example in &examples {
        assert_eq!(example.output_schema,"klue");
        assert_eq!(example.candidate_pairs,vec![(0,1)],"unrated reverse pairs must stay unknown");
    }
    assert_eq!(origin["file_sha256"],dre_text::source::sha256_hex(&dre_text::source::sha256(bytes.as_bytes())));
    assert_eq!(origin["records"][0]["line_sha256"],
        dre_text::source::sha256_hex(&dre_text::source::sha256(format!("{first_line}\r").as_bytes())));
    assert_eq!(origin["records"][1]["id"],second.id);
    assert!(real_record_examples(&path,&tokenizer,&config,0).is_err());
    std::fs::write(&path,format!("{first_line}\nnot-a-record\n")).unwrap();
    assert!(real_record_examples(&path,&tokenizer,&config,4096).is_err(),"a malformed later record cannot be dropped");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn explicit_real_record_plans_reject_omitted_duplicate_and_absent_documents_cpu() {
    let plan=|placement|PlannedMicrobatch {placement,tokens:1,slots_per_row:2,oversized_document:false};
    assert!(complete_real_record_plans(&[plan(vec![vec![1],vec![0]])],2).is_ok());
    assert!(complete_real_record_plans(&[plan(vec![vec![0]])],2).unwrap_err().contains("omit"));
    assert!(complete_real_record_plans(&[plan(vec![vec![0,0],vec![1]])],2).unwrap_err().contains("repeat"));
    assert!(complete_real_record_plans(&[plan(vec![vec![0,2]])],2).unwrap_err().contains("absent"));
}

/// Fixed-weight real-batch A1/A2 comparison:
/// DRE_DIAG_ACTION_PAIR=1, DRE_DIAG_WEIGHTS=<bundle>, DRE_DIAG_STATE=<resume>,
/// DRE_DIAG_REPORT=runs/prod/diagnosis/<new-report>.jsonl. Optionally set
/// DRE_DIAG_CPU=1; GPU execution requires the caller's resource admission.
/// Do not set DRE_DIAG_UPDATE or DRE_DIAG_PROFILE_OPTIMIZER. The completed
/// paired_action_gradient_summary is the only matched before/after comparison;
/// it ablates A1/A2 on the current policy, not older bank/Fact implementations.
/// DRE_DIAG_REAL_RECORDS=<native train Record JSONL> explicitly replaces loader
/// restoration with one new all-record logical batch; state supplies seed/counters/
/// packing only. DRE_DIAG_ACTION_REWARD_ONLY=1 instead runs one sampled-training
/// forward per physical microbatch, reporting return variances but no gradients.
/// DRE_DIAG_COMPONENT_SHARD=1 with ACTION_PAIR and an explicit COMPONENTS list
/// measures just that component shard in a fresh process. Its named shard report
/// is PARTIAL, never a full norm/share gate; merge only identical verified inputs
/// after every required component and combined norm has its own actual job.
/// Optional DRE_DIAG_ACTION_VARIANT=original_attached_sum|detached_fixed_reference
/// is allowed ONLY for shards. A single-variant shard is unmatched until external
/// reconciliation; run each (variant, component) in its own fresh process.
#[test]
#[ignore = "requires an explicit production bundle/data and CPU or resource-admitted GPU invocation"]
fn production_component_gradient_replay() -> Result<(), String> {
    let weights = PathBuf::from(std::env::var("DRE_DIAG_WEIGHTS").expect("DRE_DIAG_WEIGHTS"));
    let resume = PathBuf::from(std::env::var("DRE_DIAG_STATE").expect("DRE_DIAG_STATE"));
    let report = PathBuf::from(std::env::var("DRE_DIAG_REPORT").expect("DRE_DIAG_REPORT"));
    assert!(diagnosis_report_path_is_allowed(&report), "diagnosis reports must stay under runs/prod/diagnosis/ or runs/exp/");
    let steps: usize = std::env::var("DRE_DIAG_STEPS").unwrap_or("1".into()).parse().unwrap();
    let repeats: usize = std::env::var("DRE_DIAG_REPEATS").unwrap_or_else(|_| "1".into())
        .parse().expect("DRE_DIAG_REPEATS must be a positive integer");
    assert!(repeats > 0, "DRE_DIAG_REPEATS must be positive");
    let hashes: HashSet<String> = std::env::var("DRE_DIAG_HASHES").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect();
    // This route is opt-in and test-only. It never supplies diagnostic gradients
    // to an optimizer and never changes the loaded production policy identity.
    let action_pair=std::env::var_os("DRE_DIAG_ACTION_PAIR").is_some();
    let component_shard=std::env::var_os("DRE_DIAG_COMPONENT_SHARD").is_some();
    assert!(!component_shard||(action_pair&&steps==1&&repeats==1&&std::env::var_os("DRE_DIAG_COMPONENTS").is_some()),
        "component shards require paired mode, one batch/repeat, and an explicit component list");
    let action_variant=std::env::var("DRE_DIAG_ACTION_VARIANT").ok();
    assert!(action_variant.is_none()||component_shard,
        "an explicit action variant is allowed only in partial component-shard mode");
    assert!(action_variant.as_deref().is_none_or(|variant|["original_attached_sum","detached_fixed_reference"].contains(&variant)),
        "unknown diagnostic action variant");
    let reward_only=std::env::var_os("DRE_DIAG_ACTION_REWARD_ONLY").is_some();
    let real_records=std::env::var_os("DRE_DIAG_REAL_RECORDS").map(PathBuf::from);
    assert!(!reward_only||(!action_pair&&repeats==1),
        "reward-only diagnosis is one forward pass, not a paired gradient replay");
    assert!(real_records.is_none()||(steps==1&&hashes.is_empty()),
        "explicit real-record diagnosis uses every supplied record as one new logical batch");
    let required_components=gradient_diagnostics::COMPONENTS.iter().copied()
        .chain(["supervised","refinement_total","total"]).collect::<Vec<_>>().join(",");
    let components = std::env::var("DRE_DIAG_COMPONENTS")
        .unwrap_or_else(|_|if action_pair {required_components.clone()}else{
            gradient_diagnostics::COMPONENTS.iter().copied().chain(["total"]).collect::<Vec<_>>().join(",")});
    assert!(components.split(',').all(|c|["total","supervised","refinement_total"].contains(&c)
        || gradient_diagnostics::COMPONENTS.contains(&c)));
    assert!(!action_pair||component_shard||components==required_components,
        "full paired diagnosis requires all components; subsets require explicit DRE_DIAG_COMPONENT_SHARD=1");
    let component_names=components.split(',').collect::<Vec<_>>();
    assert_eq!(component_names.iter().copied().collect::<HashSet<_>>().len(),component_names.len(),
        "diagnostic component list must not repeat components");
    let first_component=component_names[0];
    let update = std::env::var_os("DRE_DIAG_UPDATE").is_some();
    let profile_optimizer=std::env::var_os("DRE_DIAG_PROFILE_OPTIMIZER").is_some();
    assert!(!action_pair||(!update&&!profile_optimizer),
        "paired action diagnosis is fixed-weight only; no optimizer or capture-trial update");
    assert!((!reward_only&&real_records.is_none())||(!update&&!profile_optimizer),
        "real-record/reward-only diagnosis cannot apply or profile optimizer updates");
    assert!(!profile_optimizer || (!update && components=="total"),
        "optimizer profiling requires fixed-weight total-objective replay");
    assert!(!update || (components=="total" && hashes.is_empty() && weights==resume),
        "capture trials require the weight bundle's own loader and unfiltered total objective");
    assert!(!update || repeats == 1, "capture trials cannot repeat a fixed loader batch");
    let poison_mib: usize = std::env::var("DRE_DIAG_POOL_POISON_MIB")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .expect("DRE_DIAG_POOL_POISON_MIB must be an integer MiB count");
    let cpu=std::env::var_os("DRE_DIAG_CPU").is_some();
    let device = if cpu { Device::ndarray().autodiff() } else { gpu_device().autodiff() };
    let bundle = load_bundle(&weights, &device).unwrap();
    let bundle_identity=serde_json::to_value(&bundle.manifest).map_err(|error|error.to_string())?;
    let mut state: ResumeState = if resume.is_dir() { read_resume(&resume).unwrap() } else {
        serde_json::from_slice(&std::fs::read(&resume).unwrap()).unwrap()
    };
    let mut loader=if real_records.is_none() {
        rebind_loader_tokenizer(&mut state,&weights.join(TOKENIZER_CONFIG_FILE))?;
        let snapshot:LoaderState=serde_json::from_value(state.loader.clone()).map_err(|error|error.to_string())?;
        Some(Loader::restore(snapshot.config.clone(),&bundle.config.ontology,snapshot)?)
    }else{None};
    let (mut explicit_examples,batch_origin)=if let Some(path)=&real_records {
        let (examples,origin)=real_record_examples(path,&bundle.tokenizer,&bundle.config,state.packing.max_document_tokens)?;
        (Some(examples),origin)
    }else{(None,json!({"kind":"historical_loader_restoration","state":resume}))};
    let recovery_journal=loader.as_ref().map(|loader|loader.allocation_recovery().clone()).unwrap_or_default();
    let recovery = super::super::production_recovery::AllocationRecovery::install(
        report.parent().unwrap().join("allocation-recovery.json"),recovery_journal);
    let mut out = OpenOptions::new().create(true).append(true).open(&report).unwrap();
    log(&mut out,json!({"kind":"diagnostic_batch_origin","origin":batch_origin,"weights":weights,"state_counter_source":resume,
        "step":state.next_step,"rng_seed":state.rng_seed,"consumed_tokens":state.consumed_tokens,
        "historical_batch_match":real_records.is_none(),"reward_only":reward_only}))?;
    log(&mut out,json!({"kind":"diagnostic_tokenizer","model_sha256":bundle.tokenizer.model_sha256_hex(),
        "vocabulary":bundle.tokenizer.vocab_size(),"bundle":weights}))?;
    let initial_finiteness=bundle_finiteness(&weights);
    log(&mut out,json!({"kind":"bundle_finiteness","weights":weights,"files":initial_finiteness})).unwrap();
    for file in initial_finiteness.as_object().unwrap().values() {
        assert!(file["nonfinite_tensors"].as_array().unwrap().is_empty(),"saved model/Adam must be finite");
    }
    // The replay runs the phase-2 objective, so the pair encoder is frozen as in phase-2 training (its inputs
    // still receive gradients); reported norms and capture-trial updates then match production.
    let mut model = bundle.model;
    model.pairs = pair_parameters_for_phase(model.pairs,2);
    if reward_only {model=model.no_grad();}
    let config = bundle.config;
    let mut optimizer: Option<ModuleOptimizer> = update.then(|| production_optimizer(&config.train.optimizer)
        .load(weights.join(OPTIMIZER_FILE)).unwrap());
    let mut matched = 0;
    for offset in 0..steps {
        let before=loader.as_ref().map(|loader|loader.snapshot());
        let started = Instant::now();
        let examples=if let Some(examples)=explicit_examples.take() {examples}
            else{loader.as_mut().expect("historical loader").next_batch(2)?};
        assert!(!examples.is_empty());
        let hash = super::super::production_recovery::batch_identity(&examples);
        if real_records.is_none() {check_replay_batch(&mut state.nonfinite_gradient_batch,offset,state.next_step,&hash)?;}
        log(&mut out,json!({"kind":"replay_loader_batch","origin":batch_origin,"offset":offset,"loader_step":state.next_step+offset,"batch_hash":hash,
            "documents":examples.len(),"selected":hashes.is_empty()||hashes.contains(&hash),
            "document_identities":examples.iter().map(|example|super::super::production_recovery::document_identity(example)[..16].to_string()).collect::<Vec<_>>(),
            "document_tokens":examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>()})).unwrap();
        if !hashes.is_empty() && !hashes.contains(&hash) { continue; }
        matched += 1;
        let step = state.next_step + offset;
        let mut batch_state = state.clone();
        if let Some(before)=before {
            batch_state.loader=serde_json::to_value(before).map_err(|error|error.to_string())?;
            batch_state.next_step=step;
            let batch_state_path=report.parent().unwrap().join(format!("batch-{hash}.resume.json"));
            std::fs::write(batch_state_path,serde_json::to_vec_pretty(&batch_state).map_err(|error|error.to_string())?)
                .map_err(|error|error.to_string())?;
        }
        let planned = phase2_plans(&examples,&config,&state.packing,step,state.rng_seed).unwrap();
        // DRE_DIAG_PLANS replays recorded `physical_plans` (placement, tokens_per_row, queries_per_row,
        // oversized_document) verbatim, so a failed attempt's exact microbatch grouping can be reproduced.
        let plans=if let Ok(recorded)=std::env::var("DRE_DIAG_PLANS") {
            let recorded:Vec<Value>=serde_json::from_str(&recorded).expect("DRE_DIAG_PLANS must be a JSON list of physical plans");
            recorded.iter().map(|plan| super::super::production_packing::PlannedMicrobatch {
                placement:serde_json::from_value(plan["placement"].clone()).unwrap(),
                tokens:plan["tokens_per_row"].as_u64().unwrap() as usize,
                slots_per_row:plan["queries_per_row"].as_u64().unwrap() as usize,
                oversized_document:plan["oversized_document"].as_bool().unwrap(),
            }).collect::<Vec<_>>()
        } else {
            super::super::production_recovery::constrain_plans(planned,&examples,&state.packing,
                loader.as_ref().and_then(|loader|loader.allocation_recovery().batches.get(&hash)),
                state.recorded_options.get("max_documents_per_microbatch").and_then(Value::as_u64).map(|n|n as usize),
                |index|phase2_slot_count(&examples[index],&config,step,state.rng_seed),plan_query_microbatches).unwrap()
        };
        if real_records.is_some() {complete_real_record_plans(&plans,examples.len())?;}
        let physical_plans=gradient_diagnostics::physical_plans(&plans,state.rng_seed,step);
        let plan_identity=gradient_diagnostics::plan_identity(&physical_plans).unwrap();
        if real_records.is_none() {state.bind_gradient_plans(&plan_identity)?;}
        let selected_microbatches = selected_microbatch_indices();
        assert!((!action_pair&&!reward_only&&real_records.is_none())||selected_microbatches.is_none(),
            "paired/reward-only/real-record diagnosis requires the complete logical batch, not a microbatch subset");
        if let Some(indices) = &selected_microbatches {
            assert!(indices.iter().all(|&index| index < plans.len()),
                "DRE_DIAG_MICROBATCH_INDICES selects an index outside the recorded physical plans");
        }
        let mut selected_microbatch_log = selected_microbatches.as_ref()
            .map(|indices| indices.iter().copied().collect::<Vec<_>>());
        if let Some(indices) = &mut selected_microbatch_log { indices.sort_unstable(); }
        let pad = bundle.tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad> token")?;
        let plain = device.clone().without_autodiff();
        log(&mut out,json!({"kind":"replay_batch","origin":batch_origin,"loader_step":step,"batch_hash":hash,"plan_identity":plan_identity,"physical_plans":physical_plans,"weights":weights,"state":resume,"documents":examples.len(),"physical_microbatches":plans.len(),"method":if update {"isolated AdamW trial; capture pre-update weights and loader on norm >100"} else if reward_only {"sampled-training forward only; no backward or optimizer updates; no gradient claims"} else {"fixed current weights, deterministic step seeds; no optimizer updates"}})).unwrap();
        log(&mut out,json!({"kind":"replay_controls","pool_poison_mib":poison_mib,"selected_microbatches":selected_microbatch_log})).unwrap();
        if reward_only {
            let mut returns=Vec::new();let mut modes=Vec::new();
            for (micro,physical) in plans.iter().enumerate() {
                recovery.enter(&hash,step,physical,&examples);
                device.seed(seed(state.rng_seed,step,micro));
                let (objective,trajectory)=dre_relations::refinement_action::diagnostic_action_graph(false,||
                    phase2_objective(&model,&config,&examples,physical,step,state.rng_seed,state.consumed_tokens,0,pad,examples.len(),&device));
                let objective=objective?;
                let observations=gradient_diagnostics::return_observations(&objective);
                let trajectory_bytes=serde_json::to_vec(&trajectory).map_err(|error|error.to_string())?;
                log(&mut out,json!({"kind":"action_reward_forward","batch_origin":batch_origin,"batch_hash":hash,
                    "loader_step":step,"microbatch":micro,"observations":observations,
                    "action_trajectory_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&trajectory_bytes)),
                    "gradient_measurement":false,"backward_passes":0}))?;
                modes.extend(objective.refinement_returns.iter().map(|value|objective.refinement_return_documents.iter()
                    .find(|(row,document,_,_,_)|(*row,*document)==value.owner).map(|(_,_,_,_,provided)|*provided)));
                returns.extend(objective.refinement_returns);
                recovery.leave();
            }
            log(&mut out,json!({"kind":"action_reward_forward_summary","batch_origin":batch_origin,"batch_hash":hash,
                "weights":weights,"state_counter_source":resume,"loader_step":step,"rng_seed":state.rng_seed,
                "physical_plans":physical_plans,"plan_identity":plan_identity,"documents":examples.len(),
                "return_statistics":gradient_diagnostics::return_statistics(&returns),
                "return_statistics_by_mode":gradient_diagnostics::return_statistics_by_mode(modes.iter().copied().zip(returns.iter())),
                "gradient_measurement":false,"backward_passes":0,"optimizer_updates":0,
                "action_graph":"detached_fixed_reference","sampling":"training categorical draws, not inference argmax",
                "quality_gate":"return component measurement only; no gradient or quality gate claim"}))?;
            continue;
        }
        let mut head_reference = BTreeMap::<String,Vec<f32>>::new();
        let mut trajectory_reference=BTreeMap::<usize,Value>::new();
        let mut execution_reference=BTreeMap::<usize,dre_relations::refinement_action::DiagnosticExecutionCosts>::new();
        let mut batch_returns=Vec::new();
        let mut batch_return_modes=Vec::new();
        let variants:&[bool]=match action_variant.as_deref() {
            Some("original_attached_sum")=>&[true],Some("detached_fixed_reference")=>&[false],
            None if action_pair=>&[true,false],None=>&[false],Some(_)=>unreachable!("validated action variant"),
        };
        for repeat in 0..repeats {
        let mut paired_norms=BTreeMap::<String,BTreeMap<String,f64>>::new();
        for &original in variants {
        let graph=if original {"original_attached_sum"}else{"detached_fixed_reference"};
        for component in components.split(',') {
            let mut profile_optimizer=if profile_optimizer {
                Some(production_optimizer(&config.train.optimizer)
                    .load(weights.join(OPTIMIZER_FILE)).unwrap())
            } else {None};
            dre_core::profile::memory_phase("replay_repeat_begin",&device,||json!({
                "batch_hash":hash,"repeat":repeat,"component":component,"step":step}).to_string());
            let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
            let mut value = 0.0;
            log(&mut out,json!({"kind":"component_begin","loader_step":step,"batch_hash":hash,"component":component,"repeat":repeat,
                "action_graph":graph,"comparison":if action_pair {"paired_pending_trajectory_check"}else{"unmatched_single_graph"}})).unwrap();
            for (micro, physical) in plans.iter().enumerate()
                .filter(|(micro, _)| selected_microbatches.as_ref().is_none_or(|indices| indices.contains(micro))) {
                recovery.enter(&hash,step,physical,&examples);
                if std::env::var_os("DRE_DIAG_FEATURES").is_some() {
                    let (ids,layout,_) = physical_input_data(&examples,physical,pad,true,&plain);
                    let shape = [layout.host.batch(),layout.host.tokens()];
                    let ids = Tensor::<2,Int>::from_data(burn::tensor::TensorData::new(ids,shape),&plain);
                    let features = host(model.encoder.valid().forward(&ids,&layout).h_final);
                    let max = features.iter().fold(0.0f32,|m,x|m.max(x.abs()));
                    let rms = (features.iter().map(|&x|f64::from(x).powi(2)).sum::<f64>()/features.len() as f64).sqrt();
                    log(&mut out,json!({"kind":"source_features","component":component,"batch_hash":hash,"microbatch":micro,"maximum_absolute":max,"rms":rms})).unwrap();
                }
                device.seed(seed(state.rng_seed,step,micro));
                poison_cubecl_pool(&device, poison_mib);
                dre_core::profile::memory_phase("replay_microbatch_begin",&device,||json!({"batch_hash":hash,"microbatch":micro,
                    "placement":physical.placement,"tokens_per_row":physical.tokens}).to_string());
                let forward=||phase2_objective(&model,&config,&examples,physical,step,state.rng_seed,state.consumed_tokens,0,pad,examples.len(),&device);
                let objective=if action_pair {
                    let replayed=execution_reference.contains_key(&micro);
                    let ((result,trajectory),execution)=dre_relations::refinement_action::diagnostic_execution_costs(
                        execution_reference.get(&micro),||
                            dre_relations::refinement_action::diagnostic_action_graph(original,forward));
                    let measured_seconds=execution.measured_seconds.iter().sum::<f64>();
                    let charged_seconds=execution.charged_seconds.iter().sum::<f64>();
                    if !replayed {execution_reference.insert(micro,execution);}
                    log(&mut out,json!({"kind":"paired_execution_cost","batch_hash":hash,"microbatch":micro,
                        "repeat":repeat,"component":component,"action_graph":graph,"replayed":replayed,
                        "measured_seconds":measured_seconds,"charged_seconds":charged_seconds}))?;
                    let objective=result?;
                    let observations=gradient_diagnostics::return_observations(&objective);
                    let signature=json!({"trajectory":trajectory,"returns":observations});
                    if let Some(reference)=trajectory_reference.get(&micro) {
                        if reference!=&signature {
                            log(&mut out,json!({"kind":"action_gradient_comparison_rejected","batch_hash":hash,
                                "microbatch":micro,"repeat":repeat,"component":component,"action_graph":graph,
                                "comparison":"UNMATCHED_TRAJECTORY_OR_RETURN","reference":reference,"actual":signature}))?;
                            return Err("action gradient pair is UNMATCHED: sampled decisions or host returns differ".into());
                        }
                    } else {
                        trajectory_reference.insert(micro,signature.clone());
                        batch_returns.extend(objective.refinement_returns.iter().cloned());
                        batch_return_modes.extend(objective.refinement_returns.iter().map(|value|
                            objective.refinement_return_documents.iter()
                                .find(|(row,document,_,_,_)|(*row,*document)==value.owner)
                                .map(|(_,_,_,_,provided)|*provided)));
                    }
                    if component==first_component {
                        let bytes=serde_json::to_vec(&signature).map_err(|error|error.to_string())?;
                        log(&mut out,json!({"kind":"action_return_components","batch_hash":hash,"loader_step":step,
                            "microbatch":micro,"repeat":repeat,"action_graph":graph,"observations":observations,
                            "trajectory_and_return_hash":dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))}))?;
                    }
                    objective
                }else{forward()?};
                let readback_profile=profile::begin("replay_loss_readbacks",profile::Context {step:Some(step),micro:Some(micro),..Default::default()});
                let (loss,weighted_loss)=gradient_diagnostics::replay_objective(objective,component).unwrap();
                profile::finish_host(readback_profile);
                dre_core::profile::memory_phase("replay_objective_readback",&device,||json!({"loss":weighted_loss}).to_string());
                value+=weighted_loss;
                if !loss.is_tracked() {recovery.leave();continue;}
                let backward_profile=profile::begin("replay_backward",profile::Context {step:Some(step),micro:Some(micro),..Default::default()});
                let fresh=GradientsParams::from_grads(loss.backward(),&model);
                profile::finish(backward_profile,|buffers|buffers.gradients(&model,&fresh));
                dre_core::profile::memory_phase("replay_backward",&device,||json!({}).to_string());
                let accumulate_profile=profile::begin("replay_accumulate",profile::Context {step:Some(step),micro:Some(micro),..Default::default()});
                super::super::production_recovery::assert_gradient_shapes(&model,&fresh);
                accumulator.accumulate(&model,fresh);
                let accumulated = accumulator.grads();
                // NdArray executes eagerly; only Cube gradients have deferred device handles.
                if cpu {recovery.leave();}else{recovery.finish_microbatch(&model,&accumulated);}
                accumulator.accumulate(&model,accumulated);
                profile::finish_host(accumulate_profile);
                dre_core::profile::memory_phase("replay_accumulate",&device,||json!({}).to_string());
            }
            let gradients = accumulator.grads();
            dre_core::profile::memory_phase("replay_microbatches_end",&device,||json!({}).to_string());
            let production_norm = super::super::training_loop::global_gradient_norm(&model,&gradients);
            dre_core::profile::memory_phase("replay_production_norm_end",&device,||json!({}).to_string());
            let norms = gradient_groups(&model,&gradients);
            let nonfinite=gradient_diagnostics::nonfinite_parameters(&model,&gradients).unwrap();
            log(&mut out,json!({"kind":"component_gradient","loader_step":step,"batch_hash":hash,"component":component,"repeat":repeat,
                "action_graph":graph,"comparison":if action_variant.is_some() {"unmatched_single_variant_pending_external_pair"}
                    else if action_pair {"pair_member_pending_completed_summary"}else{"unmatched_single_graph"},
                "loss":gradient_diagnostics::diagnostic_number(value),"production_gradient_norm":gradient_diagnostics::diagnostic_number(production_norm),
                "norms":norms,"nonfinite_gradients":nonfinite})).unwrap();
            if action_pair {paired_norms.entry(graph.into()).or_default().insert(component.into(),production_norm);}
            if std::env::var_os("DRE_DIAG_ASSERT_FINITE").is_some() {
                assert_eq!(nonfinite["nan_elements"],0,"poisoned replay produced NaN gradients");
                assert_eq!(nonfinite["infinite_elements"],0,"poisoned replay produced infinite gradients");
            }
            println!("step={step} component={component} loss={value} norm={}",norms["total"]);
            if std::env::var_os("DRE_DIAG_COMPARE_HEADS").is_some() {
                if component=="evidence" { head_reference = evidence_head_gradients(&model,&gradients); }
                if component=="total" && !head_reference.is_empty() {
                    let actual = evidence_head_gradients(&model,&gradients);
                    let differences: BTreeMap<_,_> = actual.iter().map(|(name,values)| {
                        let reference = &head_reference[name];
                        let (index,maximum) = values.iter().zip(reference).enumerate().map(|(i,(&a,&b))|(i,(f64::from(a)-f64::from(b)).abs()))
                            .max_by(|a,b|a.1.total_cmp(&b.1)).unwrap();
                        (name,json!({"maximum_absolute_difference":maximum,"index":index,"evidence":reference[index],"total":values[index],
                            "l2_difference":values.iter().zip(reference).map(|(&a,&b)|(f64::from(a)-f64::from(b)).powi(2)).sum::<f64>().sqrt()}))
                    }).collect();
                    log(&mut out,json!({"kind":"direct_head_adjoint_comparison","batch_hash":hash,"differences":differences})).unwrap();
                }
            }
            dre_core::profile::memory_phase("replay_diagnostic_gradients_end",&device,||json!({}).to_string());
            if let Some(optimizer)=profile_optimizer.as_mut() {
                let optimizer_profile=profile::begin("replay_optimizer_clip_update",profile::Context {step:Some(step),..Default::default()});
                let (gradients,_,_)=clip_and_split(&model,gradients,&HashSet::new(),config.train.optimizer.gradient_clip_norm);
                let encoder_learning_rate=state.recorded_options["encoder_learning_rate"].as_f64().expect("recorded encoder learning rate");
                let rate=super::super::production_import::module_learning_rate(
                    state.learning_rate(&config.train.optimizer,step),encoder_learning_rate,config.train.optimizer.learning_rate);
                let updated=optimizer.step(rate,model.clone(),gradients);
                if !cpu&&dre_core::profile::time_phases_enabled() {
                    recovery.finish_optimizer(&updated);
                }
                profile::finish(optimizer_profile,|buffers|buffers.parameters(&updated));
                log(&mut out,json!({"kind":"profile_optimizer_discarded","step":step,
                    "semantics":"AdamW applied to a clone; fixed replay weights and production bundle unchanged"})).unwrap();
            } else if update {
                assert!(value.is_finite() && production_norm.is_finite(),"nonfinite objective or norm must not reach AdamW");
                assert_eq!(nonfinite["nan_elements"],0,"NaN gradients must not reach AdamW");
                assert_eq!(nonfinite["infinite_elements"],0,"infinite gradients must not reach AdamW");
                let (gradients,_,norm) = clip_and_split(&model,gradients,&HashSet::new(),config.train.optimizer.gradient_clip_norm);
                if production_norm > 100.0 || norms["total"].as_f64().unwrap() > 100.0 {
                    let capture = report.parent().unwrap().join(format!("captured-step-{}",batch_state.next_step));
                    save_production_bundle(&capture,"latest",&model,&config,&bundle.tokenizer_files,
                        optimizer.as_ref().unwrap(),&batch_state,None).unwrap();
                    log(&mut out,json!({"kind":"captured_spike","step":batch_state.next_step,"gradient_norm":production_norm,"post_readback_gradient_norm":norm,"checkpoint":capture.join("latest")})).unwrap();
                }
                let encoder_learning_rate=state.recorded_options["encoder_learning_rate"].as_f64().expect("recorded encoder learning rate");
                let rate=super::super::production_import::module_learning_rate(
                    state.learning_rate(&config.train.optimizer,step),encoder_learning_rate,config.train.optimizer.learning_rate);
                model = optimizer.as_mut().unwrap().step(rate,model,gradients);
                if cpu {recovery.leave();}else{recovery.finish_optimizer(&model);}
                state.consumed_tokens += examples.iter().map(|e|e.tokenized.len() as u64).sum::<u64>();
                state.clear_gradient_batch();
                let mut after = state.clone();
                after.next_step = step+1;
                after.loader = serde_json::to_value(loader.as_ref().expect("capture trial historical loader").snapshot()).unwrap();
                save_production_bundle(&report.parent().unwrap().join("capture-trial"),"latest",&model,&config,
                    &bundle.tokenizer_files,optimizer.as_ref().unwrap(),&after,None).unwrap();
                let checkpoint=report.parent().unwrap().join("capture-trial/latest");
                let finiteness=bundle_finiteness(&checkpoint);
                log(&mut out,json!({"kind":"bundle_finiteness","weights":checkpoint,"files":finiteness})).unwrap();
                for file in finiteness.as_object().unwrap().values() {
                    assert!(file["nonfinite_tensors"].as_array().unwrap().is_empty(),"updated model/Adam must remain finite");
                }
                log(&mut out,json!({"kind":"trial_step","step":after.next_step,"gradient_norm":norm,
                    "tokens_per_second":examples.iter().map(|e|e.tokenized.len()).sum::<usize>() as f64/started.elapsed().as_secs_f64()})).unwrap();
            }
            dre_core::profile::memory_phase("replay_repeat_end",&device,||json!({
                "batch_hash":hash,"repeat":repeat,"component":component,"step":step}).to_string());
        }
        }
        if action_pair {
            let trajectory_hashes=trajectory_reference.iter().map(|(&micro,signature)| {
                let bytes=serde_json::to_vec(signature).map_err(|error|error.to_string())?;
                Ok((micro,dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))))
            }).collect::<Result<BTreeMap<_,_>,String>>()?;
            let norm_values=paired_norms.iter().map(|(graph,norms)|(graph.clone(),norms.iter()
                .map(|(component,&norm)|(component.clone(),gradient_diagnostics::diagnostic_number(norm)))
                .collect::<BTreeMap<_,_>>())).collect::<BTreeMap<_,_>>();
            if component_shard {
                let missing=required_components.split(',').filter(|component|!component_names.contains(component)).collect::<Vec<_>>();
                log(&mut out,json!({"kind":"paired_action_gradient_component_shard","loader_step":step,"batch_hash":hash,
                    "weights":weights,"verified_bundle_manifest":bundle_identity,"state":resume,"batch_origin":batch_origin,
                    "rng_seed":state.rng_seed,"consumed_tokens":state.consumed_tokens,"logical_documents":examples.len(),
                    "physical_plans":physical_plans,"plan_identity":plan_identity,
                    "trajectory_and_return_hashes":trajectory_hashes,
                    "comparison":if action_variant.is_some() {"UNMATCHED_SINGLE_VARIANT_PENDING_EXTERNAL_PAIR"}else{"matched_before_after_component_shard"},
                    "variant_complete":true,"shard_pair_complete":action_variant.is_none(),"full_component_measurement":false,
                    "requested_action_variant":action_variant,"required_action_variants":["original_attached_sum","detached_fixed_reference"],
                    "measured_action_variants":paired_norms.keys().collect::<Vec<_>>(),
                    "required_component_variant_measurements":2*required_components.split(',').count(),
                    "measured_components":component_names,"required_components":required_components.split(',').collect::<Vec<_>>(),
                    "missing_components":missing,"component_gradient_norms":norm_values,
                    "return_statistics":gradient_diagnostics::return_statistics(&batch_returns),
                    "return_statistics_by_mode":gradient_diagnostics::return_statistics_by_mode(
                        batch_return_modes.iter().copied().zip(batch_returns.iter())),
                    "merge_requirement":"identical verified bundle, raw record file/batch, counters/seeds, physical plans and every trajectory/return hash; 15 actual component norms PER variant, 30 (variant, component) measurements",
                    "quality_gate":"PARTIAL shard only; a single variant is UNMATCHED until external merge; no full gradient/share or quality gate claim; combined norms require their own actual jobs"}))?;
            }else{
                let shares=paired_norms.iter().map(|(graph,norms)|(graph.clone(),
                    gradient_diagnostics::supervised_gradient_share(norms))).collect::<BTreeMap<_,_>>();
                log(&mut out,json!({"kind":"paired_action_gradient_summary","loader_step":step,"batch_hash":hash,
                    "plan_identity":plan_identity,"physical_plans":physical_plans,"weights":weights,"verified_bundle_manifest":bundle_identity,
                    "state":resume,"rng_seed":state.rng_seed,"consumed_tokens":state.consumed_tokens,"repeat":repeat,
                    "trajectory_and_return_hashes":trajectory_hashes,
                    "comparison":"paired_same_weights_data_physical_plans_seed_and_exact_sampled_action_decisions","pair_complete":true,
                    "batch_origin":batch_origin,
                    "scope":"A1/A2 graph ablation on the current objective; not a reconstruction of earlier bank or Fact policy versions",
                    "component_gradient_norms":norm_values,"gradient_shares":shares,
                    "return_statistics":gradient_diagnostics::return_statistics(&batch_returns),
                    "return_statistics_by_mode":gradient_diagnostics::return_statistics_by_mode(
                        batch_return_modes.iter().copied().zip(batch_returns.iter())),
                    "microbatches":trajectory_reference.len(),"quality_gate":"measurement only; quality/retrain/heldout gates remain unpassed"}))?;
            }
        }
        }
    }
    assert!(matched > 0, "no requested batch hash matched the historical loader replay");
    Ok(())
}

#[test]
#[ignore = "requires a production bundle and explicit Spark-only guarded invocation"]
fn production_native_mode_validation() {
    let weights = PathBuf::from(std::env::var("DRE_DIAG_WEIGHTS").expect("DRE_DIAG_WEIGHTS"));
    let report = PathBuf::from(std::env::var("DRE_DIAG_REPORT").expect("DRE_DIAG_REPORT"));
    assert!(diagnosis_report_path_is_allowed(&report), "diagnosis reports must stay under runs/prod/diagnosis/ or runs/exp/");
    let mode: ExtractionMode = serde_json::from_value(json!(std::env::var("DRE_DIAG_MODE").expect("DRE_DIAG_MODE"))).unwrap();
    let device = gpu_device();
    let bundle = load_bundle(&weights,&device).unwrap();
    let mut state = read_resume(&weights).unwrap();
    rebind_loader_tokenizer(&mut state,&weights.join(TOKENIZER_CONFIG_FILE)).unwrap();
    let snapshot: LoaderState = serde_json::from_value(state.loader).unwrap();
    let validation = fixed_validation(&snapshot.config,&bundle.config.ontology,state.validation_per_shard).unwrap();
    let (mut examples,mut checked):(Vec<_>,Vec<_>)=validation.examples.into_iter().partition(|e|e.record.split=="validation");
    let order=|example:&ProductionExample|(example.tokenized.len()/32,example.candidate_pairs.len()/32);
    examples.sort_by_key(order);checked.sort_by_key(order);
    let identity=fixed_validation_identity(&examples,&checked).unwrap();
    assert_eq!(identity,state.validation_identity,"replay must retain production cohort and stable document ordering");
    let total_documents = examples.len();
    let start: usize = std::env::var("DRE_DIAG_START").unwrap_or("0".into()).parse().unwrap();
    let count: usize = std::env::var("DRE_DIAG_COUNT").unwrap_or_else(|_|total_documents.to_string()).parse().unwrap();
    let end = start.saturating_add(count).min(total_documents);
    assert!(start<end,"validation shard must contain native documents");
    let examples = &examples[start..end];
    let mut out = OpenOptions::new().create(true).append(true).open(&report).unwrap();
    log(&mut out,json!({"kind":"native_validation_begin","weights":weights,"next_step":state.next_step,
        "validation_identity":identity,"document_range":[start,end],"validation_documents":total_documents,
        "documents":examples.iter().enumerate().map(|(offset,e)|json!({"index":start+offset,
            "id":e.record.id,"source":e.record.source,"language":e.record.language,
            "tokens":e.tokenized.len(),"candidate_pairs":e.candidate_pairs.len()})).collect::<Vec<_>>()})).unwrap();
    // The production selection report: both modes through the deployed extractor; `mode` picks the primary one.
    let validation = crate::eval::production_validation::extraction_validation(&bundle.model,&bundle.config,examples,
        bundle.tokenizer,mode,&device).unwrap();
    log(&mut out,json!({"kind":"native_mode_validation","mode":mode,"weights":weights,"validation":validation,
        "document_range":[start,end],"validation_documents":total_documents,
        "policy":"same extraction/graph/guidance/scoring entry points as production; native validation only; no fitting"})).unwrap();
}
#[derive(Debug, Default, Serialize, Deserialize)]
struct GoldPairTraceCounts {
    gold_triples: u64,
    recovered: u64,
    false_negatives: u64,
    score_exact: [u64; 3],
    buckets: BTreeMap<String, u64>,
    legacy_buckets: BTreeMap<String, u64>,
    furthest_stages: BTreeMap<String, u64>,
}

impl GoldPairTraceCounts {
    fn add_document(&mut self, trace: &Value) -> Result<(), String> {
        let counts = Self::deserialize(&trace["counts"]).map_err(|error| format!("gold trace counts: {error}"))?;
        if counts.gold_triples != counts.recovered + counts.false_negatives
            || counts.score_exact[0] != counts.recovered
            || counts.score_exact[2] != counts.false_negatives
            || counts.buckets.get("recovered").copied().unwrap_or(0) != counts.recovered
            || counts.legacy_buckets.get("recovered").copied().unwrap_or(0) != counts.recovered
            || counts.buckets.values().sum::<u64>() != counts.gold_triples
            || counts.legacy_buckets.values().sum::<u64>() != counts.gold_triples
            || counts.furthest_stages.values().sum::<u64>() != counts.gold_triples {
            return Err("gold trace counts do not reconcile with exact source-rated triples".into());
        }
        self.gold_triples += counts.gold_triples;
        self.recovered += counts.recovered;
        self.false_negatives += counts.false_negatives;
        for (total, value) in self.score_exact.iter_mut().zip(counts.score_exact) { *total += value; }
        for (total, values) in [
            (&mut self.buckets, counts.buckets),
            (&mut self.legacy_buckets, counts.legacy_buckets),
            (&mut self.furthest_stages, counts.furthest_stages),
        ] {
            for (key, value) in values { *total.entry(key).or_default() += value; }
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct GoldPairTraceRowIdentity<'a> {
    native_row_index: usize,
    record_sha256: &'a str,
    hash_occurrence: usize,
}

fn gold_pair_trace_row_identities(hashes: &[String]) -> Vec<GoldPairTraceRowIdentity<'_>> {
    let mut occurrences = std::collections::HashMap::new();
    hashes.iter().enumerate().map(|(native_row_index, hash)| {
        let occurrence = occurrences.entry(hash.as_str()).or_insert(0);
        *occurrence += 1;
        GoldPairTraceRowIdentity { native_row_index, record_sha256: hash, hash_occurrence: *occurrence }
    }).collect()
}

fn gold_pair_trace_fingerprint(rows: &[GoldPairTraceRowIdentity<'_>], selected: &[usize],
    tokenizer_model_sha256: &str, shards: &Value) -> Value {
    json!({"native_row_identities":rows,
        "selected_row_identities":selected.iter().map(|&index| &rows[index]).collect::<Vec<_>>(),
        "tokenizer_model_sha256":tokenizer_model_sha256,"native_validation_shards":shards})
}

fn gold_pair_trace_reconcile_fingerprint(expected: &Value, actual: &Value) -> Result<(), String> {
    for key in ["native_row_identities", "selected_row_identities", "tokenizer_model_sha256", "native_validation_shards"] {
        if expected[key] != actual[key] {
            return Err(format!("checkpoint comparison changed {key}; row order, duplicate exposure and input bytes must remain identical"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldPairTraceReference {
    optimizer_steps: usize,
    gold_triples: u64,
    score_exact: [u64; 3],
}

const GOLD_PAIR_TRACE_9450_REFERENCE: GoldPairTraceReference = GoldPairTraceReference {
    optimizer_steps: 9450, gold_triples: 287, score_exact: [28, 14, 259],
};

fn gold_pair_trace_reconcile_counts(counts: &GoldPairTraceCounts, optimizer_steps: usize,
    reference: &GoldPairTraceReference) -> Result<(), String> {
    if optimizer_steps != reference.optimizer_steps {
        return Err(format!("reference step {} differs from replay step {optimizer_steps}", reference.optimizer_steps));
    }
    if reference.score_exact[0].checked_add(reference.score_exact[2]) != Some(reference.gold_triples) {
        return Err("reference gold_triples must equal TP + FN".into());
    }
    if counts.score_exact != reference.score_exact || counts.gold_triples != reference.gold_triples {
        return Err(format!("exact replay counts differ: expected {:?} with {} gold triples, observed {:?} with {}; drift is not an inference-cause attribution",
            reference.score_exact, reference.gold_triples, counts.score_exact, counts.gold_triples));
    }
    Ok(())
}

fn gold_pair_trace_metrics(counts: &GoldPairTraceCounts) -> Value {
    let [tp, fp, fn_] = counts.score_exact;
    let ratio = |n: u64, d: u64| if d == 0 { 0.0 } else { n as f64 / d as f64 };
    json!({"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn_),"f1":ratio(2*tp,2*tp+fp+fn_)})
}

fn gold_pair_trace_selection(hashes: &[String], limit: usize, explicit: Option<&str>) -> Result<Vec<usize>, String> {
    if limit == 0 { return Err("DRE_DIAG_COUNT must be positive".into()); }
    if limit == hashes.len() {
        if explicit.is_some() {
            return Err("full native-row mode (DRE_DIAG_COUNT equals native rows) cannot combine with DRE_DIAG_RECORD_HASHES".into());
        }
        return Ok((0..hashes.len()).collect());
    }
    let mut ordered: Vec<_> = hashes.iter().enumerate().collect();
    ordered.sort_unstable_by(|a, b| a.1.cmp(b.1).then(a.0.cmp(&b.0)));
    ordered.dedup_by(|a, b| a.1 == b.1);
    if let Some(raw) = explicit {
        let mut requested = std::collections::BTreeSet::new();
        for hash in raw.split(',').map(str::trim) {
            if hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)) {
                return Err("DRE_DIAG_RECORD_HASHES requires full lowercase canonical-record SHA256 hashes".into());
            }
            if !requested.insert(hash) { return Err(format!("duplicate requested record hash: {hash}")); }
        }
        if requested.len() > limit { return Err("explicit record hashes exceed DRE_DIAG_COUNT".into()); }
        for hash in &requested {
            if !hashes.iter().any(|candidate| candidate.as_str() == *hash) {
                return Err(format!("requested record hash is absent from the fixed native cohort: {hash}"));
            }
        }
        Ok(ordered.into_iter().filter(|(_, hash)| requested.contains(hash.as_str())).map(|(index, _)| index).collect())
    } else {
        if ordered.len() < limit {
            return Err(format!("requested {limit} distinct documents, but fixed cohort has only {}", ordered.len()));
        }
        Ok(ordered.into_iter().take(limit).map(|(index, _)| index).collect())
    }
}

fn gold_pair_trace_options(mut value: Value) -> Result<ProductionOptions, String> {
    let options = value.as_object_mut().ok_or("DRE_DIAG_OPTIONS must contain a ProductionOptions object")?;
    if !options.contains_key("prepared_root") {
        return Err("DRE_DIAG_OPTIONS must explicitly identify the actual prepared_root".into());
    }
    options.entry("validation_per_shard").or_insert(json!(2));
    serde_json::from_value(value).map_err(|error| format!("DRE_DIAG_OPTIONS: {error}"))
}

fn gold_pair_trace_cohort_input(weights: &Path) -> Result<(LoaderConfig, usize, Value), String> {
    use super::super::checkpoint_bundle::checksum;
    let state_path = std::env::var_os("DRE_DIAG_STATE").map(PathBuf::from);
    if let Some(options_path) = std::env::var_os("DRE_DIAG_OPTIONS").map(PathBuf::from) {
        if state_path.is_some() { return Err("select DRE_DIAG_OPTIONS or DRE_DIAG_STATE, not both".into()); }
        let value = serde_json::from_slice(&std::fs::read(&options_path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
        let options = gold_pair_trace_options(value)?;
        let metadata = json!({"kind":"production_options","path":options_path,
            "sha256":checksum(&options_path).map_err(|error|error.to_string())?,
            "validation_per_shard":options.validation_per_shard});
        return Ok((options.loader_config(), options.validation_per_shard, metadata));
    }
    let path = state_path.unwrap_or_else(|| weights.to_owned());
    let state = if path.is_dir() { read_resume(&path).map_err(|error| error.to_string())? } else {
        serde_json::from_slice::<ResumeState>(&std::fs::read(&path).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?
    };
    let file = if path.is_dir() { path.join(super::super::production_checkpoint::RESUME_FILE) } else { path };
    let metadata = json!({"kind":"production_resume_loader","path":file,
        "sha256":checksum(&file).map_err(|error|error.to_string())?,
        "next_step":state.next_step,"rng_seed":state.rng_seed,
        "recorded_validation_identity":state.validation_identity,
        "validation_identity_scope":"saved production native-plus-checked identity; not recomputed by this native-only diagnostic",
        "validation_per_shard":state.validation_per_shard});
    let snapshot: LoaderState = serde_json::from_value(state.loader).map_err(|error| error.to_string())?;
    Ok((snapshot.config, state.validation_per_shard, metadata))
}

fn gold_pair_trace_digest(value: &Value) -> Result<String, String> {
    Ok(dre_text::source::sha256_hex(&dre_text::source::sha256(
        &serde_json::to_vec(value).map_err(|error| error.to_string())?)))
}

fn gold_pair_trace_shards(loader: &LoaderConfig) -> Result<Value, String> {
    use super::super::checkpoint_bundle::checksum;
    let mut shards = Vec::new();
    for (path, source, language) in super::super::production_data::prepared_paths(&loader.prepared_root, "validation")? {
        let path = std::fs::canonicalize(path).map_err(|error| error.to_string())?;
        shards.push(json!({"path":path,"source":source,"language":language,"split":"validation",
            "bytes":std::fs::metadata(&path).map_err(|error| error.to_string())?.len(),
            "sha256":checksum(&path).map_err(|error| error.to_string())?}));
    }
    Ok(json!(shards))
}

#[derive(Debug, Serialize)]
struct GoldMentionRepresentation {
    token_span: [usize; 2],
    byte_offsets: [usize; 2],
    token_width: usize,
    within_saved_max_width: bool,
    enumerated_interval_legal: bool,
    enumerated_interval_index: Option<usize>,
    raw_round_trip_exact: bool,
}

#[derive(Debug, Serialize)]
struct GoldMentionAliasRepresentability {
    alias_index: usize,
    span: [usize; 2],
    source_utf8_legal: bool,
    exact_pointer_representable: bool,
    minimum_token_width: Option<usize>,
    within_saved_max_width: bool,
    w_representable: bool,
    status: &'static str,
    representations: Vec<GoldMentionRepresentation>,
}

fn gold_mention_alias_representability(context: &dre_relations::pointer::SourcePointerContext,
    intervals: &[dre_relations::mention_head::MentionSpan], max_width: usize, text: &str,
    alias_index: usize, start: usize, end: usize) -> GoldMentionAliasRepresentability {
    use dre_relations::mention_head::MentionSpan;
    let representations: Vec<_> = context.span_endpoints(0, 0, start, end).into_iter().map(|[first,last]| {
        let span = MentionSpan { row: 0, document: 0, token_start: first.token, token_end: last.token + 1 };
        let index = intervals.binary_search(&span).ok();
        GoldMentionRepresentation { token_span: [span.token_start,span.token_end],
            byte_offsets: [first.byte_offset,last.byte_offset], token_width: span.token_end - span.token_start,
            within_saved_max_width: span.token_end - span.token_start <= max_width,
            enumerated_interval_legal: index.is_some(), enumerated_interval_index: index,
            raw_round_trip_exact: context.raw_offset(0,first) == Some(start) && context.raw_offset(0,last) == Some(end) }
    }).collect();
    let minimum_token_width = representations.iter().map(|representation| representation.token_width).min();
    let within_saved_max_width = minimum_token_width.is_some_and(|width| width <= max_width);
    let w_representable = representations.iter().any(|representation| representation.enumerated_interval_legal);
    let status = if w_representable { "representable_in_saved_W_enumeration" }
        else if within_saved_max_width { "within_saved_W_but_not_enumerated" }
        else if minimum_token_width.is_some() { "all_exact_representations_exceed_saved_W" }
        else { "no_exact_pointer_representation" };
    GoldMentionAliasRepresentability { alias_index, span: [start,end],
        source_utf8_legal: start < end && text.get(start..end).is_some(),
        exact_pointer_representable: !representations.is_empty(), minimum_token_width, within_saved_max_width,
        w_representable, status, representations }
}

#[derive(Debug, Default, Serialize)]
struct GoldMentionRepresentabilityCounts {
    entities: u64,
    aliases: u64,
    entity_statuses: BTreeMap<&'static str,u64>,
    alias_statuses: BTreeMap<&'static str,u64>,
    alias_minimum_token_width_histogram: BTreeMap<usize,u64>,
}

impl GoldMentionRepresentabilityCounts {
    fn add_entity(&mut self, status: &'static str, aliases: &[GoldMentionAliasRepresentability]) {
        self.entities += 1;
        self.aliases += aliases.len() as u64;
        *self.entity_statuses.entry(status).or_default() += 1;
        for alias in aliases {
            *self.alias_statuses.entry(alias.status).or_default() += 1;
            if let Some(width) = alias.minimum_token_width {
                *self.alias_minimum_token_width_histogram.entry(width).or_default() += 1;
            }
        }
    }
}

#[test]
#[ignore = "read-only CPU exact-offset geometry; requires an explicit pinned production config/tokenizer and actual loader input"]
fn production_gold_mention_representability() -> Result<(), String> {
    use super::super::checkpoint_bundle::{BUNDLE_FORMAT, BundleManifest, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE,
        checksum, load_bundle_tokenizer};
    use super::super::production_data::fixed_native_validation;
    use super::super::production_recovery::document_identity;
    use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
    use dre_relations::mention_head::enumerate_mention_spans;
    let weights = PathBuf::from(std::env::var_os("DRE_DIAG_WEIGHTS").ok_or("DRE_DIAG_WEIGHTS must select a pinned bundle")?);
    let weights = std::fs::canonicalize(weights).map_err(|error| error.to_string())?;
    let report = PathBuf::from(std::env::var_os("DRE_DIAG_REPORT").ok_or("DRE_DIAG_REPORT is required")?);
    if !diagnosis_report_path_is_allowed(&report) || !report.starts_with("runs/exp") {
        return Err("mention representability reports must be new relative files under ignored runs/exp/".into());
    }
    if std::env::var_os("DRE_DIAG_RECORD_HASHES").is_some() {
        return Err("mention representability always retains all 54 native rows; unset DRE_DIAG_RECORD_HASHES".into());
    }
    std::fs::create_dir_all(report.parent().ok_or("report has no parent")?).map_err(|error| error.to_string())?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(&report).map_err(|error| error.to_string())?;
    let started = Instant::now();
    log(&mut out,json!({"kind":"gold_mention_representability_begin","report_schema_version":1,"weights":weights,
        "policy":"CPU-only exact raw-byte/token geometry; no model initialization, forward, decoding, probabilities, optimizer or training-state writes",
        "geometry_features":"zero [1,T,1] CPU source features and zero NONE embedding only satisfy SourcePointerContext's geometry constructor",
        "model_weights_opened":false,"optimizer_opened":false}))?;
    let result = (|| {
        let manifest_file = weights.join(MANIFEST_FILE);
        let manifest: BundleManifest = serde_json::from_slice(&std::fs::read(&manifest_file).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
        if manifest.format != BUNDLE_FORMAT || manifest.phase != 2 {
            return Err("mention representability requires a native phase-2 bundle manifest".into());
        }
        let mut verified_files = BTreeMap::new();
        for file in [CONFIG_FILE,TOKENIZER_CONFIG_FILE] {
            let expected = &manifest.files.iter().find(|entry| entry.file == file)
                .ok_or_else(|| format!("manifest lacks {file} checksum"))?.sha256;
            let actual = checksum(&weights.join(file)).map_err(|error| error.to_string())?;
            if &actual != expected { return Err(format!("{file} SHA256 differs from its pinned manifest")); }
            verified_files.insert(file.to_owned(),actual);
        }
        let config_text = std::fs::read_to_string(weights.join(CONFIG_FILE)).map_err(|error| error.to_string())?;
        let config = RelationExtractorConfig::from_bundle_json(&config_text)?;
        config.validate().map_err(|error| error.to_string())?;
        let head = config.mention_head.as_ref().ok_or("saved bundle has no mention head configuration")?;
        let (tokenizer_files,tokenizer) = load_bundle_tokenizer(&weights,&config,&manifest).map_err(|error| error.to_string())?;
        let tokenizer_sha256 = tokenizer.model_sha256_hex();
        let expected_tokenizer = &manifest.files.iter().find(|entry| entry.file == tokenizer_files.config.model_file)
            .ok_or("manifest lacks tokenizer model checksum")?.sha256;
        if &tokenizer_sha256 != expected_tokenizer { return Err("tokenizer model SHA256 differs from its pinned manifest".into()); }
        verified_files.insert(tokenizer_files.config.model_file.clone(),tokenizer_sha256);
        let model_sha256 = &manifest.files.iter().find(|entry| entry.file == WEIGHTS_FILE)
            .ok_or("manifest lacks model identity")?.sha256;
        if std::env::var("DRE_DIAG_WEIGHTS_SHA256").ok().is_some_and(|pin| pin.as_str() != model_sha256.as_str()) {
            return Err("manifest-declared model identity differs from DRE_DIAG_WEIGHTS_SHA256".into());
        }
        let checkpoint = json!({"weights":weights,"optimizer_steps":manifest.optimizer_steps,
            "manifest_sha256":checksum(&manifest_file).map_err(|error| error.to_string())?,
            "model_sha256":model_sha256,"model_sha256_scope":"manifest-declared; model file deliberately not opened",
            "verified_config_tokenizer_sha256s":verified_files,"posterior_policy_sha256":crate::eval::calibration::posterior_policy_sha256(&config)});
        drop(tokenizer);
        drop(tokenizer_files);
        let (mut loader,per_shard,source) = gold_pair_trace_cohort_input(&weights)?;
        loader.tokenizer_config = weights.join(TOKENIZER_CONFIG_FILE);
        if loader.max_tokens != config.encoder.max_tokens || per_shard == 0 {
            return Err("actual validation loader token limit/per-shard count differs from supported native cohort".into());
        }
        let shards = gold_pair_trace_shards(&loader)?;
        let validation = fixed_native_validation(&loader,&config.ontology,per_shard)?;
        let examples = validation.examples;
        if examples.len() != 54 || examples.iter().any(|example| example.record.split != "validation") {
            return Err(format!("expected unchanged native-54 validation rows, found {}; skipped {:?}",examples.len(),validation.skipped));
        }
        let hashes: Vec<_> = examples.iter().map(document_identity).collect();
        let rows = gold_pair_trace_row_identities(&hashes);
        let selected: Vec<_> = (0..examples.len()).collect();
        let fingerprint = gold_pair_trace_fingerprint(&rows,&selected,&config.text.tokenizer_model_sha256,&shards);
        log(&mut out,json!({"kind":"gold_mention_representability_inputs","checkpoint":checkpoint,
            "cohort_source":source,"actual_loader_config":loader,"native_validation_shards":shards,
            "cohort_fingerprint":fingerprint,"fingerprint_sha256":gold_pair_trace_digest(&fingerprint)?,
            "native_documents":examples.len(),"unique_native_record_hashes":hashes.iter().collect::<HashSet<_>>().len(),
            "native_row_index_base":0,"hash_occurrence_base":1,"skipped":validation.skipped,
            "source_limits":{"encoder_max_tokens":config.encoder.max_tokens,"loader_max_tokens":loader.max_tokens,
                "train_max_document_tokens":config.train.max_document_tokens,"layout":"one complete untruncated source document; no sliding windows",
                "normalization":config.text.normalize,"alignment_code_version":config.text.alignment_code_version},
            "saved_mention_head":head,"saved_source_queries":config.denoiser.source_queries,
            "saved_mentions_first":config.mentions_first,"saved_refinement_steps":config.schedule().steps,
            "saved_chunks":{"span_chunk":head.span_chunk,"train_slot_chunk":config.train.slot_chunk,"denoiser_slot_chunk":config.denoiser.slot_chunk},
            "interpretation":"exact pointer representations are tested against the existing enumerate_mention_spans(saved W); radius is attention context, not a span-width eligibility limit",
            "unobserved":["mention existence logits","conditional byte probabilities/ranks","byte-alternatives truncation outcome","score-threshold outcome","top-K ranking outcome"]}))?;
        let device = Device::ndarray();
        let mut all = GoldMentionRepresentabilityCounts::default();
        let mut positive_gold_relevant = GoldMentionRepresentabilityCounts::default();
        let mut gold_triples = 0usize;
        for (example,row) in examples.iter().zip(&rows) {
            let document_started = Instant::now();
            let identity = json!({"native_row_index":row.native_row_index,"record_sha256":row.record_sha256,
                "hash_occurrence":row.hash_occurrence,"id":example.record.id,"source":example.record.source,
                "language":example.record.language,"split":example.record.split,"tokens":example.tokenized.len(),
                "source_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(example.record.text.as_bytes()))});
            log(&mut out,json!({"kind":"gold_mention_representability_document_begin","identity":identity}))?;
            let tokens = example.tokenized.len();
            let layout = DocumentLayout::one_document_per_row(&[tokens],tokens);
            let plan = SlotPlan::queries(&layout,&[vec![1]]).map_err(|error| error.to_string())?;
            let offsets: Vec<_> = example.tokenized.tokens().iter().map(|token| (token.raw.start(),token.raw.end())).collect();
            let documents = [SourcePointerDocument { row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets }];
            let context = SourcePointerContext::new(&plan,Tensor::zeros([1,tokens,1],&device),&documents,Tensor::zeros([1],&device))?;
            let intervals = enumerate_mention_spans(&layout,head.max_width);
            let gold: std::collections::BTreeSet<_> = example.gold.iter().filter(|gold| gold.label != config.no_relation_label())
                .map(|gold| (gold.subject,gold.object,gold.label)).collect();
            gold_triples += gold.len();
            let relevant: HashSet<_> = gold.iter().flat_map(|&(subject,object,_)| [subject,object]).collect();
            let mut entities = Vec::with_capacity(example.record.entities.len());
            for (entity_index,entity) in example.record.entities.iter().enumerate() {
                let aliases: Vec<_> = entity.mentions.iter().enumerate().map(|(alias_index,alias)|
                    gold_mention_alias_representability(&context,&intervals,head.max_width,&example.record.text,alias_index,alias.start,alias.end)).collect();
                let status = if aliases.iter().any(|alias| alias.w_representable) { "representable_in_saved_W_enumeration" }
                    else if aliases.iter().any(|alias| alias.within_saved_max_width) { "within_saved_W_but_not_enumerated" }
                    else if aliases.iter().any(|alias| alias.exact_pointer_representable) { "all_exact_representations_exceed_saved_W" }
                    else { "no_exact_pointer_representation" };
                all.add_entity(status,&aliases);
                if relevant.contains(&entity_index) { positive_gold_relevant.add_entity(status,&aliases); }
                entities.push(json!({"entity_index":entity_index,"native_entity_id":entity.id,
                    "positive_gold_relevant":relevant.contains(&entity_index),"status":status,"aliases":aliases}));
            }
            log(&mut out,json!({"kind":"gold_mention_representability_document","checkpoint":checkpoint,"identity":identity,
                "tokens":tokens,"exact_token_offsets":offsets,"source_pointer_byte_classes":context.byte_classes,
                "geometry_hidden_width":1,"geometry_query_slots":1,"saved_max_width":head.max_width,
                "enumerated_intervals":intervals.len(),"saved_decode_topk_capacity":32.max((head.rho*tokens as f64).ceil() as usize),
                "positive_gold_triples":gold.iter().map(|&(subject,object,label)| json!({"subject":subject,"object":object,
                    "label_id":label,"label":config.ontology.labels[label]})).collect::<Vec<_>>(),
                "entities":entities,"document_seconds":document_started.elapsed().as_secs_f64()}))?;
        }
        log(&mut out,json!({"kind":"gold_mention_representability_complete","checkpoint":checkpoint,"native_documents":examples.len(),
            "gold_triples":gold_triples,"counts":{"all_native_entities":all,"positive_gold_relevant_entities":positive_gold_relevant},
            "counting":"each native row counts, including duplicate; entities count once per row, aliases retain original entity mention order/multiplicity; positive relevance is endpoint membership of a deduplicated positive gold triple",
            "bounds":"no exact pointer mapping or all aliases beyond saved W excludes head availability; W-representable does not prove the model scored, ranked, thresholded or selected the alias; this is not an inference-cause attribution",
            "wall_seconds":started.elapsed().as_secs_f64()}))
    })();
    if let Err(error) = &result {
        log(&mut out,json!({"kind":"gold_mention_representability_failed","error":error,"wall_seconds":started.elapsed().as_secs_f64()}))?;
    }
    result
}

#[test]
fn gold_mention_representability_uses_exact_offsets_and_enumerated_intervals_cpu() {
    use dre_relations::pointer::{SourcePointerContext,SourcePointerDocument};
    use dre_relations::mention_head::enumerate_mention_spans;
    let device = Device::ndarray();
    let layout = DocumentLayout::one_document_per_row(&[3],3);
    let plan = SlotPlan::queries(&layout,&[vec![1]]).unwrap();
    let documents = [SourcePointerDocument {row:0,document:0,first_token:0,text:"é X",token_offsets:&[(0,2),(0,2),(2,4)]}];
    let context = SourcePointerContext::new(&plan,Tensor::zeros([1,3,1],&device),&documents,Tensor::zeros([1],&device)).unwrap();
    let intervals = enumerate_mention_spans(&layout,1);
    let short = gold_mention_alias_representability(&context,&intervals,1,"é X",0,0,2);
    assert_eq!(short.minimum_token_width,Some(1));
    assert!(short.w_representable);
    assert!(short.representations.len() > 1,"overlapping raw token covers retain every exact representation");
    assert!(short.representations.iter().all(|representation| representation.raw_round_trip_exact));
    let wide = gold_mention_alias_representability(&context,&intervals,1,"é X",1,0,4);
    assert_eq!(wide.minimum_token_width,Some(2));
    assert!(!wide.w_representable);
    assert_eq!(wide.status,"all_exact_representations_exceed_saved_W");
    let invalid_utf8 = gold_mention_alias_representability(&context,&intervals,1,"é X",2,1,2);
    assert!(!invalid_utf8.source_utf8_legal);
    assert!(!invalid_utf8.exact_pointer_representable);
    assert_eq!(invalid_utf8.minimum_token_width,None);
}

fn gold_pair_trace_checkpoint(
    role: &str, weights: &Path, expected_sha256: Option<&str>, input: &LoaderConfig,
    per_shard: usize, source: &Value, limit: usize, explicit: Option<&str>,
    cohort_reference: Option<&Value>, counts_reference: Option<&GoldPairTraceReference>, out: &mut File,
) -> Result<(Value, Value), String> {
    use super::super::checkpoint_bundle::{CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, checksum};
    use super::super::production_data::fixed_native_validation;
    use super::super::production_recovery::document_identity;
    let started = Instant::now();
    let weights = std::fs::canonicalize(weights).map_err(|error| error.to_string())?;
    log(out, json!({"kind":"gold_pair_trace_checkpoint_loading","role":role,"weights":weights}))?;
    // Plain Device + Extractor::new's model.valid() is the native validation inference context.
    let device = if std::env::var_os("DRE_DIAG_CPU").is_some() { Device::ndarray() } else { gpu_device() };
    device.seed(crate::eval::modes::COHORT_SEED);
    let bundle = load_bundle(&weights, &device).map_err(|error| error.to_string())?;
    if bundle.manifest.phase != 2 { return Err("gold-pair tracing requires a phase-2 production bundle".into()); }
    let model_sha256 = &bundle.manifest.files.iter().find(|entry| entry.file == WEIGHTS_FILE)
        .ok_or("verified bundle lacks model checksum")?.sha256;
    if expected_sha256.is_some_and(|expected| expected != model_sha256.as_str()) {
        return Err(format!("{role} model SHA256 differs from its explicit pin"));
    }
    let resume_file = weights.join(super::super::production_checkpoint::RESUME_FILE);
    let resume = if resume_file.is_file() {
        let state = read_resume(&weights).map_err(|error| error.to_string())?;
        if state.next_step != bundle.manifest.optimizer_steps {
            return Err(format!("{role} resume next_step differs from manifest optimizer_steps"));
        }
        Some(json!({"next_step":state.next_step,"sha256":checksum(&resume_file).map_err(|error|error.to_string())?,
            "validation_per_shard":state.validation_per_shard,"recorded_validation_identity":state.validation_identity}))
    } else { None };
    let checkpoint = json!({"role":role,"weights":weights,"model_sha256":model_sha256,
        "manifest_sha256":checksum(&weights.join(MANIFEST_FILE)).map_err(|error|error.to_string())?,
        "phase":bundle.manifest.phase,"optimizer_steps":bundle.manifest.optimizer_steps,"resume":resume,
        "config_sha256":checksum(&weights.join(CONFIG_FILE)).map_err(|error|error.to_string())?,
        "tokenizer_config_sha256":checksum(&weights.join(TOKENIZER_CONFIG_FILE)).map_err(|error|error.to_string())?,
        "ablation_switches":bundle.manifest.ablation_switches,
        "tokenizer_model_sha256":bundle.config.text.tokenizer_model_sha256,
        "proposal_sampling_seed":bundle.config.train.sampling_seed,
        "posterior_policy_sha256":crate::eval::calibration::posterior_policy_sha256(&bundle.config)});
    let mut loader = input.clone();
    loader.tokenizer_config = weights.join(TOKENIZER_CONFIG_FILE);
    if loader.max_tokens != bundle.config.encoder.max_tokens || per_shard == 0 {
        return Err("actual validation loader token limit/per-shard count differs from supported native cohort".into());
    }
    let shards = gold_pair_trace_shards(&loader)?;
    let validation = fixed_native_validation(&loader, &bundle.config.ontology, per_shard)?;
    let examples = validation.examples;
    if examples.len() != 54 || examples.iter().any(|example| example.record.split != "validation") {
        return Err(format!("expected the current native-54 validation cohort, found {} documents; skipped {:?}",
            examples.len(), validation.skipped));
    }
    let hashes: Vec<_> = examples.iter().map(document_identity).collect();
    let selected = gold_pair_trace_selection(&hashes, limit, explicit)?;
    let selected_hashes: Vec<_> = selected.iter().map(|&index| hashes[index].as_str()).collect();
    let rows = gold_pair_trace_row_identities(&hashes);
    let full_native_rows = limit == examples.len();
    let fingerprint = gold_pair_trace_fingerprint(&rows, &selected, &bundle.config.text.tokenizer_model_sha256, &shards);
    if let Some(previous) = cohort_reference {
        if let Err(error) = gold_pair_trace_reconcile_fingerprint(previous, &fingerprint) {
            log(out, json!({"kind":"gold_pair_trace_cohort_mismatch","checkpoint":checkpoint,
                "expected":previous,"actual":fingerprint,"replay_reconciled":false,"error":error}))?;
            return Err(error);
        }
    }
    let native_sha256 = gold_pair_trace_digest(&fingerprint["native_row_identities"])?;
    let subset_sha256 = gold_pair_trace_digest(&fingerprint["selected_row_identities"])?;
    let cohort = json!({"native_documents":examples.len(),"unique_native_record_hashes":hashes.iter().collect::<HashSet<_>>().len(),
        "validation_per_shard":per_shard,"loader_seed":loader.seed,"native_sha256":native_sha256,
        "native_row_order":"unchanged fixed_native_validation loader order; no sorting or deduplication in full mode",
        "hash_occurrence_base":1,"native_row_index_base":0,"fingerprint_sha256":gold_pair_trace_digest(&fingerprint)?,
        "native_selection_seed_source":"actual_production_loader_config",
        "subset_sha256":subset_sha256,"selected_record_sha256s":selected_hashes,
        "selected_row_identities":fingerprint["selected_row_identities"],"documents":selected.len(),
        "selection":if full_native_rows {"all_native_rows_original_order_with_duplicates"}
            else if explicit.is_some() {"explicit_full_record_hashes_sorted_canonically"}
            else {"lowest_distinct_canonical_record_sha256"},
        "split":"validation","checked_data_opened":false,"test_data_opened":false,"skipped":validation.skipped});
    log(out, json!({"kind":"gold_pair_trace_checkpoint_begin","checkpoint":checkpoint,"cohort":cohort,
        "cohort_source":source,"actual_loader_config":loader,"device_seed":crate::eval::modes::COHORT_SEED,
        "device_seed_controls_cohort":false,"native_validation_shards":shards,
        "native_record_identities":examples.iter().zip(&rows).map(|(example,row)|json!({
            "native_row_index":row.native_row_index,"record_sha256":row.record_sha256,"hash_occurrence":row.hash_occurrence,
            "id":example.record.id,"source":example.record.source,"language":example.record.language,
            "tokens":example.tokenized.len(),"candidate_pairs":example.candidate_pairs.len()})).collect::<Vec<_>>(),
        "startup_seconds":started.elapsed().as_secs_f64(),"mode":"proposed_entities",
        "execution":"one plain-device valid-mode model; one document at a time; native extraction and cached round readouts",
        "device_execution":if std::env::var_os("DRE_DIAG_CPU").is_some() {"ndarray_cpu"} else {"cuda"},
        "cuda_memory_limit_bytes":std::env::var("DRE_CUDA_MEMORY_LIMIT_BYTES").ok(),
        "cuda_memory_reserve_bytes":std::env::var("DRE_CUDA_MEMORY_RESERVE_BYTES").ok()}))?;
    let mut extractor = crate::extract::Extractor::new(bundle.config, bundle.model, bundle.tokenizer, device)
        .map_err(|error| error.to_string())?;
    extractor.capture_diagnostics = true;
    extractor.record_round_readouts = true;
    let mut total = GoldPairTraceCounts::default();
    let mut extraction_seconds = 0.0;
    let mut trace_seconds = 0.0;
    for (position, &index) in selected.iter().enumerate() {
        let example = &examples[index];
        let row = &rows[index];
        let identity = json!({"native_row_index":row.native_row_index,"hash_occurrence":row.hash_occurrence,
            "record_sha256":row.record_sha256,"id":example.record.id,"source":example.record.source,
            "language":example.record.language,"split":example.record.split,"tokens":example.tokenized.len(),
            "source_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(example.record.text.as_bytes()))});
        log(out, json!({"kind":"gold_pair_trace_document_begin","checkpoint":checkpoint,"cohort":cohort,
            "document_index":position,"identity":identity}))?;
        let document_started = Instant::now();
        let extraction = extractor.extract_mode_with_schema(&example.record.id, example.record.text.as_bytes(),
            None, ExtractionMode::ProposedEntities, None, &example.output_schema).map_err(|error| format!("{role}/{}: {error}", hashes[index]))?;
        let infer_seconds = document_started.elapsed().as_secs_f64();
        let trace_started = Instant::now();
        let trace = crate::eval::gold_pair_trace::trace_document(example, &extraction, &extractor.config)?;
        total.add_document(&trace)?;
        let cpu_seconds = trace_started.elapsed().as_secs_f64();
        extraction_seconds += infer_seconds;
        trace_seconds += cpu_seconds;
        log(out, json!({"kind":"gold_pair_trace_document","checkpoint":checkpoint,"cohort":cohort,
            "document_index":position,"identity":identity,"extraction_seconds":infer_seconds,
            "trace_seconds":cpu_seconds,"document_seconds":document_started.elapsed().as_secs_f64(),"trace":trace}))?;
    }
    let builtin_reference = GOLD_PAIR_TRACE_9450_REFERENCE;
    let reference = counts_reference.or_else(||
        (full_native_rows && bundle.manifest.optimizer_steps == 9450).then_some(&builtin_reference));
    let reconciliation = reference.map(|reference|
        gold_pair_trace_reconcile_counts(&total, bundle.manifest.optimizer_steps, reference));
    let summary = json!({"checkpoint":checkpoint,"cohort":cohort,"counts":total,"metrics":gold_pair_trace_metrics(&total),
        "metric_definitions":{"score_exact":"[TP,FP,FN], same modes::score as production validation",
            "gold_triples":"sum of deduplicated positive native (subject,object,label) triples within each row; repeated rows count again",
            "micro_aggregation":"sum per-row counts, then precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN); zero denominator gives zero",
            "source_coverage":"only released source-rated candidate pairs; unknown outputs are unscored, not false positives",
            "legacy_buckets":"recovered plus missing_span/wrong_boundary_or_no_answer/wrong_relation partition all gold triples; latter three partition FN"},
        "replay_reconciliation":{"expected":reference,"actual":{"optimizer_steps":bundle.manifest.optimizer_steps,
                "gold_triples":total.gold_triples,"score_exact":total.score_exact},
            "reference_source":if counts_reference.is_some() {"explicit_DRE_DIAG_BASELINE_REFERENCE"}
                else if reference.is_some() {"recorded_native54_step9450"} else {"not_requested"},
            "replay_reconciled":reconciliation.as_ref().map(Result::is_ok),
            "exact_match_required":reference.is_some(),"drift_cause":"not_attributed"},
        "extraction_seconds":extraction_seconds,"trace_seconds":trace_seconds,"wall_seconds":started.elapsed().as_secs_f64()});
    log(out, json!({"kind":"gold_pair_trace_checkpoint_summary","summary":summary}))?;
    if let Some(result) = reconciliation { result?; }
    Ok((fingerprint, summary))
}

#[test]
#[ignore = "read-only pinned native-54 proposed tracing; requires explicit Spark CUDA approval"]
fn production_gold_pair_trace() -> Result<(), String> {
    #[cfg(feature = "cuda")]
    if std::env::var_os("DRE_DIAG_CPU").is_none() { require_gpu_test_enabled(); }
    #[cfg(not(feature = "cuda"))]
    if std::env::var_os("DRE_DIAG_CPU").is_none() {
        return Err("select DRE_DIAG_CPU or --features cuda with DRE_TEST_GPU=1".into());
    }
    #[allow(unreachable_code)]
    {
        let weights = PathBuf::from(std::env::var_os("DRE_DIAG_WEIGHTS").ok_or("DRE_DIAG_WEIGHTS must select a pinned bundle")?);
        let report = PathBuf::from(std::env::var_os("DRE_DIAG_REPORT").ok_or("DRE_DIAG_REPORT is required")?);
        if !diagnosis_report_path_is_allowed(&report) || !report.starts_with("runs/exp") {
            return Err("gold-pair trace reports must be new relative files under ignored runs/exp/".into());
        }
        let limit: usize = std::env::var("DRE_DIAG_COUNT").unwrap_or_else(|_| "8".into())
            .parse().map_err(|_| "DRE_DIAG_COUNT must be a positive integer")?;
        if limit == 0 { return Err("DRE_DIAG_COUNT must be positive".into()); }
        let explicit = std::env::var("DRE_DIAG_RECORD_HASHES").ok();
        let baseline = std::env::var_os("DRE_DIAG_BASELINE_WEIGHTS").map(PathBuf::from);
        let expected = std::env::var("DRE_DIAG_WEIGHTS_SHA256").ok();
        let baseline_expected = std::env::var("DRE_DIAG_BASELINE_WEIGHTS_SHA256").ok();
        let baseline_reference_path = std::env::var_os("DRE_DIAG_BASELINE_REFERENCE").map(PathBuf::from);
        let (loader, per_shard, source) = gold_pair_trace_cohort_input(baseline.as_deref().unwrap_or(weights.as_path()))?;
        std::fs::create_dir_all(report.parent().ok_or("report has no parent")?).map_err(|error| error.to_string())?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(&report).map_err(|error| error.to_string())?;
        let started = Instant::now();
        log(&mut out, json!({"kind":"gold_pair_trace_begin","report_schema_version":2,"weights":weights,"baseline_weights":baseline,
            "baseline_reference_path":baseline_reference_path,"checkpoint_order":"baseline_then_current_when_supplied",
            "document_limit":limit,"requested_record_hashes":explicit,"cohort_source":source,
            "mode":"proposed_entities","policy":"diagnosis only; no optimizer/autodiff/training-state writes; no threshold replay or gold-conditioned forward"}))?;
        let result = (|| {
            let baseline_reference = if let Some(path) = baseline_reference_path.as_deref() {
                if baseline.is_none() { return Err("DRE_DIAG_BASELINE_REFERENCE requires DRE_DIAG_BASELINE_WEIGHTS".into()); }
                let reference: GoldPairTraceReference = serde_json::from_slice(
                    &std::fs::read(path).map_err(|error| error.to_string())?).map_err(|error| format!("baseline reference: {error}"))?;
                log(&mut out, json!({"kind":"gold_pair_trace_reference","path":path,"expected":reference,
                    "sha256":super::super::checkpoint_bundle::checksum(path).map_err(|error| error.to_string())?,
                    "policy":"explicit exact reference replaces recorded baseline counts; no tolerance or automatic fallback"}))?;
                Some(reference)
            } else { None };
            let mut fingerprint = None;
            let mut summaries = Vec::with_capacity(if baseline.is_some() { 2 } else { 1 });
            if let Some(baseline) = baseline.as_deref() {
                let (identity, summary) = gold_pair_trace_checkpoint("baseline", baseline, baseline_expected.as_deref(),
                    &loader, per_shard, &source, limit, explicit.as_deref(), None, baseline_reference.as_ref(), &mut out)?;
                fingerprint = Some(identity);
                summaries.push(summary);
            }
            // The completed baseline call drops its complete model and reconciles its summary
            // before this call can load or execute current weights.
            let (_, current) = gold_pair_trace_checkpoint("current", &weights, expected.as_deref(),
                &loader, per_shard, &source, limit, explicit.as_deref(), fingerprint.as_ref(), None, &mut out)?;
            summaries.push(current);
            Ok::<_, String>(summaries)
        })();
        match result {
            Ok(summaries) => log(&mut out, json!({"kind":"gold_pair_trace_complete","checkpoints":summaries,
                "wall_seconds":started.elapsed().as_secs_f64()})),
            Err(error) => {
                log(&mut out, json!({"kind":"gold_pair_trace_failed","error":error,"wall_seconds":started.elapsed().as_secs_f64()}))?;
                Err(error)
            }
        }
    }
}

#[test]
fn production_gold_pair_trace_selection_is_checkpoint_independent_cpu() {
    let hash = |value: u8| format!("{value:064x}");
    let hashes = vec![hash(9), hash(2), hash(5), hash(2), hash(1)];
    assert_eq!(gold_pair_trace_selection(&hashes, 3, None).unwrap(), vec![4, 1, 2]);
    let reordered = vec![hash(2), hash(1), hash(9), hash(5)];
    let selected = gold_pair_trace_selection(&reordered, 3, None).unwrap();
    assert_eq!(selected.iter().map(|&index| &reordered[index]).collect::<Vec<_>>(),
        vec![&hashes[4], &hashes[1], &hashes[2]]);
    let explicit = format!("{},{}", hash(9), hash(1));
    assert_eq!(gold_pair_trace_selection(&hashes, 8, Some(&explicit)).unwrap(), vec![4, 0]);
    for invalid in ["".to_owned(), "short".to_owned(), hash(7), format!("{0},{0}", hash(1))] {
        assert!(gold_pair_trace_selection(&hashes, 8, Some(&invalid)).is_err());
    }
    assert!(gold_pair_trace_selection(&hashes, 1, Some(&explicit)).is_err());
    assert!(gold_pair_trace_selection(&hashes, 0, None).is_err());
    assert!(gold_pair_trace_selection(&hashes, 6, None).is_err());
}

#[test]
fn production_gold_pair_trace_full54_preserves_duplicate_rows_and_native_order_cpu() {
    let hashes: Vec<_> = (0..54).map(|index| format!("{:064x}", if index == 37 { 5 } else { index + 1 })).collect();
    assert_eq!(hashes.iter().collect::<HashSet<_>>().len(), 53);
    let selected = gold_pair_trace_selection(&hashes, 54, None).unwrap();
    assert_eq!(selected, (0..54).collect::<Vec<_>>());
    let rows = gold_pair_trace_row_identities(&hashes);
    assert_eq!(rows[4].record_sha256, rows[37].record_sha256);
    assert_eq!((rows[4].native_row_index, rows[4].hash_occurrence), (4, 1));
    assert_eq!((rows[37].native_row_index, rows[37].hash_occurrence), (37, 2));
    assert!(rows.iter().enumerate().all(|(index, row)| row.native_row_index == index));
    assert!(gold_pair_trace_selection(&hashes, 54, Some(&hashes[0])).is_err());
    let subset = gold_pair_trace_selection(&hashes, 8, None).unwrap();
    assert_eq!(subset, (0..8).collect::<Vec<_>>(), "legacy eight-hash mode still deduplicates before its cap");
    assert!(!subset.contains(&37));
    let requested = format!("{},{}", hashes[37], hashes[53]);
    assert_eq!(gold_pair_trace_selection(&hashes, 8, Some(&requested)).unwrap(), vec![4, 53]);
}

#[test]
fn production_gold_pair_trace_fingerprint_rejects_missing_extra_changed_or_reordered_rows_cpu() {
    let hash = |value: usize| format!("{value:064x}");
    let hashes = vec![hash(9), hash(2), hash(5), hash(2), hash(1)];
    let selected = gold_pair_trace_selection(&hashes, hashes.len(), None).unwrap();
    let shards = json!([{"path":"native/validation.jsonl","sha256":"fixed-shard-bytes"}]);
    let reference = gold_pair_trace_fingerprint(&gold_pair_trace_row_identities(&hashes), &selected, "tokenizer", &shards);
    gold_pair_trace_reconcile_fingerprint(&reference, &reference).unwrap();
    let mut missing = hashes.clone(); missing.remove(1);
    let mut extra = hashes.clone(); extra.push(hash(6));
    let mut changed = hashes.clone(); changed[2] = hash(7);
    let mut reordered = hashes.clone(); reordered.swap(0, 4);
    for alternative in [missing, extra, changed, reordered] {
        let selection = gold_pair_trace_selection(&alternative, alternative.len(), None).unwrap();
        let actual = gold_pair_trace_fingerprint(&gold_pair_trace_row_identities(&alternative), &selection, "tokenizer", &shards);
        assert!(gold_pair_trace_reconcile_fingerprint(&reference, &actual).is_err());
        assert_ne!(gold_pair_trace_digest(&reference).unwrap(), gold_pair_trace_digest(&actual).unwrap());
    }
    for selection in [vec![0, 1, 2, 4], vec![4, 3, 2, 1, 0]] {
        let actual = gold_pair_trace_fingerprint(&gold_pair_trace_row_identities(&hashes), &selection, "tokenizer", &shards);
        assert!(gold_pair_trace_reconcile_fingerprint(&reference, &actual).is_err());
    }
    let mut changed_occurrence = reference.clone();
    changed_occurrence["native_row_identities"][3]["hash_occurrence"] = json!(1);
    assert!(gold_pair_trace_reconcile_fingerprint(&reference, &changed_occurrence).is_err());
    let mut changed_shards = shards.clone();
    changed_shards[0]["sha256"] = json!("different-shard-bytes");
    for (tokenizer, input_shards) in [("different-tokenizer", &shards), ("tokenizer", &changed_shards)] {
        let actual = gold_pair_trace_fingerprint(&gold_pair_trace_row_identities(&hashes), &selected, tokenizer, input_shards);
        assert!(gold_pair_trace_reconcile_fingerprint(&reference, &actual).is_err());
    }
}


#[test]
fn production_gold_pair_trace_counts_aggregate_exact_triples_cpu() {
    let document = json!({"counts":{"gold_triples":3,"recovered":1,"false_negatives":2,"score_exact":[1,0,2],
        "buckets":{"recovered":1,"retained_no_relation":1,"fact_threshold_loss":1},
        "legacy_buckets":{"recovered":1,"missing_span":0,"wrong_boundary_or_no_answer":0,"wrong_relation":2},
        "furthest_stages":{"recovered":1,"endpoint_pair_selected":2}}});
    let mut totals = GoldPairTraceCounts::default();
    totals.add_document(&document).unwrap();
    totals.add_document(&document).unwrap();
    assert_eq!(totals.gold_triples, 6);
    assert_eq!(totals.score_exact, [2,0,4]);
    assert_eq!(totals.buckets["retained_no_relation"], 2);
    assert_eq!(totals.furthest_stages["endpoint_pair_selected"], 4);
    let mut invalid = document;
    invalid["counts"]["false_negatives"] = json!(1);
    assert!(totals.add_document(&invalid).is_err());
    assert_eq!(totals.gold_triples, 6, "malformed counts must not partially update totals");
}

#[test]
fn production_gold_pair_trace_native54_reconciles_287_gold_with_duplicate_row_weight_cpu() {
    let hashes: Vec<_> = (0..54).map(|index| format!("{:064x}", if index == 1 { 0 } else { index })).collect();
    let rows = gold_pair_trace_row_identities(&hashes);
    let selected = gold_pair_trace_selection(&hashes, 54, None).unwrap();
    let mut totals = GoldPairTraceCounts::default();
    let mut deduplicated = GoldPairTraceCounts::default();
    for index in selected {
        let gold = if index < 17 { 6u64 } else { 5 };
        let tp = u64::from(index < 28);
        let fp = u64::from(index < 14);
        let missed = gold - tp;
        let document = json!({"counts":{"gold_triples":gold,"recovered":tp,"false_negatives":missed,
            "score_exact":[tp,fp,missed],"buckets":{"recovered":tp,"retained_wrong_relation":missed},
            "legacy_buckets":{"recovered":tp,"missing_span":0,"wrong_boundary_or_no_answer":0,"wrong_relation":missed},
            "furthest_stages":{"recovered":tp,"endpoint_pair_selected":missed}}});
        totals.add_document(&document).unwrap();
        if rows[index].hash_occurrence == 1 { deduplicated.add_document(&document).unwrap(); }
    }
    assert_eq!(totals.gold_triples, 287);
    assert_eq!(totals.score_exact, [28, 14, 259]);
    assert_eq!(totals.legacy_buckets["recovered"], 28);
    assert_eq!(totals.legacy_buckets["wrong_relation"], 259);
    assert_eq!(gold_pair_trace_metrics(&totals)["f1"], json!(0.1702127659574468));
    gold_pair_trace_reconcile_counts(&totals, 9450, &GOLD_PAIR_TRACE_9450_REFERENCE).unwrap();
    assert_eq!(deduplicated.gold_triples, 281);
    assert_eq!(deduplicated.score_exact, [27, 13, 254]);
    assert!(gold_pair_trace_reconcile_counts(&deduplicated, 9450, &GOLD_PAIR_TRACE_9450_REFERENCE).is_err());
    assert!(gold_pair_trace_reconcile_counts(&totals, 9786, &GOLD_PAIR_TRACE_9450_REFERENCE).is_err());
    for field in 0..3 {
        totals.score_exact[field] += 1;
        assert!(gold_pair_trace_reconcile_counts(&totals, 9450, &GOLD_PAIR_TRACE_9450_REFERENCE).is_err());
        totals.score_exact[field] -= 1;
    }
    totals.gold_triples -= 1;
    assert!(gold_pair_trace_reconcile_counts(&totals, 9450, &GOLD_PAIR_TRACE_9450_REFERENCE).is_err());
    totals.gold_triples += 1;
    totals.score_exact[1] += 1;
    let explicit_reference = GoldPairTraceReference { optimizer_steps: 9450, gold_triples: 287, score_exact: [28, 15, 259] };
    gold_pair_trace_reconcile_counts(&totals, 9450, &explicit_reference).unwrap();
    let inconsistent_reference = GoldPairTraceReference { gold_triples: 288, ..explicit_reference };
    assert!(gold_pair_trace_reconcile_counts(&totals, 9450, &inconsistent_reference).is_err());
}



#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn zero_shared_dimension_matmul_is_zero_after_nan_pool_poison_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    let poison = Tensor::<2>::full([3, 5], f32::NAN, &device);
    let _ = poison.to_data();
    drop(poison);
    device.sync().expect("poison fill completes before zero-K matmul");

    let lhs = Tensor::<2>::zeros([3, 0], &device);
    let rhs = Tensor::<2>::zeros([0, 5], &device);
    assert_eq!(
        lhs.matmul(rhs).to_data().to_vec::<f32>().unwrap(),
        vec![0.0; 15],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_gather_singleton_index_broadcast_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let stale_output = Tensor::<2>::full([2, 4], f32::NAN, &device);
    let _ = stale_output.to_data();
    drop(stale_output);
    device.sync().expect("poisoned gather output page is reusable");

    let input = Tensor::<2>::from_data(
        TensorData::new(vec![10.0, 20.0, 30.0, 100.0, 200.0, 300.0], [2, 3]),
        &device,
    );
    let index_storage = Tensor::<2, Int>::from_data(
        TensorData::new(vec![1i32, 0, 0, 0, 2, 0, 0, 0], [2, 4]),
        &device,
    );
    let indices = index_storage.slice([0..2, 0..1]);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], [2, 4]),
        &device,
    );
    let output = input.gather(1, indices) + addend;
    assert_eq!(
        output.to_data().to_vec::<f32>().unwrap(),
        vec![21.0, 22.0, 23.0, 24.0, 301.0, 302.0, 303.0, 304.0],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_select_singleton_source_broadcast_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let stale_output = Tensor::<2>::full([1, 4], f32::NAN, &device);
    let _ = stale_output.to_data();
    drop(stale_output);
    device.sync().expect("poisoned select output page is reusable");

    let source = Tensor::<2>::from_data(TensorData::new(vec![2.0, 3.0], [2, 1]), &device);
    let indices = Tensor::<1, Int>::from_data([0i32], &device);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![10.0, 20.0, 30.0, 40.0], [1, 4]),
        &device,
    );
    assert_eq!(
        (source.select(0, indices) + addend)
            .to_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![12.0, 22.0, 32.0, 42.0],
    );
}

/// Production logged singleton-column Select inputs inside wider fused blocks.
/// Host-built indices include both source boundaries; all reference arithmetic is exact FP32.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_select_logged_production_shapes_match_host_cuda() {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    require_gpu_test_enabled();
    let device = gpu_device();
    let mut rng = StdRng::seed_from_u64(0xd1ff_2026_1022);
    let mut failed_cases = Vec::new();
    for (rows, count, width) in [
        (56_550usize, 8_320usize, 4usize),
        (210_990, 8_320, 4),
        (1_740, 427, 8),
        (6_492, 6_492, 8),
        (23_270, 8_320, 8),
    ] {
        let source_values: Vec<f32> = (0..rows).map(|row| row as f32 * 0.5 + 1.0).collect();
        let mut index_values: Vec<i32> =
            (0..count).map(|_| rng.random_range(0..rows) as i32).collect();
        index_values[0] = (rows - 1) as i32;
        index_values[1] = 0;
        let addend_values: Vec<f32> = (0..width).map(|column| (column + 1) as f32 * 10.0).collect();
        let expected: Vec<f32> = index_values
            .iter()
            .flat_map(|&index| {
                let selected = source_values[index as usize];
                addend_values.iter().map(move |&addend| selected + addend)
            })
            .collect();
        let source = Tensor::<2>::from_data(TensorData::new(source_values, [rows, 1]), &device);
        let indices =
            Tensor::<1, Int>::from_data(TensorData::new(index_values, [count]), &device);
        let addend =
            Tensor::<2>::from_data(TensorData::new(addend_values, [1, width]), &device);

        println!("logged_select_begin source=[{rows},1] indices={count} broadcast_width={width}");
        let started = Instant::now();
        // Keep Select and the wider broadcast in one lazy expression, as in score_rows.
        let output = source.select(0, indices) + addend;
        assert_eq!(output.dims(), [count, width]);
        let actual = output.to_data().to_vec::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut mismatches = 0;
        let mut first_mismatch = None;
        for (offset, (&value, &reference)) in actual.iter().zip(&expected).enumerate() {
            if value != reference {
                mismatches += 1;
                first_mismatch.get_or_insert((offset, value, reference));
            }
        }
        println!(
            "logged_select_result source=[{rows},1] indices={count} broadcast_width={width} \
             elements={} mismatches={mismatches} first_mismatch={first_mismatch:?} elapsed_ms={:.3}",
            actual.len(),
            started.elapsed().as_secs_f64() * 1000.0,
        );
        if mismatches != 0 {
            failed_cases.push((rows, count, width, mismatches));
        }
    }
    assert!(failed_cases.is_empty(), "Select differs from host: {failed_cases:?}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_cat_singleton_source_broadcast_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let stale_output = Tensor::<2>::full([2, 4], f32::NAN, &device);
    let _ = stale_output.to_data();
    drop(stale_output);
    device.sync().expect("poisoned concatenation output page is reusable");

    let left = Tensor::<2>::from_data(
        TensorData::new(vec![2.0, 100.0, 200.0, 300.0], [1, 4]),
        &device,
    )
    .slice([0..1, 0..1]);
    let right = Tensor::<2>::from_data(
        TensorData::new(vec![3.0, 400.0, 500.0, 600.0], [1, 4]),
        &device,
    )
    .slice([0..1, 0..1]);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], [2, 4]),
        &device,
    );
    assert_eq!(
        (Tensor::cat(vec![left, right], 0) + addend)
            .to_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_gather_nonlast_singleton_source_broadcast_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let stale_output = Tensor::<2>::full([2, 4], f32::NAN, &device);
    let _ = stale_output.to_data();
    drop(stale_output);
    device.sync().expect("poisoned gather output page is reusable");

    let input = Tensor::<2>::from_data(
        TensorData::new(
            vec![10.0, 100.0, 200.0, 300.0, 20.0, 400.0, 500.0, 600.0, 30.0, 700.0, 800.0, 900.0],
            [3, 4],
        ),
        &device,
    )
    .slice([0..3, 0..1]);
    let indices = Tensor::<2, Int>::from_data(TensorData::new(vec![2i32, 0], [2, 1]), &device);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 4]),
        &device,
    );
    assert_eq!(
        (input.gather(0, indices) + addend)
            .to_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![31.0, 32.0, 33.0, 34.0, 15.0, 16.0, 17.0, 18.0],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_gather_expanded_zero_stride_indices_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let input = Tensor::<2>::from_data(
        TensorData::new(vec![10.0, 20.0, 30.0, 100.0, 200.0, 300.0], [2, 3]),
        &device,
    );
    let indices: Tensor<2, Int> = Tensor::<2, Int>::from_data(
        TensorData::new(vec![1i32, 2], [2, 1]),
        &device,
    )
    .expand([2, 4]);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 4]),
        &device,
    );
    assert_eq!(
        (input.gather(1, indices) + addend)
            .to_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![21.0, 22.0, 23.0, 24.0, 305.0, 306.0, 307.0, 308.0],
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn fused_select_last_dimension_singleton_broadcast_cuda() {
    require_gpu_test_enabled();
    let device = gpu_device();
    poison_cubecl_pool(&device, 16);
    let input = Tensor::<2>::from_data(
        TensorData::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2, 4]),
        &device,
    );
    let index = Tensor::<1, Int>::from_data([2i32], &device);
    let addend = Tensor::<2>::from_data(
        TensorData::new(vec![10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0], [2, 4]),
        &device,
    );
    assert_eq!(
        (input.select(1, index) + addend)
            .to_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![13.0, 23.0, 33.0, 43.0, 8.0, 9.0, 10.0, 11.0],
    );
}
