//! CPU-only tests for the current durable-plan/fresh-process allocation recovery path.
//! Child processes isolate the production panic hook without creating a CUDA context.
use super::*;
use burn::nn::{Linear, LinearConfig, Initializer};
use burn::optim::GradientsAccumulator;
use burn::prelude::*;

fn examples()->Vec<ProductionExample> {
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let labels=BTreeMap::from([("NO_RELATION".into(),0)]);
    (0..8).map(|index| {
        let record=serde_json::from_value(serde_json::json!({"id":format!("allocation-{index}"),"text":"Alice founded Acme.",
            "entities":[],"relations":[],"language":"en","source":"klue","split":"train","licence":"fixture",
            "annotation_quality":"human","text_origin":"released_raw_text","source_id":null,"source_title":null,
            "converter_version":"allocation-retry-test"})).unwrap();
        super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap()
    }).collect()
}


fn loss(model:&Linear,documents:usize,device:&Device)->Tensor<1> {
    model.forward(Tensor::<2>::ones([documents,1],device)).square().sum()/8.0
}


#[test]
fn recovery_rebuilds_unequal_document_plans_and_seeds_from_durable_journal_cpu() {
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let labels=BTreeMap::from([("NO_RELATION".into(),0)]);
    let examples=examples().into_iter().zip([1,8,2,7,3,6,4,5]).map(|(example,repeats)| {
        let mut record=example.record;record.text="Alice founded Acme. ".repeat(repeats);
        super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap()
    }).collect::<Vec<_>>();
    let original=||vec![PlannedMicrobatch {placement:vec![(0..8).collect()],tokens:2048,
        slots_per_row:64,oversized_document:false}];
    let limits=MicrobatchLimits {row_tokens:4096,row_slots:64,max_padded_tokens:8192,max_padded_slots:8192,
        length_bucket:32,max_document_tokens:4096};
    let mut journal=RecoveryJournal::default();
    let hash=batch_identity(&examples);
    let mut previous=original();
    for limit in [8,4,2] {
        journal.batches.insert(hash.clone(),BatchRecovery {step:7,max_documents:limit,reason:"injected refusal".into()});
        let replanned=constrain_plans(original(),&examples,&limits,journal.batches.get(&hash),
            |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
        let restored:RecoveryJournal=serde_json::from_slice(&serde_json::to_vec(&journal).unwrap()).unwrap();
        let fresh=constrain_plans(original(),&examples,&limits,restored.batches.get(&hash),
            |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
        assert_eq!(replanned,fresh,"every replay must start from the original placement at limit {limit}");
        let seeds=|plans:&[PlannedMicrobatch]|plans.iter().enumerate().map(|(micro,plan)|
            (plan.placement.clone(),super::super::production_loop::seed(77,7,micro))).collect::<Vec<_>>();
        assert_eq!(seeds(&replanned),seeds(&fresh));
        if limit==2 {
            let history_dependent=constrain_plans(previous,&examples,&limits,restored.batches.get(&hash),
                |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
            assert_ne!(history_dependent,fresh,"unequal-document fixture must expose the old split-history bug");
        }
        previous=replanned;
    }
}

#[test]
fn budget_placement_and_refusal_replay_keep_documents_normalized_gradients_and_seeds_cpu() {
    let fixtures=examples();
    let examples=(0..32).map(|index|fixtures[index%fixtures.len()].clone()).collect::<Vec<_>>();
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    let limits=MicrobatchLimits {row_tokens:512,row_slots:2048,max_padded_tokens:4096,max_padded_slots:8192,
        length_bucket:32,max_document_tokens:4096};
    let original=super::super::production_packing::plan_query_microbatches(&lengths,&[256;32],&limits).unwrap();
    assert!(original.iter().any(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()>8));
    assert_eq!(constrain_plans(original.clone(),&examples,&limits,None,|_|256,
        super::super::production_packing::plan_query_microbatches).unwrap(),original);
    let device=Device::ndarray().autodiff();
    let model=LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
    let normalized_loss=|documents|model.forward(Tensor::<2>::ones([documents,1],&device)).square().sum()/32.0;
    let reference=GradientsParams::from_grads(normalized_loss(32).backward(),&model);
    let expected=reference.get::<2>(model.weight.id).unwrap().to_data().to_vec::<f32>().unwrap();
    for limit in [16,8,4,1] {
        let refusal=BatchRecovery {step:7,max_documents:limit,reason:"actual refusal fixture".into()};
        let saved=serde_json::to_vec(&refusal).unwrap();
        let restored=serde_json::from_slice(&saved).unwrap();
        let plans=constrain_plans(original.clone(),&examples,&limits,Some(&refusal),|_|256,
            super::super::production_packing::plan_query_microbatches).unwrap();
        let replay=constrain_plans(original.clone(),&examples,&limits,Some(&restored),|_|256,
            super::super::production_packing::plan_query_microbatches).unwrap();
        assert_eq!(plans,replay);
        let mut documents=plans.iter().flat_map(|plan|plan.placement.iter().flatten().copied()).collect::<Vec<_>>();
        documents.sort_unstable();assert_eq!(documents,(0..32).collect::<Vec<_>>());
        let mut accumulated=GradientsAccumulator::new();let mut loss=0.0f32;
        for (micro,physical) in plans.iter().enumerate() {
            let count=physical.placement.iter().map(Vec::len).sum::<usize>();
            assert!(count<=limit);
            assert!(physical.placement.len()*physical.tokens<=limits.max_padded_tokens);
            assert!(physical.placement.len()*physical.slots_per_row<=limits.max_padded_slots);
            assert_eq!(super::super::production_loop::seed(77,7,micro),
                super::super::production_loop::seed(77,7,replay.iter().position(|plan|plan==physical).unwrap()));
            let value=normalized_loss(count);loss+=value.clone().into_scalar::<f32>();
            accumulated.accumulate(&model,GradientsParams::from_grads(value.backward(),&model));
        }
        assert_eq!(loss,0.0625,"normalization is by all 32 logical documents, never physical split size");
        assert_eq!(accumulated.grads().get::<2>(model.weight.id).unwrap().to_data().to_vec::<f32>().unwrap(),expected);
    }
}


/// Exercises the production (fresh-process) policy with real CPU gradients, without
/// creating a CUDA context. Every child has a new accumulator and reads the durable plan.
#[test]
fn fresh_process_allocation_child() {
    let Some(root)=std::env::var_os("DRE_FRESH_ALLOCATION_TEST_ROOT") else {return;};
    let root=PathBuf::from(root);
    let kind=std::env::var("DRE_FRESH_ALLOCATION_TEST_KIND").unwrap();
    let path=root.join(JOURNAL_FILE);
    let recovery=AllocationRecovery::install(path.clone(),RecoveryJournal::read(Some(&path)).unwrap());
    let examples=examples();
    let hash=batch_identity(&examples);
    let original=vec![PlannedMicrobatch {placement:vec![(0..8).collect()],tokens:128,
        slots_per_row:64,oversized_document:false}];
    let limits=MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:1024,max_padded_slots:1024,
        length_bucket:32,max_document_tokens:4096};
    let plans=constrain_plans(original,&examples,&limits,recovery.journal().batches.get(&hash),
        |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
    let counts=plans.iter().map(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()).collect::<Vec<_>>();
    fs::write(root.join(format!("attempt-{}.json",std::process::id())),serde_json::to_vec(&counts).unwrap()).unwrap();
    let device=Device::ndarray().autodiff();
    let model=LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
    struct ExecutionDrop(PathBuf);
    impl Drop for ExecutionDrop {
        fn drop(&mut self) {fs::write(&self.0,b"attempt dropped").unwrap();}
    }
    let _drop=ExecutionDrop(root.join("attempt-unwound"));
    let mut accumulator=GradientsAccumulator::new();
    for (micro,physical) in plans.iter().enumerate() {
        recovery.enter(&hash,7,physical,&examples);
        let gradients=GradientsParams::from_grads(loss(&model,counts[micro],&device).backward(),&model);
        accumulator.accumulate(&model,gradients);
        if micro+1==plans.len() {
            if kind=="uninitialized" {panic!("Uninitialized GPU resource handles: the bytes were never written");}
            if kind=="illegal" {panic!("out of device memory; CUDA_ERROR_ILLEGAL_ADDRESS");}
            panic!("backward/accumulated gradient buffers: out of device memory allocating 65536 bytes");
        }
        recovery.leave();
    }
    fs::write(root.join("optimizer-or-save-after-fault"),b"must never run").unwrap();
    panic!("fresh-process recovery returned to its caller");
}

#[test]
fn fresh_process_policy_persists_progressive_plans_without_reusing_accumulators_cpu() {
    let root=std::env::temp_dir().join(format!("dre-fresh-allocation-{}",std::process::id()));
    fs::create_dir(&root).unwrap();
    for kind in ["panic","uninitialized","illegal"] {
        let output=root.join(kind);fs::create_dir(&output).unwrap();
        let checkpoint=b"latest trained weights and optimizer are unchanged";
        fs::write(output.join("latest-marker"),checkpoint).unwrap();
        let mut previous=RecoveryJournal::default();
        let mut processes=std::collections::BTreeSet::new();
        for expected_documents in [8,4,2,1] {
            let child=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","train::production_recovery::allocation_retry_tests::fresh_process_allocation_child","--nocapture"])
                .env("DRE_FRESH_ALLOCATION_TEST_ROOT",&output).env("DRE_FRESH_ALLOCATION_TEST_KIND",kind)
                .output().unwrap();
            let fatal=matches!(kind,"uninitialized"|"illegal");
            let expected_exit=if kind=="uninitialized" {101}else if fatal||expected_documents==1 {UNRECORDED_EXIT}else {RECOVERABLE_EXIT};
            assert_eq!(child.status.code(),Some(expected_exit),"{kind}: {}",String::from_utf8_lossy(&child.stderr));
            assert!(!output.join("optimizer-or-save-after-fault").exists());
            assert_eq!(fs::read(output.join("latest-marker")).unwrap(),checkpoint);
            assert_eq!(output.join("attempt-unwound").exists(),kind=="uninitialized",
                "production OOM panics must exit before unwinding device tensors");
            let attempts=fs::read_dir(&output).unwrap().filter_map(Result::ok).filter(|entry|
                entry.file_name().to_string_lossy().starts_with("attempt-")&&entry.path().extension().is_some_and(|ext|ext=="json"))
                .collect::<Vec<_>>();
            let new=attempts.iter().filter(|entry|!processes.contains(&entry.file_name())).collect::<Vec<_>>();
            assert_eq!(new.len(),1,"a refusal must not retry the accumulator in its own process");
            let counts:Vec<usize>=serde_json::from_reader(File::open(new[0].path()).unwrap()).unwrap();
            assert_eq!(counts,vec![expected_documents;8/expected_documents],
                "each fresh process must load and apply the smaller persisted physical plan");
            processes.insert(new[0].file_name());
            let saved=RecoveryJournal::read(Some(&output.join(JOURNAL_FILE))).unwrap();
            if fatal {
                assert_eq!(saved,previous,"execution faults must not change allocation recovery");
                break;
            }
            if expected_documents>1 {
                assert!(saved.has_progressed_from(&previous),"splittable exit70 must carry durable replay progress");
                assert_eq!(saved.batches.values().next().unwrap().max_documents,expected_documents/2);
                assert!(saved.skipped_documents.is_empty(),"splitting must never exclude a document");
            } else {
                assert!(!saved.has_progressed_from(&previous),"singleton OOM must halt cleanly without silent document exclusion");
                assert!(saved.skipped_documents.is_empty(),"singleton OOM must never exclude a document");
            }
            previous=saved;
        }
    }
    fs::remove_dir_all(root).unwrap();
}

/// Ndarray executes additions eagerly, so this injects a refusal at the production buffer
/// check instead of pretending to reproduce Cube's deferred allocator on the CPU.
#[test]
fn cumulative_gradient_allocation_child() {
    let Some(root)=std::env::var_os("DRE_CUMULATIVE_ALLOCATION_TEST_ROOT") else {return;};
    let root=PathBuf::from(root);
    let kind=std::env::var("DRE_CUMULATIVE_ALLOCATION_TEST_KIND").unwrap();
    let path=root.join(JOURNAL_FILE);
    let recovery=AllocationRecovery::install(path.clone(),RecoveryJournal::read(Some(&path)).unwrap());
    let examples=examples();
    let hash=batch_identity(&examples);
    let device=Device::ndarray().autodiff();
    let model=LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
    let weight=model.weight.id;
    let checked=Arc::new(Mutex::new(Vec::new()));
    let checked_values=Arc::clone(&checked);
    let output=root.clone();let injection=kind.clone();
    *recovery.context.buffer_check.lock()=Some(Box::new(move |buffers|match buffers {
        BufferCheck::Gradients(gradients)=>{
            let value=gradients.get::<2>(weight).unwrap().into_scalar::<f32>();
            let mut checked=checked_values.lock();checked.push(value);
            fs::write(output.join("checked-gradients.json"),serde_json::to_vec(&*checked).unwrap()).unwrap();
            if injection=="addition"&&value==0.5 {
                panic!("backward/accumulated gradient buffers: out of device memory allocating 65536 bytes");
            }
            if injection=="clip"&&checked.len()==3 {
                panic!("clipped gradient buffers: out of device memory allocating 65536 bytes");
            }
        },
        BufferCheck::Parameters=>panic!("updated optimizer parameter buffers: out of device memory allocating 65536 bytes"),
    }));
    let mut accumulated=GradientsParams::new();
    for documents in [vec![0,1,2,3],vec![4,5,6,7]] {
        let physical=PlannedMicrobatch {placement:vec![documents],tokens:128,slots_per_row:64,oversized_document:false};
        recovery.enter(&hash,7,&physical,&examples);
        let gradients=GradientsParams::from_grads(loss(&model,4,&device).backward(),&model);
        recovery.accumulate_microbatch(&model,&mut accumulated,gradients);
        assert!(recovery.context.active.lock().is_none(),"only checked cumulative gradients may leave a microbatch");
    }
    assert_eq!(accumulated.get::<2>(weight).unwrap().into_scalar::<f32>(),0.5);
    if kind=="addition" {
        // Represents the next host materialization if the cumulative buffer was not checked.
        panic!("gradient norm materialization: out of device memory allocating 65536 bytes");
    }
    assert_eq!(*checked.lock(),vec![0.25,0.5],"check cumulative gradients, not just the incoming microbatch");
    if matches!(kind.as_str(),"complete"|"clip") {
        let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:128,slots_per_row:64,oversized_document:false};
        if kind=="clip" {recovery.enter(&hash,7,&physical,&examples);}
        let gradient=accumulated.remove::<2>(weight).unwrap().mul_scalar(0.5);
        accumulated.register(weight,gradient);
        recovery.finish_gradient_clip(&model,&accumulated);
        assert_eq!(accumulated.get::<2>(weight).unwrap().into_scalar::<f32>(),0.25);
        assert_eq!(*checked.lock(),vec![0.25,0.5,0.25]);
        assert!(recovery.context.active.lock().is_none());
    }
    if kind=="optimizer" {
        // A stale document attribution must not turn optimizer pressure into an input exclusion.
        let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:128,slots_per_row:64,oversized_document:false};
        recovery.enter(&hash,7,&physical,&examples);
        recovery.finish_optimizer(&model);
        panic!("optimizer refusal returned");
    }
    fs::write(root.join("completed"),b"complete").unwrap();
}

#[test]
fn cumulative_gradient_refusal_keeps_microbatch_attribution_cpu() {
    let root=std::env::temp_dir().join(format!("dre-cumulative-allocation-{}",burn::module::ParamId::new().val()));
    fs::create_dir(&root).unwrap();
    let child=std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact","train::production_recovery::allocation_retry_tests::cumulative_gradient_allocation_child","--nocapture"])
        .env("DRE_CUMULATIVE_ALLOCATION_TEST_ROOT",&root).env("DRE_CUMULATIVE_ALLOCATION_TEST_KIND","addition")
        .output().unwrap();
    let saved=RecoveryJournal::read(Some(&root.join(JOURNAL_FILE))).unwrap();
    let checked:Vec<f32>=serde_json::from_slice(&fs::read(root.join("checked-gradients.json")).unwrap()).unwrap();
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(child.status.code(),Some(RECOVERABLE_EXIT),"checked={checked:?}: {}",String::from_utf8_lossy(&child.stderr));
    assert_eq!(checked,vec![0.25,0.5]);
    assert_eq!(saved.batches.len(),1);
    assert_eq!(saved.batches.values().next().unwrap().max_documents,2);
    assert!(saved.skipped_documents.is_empty());
}

#[test]
fn cumulative_gradient_checks_keep_values_and_optimizer_and_clip_refusals_do_not_split_documents_cpu() {
    let root=std::env::temp_dir().join(format!("dre-cumulative-values-{}",burn::module::ParamId::new().val()));
    fs::create_dir(&root).unwrap();
    for kind in ["complete","optimizer","clip"] {
        let output=root.join(kind);fs::create_dir(&output).unwrap();
        let child=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact","train::production_recovery::allocation_retry_tests::cumulative_gradient_allocation_child","--nocapture"])
            .env("DRE_CUMULATIVE_ALLOCATION_TEST_ROOT",&output).env("DRE_CUMULATIVE_ALLOCATION_TEST_KIND",kind)
            .output().unwrap();
        let expected=if kind=="complete" {0}else{UNRECORDED_EXIT};
        assert_eq!(child.status.code(),Some(expected),"{kind}: {}",String::from_utf8_lossy(&child.stderr));
        assert_eq!(output.join("completed").exists(),kind=="complete");
        assert_eq!(RecoveryJournal::read(Some(&output.join(JOURNAL_FILE))).unwrap(),RecoveryJournal::default());
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn cumulative_gradient_sum_matches_burn_for_missing_parameter_gradients_cpu() {
    let device=Device::ndarray();
    let model=LinearConfig::new(1,1).init(&device);
    let bias=model.bias.as_ref().unwrap().id;
    let mut expected=GradientsAccumulator::new();let mut actual=GradientsParams::new();
    for round in 0..3 {
        let gradients=|| {
            let mut gradients=GradientsParams::new();
            if round!=1 {gradients.register(model.weight.id,Tensor::<2>::full([1,1],(round+1) as f32,&device));}
            if round!=2 {gradients.register(bias,Tensor::<1>::full([1],(round+2) as f32,&device));}
            gradients
        };
        expected.accumulate(&model,gradients());
        model.visit(&mut GradientSum {accumulated:&mut actual,incoming:gradients()});
    }
    let expected=expected.grads();
    assert_eq!(actual.len(),expected.len());
    assert_eq!(actual.get::<2>(model.weight.id).unwrap().into_scalar::<f32>(),
        expected.get::<2>(model.weight.id).unwrap().into_scalar::<f32>());
    assert_eq!(actual.get::<1>(bias).unwrap().into_scalar::<f32>(),
        expected.get::<1>(bias).unwrap().into_scalar::<f32>());
}
