//! CPU-only refusal injection: real planning, autodiff cleanup, gradient accumulation and AdamW.
//! Each child isolates the process-wide panic hook from unrelated Rust tests.
use super::*;
use burn::nn::{Linear, LinearConfig, Initializer};
use burn::optim::{AdamWConfig, GradientsAccumulator};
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

fn weight(model:&Linear)->Vec<f32> {
    model.weight.val().to_data().try_to_vec_as::<f32>().unwrap()
}

fn loss(model:&Linear,documents:usize,device:&Device)->Tensor<1> {
    model.forward(Tensor::<2>::ones([documents,1],device)).square().sum()/8.0
}

#[test]
fn allocation_retry_child() {
    let Some(root)=std::env::var_os("DRE_ALLOCATION_RETRY_TEST_ROOT") else {return;};
    let root=PathBuf::from(root);
    let kind=std::env::var("DRE_ALLOCATION_RETRY_TEST_KIND").unwrap();
    let path=root.join(JOURNAL_FILE);
    let device=Device::ndarray().autodiff();
    let recovery=AllocationRecovery::install_for_device(path.clone(),RecoveryJournal::default(),&device);
    let examples=examples();
    let hash=batch_identity(&examples);
    let planned=vec![PlannedMicrobatch {placement:vec![(0..8).collect()],tokens:128,slots_per_row:64,oversized_document:false}];
    let mut plans=planned.clone();
    let limits=MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:1024,max_padded_slots:1024,
        length_bucket:32,max_document_tokens:4096};
    let model=LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
    let mut optimizer=AdamWConfig::new().with_weight_decay(0.05).init();
    let before=weight(&model);
    let optimizer_before=optimizer.into_bytes().unwrap();
    let live=loss(&model,8,&device);
    fs::write(root.join("latest-marker"),b"unchanged checkpoint").unwrap();
    let mut cleanups=0;
    let mut executions=Vec::new();
    let gradients=loop {
        let attempted=recovery.attempt(|| {
            let mut accumulator=GradientsAccumulator::new();
            for (micro,physical) in plans.iter().enumerate() {
                recovery.enter(&hash,7,physical,&examples);
                let count=physical.placement.iter().map(Vec::len).sum::<usize>();
                executions.push((count,micro));
                let objective=loss(&model,count,&device);
                let minimum=if matches!(kind.as_str(),"split-singleton"|"split-singleton-returned") {1}else{2};
                let fail=count>minimum&&micro+1==plans.len();
                if fail&&matches!(kind.as_str(),"forward"|"returned"|"split-singleton"|"split-singleton-returned") {
                    if matches!(kind.as_str(),"returned"|"split-singleton-returned") {return Err("out of device memory allocating 65536 bytes".into());}
                    panic!("The bytes were never written: out of device memory allocating 65536 bytes");
                }
                if kind=="other-thread" {
                    std::thread::spawn(||panic!("out of device memory allocating 65536 bytes")).join().unwrap();
                }
                if count==1&&matches!(kind.as_str(),"split-singleton"|"split-singleton-returned") {
                    if kind=="split-singleton-returned" {return Err("out of device memory allocating 65536 bytes".into());}
                    panic!("out of device memory allocating 65536 bytes");
                }
                if kind=="unknown" {panic!("ordinary input error");}
                if kind=="fatal" {panic!("out of device memory; CUDA_ERROR_ILLEGAL_ADDRESS");}
                if kind=="singleton" {
                    *recovery.context.active.lock()=Some(ActiveBatch {hash:hash.clone(),step:7,documents:1,
                        single_document:Some("irreducible-document".into())});
                    panic!("out of device memory allocating 65536 bytes");
                }
                let gradients=GradientsParams::from_grads(objective.backward(),&model);
                if fail&&kind=="backward" {panic!("backward gradient buffers: out of device memory allocating 65536 bytes");}
                accumulator.accumulate(&model,gradients);
                if fail&&kind=="accumulation" {panic!("accumulated gradient buffers: out of device memory allocating 65536 bytes");}
                recovery.leave();
            }
            Ok(accumulator.grads())
        }).unwrap();
        match attempted {
            AllocationAttempt::Complete(gradients)=>break gradients,
            AllocationAttempt::Replan(event)=>{
                assert!(recovery.context.attempt_thread.lock().is_none());
                assert_eq!(event["action"],"split_logical_batch_in_process");
                assert_eq!(event["step"],7);
                assert_eq!(weight(&model),before,"failed attempts cannot change parameters");
                assert_eq!(optimizer.into_bytes().unwrap(),optimizer_before,"failed attempts cannot change AdamW");
                recovery.release_failed_attempt(&device).unwrap();
                cleanups+=1;
                let limit=recovery.batch_limit(&hash).unwrap();
                assert_eq!(RecoveryJournal::read(Some(&path)).unwrap().batches[&hash],limit);
                plans=constrain_plans(planned.clone(),&examples,&limits,Some(&limit),None,
                    |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
                let mut documents=plans.iter().flat_map(|plan|plan.placement.iter().flatten().copied()).collect::<Vec<_>>();
                documents.sort_unstable();assert_eq!(documents,(0..8).collect::<Vec<_>>(),"replanning cannot drop or repeat a document");
            },
        }
    };
    assert_eq!(cleanups,2,"8 -> 4 -> 2, with no process restart");
    assert_eq!(executions,vec![(8,0),(4,0),(4,1),(2,0),(2,1),(2,2),(2,3)]);
    assert!(recovery.context.active.lock().is_none());
    assert_eq!(gradients.get::<2>(model.weight.id).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),vec![0.5],
        "all gradients from the two failed attempts, including the successful four-document prefix, must be discarded");
    let live_gradients=GradientsParams::from_grads(live.backward(),&model);
    assert_eq!(live_gradients.get::<2>(model.weight.id).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),vec![0.5],
        "pool cleanup must preserve a still-live backward branch");
    let reference_gradients=GradientsParams::from_grads(loss(&model,8,&device).backward(),&model);
    let mut reference_optimizer=AdamWConfig::new().with_weight_decay(0.05).init();
    let reference=reference_optimizer.step(1e-2,model.clone(),reference_gradients);
    let updated=optimizer.step(1e-2,model,gradients);
    assert_eq!(weight(&updated),weight(&reference),"only the complete retry may apply one AdamW update");
    assert_ne!(weight(&updated),before);
    assert_eq!(fs::read(root.join("latest-marker")).unwrap(),b"unchanged checkpoint");
    let journal=RecoveryJournal::read(Some(&path)).unwrap();
    assert_eq!(journal.batches[&hash].max_documents,2);
    assert!(journal.skipped_documents.is_empty());
    fs::write(root.join("retry-complete"),b"same process").unwrap();
}

#[test]
fn allocation_retry_discards_full_attempt_and_keeps_optimizer_until_success_cpu() {
    let root=std::env::temp_dir().join(format!("dre-in-process-allocation-{}",std::process::id()));
    fs::create_dir_all(&root).unwrap();
    for kind in ["forward","backward","accumulation","returned","unknown","fatal","singleton",
        "split-singleton","split-singleton-returned","other-thread"] {
        let output=root.join(kind);fs::create_dir_all(&output).unwrap();
        let child=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact","train::production_recovery::allocation_retry_tests::allocation_retry_child","--nocapture"])
            .env("DRE_ALLOCATION_RETRY_TEST_ROOT",&output).env("DRE_ALLOCATION_RETRY_TEST_KIND",kind)
            .env("BURN_DEVICE","ndarray").output().unwrap();
        let expected=match kind {"unknown"=>101,"fatal"=>UNRECORDED_EXIT,
            "singleton"|"split-singleton"|"split-singleton-returned"|"other-thread"=>RECOVERABLE_EXIT,_=>0};
        assert_eq!(child.status.code(),Some(expected),"{kind}: {}",String::from_utf8_lossy(&child.stderr));
        assert_eq!(output.join("retry-complete").exists(),expected==0);
        let journal=RecoveryJournal::read(Some(&output.join(JOURNAL_FILE))).unwrap();
        if matches!(kind,"unknown"|"fatal") {assert_eq!(journal,RecoveryJournal::default());}
        if kind=="singleton" {
            assert!(journal.batches.is_empty());assert!(journal.skipped_documents.contains_key("irreducible-document"));
        }
        if matches!(kind,"split-singleton"|"split-singleton-returned") {
            assert_eq!(journal.batches.values().next().unwrap().max_documents,1);
            assert!(journal.skipped_documents.is_empty(),"a singleton must be tried in a fresh process before exclusion");
        }
        if kind=="other-thread" {
            assert_eq!(journal.batches.values().next().unwrap().max_documents,4,
                "an allocation panic on a non-attempt thread must persist the old process-replay limit");
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn allocation_retry_rebuilds_unequal_document_plans_and_seeds_like_fresh_process_cpu() {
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
        let in_process=constrain_plans(original(),&examples,&limits,journal.batches.get(&hash),None,
            |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
        let restored:RecoveryJournal=serde_json::from_slice(&serde_json::to_vec(&journal).unwrap()).unwrap();
        let fresh=constrain_plans(original(),&examples,&limits,restored.batches.get(&hash),None,
            |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
        assert_eq!(in_process,fresh,"every retry must start from the original placement at limit {limit}");
        let seeds=|plans:&[PlannedMicrobatch]|plans.iter().enumerate().map(|(micro,plan)|
            (plan.placement.clone(),super::super::production_loop::seed(77,7,micro))).collect::<Vec<_>>();
        assert_eq!(seeds(&in_process),seeds(&fresh));
        if limit==2 {
            let history_dependent=constrain_plans(previous,&examples,&limits,restored.batches.get(&hash),None,
                |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
            assert_ne!(history_dependent,fresh,"unequal-document fixture must expose the old split-history bug");
        }
        previous=in_process;
    }
}

#[test]
fn allocation_retry_loader_snapshots_keep_new_limits_across_prefetched_batches_cpu() {
    use super::super::production_data::{Loader,LoaderConfig};
    let root=std::env::temp_dir().join(format!("dre-allocation-loader-{}",std::process::id()));
    let shard=root.join("prepared/redocred/en");fs::create_dir_all(&shard).unwrap();
    let records=examples().into_iter().map(|mut example| {
        example.record.source="redocred".into();
        serde_json::to_string(&example.record).unwrap()+"\n"
    }).collect::<String>();
    fs::write(shard.join("train.jsonl"),records).unwrap();
    let ontology=crate::OntologyConfig::new(vec!["NO_RELATION".into()],"NO_RELATION".into());
    let config=LoaderConfig {prepared_root:root.join("prepared"),checked_root:root.join("checked"),
        tokenizer_config:crate::fixture_tokenizer_config(),max_tokens:4096,documents_per_batch:2,tokens_per_batch:0,
        workers:1,seed:77,warm_start_tokens:0,phase1_consolidation_tokens:1000,phase2_consolidation_tokens:1000,
        train_indefinitely:false,allocation_recovery:None};
    let mut loader=Loader::new(config.clone(),&ontology).unwrap();
    assert_eq!(loader.next_batch(2).unwrap().len(),2);
    let journal=RecoveryJournal {batches:BTreeMap::from([("split-batch".into(),
        BatchRecovery {step:7,max_documents:2,reason:"in-process split".into()})]),skipped_documents:BTreeMap::new()};
    loader.merge_allocation_recovery(journal.clone()).unwrap();
    assert_eq!(loader.snapshot().allocation_recovery,journal);
    assert_eq!(loader.next_batch(2).unwrap().len(),2);
    assert_eq!(loader.snapshot().allocation_recovery,journal,"an older producer snapshot cannot lose the new limit");
    let snapshot=loader.snapshot();drop(loader);
    let restored=Loader::restore(config,&ontology,snapshot).unwrap();
    assert_eq!(restored.snapshot().allocation_recovery,journal,"a relocated checkpoint needs no external journal for known limits");
    drop(restored);fs::remove_dir_all(root).unwrap();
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
    assert_eq!(recovery.context.retry_policy,AllocationRetryPolicy::FreshProcess);
    let examples=examples();
    let hash=batch_identity(&examples);
    let original=vec![PlannedMicrobatch {placement:vec![(0..8).collect()],tokens:128,
        slots_per_row:64,oversized_document:false}];
    let limits=MicrobatchLimits {row_tokens:128,row_slots:64,max_padded_tokens:1024,max_padded_slots:1024,
        length_bucket:32,max_document_tokens:4096};
    let plans=constrain_plans(original,&examples,&limits,recovery.batch_limit(&hash).as_ref(),None,
        |_|1,super::super::production_packing::plan_query_microbatches).unwrap();
    let counts=plans.iter().map(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()).collect::<Vec<_>>();
    fs::write(root.join(format!("attempt-{}.json",std::process::id())),serde_json::to_vec(&counts).unwrap()).unwrap();
    let device=Device::ndarray().autodiff();
    assert_eq!(AllocationRetryPolicy::for_device(&device),AllocationRetryPolicy::InProcessCpu,
        "CPU retry permission comes from the actual device, not the CUDA build feature");
    let model=LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.25}).init(&device);
    struct AttemptDrop(PathBuf);
    impl Drop for AttemptDrop {
        fn drop(&mut self) {fs::write(&self.0,b"attempt dropped").unwrap();}
    }
    let _:AllocationAttempt<()>=recovery.attempt(|| {
        let _drop=AttemptDrop(root.join("attempt-unwound"));
        let mut accumulator=GradientsAccumulator::new();
        for (micro,physical) in plans.iter().enumerate() {
            recovery.enter(&hash,7,physical,&examples);
            let gradients=GradientsParams::from_grads(loss(&model,counts[micro],&device).backward(),&model);
            accumulator.accumulate(&model,gradients);
            if micro+1==plans.len() {
                if kind=="returned" {return Err("out of device memory allocating 65536 bytes".into());}
                if kind=="uninitialized" {panic!("Uninitialized GPU resource handles: the bytes were never written");}
                if kind=="illegal" {panic!("out of device memory; CUDA_ERROR_ILLEGAL_ADDRESS");}
                panic!("backward/accumulated gradient buffers: out of device memory allocating 65536 bytes");
            }
            recovery.leave();
        }
        Ok(())
    }).unwrap();
    fs::write(root.join("optimizer-or-save-after-fault"),b"must never run").unwrap();
    panic!("fresh-process recovery returned to its caller");
}

#[test]
fn fresh_process_policy_persists_progressive_plans_without_reusing_accumulators_cpu() {
    let root=std::env::temp_dir().join(format!("dre-fresh-allocation-{}",std::process::id()));
    fs::create_dir(&root).unwrap();
    for kind in ["panic","returned","uninitialized","illegal"] {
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
            let expected_exit=if kind=="uninitialized" {101}else if fatal {UNRECORDED_EXIT}else {RECOVERABLE_EXIT};
            assert_eq!(child.status.code(),Some(expected_exit),"{kind}: {}",String::from_utf8_lossy(&child.stderr));
            assert!(!output.join("optimizer-or-save-after-fault").exists());
            assert_eq!(fs::read(output.join("latest-marker")).unwrap(),checkpoint);
            assert_eq!(output.join("attempt-unwound").exists(),matches!(kind,"returned"|"uninitialized"),
                "CUDA-policy OOM panics must exit before unwinding device tensors");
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
            assert!(saved.has_progressed_from(&previous),"exit70 must always carry durable replay progress");
            if expected_documents>1 {
                assert_eq!(saved.batches.values().next().unwrap().max_documents,expected_documents/2);
                assert!(saved.skipped_documents.is_empty(),"splitting must never exclude a document");
            } else {
                assert_eq!(saved.skipped_documents.len(),1,"only the clean fresh-process singleton refusal can exclude");
            }
            previous=saved;
        }
    }
    fs::remove_dir_all(root).unwrap();
}
