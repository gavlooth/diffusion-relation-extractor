//! Production extraction validation. Selection uses human-labeled proposed-mode triples, never test data.
//! Per-document gold likelihood preserves the standalone evaluation schema, separately from selected-output readouts.
use std::collections::BTreeMap;
use std::time::Instant;
use burn::prelude::Device;
use dre_text::SentencePieceTokenizer;
use serde_json::{Map, Value, json};
use crate::{RelationExtractor, RelationExtractorConfig};
use crate::extract::{EntityMentions, ExtractionMode, Extractor, SpanInput};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood;
use super::modes::{Counts,mode_document_map,report_mode_coverage,score};

pub const VALIDATION_DOCUMENT_WORKERS_ENV:&str="DRE_VALIDATION_DOCUMENT_WORKERS";
pub(crate) const SELECTION_SOURCES:[&str;2]=["redfm","redocred"];
pub(crate) const SELECTION_SCORE_IDENTITY:&str=crate::config::SELECTION_POLICY;
fn parse_document_workers(value:Option<&str>)->Result<usize,String>{
    let workers=match value{Some(value)=>value.parse::<usize>().map_err(|_|format!("{VALIDATION_DOCUMENT_WORKERS_ENV} must be a positive integer"))?,None=>4};
    if workers==0{return Err(format!("{VALIDATION_DOCUMENT_WORKERS_ENV} must be a positive integer"));}
    Ok(workers)
}
/// Runtime execution control only; never alters checkpoint configuration or the validation cohort.
pub(crate) fn validation_document_workers()->Result<usize,String>{
    match std::env::var(VALIDATION_DOCUMENT_WORKERS_ENV){
        Ok(value)=>parse_document_workers(Some(&value)),
        Err(std::env::VarError::NotPresent)=>parse_document_workers(None),
        Err(std::env::VarError::NotUnicode(_))=>Err(format!("{VALIDATION_DOCUMENT_WORKERS_ENV} must be UTF-8")),
    }
}

fn step_readouts_for_scope<'a>(native_validation:bool,mut splits:impl Iterator<Item=&'a str>)->Result<bool,String>{
    if native_validation&&splits.any(|split|split!="validation"){
        return Err("extraction validation and per-step readouts require validation records".into());
    }
    Ok(native_validation)
}

pub fn extraction_validation(model:&RelationExtractor, config:&RelationExtractorConfig,
    count_network:&crate::train::count_network::CountNetwork,
    examples:&[ProductionExample], tokenizer:SentencePieceTokenizer,
    device:&Device) -> Result<Value,String> {
    extraction_evaluation(model,config,count_network,examples,tokenizer,ExtractionMode::ProposedEntities,device,true)
}
/// Preselected checked side reports can have non-validation provenance. They never produce
/// per-step gold curves or selection-eligible metrics, and use the same document worker control.
pub fn extraction_diagnostics(model:&RelationExtractor,config:&RelationExtractorConfig,
    count_network:&crate::train::count_network::CountNetwork,
    examples:&[ProductionExample],tokenizer:SentencePieceTokenizer,selection_mode:ExtractionMode,
    device:&Device)->Result<Value,String>{
    extraction_evaluation(model,config,count_network,examples,tokenizer,selection_mode,device,false)
}
#[allow(clippy::too_many_arguments)]
fn extraction_evaluation(model:&RelationExtractor,config:&RelationExtractorConfig,
    count_network:&crate::train::count_network::CountNetwork,
    examples:&[ProductionExample],tokenizer:SentencePieceTokenizer,selection_mode:ExtractionMode,
    device:&Device,native_validation:bool)->Result<Value,String>{
    let step_readouts=step_readouts_for_scope(native_validation,examples.iter().map(|example|example.record.split.as_str()))?;
    let started=Instant::now();
    let workers=validation_document_workers()?;
    let mut extractor=Extractor::new(config.clone(),model.clone(),tokenizer,count_network.clone(),device.clone()).map_err(|e|e.to_string())?;
    extractor.record_step_readouts=step_readouts;
    let report=evaluate_mode(&extractor,examples,selection_mode,workers,device)?;
    assemble_report(report,selection_mode,examples.len(),config.posterior_policy_sha256(),started.elapsed().as_secs_f64(),workers,native_validation)
}
fn metrics(counts:&Counts)->Value {
    let values=counts.metrics();
    json!({"precision":values[3],"recall":values[4],"f1":values[5]})
}
#[derive(Clone)]
struct ValidationDocument {
    counts:Counts,slice:String,seconds:f64,
    steps:Vec<super::modes::StepCounts>,
    selected:super::slot_diagnostics::SelectedCandidateDiagnostics,
    refinement:crate::extract::RefinementDiagnostics,
    diffusion:super::diffusion::DiffusionDocument,
    id:String,language:String,gold_likelihood:Option<DocumentGoldLikelihood>,
}
fn evaluate_mode(extractor:&Extractor,examples:&[ProductionExample],mode:ExtractionMode,workers:usize,device:&Device)->Result<Value,String> {
    let started=Instant::now();
    let provided=mode==ExtractionMode::ProvidedEntities;
    let profile=std::env::var("DRE_VALIDATION_PROFILE").is_ok_and(|value|value=="1");
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,device)?;
    let (documents,failures)=mode_document_map(dre_relations::factor_constraints::inference_cpu_pool(),examples,workers,mode,&|example| {
        if profile {eprintln!("{}",json!({"kind":"validation_document_begin","mode":mode,
            "id":example.record.id,"source":example.record.source,"language":example.record.language,
            "split":example.record.split,"tokens":example.tokenized.len(),
            "source_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(example.record.text.as_bytes())),
            "provenance":"host dispatch; lazy CUDA failures can originate before the named readback"}));}
        let entities:Vec<_>=if provided {example.record.entities.iter().map(|entity|EntityMentions {
            id:format!("e{}",entity.id),mentions:entity.mentions.iter().map(|span|SpanInput {
                start_byte:span.start,end_byte:span.end,
            }).collect(),
        }).collect()} else {Vec::new()};
        let facts=provided.then(||crate::guidance::record_facts(&example.record));
        let now=Instant::now();
        let (extraction,likelihood)=if extractor.record_step_readouts{
            let (extraction,likelihood)=extractor.extract_with_gold_likelihood(example,&relations,
                provided.then_some(entities.as_slice()),mode,facts.as_deref())?;
            (extraction,Some(likelihood))
        }else{
            (extractor.extract_mode_with_schema_and_relations(&example.record.id,example.record.text.as_bytes(),
                provided.then_some(entities.as_slice()),mode,facts.as_deref(),&example.output_schema,&relations)?,None)
        };
        let seconds=now.elapsed().as_secs_f64()-likelihood.as_ref().map_or(0.0,|value|value.seconds);
        let diffusion=if extractor.record_step_readouts{
            super::diffusion::DiffusionDocument::from_extraction(example,&extraction,&extractor.config,likelihood.as_ref())
        }else{super::diffusion::DiffusionDocument{record_sha256:example.record.sha256(),source:example.record.source.clone(),..Default::default()}};
        if profile {eprintln!("{}",json!({"kind":"validation_document_profile","mode":mode,
            "id":example.record.id,"source":example.record.source,"language":example.record.language,
            "tokens":example.tokenized.len(),"slots":extraction.slot_steps.len(),"seconds":seconds}));}
        Ok(ValidationDocument{counts:score(example,&extraction,&extractor.config,provided),
            slice:format!("{}/{}/{}",example.record.source,example.record.language,example.record.split),seconds,
            steps:diffusion.steps.iter().map(|step|(step.step,step.counts)).collect(),
            selected:super::slot_diagnostics::SelectedCandidateDiagnostics::from_extraction(example,&extraction,&extractor.config),
            refinement:extraction.refinement,diffusion,id:example.record.id.clone(),language:example.record.language.clone(),
            gold_likelihood:likelihood})
    })?;
    let evaluated=documents.len();
    let mut report=aggregate_mode(documents,extractor.config.posterior_policy_sha256(),workers,started);
    if evaluated==0&&!failures.is_empty(){report["f1"]=Value::Null;report["metrics"]=Value::Null;}
    report_mode_coverage(&mut report,evaluated,failures);
    Ok(report)
}
fn aggregate_mode(documents:Vec<ValidationDocument>,policy:String,workers:usize,started:Instant)->Value{
    let mut total=Counts::default();
    let mut slices:BTreeMap<String,Counts>=BTreeMap::new();
    let mut document_seconds=0.0;
    let mut refinement=crate::extract::RefinementDiagnostics::default();
    let step_counts=super::modes::aggregate_step_counts(documents.iter().map(|document|(document.steps.as_slice(),&document.counts)));
    let diffusion=super::diffusion::report(documents.iter().map(|document|&document.diffusion),2000,20261016);
    let document_readouts=documents.iter().map(|document|&document.diffusion).collect::<Vec<_>>();
    let document_readouts=json!(document_readouts);
    let mut selected_diagnostics=super::slot_diagnostics::SelectedCandidateDiagnostics::default();
    let mut gold_likelihood_documents=Vec::with_capacity(documents.len());
    for document in documents {
        total.add(&document.counts);slices.entry(document.slice).or_default().add(&document.counts);
        document_seconds+=document.seconds;refinement.add(&document.refinement);
        selected_diagnostics.add(&document.selected);
        let mut evidence=json!({"id":document.id,"source":document.diffusion.source,"language":document.language,
            "record_sha256":document.diffusion.record_sha256,"gold_likelihood":document.gold_likelihood});
        if evidence["gold_likelihood"].is_null(){
            evidence["gold_likelihood"]=json!({"unavailable":"per-step gold likelihood is not recorded for checked diagnostics"});
        }
        gold_likelihood_documents.push(evidence);
    }
    let slices:BTreeMap<_,_>=slices.into_iter().map(|(key,counts)| {
        let metric=metrics(&counts);
        (key,json!({"counts":[counts.tp,counts.fp,counts.fn_],"f1":metric["f1"],"metrics":metric,"details":counts}))
    }).collect();
    let seconds=started.elapsed().as_secs_f64();
    let metric=metrics(&total);
    let mut report=json!({"seconds":seconds,"f1":metric["f1"],"counts":[total.tp,total.fp,total.fn_],"metrics":metric,
        "slices":slices,"details":total,"posterior_policy_sha256":policy,
        "span_recall":(total.span_gold>0).then(||total.span_matched as f64/total.span_gold as f64),
        "relation_pair_coverage":(total.pair_gold>0).then(||total.pair_covered as f64/total.pair_gold as f64),
        "per_step":super::modes::step_curve(&step_counts),"refinement":refinement.report(),
        "diffusion":diffusion,"document_readouts":document_readouts,
        "proposed_selected_candidate_diagnostics":selected_diagnostics.report(),
        "latency":{"mode_wall_seconds":seconds,"document_seconds_sum":document_seconds,
            "document_workers":workers,
            "document_execution":if workers==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "tokens_per_wall_second":(seconds>0.0).then(||total.tokens as f64/seconds),
            "scope":"source tokens once; relation definitions encoded once per mode; cached actual-step projection plus fixed-target likelihood diagnostics, whose wall time is excluded from document seconds but included in mode wall"}});
    report["gold_likelihood_documents"]=Value::Array(gold_likelihood_documents);
    report
}
fn assemble_report(primary:Value,selection_mode:ExtractionMode,documents:usize,policy:String,seconds:f64,workers:usize,native_validation:bool)->Result<Value,String> {
    let selected=match selection_mode {ExtractionMode::ProvidedEntities=>"provided_entities",ExtractionMode::ProposedEntities=>"proposed_entities"};
    if primary["documents_skipped"].as_u64()!=Some(0){
        return Err(format!("selected {selected} evaluation is incomplete: {}",primary["failures"]));
    }
    let mut sources:BTreeMap<&str,Counts>=BTreeMap::new();
    if let Some(slices)=primary["slices"].as_object(){
        for (key,slice) in slices{
            let source=key.split('/').next().ok_or("validation slice lacks source")?;
            let counts=sources.entry(source).or_default();
            for (field,total) in [("tp",&mut counts.tp),("fp",&mut counts.fp),("fn_",&mut counts.fn_)]{
                *total+=slice["details"][field].as_u64().ok_or_else(||format!("validation slice {key} lacks numeric {field}"))?;
            }
        }
    }
    let mut selection=Counts::default();
    let by_source:BTreeMap<_,_>=sources.into_iter().map(|(source,counts)|{
        if SELECTION_SOURCES.contains(&source){selection.add(&counts);}
        let values=counts.metrics();
        (source,json!({"tp":counts.tp,"fp":counts.fp,"fn":counts.fn_,"precision":values[3],"recall":values[4],"f1":values[5]}))
    }).collect();
    let mut report=json!({"f1":primary["f1"],"counts":primary["counts"],"selection_phase":native_validation.then_some(2),"selection_mode":selection_mode,
        "selection_eligible":native_validation,"evaluation_role":if native_validation{"native_validation"}else{"checked_diagnostic"},
        "by_source":by_source,"selection_score":selection.metrics()[5],"selection_sources":SELECTION_SOURCES,
        "documents":documents,"seconds":seconds,"evaluation_streams":workers,
        "document_worker_control":VALIDATION_DOCUMENT_WORKERS_ENV,
        "document_execution":if workers==1{"inline_caller_thread"}else{"parallel_document_streams"},
        "selected_posterior_policy_sha256":policy,
        "candidate_selection_policy":crate::config::CANDIDATE_SELECTION_POLICY,
        "local_attention_radius":dre_attention::LOCAL_ATTENTION_RADIUS,"local_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
        "semantics":"soft_state_diffusion_final_circuit_gpu; sampled_complete_tuple_pool; exact_event_vs_empty_log_odds; revisable_soft_field_states; greatest_slot_duplicate_scores; final_inventory_and_document_selection; strict_exact_alias_triples; rated_pair_scoring_only; unknown_pairs_not_negatives"});
    let mut modes=Map::new();
    modes.insert(selected.into(),primary);
    report["modes"]=Value::Object(modes);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::modes::document_map;
    fn step_document(counts:Counts,steps:Vec<super::super::modes::StepCounts>)->ValidationDocument{
        ValidationDocument{counts,slice:"s/en/validation".into(),seconds:0.0,steps,selected:Default::default(),
            refinement:Default::default(),diffusion:Default::default(),id:String::new(),language:"en".into(),gold_likelihood:None}
    }

    #[test]
    fn production_aggregate_preserves_full_fixed_target_gold_evidence_cpu(){
        use crate::train::production_loop::gold_likelihood::{GoldFactorStep,GoldProjectionStep,GoldTripleLikelihood};
        let final_step=dre_relations::triplet_head::TRIPLET_STEPS;
        // Serialization fixtures only: no extraction or likelihood computation is exercised here.
        let fixed_events=json!({"owners":[3,0],"values":[7,1,2,5,6,0,0,0,0,0],"groups":[0,1],
            "known":[true,true,true,true,true,true,false,false,false,false],
            "bytes":[[[0,1,0,2],[1,1,0,2]],[]],"group_count":2,"byte_alias_count":2});
        let event_sha256=dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&fixed_events).unwrap()));
        let likelihood=DocumentGoldLikelihood{unavailable:None,seconds:0.5,training_assignment:vec![3],
            joint_nll:vec![6.0;final_step],positive_nll:vec![5.0;final_step],conditional_empty_nll:vec![1.0;final_step],
            fixed_events:Some(fixed_events),fixed_event_sha256_by_step:vec![event_sha256;final_step],
            triples:vec![GoldTripleLikelihood{triple:[4,1,7],steps:(1..=final_step).map(|step|GoldFactorStep{
                step,best_slot:step%2,joint_log_p:-4.0,factor_log_p:[-0.5,-0.5,-1.0,-1.0,-1.0],
                factor_rank:([1,final_step].contains(&step)).then_some([Some(2),Some(1),None,Some(3),Some(1)]),
                factor_support:([1,final_step].contains(&step)).then_some([8,4,4,6,6]),
                training_slot:3,training_joint_log_p:-5.0,
                training_factor_log_p:[-1.0;5],training_slot_empty_log_p:-0.25,
                rematched_slot:Some(if step==final_step{1}else{3}),rematched_joint_log_p:Some(-4.0),
                rematched_factor_log_p:Some([-0.5,-0.5,-1.0,-1.0,-1.0]),
            }).collect()}],
            sampler:Vec::new(),
            projection:vec![GoldProjectionStep{step:final_step,triple:[4,1,7],legal_representable:true,
                valid_proposal_present:false,beats_empty:false,best_positive_in_some_slot:false,
                no_non_gold_tie_in_some_best_slot:false,selected:false,best_exact_tuple_probability:None,
                best_slot_log_odds:None,loss_reason:Some("proposal_missing")}]};
        let expected=serde_json::to_value(&likelihood).unwrap();
        let mut measured=step_document(Counts{tp:1,..Default::default()},vec![(1,[0,0,1]),(final_step,[1,0,0])]);
        measured.id="serialization-gold".into();measured.language="fr".into();measured.seconds=2.0;
        measured.diffusion=super::super::diffusion::DiffusionDocument{record_sha256:"gold-record-hash".into(),source:"redfm".into(),
            steps:vec![super::super::diffusion::OutputStep{step:1,documents:1,counts:[0,0,1],
                fixed_target_gold_targets:1,fixed_target_gold_log_p_sum:-5.0,..Default::default()},
                super::super::diffusion::OutputStep{step:final_step,documents:1,counts:[1,0,0],
                    fixed_target_gold_targets:1,fixed_target_gold_log_p_sum:-5.0,..Default::default()}],..Default::default()};
        measured.gold_likelihood=Some(likelihood);
        let unavailable=DocumentGoldLikelihood{unavailable:Some("gold matching unavailable in serialization fixture".into()),
            seconds:0.125,..Default::default()};
        let expected_unavailable=serde_json::to_value(&unavailable).unwrap();
        let mut missing=step_document(Counts::default(),vec![(1,[0,0,0]),(final_step,[0,0,0])]);
        missing.id="serialization-unavailable".into();missing.seconds=0.25;
        missing.diffusion=super::super::diffusion::DiffusionDocument{record_sha256:"unavailable-record-hash".into(),
            source:"redocred".into(),steps:[1,final_step].into_iter().map(|step|super::super::diffusion::OutputStep{
                step,documents:1,gold_likelihood_unavailable_documents:1,..Default::default()}).collect(),..Default::default()};
        missing.gold_likelihood=Some(unavailable);
        let expected_readouts=json!([&measured.diffusion,&missing.diffusion]);
        let mut primary=aggregate_mode(vec![measured,missing],"policy".into(),1,Instant::now());
        report_mode_coverage(&mut primary,2,Vec::new());
        let report=assemble_report(primary,ExtractionMode::ProposedEntities,2,"policy".into(),3.0,1,true).unwrap();
        let persisted:Value=serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
        let mode=&persisted["modes"]["proposed_entities"];
        let documents=mode["gold_likelihood_documents"].as_array().unwrap();
        assert_eq!(documents.len(),2);
        for (field,value) in [("id","serialization-gold"),("source","redfm"),("language","fr"),("record_sha256","gold-record-hash")]{
            assert_eq!(documents[0][field],value);
        }
        assert_eq!(documents[0]["gold_likelihood"],expected,"all original target identities, events, hashes, slots and traces survive");
        assert_eq!(documents[1]["gold_likelihood"],expected_unavailable,"the original missing-likelihood reason survives unchanged");
        assert_eq!(documents[1]["id"],"serialization-unavailable");
        assert_eq!(documents[1]["record_sha256"],"unavailable-record-hash");
        assert_eq!(mode["document_readouts"],expected_readouts,"selected-output readouts remain a separate unchanged report");
        assert_eq!(mode["counts"],json!([1,0,0]));
        assert_eq!(mode["per_step"],super::super::modes::step_curve(&[(1,[0,0,1]),(final_step,[1,0,0])]));
        assert_eq!(mode["latency"]["document_seconds_sum"],2.25,"gold-diagnostic time is not added to extraction seconds");
    }

    #[test]
    fn production_aggregate_marks_unmeasured_diagnostic_gold_unavailable_cpu(){
        let mut diagnostic=step_document(Counts{fn_:1,..Default::default()},Vec::new());
        diagnostic.id="serialization-diagnostic".into();
        diagnostic.diffusion=super::super::diffusion::DiffusionDocument{record_sha256:"diagnostic-record-hash".into(),
            source:"checked".into(),..Default::default()};
        let mut primary=aggregate_mode(vec![diagnostic],"policy".into(),1,Instant::now());
        report_mode_coverage(&mut primary,1,Vec::new());
        let report=assemble_report(primary,ExtractionMode::ProposedEntities,1,"policy".into(),1.0,1,false).unwrap();
        let mode=&report["modes"]["proposed_entities"];
        let documents=mode["gold_likelihood_documents"].as_array().unwrap();
        assert_eq!(documents.len(),1);
        assert_eq!(documents[0],json!({"id":"serialization-diagnostic","source":"checked","language":"en",
            "record_sha256":"diagnostic-record-hash",
            "gold_likelihood":{"unavailable":"per-step gold likelihood is not recorded for checked diagnostics"}}),
            "unmeasured diagnostics contain no invented targets, events, hashes, slots or traces");
        assert_eq!(mode["per_step"],json!([]));
        assert_eq!(mode["diffusion"]["per_step"],json!([]));
        assert_eq!(report["selection_eligible"],false);
        assert_eq!(aggregate_mode(Vec::new(),"policy".into(),1,Instant::now())["gold_likelihood_documents"],json!([]));
    }
    #[test]
    fn validation_steps_preserve_sparse_actual_materialization_steps(){
        let final_step=dre_relations::triplet_head::TRIPLET_STEPS;
        let long=step_document(Counts{tp:8,fp:2,fn_:2,..Default::default()},
            vec![(2,[4,0,6]),(final_step,[8,2,2])]);
        let short=step_document(Counts{tp:3,fp:4,fn_:3,..Default::default()},
            vec![(final_step,[3,4,3])]);
        let report=aggregate_mode(vec![long.clone(),short.clone()],"policy".into(),1,Instant::now());
        assert_eq!(report["per_step"],super::super::modes::step_curve(&[(final_step,[11,6,5])]));
        assert_eq!(report["per_step"][0]["step"],final_step);
        let reversed=aggregate_mode(vec![short,long],"policy".into(),1,Instant::now());
        assert_eq!(report["per_step"],reversed["per_step"]);
        assert_eq!(report["counts"],json!([11,6,5]),"primary final scoring is not replaced by terminal readouts");
        assert_eq!(report["slices"]["s/en/validation"]["counts"],report["counts"]);
    }
    #[test]
    fn validation_steps_include_step_free_final_counts_but_keep_step_free_cohorts_empty(){
        let final_step=dre_relations::triplet_head::TRIPLET_STEPS;
        let stopped=step_document(Counts{tp:2,fp:1,fn_:5,..Default::default()},Vec::new());
        let live=step_document(Counts{tp:1,fn_:1,..Default::default()},vec![(final_step,[1,0,1])]);
        let report=aggregate_mode(vec![stopped.clone(),live.clone()],"policy".into(),1,Instant::now());
        assert_eq!(report["per_step"],super::super::modes::step_curve(&[(final_step,[3,1,6])]));
        let reversed=aggregate_mode(vec![live,stopped.clone()],"policy".into(),1,Instant::now());
        assert_eq!(report["per_step"],reversed["per_step"]);
        assert_eq!(report["counts"],json!([3,1,6]));
        assert_eq!(aggregate_mode(vec![stopped],"policy".into(),1,Instant::now())["per_step"],json!([]));
        assert_eq!(aggregate_mode(Vec::new(),"policy".into(),1,Instant::now())["per_step"],json!([]));
    }
    #[test]
    fn exp004_validation_document_worker_control_uses_serial_real_dispatch_and_reports_actual_count_cpu(){
        use std::sync::atomic::{AtomicUsize,Ordering};
        assert_eq!(parse_document_workers(None).unwrap(),4);
        let workers=parse_document_workers(Some("1")).unwrap();
        for invalid in ["0","-1","","invalid"]{assert!(parse_document_workers(Some(invalid)).is_err());}
        let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let caller=std::thread::current().id();
        let active=AtomicUsize::new(0);let peak=AtomicUsize::new(0);let rows:Vec<_>=(0..12).collect();
        let actual=document_map(&pool,&rows,workers,&|row|{
            assert_eq!(std::thread::current().id(),caller,"one document worker must stay on the creating thread");
            let count=active.fetch_add(1,Ordering::SeqCst)+1;peak.fetch_max(count,Ordering::SeqCst);
            std::thread::yield_now();active.fetch_sub(1,Ordering::SeqCst);Ok(*row)
        }).unwrap();
        assert_eq!(actual,rows);assert_eq!(peak.load(Ordering::SeqCst),1);
        let primary=json!({"f1":0.0,"counts":[0,0,1],"documents_skipped":0});
        let report=assemble_report(primary,ExtractionMode::ProposedEntities,12,"policy".into(),3.0,workers,true).unwrap();
        assert_eq!(report["evaluation_streams"],1);assert_eq!(report["seconds"],3.0);
        assert_eq!(report["document_execution"],"inline_caller_thread");
        assert_eq!(report["document_worker_control"],VALIDATION_DOCUMENT_WORKERS_ENV);
        let primary=json!({"f1":0.0,"counts":[0,0,1],"per_step":[],"documents_skipped":0});
        let diagnostics=assemble_report(primary,ExtractionMode::ProposedEntities,12,"policy".into(),4.0,workers,false).unwrap();
        assert_eq!(diagnostics["evaluation_streams"],1);
        assert_eq!(diagnostics["document_execution"],"inline_caller_thread");
        assert_eq!(diagnostics["evaluation_role"],"checked_diagnostic");
        assert_eq!(diagnostics["selection_eligible"],false);assert!(diagnostics["selection_phase"].is_null());
    }
    #[test]
    fn exp004_native_scope_rejects_nonvalidation_and_checked_scope_disables_round_curves_and_selection_cpu(){
        assert!(step_readouts_for_scope(true,["validation","test"].into_iter()).is_err());
        assert!(step_readouts_for_scope(true,["checked_diagnostic"].into_iter()).is_err());
        assert_eq!(step_readouts_for_scope(true,["validation"].into_iter()).unwrap(),true);
        assert_eq!(step_readouts_for_scope(false,["test","checked_diagnostic"].into_iter()).unwrap(),false);
        let primary=json!({"f1":0.0,"counts":[0,0,1],"per_step":[],"documents_skipped":0});
        let report=assemble_report(primary,ExtractionMode::ProposedEntities,2,"policy".into(),1.0,1,false).unwrap();
        assert_eq!(report["selection_eligible"],false);assert!(report["selection_phase"].is_null());
        assert_eq!(report["evaluation_role"],"checked_diagnostic");
        assert!(report["modes"]["proposed_entities"]["per_step"].as_array().unwrap().is_empty());
        assert_eq!(report["evaluation_streams"],1);assert_eq!(report["document_execution"],"inline_caller_thread");
    }
    #[test]
    fn selected_report_contains_only_the_executed_mode_and_rejects_incomplete_evaluations() {
        for (mode,name,other) in [
            (ExtractionMode::ProposedEntities,"proposed_entities","provided_entities"),
            (ExtractionMode::ProvidedEntities,"provided_entities","proposed_entities"),
        ] {
            let primary=json!({"f1":0.2,"counts":[2,8,8],"documents_skipped":0});
            let report=assemble_report(primary.clone(),mode,54,"policy".into(),3.0,1,false).unwrap();
            assert_eq!(report["f1"],0.2);
            assert_eq!(report["counts"],primary["counts"]);
            assert_eq!(report["documents"],54);
            assert_eq!(report["modes"][name],primary);
            assert!(report["modes"].get(other).is_none());
            assert_eq!(report["selected_posterior_policy_sha256"],"policy");
            assert_eq!(report["modes"].as_object().unwrap().len(),1);
            for native in [false,true] {
                let incomplete=json!({"documents_skipped":1,"failures":[{"id":"missing"}]});
                let error=assemble_report(incomplete,mode,54,"policy".into(),3.0,1,native).unwrap_err();
                assert!(error.contains(&format!("selected {name} evaluation is incomplete")));
                assert!(error.contains("missing"));
            }
        }
    }
    #[test]
    fn selection_score_uses_human_source_micro_counts_from_selected_mode_slices_cpu(){
        for mode in [ExtractionMode::ProposedEntities,ExtractionMode::ProvidedEntities]{
            let primary=json!({"f1":0.99,"counts":[1007,7,15],"documents_skipped":0,"slices":{
                "sredfm/zh/validation":{"details":{"tp":1000,"fp":0,"fn_":0}},
                "redfm/en/validation":{"details":{"tp":2,"fp":1,"fn_":3}},
                "redfm/zh/validation":{"details":{"tp":1,"fp":2,"fn_":4}},
                "redocred/en/validation":{"details":{"tp":4,"fp":4,"fn_":8}},
                "webred/en/validation":{"details":{"tp":0,"fp":500,"fn_":0}}
            }});
            let report=assemble_report(primary.clone(),mode,5,"policy".into(),0.0,1,true).unwrap();
            assert_eq!(report["f1"],primary["f1"]);assert_eq!(report["counts"],primary["counts"]);
            assert_eq!(report["selection_sources"],json!(["redfm","redocred"]));
            assert_eq!(report["selection_score"],14.0/36.0);
            assert_eq!(report["by_source"]["redfm"],json!({"tp":3,"fp":3,"fn":7,
                "precision":0.5,"recall":0.3,"f1":6.0/16.0}));
            assert_eq!(report["by_source"]["redocred"],json!({"tp":4,"fp":4,"fn":8,
                "precision":0.5,"recall":4.0/12.0,"f1":0.4}));
            assert_eq!(report["by_source"]["sredfm"]["tp"],1000);
            assert_eq!(report["by_source"]["webred"]["fp"],500);
        }
    }
    #[test]
    fn selection_score_handles_missing_sources_and_zero_denominator_cpu(){
        for (slices,expected) in [
            (json!({}),0.0),
            (json!({"sredfm/zh/validation":{"details":{"tp":100,"fp":0,"fn_":0}}}),0.0),
            (json!({"redfm/en/validation":{"details":{"tp":0,"fp":0,"fn_":0}},
                "redocred/en/validation":{"details":{"tp":0,"fp":0,"fn_":0}}}),0.0),
            (json!({"redfm/en/validation":{"details":{"tp":2,"fp":1,"fn_":3}}}),0.5),
            (json!({"redocred/en/validation":{"details":{"tp":1,"fp":2,"fn_":1}}}),0.4),
            (json!({"redfm/en/validation":{"details":{"tp":0,"fp":2,"fn_":1}}}),0.0),
        ]{
            let primary=json!({"f1":0.9,"counts":[100,0,0],"documents_skipped":0,"slices":slices});
            let report=assemble_report(primary,ExtractionMode::ProposedEntities,1,"policy".into(),0.0,1,true).unwrap();
            assert_eq!(report["selection_score"],expected);
            assert_eq!(report["selection_sources"],json!(["redfm","redocred"]));
        }
    }
    #[test]
    fn aggregate_metrics_score_triples_not_average_document_f1() {
        let mut counts=Counts {tp:1,..Default::default()};
        counts.add(&Counts {fn_:9,..Default::default()});
        assert_eq!(metrics(&counts)["f1"],2.0/11.0);
        assert_eq!(metrics(&Counts::default())["f1"],0.0);
    }
}
