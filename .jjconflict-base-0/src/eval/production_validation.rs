//! Production extraction validation. Selection uses strict proposed-mode triples, never test data.
use std::collections::BTreeMap;
use std::time::Instant;
use burn::prelude::Device;
use dre_text::SentencePieceTokenizer;
use serde_json::{Map, Value, json};
use crate::{RelationExtractor, RelationExtractorConfig};
use crate::extract::{EntityMentions, ExtractionMode, Extractor, SpanInput};
use crate::train::production_data::ProductionExample;
use super::calibration::posterior_policy_sha256;
use super::modes::{Counts, document_map, score};

pub const VALIDATION_DOCUMENT_WORKERS_ENV:&str="DRE_VALIDATION_DOCUMENT_WORKERS";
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

fn round_readouts_for_scope<'a>(native_validation:bool,mut splits:impl Iterator<Item=&'a str>)->Result<bool,String>{
    if native_validation&&splits.any(|split|split!="validation"){
        return Err("extraction validation and per-round readouts require validation records".into());
    }
    Ok(native_validation)
}

pub fn extraction_validation(model:&RelationExtractor, config:&RelationExtractorConfig,
    examples:&[ProductionExample], tokenizer:SentencePieceTokenizer, selection_mode:ExtractionMode,
    device:&Device) -> Result<Value,String> {
    extraction_evaluation(model,config,examples,tokenizer,selection_mode,device,true)
}
/// Preselected checked side reports can have non-validation provenance. They never produce
/// per-round gold curves or selection-eligible metrics, and use the same document worker control.
pub fn extraction_diagnostics(model:&RelationExtractor,config:&RelationExtractorConfig,
    examples:&[ProductionExample],tokenizer:SentencePieceTokenizer,selection_mode:ExtractionMode,
    device:&Device)->Result<Value,String>{
    extraction_evaluation(model,config,examples,tokenizer,selection_mode,device,false)
}
fn extraction_evaluation(model:&RelationExtractor,config:&RelationExtractorConfig,
    examples:&[ProductionExample],tokenizer:SentencePieceTokenizer,selection_mode:ExtractionMode,
    device:&Device,native_validation:bool)->Result<Value,String>{
    let round_readouts=round_readouts_for_scope(native_validation,examples.iter().map(|example|example.record.split.as_str()))?;
    let started=Instant::now();
    let workers=validation_document_workers()?;
    let mut extractor=Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).map_err(|e|e.to_string())?;
    extractor.record_round_readouts=round_readouts;
    let mut modes=Map::new();
    for (name,mode) in [("provided_entities",ExtractionMode::ProvidedEntities),("proposed_entities",ExtractionMode::ProposedEntities)] {
        modes.insert(name.into(),evaluate_mode(&extractor,examples,mode,workers)?);
    }
    Ok(assemble_report(modes,selection_mode,examples.len(),posterior_policy_sha256(config),started.elapsed().as_secs_f64(),workers,native_validation))
}
fn metrics(counts:&Counts)->Value {
    let values=counts.metrics();
    json!({"precision":values[3],"recall":values[4],"f1":values[5]})
}
type ValidationDocument=(Counts,String,f64,Vec<[u64;3]>,super::slot_diagnostics::SlotDiagnostics,crate::extract::RefinementDiagnostics);
fn evaluate_mode(extractor:&Extractor,examples:&[ProductionExample],mode:ExtractionMode,workers:usize)->Result<Value,String> {
    let started=Instant::now();
    let provided=mode==ExtractionMode::ProvidedEntities;
    let profile=std::env::var("DRE_VALIDATION_PROFILE").is_ok_and(|value|value=="1");
    let documents=document_map(dre_relations::factor_constraints::inference_cpu_pool(),examples,workers,&|example| {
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
        let mut extraction=extractor.extract_mode_with_schema(&example.record.id,example.record.text.as_bytes(),
            provided.then_some(entities.as_slice()),mode,facts.as_deref(),&example.output_schema)
            .map_err(|e|format!("{mode:?}/{}/{}/{}: {e}",example.record.source,example.record.language,example.record.id))?;
        let seconds=now.elapsed().as_secs_f64();
        if profile {eprintln!("{}",json!({"kind":"validation_document_profile","mode":mode,
            "id":example.record.id,"source":example.record.source,"language":example.record.language,
            "tokens":example.tokenized.len(),"slots":extraction.slot_steps.len(),"seconds":seconds}));}
        Ok((score(example,&extraction,&extractor.config,provided),
            format!("{}/{}/{}",example.record.source,example.record.language,example.record.split),seconds,
            super::modes::round_counts(example,&extraction,&extractor.config),
            super::slot_diagnostics::SlotDiagnostics::from_extraction(example,&mut extraction,&extractor.config),extraction.refinement))
    })?;
    Ok(aggregate_mode(documents,posterior_policy_sha256(&extractor.config),workers,started))
}
fn aggregate_mode(documents:Vec<ValidationDocument>,policy:String,workers:usize,started:Instant)->Value{
    let mut total=Counts::default();
    let mut slices:BTreeMap<String,Counts>=BTreeMap::new();
    let mut document_seconds=0.0;
    let mut refinement=crate::extract::RefinementDiagnostics::default();
    let round_counts=super::modes::aggregate_round_counts(documents.iter().map(|(counts,_,_,rounds,_,_)|(rounds.as_slice(),counts)));
    let mut slot_diagnostics=super::slot_diagnostics::SlotDiagnostics::default();
    for (counts,key,seconds,_,slots,diagnostics) in documents {
        total.add(&counts);slices.entry(key).or_default().add(&counts);document_seconds+=seconds;refinement.add(&diagnostics);
        slot_diagnostics.add(&slots);
    }
    let slices:BTreeMap<_,_>=slices.into_iter().map(|(key,counts)| {
        let metric=metrics(&counts);
        (key,json!({"counts":[counts.tp,counts.fp,counts.fn_],"f1":metric["f1"],"metrics":metric,"details":counts}))
    }).collect();
    let seconds=started.elapsed().as_secs_f64();
    let metric=metrics(&total);
    json!({"seconds":seconds,"f1":metric["f1"],"counts":[total.tp,total.fp,total.fn_],"metrics":metric,
        "slices":slices,"details":total,"posterior_policy_sha256":policy,
        "span_recall":(total.span_gold>0).then(||total.span_matched as f64/total.span_gold as f64),
        "relation_pair_coverage":(total.pair_gold>0).then(||total.pair_covered as f64/total.pair_gold as f64),
        "per_round":super::modes::round_curve(&round_counts),"refinement":refinement.report(),
        "proposed_slot_diagnostics":slot_diagnostics.report(),
        "latency":{"mode_wall_seconds":seconds,"document_seconds_sum":document_seconds,
            "document_workers":workers,
            "document_execution":if workers==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "tokens_per_wall_second":(seconds>0.0).then(||total.tokens as f64/seconds),
            "scope":"source tokens once; includes per-document postprocessing of cached executed-round readouts; no extra encoder or denoiser passes"}})
}
fn assemble_report(modes:Map<String,Value>,selection_mode:ExtractionMode,documents:usize,policy:String,seconds:f64,workers:usize,native_validation:bool)->Value {
    let selected=match selection_mode {ExtractionMode::ProvidedEntities=>"provided_entities",ExtractionMode::ProposedEntities=>"proposed_entities"};
    let primary=&modes[selected];
    json!({"f1":primary["f1"],"counts":primary["counts"],"selection_phase":native_validation.then_some(2),"selection_mode":selection_mode,
        "selection_eligible":native_validation,"evaluation_role":if native_validation{"native_validation"}else{"checked_diagnostic"},
        "modes":modes,"documents":documents,"seconds":seconds,"evaluation_streams":workers,
        "document_worker_control":VALIDATION_DOCUMENT_WORKERS_ENV,
        "document_execution":if workers==1{"inline_caller_thread"}else{"parallel_document_streams"},
        "selected_posterior_policy_sha256":policy,
        "semantics":"full_source_boundary_queries_exp004; strict_exact_alias_triples; rated_pair_scoring_only; unknown_pairs_not_negatives"})
}
/// Native-validation-only temperatures use the exact deployed extraction path. No unmatched
/// endpoint, unknown pair, or absent annotation is turned into a calibration negative.
pub fn calibration_examples(model:&RelationExtractor,config:&RelationExtractorConfig,
    examples:&[ProductionExample],tokenizer:SentencePieceTokenizer,phase:u8,
    limits:&crate::train::production_packing::MicrobatchLimits,_pad:u32,device:&Device)
    ->Result<Vec<super::calibration::CalibrationExample>,String> {
    use super::calibration::{CalibrationExample,CalibrationField,dominant_script};
    if phase<2{return Err("calibration requires a trained annotation denoiser".into());}
    if examples.iter().any(|example|example.record.split!="validation"){
        return Err("calibration refuses non-validation split metadata".into());
    }
    if examples.iter().any(|example|example.tokenized.is_empty()||example.tokenized.len()>limits.max_document_tokens){
        return Err("calibration document outside encoder token limits".into());
    }
    let extractor=Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).map_err(|e|e.to_string())?;
    let documents=document_map(dre_relations::factor_constraints::inference_cpu_pool(),examples,validation_document_workers()?,&|example|{
        let entities:Vec<_>=example.record.entities.iter().map(|entity|EntityMentions{
            id:format!("e{}",entity.id),mentions:entity.mentions.iter().map(|mention|SpanInput{
                start_byte:mention.start,end_byte:mention.end,
            }).collect(),
        }).collect();
        let facts=crate::guidance::record_facts(&example.record);
        let mut gold:BTreeMap<_,std::collections::BTreeSet<_>>=BTreeMap::new();
        for target in &example.gold{gold.entry((target.subject,target.object)).or_default().insert(target.label);}
        let script=dominant_script(&example.record.text);
        let make=|field,probabilities,gold_labels|CalibrationExample{
            split:example.record.split.clone(),native_validation:true,namespace:example.record.source.clone(),
            language:example.record.language.clone(),script:script.clone(),source:example.record.source.clone(),
            field,probabilities,gold_labels,
        };
        let mut rows=Vec::new();
        for (mode,field,provided) in [
            (ExtractionMode::ProvidedEntities,CalibrationField::Relation,true),
            (ExtractionMode::ProposedEntities,CalibrationField::ProposedRelation,false),
        ]{
            let extraction=extractor.extract_mode_with_schema(&example.record.id,example.record.text.as_bytes(),
                provided.then_some(entities.as_slice()),mode,provided.then_some(facts.as_slice()),&example.output_schema).map_err(|e|e.to_string())?;
            let native=super::modes::native_entities(example,&extraction,provided);
            for slot in &extraction.slots{
                let (subjects,objects)=super::modes::native_slot_matches(example,slot,provided,&native);
                let labels=supervised_labels(&gold,&subjects,&objects);
                if labels.is_empty(){continue;}
                rows.push(make(field,slot.distribution.iter().map(|&p|f64::from(p)).collect(),labels));
            }
        }
        Ok(rows)
    })?;
    Ok(documents.into_iter().flatten().collect())
}

fn supervised_labels(gold:&BTreeMap<(usize,usize),std::collections::BTreeSet<usize>>,
    subjects:&[usize],objects:&[usize])->Vec<usize>{
    subjects.iter().flat_map(|&subject|objects.iter().filter_map(move |&object|gold.get(&(subject,object))))
        .flatten().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn round_document(counts:Counts,rounds:Vec<[u64;3]>)->ValidationDocument{
        (counts,"s/en/validation".into(),0.0,rounds,Default::default(),Default::default())
    }
    #[test]
    fn validation_rounds_carry_six_calls_through_ten_independent_of_document_order(){
        let long=round_document(Counts{tp:8,fp:2,fn_:2,..Default::default()},
            (1..=10).map(|round|[round,0,10-round]).collect());
        let short=round_document(Counts{tp:3,fp:4,fn_:3,..Default::default()},
            (1..=6).map(|round|[round,2,6-round]).collect());
        let report=aggregate_mode(vec![long.clone(),short.clone()],"policy".into(),1,Instant::now());
        let expected:Vec<_>=(1..=10).map(|round|{
            let short_round=round.min(6);
            [round+short_round,2,16-round-short_round]
        }).collect();
        assert_eq!(report["per_round"],super::super::modes::round_curve(&expected));
        let reversed=aggregate_mode(vec![short,long],"policy".into(),1,Instant::now());
        assert_eq!(report["per_round"],reversed["per_round"]);
        assert_eq!(report["counts"],json!([11,6,5]),"primary final scoring is not replaced by terminal readouts");
        assert_eq!(report["slices"]["s/en/validation"]["counts"],report["counts"]);
    }
    #[test]
    fn validation_rounds_include_round_free_final_counts_but_keep_round_free_cohorts_empty(){
        let stopped=round_document(Counts{tp:2,fp:1,fn_:5,..Default::default()},Vec::new());
        let live=round_document(Counts{tp:1,fn_:1,..Default::default()},vec![[0,1,2],[1,0,1]]);
        let report=aggregate_mode(vec![stopped.clone(),live.clone()],"policy".into(),1,Instant::now());
        assert_eq!(report["per_round"],super::super::modes::round_curve(&[[2,2,7],[3,1,6]]));
        let reversed=aggregate_mode(vec![live,stopped.clone()],"policy".into(),1,Instant::now());
        assert_eq!(report["per_round"],reversed["per_round"]);
        assert_eq!(report["counts"],json!([3,1,6]));
        assert_eq!(aggregate_mode(vec![stopped],"policy".into(),1,Instant::now())["per_round"],json!([]));
        assert_eq!(aggregate_mode(Vec::new(),"policy".into(),1,Instant::now())["per_round"],json!([]));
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
        let modes=[("provided_entities".into(),json!({"f1":0.0,"counts":[0,0,1]})),
            ("proposed_entities".into(),json!({"f1":0.0,"counts":[0,0,1]}))].into_iter().collect();
        let report=assemble_report(modes,ExtractionMode::ProposedEntities,12,"policy".into(),3.0,workers,true);
        assert_eq!(report["evaluation_streams"],1);assert_eq!(report["seconds"],3.0);
        assert_eq!(report["document_execution"],"inline_caller_thread");
        assert_eq!(report["document_worker_control"],VALIDATION_DOCUMENT_WORKERS_ENV);
        let modes=[("provided_entities".into(),json!({"f1":0.0,"counts":[0,0,1],"per_round":[]})),
            ("proposed_entities".into(),json!({"f1":0.0,"counts":[0,0,1],"per_round":[]}))].into_iter().collect();
        let diagnostics=assemble_report(modes,ExtractionMode::ProposedEntities,12,"policy".into(),4.0,workers,false);
        assert_eq!(diagnostics["evaluation_streams"],1);
        assert_eq!(diagnostics["document_execution"],"inline_caller_thread");
        assert_eq!(diagnostics["evaluation_role"],"checked_diagnostic");
        assert_eq!(diagnostics["selection_eligible"],false);assert!(diagnostics["selection_phase"].is_null());
    }
    #[test]
    fn exp004_native_scope_rejects_nonvalidation_and_checked_scope_disables_round_curves_and_selection_cpu(){
        assert!(round_readouts_for_scope(true,["validation","test"].into_iter()).is_err());
        assert!(round_readouts_for_scope(true,["checked_diagnostic"].into_iter()).is_err());
        assert_eq!(round_readouts_for_scope(true,["validation"].into_iter()).unwrap(),true);
        assert_eq!(round_readouts_for_scope(false,["test","checked_diagnostic"].into_iter()).unwrap(),false);
        let modes=[("provided_entities".into(),json!({"f1":0.0,"counts":[0,0,1],"per_round":[]})),
            ("proposed_entities".into(),json!({"f1":0.0,"counts":[0,0,1],"per_round":[]}))].into_iter().collect();
        let report=assemble_report(modes,ExtractionMode::ProposedEntities,2,"policy".into(),1.0,1,false);
        assert_eq!(report["selection_eligible"],false);assert!(report["selection_phase"].is_null());
        assert_eq!(report["evaluation_role"],"checked_diagnostic");
        assert!(report["modes"]["proposed_entities"]["per_round"].as_array().unwrap().is_empty());
        assert_eq!(report["evaluation_streams"],1);assert_eq!(report["document_execution"],"inline_caller_thread");
    }
    #[test]
    fn exp004_calibration_unknown_pairs_and_unmatched_endpoints_have_no_targets() {
        let gold=[((0,1),[2,3].into_iter().collect()),((1,0),[0].into_iter().collect())].into_iter().collect();
        assert_eq!(supervised_labels(&gold,&[0],&[1]),vec![2,3]);
        assert_eq!(supervised_labels(&gold,&[1],&[0]),vec![0]);
        assert!(supervised_labels(&gold,&[0],&[2]).is_empty());
        assert!(supervised_labels(&gold,&[],&[1]).is_empty());
        assert!(supervised_labels(&gold,&[0],&[]).is_empty());
    }
    #[test]
    fn selected_proposed_metric_is_not_replaced_by_better_provided_metric() {
        let provided=json!({"f1":0.9,"counts":[9,1,1]});
        let proposed=json!({"f1":0.2,"counts":[2,8,8]});
        let modes=[("provided_entities".into(),provided.clone()),("proposed_entities".into(),proposed.clone())].into_iter().collect();
        let report=assemble_report(modes,ExtractionMode::ProposedEntities,216,"policy".into(),3.0,1,true);
        assert_eq!(report["f1"],0.2);
        assert_eq!(report["counts"],proposed["counts"]);
        assert_eq!(report["modes"]["provided_entities"],provided);
        assert_eq!(report["modes"]["proposed_entities"],proposed);
        assert_eq!(report["selected_posterior_policy_sha256"],"policy");
        assert_eq!(report["modes"].as_object().unwrap().len(),2);
    }
    #[test]
    fn aggregate_metrics_score_triples_not_average_document_f1() {
        let mut counts=Counts {tp:1,..Default::default()};
        counts.add(&Counts {fn_:9,..Default::default()});
        assert_eq!(metrics(&counts)["f1"],2.0/11.0);
        assert_eq!(metrics(&Counts::default())["f1"],0.0);
    }
}
