//! CPU-only paired comparison of standard eval_modes reports; no model/GPU initialization.
use std::io::BufReader;
use std::path::Path;

use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use rand::{Rng,SeedableRng,rngs::StdRng};
use super::modes::{Counts,COHORT_SEED,percentile};

#[path="h070_comparison.rs"]
pub mod h070;

/// One draw per cluster, with replacement. A group contains all paired observations;
/// callers choose how to pool them, never a different draw for an arm or checkpoint.
fn draw_clusters<T:Default,G>(groups:&[G],rng:&mut StdRng,mut add:impl FnMut(&mut T,&G))->T{
    let mut total=T::default();
    for _ in groups{add(&mut total,&groups[rng.random_range(0..groups.len())]);}
    total
}

/// Resample canonical documents together, preserving every repeated referee-row exposure.
pub(super) fn paired_summary(keys:&[&str],control:&[Counts],treatment:&[Counts],samples:usize,seed:u64)->Value{
    assert_eq!(keys.len(),control.len());assert_eq!(keys.len(),treatment.len());
    let mut grouped=std::collections::BTreeMap::<&str,(Counts,Counts)>::new();
    let mut baseline=Counts::default();let mut selected=Counts::default();
    for ((&key,control),treatment) in keys.iter().zip(control).zip(treatment){
        let entry=grouped.entry(key).or_default();entry.0.add(control);entry.1.add(treatment);
        baseline.add(control);selected.add(treatment);
    }
    let groups:Vec<_>=grouped.into_values().collect();
    let mut rng=StdRng::seed_from_u64(seed);
    let mut absolute:[Vec<f64>;8]=std::array::from_fn(|_|Vec::with_capacity(samples));
    let mut differences:[Vec<f64>;8]=std::array::from_fn(|_|Vec::with_capacity(samples));
    for _ in 0..samples{
        let (a,b)=draw_clusters(&groups,&mut rng,|t:&mut (Counts,Counts),g|{t.0.add(&g.0);t.1.add(&g.1);});
        for (index,(a,b)) in a.metrics().into_iter().zip(b.metrics()).enumerate(){
            absolute[index].push(b);differences[index].push(b-a);
        }
    }
    let names=["tp","fp","fn","precision","recall","f1","span_recall","relation_pair_coverage"];
    let mut metrics=serde_json::Map::new();let mut difference=serde_json::Map::new();
    for (index,(control,treatment)) in baseline.metrics().into_iter().zip(selected.metrics()).enumerate(){
        absolute[index].sort_by(f64::total_cmp);differences[index].sort_by(f64::total_cmp);
        metrics.insert(names[index].into(),json!({"value":treatment,"ci95":[percentile(&absolute[index],0.025),percentile(&absolute[index],0.975)]}));
        difference.insert(names[index].into(),json!({"value":treatment-control,"ci95":[percentile(&differences[index],0.025),percentile(&differences[index],0.975)]}));
    }
    json!({"document_rows":keys.len(),"canonical_document_clusters":groups.len(),"metrics":metrics,"difference_against_current":difference})
}

#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
struct Identity {id:String,source:String,language:String,record_sha256:String}
#[derive(Debug,Clone,Serialize,Deserialize)]
struct Cohort {
    name:String,sha256:String,seed:u64,split:String,checked_diagnostics:bool,test_splits_opened:bool,
    records:Vec<Identity>,
}
#[derive(Debug,Clone,Serialize,Deserialize)]
struct Document {id:String,source:String,language:String,record_sha256:String,counts:Counts}
impl Document {
    fn matches(&self,identity:&Identity)->bool {
        self.id==identity.id&&self.source==identity.source&&self.language==identity.language&&self.record_sha256==identity.record_sha256
    }
}
#[derive(Debug,Clone,Deserialize)]
struct Overall {counts:Counts}
#[derive(Debug,Clone,Deserialize)]
struct Mode {documents:Vec<Document>,overall:Overall}
#[derive(Debug,Clone,Deserialize)]
struct Modes {proposed_entities:Mode}
#[derive(Debug,Clone,Deserialize)]
struct Report {
    version:u32,evaluator_sha256:String,model_sha256:String,posterior_policy_sha256:String,
    query_policy:Value,cohort:Cohort,modes:Modes,
}
fn read_json<T:serde::de::DeserializeOwned>(path:&Path)->Result<T,String> {
    let reader=BufReader::new(std::fs::File::open(path).map_err(|e|format!("{}: {e}",path.display()))?);
    // Deserialize only comparison inputs; large boundary samples and other modes are skipped.
    serde_json::from_reader(reader).map_err(|e|format!("{}: {e}",path.display()))
}
fn counts(documents:&[Document])->Counts {
    let mut result=Counts::default();for document in documents {result.add(&document.counts);}result
}
fn validate(report:&Report,name:&str)->Result<Counts,String> {
    if report.version!=3||report.evaluator_sha256.is_empty()||report.model_sha256.is_empty()||report.posterior_policy_sha256.is_empty() {
        return Err(format!("{name}: missing/unsupported evaluator provenance"));
    }
    let cohort=&report.cohort;
    let expected=match cohort.name.as_str() {"native-54-v1"=>54,"native-216-v1"=>216,"native-1000-v2"=>1000,
        _=>return Err(format!("{name}: requires a declared fixed native validation referee"))};
    if cohort.seed!=COHORT_SEED||cohort.split!="validation"||cohort.checked_diagnostics||cohort.test_splits_opened {
        return Err(format!("{name}: requires fixed native validation, without checked/test data"));
    }
    let documents=&report.modes.proposed_entities.documents;
    if documents.len()!=expected||cohort.records.len()!=expected {return Err(format!("{name}: expected exactly {expected} aligned document rows"));}
    if documents.iter().zip(&cohort.records).any(|(document,identity)|!document.matches(identity)) {
        return Err(format!("{name}: proposed-mode document identities disagree with its cohort inventory"));
    }
    let sum=counts(documents);
    if serde_json::to_value(&sum).expect("counts serialize")!=serde_json::to_value(&report.modes.proposed_entities.overall.counts).expect("counts serialize") {
        return Err(format!("{name}: per-document counts disagree with its reported overall counts"));
    }
    Ok(sum)
}
fn f1_decision(lower:f64,upper:f64)->(&'static str,&'static str) {
    if lower>0.0 {("go","paired95% F1 difference interval is strictly positive")}
    else if upper<0.0 {("no_go","paired95% F1 difference interval is strictly negative")}
    else {("no_go","no demonstrated positive F1 gain: paired95% difference interval includes zero; not an equivalence finding")}
}
fn compare_reports(control:&Report,treatment:&Report,samples:usize,seed:u64)->Result<Value,String> {
    if samples<100 {return Err("paired comparison requires bootstrap>=100".into());}
    let control_counts=validate(control,"control")?;let treatment_counts=validate(treatment,"treatment")?;
    if control.evaluator_sha256!=treatment.evaluator_sha256 {return Err("different evaluator executables: not a matched referee comparison".into());}
    if control.cohort.name!=treatment.cohort.name||control.cohort.sha256.is_empty()||control.cohort.sha256!=treatment.cohort.sha256||control.cohort.records!=treatment.cohort.records {
        return Err("cohort hash, declaration or ordered record identities differ".into());
    }
    if control.query_policy!=treatment.query_policy{
        return Err("query policies differ: match the measured length-to-query rule for a paired training comparison".into());
    }
    let cd=&control.modes.proposed_entities.documents;let td=&treatment.modes.proposed_entities.documents;
    let keys:Vec<_>=cd.iter().map(|d|d.record_sha256.as_str()).collect();
    let ca:Vec<_>=cd.iter().map(|d|d.counts.clone()).collect();let ta:Vec<_>=td.iter().map(|d|d.counts.clone()).collect();
    let paired=paired_summary(&keys,&ca,&ta,samples,seed);
    let delta=&paired["difference_against_current"]["f1"];
    let lower=delta["ci95"][0].as_f64().expect("bootstrap finite lower bound");
    let upper=delta["ci95"][1].as_f64().expect("bootstrap finite upper bound");let (decision,reason)=f1_decision(lower,upper);
    let point=|c:&Counts|{let m=c.metrics();json!({"counts":c,"precision":m[3],"recall":m[4],"f1":m[5],"span_recall":m[6],"relation_pair_coverage":m[7]})};
    Ok(json!({"version":3,"kind":"paired_standard_mode_comparison","mode":"proposed_entities","strict_exact_raw_mentions":true,
        "primary":{"metric":"micro_f1","control":control_counts.metrics()[5],"treatment":treatment_counts.metrics()[5],
            "treatment_minus_control":delta,"go_no_go":decision,"reason":reason,
            "scope":"statistical F1 screen only; does not establish production precision, matched training, or deployment readiness"},
        "control":point(&control_counts),"treatment":point(&treatment_counts),
        "paired_treatment_minus_control":paired["difference_against_current"],"treatment_bootstrap_metrics":paired["metrics"],
        "bootstrap":{"samples":samples,"seed":seed,"paired":true,"unit":"canonical record hash clusters preserving repeated referee row exposures",
            "document_rows":paired["document_rows"],"canonical_document_clusters":paired["canonical_document_clusters"],
            "method":"deterministic percentile document-cluster bootstrap, identical draws for control/treatment; micro counts aggregated inside every replicate; no independent-CI-overlap test"},
        "provenance":{"evaluator_sha256":control.evaluator_sha256,"control_model_sha256":control.model_sha256,
            "treatment_model_sha256":treatment.model_sha256,"control_posterior_policy_sha256":control.posterior_policy_sha256,
            "treatment_posterior_policy_sha256":treatment.posterior_policy_sha256,"query_policy":control.query_policy},
        "cohort":control.cohort,"semantics":"model/policy hashes may differ intentionally; query policy must match; training budget/order matching is established by the experiment journals, not inferred from evaluation CIs"}))
}

pub fn compare(control:&Path,treatment:&Path,samples:usize,seed:u64)->Result<Value,String> {
    let a=read_json(control)?;let b=read_json(treatment)?;let mut result=compare_reports(&a,&b,samples,seed)?;
    result["inputs"]=json!({"control":control,"treatment":treatment});Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn report(tp:u64)->Report {
        let records:Vec<_>=(0..216).map(|index|Identity {id:format!("doc-{index}"),source:"fixture".into(),language:"en".into(),record_sha256:format!("hash-{index}")}).collect();
        let documents:Vec<_>=records.iter().map(|r|Document {id:r.id.clone(),source:r.source.clone(),language:r.language.clone(),record_sha256:r.record_sha256.clone(),
            counts:Counts {tp,fn_:10-tp,span_matched:1,span_gold:2,pair_covered:1,pair_gold:2,..Default::default()}}).collect();
        Report {version:3,evaluator_sha256:"same-binary".into(),model_sha256:format!("model-{tp}"),posterior_policy_sha256:format!("policy-{tp}"),
            query_policy:json!({"minimum_slots":256,"long_document_slots":"next_power_of_two(max(256,ceil(tokens/2)))","steps":10}),
            cohort:Cohort {name:"native-216-v1".into(),sha256:"same-cohort".into(),seed:COHORT_SEED,split:"validation".into(),checked_diagnostics:false,test_splits_opened:false,records},
            modes:Modes {proposed_entities:Mode {overall:Overall {counts:counts(&documents)},documents}}}
    }
    #[test]
    fn exp004_strict_f1_go_requires_positive_paired_interval_not_independent_overlap() {
        let control=report(2);let treatment=report(4);
        let result=compare_reports(&control,&treatment,2000,20261016).unwrap();
        assert_eq!(result["primary"]["go_no_go"],"go");
        assert!(result["primary"]["treatment_minus_control"]["ci95"][0].as_f64().unwrap()>0.0);
        assert_eq!(result,compare_reports(&control,&treatment,2000,20261016).unwrap());
        assert_eq!(compare_reports(&control,&control,100,7).unwrap()["primary"]["go_no_go"],"no_go");
        assert_eq!(f1_decision(-0.1,0.1).0,"no_go");assert_eq!(f1_decision(-0.2,-0.1).0,"no_go");
    }
    #[test]
    fn exp004_rejects_misalignment_unmatched_evaluator_query_rule_or_unverified_counts() {
        let control=report(2);let mut changed=control.clone();changed.evaluator_sha256="different".into();
        assert!(compare_reports(&control,&changed,100,7).unwrap_err().contains("executables"));
        changed=control.clone();changed.cohort.records.swap(0,1);
        assert!(compare_reports(&control,&changed,100,7).unwrap_err().contains("inventory"));
        changed=control.clone();changed.query_policy["minimum_slots"]=json!(512);
        assert!(compare_reports(&control,&changed,100,7).unwrap_err().contains("query policies"));
        changed=control.clone();changed.modes.proposed_entities.documents[0].counts.tp+=1;
        assert!(compare_reports(&control,&changed,100,7).unwrap_err().contains("overall counts"));
    }
    #[test]
    fn exp004_historical_duplicate_referee_exposures_are_clustered_together() {
        let mut a=report(2);
        for index in 1..4 {
            a.cohort.records[index]=a.cohort.records[0].clone();
            a.modes.proposed_entities.documents[index]=a.modes.proposed_entities.documents[0].clone();
        }
        let result=compare_reports(&a,&a,100,7).unwrap();
        assert_eq!(result["bootstrap"]["document_rows"],216);assert_eq!(result["bootstrap"]["canonical_document_clusters"],213);
        assert_eq!(result["primary"]["treatment_minus_control"]["ci95"],json!([0.0,0.0]));
    }
    #[test]
    fn typed_reader_skips_other_modes_and_boundary_samples() {
        let a=report(2);
        let input=json!({"version":a.version,"evaluator_sha256":a.evaluator_sha256,"model_sha256":a.model_sha256,
            "posterior_policy_sha256":a.posterior_policy_sha256,"query_policy":a.query_policy,
            "cohort":a.cohort,"modes":{"provided_entities":{"unused":"not comparison input"},"proposed_entities":{
                "overall":{"counts":a.modes.proposed_entities.overall.counts},"documents":a.modes.proposed_entities.documents,"diagnostics":{"ignored":[1,2,3]}}}});
        let parsed:Report=serde_json::from_value(input).unwrap();assert_eq!(validate(&parsed,"fixture").unwrap().tp,432);
    }
}
