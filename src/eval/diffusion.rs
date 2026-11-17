//! Cached actual-step accounting using the native referee's exact rated-pair semantics.
use std::collections::{BTreeMap,BTreeSet};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::Extraction,train::production_data::ProductionExample};
use crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood;
use super::modes::{exact_entity_matches,percentile};

#[derive(Debug,Clone,Serialize,Deserialize)]
pub(super) struct FactRow {
    pub source:String,pub language:String,pub document:String,pub record_sha256:String,
    pub slot:usize,pub step:usize,pub subject:[usize;2],pub predicate_id:String,pub object:[usize;2],
    pub fact_probability:f64,pub empty_probability:f64,
    pub judgement:String,
    /// Exact native entity triples; alias ambiguity may yield both right and wrong judgments.
    pub judged_right:Vec<[usize;3]>,pub judged_wrong:Vec<[usize;3]>,
}
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct OutputStep {
    pub step:usize,pub documents:u64,pub slots:u64,pub emitted_slots:u64,pub distinct_raw_facts:u64,
    pub right_slots:u64,pub wrong_slots:u64,pub mixed_slots:u64,pub unjudged_slots:u64,
    pub counts:[u64;3],pub fixed_target_gold_log_p_sum:f64,pub fixed_target_gold_targets:u64,
    pub gold_likelihood_unavailable_documents:u64,
}
impl OutputStep {
    fn add(&mut self,other:&Self){
        macro_rules! sum {($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,slots,emitted_slots,distinct_raw_facts,right_slots,wrong_slots,mixed_slots,unjudged_slots,
            fixed_target_gold_log_p_sum,fixed_target_gold_targets,gold_likelihood_unavailable_documents);
        for (a,b) in self.counts.iter_mut().zip(other.counts){*a+=b;}
    }
    fn metrics(&self)->[f64;4]{
        let [tp,fp,missed]=self.counts;
        let ratio=|n:u64,d:u64|if d==0{0.0}else{n as f64/d as f64};
        [ratio(tp,tp+fp),ratio(tp,tp+missed),ratio(2*tp,2*tp+fp+missed),
            self.fixed_target_gold_log_p_sum/self.fixed_target_gold_targets.max(1) as f64]
    }
    fn report(&self)->Value{
        let [precision,recall,f1,gold_log_p]=self.metrics();
        json!({"step":self.step,"counts":self,"judged_only_precision":precision,"recall":recall,"f1":f1,
            "fixed_target_gold_log_p":(self.fixed_target_gold_targets>0&&self.gold_likelihood_unavailable_documents==0).then_some(gold_log_p),
            "emitted_facts_per_document":self.emitted_slots as f64/self.documents.max(1) as f64,
            "distinct_raw_facts_per_document":self.distinct_raw_facts as f64/self.documents.max(1) as f64})
    }
}
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct DiffusionDocument {
    pub record_sha256:String,pub source:String,pub rows:Vec<FactRow>,pub steps:Vec<OutputStep>,
}
impl DiffusionDocument {
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig,
        likelihood:Option<&DocumentGoldLikelihood>)->Self{
        let expected=(1..=dre_relations::triplet_head::TRIPLET_STEPS).collect::<Vec<_>>();
        assert_eq!(extraction.step_checks.iter().map(|row|row.step).collect::<Vec<_>>(),expected,"missing actual diffusion call");
        assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),expected,"missing per-call diffusion readout");
        assert_eq!(extraction.refinement.steps.iter().map(|row|row.step).collect::<Vec<_>>(),expected,"missing per-call diffusion statistics");
        assert_eq!(extraction.diffusion_times.len(),expected.len(),"missing actual field-time trace");
        let record=&example.record;
        let gold=example.gold.iter().filter(|g|g.label!=config.no_relation_label())
            .map(|g|[g.subject,g.object,g.label]).collect::<BTreeSet<_>>();
        let rated=example.candidate_pairs.iter().copied().collect::<BTreeSet<_>>();
        let mut result=Self{record_sha256:record.sha256(),source:record.source.clone(),..Default::default()};
        for readout in &extraction.step_readouts{
            let mut summary=OutputStep{step:readout.step,documents:1,slots:extraction.slot_steps.len() as u64,..Default::default()};
            let mut raw=BTreeSet::new();let mut predicted=BTreeSet::new();
            for fact in readout.facts.iter().filter(|fact|fact.emitted){
                let (Some(s),Some(o))=(fact.subject_span,fact.object_span)else{continue};
                let label=crate::schema_domain::native_label_index(config,&example.output_schema,&fact.predicate_id)
                    .expect("step fact belongs to validated native schema");
                if label==config.no_relation_label(){continue;}
                let subjects=exact_entity_matches(record,std::iter::once((s.start(),s.end())));
                let objects=exact_entity_matches(record,std::iter::once((o.start(),o.end())));
                let mut right=BTreeSet::new();let mut wrong=BTreeSet::new();
                for &subject in &subjects{for &object in &objects{
                    if rated.contains(&(subject,object))&&record.relation_judgement(subject,object,&fact.predicate_id).is_some(){
                        let triple=[subject,object,label];predicted.insert(triple);
                        if gold.contains(&triple){right.insert(triple);}else{wrong.insert(triple);}
                    }
                }}
                let judgement=match (!right.is_empty(),!wrong.is_empty()){
                    (true,false)=>{summary.right_slots+=1;"right"},(false,true)=>{summary.wrong_slots+=1;"wrong"},
                    (true,true)=>{summary.mixed_slots+=1;"mixed"},(false,false)=>{summary.unjudged_slots+=1;"unjudged"},
                };
                summary.emitted_slots+=1;raw.insert((s.start(),s.end(),label,o.start(),o.end()));
                result.rows.push(FactRow{source:record.source.clone(),language:record.language.clone(),document:record.id.clone(),
                    record_sha256:result.record_sha256.clone(),slot:fact.query,step:readout.step,
                    subject:[s.start(),s.end()],predicate_id:fact.predicate_id.clone(),object:[o.start(),o.end()],
                    fact_probability:fact.fact_probability,empty_probability:fact.empty_probability,judgement:judgement.into(),
                    judged_right:right.into_iter().collect(),judged_wrong:wrong.into_iter().collect()});
            }
            summary.distinct_raw_facts=raw.len() as u64;
            summary.counts=[predicted.intersection(&gold).count() as u64,predicted.difference(&gold).count() as u64,gold.difference(&predicted).count() as u64];
            let measured=likelihood.filter(|l|l.unavailable.is_none()).and_then(|l|l.triples.iter().map(|triple|
                triple.steps.iter().find(|s|s.step==readout.step).map(|s|f64::from(s.training_joint_log_p)))
                .collect::<Option<Vec<_>>>());
            if let Some(values)=measured.filter(|values|values.iter().all(|v|v.is_finite())){
                summary.fixed_target_gold_targets=values.len() as u64;
                summary.fixed_target_gold_log_p_sum=values.iter().sum();
            }else{summary.gold_likelihood_unavailable_documents=1;}
            result.steps.push(summary);
        }
        result
    }
}

pub(super) fn report<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>,samples:usize,seed:u64)->Value{
    let documents=documents.into_iter().collect::<Vec<_>>();
    let mut totals=BTreeMap::<usize,OutputStep>::new();
    let mut sources=BTreeMap::<&str,BTreeMap<usize,OutputStep>>::new();
    let mut clusters=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for document in &documents{
        if document.steps.is_empty(){continue;}
        clusters.entry(&document.record_sha256).or_default().push(document);
        for step in &document.steps{
            totals.entry(step.step).or_insert_with(||OutputStep{step:step.step,..Default::default()}).add(step);
            sources.entry(&document.source).or_default().entry(step.step)
                .or_insert_with(||OutputStep{step:step.step,..Default::default()}).add(step);
        }
    }
    let paired=totals.first_key_value().zip(totals.last_key_value()).filter(|((first,_),(last,_))|first!=last).map(|((&first,a),(&last,b))|{
        let groups=clusters.values().filter(|docs|docs.iter().all(|d|d.steps.iter().any(|s|s.step==first)&&d.steps.iter().any(|s|s.step==last))).collect::<Vec<_>>();
        let mut rng=StdRng::seed_from_u64(seed);let mut draws:[Vec<f64>;4]=std::array::from_fn(|_|Vec::with_capacity(samples));
        for _ in 0..samples{
            let mut pair=[OutputStep::default(),OutputStep::default()];
            for _ in 0..groups.len(){for document in groups[rng.random_range(0..groups.len())]{
                for (index,step) in [first,last].into_iter().enumerate(){pair[index].add(document.steps.iter().find(|s|s.step==step).expect("paired cluster"));}
            }}
            for (index,((draw,last),first)) in draws.iter_mut().zip(pair[1].metrics()).zip(pair[0].metrics()).enumerate(){
                // A resample containing no targets has no likelihood difference.
                if index<3||pair.iter().all(|step|step.fixed_target_gold_targets>0&&step.gold_likelihood_unavailable_documents==0){
                    draw.push(last-first);
                }
            }
        }
        let mut differences=BTreeMap::new();
        for (((name,mut values),last),first) in ["judged_only_precision","recall","f1","fixed_target_gold_log_p"].into_iter().zip(draws).zip(b.metrics()).zip(a.metrics()){
            values.sort_by(f64::total_cmp);
            let available=!values.is_empty()&&(name!="fixed_target_gold_log_p"||(a.fixed_target_gold_targets>0&&b.fixed_target_gold_targets>0&&a.gold_likelihood_unavailable_documents==0&&b.gold_likelihood_unavailable_documents==0));
            differences.insert(name,if available{json!({"last_minus_first":last-first,"ci95":[percentile(&values,0.025),percentile(&values,0.975)],"bootstrap_samples":values.len()})}else{Value::Null});
        }
        json!({"first_step":first,"last_step":last,"canonical_document_clusters":groups.len(),"differences":differences})
    });
    json!({"per_step":totals.values().map(OutputStep::report).collect::<Vec<_>>(),
        "by_source":sources.into_iter().map(|(source,steps)|(source,steps.values().map(OutputStep::report).collect::<Vec<_>>())).collect::<BTreeMap<_,_>>(),
        "paired_first_last":paired,"bootstrap":{"samples":samples,"seed":seed,"unit":"canonical document hash clusters; paired first/last draws"},
        "semantics":"slot outputs and distinct raw facts are separate; judged triples deduplicated per document; unknown endpoints/pairs remain unjudged even on ReDocRED; precision is judged-only, never annotation-complete; fixed target is the complete gold alternative event at the slot assigned on step one, unchanged across steps; bootstrap covers documents, not checkpoint uncertainty"})
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn paired_differences_keep_repeated_documents_together_and_missing_likelihood_explicit(){
        let first=OutputStep{step:1,documents:1,counts:[1,0,1],fixed_target_gold_targets:2,
            fixed_target_gold_log_p_sum:-4.0,..Default::default()};
        let last=OutputStep{step:4,counts:[2,0,0],fixed_target_gold_log_p_sum:-2.0,..first.clone()};
        let document=DiffusionDocument{record_sha256:"same".into(),source:"redocred".into(),rows:Vec::new(),steps:vec![first,last]};
        let result=report([&document,&document],100,42);
        assert_eq!(result["paired_first_last"]["canonical_document_clusters"],1);
        assert_eq!(result["paired_first_last"]["differences"]["fixed_target_gold_log_p"]["last_minus_first"],1.0);
        assert_eq!(result["paired_first_last"]["differences"]["fixed_target_gold_log_p"]["ci95"],json!([1.0,1.0]));
        let mut unavailable=document.clone();unavailable.steps[1].gold_likelihood_unavailable_documents=1;
        assert!(report([&unavailable],100,42)["paired_first_last"]["differences"]["fixed_target_gold_log_p"].is_null());
        assert!(report(std::iter::empty(),100,42)["paired_first_last"].is_null());
        let mut empty=document.clone();empty.record_sha256="zero-target".into();
        for step in &mut empty.steps {step.fixed_target_gold_targets=0;step.fixed_target_gold_log_p_sum=0.0;}
        let mixed=report([&document,&empty],100,42);
        let likelihood=&mixed["paired_first_last"]["differences"]["fixed_target_gold_log_p"];
        assert_eq!(likelihood["ci95"],json!([1.0,1.0]));
        assert!(likelihood["bootstrap_samples"].as_u64().unwrap()<100);
        assert!(report([&empty],100,42)["paired_first_last"]["differences"]["fixed_target_gold_log_p"].is_null());
    }
}
