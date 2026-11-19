//! Cached actual-step accounting using the native referee's exact rated-pair semantics.
use std::collections::{BTreeMap,BTreeSet};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::Extraction,train::production_data::ProductionExample};
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldFactorStep};
use super::modes::{exact_entity_matches,percentile};

#[derive(Debug,Clone,Serialize,Deserialize)]
pub(super) struct FactRow {
    pub source:String,pub language:String,pub document:String,pub record_sha256:String,
    pub slot:usize,pub step:usize,pub subject:[usize;2],pub predicate_id:String,pub object:[usize;2],
    /// Inclusion probability averaged over the trajectories (design §24.3).
    pub fact_probability:f64,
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
    /// The same gold facts at training's one-to-one matching re-run on this step's frame.
    pub rematched_gold_log_p_sum:f64,pub rematched_gold_targets:u64,
    pub rematched_gold_likelihood_unavailable_documents:u64,
    /// Gold facts whose re-matched slot differs from their step-one slot.
    pub rematched_moved_targets:u64,
    /// First and last calls only: documents measured at matched volume, the matched volume V
    /// summed over them (per document, the smaller of the two calls' distinct emitted raw facts)
    /// and the gold triples recovered by each call's V most probable distinct raw facts.
    pub matched_volume_documents:u64,pub matched_volume_facts:u64,pub matched_volume_true_positives:u64,
    /// Distinct legal facts proposed so far by all trajectories, and the drawn counts C* summed
    /// over trajectories (`StepStatistics`).
    pub distinct_valid_facts:u64,pub sampled_positive_slots:u64,
    /// The expected-F1 decision (design §24.3) summed over documents: chosen output size k (before
    /// document constraints), its expected F1 under the model, and the realised judged-only F1 of
    /// the call's output (1 for an empty output on a document without gold triples).
    pub chosen_size_sum:u64,pub expected_f1_sum:f64,pub realised_f1_sum:f64,
    /// Every legal candidate by inclusion probability in tenths, against its judgement.
    pub calibration:[CalibrationBin;CALIBRATION_BINS],
}
const CALIBRATION_BINS:usize=10;
/// Legal candidates of one inclusion-probability bin: emitted or not, judged right, wrong or
/// mixed (alias ambiguity), or unjudged (unknown endpoints or pair), with their probability sum.
#[derive(Debug,Clone,Copy,Default,Serialize,Deserialize)]
pub(super) struct CalibrationBin {
    pub candidates:u64,pub emitted:u64,pub right:u64,pub wrong:u64,pub mixed:u64,pub unjudged:u64,pub probability_sum:f64,
}
impl CalibrationBin {
    fn add(&mut self,other:&Self){
        self.candidates+=other.candidates;self.emitted+=other.emitted;self.right+=other.right;self.wrong+=other.wrong;
        self.mixed+=other.mixed;self.unjudged+=other.unjudged;self.probability_sum+=other.probability_sum;
    }
}
/// Mean gold log-probability at the step-one slots, then at each step's re-matched slots.
const GOLD_LOG_P:[&str;2]=["fixed_target_gold_log_p","rematched_gold_log_p"];
impl OutputStep {
    fn add(&mut self,other:&Self){
        macro_rules! sum {($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,slots,emitted_slots,distinct_raw_facts,right_slots,wrong_slots,mixed_slots,unjudged_slots,
            fixed_target_gold_log_p_sum,fixed_target_gold_targets,gold_likelihood_unavailable_documents,
            rematched_gold_log_p_sum,rematched_gold_targets,rematched_gold_likelihood_unavailable_documents,
            rematched_moved_targets,matched_volume_documents,matched_volume_facts,matched_volume_true_positives,
            distinct_valid_facts,sampled_positive_slots,chosen_size_sum,expected_f1_sum,realised_f1_sum);
        for (a,b) in self.counts.iter_mut().zip(other.counts){*a+=b;}
        for (a,b) in self.calibration.iter_mut().zip(&other.calibration){a.add(b);}
    }
    /// Both gold log-probability means in `GOLD_LOG_P` order; `None` without targets or with an unavailable document.
    fn gold_log_p(&self)->[Option<f64>;2]{
        let mean=|sum:f64,targets:u64,unavailable:u64|(targets>0&&unavailable==0).then(||sum/targets as f64);
        [mean(self.fixed_target_gold_log_p_sum,self.fixed_target_gold_targets,self.gold_likelihood_unavailable_documents),
            mean(self.rematched_gold_log_p_sum,self.rematched_gold_targets,self.rematched_gold_likelihood_unavailable_documents)]
    }
    /// Judged-only precision, recall, F1, both gold log-probabilities and recall at matched volume
    /// (`None` unless every document of the step was measured at matched volume).
    fn metrics(&self)->[Option<f64>;6]{
        let [tp,fp,missed]=self.counts;
        let ratio=|n:u64,d:u64|Some(if d==0{0.0}else{n as f64/d as f64});
        let [fixed,rematched]=self.gold_log_p();
        let matched=(self.documents>0&&self.matched_volume_documents==self.documents)
            .then(||if tp+missed==0{0.0}else{self.matched_volume_true_positives as f64/(tp+missed) as f64});
        [ratio(tp,tp+fp),ratio(tp,tp+missed),ratio(2*tp,2*tp+fp+missed),fixed,rematched,matched]
    }
    fn report(&self)->Value{
        let [precision,recall,f1,fixed,rematched,matched]=self.metrics();
        let documents=self.documents.max(1) as f64;
        let calibration=self.calibration.iter().enumerate().map(|(bin,row)|{
            let judged=row.right+row.wrong+row.mixed;
            json!({"probability":[bin as f64/CALIBRATION_BINS as f64,(bin+1) as f64/CALIBRATION_BINS as f64],"counts":row,
                "mean_probability":(row.candidates>0).then(||row.probability_sum/row.candidates as f64),
                "judged":judged,"judged_right_fraction":(judged>0).then(||row.right as f64/judged as f64)})
        }).collect::<Vec<_>>();
        json!({"step":self.step,"counts":self,"judged_only_precision":precision,"recall":recall,"f1":f1,
            "fixed_target_gold_log_p":fixed,"rematched_gold_log_p":rematched,
            "matched_volume_recall":matched,"matched_volume_facts_per_document":matched.map(|_|self.matched_volume_facts as f64/documents),
            "emitted_facts_per_document":self.emitted_slots as f64/documents,
            "distinct_raw_facts_per_document":self.distinct_raw_facts as f64/documents,
            "judged_emitted_facts":self.right_slots+self.wrong_slots+self.mixed_slots,"unjudged_emitted_facts":self.unjudged_slots,
            "valid_unique_facts_per_sampled_positive_slot":(self.sampled_positive_slots>0)
                .then(||self.distinct_valid_facts as f64/self.sampled_positive_slots as f64),
            "chosen_size_per_document":self.chosen_size_sum as f64/documents,
            "expected_f1_per_document":self.expected_f1_sum/documents,"realised_f1_per_document":self.realised_f1_sum/documents,
            "calibration":calibration})
    }
    /// One document's gold likelihood at this step: summed at the step-one slots and, separately,
    /// at this step's re-matched slots. A nonfinite or missing value makes that sum unavailable.
    fn add_gold_likelihood(&mut self,likelihood:Option<&DocumentGoldLikelihood>){
        let steps=likelihood.filter(|l|l.unavailable.is_none()).and_then(|l|l.triples.iter()
            .map(|triple|triple.steps.iter().find(|s|s.step==self.step)).collect::<Option<Vec<_>>>());
        let sum=|value:fn(&GoldFactorStep)->Option<f32>|steps.as_ref().and_then(|steps|steps.iter()
            .map(|step|value(step).map(f64::from).filter(|value|value.is_finite())).sum::<Option<f64>>());
        let targets=steps.as_ref().map_or(0,|steps|steps.len() as u64);
        match sum(|step|Some(step.training_joint_log_p)){
            Some(total)=>{self.fixed_target_gold_targets=targets;self.fixed_target_gold_log_p_sum=total;}
            None=>self.gold_likelihood_unavailable_documents=1,
        }
        match sum(|step|step.rematched_joint_log_p){
            Some(total)=>{
                self.rematched_gold_targets=targets;self.rematched_gold_log_p_sum=total;
                self.rematched_moved_targets=steps.iter().flatten()
                    .filter(|step|step.rematched_slot!=Some(step.training_slot)).count() as u64;
            }
            None=>self.rematched_gold_likelihood_unavailable_documents=1,
        }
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
        assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),[1,dre_relations::triplet_head::TRIPLET_STEPS],
            "missing first-call or last-call diffusion readout");
        assert_eq!(extraction.refinement.steps.iter().map(|row|row.step).collect::<Vec<_>>(),expected,"missing per-call diffusion statistics");
        assert_eq!(extraction.diffusion_times.len(),expected.len(),"missing actual field-time trace");
        let record=&example.record;
        let gold=example.gold.iter().filter(|g|g.label!=config.no_relation_label())
            .map(|g|[g.subject,g.object,g.label]).collect::<BTreeSet<_>>();
        let rated=example.candidate_pairs.iter().copied().collect::<BTreeSet<_>>();
        let mut result=Self{record_sha256:record.sha256(),source:record.source.clone(),..Default::default()};
        // Per call: each distinct emitted raw fact with its probability and the gold triples it
        // recovers; every legal candidate, emitted or not, enters the calibration table.
        let mut ranked=Vec::with_capacity(extraction.step_readouts.len());
        for readout in &extraction.step_readouts{
            let statistics=extraction.refinement.steps.iter().find(|row|row.step==readout.step);
            let mut summary=OutputStep{step:readout.step,documents:1,slots:extraction.slot_steps.len() as u64,
                distinct_valid_facts:statistics.map_or(0,|row|row.distinct_valid_facts),
                sampled_positive_slots:statistics.map_or(0,|row|row.sampled_positive_slots),
                chosen_size_sum:readout.chosen_size as u64,expected_f1_sum:readout.expected_f1,..Default::default()};
            let mut raw=BTreeMap::<_,(f64,BTreeSet<[usize;3]>)>::new();let mut predicted=BTreeSet::new();
            for fact in &readout.facts{
                let (Some(s),Some(o))=(fact.subject_span,fact.object_span)else{continue};
                let label=crate::schema_domain::native_label_index(config,&example.output_schema,&fact.predicate_id)
                    .expect("step fact belongs to validated native schema");
                if label==config.no_relation_label(){continue;}
                let subjects=exact_entity_matches(record,std::iter::once((s.start(),s.end())));
                let objects=exact_entity_matches(record,std::iter::once((o.start(),o.end())));
                let mut right=BTreeSet::new();let mut wrong=BTreeSet::new();
                for &subject in &subjects{for &object in &objects{
                    if rated.contains(&(subject,object))&&record.relation_judgement(subject,object,&fact.predicate_id).is_some(){
                        let triple=[subject,object,label];
                        if gold.contains(&triple){right.insert(triple);}else{wrong.insert(triple);}
                    }
                }}
                let bin=&mut summary.calibration[((fact.fact_probability*CALIBRATION_BINS as f64) as usize).min(CALIBRATION_BINS-1)];
                bin.candidates+=1;bin.emitted+=u64::from(fact.emitted);bin.probability_sum+=fact.fact_probability;
                let judgement=match (!right.is_empty(),!wrong.is_empty()){
                    (true,false)=>{bin.right+=1;"right"},(false,true)=>{bin.wrong+=1;"wrong"},
                    (true,true)=>{bin.mixed+=1;"mixed"},(false,false)=>{bin.unjudged+=1;"unjudged"},
                };
                if !fact.emitted{continue;}
                *match judgement {"right"=>&mut summary.right_slots,"wrong"=>&mut summary.wrong_slots,"mixed"=>&mut summary.mixed_slots,_=>&mut summary.unjudged_slots}+=1;
                predicted.extend(right.iter().chain(&wrong).copied());
                let entry=raw.entry((s.start(),s.end(),label,o.start(),o.end())).or_insert((fact.fact_probability,BTreeSet::new()));
                entry.0=entry.0.max(fact.fact_probability);entry.1.extend(right.iter().copied());
                summary.emitted_slots+=1;
                result.rows.push(FactRow{source:record.source.clone(),language:record.language.clone(),document:record.id.clone(),
                    record_sha256:result.record_sha256.clone(),slot:fact.query,step:readout.step,
                    subject:[s.start(),s.end()],predicate_id:fact.predicate_id.clone(),object:[o.start(),o.end()],
                    fact_probability:fact.fact_probability,judgement:judgement.into(),
                    judged_right:right.into_iter().collect(),judged_wrong:wrong.into_iter().collect()});
            }
            summary.distinct_raw_facts=raw.len() as u64;
            let [tp,fp,missed]=[predicted.intersection(&gold).count() as u64,predicted.difference(&gold).count() as u64,gold.difference(&predicted).count() as u64];
            summary.counts=[tp,fp,missed];
            summary.realised_f1_sum=if 2*tp+fp+missed==0 {1.0} else {2.0*tp as f64/(2*tp+fp+missed) as f64};
            summary.add_gold_likelihood(likelihood);
            result.steps.push(summary);
            let mut facts=raw.into_iter().collect::<Vec<_>>();
            facts.sort_by(|(a_key,(a,_)),(b_key,(b,_))|b.total_cmp(a).then_with(||a_key.cmp(b_key)));
            ranked.push(facts);
        }
        // Recall at matched volume (D9): each of the first and last calls keeps its V most probable
        // distinct raw facts, V the smaller of the two calls' distinct emitted facts.
        if ranked.len()>1 {
            let (first,last):(&RankedFacts,&RankedFacts)=(&ranked[0],&ranked[ranked.len()-1]);
            let volume=first.len().min(last.len());
            let recovered=|facts:&RankedFacts|facts.iter().take(volume).flat_map(|(_,(_,right))|right.iter().copied())
                .collect::<BTreeSet<_>>().len() as u64;
            let count=result.steps.len();
            for (index,true_positives) in [(0,recovered(first)),(count-1,recovered(last))] {
                let step=&mut result.steps[index];
                (step.matched_volume_documents,step.matched_volume_facts,step.matched_volume_true_positives)=(1,volume as u64,true_positives);
            }
        }
        result
    }
}
/// One call's distinct emitted raw facts `(subject, label, object)`, most probable first, each
/// with its probability and the gold triples it recovers.
type RankedFacts=Vec<((usize,usize,usize,usize,usize),(f64,BTreeSet<[usize;3]>))>;

/// Documents with steps, grouped by canonical document hash.
fn clusters<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>)->Vec<Vec<&'a DiffusionDocument>>{
    let mut clusters=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for document in documents.into_iter().filter(|document|!document.steps.is_empty()){
        clusters.entry(&document.record_sha256).or_default().push(document);
    }
    clusters.into_values().collect()
}

/// Per-step totals; both gold log-probabilities carry canonical-document bootstrap intervals.
fn step_table(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64)->Vec<Value>{
    let add=|totals:&mut BTreeMap<usize,OutputStep>,document:&DiffusionDocument|for step in &document.steps{
        totals.entry(step.step).or_insert_with(||OutputStep{step:step.step,..Default::default()}).add(step);
    };
    let mut totals=BTreeMap::new();
    for document in clusters.iter().flatten(){add(&mut totals,document);}
    let mut draws=totals.keys().map(|&step|(step,[Vec::with_capacity(samples),Vec::with_capacity(samples)])).collect::<BTreeMap<_,_>>();
    let mut rng=StdRng::seed_from_u64(seed);
    for _ in 0..samples{
        let mut sample=BTreeMap::new();
        for _ in 0..clusters.len(){for document in &clusters[rng.random_range(0..clusters.len())]{add(&mut sample,document);}}
        for (step,total) in &sample{
            for (draw,value) in draws.get_mut(step).expect("resampled steps are observed").iter_mut().zip(total.gold_log_p()){
                draw.extend(value);
            }
        }
    }
    totals.values().map(|total|{
        let mut row=total.report();
        let step_draws=draws.remove(&total.step).expect("every observed step has draws");
        for ((name,value),mut values) in GOLD_LOG_P.into_iter().zip(total.gold_log_p()).zip(step_draws){
            values.sort_by(f64::total_cmp);
            row[format!("{name}_ci95")]=if value.is_some()&&!values.is_empty()
                {json!([percentile(&values,0.025),percentile(&values,0.975)])}else{Value::Null};
        }
        row
    }).collect()
}

pub(super) fn report<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>,samples:usize,seed:u64)->Value{
    let clusters=clusters(documents);
    let mut totals=BTreeMap::<usize,OutputStep>::new();
    let mut sources=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for document in clusters.iter().flatten(){
        sources.entry(&document.source).or_default().push(document);
        for step in &document.steps{
            totals.entry(step.step).or_insert_with(||OutputStep{step:step.step,..Default::default()}).add(step);
        }
    }
    let paired=totals.first_key_value().zip(totals.last_key_value()).filter(|((first,_),(last,_))|first!=last).map(|((&first,a),(&last,b))|{
        let groups=clusters.iter().filter(|docs|docs.iter().all(|d|d.steps.iter().any(|s|s.step==first)&&d.steps.iter().any(|s|s.step==last))).collect::<Vec<_>>();
        let mut rng=StdRng::seed_from_u64(seed);let mut draws:[Vec<f64>;6]=std::array::from_fn(|_|Vec::with_capacity(samples));
        for _ in 0..samples{
            let mut pair=[OutputStep::default(),OutputStep::default()];
            for _ in 0..groups.len(){for document in groups[rng.random_range(0..groups.len())]{
                for (index,step) in [first,last].into_iter().enumerate(){pair[index].add(document.steps.iter().find(|s|s.step==step).expect("paired cluster"));}
            }}
            // A resample containing no targets has no likelihood difference.
            for (draw,(last,first)) in draws.iter_mut().zip(pair[1].metrics().into_iter().zip(pair[0].metrics())){
                if let (Some(last),Some(first))=(last,first){draw.push(last-first);}
            }
        }
        let mut differences=BTreeMap::new();
        let names=["judged_only_precision","recall","f1"].into_iter().chain(GOLD_LOG_P).chain(["matched_volume_recall"]);
        for ((name,mut values),(last,first)) in names.zip(draws).zip(b.metrics().into_iter().zip(a.metrics())){
            values.sort_by(f64::total_cmp);
            differences.insert(name,match (last,first){
                (Some(last),Some(first)) if !values.is_empty()=>json!({"last_minus_first":last-first,
                    "ci95":[percentile(&values,0.025),percentile(&values,0.975)],"bootstrap_samples":values.len()}),
                _=>Value::Null,
            });
        }
        json!({"first_step":first,"last_step":last,"canonical_document_clusters":groups.len(),"differences":differences})
    });
    json!({"per_step":step_table(&clusters,samples,seed),
        "by_source":sources.into_iter().map(|(source,documents)|(source,step_table(&self::clusters(documents),samples,seed))).collect::<BTreeMap<_,_>>(),
        "paired_first_last":paired,"bootstrap":{"samples":samples,"seed":seed,"unit":"canonical document hash clusters; paired first/last draws; per-step gold log-probability intervals resample the same clusters"},
        "semantics":"the first and the last call read facts by their inclusion probability under that call's circuit and count node, averaged over the independent trajectories, and emit the top k with the k of largest expected F1 under the count law, with the same constraints (design §24.3; D9 keeps first and last calls side by side; intermediate calls are not read out); chosen_size_per_document is k before document constraints, expected_f1_per_document its expected F1 under the model and realised_f1_per_document the mean over documents of the judged-only F1 of the call's output against the source's gold (1 for an empty output on a document without gold triples); calibration bins every legal candidate, emitted or not, by inclusion probability in tenths against its judgement (right, wrong, mixed by alias ambiguity, unjudged), per source in by_source; slot outputs and distinct raw facts are separate; judged triples deduplicated per document; judged_emitted_facts and unjudged_emitted_facts count emitted facts per source in by_source; unknown endpoints/pairs remain unjudged even on ReDocRED; precision is judged-only, never annotation-complete; matched_volume_recall compares the first and last calls at the same per-document distinct-fact volume V (the smaller of the two calls' distinct emitted raw facts, each call keeping its V most probable); valid_unique_facts_per_sampled_positive_slot divides the distinct legal facts proposed so far by all trajectories by their summed drawn counts; fixed target is the complete gold alternative event at its source-order prefix slot, unchanged across steps (fixed_target_gold_log_p); rematched_gold_log_p scores the same gold facts at a one-to-one matching re-run on each step's frame (diagnostic only; training uses the source order), so a fact whose probability moves to another slot is not counted as lost, and rematched_moved_targets counts facts whose re-matched slot differs from the source-order slot; both are single-trajectory slot quantities of trajectory 0, not the readout; bootstrap covers documents, not checkpoint uncertainty or trajectory seeds"})
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn decision_and_calibration_are_reported_per_step_and_source_cpu(){
        let mut first=OutputStep{step:1,documents:1,chosen_size_sum:3,expected_f1_sum:0.4,realised_f1_sum:0.5,..Default::default()};
        first.calibration[9]=CalibrationBin{candidates:2,emitted:2,right:1,unjudged:1,probability_sum:1.9,..Default::default()};
        first.calibration[2]=CalibrationBin{candidates:1,wrong:1,probability_sum:0.25,..Default::default()};
        let last=OutputStep{step:12,chosen_size_sum:1,expected_f1_sum:0.6,realised_f1_sum:1.0,..first.clone()};
        let document=DiffusionDocument{record_sha256:"one".into(),source:"redfm".into(),rows:Vec::new(),steps:vec![first,last]};
        let other=DiffusionDocument{record_sha256:"two".into(),..document.clone()};
        let result=report([&document,&other],10,1);
        for table in [&result["per_step"],&result["by_source"]["redfm"]] {
            assert_eq!((table[0]["chosen_size_per_document"].as_f64(),table[1]["chosen_size_per_document"].as_f64()),(Some(3.0),Some(1.0)));
            assert_eq!((table[0]["expected_f1_per_document"].as_f64(),table[1]["expected_f1_per_document"].as_f64()),(Some(0.4),Some(0.6)));
            assert_eq!((table[0]["realised_f1_per_document"].as_f64(),table[1]["realised_f1_per_document"].as_f64()),(Some(0.5),Some(1.0)));
            let top=&table[0]["calibration"][9];
            assert_eq!((top["judged"].as_u64(),top["counts"]["unjudged"].as_u64(),top["counts"]["emitted"].as_u64()),(Some(2),Some(2),Some(4)),
                "judged and unjudged candidates are counted apart");
            assert_eq!((top["judged_right_fraction"].as_f64(),top["mean_probability"].as_f64()),(Some(1.0),Some(0.95)));
            assert_eq!(table[0]["calibration"][2]["judged_right_fraction"].as_f64(),Some(0.0),"an unemitted candidate is judged too");
            assert!(table[0]["calibration"][0]["mean_probability"].is_null()&&table[0]["calibration"][0]["judged_right_fraction"].is_null());
        }
    }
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

    #[test]
    fn per_step_report_puts_rematched_gold_beside_step_one_slots_with_intervals_cpu(){
        use crate::train::production_loop::gold_likelihood::GoldTripleLikelihood;
        let fact=|step:usize,training:f32,rematched_slot:Option<usize>,rematched:f32|GoldFactorStep{step,best_slot:0,
            joint_log_p:rematched,factor_log_p:[0.0;5],factor_rank:None,factor_support:None,training_slot:0,
            training_joint_log_p:training,training_factor_log_p:[0.0;5],training_slot_empty_log_p:-0.1,
            rematched_slot,rematched_joint_log_p:rematched_slot.map(|_|rematched),rematched_factor_log_p:rematched_slot.map(|_|[0.0;5])};
        // The first fact's probability moves from its step-one slot 0 to slot 2; the second stays in slot 1.
        let mut likelihood=DocumentGoldLikelihood{training_assignment:vec![0,1],triples:vec![
            GoldTripleLikelihood{triple:[0,1,2],steps:vec![fact(1,-1.0,Some(0),-1.0),fact(12,-6.0,Some(2),-1.0)]},
            GoldTripleLikelihood{triple:[1,2,2],steps:vec![fact(1,-2.0,Some(0),-2.0),fact(12,-2.0,Some(0),-2.0)]}],..Default::default()};
        likelihood.triples[1].steps.iter_mut().for_each(|step|{step.training_slot=1;step.rematched_slot=Some(1);});
        let steps=[1,12].map(|step|{let mut row=OutputStep{step,documents:1,..Default::default()};row.add_gold_likelihood(Some(&likelihood));row});
        assert_eq!(steps.each_ref().map(|row|(row.fixed_target_gold_log_p_sum,row.rematched_gold_log_p_sum,row.rematched_moved_targets)),
            [(-3.0,-3.0,0),(-8.0,-3.0,1)]);
        let document=DiffusionDocument{record_sha256:"moved".into(),source:"redocred".into(),rows:Vec::new(),steps:steps.to_vec()};
        let other=DiffusionDocument{record_sha256:"other".into(),..document.clone()};
        let result=report([&document,&other],50,7);
        let differences=&result["paired_first_last"]["differences"];
        assert_eq!(differences["fixed_target_gold_log_p"]["last_minus_first"],-2.5,"step-one slots report the move as a loss");
        assert_eq!(differences["rematched_gold_log_p"]["last_minus_first"],0.0,"re-matched slots keep the moved fact");
        assert_eq!(differences["rematched_gold_log_p"]["ci95"],json!([0.0,0.0]));
        for table in [&result["per_step"],&result["by_source"]["redocred"]]{
            let last=&table[1];
            assert_eq!((last["fixed_target_gold_log_p"].as_f64(),last["rematched_gold_log_p"].as_f64()),(Some(-4.0),Some(-1.5)));
            assert_eq!((last["fixed_target_gold_log_p_ci95"].clone(),last["rematched_gold_log_p_ci95"].clone()),(json!([-4.0,-4.0]),json!([-1.5,-1.5])));
            assert_eq!(last["counts"]["rematched_moved_targets"],2);
        }
        // A step without a finite re-matching leaves only the re-matched number unavailable.
        likelihood.triples[0].steps[1].rematched_slot=None;likelihood.triples[0].steps[1].rematched_joint_log_p=None;
        let mut row=OutputStep{step:12,..Default::default()};row.add_gold_likelihood(Some(&likelihood));
        assert_eq!(row.gold_log_p(),[Some(-4.0),None]);
        assert_eq!((row.rematched_gold_likelihood_unavailable_documents,row.gold_likelihood_unavailable_documents),(1,0));
    }
}
