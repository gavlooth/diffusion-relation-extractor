//! The first and the last call side by side (D9), with the native referee's exact rated-pair
//! semantics: recall over every measured document; precision separately over the exhaustively
//! judged documents (the only ones where an unlabelled emitted fact is known false), each with
//! the list of documents it rests on.
use std::collections::{BTreeMap,BTreeSet};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::Extraction,train::production_data::ProductionExample};
use crate::train::production_loop::{exhaustive_source,gold_likelihood::DocumentGoldLikelihood};
use super::modes::{exact_entity_matches,percentile};

#[derive(Debug,Clone,Serialize,Deserialize)]
pub(super) struct FactRow {
    pub source:String,pub language:String,pub document:String,pub record_sha256:String,
    pub slot:usize,pub step:usize,pub subject:[usize;2],pub predicate_id:String,pub object:[usize;2],
    /// Trajectory frequency of the fact in the readout's pooled documents.
    pub fact_probability:f64,
    pub judgement:String,
    /// Exact native entity triples; alias ambiguity may yield both right and wrong judgments.
    pub judged_right:Vec<[usize;3]>,pub judged_wrong:Vec<[usize;3]>,
}
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct OutputStep {
    pub step:usize,pub documents:u64,pub slots:u64,pub emitted_slots:u64,pub distinct_raw_facts:u64,
    pub right_slots:u64,pub wrong_slots:u64,pub mixed_slots:u64,pub unjudged_slots:u64,
    /// Judged-only [true positives, false positives, missed] over every document.
    pub counts:[u64;3],
    /// The same counts over the exhaustively judged documents only, and their number.
    pub exhaustive_documents:u64,pub exhaustive_counts:[u64;3],
    /// Exact log P(labelled facts) at this call summed over documents, their labelled facts, and
    /// documents without a measurement at this call.
    pub labelled_log_p_sum:f64,pub labelled_facts:u64,pub gold_likelihood_unavailable_documents:u64,
    /// First and last calls only: documents measured at matched volume, the matched volume V
    /// summed over them (per document, the smaller of the two calls' distinct emitted raw facts)
    /// and the gold triples recovered by each call's V most probable distinct raw facts.
    pub matched_volume_documents:u64,pub matched_volume_facts:u64,pub matched_volume_true_positives:u64,
    /// Legal pooled facts of the readout, and the facts of the call's joint draws summed over
    /// trajectories (`StepStatistics::drawn_facts`).
    pub pooled_facts:u64,pub drawn_facts:u64,
    /// The expected-F1 decision summed over documents: chosen output size (before document
    /// constraints), its expected F1 under the pooled documents, and the realised judged-only F1 of
    /// the call's output (1 for an empty output on a document without gold triples).
    pub chosen_size_sum:u64,pub expected_f1_sum:f64,pub realised_f1_sum:f64,
    /// Every legal pooled fact by trajectory frequency in tenths, against its judgement.
    pub calibration:[CalibrationBin;CALIBRATION_BINS],
}
const CALIBRATION_BINS:usize=10;
/// Legal pooled facts of one frequency bin: emitted or not, judged right, wrong or mixed (alias
/// ambiguity), or unjudged (unknown endpoints or pair), with their frequency sum.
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
/// Names of `OutputStep::metrics`, in order.
const METRICS:[&str;6]=["judged_only_precision","recall","f1","labelled_log_p_per_fact","matched_volume_recall","exhaustive_precision"];
impl OutputStep {
    fn add(&mut self,other:&Self){
        macro_rules! sum {($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,slots,emitted_slots,distinct_raw_facts,right_slots,wrong_slots,mixed_slots,unjudged_slots,
            exhaustive_documents,labelled_log_p_sum,labelled_facts,gold_likelihood_unavailable_documents,
            matched_volume_documents,matched_volume_facts,matched_volume_true_positives,
            pooled_facts,drawn_facts,chosen_size_sum,expected_f1_sum,realised_f1_sum);
        for (a,b) in self.counts.iter_mut().zip(other.counts){*a+=b;}
        for (a,b) in self.exhaustive_counts.iter_mut().zip(other.exhaustive_counts){*a+=b;}
        for (a,b) in self.calibration.iter_mut().zip(&other.calibration){a.add(b);}
    }
    /// Mean exact log P(labelled facts) per labelled fact; `None` without labelled facts or with
    /// an unmeasured document.
    fn labelled_log_p(&self)->Option<f64>{
        (self.labelled_facts>0&&self.gold_likelihood_unavailable_documents==0).then(||self.labelled_log_p_sum/self.labelled_facts as f64)
    }
    /// `METRICS`: judged-only precision, recall and F1 over every document; the labelled-fact log
    /// probability; recall at matched volume (`None` unless every document of the step was
    /// measured at matched volume); precision over the exhaustive documents (`None` without one).
    fn metrics(&self)->[Option<f64>;6]{
        let [tp,fp,missed]=self.counts;
        let ratio=|n:u64,d:u64|if d==0{0.0}else{n as f64/d as f64};
        let matched=(self.documents>0&&self.matched_volume_documents==self.documents)
            .then(||ratio(self.matched_volume_true_positives,tp+missed));
        let [etp,efp,_]=self.exhaustive_counts;
        [Some(ratio(tp,tp+fp)),Some(ratio(tp,tp+missed)),Some(ratio(2*tp,2*tp+fp+missed)),self.labelled_log_p(),matched,
            (self.exhaustive_documents>0).then(||ratio(etp,etp+efp))]
    }
    fn report(&self)->Value{
        let metrics=self.metrics();
        let documents=self.documents.max(1) as f64;
        let calibration=self.calibration.iter().enumerate().map(|(bin,row)|{
            let judged=row.right+row.wrong+row.mixed;
            json!({"probability":[bin as f64/CALIBRATION_BINS as f64,(bin+1) as f64/CALIBRATION_BINS as f64],"counts":row,
                "mean_probability":(row.candidates>0).then(||row.probability_sum/row.candidates as f64),
                "judged":judged,"judged_right_fraction":(judged>0).then(||row.right as f64/judged as f64)})
        }).collect::<Vec<_>>();
        let mut row=json!({"step":self.step,"counts":self,
            "matched_volume_facts_per_document":metrics[4].map(|_|self.matched_volume_facts as f64/documents),
            "emitted_facts_per_document":self.emitted_slots as f64/documents,
            "distinct_raw_facts_per_document":self.distinct_raw_facts as f64/documents,
            "judged_emitted_facts":self.right_slots+self.wrong_slots+self.mixed_slots,"unjudged_emitted_facts":self.unjudged_slots,
            "pooled_facts_per_drawn_fact":(self.drawn_facts>0).then(||self.pooled_facts as f64/self.drawn_facts as f64),
            "chosen_size_per_document":self.chosen_size_sum as f64/documents,
            "expected_f1_per_document":self.expected_f1_sum/documents,"realised_f1_per_document":self.realised_f1_sum/documents,
            "calibration":calibration});
        for (name,value) in METRICS.into_iter().zip(metrics) {row[name]=json!(value);}
        row
    }
    fn add_gold_likelihood(&mut self,likelihood:Option<&DocumentGoldLikelihood>){
        match likelihood.and_then(|likelihood|likelihood.calls.iter().find(|row|row.call==self.step).map(|row|(likelihood,row))) {
            Some((likelihood,row)) if row.log_probability.is_finite()=>{
                self.labelled_log_p_sum=row.log_probability;self.labelled_facts=likelihood.labelled_facts as u64;
            }
            _=>self.gold_likelihood_unavailable_documents=1,
        }
    }
}
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct DiffusionDocument {
    pub id:String,pub record_sha256:String,pub source:String,pub exhaustive:bool,pub rows:Vec<FactRow>,pub steps:Vec<OutputStep>,
}
impl DiffusionDocument {
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig,
        likelihood:Option<&DocumentGoldLikelihood>)->Self{
        // Block decoding: the number of calls varies by document and trajectory; the last readout
        // is the document's final call (the most calls of any trajectory), checks are trajectory 0's.
        let calls=extraction.refinement.steps.len();
        let expected=(1..=calls).collect::<Vec<_>>();
        let checks=extraction.step_checks.iter().map(|row|row.step).collect::<Vec<_>>();
        assert!(!checks.is_empty()&&checks.len()<=calls&&checks==expected[..checks.len()],"missing actual diffusion call");
        assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),[1,calls],
            "missing first-call or last-call diffusion readout");
        assert_eq!(extraction.refinement.steps.iter().map(|row|row.step).collect::<Vec<_>>(),expected,"missing per-call diffusion statistics");
        let record=&example.record;
        let exhaustive=exhaustive_source(&record.source);
        let gold=example.gold.iter().filter(|g|g.label!=config.no_relation_label())
            .map(|g|[g.subject,g.object,g.label]).collect::<BTreeSet<_>>();
        let rated=example.candidate_pairs.iter().copied().collect::<BTreeSet<_>>();
        let mut result=Self{id:record.id.clone(),record_sha256:record.sha256(),source:record.source.clone(),exhaustive,..Default::default()};
        // Per readout: each distinct emitted raw fact with its frequency and the gold triples it
        // recovers; every legal pooled fact, emitted or not, enters the calibration table.
        let mut ranked=Vec::with_capacity(extraction.step_readouts.len());
        for readout in &extraction.step_readouts{
            let statistics=extraction.refinement.steps.iter().find(|row|row.step==readout.step);
            let mut summary=OutputStep{step:readout.step,documents:1,slots:extraction.output_diagnostics.queries,
                pooled_facts:readout.facts.len() as u64,drawn_facts:statistics.map_or(0,|row|row.drawn_facts),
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
            if exhaustive {summary.exhaustive_documents=1;summary.exhaustive_counts=summary.counts;}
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
/// with its frequency and the gold triples it recovers.
type RankedFacts=Vec<((usize,usize,usize,usize,usize),(f64,BTreeSet<[usize;3]>))>;

/// Documents with steps, grouped by canonical document hash.
fn clusters<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>)->Vec<Vec<&'a DiffusionDocument>>{
    let mut clusters=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for document in documents.into_iter().filter(|document|!document.steps.is_empty()){
        clusters.entry(&document.record_sha256).or_default().push(document);
    }
    clusters.into_values().collect()
}

/// The documents recall rests on (every measured document) and those precision rests on (the
/// exhaustively judged ones), by id.
fn document_lists(clusters:&[Vec<&DiffusionDocument>])->Value{
    let ids=|exhaustive_only:bool|clusters.iter().flatten().filter(|document|!exhaustive_only||document.exhaustive)
        .map(|document|document.id.as_str()).collect::<Vec<_>>();
    json!({"recall_documents":ids(false),"exhaustive_precision_documents":ids(true)})
}

/// Per-step totals; the labelled-fact log probability carries a canonical-document bootstrap interval.
fn step_table(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64)->Vec<Value>{
    let add=|totals:&mut BTreeMap<usize,OutputStep>,document:&DiffusionDocument|for step in &document.steps{
        totals.entry(step.step).or_insert_with(||OutputStep{step:step.step,..Default::default()}).add(step);
    };
    let mut totals=BTreeMap::new();
    for document in clusters.iter().flatten(){add(&mut totals,document);}
    let mut draws=totals.keys().map(|&step|(step,Vec::with_capacity(samples))).collect::<BTreeMap<_,_>>();
    let mut rng=StdRng::seed_from_u64(seed);
    for _ in 0..samples{
        let mut sample=BTreeMap::new();
        for _ in 0..clusters.len(){for document in &clusters[rng.random_range(0..clusters.len())]{add(&mut sample,document);}}
        for (step,total) in &sample{
            draws.get_mut(step).expect("resampled steps are observed").extend(total.labelled_log_p());
        }
    }
    totals.values().map(|total|{
        let mut row=total.report();
        let mut values=draws.remove(&total.step).expect("every observed step has draws");
        values.sort_by(f64::total_cmp);
        row["labelled_log_p_per_fact_ci95"]=if total.labelled_log_p().is_some()&&!values.is_empty()
            {json!([percentile(&values,0.025),percentile(&values,0.975)])}else{Value::Null};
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
            // A resample without the quantity has no difference.
            for (draw,(last,first)) in draws.iter_mut().zip(pair[1].metrics().into_iter().zip(pair[0].metrics())){
                if let (Some(last),Some(first))=(last,first){draw.push(last-first);}
            }
        }
        let mut differences=BTreeMap::new();
        for ((name,mut values),(last,first)) in METRICS.into_iter().zip(draws).zip(b.metrics().into_iter().zip(a.metrics())){
            values.sort_by(f64::total_cmp);
            differences.insert(name,match (last,first){
                (Some(last),Some(first)) if !values.is_empty()=>json!({"last_minus_first":last-first,
                    "ci95":[percentile(&values,0.025),percentile(&values,0.975)],"bootstrap_samples":values.len()}),
                _=>Value::Null,
            });
        }
        json!({"first_step":first,"last_step":last,"canonical_document_clusters":groups.len(),"differences":differences})
    });
    json!({"per_step":step_table(&clusters,samples,seed),"documents":document_lists(&clusters),
        "by_source":sources.into_iter().map(|(source,documents)|(source,step_table(&self::clusters(documents),samples,seed))).collect::<BTreeMap<_,_>>(),
        "paired_first_last":paired,"bootstrap":{"samples":samples,"seed":seed,"unit":"canonical document hash clusters; paired first/last draws; per-step labelled-fact log-probability intervals resample the same clusters"},
        "semantics":"D9: the first call reads the trajectories' first joint draws, the last call their final committed documents; both pool canonical facts with their trajectory frequency and emit the exact expected-F1 maximiser over the pooled documents under the same document constraints (intermediate calls are not read out); recall is over every measured document (documents.recall_documents); judged_only_precision counts only source-rated pairs; exhaustive_precision is over the exhaustively judged documents only (documents.exhaustive_precision_documents), where an emitted unlabelled fact is false; chosen_size_per_document is the expected-F1 output size before document constraints, expected_f1_per_document its expected F1 under the pooled documents and realised_f1_per_document the mean judged-only F1 of the call's output (1 for an empty output on a document without gold triples); labelled_log_p_per_fact is the exact log P(labelled facts as an ordered subsequence, no known negative) of trajectory 0's call over the labelled facts; calibration bins every legal pooled fact, emitted or not, by trajectory frequency in tenths against its judgement"})
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::train::production_loop::gold_likelihood::GoldCall;
    #[test]
    fn decision_and_calibration_are_reported_per_step_and_source_cpu(){
        let mut first=OutputStep{step:1,documents:1,chosen_size_sum:3,expected_f1_sum:0.4,realised_f1_sum:0.5,..Default::default()};
        first.calibration[9]=CalibrationBin{candidates:2,emitted:2,right:1,unjudged:1,probability_sum:1.9,..Default::default()};
        first.calibration[2]=CalibrationBin{candidates:1,wrong:1,probability_sum:0.25,..Default::default()};
        let last=OutputStep{step:12,chosen_size_sum:1,expected_f1_sum:0.6,realised_f1_sum:1.0,..first.clone()};
        let document=DiffusionDocument{id:"one".into(),record_sha256:"one".into(),source:"redfm".into(),exhaustive:false,rows:Vec::new(),steps:vec![first,last]};
        let other=DiffusionDocument{id:"two".into(),record_sha256:"two".into(),..document.clone()};
        let result=report([&document,&other],10,1);
        for table in [&result["per_step"],&result["by_source"]["redfm"]] {
            assert_eq!((table[0]["chosen_size_per_document"].as_f64(),table[1]["chosen_size_per_document"].as_f64()),(Some(3.0),Some(1.0)));
            assert_eq!((table[0]["expected_f1_per_document"].as_f64(),table[1]["expected_f1_per_document"].as_f64()),(Some(0.4),Some(0.6)));
            assert_eq!((table[0]["realised_f1_per_document"].as_f64(),table[1]["realised_f1_per_document"].as_f64()),(Some(0.5),Some(1.0)));
            let top=&table[0]["calibration"][9];
            assert_eq!((top["judged"].as_u64(),top["counts"]["unjudged"].as_u64(),top["counts"]["emitted"].as_u64()),(Some(2),Some(2),Some(4)),
                "judged and unjudged pooled facts are counted apart");
            assert_eq!((top["judged_right_fraction"].as_f64(),top["mean_probability"].as_f64()),(Some(1.0),Some(0.95)));
            assert_eq!(table[0]["calibration"][2]["judged_right_fraction"].as_f64(),Some(0.0),"an unemitted fact is judged too");
            assert!(table[0]["calibration"][0]["mean_probability"].is_null()&&table[0]["calibration"][0]["judged_right_fraction"].is_null());
            assert!(table[0]["exhaustive_precision"].is_null(),"no exhaustive document, no exhaustive precision");
        }
    }

    /// Recall rests on every document, exhaustive precision on the exhaustive ones only; both lists name them.
    #[test]
    fn recall_over_all_documents_and_precision_over_exhaustive_ones_name_their_documents_cpu(){
        let step=|counts:[u64;3],exhaustive:bool|OutputStep{step:12,documents:1,counts,
            exhaustive_documents:u64::from(exhaustive),exhaustive_counts:if exhaustive {counts} else {[0;3]},..Default::default()};
        let partial=DiffusionDocument{id:"partial".into(),record_sha256:"a".into(),source:"redfm".into(),exhaustive:false,
            rows:Vec::new(),steps:vec![step([1,3,1],false)]};
        let exhaustive=DiffusionDocument{id:"full".into(),record_sha256:"b".into(),source:"redocred".into(),exhaustive:true,
            rows:Vec::new(),steps:vec![step([2,2,0],true)]};
        let result=report([&partial,&exhaustive],10,1);
        let row=&result["per_step"][0];
        assert_eq!(row["recall"].as_f64(),Some(0.75));
        assert_eq!(row["exhaustive_precision"].as_f64(),Some(0.5));
        assert_eq!(row["judged_only_precision"].as_f64(),Some(3.0/8.0));
        assert_eq!(result["documents"],json!({"recall_documents":["partial","full"],"exhaustive_precision_documents":["full"]}));
    }

    #[test]
    fn paired_differences_keep_repeated_documents_together_and_missing_likelihood_explicit_cpu(){
        let first=OutputStep{step:1,documents:1,counts:[1,0,1],labelled_facts:2,labelled_log_p_sum:-4.0,..Default::default()};
        let last=OutputStep{step:12,counts:[2,0,0],labelled_log_p_sum:-2.0,..first.clone()};
        let document=DiffusionDocument{id:"same".into(),record_sha256:"same".into(),source:"redocred".into(),exhaustive:true,rows:Vec::new(),steps:vec![first,last]};
        let result=report([&document,&document],100,42);
        assert_eq!(result["paired_first_last"]["canonical_document_clusters"],1);
        assert_eq!(result["paired_first_last"]["differences"]["labelled_log_p_per_fact"]["last_minus_first"],1.0);
        assert_eq!(result["paired_first_last"]["differences"]["labelled_log_p_per_fact"]["ci95"],json!([1.0,1.0]));
        let mut unavailable=document.clone();unavailable.steps[1].gold_likelihood_unavailable_documents=1;
        assert!(report([&unavailable],100,42)["paired_first_last"]["differences"]["labelled_log_p_per_fact"].is_null());
        assert!(report(std::iter::empty(),100,42)["paired_first_last"].is_null());
        let mut empty=document.clone();empty.record_sha256="zero-target".into();
        for step in &mut empty.steps {step.labelled_facts=0;step.labelled_log_p_sum=0.0;}
        let mixed=report([&document,&empty],100,42);
        let likelihood=&mixed["paired_first_last"]["differences"]["labelled_log_p_per_fact"];
        assert_eq!(likelihood["ci95"],json!([1.0,1.0]));
        assert!(likelihood["bootstrap_samples"].as_u64().unwrap()<100);
        assert!(report([&empty],100,42)["paired_first_last"]["differences"]["labelled_log_p_per_fact"].is_null());
    }

    #[test]
    fn a_call_reads_its_own_measurement_or_is_unavailable_cpu(){
        let likelihood=DocumentGoldLikelihood{labelled_facts:2,absent_sets:0,exhaustive:false,calls:vec![
            GoldCall{call:1,log_probability:-3.0,positions:vec![0,4],revealed_fields:0,..GoldCall::default()},
            GoldCall{call:12,log_probability:f64::NEG_INFINITY,positions:Vec::new(),revealed_fields:40,..GoldCall::default()}]};
        let measure=|step:usize|{let mut row=OutputStep{step,documents:1,..Default::default()};row.add_gold_likelihood(Some(&likelihood));row};
        assert_eq!(measure(1).labelled_log_p(),Some(-1.5));
        assert_eq!(measure(12).gold_likelihood_unavailable_documents,1,"an impossible event is reported, not averaged");
        assert_eq!(measure(5).gold_likelihood_unavailable_documents,1);
    }
}
