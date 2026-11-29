//! The first and the last call side by side (D9), with the native referee's exact rated-pair
//! semantics: recall over every measured document; precision separately over the exhaustively
//! judged documents (the only ones where an unlabelled emitted fact is known false), each with
//! the list of documents it rests on. Beside it, the growth-free pair: the first call from which
//! trajectory zero opened no more slots against the terminal call.
use std::collections::{BTreeMap,BTreeSet};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::{Extraction,StepReadout},train::production_data::ProductionExample};
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldCall};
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
#[serde(default)]
pub(super) struct OutputStep {
    pub step:usize,pub documents:u64,pub slots:u64,pub emitted_slots:u64,pub distinct_raw_facts:u64,
    pub right_slots:u64,pub wrong_slots:u64,pub mixed_slots:u64,pub unjudged_slots:u64,
    /// Judged-only [true positives, false positives, missed] over every document.
    pub counts:[u64;3],
    /// The same counts over the exhaustively judged documents only, and their number.
    pub exhaustive_documents:u64,pub exhaustive_counts:[u64;3],
    pub failed_documents:u64,pub completed_ms:f64,
    pub distinct_predicted_entity_facts:u64,pub duplicate_entity_facts:u64,
    pub trusted_exact_counts:u64,pub trusted_absolute_error_sum:u64,pub trusted_available_predictions:u64,
    pub reference_targets:u64,pub rematched_assigned:u64,pub rematched_log_p_sum:f64,pub rematched_moved_targets:u64,
    /// The same facts at the slots of the detached cost matching (training's placement before
    /// H120), so reports saved under it stay comparable.
    pub cost_matched_assigned:u64,pub cost_matched_log_p_sum:f64,
    /// Exact log P(labelled facts) at this call summed over documents, their labelled facts, and
    /// documents without a measurement at this call.
    pub labelled_log_p_sum:f64,pub labelled_facts:u64,pub gold_likelihood_unavailable_documents:u64,
    /// The call of trajectory zero whose state gave this row's gold log P; it can precede the
    /// pooled readout's call when trajectory zero stopped earlier. Unset on summed rows.
    pub gold_call:Option<usize>,
    pub reveal_targets:u64,pub reveal_probability_sum:[f64;5],pub reveal_max_normalization_error:f64,
    pub wrong_soft_relation_inputs:u64,pub recovered_soft_relation_inputs:u64,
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
const METRICS:[&str;12]=["judged_only_precision","recall","f1","fixed_target_gold_log_p","matched_volume_recall",
    "exhaustive_precision","rematched_gold_log_p","trusted_exact_count_accuracy","trusted_mean_absolute_count_error",
    "fixed_assignment_coverage","rematched_assignment_coverage","cost_matched_gold_log_p"];
/// F1 of judged counts. Nothing predicted and nothing to find is a perfect answer.
fn f1(tp:u64,fp:u64,missed:u64)->f64 {
    if 2*tp+fp+missed==0 {1.0} else {2.0*tp as f64/(2*tp+fp+missed) as f64}
}
impl OutputStep {
    fn add(&mut self,other:&Self){
        macro_rules! sum {($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,slots,emitted_slots,distinct_raw_facts,right_slots,wrong_slots,mixed_slots,unjudged_slots,
            exhaustive_documents,labelled_log_p_sum,labelled_facts,gold_likelihood_unavailable_documents,
            failed_documents,completed_ms,distinct_predicted_entity_facts,duplicate_entity_facts,trusted_exact_counts,trusted_absolute_error_sum,
            trusted_available_predictions,reference_targets,rematched_assigned,rematched_log_p_sum,rematched_moved_targets,
            cost_matched_assigned,cost_matched_log_p_sum,
            reveal_targets,wrong_soft_relation_inputs,recovered_soft_relation_inputs,
            matched_volume_documents,matched_volume_facts,matched_volume_true_positives,
            pooled_facts,drawn_facts,chosen_size_sum,expected_f1_sum,realised_f1_sum);
        for (a,b) in self.counts.iter_mut().zip(other.counts){*a+=b;}
        for (a,b) in self.exhaustive_counts.iter_mut().zip(other.exhaustive_counts){*a+=b;}
        for (a,b) in self.calibration.iter_mut().zip(&other.calibration){a.add(b);}
        for (a,b) in self.reveal_probability_sum.iter_mut().zip(other.reveal_probability_sum){*a+=b;}
        self.reveal_max_normalization_error=self.reveal_max_normalization_error.max(other.reveal_max_normalization_error);
    }
    /// Mean exact log P of an assigned fact's alias event, unavailable if the
    /// denominator is zero or the sum is not finite.
    fn labelled_log_p(&self)->Option<f64>{
        (self.labelled_facts>0&&self.labelled_log_p_sum.is_finite()).then(||self.labelled_log_p_sum/self.labelled_facts as f64)
    }
    /// `METRICS`: judged-only precision, recall and F1 over every document; the labelled-fact log
    /// probability; recall at matched volume (`None` unless every document of the step was
    /// measured at matched volume); precision over the exhaustive documents (`None` without one);
    /// last, the labelled-fact log probability at the cost-matched slots.
    fn metrics(&self)->[Option<f64>;METRICS.len()]{
        let [tp,fp,missed]=self.counts;
        let ratio=|n:u64,d:u64|if d==0{0.0}else{n as f64/d as f64};
        let matched=(self.documents>0&&self.matched_volume_documents==self.documents)
            .then(||ratio(self.matched_volume_true_positives,tp+missed));
        let [etp,efp,_]=self.exhaustive_counts;
        [Some(ratio(tp,tp+fp)),Some(ratio(tp,tp+missed)),Some(f1(tp,fp,missed)),self.labelled_log_p(),matched,
            (self.exhaustive_documents>0).then(||ratio(etp,etp+efp)),
            (self.rematched_assigned>0&&self.rematched_log_p_sum.is_finite()).then(||self.rematched_log_p_sum/self.rematched_assigned as f64),
            (self.exhaustive_documents>0).then(||self.trusted_exact_counts as f64/self.exhaustive_documents as f64),
            (self.trusted_available_predictions>0).then(||self.trusted_absolute_error_sum as f64/self.trusted_available_predictions as f64),
            (self.reference_targets>0).then(||ratio(self.labelled_facts,self.reference_targets)),
            (self.reference_targets>0).then(||ratio(self.rematched_assigned,self.reference_targets)),
            (self.cost_matched_assigned>0&&self.cost_matched_log_p_sum.is_finite()).then(||self.cost_matched_log_p_sum/self.cost_matched_assigned as f64)]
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
            "fixed_hidden_relation_probe":{"targets":self.reveal_targets,
                "mean_p_after_each_endpoint_reveal":self.reveal_probability_sum.map(|sum|(self.reveal_targets>0).then(||sum/self.reveal_targets as f64)),
                "maximum_normalization_error":(self.reveal_targets>0).then_some(self.reveal_max_normalization_error),
                "wrong_soft_relation_inputs":self.wrong_soft_relation_inputs,
                "gold_unique_argmax_without_extra_reveals":self.recovered_soft_relation_inputs},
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
    fn add_gold_likelihood(&mut self,row:Option<&GoldCall>){
        match row {
            Some(row)=>{
                self.gold_call=Some(row.call);
                self.labelled_log_p_sum=row.fixed_log_p_sum;self.labelled_facts=row.fixed_assigned as u64;
                self.rematched_assigned=row.rematched_assigned as u64;self.rematched_log_p_sum=row.rematched_log_p_sum;
                self.rematched_moved_targets=row.rematched_moved_targets as u64;
                self.cost_matched_assigned=row.cost_matched_assigned as u64;self.cost_matched_log_p_sum=row.cost_matched_log_p_sum;
                for target in &row.targets{
                    let Some(curve)=target.relation_reveal else{continue};
                    self.reveal_targets+=1;
                    for (sum,point) in self.reveal_probability_sum.iter_mut().zip(curve){
                        *sum+=point.gold_probability;
                        self.reveal_max_normalization_error=self.reveal_max_normalization_error.max((point.normalized_mass-1.).abs());
                    }
                    if target.input_soft_relation_argmax.is_some_and(|r|r!=target.entity_triple[2]){
                        self.wrong_soft_relation_inputs+=1;self.recovered_soft_relation_inputs+=u64::from(curve[0].gold_is_unique_maximum);
                    }
                }
            }
            _=>self.gold_likelihood_unavailable_documents=1,
        }
    }
}
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
#[serde(default)]
pub(super) struct DiffusionDocument {
    pub id:String,pub record_sha256:String,pub source:String,pub exhaustive:bool,pub rows:Vec<FactRow>,pub steps:Vec<OutputStep>,
    pub termination:Option<crate::extract::ExtractionExit>,pub elapsed_ms:f64,pub trusted_count:Option<u64>,
    pub missed_without_readout:Option<u64>,
    pub pressure:Vec<super::pressure::PressureScore>,
    /// The growth-free readout and the terminal readout, both with gold facts placed at the
    /// growth-free call; empty when trajectory zero's last call still opened slots.
    pub settled_steps:Vec<OutputStep>,
    /// Calls the document ran, and over every trajectory the calls that opened slots and of
    /// those the calls that opened exactly one.
    pub calls:usize,pub opening_calls:u64,pub single_opening_calls:u64,
    /// Per pre-opening decision step, the mean over trajectories of the answer's expected correct
    /// count (H098): the curve the futility condition reads.
    pub answer_expected:Vec<(usize,f64)>,
}
/// Calls run, calls that opened slots and calls that opened exactly one, over all trajectories.
fn growth(refinement:&crate::extract::RefinementDiagnostics)->(usize,u64,u64){
    let traces=refinement.steps.iter().flat_map(|step|&step.pressure);
    let opening=traces.clone().filter(|trace|trace.executed_openings>0).count() as u64;
    let single=traces.filter(|trace|trace.executed_openings==1).count() as u64;
    (refinement.steps.len(),opening,single)
}
impl DiffusionDocument {
    pub fn failed(example:&ProductionExample,config:&RelationExtractorConfig,reason:crate::extract::ExtractionExit,elapsed_ms:f64,
        refinement:&crate::extract::RefinementDiagnostics)->Result<Self,String>{
        let references=super::modes::reference_facts(example,config).len() as u64;
        let (calls,opening_calls,single_opening_calls)=growth(refinement);
        Ok(Self{id:example.record.id.clone(),record_sha256:example.record.sha256(),source:example.record.source.clone(),
            exhaustive:example.trusted_facts.is_some(),trusted_count:example.trusted_facts.is_some().then_some(references),
            termination:Some(reason),elapsed_ms,pressure:super::pressure::score(example,refinement,config)?,
            missed_without_readout:Some(references),calls,opening_calls,single_opening_calls,..Default::default()})
    }
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig,
        likelihood:Option<&DocumentGoldLikelihood>)->Result<Self,String>{
        let readouts=&extraction.step_readouts;
        assert!(!readouts.is_empty()&&readouts.windows(2).all(|w|w[0].step<w[1].step),"expected distinct ordered legal readouts");
        let record=&example.record;
        let record_sha256=record.sha256();
        let exhaustive=example.trusted_facts.is_some();
        let gold=super::modes::reference_facts(example,config);
        let trusted_count=exhaustive.then_some(gold.len() as u64);
        let rated=example.candidate_pairs.iter().copied().collect::<BTreeSet<_>>();
        // One readout: each distinct emitted raw fact with its frequency and the gold triples it
        // recovers; every legal pooled fact, emitted or not, enters the calibration table.
        let score=|readout:&StepReadout,frame:Option<&GoldCall>|->Result<(OutputStep,Vec<FactRow>,RankedFacts),String>{
            let statistics=extraction.refinement.steps.iter().find(|row|row.step==readout.step);
            let distinct=readout.predictions.iter().collect::<BTreeSet<_>>().len() as u64;
            let mut summary=OutputStep{step:readout.step,documents:1,completed_ms:readout.completed_ms,reference_targets:gold.len() as u64,
                distinct_predicted_entity_facts:distinct,duplicate_entity_facts:readout.predictions.len() as u64-distinct,
                slots:statistics.map_or(0,|s|s.preopening_slots+s.openings),
                pooled_facts:readout.facts.len() as u64,drawn_facts:statistics.map_or(0,|row|row.drawn_facts),
                chosen_size_sum:readout.chosen_size as u64,expected_f1_sum:readout.expected_f1,..Default::default()};
            let mut rows=Vec::new();
            let mut raw=BTreeMap::<_,(f64,BTreeSet<[usize;3]>)>::new();let mut predicted=BTreeSet::new();
            let mut linked_mapped=BTreeMap::new();
            let mut emitted=readout.predictions.iter();
            for fact in &readout.facts{
                let (Some(s),Some(o))=(fact.subject_span,fact.object_span)else{continue};
                let label=crate::schema_domain::native_label_index(config,&example.output_schema,&fact.predicate_id)
                    .expect("step fact belongs to validated native schema");
                if label==config.no_relation_label(){continue;}
                let linked=if fact.emitted{
                    let triple=emitted.next().ok_or("emitted fact missing its linked tuple")?;
                    if triple[1]!=fact.predicate_id{return Err("linked tuple order differs from legal fact report".into());}
                    Some(triple)
                }else{None};
                let mapped=|span:(usize,usize),axis:usize|{
                    if extraction.mode==crate::extract::ExtractionMode::ProvidedEntities && let Some(triple)=linked{
                        triple[axis].strip_prefix('e').and_then(|id|id.parse::<usize>().ok()).filter(|&i|i<record.entities.len()).into_iter().collect()
                    }else{exact_entity_matches(record,std::iter::once(span))}
                };
                let subjects=mapped((s.start(),s.end()),0);let objects=mapped((o.start(),o.end()),2);
                let unmapped=subjects.is_empty()||objects.is_empty();
                if exhaustive && let Some(key)=linked{*linked_mapped.entry(key).or_insert(false)|=!unmapped;}
                let mut right=BTreeSet::new();let mut wrong=BTreeSet::new();
                for &subject in &subjects{for &object in &objects{
                    if exhaustive || (rated.contains(&(subject,object))&&record.relation_judgement(subject,object,&fact.predicate_id).is_some()){
                        let triple=[subject,object,label];
                        if gold.contains(&triple){right.insert(triple);}else{wrong.insert(triple);}
                    }
                }}
                let bin=&mut summary.calibration[((fact.fact_probability*CALIBRATION_BINS as f64) as usize).min(CALIBRATION_BINS-1)];
                bin.candidates+=1;bin.emitted+=u64::from(fact.emitted);bin.probability_sum+=fact.fact_probability;
                let judgement=match (!right.is_empty(),!wrong.is_empty()||(exhaustive&&unmapped)){
                    (true,false)=>{bin.right+=1;"right"},(false,true)=>{bin.wrong+=1;"wrong"},
                    (true,true)=>{bin.mixed+=1;"mixed"},(false,false)=>{bin.unjudged+=1;"unjudged"},
                };
                if !fact.emitted{continue;}
                *match judgement {"right"=>&mut summary.right_slots,"wrong"=>&mut summary.wrong_slots,"mixed"=>&mut summary.mixed_slots,_=>&mut summary.unjudged_slots}+=1;
                predicted.extend(right.iter().chain(&wrong).copied());
                let entry=raw.entry((s.start(),s.end(),label,o.start(),o.end())).or_insert((fact.fact_probability,BTreeSet::new()));
                entry.0=entry.0.max(fact.fact_probability);entry.1.extend(right.iter().copied());
                summary.emitted_slots+=1;
                rows.push(FactRow{source:record.source.clone(),language:record.language.clone(),document:record.id.clone(),
                    record_sha256:record_sha256.clone(),slot:fact.query,step:readout.step,
                    subject:[s.start(),s.end()],predicate_id:fact.predicate_id.clone(),object:[o.start(),o.end()],
                    fact_probability:fact.fact_probability,judgement:judgement.into(),
                    judged_right:right.into_iter().collect(),judged_wrong:wrong.into_iter().collect()});
            }
            if emitted.next().is_some(){return Err("linked tuple lacks emitted legal fact".into());}
            summary.distinct_raw_facts=raw.len() as u64;
            let [tp,fp,missed]=[predicted.intersection(&gold).count() as u64,
                predicted.difference(&gold).count() as u64+linked_mapped.values().filter(|mapped|!**mapped).count() as u64,
                gold.difference(&predicted).count() as u64];
            summary.counts=[tp,fp,missed];
            if let Some(count)=trusted_count {
                summary.exhaustive_documents=1;summary.exhaustive_counts=summary.counts;
                summary.trusted_exact_counts=u64::from(distinct==count);summary.trusted_available_predictions=1;
                summary.trusted_absolute_error_sum=distinct.abs_diff(count);
            }
            summary.realised_f1_sum=f1(tp,fp,missed);
            summary.add_gold_likelihood(frame);
            let mut facts=raw.into_iter().collect::<Vec<_>>();
            facts.sort_by(|(a_key,(a,_)),(b_key,(b,_))|b.total_cmp(a).then_with(||a_key.cmp(b_key)));
            Ok((summary,rows,facts))
        };
        let (calls,opening_calls,single_opening_calls)=growth(&extraction.refinement);
        let mut result=Self{id:record.id.clone(),record_sha256:record_sha256.clone(),source:record.source.clone(),exhaustive,
            trusted_count,termination:Some(extraction.termination),calls,opening_calls,single_opening_calls,
            elapsed_ms:extraction.elapsed_ms,pressure:super::pressure::score(example,&extraction.refinement,config)?,..Default::default()};
        let mut ranked=Vec::with_capacity(readouts.len());
        for readout in readouts{
            // Simplification X29 (D9 measurement boundary): fixed/rematched logPs sum assigned
            // gold facts, not the joint pooled output; trajectory zero supplies the frame and may
            // have stopped before the pooled terminal readout.
            // Trajectory zero may have stopped before the last pooled legal readout.
            let frame=likelihood.and_then(|run|if readout.step==readouts[0].step{run.calls.first()}else{run.calls.last()});
            let (summary,rows,facts)=score(readout,frame)?;
            result.steps.push(summary);result.rows.extend(rows);ranked.push(facts);
        }
        matched_volume(&mut result.steps,&ranked);
        result.answer_expected=extraction.refinement.steps.iter().filter(|step|!step.pressure.is_empty())
            .map(|step|(step.step,step.pressure.iter().map(|trace|trace.answer_expected).sum::<f64>()/step.pressure.len() as f64)).collect();
        if let Some(settled)=&extraction.settled_readout {
            let calls=likelihood.map(|run|run.settled_calls.as_slice());
            let terminal=readouts.last().expect("a completed extraction has a terminal readout");
            let mut pair=Vec::with_capacity(2);let mut pair_ranked=Vec::with_capacity(2);
            for (readout,frame) in [(settled,calls.and_then(<[_]>::first)),(terminal,calls.and_then(<[_]>::last))] {
                let (summary,_,facts)=score(readout,frame)?;
                pair.push(summary);pair_ranked.push(facts);
            }
            matched_volume(&mut pair,&pair_ranked);
            result.settled_steps=pair;
        }
        Ok(result)
    }
}

/// Recall at matched volume (D9): each of the pair's two readouts keeps its V most probable
/// distinct raw facts, V the smaller of the two readouts' distinct emitted facts.
fn matched_volume(steps:&mut [OutputStep],ranked:&[RankedFacts]){
    let (Some(first),Some(last))=(ranked.first(),ranked.last()) else{return};
    let volume=first.len().min(last.len());
    let recovered=|facts:&RankedFacts|facts.iter().take(volume).flat_map(|(_,(_,right))|right.iter().copied())
        .collect::<BTreeSet<_>>().len() as u64;
    let count=steps.len();
    for (index,true_positives) in [(0,recovered(first)),(count-1,recovered(last))] {
        let step=&mut steps[index];
        (step.matched_volume_documents,step.matched_volume_facts,step.matched_volume_true_positives)=(1,volume as u64,true_positives);
    }
}
/// One call's distinct emitted raw facts `(subject, label, object)`, most probable first, each
/// with its frequency and the gold triples it recovers.
type RankedFacts=Vec<((usize,usize,usize,usize,usize),(f64,BTreeSet<[usize;3]>))>;

/// Documents with steps, grouped by canonical document hash.
fn clusters<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>)->Vec<Vec<&'a DiffusionDocument>>{
    let mut clusters=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for document in documents.into_iter().filter(|document|!document.steps.is_empty()||document.missed_without_readout.is_some()){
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
    let without=clusters.iter().flatten().filter_map(|document|document.missed_without_readout).collect::<Vec<_>>();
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
        // Observed calls only: these documents have no call to count, so no row includes them.
        row["documents_without_readout"]=json!(without.len());
        row["missed_without_readout"]=json!(without.iter().sum::<u64>());
        let mut values=draws.remove(&total.step).expect("every observed step has draws");
        values.sort_by(f64::total_cmp);
        row["labelled_log_p_per_fact_ci95"]=if total.labelled_log_p().is_some()&&!values.is_empty()
            {json!([percentile(&values,0.025),percentile(&values,0.975)])}else{Value::Null};
        row
    }).collect()
}

/// Both roles of a document without a legal readout: every reference missed, no count credit.
fn without_readout(document:&DiffusionDocument)->Option<[OutputStep;2]>{
    document.missed_without_readout.map(|missed|{
        let mut row=OutputStep{documents:1,failed_documents:1,reference_targets:missed,
            counts:[0,0,missed],gold_likelihood_unavailable_documents:1,..Default::default()};
        if document.exhaustive{row.exhaustive_documents=1;row.exhaustive_counts=row.counts;}
        [row.clone(),row]
    })
}

/// First and terminal readouts. A lone completed call serves both roles on its own document.
fn first_terminal(document:&DiffusionDocument)->Option<[OutputStep;2]>{
    without_readout(document).or_else(||Some([document.steps.first()?.clone(),document.steps.last()?.clone()]))
}

/// The readout at the best pass and the terminal readout (H098, R2). The best pass is the decision
/// step with the largest mean answer expected-correct count (the earliest on ties); its answer is the
/// state that decision read, i.e. the readout of the previous call (the first readout for the first
/// decision). Reported only: the extraction returns the terminal readout.
fn best_terminal(document:&DiffusionDocument)->Option<[OutputStep;2]>{
    without_readout(document).or_else(||{
        let best=document.answer_expected.iter().fold(None::<(usize,f64)>,|best,&(step,value)|match best {Some((_,b)) if b>=value=>best,_=>Some((step,value))})?.0;
        let readout=document.steps.iter().rev().find(|row|row.step<best).or(document.steps.first())?;
        Some([readout.clone(),document.steps.last()?.clone()])
    })
}

/// Per document: termination, calls, the answer expected-correct curve, the best decision step and
/// the judged counts of the best-pass and terminal readouts; capacity and call-cap endings are
/// listed as "answer kept rising" (H098, R2).
fn futility_documents(clusters:&[Vec<&DiffusionDocument>])->Value{
    let rows=clusters.iter().flatten().map(|document|{
        let pair=best_terminal(document);
        let best=document.answer_expected.iter().fold(None::<(usize,f64)>,|best,&(step,value)|match best {Some((_,b)) if b>=value=>best,_=>Some((step,value))});
        json!({"id":document.id,"termination":document.termination,"calls":document.calls,
            "answer_kept_rising":matches!(document.termination,Some(crate::extract::ExtractionExit::Capacity|crate::extract::ExtractionExit::CallCap)),
            "answer_expected":document.answer_expected,"best_decision_step":best.map(|b|b.0),"best_answer_expected":best.map(|b|b.1),
            "best_readout_step":pair.as_ref().map(|p|p[0].step),"best_counts":pair.as_ref().map(|p|p[0].counts),
            "terminal_readout_step":pair.as_ref().map(|p|p[1].step),"terminal_counts":pair.as_ref().map(|p|p[1].counts)})
    }).collect::<Vec<_>>();
    json!({"documents":rows,"answer_kept_rising":clusters.iter().flatten().filter(|d|matches!(d.termination,Some(crate::extract::ExtractionExit::Capacity|crate::extract::ExtractionExit::CallCap))).map(|d|d.id.as_str()).collect::<Vec<_>>()})
}

/// Growth-free and terminal readouts; none when trajectory zero's last call still opened slots.
fn settled_terminal(document:&DiffusionDocument)->Option<[OutputStep;2]>{
    without_readout(document).or_else(||match document.settled_steps.as_slice() {
        [settled,terminal]=>Some([settled.clone(),terminal.clone()]),_=>None,
    })
}

/// Paired roles over canonical-document clusters, with bootstrap intervals; documents whose
/// roles are undefined are left out and counted.
fn paired(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64,names:[&str;2],
    endpoints:fn(&DiffusionDocument)->Option<[OutputStep;2]>)->Value{
    let mut left_out=0;
    let grouped=clusters.iter().filter_map(|cluster|{
        let mut roles=[OutputStep::default(),OutputStep::default()];
        let mut included=false;
        for document in cluster {
            let Some(rows)=endpoints(document) else{left_out+=1;continue};
            for (total,row) in roles.iter_mut().zip(rows){total.add(&row);}
            included=true;
        }
        included.then_some(roles)
    }).collect::<Vec<_>>();
    if grouped.is_empty(){return Value::Null;}
    let mut total=[OutputStep::default(),OutputStep::default()];
    for group in &grouped {for (a,b) in total.iter_mut().zip(group){a.add(b);}}
    let mut rng=StdRng::seed_from_u64(seed);
    let mut draws:[[Vec<f64>;METRICS.len()];3]=std::array::from_fn(|_|std::array::from_fn(|_|Vec::with_capacity(samples)));
    for _ in 0..samples{
        let mut sample=[OutputStep::default(),OutputStep::default()];
        for _ in &grouped{
            let draw=&grouped[rng.random_range(0..grouped.len())];
            for (a,b) in sample.iter_mut().zip(draw){a.add(b);}
        }
        for (i,(a,b)) in sample[0].metrics().into_iter().zip(sample[1].metrics()).enumerate(){
            draws[0][i].extend(a);draws[1][i].extend(b);
            if let Some((a,b))=a.zip(b){draws[2][i].push(b-a);}
        }
    }
    let interval=|values:&mut Vec<f64>|{
        values.sort_by(f64::total_cmp);
        (!values.is_empty()).then(||[percentile(values,0.025),percentile(values,0.975)])
    };
    let mut roles=total.each_ref().map(OutputStep::report);
    for (index,row) in roles.iter_mut().enumerate(){
        row.as_object_mut().unwrap().remove("step");row["counts"].as_object_mut().unwrap().remove("step");
        for (i,key) in METRICS.iter().enumerate(){row[format!("{key}_ci95")]=json!(interval(&mut draws[index][i]));}
    }
    let mut differences=BTreeMap::new();
    for (i,(a,b)) in total[0].metrics().into_iter().zip(total[1].metrics()).enumerate(){
        differences.insert(METRICS[i],a.zip(b).map(|(a,b)|json!({"last_minus_first":b-a,
            "ci95":interval(&mut draws[2][i]),"bootstrap_samples":draws[2][i].len()})));
    }
    let [first,last]=roles;
    json!({names[0]:first,names[1]:last,"canonical_document_clusters":grouped.len(),"documents_left_out":left_out,"differences":differences})
}

/// The D9 first/terminal pair with its pre-opening pressure summary.
fn paired_first_last(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64)->Value{
    let mut pair=paired(clusters,samples,seed,["first","terminal"],first_terminal);
    if let Some(object)=pair.as_object_mut(){object.insert("pressure".into(),super::pressure::report(clusters,samples,seed));}
    pair
}

pub(super) fn report<'a>(documents:impl IntoIterator<Item=&'a DiffusionDocument>,samples:usize,seed:u64)->Value{
    let clusters=clusters(documents);
    let mut sources=BTreeMap::<&str,Vec<&DiffusionDocument>>::new();
    for source in ["redfm","sredfm","redocred","klue","webred"]{sources.insert(source,vec![]);}
    for document in clusters.iter().flatten(){sources.entry(&document.source).or_default().push(document);}
    let by_source=sources.iter().map(|(&source,docs)|(source,paired_first_last(&self::clusters(docs.iter().copied()),samples,seed))).collect::<BTreeMap<_,_>>();
    let trusted_intersection=sources.iter().map(|(&source,docs)|{
        let records=docs.iter().filter(|doc|doc.exhaustive).map(|doc|(&doc.record_sha256,doc.trusted_count)).collect::<Vec<_>>();
        (source,json!({"rows":records.len(),"canonical_documents":records.iter().map(|(hash,_)|hash).collect::<BTreeSet<_>>().len(),"record_hashes_and_counts":records}))
    }).collect::<BTreeMap<_,_>>();
    let documents=clusters.iter().flatten().collect::<Vec<_>>();
    let opening=documents.iter().map(|doc|doc.opening_calls).sum::<u64>();
    let single=documents.iter().map(|doc|doc.single_opening_calls).sum::<u64>();
    let growth=json!({
        "calls_by_trusted_count":documents.iter().filter_map(|doc|doc.trusted_count.map(|count|[count,doc.calls as u64])).collect::<Vec<_>>(),
        "mean_calls":(!documents.is_empty()).then(||documents.iter().map(|doc|doc.calls as f64).sum::<f64>()/documents.len() as f64),
        "opening_calls":opening,"single_opening_calls":single,
        "single_opening_share":(opening>0).then(||single as f64/opening as f64)});
    json!({"per_step":step_table(&clusters,samples,seed),"documents":document_lists(&clusters),"by_source":by_source,"trusted_intersection":trusted_intersection,
        "growth":growth,
        "paired_first_last":paired_first_last(&clusters,samples,seed),
        "paired_settled_terminal":paired(&clusters,samples,seed,["settled","terminal"],settled_terminal),
        "paired_best_terminal":paired(&clusters,samples,seed,["best","terminal"],best_terminal),
        "futility":futility_documents(&clusters),
        "bootstrap":{"samples":samples,"seed":seed,"unit":"canonical document hash; paired first and own terminal readouts"},
        "semantics":"Per-step rows describe observed calls only. First/terminal comparisons retain every document. The settled/terminal pair compares the first call from which trajectory zero opened no more slots with the terminal call, gold facts placed at the settled call; documents whose trajectory zero still opened slots at its last call are left out and counted. Missing legal readout counts all references as missed, gives no exact-count credit and no absolute count error. Predicted count is distinct label-free linked triples including unjudged predictions; count denominators require record-level trusted references. Fixed and rematched likelihoods are per assigned fact only, not joint final-list probabilities."})
}

/// The report keys that carry the gold likelihood (D9): the per-call measurement and its sums,
/// the fixed-hidden relation probe, and the likelihood metrics with their intervals.
const GOLD_KEYS:[&str;17]=["labelled_log_p_sum","labelled_facts","gold_likelihood_unavailable_documents","gold_call",
    "rematched_assigned","rematched_log_p_sum","rematched_moved_targets","cost_matched_assigned","cost_matched_log_p_sum",
    "reveal_targets","reveal_probability_sum",
    "reveal_max_normalization_error","wrong_soft_relation_inputs","recovered_soft_relation_inputs",
    "fixed_hidden_relation_probe","labelled_log_p_per_fact_ci95","gold_likelihood"];
const GOLD_METRICS:[&str;5]=["fixed_target_gold_log_p","rematched_gold_log_p","fixed_assignment_coverage","rematched_assignment_coverage",
    "cost_matched_gold_log_p"];
/// Remove every gold-likelihood key from a report made without the measurement (eval_modes
/// `--gold-likelihood off`), so no unmeasured likelihood reads as a number or a blank.
pub(crate) fn omit_gold_likelihood(value:&mut Value){
    match value {
        Value::Object(map)=>{
            map.retain(|key,_|!GOLD_KEYS.contains(&key.as_str())
                &&!GOLD_METRICS.iter().any(|metric|key==metric||key.strip_prefix(metric).is_some_and(|rest|rest.starts_with('_'))));
            map.values_mut().for_each(omit_gold_likelihood);
        },
        Value::Array(values)=>values.iter_mut().for_each(omit_gold_likelihood),
        _=>{},
    }
}
/// One document's scored diffusion row, its one-document report and its loss stages, as
/// eval_modes builds them (the gold-likelihood option test).
#[cfg(test)]
pub(crate) fn document_reports(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig,
    likelihood:Option<DocumentGoldLikelihood>)->Value{
    let document=DiffusionDocument::from_extraction(example,extraction,config,likelihood.as_ref()).unwrap();
    let loss=super::loss_stages::LossDocument::from_extraction(example,extraction,config,likelihood);
    json!({"document":document,"report":report([&document],100,42),"loss_stages":super::loss_stages::report(&[loss])})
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
        let document=DiffusionDocument{id:"one".into(),record_sha256:"one".into(),source:"redfm".into(),steps:vec![first,last],..Default::default()};
        let other=DiffusionDocument{id:"two".into(),record_sha256:"two".into(),..document.clone()};
        let result=report([&document,&other],10,1);
        let source=&result["by_source"]["redfm"];
        for table in [&result["per_step"],&json!([source["first"],source["terminal"]])] {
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
            steps:vec![step([1,3,1],false)],..Default::default()};
        let exhaustive=DiffusionDocument{id:"full".into(),record_sha256:"b".into(),source:"redocred".into(),exhaustive:true,
            steps:vec![step([2,2,0],true)],..Default::default()};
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
        let document=DiffusionDocument{id:"same".into(),record_sha256:"same".into(),source:"redocred".into(),exhaustive:true,steps:vec![first,last],..Default::default()};
        let result=report([&document,&document],100,42);
        assert_eq!(result["paired_first_last"]["canonical_document_clusters"],1);
        assert_eq!(result["paired_first_last"]["differences"]["fixed_target_gold_log_p"]["last_minus_first"],1.0);
        assert_eq!(result["paired_first_last"]["differences"]["fixed_target_gold_log_p"]["ci95"],json!([1.0,1.0]));
        let mut unavailable=document.clone();unavailable.steps[1].labelled_facts=0;
        assert!(report([&unavailable],100,42)["paired_first_last"]["differences"]["fixed_target_gold_log_p"].is_null());
        assert!(report(std::iter::empty(),100,42)["paired_first_last"].is_null());
        let mut empty=document.clone();empty.record_sha256="zero-target".into();
        for step in &mut empty.steps {step.labelled_facts=0;step.labelled_log_p_sum=0.0;}
        let mixed=report([&document,&empty],100,42);
        let likelihood=&mixed["paired_first_last"]["differences"]["fixed_target_gold_log_p"];
        assert_eq!(likelihood["ci95"],json!([1.0,1.0]));
        assert!(likelihood["bootstrap_samples"].as_u64().unwrap()<100);
        assert!(report([&empty],100,42)["paired_first_last"]["differences"]["fixed_target_gold_log_p"].is_null());
    }

    #[test]
    fn role_reads_trajectory_frame_even_when_pooled_call_differs_cpu(){
        let likelihood=DocumentGoldLikelihood{elapsed_ms:0.,labelled_facts:2,exhaustive:false,settled_calls:Vec::new(),calls:vec![
            GoldCall{call:1,fixed_log_p_sum:-3.0,fixed_assigned:2,..GoldCall::default()},
            GoldCall{call:12,fixed_log_p_sum:f64::NEG_INFINITY,fixed_assigned:2,..GoldCall::default()}]};
        let measure=|frame:Option<&GoldCall>|{let mut row=OutputStep{step:19,documents:1,..Default::default()};row.add_gold_likelihood(frame);row};
        assert_eq!(measure(likelihood.calls.first()).labelled_log_p(),Some(-1.5));
        assert!(measure(likelihood.calls.last()).labelled_log_p().is_none(),"an impossible event is not a finite observation");
        assert_eq!(measure(None).gold_likelihood_unavailable_documents,1);
    }
    #[test]
    fn adaptive_roles_include_single_call_empty_and_timeout_without_output_cpu(){
        let empty=DiffusionDocument{record_sha256:"zero".into(),trusted_count:Some(0),exhaustive:true,
            steps:vec![OutputStep{step:1,documents:1,exhaustive_documents:1,trusted_exact_counts:1,
                trusted_available_predictions:1,..Default::default()}],..Default::default()};
        let missing=DiffusionDocument{record_sha256:"missing".into(),trusted_count:Some(2),exhaustive:true,
            missed_without_readout:Some(2),..Default::default()};
        let growing=DiffusionDocument{record_sha256:"growing".into(),
            steps:vec![OutputStep{step:1,documents:1,counts:[0,0,1],..Default::default()},
                OutputStep{step:9,documents:1,counts:[1,0,0],..Default::default()}],..Default::default()};
        let reports=report([&empty,&missing,&growing],20,43);
        let roles=&reports["paired_first_last"];
        for role in ["first","terminal"]{
            assert_eq!(roles[role]["counts"]["documents"],3);
            assert_eq!(roles[role]["counts"]["failed_documents"],1);
            assert_eq!(roles[role]["trusted_exact_count_accuracy"],0.5);
            assert_eq!(roles[role]["counts"]["trusted_available_predictions"],1);
        }
        assert_eq!(roles["first"]["counts"]["counts"],json!([0,0,3]));
        assert_eq!(roles["terminal"]["counts"]["counts"],json!([1,0,2]));
        assert!(missing.steps.is_empty(),"timeout is not a zero-count prediction");
    }

    /// One F1 rule for an empty answer on a document with nothing to find; observed-call rows
    /// name the documents they leave out; exits use their serde names; the gold call is
    /// reported; a trusted count counts distinct facts.
    #[test]
    fn reporting_rules_agree_on_empty_answers_exits_gold_calls_and_trusted_counts_cpu(){
        use crate::extract::ExtractionExit;
        let empty=DiffusionDocument{record_sha256:"empty".into(),termination:Some(ExtractionExit::NaturalStop),
            steps:vec![OutputStep{step:1,documents:1,realised_f1_sum:f1(0,0,0),..Default::default()}],..Default::default()};
        let missing=DiffusionDocument{record_sha256:"missing".into(),termination:Some(ExtractionExit::Deadline),
            missed_without_readout:Some(3),..Default::default()};
        let result=report([&empty,&missing],10,1);
        let row=&result["per_step"][0];
        assert_eq!((row["f1"].as_f64(),row["realised_f1_per_document"].as_f64()),(Some(1.0),Some(1.0)));
        assert_eq!((row["documents_without_readout"].as_u64(),row["missed_without_readout"].as_u64()),(Some(1),Some(3)));
        assert_eq!(serde_json::to_value(&missing).unwrap()["termination"],"deadline");
        let mut step=OutputStep::default();
        step.add_gold_likelihood(Some(&GoldCall{call:7,..GoldCall::default()}));
        assert_eq!(step.gold_call,Some(7));
        let (mut example,config)=crate::train::production_loop::exp004_tests::example();
        example.trusted_facts=Some(vec![[0,1,1],[0,1,1]]);
        let failed=DiffusionDocument::failed(&example,&config,ExtractionExit::Deadline,1.0,
            &crate::extract::RefinementDiagnostics::default()).unwrap();
        assert_eq!((failed.trusted_count,failed.missed_without_readout),(Some(1),Some(1)));
    }

    /// The growth-free pair sits beside first/terminal with the same metrics and intervals; a
    /// document without a growth-free call is left out of it and counted, a document without a
    /// readout stays in it as a failure, and the first/terminal pair keeps every document.
    #[test]
    fn settled_terminal_pair_reports_beside_first_terminal_cpu(){
        let row=|step:usize,counts:[u64;3],log_p:f64|OutputStep{step,documents:1,counts,labelled_facts:2,labelled_log_p_sum:log_p,..Default::default()};
        let settled=DiffusionDocument{record_sha256:"settled".into(),
            steps:vec![row(1,[0,0,4],-9.0),row(9,[3,1,1],-2.0)],
            settled_steps:vec![row(6,[2,1,2],-5.0),row(9,[3,1,1],-3.0)],..Default::default()};
        let growing=DiffusionDocument{record_sha256:"growing".into(),steps:vec![row(1,[0,0,2],-8.0),row(4,[1,0,1],-4.0)],..Default::default()};
        let missing=DiffusionDocument{record_sha256:"missing".into(),missed_without_readout:Some(2),..Default::default()};
        let result=report([&settled,&growing,&missing],50,5);
        let pair=&result["paired_settled_terminal"];
        assert_eq!((pair["documents_left_out"].as_u64(),pair["canonical_document_clusters"].as_u64()),(Some(1),Some(2)));
        assert_eq!(pair["settled"]["counts"]["counts"],json!([2,1,4]));
        assert_eq!(pair["terminal"]["counts"]["counts"],json!([3,1,3]));
        assert_eq!(pair["differences"]["fixed_target_gold_log_p"]["last_minus_first"],1.0);
        for key in ["f1_ci95","recall_ci95","fixed_target_gold_log_p_ci95"] {assert!(pair["settled"][key].is_array(),"{key}");}
        assert_eq!(result["paired_first_last"]["documents_left_out"],0);
        assert_eq!(result["paired_first_last"]["canonical_document_clusters"],3);
        assert!(result["paired_first_last"]["pressure"].is_object());
    }

    /// H120 D9: the cost-matched number stands beside the others in every per-step row, in both
    /// roles of the first/terminal pair with its interval, and as a paired difference; an
    /// impossible cost-matched fact leaves it unavailable, not a number.
    #[test]
    fn cost_matched_gold_log_p_is_reported_per_step_and_paired_cpu(){
        let measured=|call:usize,cost_matched_log_p_sum:f64|{
            let mut row=OutputStep{step:call,documents:1,..Default::default()};
            row.add_gold_likelihood(Some(&GoldCall{call,fixed_assigned:2,fixed_log_p_sum:-4.0,rematched_assigned:2,rematched_log_p_sum:-4.0,
                cost_matched_assigned:2,cost_matched_log_p_sum,..GoldCall::default()}));
            row
        };
        let document=DiffusionDocument{id:"same".into(),record_sha256:"same".into(),source:"redocred".into(),
            steps:vec![measured(1,-6.0),measured(12,-2.0)],..Default::default()};
        let result=report([&document,&document],100,42);
        let rows=&result["per_step"];
        assert_eq!((rows[0]["cost_matched_gold_log_p"].as_f64(),rows[1]["cost_matched_gold_log_p"].as_f64()),(Some(-3.0),Some(-1.0)));
        let pair=&result["paired_first_last"];
        assert_eq!((pair["first"]["cost_matched_gold_log_p"].as_f64(),pair["terminal"]["cost_matched_gold_log_p"].as_f64()),(Some(-3.0),Some(-1.0)));
        assert_eq!(pair["first"]["cost_matched_gold_log_p_ci95"],json!([-3.0,-3.0]));
        assert_eq!(pair["terminal"]["cost_matched_gold_log_p_ci95"],json!([-1.0,-1.0]));
        assert_eq!(pair["differences"]["cost_matched_gold_log_p"]["last_minus_first"],2.0);
        assert_eq!(pair["differences"]["cost_matched_gold_log_p"]["ci95"],json!([2.0,2.0]));
        let mut impossible=document.clone();
        impossible.steps[1].cost_matched_log_p_sum=f64::NEG_INFINITY;
        let result=report([&impossible],100,42);
        assert!(result["per_step"][1]["cost_matched_gold_log_p"].is_null());
        assert!(result["paired_first_last"]["differences"]["cost_matched_gold_log_p"].is_null());
    }

    /// Calls per document against its trusted count, and the share of opening calls that opened
    /// exactly one slot, counted over every trajectory's pre-opening trace.
    #[test]
    fn calls_against_trusted_count_and_single_openings_are_reported_cpu(){
        let opening=|openings:usize|{let mut trace=super::super::pressure::tests::trace(0,8);trace.executed_openings=openings;trace};
        let refinement=crate::extract::RefinementDiagnostics{documents:1,steps:vec![
            crate::extract::StepStatistics{step:1,pressure:vec![opening(1),opening(1)],..Default::default()},
            crate::extract::StepStatistics{step:2,pressure:vec![opening(2),opening(0)],..Default::default()},
            crate::extract::StepStatistics{step:3,pressure:vec![opening(0)],..Default::default()}]};
        assert_eq!(growth(&refinement),(3,3,2));
        let trusted=DiffusionDocument{record_sha256:"trusted".into(),trusted_count:Some(5),calls:3,opening_calls:3,single_opening_calls:2,
            steps:vec![OutputStep{step:3,documents:1,..Default::default()}],..Default::default()};
        let partial=DiffusionDocument{record_sha256:"partial".into(),calls:7,opening_calls:1,single_opening_calls:0,
            steps:vec![OutputStep{step:7,documents:1,..Default::default()}],..Default::default()};
        let result=report([&trusted,&partial],10,1);
        let growth=&result["growth"];
        assert_eq!(growth["calls_by_trusted_count"],json!([[5,3]]));
        assert_eq!(growth["mean_calls"].as_f64(),Some(5.0));
        assert_eq!((growth["opening_calls"].as_u64(),growth["single_opening_calls"].as_u64()),(Some(4),Some(2)));
        assert_eq!(growth["single_opening_share"].as_f64(),Some(0.5));
    }
}
