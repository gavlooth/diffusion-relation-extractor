//! Diagnostic-only views of the same terminal proposed slots. Never used for selection.
use std::collections::{HashSet,HashMap};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::extract::{Extraction,ExtractionMode};
use crate::train::production_data::ProductionExample;
use super::modes::{native_slot_matches,percentile};

#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct SlotDiagnostics {
    pub documents:u64,
    pub fact_probabilities:Vec<f32>,
    pub raw_counts:[u64;3],
    pub total_slots:u64,
    pub eligible_slots:u64,
    pub raw_kept_slots:u64,
    pub unscored_slots:u64,
    pub retained_no_relation:u64,
}
impl SlotDiagnostics {
    pub fn from_extraction(example:&ProductionExample,extraction:&mut Extraction,config:&crate::RelationExtractorConfig)->Self{
        if extraction.mode!=ExtractionMode::ProposedEntities||example.record.split!="validation"{return Self::default();}
        let nr=config.no_relation_label();
        let gold:HashSet<_>=example.gold.iter().filter(|g|g.label!=nr).map(|g|(g.subject,g.object,g.label)).collect();
        let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
        let bank=HashMap::new();
        let mut result=Self{documents:1,total_slots:extraction.output_diagnostics.queries,
            retained_no_relation:extraction.output_diagnostics.retained_no_relation,
            eligible_slots:extraction.slots.len() as u64,..Default::default()};
        let mut predicted=HashSet::new();
        // The selected complete joint tuple is the diagnostic value too. Taking
        // a relation marginal argmax would manufacture a different final fact.
        for slot in &extraction.slots{
            let Some(label)=config.ontology.labels.iter().position(|label|label==&slot.predicate_id) else{continue;};
            if label==nr{continue;}
            result.raw_kept_slots+=1;
            let (subjects,objects)=native_slot_matches(example,slot,false,&bank);
            let mut scored=false;
            for &subject in subjects.iter(){for &object in objects.iter(){
                if rated.contains(&(subject,object))&&example.record.relation_judgement(subject,object,&slot.predicate_id).is_some(){
                    scored=true;predicted.insert((subject,object,label));
                }
            }}
            if !scored{result.unscored_slots+=1;}
        }
        result.raw_counts=[predicted.intersection(&gold).count() as u64,
            predicted.difference(&gold).count() as u64,gold.difference(&predicted).count() as u64];
        // Move the already-read CPU scores; do not clone them or read any GPU tensor.
        result.fact_probabilities=std::mem::take(&mut extraction.terminal_fact_probabilities);
        result
    }
    pub fn add(&mut self,other:&Self){
        self.documents+=other.documents;self.total_slots+=other.total_slots;self.eligible_slots+=other.eligible_slots;
        self.raw_kept_slots+=other.raw_kept_slots;self.unscored_slots+=other.unscored_slots;
        self.retained_no_relation+=other.retained_no_relation;
        for (total,value) in self.raw_counts.iter_mut().zip(other.raw_counts){*total+=value;}
        self.fact_probabilities.extend_from_slice(&other.fact_probabilities);
    }
    pub fn report(&self)->Value{
        if self.documents==0{return Value::Null;}
        // Pool the slots first. A mean of document quantiles is not a cohort quantile.
        let mut values:Vec<f64>=self.fact_probabilities.iter().map(|&value|value as f64).collect();
        values.sort_by(f64::total_cmp);
        let count=values.len();let [tp,fp,fn_]=self.raw_counts;
        let ratio=|n:u64,d:u64|if d==0{0.0}else{n as f64/d as f64};
        json!({"diagnostic_only":true,"documents":self.documents,
            "complete_tuple_probability":{"count":count,"mean":(count>0).then(||values.iter().sum::<f64>()/count as f64),
                "p50":(count>0).then(||percentile(&values,0.5)),"p90":(count>0).then(||percentile(&values,0.9)),
                "p99":(count>0).then(||percentile(&values,0.99)),
                "fraction_above_0_5":(count>0).then(||values.iter().filter(|&&p|p>0.5).count() as f64/count as f64)},
            "raw_slot_gate":{"tp":tp,"fp":fp,"fn_":fn_,"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn_),
                "f1":ratio(2*tp,2*tp+fp+fn_),"total_slots":self.total_slots,"eligible_slots":self.eligible_slots,
                "raw_kept_slots":self.raw_kept_slots,"unscored_slots":self.unscored_slots,"retained_no_relation":self.retained_no_relation,
                "rule":"final selected joint tuple before duplicate/hard projection; EMPTY has no endpoint record; no independent marginal argmax",
                "scoring":"strict selected-byte aliases; source-rated labels only; unknown outputs unscored, never false positives; triples deduplicated"},
            "scope":"complete raw-tuple event mass, not calibrated fact correctness; no additional forwards or device readbacks"})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn exp004_proposed_fact_distribution_pools_slots_not_document_quantiles_cpu(){
        let mut total=SlotDiagnostics{documents:1,fact_probabilities:vec![0.0],total_slots:1,..Default::default()};
        total.add(&SlotDiagnostics{documents:1,fact_probabilities:vec![1.0;9],total_slots:9,..Default::default()});
        let report=total.report();
        assert_eq!(report["complete_tuple_probability"]["count"],10);
        assert_eq!(report["complete_tuple_probability"]["mean"],0.9);
        assert_eq!(report["complete_tuple_probability"]["p50"],1.0);
        assert_eq!(report["complete_tuple_probability"]["p90"],1.0);
        assert_eq!(report["complete_tuple_probability"]["p99"],1.0);
        assert_eq!(report["complete_tuple_probability"]["fraction_above_0_5"],0.9);
        assert!(SlotDiagnostics{documents:1,..Default::default()}.report()["complete_tuple_probability"]["mean"].is_null());
        assert!(SlotDiagnostics::default().report().is_null());
    }
}
