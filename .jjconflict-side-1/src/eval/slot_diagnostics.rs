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
fn raw_label(distribution:&[f32])->Option<usize>{
    // First native-ontology index wins ties, as in the ordinary argmax convention.
    distribution.iter().enumerate().fold(None,|best:Option<(usize,f32)>,(index,&value)|{
        match best{Some((_,previous)) if previous>=value=>best,_=>Some((index,value))}
    }).map(|(index,_)|index)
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
        // SlotReport exists iff both readout roles are non-NONE and retained relation is not NR.
        // This comparator omits Fact, Duplicate and hard repair; retention remains part of readout.
        for slot in &extraction.slots{
            let Some(label)=raw_label(&slot.distribution) else{continue;};
            if label==nr{continue;}
            result.raw_kept_slots+=1;
            let (subjects,objects)=native_slot_matches(example,slot,false,&bank);
            let mut scored=false;
            for &subject in subjects.iter(){for &object in objects.iter(){
                if rated.contains(&(subject,object)){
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
            "fact_probability":{"count":count,"mean":(count>0).then(||values.iter().sum::<f64>()/count as f64),
                "p50":(count>0).then(||percentile(&values,0.5)),"p90":(count>0).then(||percentile(&values,0.9)),
                "p99":(count>0).then(||percentile(&values,0.99)),
                "fraction_above_0_5":(count>0).then(||values.iter().filter(|&&p|p>0.5).count() as f64/count as f64)},
            "raw_slot_gate":{"tp":tp,"fp":fp,"fn_":fn_,"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn_),
                "f1":ratio(2*tp,2*tp+fp+fn_),"total_slots":self.total_slots,"eligible_slots":self.eligible_slots,
                "raw_kept_slots":self.raw_kept_slots,"unscored_slots":self.unscored_slots,"retained_no_relation":self.retained_no_relation,
                "rule":"diagnostic current-circuit relation argmax is non-NR and both selected boundaries are non-NONE; committed NR rows are absent; confidence conditions on exact output endpoint tokens, never on R itself; no Fact/Duplicate/hard-rule gate",
                "scoring":"strict selected-byte aliases; rated pairs only; unknown outputs unscored, never false positives; triples deduplicated"},
            "scope":"same current-circuit readout; Fact distribution includes actual fact rows including Boundary NONE, excludes committed NO_RELATION without inventing a probability; no extra neural forwards or device readbacks"})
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
        assert_eq!(report["fact_probability"]["count"],10);
        assert_eq!(report["fact_probability"]["mean"],0.9);
        assert_eq!(report["fact_probability"]["p50"],1.0);
        assert_eq!(report["fact_probability"]["p90"],1.0);
        assert_eq!(report["fact_probability"]["p99"],1.0);
        assert_eq!(report["fact_probability"]["fraction_above_0_5"],0.9);
        assert!(SlotDiagnostics{documents:1,..Default::default()}.report()["fact_probability"]["mean"].is_null());
        assert!(SlotDiagnostics::default().report().is_null());
    }
    #[test]
    fn exp004_raw_slot_argmax_includes_nr_and_preserves_first_tie_cpu(){
        assert_eq!(raw_label(&[0.8,0.2]),Some(0));assert_eq!(raw_label(&[0.2,0.8]),Some(1));
        assert_eq!(raw_label(&[0.5,0.5]),Some(0));assert_eq!(raw_label(&[]),None);
    }
}
