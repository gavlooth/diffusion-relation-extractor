//! Diagnostic-only views of document-selected candidates. Never used for selection.
use std::collections::{HashSet,HashMap};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::extract::{Extraction,ExtractionMode};
use crate::train::production_data::ProductionExample;
use super::modes::{native_slot_matches,percentile};

#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub(super) struct SelectedCandidateDiagnostics {
    pub documents:u64,
    pub fact_probabilities:Vec<f32>,
    pub selected_counts:[u64;3],
    pub total_queries:u64,
    pub selected_candidates:u64,
    pub unscored_candidates:u64,
    pub retained_no_relation:u64,
}
impl SelectedCandidateDiagnostics {
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->Self{
        if extraction.mode!=ExtractionMode::ProposedEntities||example.record.split!="validation"{return Self::default();}
        let nr=config.no_relation_label();
        let gold:HashSet<_>=example.gold.iter().filter(|g|g.label!=nr).map(|g|(g.subject,g.object,g.label)).collect();
        let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
        let bank=HashMap::new();
        let mut result=Self{documents:1,total_queries:extraction.output_diagnostics.queries,
            retained_no_relation:extraction.output_diagnostics.retained_no_relation,
            fact_probabilities:Vec::with_capacity(extraction.slots.len()),..Default::default()};
        let mut predicted=HashSet::new();
        // Count the selected tuple after document conflicts, not independent winners
        // or a relation-marginal argmax that would manufacture a different fact.
        for slot in extraction.slots.iter().filter(|slot|slot.emitted){
            let label=crate::schema_domain::native_label_index(config,&example.output_schema,&slot.predicate_id)
                .expect("emitted slot belongs to its validated native output schema");
            if label==nr{continue;}
            result.selected_candidates+=1;
            result.fact_probabilities.push(slot.fact_probability);
            let (subjects,objects)=native_slot_matches(example,slot,false,&bank);
            let mut scored=false;
            for &subject in subjects.iter(){for &object in objects.iter(){
                if rated.contains(&(subject,object))&&example.record.relation_judgement(subject,object,&slot.predicate_id).is_some(){
                    scored=true;predicted.insert((subject,object,label));
                }
            }}
            if !scored{result.unscored_candidates+=1;}
        }
        result.selected_counts=[predicted.intersection(&gold).count() as u64,
            predicted.difference(&gold).count() as u64,gold.difference(&predicted).count() as u64];
        result
    }
    pub fn add(&mut self,other:&Self){
        self.documents+=other.documents;self.total_queries+=other.total_queries;
        self.selected_candidates+=other.selected_candidates;self.unscored_candidates+=other.unscored_candidates;
        self.retained_no_relation+=other.retained_no_relation;
        for (total,value) in self.selected_counts.iter_mut().zip(other.selected_counts){*total+=value;}
        self.fact_probabilities.extend_from_slice(&other.fact_probabilities);
    }
    pub fn report(&self)->Value{
        if self.documents==0{return Value::Null;}
        // Pool selected candidates first; a mean of document quantiles is not a cohort quantile.
        let mut values:Vec<f64>=self.fact_probabilities.iter().map(|&value|value as f64).collect();
        values.sort_by(f64::total_cmp);
        let count=values.len();let [tp,fp,fn_]=self.selected_counts;
        let ratio=|n:u64,d:u64|if d==0{0.0}else{n as f64/d as f64};
        json!({"diagnostic_only":true,"documents":self.documents,
            "selected_complete_tuple_probability":{"count":count,"mean":(count>0).then(||values.iter().sum::<f64>()/count as f64),
                "p50":(count>0).then(||percentile(&values,0.5)),"p90":(count>0).then(||percentile(&values,0.9)),
                "p99":(count>0).then(||percentile(&values,0.99)),
                "fraction_above_0_5":(count>0).then(||values.iter().filter(|&&p|p>0.5).count() as f64/count as f64)},
            "selected_candidate_gate":{"tp":tp,"fp":fp,"fn_":fn_,"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn_),
                "f1":ratio(2*tp,2*tp+fp+fn_),"total_queries":self.total_queries,
                "selected_candidates":self.selected_candidates,"unscored_candidates":self.unscored_candidates,"retained_no_relation":self.retained_no_relation,
                "rule":"document-selected complete tuple after shared-score EMPTY, duplicate and hard-constraint competition; EMPTY has no endpoint record",
                "scoring":"strict selected-byte aliases; source-rated labels only; unknown outputs unscored, never false positives; triples deduplicated"},
            "scope":"selected raw-tuple circuit event mass, not shared MLP energy or calibrated fact correctness; no additional forwards or device readbacks"})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn selected_candidate_distribution_pools_candidates_not_document_quantiles_cpu(){
        let mut total=SelectedCandidateDiagnostics{documents:1,fact_probabilities:vec![0.0],total_queries:1,..Default::default()};
        total.add(&SelectedCandidateDiagnostics{documents:1,fact_probabilities:vec![1.0;9],total_queries:9,..Default::default()});
        let report=total.report();
        assert_eq!(report["selected_complete_tuple_probability"]["count"],10);
        assert_eq!(report["selected_complete_tuple_probability"]["mean"],0.9);
        assert_eq!(report["selected_complete_tuple_probability"]["p50"],1.0);
        assert_eq!(report["selected_complete_tuple_probability"]["p90"],1.0);
        assert_eq!(report["selected_complete_tuple_probability"]["p99"],1.0);
        assert_eq!(report["selected_complete_tuple_probability"]["fraction_above_0_5"],0.9);
        assert!(SelectedCandidateDiagnostics{documents:1,..Default::default()}.report()["selected_complete_tuple_probability"]["mean"].is_null());
        assert!(SelectedCandidateDiagnostics::default().report().is_null());
    }
}
