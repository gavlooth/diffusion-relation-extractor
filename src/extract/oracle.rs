//! H019 final-inventory diagnostic; never feeds gold into a sampled pool or soft state.
use super::*;
use dre_relations::triplet::RawSpan;
use serde_json::{Value,json};

pub(super) struct OracleInventory {
    candidates:Vec<TripletCandidate>,
    gold_triples:usize,
    unrepresentable:Vec<[usize;3]>,
    unrepresentable_raw_alternatives:usize,
}
impl OracleInventory {
    pub(super) fn new(example:&ProductionExample,config:&RelationExtractorConfig,context:&SourcePointerContext)->Result<Self,ExtractError>{
        let identities=example.gold.iter().filter(|g|g.label!=config.no_relation_label())
            .map(|g|[g.subject,g.object,g.label]).collect::<BTreeSet<_>>();
        let mut raw=BTreeMap::new();let mut unrepresentable=Vec::new();let mut missing_raw=0;
        for &[subject,object,label] in &identities{
            let mut represented=false;
            for s in &example.record.entities[subject].mentions{for o in &example.record.entities[object].mentions{
                let subjects=context.span_endpoints(0,0,s.start,s.end);let objects=context.span_endpoints(0,0,o.start,o.end);
                let (Some(s_endpoint),Some(o_endpoint))=(subjects.first(),objects.first())else{missing_raw+=1;continue};
                let endpoints=[s_endpoint[0],s_endpoint[1],o_endpoint[0],o_endpoint[1]];
                let value=TripletValue::Fact{subject:RawSpan{start:s.start,end:s.end},relation:label,object:RawSpan{start:o.start,end:o.end}};
                raw.entry(value).or_insert(TripletCandidate{value,tokens:endpoints.map(|point|point.token),
                    byte_offsets:endpoints.map(|point|point.byte_offset),probability:None});represented=true;
            }}
            if !represented{unrepresentable.push([subject,object,label]);}
        }
        Ok(Self{candidates:raw.into_values().collect(),gold_triples:identities.len(),unrepresentable,unrepresentable_raw_alternatives:missing_raw})
    }
    /// Every representable raw gold tuple, added to the final candidate union only.
    pub(super) fn candidates(&self)->Vec<TripletCandidate>{self.candidates.clone()}
    /// `proposed` candidates came from the trajectories; `total` is the union with the oracle rows.
    pub(super) fn report(&self,proposed:usize,total:usize)->Value{
        json!({"gold_triples":self.gold_triples,"representable_gold_triples":self.gold_triples-self.unrepresentable.len(),
            "unrepresentable_gold_triples":self.unrepresentable,"unrepresentable_raw_alternatives":self.unrepresentable_raw_alternatives,
            "oracle_raw_tuples":self.candidates.len(),"proposed_candidates":proposed,"added_candidates":total-proposed,
            "stage_output":"distinct native gold entity triples selected after oracle final projection; not pre-oracle pool coverage",
            "original_pool_gold_coverage":"gold_likelihood.projection.valid_proposal_present remains measured on the unchanged physical sampled pool",
            "scope":"gold added only to the final candidate union; original sampled pools and all soft states unchanged; inclusion-probability readout; ontology/document constraints retained"})
    }
}
