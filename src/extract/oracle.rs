//! H019 final-inventory diagnostic; never feeds gold into a sampled pool or soft state.
use super::*;
use dre_relations::triplet::RawSpan;
use serde_json::{Value,json};

pub(super) struct OracleInventory {
    records:Vec<(usize,TripletCandidate)>,
    gold_triples:usize,
    unrepresentable:Vec<[usize;3]>,
    unrepresentable_raw_alternatives:usize,
    raw_tuples_per_slot:usize,
    skipped_owners:usize,
}
impl OracleInventory {
    pub(super) fn new(example:&ProductionExample,config:&RelationExtractorConfig,context:&SourcePointerContext,queries:usize)->Result<Self,ExtractError>{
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
        let raw_tuples_per_slot=raw.len();
        let owners=(0..queries).filter(|&owner|context.slot_documents[0][owner]==Some(0)).collect::<Vec<_>>();
        let records=owners.iter().flat_map(|&owner|raw.values().copied().map(move|candidate|(owner,candidate))).collect();
        Ok(Self{records,gold_triples:identities.len(),unrepresentable,unrepresentable_raw_alternatives:missing_raw,raw_tuples_per_slot,
            skipped_owners:queries-owners.len()})
    }
    pub(super) fn append(&self,decisions:&mut Vec<FinalDecision>,distributions:&[std::sync::Arc<[f32]>],frame:&TripletStep)->Result<(Value,usize),ExtractError>{
        let existing=decisions.iter().filter_map(|decision|match decision{FinalDecision::Fact(fact)=>Some((fact.query,fact.candidate().value)),_=>None}).collect::<BTreeSet<_>>();
        let mut missing=self.records.iter().copied().filter(|(owner,candidate)|!existing.contains(&(*owner,candidate.value))).collect::<Vec<_>>();
        let clamps=frame.candidate_probabilities(&mut missing).map_err(ExtractError::Output)?;
        let mut zero=0;let mut positive=0;
        for (query,candidate) in &missing{
            let p=candidate.probability.expect("exact oracle event probability");
            if p==0.0{zero+=1;continue;}
            let TripletValue::Fact{subject,relation,object}=candidate.value else{unreachable!("oracle has only positive raw tuples")};
            positive+=1;
            decisions.push(FinalDecision::Fact(FinalFact{query:*query,subject:(subject.start,subject.end),object:(object.start,object.end),relation,
                probability:Some(p as f32),score:p.ln() as f32,tokens:candidate.tokens,distribution:distributions[*query].clone(),
                evidence:Vec::new(),byte_offsets:candidate.byte_offsets}));
        }
        Ok((json!({"gold_triples":self.gold_triples,"representable_gold_triples":self.gold_triples-self.unrepresentable.len(),
            "unrepresentable_gold_triples":self.unrepresentable,"unrepresentable_raw_alternatives":self.unrepresentable_raw_alternatives,
            "raw_tuples_per_slot":self.raw_tuples_per_slot,"oracle_rows":self.records.len(),"already_sampled_rows":self.records.len()-missing.len(),
            "added_positive_probability_rows":positive,"zero_probability_unselected_rows":zero,
            "unsupported_or_padded_owners_skipped":self.skipped_owners,
            "stage_output":"distinct native gold entity triples selected after oracle final projection; not pre-oracle pool coverage",
            "original_pool_gold_coverage":"gold_likelihood.projection.valid_proposal_present remains measured on the unchanged physical sampled pool",
            "scope":"gold added only to final selection inventory; original sampled pool and all soft states unchanged; exact raw-alias event scoring; ontology/document constraints retained"}),clamps))
    }
}
