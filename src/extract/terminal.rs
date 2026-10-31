//! Terminal projection after the coherent-positive/EMPTY mass decision and,
//! when positive wins, exact per-slot positive RAW-tuple marginal-mode decoding.
//!
//! Exact byte identity, not text equality, determines mentions. Learned links may
//! group aliases and select duplicate representatives, never change a fact's bytes.
use std::collections::{BTreeMap, BTreeSet};
use dre_text::{ByteSpan, EntityOutput, ExtractionOutput, RelationOutput, SourceText};
use super::{ExtractError, SlotReport, OutputDiagnostics};

#[derive(Clone, Debug)]
pub(super) struct FinalFact {
    pub query: usize,
    pub subject: (usize, usize),
    pub object: (usize, usize),
    pub relation: usize,
    pub probability: f32,
    pub distribution: Vec<f32>,
    pub evidence: Vec<ByteSpan>,
    pub byte_offsets: [usize; 4],
}

/// Undefined-support decisions never become EMPTY or invented spans. EMPTY has
/// no endpoint record; its marginalized probability is accounted upstream.
#[derive(Clone, Debug)]
pub(super) enum FinalDecision { Empty, Invalid, Fact(FinalFact) }

pub(super) struct Inventory {
    pub facts: Vec<FinalFact>,
    pub mentions: Vec<(usize,usize)>,
    pub endpoints: Vec<[usize;2]>,
    pub diagnostics: OutputDiagnostics,
}

pub(super) fn inventory(source: &SourceText, decisions: Vec<FinalDecision>, labels: &[String],
    allowed: &[usize], no_relation: usize) -> Inventory {
    let mut diagnostics=OutputDiagnostics {queries:decisions.len() as u64,..Default::default()};
    // Preserve the strongest occurrence for later hard-constraint projection.
    let mut unique=BTreeMap::new();
    for decision in decisions {
        let fact=match decision {
            FinalDecision::Empty=>{diagnostics.retained_no_relation+=1;continue;},
            FinalDecision::Invalid=>{diagnostics.boundary_no_answer+=1;continue;},
            FinalDecision::Fact(fact)=>fact,
        };
        let valid_span=|span:(usize,usize)|ByteSpan::new(span.0,span.1).ok()
            .is_some_and(|span|span.start()<span.end()&&source.check_span(span).is_ok());
        if fact.relation==no_relation||fact.relation>=labels.len()||!allowed.contains(&fact.relation)
            ||!valid_span(fact.subject)||!valid_span(fact.object)
            ||!fact.probability.is_finite()||!(0.0..=1.0).contains(&fact.probability)
            ||fact.distribution.len()!=labels.len()
            ||fact.distribution.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p))
            ||fact.evidence.iter().any(|&span|source.check_span(span).is_err()) {
            diagnostics.boundary_no_answer+=1;continue;
        }
        let key=(fact.subject,fact.relation,fact.object);
        match unique.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry)=>{entry.insert(fact);},
            std::collections::btree_map::Entry::Occupied(mut entry)=>{
                diagnostics.duplicate_removed+=1;
                if fact.probability>entry.get().probability
                    ||(fact.probability==entry.get().probability&&fact.query<entry.get().query) {entry.insert(fact);}
            },
        }
    }
    let facts:Vec<_>=unique.into_values().collect();
    let mentions:Vec<_>=facts.iter().flat_map(|fact|[fact.subject,fact.object]).collect::<BTreeSet<_>>().into_iter().collect();
    let indices:BTreeMap<_,_>=mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect();
    let endpoints=facts.iter().map(|fact|[indices[&fact.subject],indices[&fact.object]]).collect();
    Inventory {facts,mentions,endpoints,diagnostics}
}

/// A duplicate edge is eligible only inside one learned subject/object group and
/// the SAME selected relation. Connected components cannot synthesize a label.
pub(super) fn representatives(inventory:&Inventory,groups:&[usize],links:&[(usize,usize,f32)]) -> Vec<usize> {
    let n=inventory.facts.len();let mut parent:Vec<_>=(0..n).collect();
    fn root(parent:&mut [usize],mut i:usize)->usize {while parent[i]!=i {parent[i]=parent[parent[i]];i=parent[i];}i}
    for &(a,b,p) in links {
        if a>=n||b>=n||!p.is_finite()||p<0.5 {continue;}
        let same=inventory.facts[a].relation==inventory.facts[b].relation
            &&(0..2).all(|role|groups[inventory.endpoints[a][role]]==groups[inventory.endpoints[b][role]]);
        if same {let a=root(&mut parent,a);let b=root(&mut parent,b);parent[b]=a;}
    }
    let mut best=BTreeMap::<usize,usize>::new();
    for i in 0..n {let group=root(&mut parent,i);best.entry(group).and_modify(|current|{
        let a=&inventory.facts[i];let b=&inventory.facts[*current];
        if a.probability>b.probability||(a.probability==b.probability
            &&(a.subject,a.relation,a.object,a.query)<(b.subject,b.relation,b.object,b.query)) {*current=i;}
    }).or_insert(i);}
    (0..n).map(|i|best[&root(&mut parent,i)]).collect()
}

pub(super) fn output(source_id:&str,source:&SourceText,labels:&[String],inventory:&Inventory,
    groups:&[usize],representatives:&[usize],emitted:&[bool],repaired:&[bool],
    supplied:Option<&[super::EntityMentions]>) -> Result<(ExtractionOutput,Vec<SlotReport>),ExtractError> {
    if groups.len()!=inventory.mentions.len()||representatives.len()!=inventory.facts.len()
        ||emitted.len()!=inventory.facts.len()||repaired.len()!=inventory.facts.len() {
        return Err(ExtractError::Output("terminal projection dimensions disagree".into()));
    }
    // Include endpoints of surviving final tuples only; aliases of a discarded
    // duplicate remain valid final-decision mentions when they share a surviving group.
    let live:BTreeSet<_>=inventory.endpoints.iter().zip(emitted).filter(|(_,keep)|**keep)
        .flat_map(|(endpoints,_)|endpoints.iter().map(|&mention|groups[mention])).collect();
    let mut members=BTreeMap::<usize,Vec<ByteSpan>>::new();
    let mut ids=BTreeMap::new();
    for (&span,&group) in inventory.mentions.iter().zip(groups) {
        if !ids.contains_key(&group) {
            let id=if let Some(supplied)=supplied {
                supplied.get(group).ok_or_else(||ExtractError::Output("terminal supplied group is missing".into()))?.id.clone()
            }else{format!("entity_{}",ids.len())};
            ids.insert(group,id);
        }
        if live.contains(&group) {members.entry(group).or_default().push(ByteSpan::new(span.0,span.1)
            .map_err(|error|ExtractError::Output(error.to_string()))?);}
    }
    let mut entities=Vec::new();
    for (group,mentions) in members {
        let id=ids[&group].clone();
        entities.push(EntityOutput{id,span:mentions[0],mentions:Some(mentions),confidence:None,raw_score:None});
    }
    let mut relations=Vec::new();let mut reports=Vec::new();
    for (index,fact) in inventory.facts.iter().enumerate() {
        let endpoint=inventory.endpoints[index];
        let subject=&ids[&groups[endpoint[0]]];let object=&ids[&groups[endpoint[1]]];
        let subject_span=ByteSpan::new(fact.subject.0,fact.subject.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        let object_span=ByteSpan::new(fact.object.0,fact.object.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        if emitted[index] {
            relations.push(RelationOutput {subject_entity_id:subject.clone(),object_entity_id:object.clone(),
                predicate_id:labels[fact.relation].clone(),subject_span,object_span,
                fact_probability:None,confidence:None,raw_score:Some(fact.probability),evidence:fact.evidence.clone(),
                fields_resolved_from_masks:vec!["subject","predicate","object","evidence"]});
        }
        reports.push(SlotReport {subject_entity_id:subject.clone(),object_entity_id:object.clone(),subject_span,object_span,
            predicate_id:labels[fact.relation].clone(),emitted:emitted[index],fact_probability:fact.probability,
            duplicate_representative:Some(inventory.facts[representatives[index]].query),hard_constraint_repair:repaired[index],
            raw_score:fact.probability,distribution:fact.distribution.clone(),byte_offsets:fact.byte_offsets});
    }
    let output=ExtractionOutput {source_id:source_id.into(),source_text_unchanged:true,
        calibration_status:"uncalibrated_complete_triplet_event".into(),entities,relations,constraints:Vec::new()};
    super::verify_grounding(&output,source)?;
    Ok((output,reports))
}
