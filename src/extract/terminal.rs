//! Terminal source inventory and public output for exact circuit tuple events.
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
    /// Inclusion probability averaged over the trajectories (design §24.3); `probability` holds
    /// the same value for the public export.
    pub probability: Option<f32>,
    /// The ranking score, the same inclusion probability (design §24.3).
    pub score: f32,
    /// P(fact ∈ X, C = c) by count c, averaged over the trajectories: the expected-F1 decision's input.
    pub count_joint: std::sync::Arc<[f64]>,
    pub tokens: [usize; 4],
    pub distribution: std::sync::Arc<[f32]>,
    pub evidence: Vec<ByteSpan>,
    pub byte_offsets: [usize; 4],
}
impl FinalFact {
    pub(super) fn candidate(&self)->dre_relations::triplet::TripletCandidate {
        use dre_relations::triplet::{RawSpan,TripletCandidate,TripletValue};
        TripletCandidate{value:TripletValue::Fact{
            subject:RawSpan{start:self.subject.0,end:self.subject.1},relation:self.relation,
            object:RawSpan{start:self.object.0,end:self.object.1}},
            tokens:self.tokens,byte_offsets:self.byte_offsets,probability:self.probability.map(f64::from)}
    }
}

pub(super) struct Inventory {
    pub facts: Vec<FinalFact>,
    pub mentions: Vec<(usize,usize)>,
    pub endpoints: Vec<[usize;2]>,
    pub diagnostics: OutputDiagnostics,
}

/// Positive facts retain their exact source spans and are checked against source/schema
/// legality here; `queries` counts the facts offered.
pub(super) fn inventory(source: &SourceText, offered: Vec<FinalFact>, labels: &[String],
    allowed: &[usize], no_relation: usize) -> Inventory {
    let mut diagnostics=OutputDiagnostics {queries:offered.len() as u64,..Default::default()};
    let mut facts=Vec::new();
    for fact in offered {
        let valid_span=|span:(usize,usize)|ByteSpan::new(span.0,span.1).ok()
            .is_some_and(|span|span.start()<span.end()&&source.check_span(span).is_ok());
        if fact.relation==no_relation||fact.relation>=labels.len()||!allowed.contains(&fact.relation)
            ||!valid_span(fact.subject)||!valid_span(fact.object)
            ||fact.probability.is_some_and(|probability|!probability.is_finite()||!(0.0..=1.0).contains(&probability))
            ||fact.distribution.len()!=labels.len()
            ||fact.distribution.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p))
            ||!fact.score.is_finite()
            ||fact.evidence.iter().any(|&span|source.check_span(span).is_err()) {
            diagnostics.boundary_no_answer+=1;continue;
        }
        facts.push(fact);
    }
    facts.sort_by_key(|fact|(fact.subject,fact.relation,fact.object,fact.query));
    let mentions:Vec<_>=facts.iter().flat_map(|fact|[fact.subject,fact.object]).collect::<BTreeSet<_>>().into_iter().collect();
    let indices:BTreeMap<_,_>=mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect();
    let endpoints=facts.iter().map(|fact|[indices[&fact.subject],indices[&fact.object]]).collect();
    Inventory {facts,mentions,endpoints,diagnostics}
}


pub(super) fn output(source_id:&str,source:&SourceText,labels:&[String],inventory:&Inventory,
    groups:&[usize],representatives:&[usize],emitted:&[bool],
    supplied:Option<&[super::EntityMentions]>) -> Result<(ExtractionOutput,Vec<SlotReport>),ExtractError> {
    if groups.len()!=inventory.mentions.len()||representatives.len()!=inventory.facts.len()
        ||emitted.len()!=inventory.facts.len() {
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
        let probability=fact.probability.ok_or_else(||ExtractError::Output("selected tuple has no contracted circuit probability".into()))?;
        let endpoint=inventory.endpoints[index];
        let subject=&ids[&groups[endpoint[0]]];let object=&ids[&groups[endpoint[1]]];
        let subject_span=ByteSpan::new(fact.subject.0,fact.subject.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        let object_span=ByteSpan::new(fact.object.0,fact.object.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        if emitted[index] {
            relations.push(RelationOutput {subject_entity_id:subject.clone(),object_entity_id:object.clone(),
                predicate_id:labels[fact.relation].clone(),subject_span,object_span,
                fact_probability:None,confidence:None,raw_score:Some(probability),evidence:fact.evidence.clone(),
                fields_resolved_from_masks:vec!["subject","predicate","object","evidence"]});
        }
        reports.push(SlotReport {subject_entity_id:subject.clone(),object_entity_id:object.clone(),subject_span,object_span,
            predicate_id:labels[fact.relation].clone(),emitted:emitted[index],fact_probability:probability,
            duplicate_representative:Some(inventory.facts[representatives[index]].query),
            raw_score:probability,distribution:fact.distribution.to_vec(),byte_offsets:fact.byte_offsets});
    }
    let output=ExtractionOutput {source_id:source_id.into(),source_text_unchanged:true,
        calibration_status:"uncalibrated_fact_inclusion_probability".into(),entities,relations,constraints:Vec::new()};
    super::verify_grounding(&output,source)?;
    Ok((output,reports))
}
