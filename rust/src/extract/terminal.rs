//! Terminal source inventory and public output of the pooled final documents.
//!
//! Exact byte identity, not text equality, determines mentions. Learned links group aliases into
//! entities; they never change a fact's bytes.
use std::collections::{BTreeMap, BTreeSet};
use dre_text::{ByteSpan, EntityOutput, ExtractionOutput, RelationOutput, SourceText};
use super::{ExtractError, SlotReport, OutputDiagnostics, decision::SizeJoint};

/// One canonical fact of the pooled final documents: its raw spans (of its first occurrence),
/// relation, the slot that first held it and its trajectory frequency.
#[derive(Clone, Debug)]
pub(super) struct FinalFact {
    pub query: usize,
    pub subject: (usize, usize),
    pub object: (usize, usize),
    pub relation: usize,
    pub probability: f32,
}

pub(super) struct Inventory {
    pub facts: Vec<FinalFact>,
    pub mentions: Vec<(usize,usize)>,
    pub endpoints: Vec<[usize;2]>,
    pub diagnostics: OutputDiagnostics,
}

/// Facts with a positive relation the output may name and nonempty exact source spans; the rest
/// are counted as boundary failures (a NONE endpoint or a span that is not one source interval).
/// Simplification X27 (task adaptation): invalid/reversed or non-source-boundary spans are
/// rejected after sampling, not resampled or probability-renormalized.
pub(super) fn valid_fact(source:&SourceText,fact:&FinalFact,labels:&[String],allowed:&[usize],no_relation:usize)->bool {
    let valid_span=|span:(usize,usize)|ByteSpan::new(span.0,span.1).ok()
        .is_some_and(|span|span.start()<span.end()&&source.check_span(span).is_ok());
    fact.relation!=no_relation&&fact.relation<labels.len()&&allowed.contains(&fact.relation)
        &&valid_span(fact.subject)&&valid_span(fact.object)
        &&fact.probability.is_finite()&&(0.0..=1.0).contains(&fact.probability)
}

/// The inventory of valid facts in the given order; mention indices follow byte order.
pub(super) fn inventory(facts: Vec<FinalFact>, diagnostics: OutputDiagnostics) -> Inventory {
    let mentions:Vec<_>=facts.iter().flat_map(|fact|[fact.subject,fact.object]).collect::<BTreeSet<_>>().into_iter().collect();
    let indices:BTreeMap<_,_>=mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect();
    let endpoints=facts.iter().map(|fact|[indices[&fact.subject],indices[&fact.object]]).collect();
    Inventory {facts,mentions,endpoints,diagnostics}
}

/// Pool each trajectory's valid circuit draws after linking the full mention inventory.
/// A directed entity-pair key can occur at most once in a sample. Use the strongest
/// circuit support from its drawn slots, without summing probabilities of dependent events.
/// The first grounded occurrence supplies its representative spans and diagnostic slot.
pub(super) fn pool_linked(
    samples: Vec<Vec<FinalFact>>,
    mentions: &[(usize, usize)],
    groups: &[usize],
    diagnostics: OutputDiagnostics,
) -> (Inventory, SizeJoint) {
    let group: BTreeMap<_, _> = mentions.iter().copied().zip(groups.iter().copied()).collect();
    let mut representatives = BTreeMap::new();
    let mut by_sample = Vec::with_capacity(samples.len());
    for sample in samples {
        let mut scored = BTreeMap::new();
        for fact in sample {
            let key = (group[&fact.subject], fact.relation, group[&fact.object]);
            let probability = fact.probability;
            representatives.entry(key).or_insert(fact);
            scored.entry(key).and_modify(|previous: &mut f32| *previous = (*previous).max(probability))
                .or_insert(probability);
        }
        by_sample.push(scored);
    }
    let mut indices = BTreeMap::new();
    let mut facts = Vec::with_capacity(representatives.len());
    for (key, mut fact) in representatives {
        indices.insert(key, facts.len());
        fact.probability = 0.0;
        facts.push(fact);
    }
    let mut occurrences = vec![0; facts.len()];
    let scored = by_sample.into_iter().map(|sample| sample.into_iter().map(|(key, score)| {
        let index = indices[&key];
        occurrences[index] += 1;
        (index, score)
    }).collect()).collect::<Vec<_>>();
    for (fact, count) in facts.iter_mut().zip(occurrences) {
        fact.probability = (count as f64 / scored.len() as f64) as f32;
    }
    let law = SizeJoint::from_scored_samples(&scored, facts.len());
    (inventory(facts, diagnostics), law)
}

pub(super) fn output(source_id:&str,source:&SourceText,labels:&[String],inventory:&Inventory,
    groups:&[usize],emitted:&[bool],supplied:Option<&[super::EntityMentions]>) -> Result<(ExtractionOutput,Vec<SlotReport>),ExtractError> {
    if groups.len()!=inventory.mentions.len()||emitted.len()!=inventory.facts.len() {
        return Err(ExtractError::Output("terminal projection dimensions disagree".into()));
    }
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
    let key = |fact: &FinalFact, endpoints: [usize; 2]| (
        ids[&groups[endpoints[0]]].as_str(),
        labels[fact.relation].as_str(),
        ids[&groups[endpoints[1]]].as_str(),
    );
    let mut representative = BTreeMap::new();
    for (index, (fact, &endpoints)) in inventory.facts.iter().zip(&inventory.endpoints).enumerate() {
        if emitted[index] {
            representative.entry(key(fact, endpoints)).or_insert(index);
        }
    }
    let mut relations=Vec::new();let mut reports=Vec::new();
    for (index,fact) in inventory.facts.iter().enumerate() {
        let endpoint=inventory.endpoints[index];
        let subject=&ids[&groups[endpoint[0]]];let object=&ids[&groups[endpoint[1]]];
        let subject_span=ByteSpan::new(fact.subject.0,fact.subject.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        let object_span=ByteSpan::new(fact.object.0,fact.object.1).map_err(|e|ExtractError::Output(e.to_string()))?;
        let emit = representative.get(&key(fact, endpoint)) == Some(&index);
        if emit {
            relations.push(RelationOutput {subject_entity_id:subject.clone(),object_entity_id:object.clone(),
                predicate_id:labels[fact.relation].clone(),subject_span,object_span,
                // Simplification X09 (task adaptation): extraction predicts triples and grounded spans, not supporting evidence spans, so it leaves evidence empty rather than inferring it from the source.
                fact_probability:None,confidence:None,raw_score:Some(fact.probability),evidence:Vec::new(),
                fields_resolved_from_masks:vec!["subject","predicate","object"]});
        }
        reports.push(SlotReport {subject_entity_id:subject.clone(),object_entity_id:object.clone(),subject_span,object_span,
            predicate_id:labels[fact.relation].clone(),emitted:emit,fact_probability:fact.probability,query:fact.query});
    }
    let output=ExtractionOutput {source_id:source_id.into(),source_text_unchanged:true,
        calibration_status:"uncalibrated_trajectory_frequency".into(),entities,relations,constraints:Vec::new()};
    super::verify_grounding(&output,source)?;
    Ok((output,reports))
}
