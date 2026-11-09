//! Diagnostic-only accounting of where each gold triple is lost after decoding:
//! absent from the retained candidate pool, outscored inside its slot, removed by
//! document selection, or lost after selection. Reads the extractor's captured
//! retained pool; never changes selection or the primary metric.
use std::collections::{BTreeMap,HashSet};
use serde::Serialize;
use serde_json::{Value,json};
use crate::extract::{Extraction,ExtractionMode};
use crate::train::production_data::ProductionExample;
use super::modes::{exact_entity_matches,native_entities,native_slot_matches};

/// Byte-length buckets 1, 2–3, 4–7, … , ≥1024.
const WIDTH_BUCKETS:usize=11;
fn width_bucket(bytes:usize)->usize {((usize::BITS-1-bytes.max(1).leading_zeros()) as usize).min(WIDTH_BUCKETS-1)}

#[derive(Debug,Clone,Default,Serialize)]
pub(super) struct LossStages {
    pub documents:u64,
    /// Gold triples partition: `output` plus every loss bucket equals `gold`.
    pub gold:u64,
    pub output:u64,
    pub pair_not_in_pool:u64,
    pub relation_not_in_pool:u64,
    pub only_illegal_in_pool:u64,
    pub beaten_by_empty:u64,
    pub beaten_by_other_fact:u64,
    pub removed_by_document_selection:u64,
    pub lost_after_selection:u64,
    pub gold_mentions:u64,
    pub gold_mentions_in_pool:u64,
    pub slots:u64,
    pub pool_facts:u64,
    pub pool_legal_facts:u64,
    pub slots_preferring_fact:u64,
    pub slots_choosing_fact:u64,
    pub pool_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub chosen_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub gold_mention_widths:[u64;WIDTH_BUCKETS],
}
impl LossStages {
    fn add(&mut self,other:&Self){
        macro_rules! sum{($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,gold,output,pair_not_in_pool,relation_not_in_pool,only_illegal_in_pool,beaten_by_empty,
            beaten_by_other_fact,removed_by_document_selection,lost_after_selection,gold_mentions,gold_mentions_in_pool,
            slots,pool_facts,pool_legal_facts,slots_preferring_fact,slots_choosing_fact);
        for (left,right) in [(&mut self.pool_endpoint_widths,&other.pool_endpoint_widths),
            (&mut self.chosen_endpoint_widths,&other.chosen_endpoint_widths),(&mut self.gold_mention_widths,&other.gold_mention_widths)] {
            for (total,value) in left.iter_mut().zip(right){*total+=value;}
        }
    }
}

/// One slot's legal alternatives for offline fact-versus-EMPTY offset sweeps.
/// Only slots holding at least one source-rated candidate are kept.
#[derive(Debug,Clone,Serialize)]
pub(super) struct SweepSlot {
    pub empty:f32,
    /// Best score among legal candidates whose endpoints are unrated or unmatched.
    pub unscored:Option<f32>,
    /// Source-rated legal candidates: (score, scored triples [subject, object, label]).
    pub rated:Vec<(f32,Vec<[usize;3]>)>,
}
#[derive(Debug,Clone,Serialize)]
pub(super) struct LossDocument {
    pub id:String,pub source:String,pub language:String,
    pub stages:LossStages,
    pub gold_triples:Vec<[usize;3]>,
    pub sweep_slots:Vec<SweepSlot>,
}

impl LossDocument {
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->Self {
        let record=&example.record;let provided=extraction.mode==ExtractionMode::ProvidedEntities;
        let diagnostics=extraction.diagnostics.as_ref().expect("loss-stage accounting requires captured extractor diagnostics");
        let pool=&diagnostics.retained_candidates;
        let nr=config.no_relation_label();
        let gold:HashSet<[usize;3]>=example.gold.iter().filter(|g|g.label!=nr).map(|g|[g.subject,g.object,g.label]).collect();
        let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
        // Final predictions exactly as the strict metric forms them.
        let labels=crate::schema_domain::schema_label_indices(config,&example.output_schema).expect("validated native output schema");
        let bank=native_entities(example,extraction,provided);
        let mut predicted=HashSet::new();
        for slot in extraction.slots.iter().filter(|slot|slot.emitted) {
            let label=labels[slot.predicate_id.as_str()];if label==nr{continue;}
            let (subjects,objects)=native_slot_matches(example,slot,provided,&bank);
            for &s in subjects.iter(){for &o in objects.iter(){
                if rated.contains(&(s,o))&&record.relation_judgement(s,o,&slot.predicate_id).is_some(){predicted.insert([s,o,label]);}
            }}
        }
        // Retained candidates resolved to exact gold entity identities.
        let endpoints=pool.facts.iter().map(|fact|(
            exact_entity_matches(record,std::iter::once((fact.subject[0],fact.subject[1]))),
            exact_entity_matches(record,std::iter::once((fact.object[0],fact.object[1]))))).collect::<Vec<_>>();
        let scored_triples=pool.facts.iter().zip(&endpoints).map(|(fact,(subjects,objects))|{
            let Ok(native)=crate::schema_domain::native_label(config,&example.output_schema,fact.relation) else{return Vec::new();};
            subjects.iter().flat_map(|&s|objects.iter().map(move|&o|(s,o)))
                .filter(|&(s,o)|rated.contains(&(s,o))&&record.relation_judgement(s,o,native).is_some())
                .map(|(s,o)|[s,o,fact.relation]).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        // Independent per-slot winner: best legal fact versus the slot's scored EMPTY.
        let slots=pool.empty_scores.len();
        let empty=|query:usize|{let e=pool.empty_scores[query];if e.is_nan(){f32::NEG_INFINITY}else{e}};
        let mut best:Vec<Option<usize>>=vec![None;slots];
        for (index,fact) in pool.facts.iter().enumerate().filter(|(_,fact)|fact.legal) {
            if best[fact.query].map_or(true,|current|fact.score>pool.facts[current].score){best[fact.query]=Some(index);}
        }
        let winner=|query:usize|best[query].filter(|&index|pool.facts[index].score>empty(query));
        let mut stages=LossStages{documents:1,slots:slots as u64,pool_facts:pool.facts.len() as u64,
            pool_legal_facts:pool.facts.iter().filter(|fact|fact.legal).count() as u64,
            slots_preferring_fact:(0..slots).filter(|&q|winner(q).is_some()).count() as u64,
            slots_choosing_fact:pool.chosen.iter().filter(|chosen|chosen.is_some()).count() as u64,..Default::default()};
        for fact in &pool.facts {
            stages.pool_endpoint_widths[width_bucket(fact.subject[1]-fact.subject[0])]+=1;
            stages.pool_endpoint_widths[width_bucket(fact.object[1]-fact.object[0])]+=1;
        }
        for &index in pool.chosen.iter().flatten() {
            let fact=&pool.facts[index];
            stages.chosen_endpoint_widths[width_bucket(fact.subject[1]-fact.subject[0])]+=1;
            stages.chosen_endpoint_widths[width_bucket(fact.object[1]-fact.object[0])]+=1;
        }
        let pool_spans:HashSet<(usize,usize)>=pool.facts.iter()
            .flat_map(|fact|[(fact.subject[0],fact.subject[1]),(fact.object[0],fact.object[1])]).collect();
        let gold_mentions:HashSet<(usize,usize)>=record.entities.iter().flat_map(|e|e.mentions.iter().map(|m|(m.start,m.end))).collect();
        stages.gold_mentions=gold_mentions.len() as u64;
        stages.gold_mentions_in_pool=gold_mentions.iter().filter(|span|pool_spans.contains(span)).count() as u64;
        for &(start,end) in &gold_mentions {stages.gold_mention_widths[width_bucket(end-start)]+=1;}
        for triple in &gold {
            stages.gold+=1;
            if predicted.contains(triple){stages.output+=1;continue;}
            let [s,o,label]=*triple;
            let pair=|index:usize|endpoints[index].0.contains(&s)&&endpoints[index].1.contains(&o);
            let holders=(0..pool.facts.len()).filter(|&i|pair(i)&&pool.facts[i].relation==label).collect::<Vec<_>>();
            if holders.is_empty() {
                if (0..pool.facts.len()).any(pair){stages.relation_not_in_pool+=1;}else{stages.pair_not_in_pool+=1;}
                continue;
            }
            let legal=holders.iter().copied().filter(|&i|pool.facts[i].legal).collect::<Vec<_>>();
            if legal.is_empty(){stages.only_illegal_in_pool+=1;continue;}
            let won=legal.iter().any(|&i|winner(pool.facts[i].query).is_some_and(|w|holders.contains(&w)));
            if !won {
                // Classify by the slot where the gold candidate came closest to winning.
                let gap=|i:usize|{let q=pool.facts[i].query;
                    pool.facts[i].score-winner(q).map_or(empty(q),|w|pool.facts[w].score)};
                let closest=legal.iter().copied().max_by(|&a,&b|gap(a).total_cmp(&gap(b))).expect("nonempty legal holders");
                if winner(pool.facts[closest].query).is_none(){stages.beaten_by_empty+=1;}else{stages.beaten_by_other_fact+=1;}
                continue;
            }
            if pool.chosen.iter().flatten().any(|chosen|holders.contains(chosen)){stages.lost_after_selection+=1;}
            else{stages.removed_by_document_selection+=1;}
        }
        assert_eq!(stages.output+stages.pair_not_in_pool+stages.relation_not_in_pool+stages.only_illegal_in_pool
            +stages.beaten_by_empty+stages.beaten_by_other_fact+stages.removed_by_document_selection+stages.lost_after_selection,
            stages.gold,"loss stages must partition gold triples");
        let mut sweep_slots=Vec::new();
        for query in 0..slots {
            let mut slot=SweepSlot{empty:empty(query),unscored:None,rated:Vec::new()};
            for (index,fact) in pool.facts.iter().enumerate().filter(|(_,fact)|fact.legal&&fact.query==query) {
                if scored_triples[index].is_empty(){slot.unscored=Some(slot.unscored.map_or(fact.score,|u:f32|u.max(fact.score)));}
                else{slot.rated.push((fact.score,scored_triples[index].clone()));}
            }
            if !slot.rated.is_empty(){sweep_slots.push(slot);}
        }
        let mut gold_triples=gold.into_iter().collect::<Vec<_>>();gold_triples.sort_unstable();
        Self{id:record.id.clone(),source:record.source.clone(),language:record.language.clone(),stages,gold_triples,sweep_slots}
    }
}

pub(super) fn report(documents:&[LossDocument])->Value {
    let mut by_source:BTreeMap<&str,LossStages>=BTreeMap::new();let mut overall=LossStages::default();
    for document in documents {
        overall.add(&document.stages);
        by_source.entry(document.source.as_str()).or_default().add(&document.stages);
    }
    json!({"diagnostic_only":true,
        "semantics":{"pool":"retained candidates after ten rounds, before shared-score selection",
            "winner":"independent per-slot best legal shared-MLP score versus that slot's scored EMPTY; ignores document constraints",
            "stages":"output; pair_not_in_pool (no retained candidate with exact gold subject and object mentions); relation_not_in_pool (pair retained, never with gold relation); only_illegal_in_pool; beaten_by_empty or beaten_by_other_fact (no slot's independent winner is a gold candidate; classified at the slot where it came closest); removed_by_document_selection (an independent winner, but no final choice); lost_after_selection",
            "widths":"endpoint byte-length buckets 1,2-3,4-7,...,>=1024; pool counts every retained candidate endpoint, chosen counts final document choices"},
        "overall":overall,"by_source":by_source,
        "documents":documents})
}
