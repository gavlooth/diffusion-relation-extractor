//! Diagnostic-only accounting of where each gold triple is lost after decoding:
//! absent from the retained candidate pool, outscored inside its slot, removed by
//! document selection, or lost after selection. Reads the extractor's captured
//! retained pool; never changes selection or the primary metric.
use std::collections::{BTreeMap,HashSet};
use serde::Serialize;
use serde_json::{Value,json};
use crate::extract::{Extraction,ExtractionMode,H2SpanDiagnostic,RetainedFactDiagnostic};
use crate::train::production_data::ProductionExample;
use super::modes::{exact_entity_matches,native_entities,native_slot_matches};

/// Byte-length buckets 1, 2–3, 4–7, … , ≥1024.
const WIDTH_BUCKETS:usize=11;
fn width_bucket(bytes:usize)->usize {((usize::BITS-1-bytes.max(1).leading_zeros()) as usize).min(WIDTH_BUCKETS-1)}
const H2_SPAN_LIMITS:[usize;5]=[32,64,128,256,512];
const DOCUMENT_SPAN_LIMITS:[usize;3]=[16,32,64];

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
    /// Counts in H2_SPAN_LIMITS order; exact raw-byte support unless named token_interval.
    pub gold_mentions_supported:[u64;5],
    pub gold_mentions_supported_token_interval:[u64;5],
    pub gold_triples_supported:[u64;5],
    pub output_triples_supported:[u64;5],
    /// Missed gold triples, using all distinct legal retained endpoints.
    pub recoverable_by_object_swap:u64,
    pub recoverable_by_subject_swap:u64,
    pub recoverable_by_any_swap:u64,
    pub recoverable_by_any_pair:u64,
    /// Same counts in DOCUMENT_SPAN_LIMITS order.
    pub recoverable_by_object_swap_top_n:[u64;3],
    pub recoverable_by_subject_swap_top_n:[u64;3],
    pub recoverable_by_any_swap_top_n:[u64;3],
    pub recoverable_by_any_pair_top_n:[u64;3],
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
            slots,pool_facts,pool_legal_facts,slots_preferring_fact,slots_choosing_fact,
            recoverable_by_object_swap,recoverable_by_subject_swap,recoverable_by_any_swap,recoverable_by_any_pair);
        macro_rules! sum_arrays{($($field:ident),*)=>{$(
            for (total,value) in self.$field.iter_mut().zip(&other.$field){*total+=value;}
        )*}}
        sum_arrays!(pool_endpoint_widths,chosen_endpoint_widths,gold_mention_widths,gold_mentions_supported,
            gold_mentions_supported_token_interval,gold_triples_supported,output_triples_supported,
            recoverable_by_object_swap_top_n,recoverable_by_subject_swap_top_n,recoverable_by_any_swap_top_n,
            recoverable_by_any_pair_top_n);
    }
}

/// Only reads captured H2 intervals and final emitted true-positive endpoints.
fn count_span_support(stages:&mut LossStages,record:&crate::data::Record,gold:&HashSet<[usize;3]>,
    gold_mentions:&HashSet<(usize,usize)>,outputs:&[([usize;3],[[usize;2];2])],
    h2_spans:&[H2SpanDiagnostic],token_offsets:&[(usize,usize)]) {
    let mention_tokens=gold_mentions.iter().map(|&(start,end)|
        dre_relations::plan::raw_covers_to_tokens(token_offsets.iter().copied(),start,end)
            .map(|span|[span.start,span.end])).collect::<Vec<_>>();
    for (index,&limit) in H2_SPAN_LIMITS.iter().enumerate() {
        let spans=h2_spans.iter().take(limit).map(|span|span.span).collect::<HashSet<_>>();
        let tokens=h2_spans.iter().take(limit).map(|span|span.tokens).collect::<HashSet<_>>();
        stages.gold_mentions_supported[index]+=gold_mentions.iter().filter(|&&(start,end)|spans.contains(&[start,end])).count() as u64;
        stages.gold_mentions_supported_token_interval[index]+=mention_tokens.iter()
            .filter(|span|span.is_some_and(|span|tokens.contains(&span))).count() as u64;
        let supported=record.entities.iter().map(|entity|
            entity.mentions.iter().any(|mention|spans.contains(&[mention.start,mention.end]))).collect::<Vec<_>>();
        stages.gold_triples_supported[index]+=gold.iter().filter(|&&[s,o,_]|supported[s]&&supported[o]).count() as u64;
        stages.output_triples_supported[index]+=outputs.iter().filter(|(_,ends)|spans.contains(&ends[0])&&spans.contains(&ends[1]))
            .map(|(triple,_)|*triple).collect::<HashSet<_>>().len() as u64;
    }
}

/// Candidate frequency counts each span once per legal candidate, even for a self-pair.
fn count_recombination(stages:&mut LossStages,gold:&HashSet<[usize;3]>,predicted:&HashSet<[usize;3]>,
    facts:&[RetainedFactDiagnostic],endpoints:&[(Vec<usize>,Vec<usize>)]) {
    let mut uses=BTreeMap::new();
    for fact in facts.iter().filter(|fact|fact.legal) {
        *uses.entry(fact.subject).or_insert(0usize)+=1;
        if fact.object!=fact.subject{*uses.entry(fact.object).or_insert(0usize)+=1;}
    }
    let mut ranked=uses.into_iter().collect::<Vec<_>>();
    ranked.sort_unstable_by(|(a,x),(b,y)|y.cmp(x).then(a.cmp(b)));
    let ranks=ranked.iter().enumerate().map(|(rank,(span,_))|(*span,rank)).collect::<BTreeMap<_,_>>();
    let mut entity_ranks=BTreeMap::new();let mut relations=HashSet::new();
    for (fact,(subjects,objects)) in facts.iter().zip(endpoints).filter(|(fact,_)|fact.legal) {
        relations.insert(fact.relation);
        for (entities,span) in [(subjects,fact.subject),(objects,fact.object)] {
            let rank=ranks[&span];
            for &entity in entities{entity_ranks.entry(entity).and_modify(|current:&mut usize|*current=(*current).min(rank)).or_insert(rank);}
        }
    }
    for &[s,o,label] in gold.difference(predicted) {
        for (index,limit) in std::iter::once(usize::MAX).chain(DOCUMENT_SPAN_LIMITS).enumerate() {
            let subject_present=entity_ranks.get(&s).is_some_and(|&rank|rank<limit);
            let object_present=entity_ranks.get(&o).is_some_and(|&rank|rank<limit);
            let mut object_swap=false;let mut subject_swap=false;
            for (_,(subjects,objects)) in facts.iter().zip(endpoints).filter(|(fact,_)|fact.legal&&fact.relation==label) {
                object_swap|=object_present&&subjects.contains(&s);
                subject_swap|=subject_present&&objects.contains(&o);
            }
            let counts=[object_swap,subject_swap,object_swap||subject_swap,
                subject_present&&object_present&&relations.contains(&label)].map(u64::from);
            if index==0 {
                stages.recoverable_by_object_swap+=counts[0];stages.recoverable_by_subject_swap+=counts[1];
                stages.recoverable_by_any_swap+=counts[2];stages.recoverable_by_any_pair+=counts[3];
            }else {
                stages.recoverable_by_object_swap_top_n[index-1]+=counts[0];stages.recoverable_by_subject_swap_top_n[index-1]+=counts[1];
                stages.recoverable_by_any_swap_top_n[index-1]+=counts[2];stages.recoverable_by_any_pair_top_n[index-1]+=counts[3];
            }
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
        let mut predicted=HashSet::new();let mut output_endpoints=Vec::new();
        for slot in extraction.slots.iter().filter(|slot|slot.emitted) {
            let label=labels[slot.predicate_id.as_str()];if label==nr{continue;}
            let (subjects,objects)=native_slot_matches(example,slot,provided,&bank);
            for &s in subjects.iter(){for &o in objects.iter(){
                if rated.contains(&(s,o))&&record.relation_judgement(s,o,&slot.predicate_id).is_some(){
                    let triple=[s,o,label];predicted.insert(triple);
                    if gold.contains(&triple){output_endpoints.push((triple,[
                        [slot.subject_span.start(),slot.subject_span.end()],[slot.object_span.start(),slot.object_span.end()]]));}
                }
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
        let token_offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        count_span_support(&mut stages,record,&gold,&gold_mentions,&output_endpoints,&diagnostics.h2_spans,&token_offsets);
        count_recombination(&mut stages,&gold,&predicted,&pool.facts,&endpoints);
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
        "h2_span_limits":H2_SPAN_LIMITS,"document_span_limits":DOCUMENT_SPAN_LIMITS,
        "semantics":{"pool":"retained candidates after ten rounds, before shared-score selection",
            "winner":"independent per-slot best legal shared-MLP score versus that slot's scored EMPTY; ignores document constraints",
            "stages":"output; pair_not_in_pool (no retained candidate with exact gold subject and object mentions); relation_not_in_pool (pair retained, never with gold relation); only_illegal_in_pool; beaten_by_empty or beaten_by_other_fact (no slot's independent winner is a gold candidate; classified at the slot where it came closest); removed_by_document_selection (an independent winner, but no final choice); lost_after_selection",
            "widths":"endpoint byte-length buckets 1,2-3,4-7,...,>=1024; pool counts every retained candidate endpoint, chosen counts final document choices",
            "gold_mentions_supported":"unique gold byte spans present exactly in the top-S H2 intervals; arrays follow h2_span_limits",
            "gold_mentions_supported_token_interval":"unique gold byte spans whose smallest covering token interval is in top-S, ignoring in-token byte boundaries; uses raw_covers_to_tokens, including empty byte-fallback pieces",
            "gold_triples_supported":"distinct non-NO_RELATION gold triples with at least one exact subject mention and one exact object mention in top-S",
            "output_triples_supported":"distinct currently output gold triples with at least one final emitted endpoint pair both exactly in top-S; does not substitute other mentions",
            "recoverable_by_object_swap":"missed gold triples with a legal retained candidate carrying an exact gold subject mention and gold relation, and an exact gold object mention in the document endpoint inventory",
            "recoverable_by_subject_swap":"missed gold triples with a legal retained candidate carrying an exact gold object mention and gold relation, and an exact gold subject mention in the document endpoint inventory",
            "recoverable_by_any_swap":"union of object-swap and subject-swap recoverability, not their sum",
            "recoverable_by_any_pair":"missed gold triples with exact mentions of both entities in the document endpoint inventory and the gold relation on any legal retained candidate",
            "recoverable_top_n":"_top_n arrays follow document_span_limits; inventory is distinct endpoints of legal retained candidates ranked by number of candidates using each span (once per candidate), ties by byte start then end; swaps restrict the replacement endpoint only, while any-pair restricts both endpoints; unchanged anchors and relation evidence may come from any legal retained candidate"},
        "overall":overall,"by_source":by_source,
        "documents":documents})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(mentions:Vec<Vec<[usize;2]>>)->crate::data::Record {
        crate::data::Record{
            id:"fixture".into(),text:"x".repeat(8192),
            entities:mentions.into_iter().enumerate().map(|(id,mentions)|crate::data::Entity{
                id,mentions:mentions.into_iter().map(|[start,end]|crate::data::Span{
                    start,end,text:"x".repeat(end-start),annotation_surfaceform:None,
                }).collect(),entity_type:"unknown".into(),source_id:None,
            }).collect(),relations:Vec::new(),language:"en".into(),source:"fixture".into(),
            split:"validation".into(),licence:"fixture".into(),annotation_quality:"gold".into(),
            text_origin:"fixture".into(),source_id:None,source_title:None,converter_version:"fixture".into(),
        }
    }

    fn fact(subject:[usize;2],relation:usize,object:[usize;2])->RetainedFactDiagnostic {
        RetainedFactDiagnostic{query:0,subject,relation,object,score:0.0,legal:true}
    }

    fn resolve(record:&crate::data::Record,facts:&[RetainedFactDiagnostic])->Vec<(Vec<usize>,Vec<usize>)> {
        facts.iter().map(|fact|(
            exact_entity_matches(record,std::iter::once((fact.subject[0],fact.subject[1]))),
            exact_entity_matches(record,std::iter::once((fact.object[0],fact.object[1]))),
        )).collect()
    }

    #[test]
    fn h2_support_separates_bytes_tokens_and_final_output_mentions() {
        let record=record(vec![vec![[0,4],[10,14]],vec![[5,8]],vec![[1,3]],vec![[20,23]],vec![[0,4]]]);
        let mentions=record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|m|(m.start,m.end))).collect();
        let gold=HashSet::from([[0,1,1],[2,1,1],[3,1,1]]);
        let outputs=vec![([0,1,1],[[10,14],[5,8]]),([0,1,1],[[10,14],[5,8]]),([3,1,1],[[20,23],[5,8]])];
        let mut h2=(0..129).map(|i|H2SpanDiagnostic{
            span:[100+i*2,101+i*2],tokens:[100+i,101+i],logit:-(i as f32),
        }).collect::<Vec<_>>();
        for (index,span,tokens) in [(0,[0,4],[0,1]),(1,[5,8],[1,2]),(32,[10,14],[2,3]),
            (64,[20,23],[5,6]),(128,[20,23],[3,6])] {
            h2[index].span=span;h2[index].tokens=tokens;
        }
        // The first two byte-fallback pieces are empty; the last owns the character.
        let offsets=[(0,4),(5,8),(10,14),(20,20),(20,20),(20,23)];
        let mut counts=LossStages::default();
        count_span_support(&mut counts,&record,&gold,&mentions,&outputs,&h2,&offsets);
        assert_eq!(counts.gold_mentions_supported,[2,3,4,4,4]);
        assert_eq!(counts.gold_mentions_supported_token_interval,[3,4,4,5,5]);
        assert_eq!(counts.gold_triples_supported,[1,1,2,2,2]);
        assert_eq!(counts.output_triples_supported,[0,1,2,2,2]);
    }

    #[test]
    fn recombination_distinguishes_object_subject_and_document_pairs() {
        let span=|i:usize|[i*10,i*10+4];
        let record=record((0..8).map(|i|vec![span(i)]).collect());
        let mut facts=vec![
            fact(span(0),1,span(6)),fact(span(6),9,span(1)),
            fact(span(6),2,span(3)),fact(span(2),9,span(6)),
            fact(span(4),9,span(5)),fact(span(6),3,span(7)),
            fact(span(0),4,span(6)),fact(span(6),4,span(3)),
            fact(span(6),5,span(7)),
        ];
        facts.last_mut().unwrap().legal=false;
        let gold=HashSet::from([[0,1,1],[2,3,2],[4,5,3],[0,3,4],[6,7,5],[0,6,1]]);
        let predicted=HashSet::from([[0,6,1]]);
        let mut counts=LossStages::default();
        count_recombination(&mut counts,&gold,&predicted,&facts,&resolve(&record,&facts));
        assert_eq!(counts.recoverable_by_object_swap,2);
        assert_eq!(counts.recoverable_by_subject_swap,2);
        assert_eq!(counts.recoverable_by_any_swap,3);
        assert_eq!(counts.recoverable_by_any_pair,4);
        assert_eq!(counts.recoverable_by_object_swap_top_n,[2;3]);
        assert_eq!(counts.recoverable_by_subject_swap_top_n,[2;3]);
        assert_eq!(counts.recoverable_by_any_swap_top_n,[3;3]);
        assert_eq!(counts.recoverable_by_any_pair_top_n,[4;3]);
    }

    #[test]
    fn recombination_top_n_uses_legal_frequency_then_byte_order() {
        let span=|i:usize|[i*10,i*10+4];
        let record=record((0..65).map(|i|vec![span(i)]).collect());
        let mut facts=(0..65).map(|i|fact(span(i),if i==0{1}else{9},span(i))).collect::<Vec<_>>();
        // Span 64 moves ahead of the byte-ordered single-use spans.
        facts.push(fact(span(64),9,span(0)));
        for _ in 0..10 {
            let mut illegal=fact(span(63),1,span(63));illegal.legal=false;facts.push(illegal);
        }
        let gold=[15,16,31,32,63].into_iter().map(|object|[0,object,1]).collect();
        let mut counts=LossStages::default();
        count_recombination(&mut counts,&gold,&HashSet::new(),&facts,&resolve(&record,&facts));
        assert_eq!(counts.recoverable_by_object_swap,5);
        assert_eq!(counts.recoverable_by_subject_swap,0);
        assert_eq!(counts.recoverable_by_any_swap,5);
        assert_eq!(counts.recoverable_by_any_pair,5);
        assert_eq!(counts.recoverable_by_object_swap_top_n,[0,2,4]);
        assert_eq!(counts.recoverable_by_subject_swap_top_n,[0;3]);
        assert_eq!(counts.recoverable_by_any_swap_top_n,[0,2,4]);
        assert_eq!(counts.recoverable_by_any_pair_top_n,[0,2,4]);
        // A rare unchanged anchor is allowed when the replacement is in top-N.
        let rare_gold=HashSet::from([[63,0,9]]);
        let mut rare=LossStages::default();
        count_recombination(&mut rare,&rare_gold,&HashSet::new(),&facts,&resolve(&record,&facts));
        assert_eq!(rare.recoverable_by_object_swap,1);
        assert_eq!(rare.recoverable_by_object_swap_top_n,[1;3]);
    }

    #[test]
    fn report_adds_all_support_and_recombination_counts_by_source() {
        let counts=LossStages{
            documents:1,gold_mentions_supported:[1;5],gold_mentions_supported_token_interval:[2;5],
            gold_triples_supported:[3;5],output_triples_supported:[4;5],
            recoverable_by_object_swap:5,recoverable_by_subject_swap:6,recoverable_by_any_swap:7,recoverable_by_any_pair:8,
            recoverable_by_object_swap_top_n:[9;3],recoverable_by_subject_swap_top_n:[10;3],
            recoverable_by_any_swap_top_n:[11;3],recoverable_by_any_pair_top_n:[12;3],..Default::default()
        };
        let document=LossDocument{id:"fixture".into(),source:"fixture".into(),language:"en".into(),
            stages:counts,gold_triples:Vec::new(),sweep_slots:Vec::new()};
        let value=report(&[document.clone(),document]);
        assert_eq!(value["overall"],value["by_source"]["fixture"]);
        for (name,expected) in [("gold_mentions_supported",2),("gold_mentions_supported_token_interval",4),
            ("gold_triples_supported",6),("output_triples_supported",8)] {
            assert_eq!(value["overall"][name],json!(vec![expected;5]));
        }
        for (name,expected) in [("recoverable_by_object_swap",10),("recoverable_by_subject_swap",12),
            ("recoverable_by_any_swap",14),("recoverable_by_any_pair",16)] {
            assert_eq!(value["overall"][name],json!(expected));
        }
        for (name,expected) in [("recoverable_by_object_swap_top_n",18),("recoverable_by_subject_swap_top_n",20),
            ("recoverable_by_any_swap_top_n",22),("recoverable_by_any_pair_top_n",24)] {
            assert_eq!(value["overall"][name],json!(vec![expected;3]));
        }
    }
}
