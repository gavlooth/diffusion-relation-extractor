//! Diagnostic-only accounting of where each gold triple is lost after decoding: absent from the
//! pooled facts, outside the expected-F1 output, removed by document selection, or lost after
//! selection. Reads the extractor's captured pooled facts with each fact's trajectory frequency and
//! the expected-F1 decision over the pooled final documents, and, in proposed mode, the exact
//! log P(labelled facts) of the chain measured on the same extraction's first and last calls (D9);
//! never changes selection or the primary metric.
use std::collections::{BTreeMap,HashSet};
use serde::Serialize;
use serde_json::{Value,json};
use crate::extract::{Extraction,ExtractionMode};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood;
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
    pub outside_top_k:u64,
    pub removed_by_document_selection:u64,
    pub lost_after_selection:u64,
    pub gold_mentions:u64,
    pub gold_mentions_in_pool:u64,
    pub pool_facts:u64,
    pub pool_legal_facts:u64,
    pub decided_facts:u64,
    pub chosen_facts:u64,
    pub pool_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub chosen_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub gold_mention_widths:[u64;WIDTH_BUCKETS],
}
impl LossStages {
    fn add(&mut self,other:&Self){
        macro_rules! sum{($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,gold,output,pair_not_in_pool,relation_not_in_pool,only_illegal_in_pool,outside_top_k,
            removed_by_document_selection,lost_after_selection,gold_mentions,gold_mentions_in_pool,
            pool_facts,pool_legal_facts,decided_facts,chosen_facts);
        for (left,right) in [(&mut self.pool_endpoint_widths,&other.pool_endpoint_widths),
            (&mut self.chosen_endpoint_widths,&other.chosen_endpoint_widths),(&mut self.gold_mention_widths,&other.gold_mention_widths)] {
            for (total,value) in left.iter_mut().zip(right){*total+=value;}
        }
    }
}

/// One legal pooled fact for offline calibration and decision sweeps: its trajectory frequency
/// and the source-rated triples it resolves to (empty when unrated or unmatched).
#[derive(Debug,Clone,Serialize)]
pub(super) struct SweepFact {
    pub probability:f32,
    pub rated:Vec<[usize;3]>,
}
#[derive(Debug,Clone,Serialize)]
pub(super) struct LossDocument {
    pub id:String,pub source:String,pub language:String,
    pub stages:LossStages,
    pub gold_triples:Vec<[usize;3]>,
    pub sweep_facts:Vec<SweepFact>,
    /// Proposed mode only: exact log P(labelled facts) on this extraction's first and last calls.
    #[serde(skip_serializing_if="Option::is_none")]
    pub gold_likelihood:Option<DocumentGoldLikelihood>,
}

impl LossDocument {
    pub fn from_extraction(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig,
        gold_likelihood:Option<DocumentGoldLikelihood>)->Self {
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
        // Pooled facts resolved to exact gold entity identities.
        let endpoints=pool.facts.iter().map(|fact|(
            exact_entity_matches(record,std::iter::once((fact.subject[0],fact.subject[1]))),
            exact_entity_matches(record,std::iter::once((fact.object[0],fact.object[1]))))).collect::<Vec<_>>();
        let scored_triples=pool.facts.iter().zip(&endpoints).map(|(fact,(subjects,objects))|{
            let Ok(native)=crate::schema_domain::native_label(config,&example.output_schema,fact.relation) else{return Vec::new();};
            subjects.iter().flat_map(|&s|objects.iter().map(move|&o|(s,o)))
                .filter(|&(s,o)|rated.contains(&(s,o))&&record.relation_judgement(s,o,native).is_some())
                .map(|(s,o)|[s,o,fact.relation]).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        // The decision without document constraints: the exact expected-F1 output.
        let decided=|index:usize|pool.decided[index];
        let mut stages=LossStages{documents:1,pool_facts:pool.facts.len() as u64,
            pool_legal_facts:pool.facts.iter().filter(|fact|fact.legal).count() as u64,
            decided_facts:pool.decided.iter().filter(|&&decided|decided).count() as u64,
            chosen_facts:pool.chosen.iter().filter(|&&chosen|chosen).count() as u64,..Default::default()};
        for fact in &pool.facts {
            stages.pool_endpoint_widths[width_bucket(fact.subject[1]-fact.subject[0])]+=1;
            stages.pool_endpoint_widths[width_bucket(fact.object[1]-fact.object[0])]+=1;
        }
        for (fact,_) in pool.facts.iter().zip(&pool.chosen).filter(|(_,chosen)|**chosen) {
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
            if !holders.iter().any(|&i|pool.facts[i].legal){stages.only_illegal_in_pool+=1;continue;}
            if !holders.iter().any(|&i|decided(i)){stages.outside_top_k+=1;continue;}
            if holders.iter().any(|&i|pool.chosen[i]){stages.lost_after_selection+=1;}
            else{stages.removed_by_document_selection+=1;}
        }
        assert_eq!(stages.output+stages.pair_not_in_pool+stages.relation_not_in_pool+stages.only_illegal_in_pool
            +stages.outside_top_k+stages.removed_by_document_selection+stages.lost_after_selection,
            stages.gold,"loss stages must partition gold triples");
        let sweep_facts=pool.facts.iter().zip(scored_triples).filter(|(fact,_)|fact.legal)
            .map(|(fact,rated)|SweepFact{probability:fact.score,rated}).collect();
        let mut gold_triples=gold.into_iter().collect::<Vec<_>>();gold_triples.sort_unstable();
        Self{id:record.id.clone(),source:record.source.clone(),language:record.language.clone(),stages,gold_triples,sweep_facts,gold_likelihood}
    }
}

/// Exact log P(labelled facts) at one measured call over documents: per document and per
/// labelled fact, with the documents it rests on.
fn labelled_log_p(rows:&[(&str,usize,f64)])->Value {
    let facts=rows.iter().map(|row|row.1).sum::<usize>();
    let total=rows.iter().map(|row|row.2).sum::<f64>();
    json!({"documents":rows.len(),"labelled_facts":facts,
        "log_p_per_document":(!rows.is_empty()).then(||total/rows.len() as f64),
        "log_p_per_labelled_fact":(facts>0).then(||total/facts as f64),
        "document_ids":rows.iter().map(|row|row.0).collect::<Vec<_>>()})
}

pub(super) fn report(documents:&[LossDocument])->Value {
    let mut by_source:BTreeMap<&str,LossStages>=BTreeMap::new();let mut overall=LossStages::default();
    // D9: the first and the last call's exact log P(labelled facts), the same documents at both;
    // the last call is the document's final one (block decoding: it varies by document).
    let mut calls:BTreeMap<(&str,&str),Vec<(&str,usize,f64)>>=BTreeMap::new();
    for document in documents {
        overall.add(&document.stages);
        by_source.entry(document.source.as_str()).or_default().add(&document.stages);
        let Some(likelihood)=document.gold_likelihood.as_ref() else {continue};
        if let (Some(first),Some(last))=(likelihood.calls.first().filter(|row|row.call==1),likelihood.calls.last().filter(|row|row.call>1)) {
            for (at,row) in [("first",first),("last",last)] {
                calls.entry((at,document.source.as_str())).or_default().push((document.id.as_str(),likelihood.labelled_facts,row.log_probability));
            }
        }
    }
    let per_call=|call:&str|{
        let rows=calls.iter().filter(|((at,_),_)|*at==call).flat_map(|(_,rows)|rows.iter().copied()).collect::<Vec<_>>();
        json!({"call":call,"overall":labelled_log_p(&rows),
            "by_source":calls.iter().filter(|((at,_),_)|*at==call).map(|((_,source),rows)|(*source,labelled_log_p(rows))).collect::<BTreeMap<_,_>>()})
    };
    json!({"diagnostic_only":true,
        "semantics":{"pool":"the canonical facts of the trajectories' final documents, each with its trajectory frequency",
            "decision":"the exact expected-F1 maximiser over the pooled final documents (Dembczynski 2011); ignores document constraints",
            "stages":"output; pair_not_in_pool (no pooled fact with exact gold subject and object mentions); relation_not_in_pool (pair present, never with gold relation); only_illegal_in_pool; outside_top_k (no legal gold fact in the expected-F1 output); removed_by_document_selection (a gold fact in the expected-F1 output, but not chosen under ontology/document constraints or linking); lost_after_selection",
            "sweep_facts":"every legal pooled fact with its trajectory frequency and source-rated triples, for offline calibration and decision sweeps; empty rated means unrated or unmatched endpoints",
            "labelled_log_p":"proposed mode only, D9: on trajectory 0's first and last actual calls, the exact log P(the labelled facts occur in source order as an ordered subsequence of the chain's document, no known negative present) (plan §A1.7), measured without changing the extraction; the chain's state holds its own drawn values, so this can fall along a correct sampler",
            "widths":"endpoint byte-length buckets 1,2-3,4-7,...,>=1024; pool counts every pooled endpoint, chosen counts final document choices"},
        "overall":overall,"by_source":by_source,
        "labelled_log_p":{"first_call":per_call("first"),"last_call":per_call("last")},
        "documents":documents})
}

#[cfg(test)]
mod tests {
    use super::*;
    use dre_relations::triplet_head::TRIPLET_STEPS;
    use crate::extract::{ExtractionDiagnostics,OutputDiagnostics,RetainedCandidateDiagnostics,RetainedFactDiagnostic};
    use crate::train::production_loop::gold_likelihood::GoldCall;

    fn fact(query:usize,subject:[usize;2],relation:usize,object:[usize;2],score:f32)->RetainedFactDiagnostic {
        RetainedFactDiagnostic{query,subject,relation,object,score,legal:true}
    }

    fn fixture()->(ProductionExample,crate::RelationExtractorConfig){
        use crate::{OntologyConfig,TextConfig,RelationExtractorConfig,fixture_tokenizer_config};
        use dre_text::SentencePieceTokenizer;
        let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"webred:P3373".into(),"webred:P1038".into()],"NO_RELATION".into(),
                vec![crate::ontology::empty_definition(),
                    crate::ontology::RelationDefinition::new("webred:P3373".into(),"Sibling".into(),"The subject is a sibling of the object.".into()),
                    crate::ontology::RelationDefinition::new("webred:P1038".into(),"Relative".into(),"The subject is a relative of the object.".into())]));
        let mut record=crate::data::convert(&json!({
            "id":"tiny","sentence":"SUBJ{Alice} met OBJ{Bob}, her brother.","relation_id":"P3373",
            "num_pos_raters":3,"num_raters":3,
        }),"webred","en","validation",&Default::default()).unwrap();
        record.relations[0].label=config.ontology.labels[1].clone();
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,label)|(label,i)).collect();
        let example=crate::train::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap();
        assert_eq!(&example.record.text[0..5],"Alice");assert_eq!(&example.record.text[10..13],"Bob");
        assert_eq!(&example.record.text[19..26],"brother");
        (example,config)
    }

    fn extraction(facts:Vec<RetainedFactDiagnostic>,chosen:Vec<bool>)->Extraction {
        Extraction{
            output:dre_text::ExtractionOutput{source_id:"tiny".into(),source_text_unchanged:true,calibration_status:"missing".into(),
                entities:Vec::new(),relations:Vec::new(),constraints:Vec::new()},
            step_checks:Vec::new(),slots:Vec::new(),input_ids:Vec::new(),mode:ExtractionMode::ProposedEntities,
            output_diagnostics:OutputDiagnostics{queries:1,..Default::default()},
            diagnostics:Some(ExtractionDiagnostics{same_entity_links:Vec::new(),mention_groups:Vec::new(),hard_repaired_queries:Vec::new(),
                // The expected-F1 output holds the legal facts above 0.5 in these fixtures.
                retained_candidates:RetainedCandidateDiagnostics{decided:facts.iter().map(|fact|fact.legal&&fact.score>0.5).collect(),
                    expected_f1:0.5,facts,chosen}}),
            refinement:Default::default(),step_readouts:Vec::new(),
        }
    }

    #[test]
    fn pool_stages_partition_gold_and_first_last_log_p_are_paired_cpu(){
        let (example,config)=fixture();
        let gold=[0,1,1];
        assert!(example.gold.iter().any(|g|[g.subject,g.object,g.label]==gold));
        let stage=|facts:Vec<RetainedFactDiagnostic>,chosen:Vec<bool>|
            LossDocument::from_extraction(&example,&extraction(facts,chosen),&config,None).stages;
        let below=stage(vec![fact(0,[0,5],1,[10,13],0.4),fact(1,[19,26],1,[10,13],0.9)],vec![false,true]);
        assert_eq!((below.gold,below.outside_top_k,below.decided_facts,below.chosen_facts),(1,1,1,1));
        let removed=stage(vec![fact(0,[0,5],1,[10,13],0.7)],vec![false]);
        assert_eq!(removed.removed_by_document_selection,1,"in the expected-F1 output but not chosen");
        let lost=stage(vec![fact(0,[0,5],1,[10,13],0.7)],vec![true]);
        assert_eq!(lost.lost_after_selection,1,"chosen, but not in the strict metric's final output");
        let wrong=stage(vec![fact(0,[0,5],2,[10,13],0.7)],vec![true]);
        assert_eq!(wrong.relation_not_in_pool,1);
        let mut illegal=fact(0,[0,5],1,[10,13],0.9);illegal.legal=false;
        assert_eq!(stage(vec![illegal],vec![false]).only_illegal_in_pool,1);

        let call=|call:usize,log_probability:f64|GoldCall{call,log_probability,positions:vec![0],..GoldCall::default()};
        let likelihood=DocumentGoldLikelihood{labelled_facts:1,absent_sets:0,exhaustive:false,
            calls:vec![call(1,-3.0),call(TRIPLET_STEPS,-1.0)]};
        let half=DocumentGoldLikelihood{calls:vec![call(1,-2.0)],..likelihood.clone()};
        let unmeasured=LossDocument::from_extraction(&example,&extraction(vec![fact(0,[0,5],1,[10,13],0.4)],vec![false]),&config,None);
        let measured=LossDocument::from_extraction(&example,&extraction(vec![fact(0,[0,5],1,[10,13],0.4)],vec![false]),&config,Some(likelihood));
        let unpaired=LossDocument::from_extraction(&example,&extraction(vec![fact(0,[0,5],1,[10,13],0.4)],vec![false]),&config,Some(half));
        assert_eq!(measured.sweep_facts.iter().map(|fact|(fact.probability,fact.rated.clone())).collect::<Vec<_>>(),vec![(0.4,vec![gold])]);
        let report=report(&[measured,unmeasured,unpaired]);
        assert_eq!(report["overall"]["outside_top_k"],3);
        let (first,last)=(&report["labelled_log_p"]["first_call"]["overall"],&report["labelled_log_p"]["last_call"]["overall"]);
        assert_eq!((first["documents"].as_u64(),last["documents"].as_u64()),(Some(1),Some(1)),"only documents measured at both calls");
        assert_eq!((first["log_p_per_labelled_fact"].as_f64(),last["log_p_per_labelled_fact"].as_f64()),(Some(-3.0),Some(-1.0)));
        assert_eq!(first["document_ids"],json!([example.record.id]));
    }
}
