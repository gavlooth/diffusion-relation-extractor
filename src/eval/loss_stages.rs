//! Diagnostic-only accounting of where each gold triple is lost after decoding: absent from the
//! candidate union, outside the expected-F1 top k, removed by document selection, or lost after
//! selection. Reads the extractor's captured candidate union with each fact's inclusion
//! probability and the decision (design §24.3) and the proposed-mode teacher-forced gold likelihood
//! measured on the same extraction steps; never changes selection or the primary metric.
use std::collections::{BTreeMap,HashMap,HashSet};
use serde::Serialize;
use serde_json::{Value,json};
use dre_relations::triplet_head::TRIPLET_STEPS;
use crate::extract::{Extraction,ExtractionMode};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,SamplerStep};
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
    /// Step-ten teacher-forced gold likelihood at each triple's best slot. With the unavailable
    /// count, the worst-factor counters partition `gold`, and so do the joint-probability decades.
    pub gold_likelihood_unavailable:u64,
    pub gold_all_factors_rank_one:u64,
    pub gold_worst_factor_relation:u64,
    pub gold_worst_factor_subject_start:u64,
    pub gold_worst_factor_subject_end:u64,
    pub gold_worst_factor_object_start:u64,
    pub gold_worst_factor_object_end:u64,
    pub gold_joint_p_ge_1e_1:u64,
    pub gold_joint_p_ge_1e_2:u64,
    pub gold_joint_p_ge_1e_3:u64,
    pub gold_joint_p_ge_1e_4:u64,
    pub gold_joint_p_ge_1e_5:u64,
    pub gold_joint_p_ge_1e_6:u64,
    pub gold_joint_p_lt_1e_6:u64,
    pub pool_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub chosen_endpoint_widths:[u64;WIDTH_BUCKETS],
    pub gold_mention_widths:[u64;WIDTH_BUCKETS],
}
impl LossStages {
    fn add(&mut self,other:&Self){
        macro_rules! sum{($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(documents,gold,output,pair_not_in_pool,relation_not_in_pool,only_illegal_in_pool,outside_top_k,
            removed_by_document_selection,lost_after_selection,gold_mentions,gold_mentions_in_pool,
            pool_facts,pool_legal_facts,decided_facts,chosen_facts,
            gold_likelihood_unavailable,gold_all_factors_rank_one,gold_worst_factor_relation,gold_worst_factor_subject_start,
            gold_worst_factor_subject_end,gold_worst_factor_object_start,gold_worst_factor_object_end,
            gold_joint_p_ge_1e_1,gold_joint_p_ge_1e_2,gold_joint_p_ge_1e_3,gold_joint_p_ge_1e_4,gold_joint_p_ge_1e_5,
            gold_joint_p_ge_1e_6,gold_joint_p_lt_1e_6);
        for (left,right) in [(&mut self.pool_endpoint_widths,&other.pool_endpoint_widths),
            (&mut self.chosen_endpoint_widths,&other.chosen_endpoint_widths),(&mut self.gold_mention_widths,&other.gold_mention_widths)] {
            for (total,value) in left.iter_mut().zip(right){*total+=value;}
        }
    }
    fn count_gold_likelihood(&mut self,ranks:&[Option<u32>;5],joint_log_p:f32){
        *match worst_factor(ranks) {
            None=>&mut self.gold_all_factors_rank_one,
            Some(0)=>&mut self.gold_worst_factor_relation,
            Some(1)=>&mut self.gold_worst_factor_subject_start,
            Some(2)=>&mut self.gold_worst_factor_subject_end,
            Some(3)=>&mut self.gold_worst_factor_object_start,
            Some(_)=>&mut self.gold_worst_factor_object_end,
        }+=1;
        *match joint_probability_decade(joint_log_p) {
            0=>&mut self.gold_joint_p_ge_1e_1,
            1=>&mut self.gold_joint_p_ge_1e_2,
            2=>&mut self.gold_joint_p_ge_1e_3,
            3=>&mut self.gold_joint_p_ge_1e_4,
            4=>&mut self.gold_joint_p_ge_1e_5,
            5=>&mut self.gold_joint_p_ge_1e_6,
            _=>&mut self.gold_joint_p_lt_1e_6,
        }+=1;
    }
    fn worst_factor_total(&self)->u64 {
        self.gold_all_factors_rank_one+self.gold_worst_factor_relation+self.gold_worst_factor_subject_start
            +self.gold_worst_factor_subject_end+self.gold_worst_factor_object_start+self.gold_worst_factor_object_end
    }
    fn joint_decade_total(&self)->u64 {
        self.gold_joint_p_ge_1e_1+self.gold_joint_p_ge_1e_2+self.gold_joint_p_ge_1e_3+self.gold_joint_p_ge_1e_4
            +self.gold_joint_p_ge_1e_5+self.gold_joint_p_ge_1e_6+self.gold_joint_p_lt_1e_6
    }
}

/// Worst-ranked factor in R, SS, SE, OS, OE order: the first whose gold value has zero probability,
/// otherwise the largest rank above one (the earlier factor on ties). `None` when every rank is one.
fn worst_factor(ranks:&[Option<u32>;5])->Option<usize> {
    if let Some(field)=ranks.iter().position(Option::is_none) {return Some(field);}
    let (field,rank)=ranks.iter().flatten().enumerate()
        .fold((0,1),|(field,rank),(candidate,&value)|if value>rank {(candidate,value)} else {(field,rank)});
    (rank>1).then_some(field)
}

/// 0 for p≥1e-1, 1 for [1e-2,1e-1), …, 5 for [1e-6,1e-5), 6 below 1e-6 (including zero or undefined).
fn joint_probability_decade(log_p:f32)->usize {
    (1..=6).find(|&decade|f64::from(log_p)>=-(decade as f64)*std::f64::consts::LN_10).map_or(6,|decade|decade-1)
}

/// One legal candidate fact for offline calibration and decision sweeps: its trajectory-mean
/// inclusion probability and the source-rated triples it resolves to (empty when unrated or unmatched).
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
    /// Proposed mode only: teacher-forced gold likelihood measured on this extraction's steps.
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
        // Candidate facts resolved to exact gold entity identities.
        let endpoints=pool.facts.iter().map(|fact|(
            exact_entity_matches(record,std::iter::once((fact.subject[0],fact.subject[1]))),
            exact_entity_matches(record,std::iter::once((fact.object[0],fact.object[1]))))).collect::<Vec<_>>();
        let scored_triples=pool.facts.iter().zip(&endpoints).map(|(fact,(subjects,objects))|{
            let Ok(native)=crate::schema_domain::native_label(config,&example.output_schema,fact.relation) else{return Vec::new();};
            subjects.iter().flat_map(|&s|objects.iter().map(move|&o|(s,o)))
                .filter(|&(s,o)|rated.contains(&(s,o))&&record.relation_judgement(s,o,native).is_some())
                .map(|(s,o)|[s,o,fact.relation]).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        // The decision without document constraints: the expected-F1 top k of the legal facts.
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
        // Step-ten likelihood at the best slot, for every triple whose ranks were measured.
        let measured=gold_likelihood.iter().flat_map(|likelihood|&likelihood.triples).filter_map(|triple|triple.steps.iter()
            .find(|step|step.step==TRIPLET_STEPS).and_then(|step|step.factor_rank.map(|ranks|(triple.triple,(ranks,step.joint_log_p)))))
            .collect::<HashMap<_,_>>();
        for triple in &gold {
            match measured.get(triple) {
                Some((ranks,joint_log_p))=>stages.count_gold_likelihood(ranks,*joint_log_p),
                None=>stages.gold_likelihood_unavailable+=1,
            }
        }
        assert_eq!(stages.worst_factor_total()+stages.gold_likelihood_unavailable,stages.gold,"worst factors must partition gold triples");
        assert_eq!(stages.joint_decade_total()+stages.gold_likelihood_unavailable,stages.gold,"joint decades must partition gold triples");
        let sweep_facts=pool.facts.iter().zip(scored_triples).filter(|(fact,_)|fact.legal)
            .map(|(fact,rated)|SweepFact{probability:fact.score,rated}).collect();
        let mut gold_triples=gold.into_iter().collect::<Vec<_>>();gold_triples.sort_unstable();
        Self{id:record.id.clone(),source:record.source.clone(),language:record.language.clone(),stages,gold_triples,sweep_facts,gold_likelihood}
    }
}

pub(super) fn report(documents:&[LossDocument])->Value {
    let mut by_source:BTreeMap<&str,LossStages>=BTreeMap::new();let mut overall=LossStages::default();
    let mut joint_nll:BTreeMap<&str,Vec<Vec<f32>>>=BTreeMap::new();
    let mut sampler:BTreeMap<&str,Vec<&[SamplerStep]>>=BTreeMap::new();
    for document in documents {
        overall.add(&document.stages);
        by_source.entry(document.source.as_str()).or_default().add(&document.stages);
        if let Some(likelihood)=document.gold_likelihood.as_ref().filter(|likelihood|likelihood.joint_nll.len()==TRIPLET_STEPS) {
            joint_nll.entry(document.source.as_str()).or_default().push(likelihood.joint_nll.clone());
        }
        if let Some(likelihood)=document.gold_likelihood.as_ref().filter(|likelihood|likelihood.sampler.len()==TRIPLET_STEPS) {
            sampler.entry(document.source.as_str()).or_default().push(&likelihood.sampler);
        }
    }
    // Per call: means over exhaustive documents of each side's statistics and of the forward recovery.
    let sampler_means=|rows:&[&&[SamplerStep]]|{
        let mean=|value:&dyn Fn(&SamplerStep)->f64|(0..TRIPLET_STEPS).map(|step|
            rows.iter().map(|row|value(&row[step])).sum::<f64>()/rows.len().max(1) as f64).collect::<Vec<_>>();
        let side=|forward:bool|{let pick=move |step:&SamplerStep|if forward {step.forward} else {step.chain};
            json!({"materialised":mean(&|step|pick(step).materialised as f64),"map_positive":mean(&|step|pick(step).map_positive as f64),
                "count_mean":mean(&|step|pick(step).count_mean)})};
        json!({"documents":rows.len(),"chain":side(false),"forward":side(true),
            "forward_recovery_nll":mean(&|step|f64::from(step.forward_recovery_nll))})
    };
    let sampler_comparison=json!({"overall":sampler_means(&sampler.values().flatten().collect::<Vec<_>>()),
        "by_source":sampler.iter().map(|(source,rows)|(*source,sampler_means(&rows.iter().collect::<Vec<_>>()))).collect::<BTreeMap<_,_>>()});
    let step_means=|rows:&[&Vec<f32>]|json!({"documents":rows.len(),"steps":(0..TRIPLET_STEPS).map(|step|
        rows.iter().map(|row|f64::from(row[step])).sum::<f64>()/rows.len().max(1) as f64).collect::<Vec<_>>()});
    let validation_joint_nll=json!({"overall":step_means(&joint_nll.values().flatten().collect::<Vec<_>>()),
        "by_source":joint_nll.iter().map(|(source,rows)|(*source,step_means(&rows.iter().collect::<Vec<_>>()))).collect::<BTreeMap<_,_>>()});
    json!({"diagnostic_only":true,
        "semantics":{"pool":"the final readout's candidate union: legal facts proposed by any trajectory through the final call, each with its trajectory-mean inclusion probability (design §24.3)",
            "decision":"the legal facts ranked by inclusion probability, cut at the size of largest expected F1 under the count law (design §24.3); ignores document constraints",
            "stages":"output; pair_not_in_pool (no candidate with exact gold subject and object mentions); relation_not_in_pool (pair present, never with gold relation); only_illegal_in_pool; outside_top_k (no legal gold candidate is in the expected-F1 top k); removed_by_document_selection (a gold candidate in the top k, but not chosen under ontology/document constraints, linking or the duplicate rule); lost_after_selection",
            "sweep_facts":"every legal candidate with its inclusion probability and source-rated triples, for offline calibration and decision sweeps; empty rated means unrated or unmatched endpoints",
            "gold_likelihood":"proposed mode only; gold is queried without changing proposals or state. Each actual extraction circuit of trajectory 0 scores the disjoint union of exact subject/object mention token/byte events with document root, local states and other slots integrated out. Other gold triples are not conditioned on. Chain-rule factors in order R,SS,SE,OS,OE use nested gold-prefix event ratios and sum to joint_log_p. best_slot maximizes the complete gold event; training_slot is the fixed source-order prefix slot. First/final factor ranks count non-gold values strictly above the best gold value given the same gold prefix; support counts nonzero-probability values. Relation support is the full legal inventory including EMPTY, endpoint support every raw source byte summed over legal pointer encodings. Null rank means zero gold support; null log probability means zero support or an undefined ratio after zero prefix support",
            "gold_likelihood_counters":"final step at the best slot. gold_worst_factor_* counts the largest rank (first zero-probability factor, earlier factor on ties); gold_all_factors_rank_one when all factors rank one. gold_joint_p_ge_1e_k partitions probability decades; below1e-6 includes zero. unavailable includes every provided-mode gold triple",
            "validation_joint_nll":"per document, weight1 clean known-target joint likelihood on each actual extraction circuit with the fixed source-order assignment: positive document-event NLL plus conditional EMPTY document-event NLL under exhaustive labels, with document-mean weighting and no target-count normalization. One logical document has weight1. No scheduled gold-relation intervention or 1/K step weighting. Training draws forward states and attaches one denoising pass. Means are over documents. The chain's state is evidence about its own clean draw, not about this gold, so this number can fall along a correct sampler",
            "sampler_comparison":"D6, no gradient, exhaustive documents, per call: the same statistics of the reverse chain's state and of a forward corruption of the gold document at the same noise level (read with the zero self-conditioning input): count-state materialised slots, slots whose state MAP relation is not EMPTY, and the denoiser's E[C|S]. Their means agree in expectation when the model's law equals the data law. forward_recovery_nll is -log P(X|S_j) of the gold document X that generated the forward state (its first source alternatives, count exactly L). Differences are not attributed to training on the chain's own states",
            "widths":"endpoint byte-length buckets 1,2-3,4-7,...,>=1024; pool counts every candidate endpoint, chosen counts final document choices"},
        "overall":overall,"by_source":by_source,"validation_joint_nll":validation_joint_nll,"sampler_comparison":sampler_comparison,
        "gold_likelihood_seconds":documents.iter().filter_map(|document|document.gold_likelihood.as_ref()).map(|likelihood|likelihood.seconds).sum::<f64>(),
        "documents":documents})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{ExtractionDiagnostics,OutputDiagnostics,RetainedCandidateDiagnostics,RetainedFactDiagnostic};
    use crate::train::production_loop::gold_likelihood::{GoldFactorStep,GoldTripleLikelihood};

    fn fact(query:usize,subject:[usize;2],relation:usize,object:[usize;2],score:f32)->RetainedFactDiagnostic {
        RetainedFactDiagnostic{query,subject,relation,object,score,legal:true}
    }

    #[test]
    fn worst_factor_and_joint_decades_cpu(){
        assert_eq!(worst_factor(&[Some(1);5]),None);
        assert_eq!(worst_factor(&[Some(2),Some(4),Some(4),Some(1),Some(1)]),Some(1),"ties go to the earlier factor");
        assert_eq!(worst_factor(&[Some(9),Some(1),None,None,Some(1)]),Some(2),"the first zero-probability factor is worst");
        assert_eq!(worst_factor(&[Some(1),Some(1),Some(1),Some(1),Some(7)]),Some(4));
        for (log_p,decade) in [(0.0,0),(-2.0,0),(-3.0,1),(-6.0,2),(-13.0,5),(-14.0,6),(f32::NEG_INFINITY,6),(f32::NAN,6)] {
            assert_eq!(joint_probability_decade(log_p),decade,"log p {log_p}");
        }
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
            integration_probe:None,
            diffusion_times:Vec::new(),
            output:dre_text::ExtractionOutput{source_id:"tiny".into(),source_text_unchanged:true,calibration_status:"missing".into(),
                entities:Vec::new(),relations:Vec::new(),constraints:Vec::new()},
            step_checks:Vec::new(),slots:Vec::new(),input_ids:Vec::new(),mode:ExtractionMode::ProposedEntities,
            average_refinement_steps:10.0,slot_steps:Vec::new(),output_diagnostics:OutputDiagnostics{queries:1,..Default::default()},
            diagnostics:Some(ExtractionDiagnostics{same_entity_links:Vec::new(),duplicate_links:Vec::new(),mention_groups:Vec::new(),
                duplicate_representatives:Vec::new(),hard_repaired_queries:Vec::new(),report_slot_indices:Vec::new(),
                // The decision's top k holds the legal facts above 0.5 in these fixtures.
                retained_candidates:RetainedCandidateDiagnostics{decided:facts.iter().map(|fact|fact.legal&&fact.score>0.5).collect(),
                    expected_f1:0.5,facts,chosen}}),
            refinement:Default::default(),step_readouts:Vec::new(),
        }
    }

    #[test]
    fn inclusion_stages_and_final_step_likelihood_partition_gold_cpu(){
        let (example,config)=fixture();
        let gold=[0,1,1];
        assert!(example.gold.iter().any(|g|[g.subject,g.object,g.label]==gold));
        let stage=|facts:Vec<RetainedFactDiagnostic>,chosen:Vec<bool>|
            LossDocument::from_extraction(&example,&extraction(facts,chosen),&config,None).stages;
        let below=stage(vec![fact(0,[0,5],1,[10,13],0.4),fact(1,[19,26],1,[10,13],0.9)],vec![false,true]);
        assert_eq!((below.gold,below.outside_top_k,below.decided_facts,below.chosen_facts),(1,1,1,1));
        assert_eq!(below.gold_likelihood_unavailable,1,"no measurement leaves every gold triple unavailable");
        let removed=stage(vec![fact(0,[0,5],1,[10,13],0.7)],vec![false]);
        assert_eq!(removed.removed_by_document_selection,1,"in the top k but not chosen");
        let lost=stage(vec![fact(0,[0,5],1,[10,13],0.7)],vec![true]);
        assert_eq!(lost.lost_after_selection,1,"chosen, but not in the strict metric's final output");
        let wrong=stage(vec![fact(0,[0,5],2,[10,13],0.7)],vec![true]);
        assert_eq!(wrong.relation_not_in_pool,1);
        let mut illegal=fact(0,[0,5],1,[10,13],0.9);illegal.legal=false;
        assert_eq!(stage(vec![illegal],vec![false]).only_illegal_in_pool,1);

        let step=|step:usize,factor_rank:Option<[Option<u32>;5]>|GoldFactorStep{step,best_slot:0,joint_log_p:-5.0,
            factor_log_p:[-1.0;5],factor_rank,factor_support:factor_rank.map(|_|[3;5]),training_slot:0,
            training_joint_log_p:-5.0,training_factor_log_p:[-1.0;5],training_slot_empty_log_p:-0.5,
            rematched_slot:Some(0),rematched_joint_log_p:Some(-5.0),rematched_factor_log_p:Some([-1.0;5])};
        let likelihood=DocumentGoldLikelihood{unavailable:None,seconds:0.5,projection:Vec::new(),training_assignment:vec![0],joint_nll:vec![0.25;TRIPLET_STEPS],
            positive_nll:vec![0.2;TRIPLET_STEPS],conditional_empty_nll:vec![0.05;TRIPLET_STEPS],
            fixed_events:None,fixed_event_sha256_by_step:Vec::new(),
            sampler:(0..TRIPLET_STEPS).map(|step|{let statistics=|count:f64|crate::train::production_loop::gold_likelihood::StateStatistics{
                materialised:3,map_positive:step%3,count_mean:count};
                SamplerStep{chain:statistics(2.0),forward:statistics(1.5),forward_recovery_nll:0.5}}).collect(),
            triples:vec![GoldTripleLikelihood{triple:gold,steps:vec![step(1,Some([Some(5);5])),step(2,None),
                step(TRIPLET_STEPS,Some([Some(1),Some(3),Some(1),Some(3),Some(2)]))]}]};
        let unmeasured=LossDocument::from_extraction(&example,&extraction(vec![fact(0,[0,5],1,[10,13],0.4)],vec![false]),&config,None);
        let measured=LossDocument::from_extraction(&example,&extraction(vec![fact(0,[0,5],1,[10,13],0.4)],vec![false]),&config,Some(likelihood));
        let stages=&measured.stages;
        assert_eq!((stages.gold_likelihood_unavailable,stages.gold_worst_factor_subject_start,stages.gold_joint_p_ge_1e_3),(0,1,1),
            "the final step decides the worst factor and the joint decade");
        assert_eq!((stages.worst_factor_total(),stages.joint_decade_total()),(1,1));
        assert_eq!(measured.sweep_facts.iter().map(|fact|(fact.probability,fact.rated.clone())).collect::<Vec<_>>(),vec![(0.4,vec![gold])]);
        let report=report(&[measured,unmeasured]);
        assert_eq!(report["overall"]["gold_likelihood_unavailable"],1);
        assert_eq!(report["overall"]["outside_top_k"],2);
        assert_eq!(report["validation_joint_nll"]["overall"]["documents"],1);
        assert_eq!(report["validation_joint_nll"]["overall"]["steps"][9],0.25);
        assert_eq!(report["sampler_comparison"]["overall"]["documents"],1);
        assert_eq!(report["sampler_comparison"]["overall"]["chain"]["count_mean"][4],2.0);
        assert_eq!(report["sampler_comparison"]["overall"]["forward"]["count_mean"][4],1.5);
        assert_eq!(report["sampler_comparison"]["overall"]["forward"]["map_positive"][4],1.0);
        assert_eq!(report["sampler_comparison"]["overall"]["forward_recovery_nll"][0],0.5);
        assert_eq!(report["gold_likelihood_seconds"],0.5);
    }
}
