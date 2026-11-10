//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::gold_likelihood;

pub(super) const JOINT_METRIC_ROUNDS: usize = 10;
pub(super) const JOINT_METRIC_WIDTH: usize = 30;
pub(super) const JOINT_METRIC_VALUES: usize = JOINT_METRIC_ROUNDS * JOINT_METRIC_WIDTH;

pub(super) fn joint_round_values_report<T:Copy+Into<f64>+Serialize>(v:&[T])->Value {
    let count=|index:usize|Into::<f64>::into(v[index]) as u64;
    json!({"joint_nll":v[0],"known_targets":count(1),"invalid_draws":count(2),"total_draws":count(3),
        "coverage_loss":v[4],"candidate_score_loss":v[5],"negative_tuple_complement_loss":v[6],
        "same_entity_loss":v[7],"duplicate_loss":v[8],"evidence_loss":v[9],"executed_query_rows":count(10),
        "feedback_strengths":&v[11..20],"draw_probability_roundoff_clamps":count(20),
        "feedback_field_gates":&v[21..30]})
}

pub(super) fn joint_round_report(values:&[f64;JOINT_METRIC_VALUES])->Value {
    json!({"rounds":values.chunks_exact(JOINT_METRIC_WIDTH).enumerate().map(|(round,values)|{
        let mut value=joint_round_values_report(values);value["round"]=json!(round+1);value
    }).collect::<Vec<_>>(),
        "joint_nll_semantics":"positive joint plus explicitly weighted conditional EMPTY event; each document divided by max(1,positive gold count) and all logical documents; each round weighted 1/10",
        "feedback_fields":["R","SS_token","SE_token","OS_token","OE_token","SS_byte","SE_byte","OS_byte","OE_byte"],
        "candidate_score_loss_semantics":"round ten only; gold aliases and known-false proposals separately averaged against their own EMPTY, then averaged over logical documents",
        "recurrence":"ten actual GPU sampled-pool rounds; detached own-circuit signed marginal/byte evidence only; alternating half-document loss-only relation evidence after round one; no MLP scores or tuple mixture in recurrence"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub joint_round_metrics:Tensor<2>,pub gradients:Option<GradientsParams>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub round_wall_seconds:[f64;JOINT_METRIC_ROUNDS],
    #[cfg(test)]
    pub source_adjoints:Option<[Tensor<3>;2]>,
    #[cfg(test)]
    pub relation_adjoint:Option<Tensor<2>>,
}
impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        Self {total:Tensor::zeros([1],device),
            joint_round_metrics:Tensor::zeros([JOINT_METRIC_ROUNDS,JOINT_METRIC_WIDTH],device),
            gradients:None,tokens,slots:0,byte_classes:0,
            timing:Default::default(),round_wall_seconds:[0.0;JOINT_METRIC_ROUNDS],
            #[cfg(test)]
            source_adjoints:None,
            #[cfg(test)]
            relation_adjoint:None}
    }
}
pub(super) fn triplet_slot_count(example:&ProductionExample)->usize {
    dre_relations::triplet_head::TripletDenoiserConfig::query_count(example.tokenized.len())
}
pub(crate) fn triplet_plans(examples:&[ProductionExample],limits:&MicrobatchLimits)->Result<Vec<PlannedMicrobatch>,String> {
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    let queries=examples.iter().map(triplet_slot_count).collect::<Vec<_>>();
    plan_query_microbatches(&lengths,&queries,limits)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn triplet_objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,occurrence_offset:usize,pad:u32,
    tokenizer:&dre_text::SentencePieceTokenizer,device:&Device)->Result<JointObjective,String> {
    triplet::objective(model,config,examples,physical,step,rng_seed,occurrence_offset,pad,tokenizer,device)
}

#[cfg(test)]
mod exp004_tests {
    use super::*;
    /// Explicit metadata for intentionally invented test predicates, never runtime ontology inference.
    pub(super) fn refresh_schemas(config:&mut RelationExtractorConfig){
        config.ontology.relations=config.ontology.labels.iter().enumerate().map(|(index,id)|{
            if id==&config.ontology.no_relation{return crate::ontology::empty_definition();}
            config.ontology.relations.iter().find(|definition|&definition.id==id).cloned()
                .unwrap_or_else(||crate::ontology::RelationDefinition::new(id.clone(),
                    format!("Fixture relation {index}"),format!("The fixture subject has semantic relation number {index} to its object.")))
        }).collect();
        config.output_schemas=crate::schema_domain::schemas_for_ontology(&config.ontology).unwrap().0;
    }
    pub(super) fn example()->(ProductionExample,RelationExtractorConfig) {
        let record=serde_json::from_value(json!({"id":"triplet-query-data","text":"Alice founded Acme. Bob.",
            "entities":[{"id":0,"mentions":[{"start":1,"end":4,"text":"lic"}],"entity_type":"PER","source_id":null},
                {"id":1,"mentions":[{"start":14,"end":18,"text":"Acme"}],"entity_type":"ORG","source_id":null},
                {"id":2,"mentions":[{"start":20,"end":23,"text":"Bob"}],"entity_type":"PER","source_id":null}],
            "relations":[{"subject":0,"object":1,"label":"redocred:r","evidence":[],"evidence_granularity":null,"metadata":null}],
            "language":"en","source":"redocred","split":"train","licence":"fixture","annotation_quality":"human",
            "text_origin":"released_raw_text","source_id":null,"source_title":null,"converter_version":"triplet-test"})).unwrap();
        let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:r".into()],"NO_RELATION".into(),
                vec![crate::ontology::empty_definition(),
                    crate::ontology::RelationDefinition::new("redocred:r".into(),"Founded".into(),
                    "The subject founded the organization named by the object.".into())]));
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
        (super::super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap(),config)
    }
}
