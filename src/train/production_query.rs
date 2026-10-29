//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;

pub(super) const JOINT_METRIC_ROUNDS: usize = 10;
pub(super) const JOINT_METRIC_WIDTH: usize = 11;
pub(super) const JOINT_METRIC_VALUES: usize = JOINT_METRIC_ROUNDS * JOINT_METRIC_WIDTH;

pub(super) fn joint_round_report(values: &[f64; JOINT_METRIC_VALUES]) -> Value {
    json!({"rounds": values.chunks_exact(JOINT_METRIC_WIDTH).enumerate().map(|(round,v)|
        json!({"round":round+1,"joint_nll":v[0],"known_targets":v[1] as u64,
            "invalid_draws":v[2] as u64,"total_draws":v[3] as u64,
            "coverage_loss":v[4],"tuple_ranking_loss":v[5],"remask_ranking_loss":v[6],
            "same_entity_loss":v[7],"duplicate_loss":v[8],"evidence_loss":v[9],"executed_query_rows":v[10] as u64}))
        .collect::<Vec<_>>(),"joint_nll_semantics":"document/known-target normalized contributions, each weighted 1/10",
        "recurrence":"ten actual rounds; detached own-draw feedback; no bank or fixed-pair objective"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub pointer:Tensor<1>,pub energy:Tensor<1>,pub fact_output:Tensor<1>,
    pub duplicate_fact:Tensor<1>,pub same_entity:Tensor<1>,pub joint_nll:Tensor<1>,pub evidence:Tensor<1>,
    pub joint_known_queries:usize,pub joint_round_metrics:Tensor<2>,pub gradients:Option<GradientsParams>,
    pub head_known:[usize;4],pub head_positive:[usize;4],pub tokens:usize,pub slots:usize,
    pub matched:usize,pub supervised:usize,pub proposed_documents:usize,
}
impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        let zero=||Tensor::zeros([1],device);
        Self {total:zero(),pointer:zero(),energy:zero(),fact_output:zero(),duplicate_fact:zero(),same_entity:zero(),
            joint_nll:zero(),evidence:zero(),joint_known_queries:0,joint_round_metrics:Tensor::zeros([JOINT_METRIC_ROUNDS,JOINT_METRIC_WIDTH],device),
            gradients:None,head_known:[0;4],head_positive:[0;4],tokens,slots:0,matched:0,supervised:0,proposed_documents:0}
    }
}
pub(super) fn phase2_slot_count(example:&ProductionExample,_config:&RelationExtractorConfig,_step:usize,_rng_seed:u64)->usize {
    dre_relations::triplet_head::TripletDenoiserConfig::query_count(example.tokenized.len())
}
pub(crate) fn phase2_plans(examples:&[ProductionExample],config:&RelationExtractorConfig,limits:&MicrobatchLimits,
    step:usize,rng_seed:u64)->Result<Vec<PlannedMicrobatch>,String> {
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    let queries=examples.iter().map(|example|phase2_slot_count(example,config,step,rng_seed)).collect::<Vec<_>>();
    plan_query_microbatches(&lengths,&queries,limits)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,consumed_tokens:u64,occurrence_offset:usize,pad:u32,
    logical_documents:usize,device:&Device)->Result<JointObjective,String> {
    triplet::objective(model,config,examples,physical,step,rng_seed,consumed_tokens,occurrence_offset,pad,logical_documents,device)
}

#[cfg(test)]
mod exp004_tests {
    use super::*;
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
            OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:r".into()],"NO_RELATION".into()));
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
        (super::super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap(),config)
    }
}
