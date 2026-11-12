//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::gold_likelihood;

pub(super) const JOINT_METRIC_PASSES: usize = 1;
pub(super) const TRAINING_TARGET_METRIC_START: usize = 54;
pub(super) const TRAINING_TARGET_DEPTHS: usize = dre_relations::triplet_head::TRIPLET_STEPS;
pub(super) const TRAINING_TARGET_CELLS: usize = 2 * TRAINING_TARGET_DEPTHS;
pub(super) const JOINT_METRIC_WIDTH: usize = TRAINING_TARGET_METRIC_START + 5 * TRAINING_TARGET_CELLS;
pub(super) const JOINT_METRIC_VALUES: usize = JOINT_METRIC_PASSES * JOINT_METRIC_WIDTH;

pub(super) fn denoising_values_report<T:Copy+Into<f64>+Serialize>(v:&[T])->Value {
    let count=|index:usize|Into::<f64>::into(v[index]) as u64;
    let targets=|field:usize|{
        let start=TRAINING_TARGET_METRIC_START+field*TRAINING_TARGET_CELLS;
        [&v[start..start+TRAINING_TARGET_DEPTHS],&v[start+TRAINING_TARGET_DEPTHS..start+TRAINING_TARGET_CELLS]]
    };
    let target_count=|field:usize|targets(field).into_iter().flatten()
        .map(|&value|Into::<f64>::into(value) as u64).sum::<u64>();
    json!({"joint_nll":v[0],"known_targets":count(1),"invalid_draws":count(2),"total_draws":count(3),
        "coverage_loss":v[4],"noise_level":v[5],"negative_tuple_complement_loss":v[6],
        "same_entity_loss":v[7],"duplicate_loss":v[8],"evidence_loss":v[9],"executed_query_rows":count(10),
        "evidence_strengths":&v[11..20],"draw_probability_roundoff_clamps":count(20),
        "field_visibility":&v[21..30],"shown_field_share":v[30],
        "own_prediction_share":v[31],"field_entropy":&v[32..41],
        "prefix_documents_all_hidden_by_input_depth":&v[41..45],
        "prefix_documents_corrupted_by_input_depth":&v[45..49],
        "detached_passes":count(49),"positive_loss":v[50],"conditional_empty_loss":v[51],
        "explicit_partial_negative_loss":v[52],"source_false_loss":v[53],
        "positive_targets":target_count(2),"empty_targets":target_count(3),
        "empty_eligible_documents_by_origin_input_depth":targets(0),
        "documents_with_empty_targets_by_origin_input_depth":targets(1),
        "positive_targets_by_origin_input_depth":targets(2),
        "empty_targets_by_origin_input_depth":targets(3),
        "conditional_empty_loss_by_origin_input_depth":targets(4)})
}

pub(super) fn denoising_report(values:&[f64;JOINT_METRIC_VALUES])->Value {
    json!({"denoising_pass":denoising_values_report(values),
        "joint_nll_semantics":"clean-target joint event likelihood, noise weight1; positive joint plus conditional EMPTY only for exhaustive labels; each document divided by max(1,positive gold count) and logical documents",
        "field_components":["R","SS_token","SE_token","OS_token","OE_token","SS_byte","SE_byte","OS_byte","OE_byte"],
        "training_passes":"detached all-hidden matching/inventory; each own-prediction document selects input depth uniformly1..K-1 on a dedicated indexed stream; first hidden-field update then full revisable prefix updates; one attached clean-target pass",
        "negative_normalization":"weight1; explicit rated tuples once per unmatched owner divided by positive normalizer and logical documents; retained source-false raw tuples unique per owner, excluding explicit partial events, averaged real-entity/other groups then documents",
        "prefix_depth_zero":"corrupted input without own-prediction advance; detached_passes counts physical passes, not averaged document depths",
        "target_exposure_axes":{"origin":["ALL_HIDDEN","CORRUPTED"],"origin_semantics":"sampled noise equals1 versus differs from1; not dataset source or realized shown-field count","input_depth":"0 is the attached first pass; 1..3 attach after that many own-state updates, as sampled and actually applied; not the supervised pass number"},
        "target_exposure_semantics":"document occurrences and clean target events counted once at the attached pass, including zero-loss targets; only ReDocRED is EMPTY-eligible, including eligible documents with no spare slots; partial sources have no EMPTY targets",
        "conditional_empty_normalization":"each document's joint conditional EMPTY NLL divided by its EMPTY target count and logical batch documents, multiplied by configured empty_loss_weight; depth contributions sum to conditional_empty_loss, not a per-depth mean"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub denoising_metrics:Tensor<2>,pub gradients:Option<GradientsParams>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub denoising_wall_seconds:[f64;JOINT_METRIC_PASSES],
    #[cfg(test)]
    pub source_adjoints:Option<[Tensor<3>;2]>,
    #[cfg(test)]
    pub relation_adjoint:Option<Tensor<2>>,
}
impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        Self {total:Tensor::zeros([1],device),
            denoising_metrics:Tensor::zeros([JOINT_METRIC_PASSES,JOINT_METRIC_WIDTH],device),
            gradients:None,tokens,slots:0,byte_classes:0,
            timing:Default::default(),denoising_wall_seconds:[0.0;JOINT_METRIC_PASSES],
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
