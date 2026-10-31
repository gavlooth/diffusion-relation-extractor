//! Explicit configuration construction for the one-time shape-checked v10 transfer.
use serde_json::Value;
use crate::{RelationExtractorConfig,TextConfig,OntologyConfig,OptimizerConfig};
use super::production_loop::ProductionOptions;

pub fn config_from_v10(value:&Value,options:&ProductionOptions)->Result<RelationExtractorConfig,String> {
    if value["model"]!=super::triplet_import::V10_MODEL||value["learned_output_policy"]!=super::triplet_import::V10_POLICY {
        return Err("configuration transfer requires the explicit v10 source identity".into());
    }
    let field=|key:&str|value.get(key).cloned().ok_or_else(||format!("source config is missing {key}"));
    let text:TextConfig=serde_json::from_value(field("text")?).map_err(|e|e.to_string())?;
    let ontology:OntologyConfig=serde_json::from_value(field("ontology")?).map_err(|e|e.to_string())?;
    let mut config=RelationExtractorConfig::for_tokenizer(text,ontology);
    let mut encoder=field("encoder")?;
    // This import deliberately changes attention behavior; tensor shapes and ParamIds are unchanged.
    super::radius24_conversion::remove_radius128_encoder_fields(&mut encoder)?;
    config.encoder=serde_json::from_value(encoder).map_err(|e|e.to_string())?;
    config.output_schemas=serde_json::from_value(field("output_schemas")?).map_err(|e|e.to_string())?;
    config.default_output_schema=serde_json::from_value(field("default_output_schema")?).map_err(|e|e.to_string())?;
    config.schema_policy=field("schema_policy")?.as_str().ok_or("source schema policy must be a string")?.to_owned();
    let mut prior=field("mention_head")?;
    let prior_fields=prior.as_object_mut().ok_or("source H2 prior config must be present")?;
    for retired in ["byte_alternatives","rho","score_threshold"] {prior_fields.remove(retired);}
    if prior_fields.remove("radius").and_then(|radius|radius.as_u64())!=Some(128) {
        return Err("v10 import requires the declared source radius128 span prior".into());
    }
    config.span_prior=serde_json::from_value(prior).map_err(|e|e.to_string())?;
    let guidance=&value["guidance"];
    config.guidance.constraint_specs=serde_json::from_value(guidance["constraint_specs"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_component_slots=serde_json::from_value(guidance["max_component_slots"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_assignments=serde_json::from_value(guidance["max_assignments"].clone()).map_err(|e|e.to_string())?;
    config.guidance.max_total_assignments=serde_json::from_value(guidance["max_total_assignments"].clone()).map_err(|e|e.to_string())?;
    if options.precision!=config.encoder.precision{return Err("import must retain the exact source encoder execution precision".into());}
    let head=&value["denoiser"];
    let integer=|name:&str|head[name].as_u64().and_then(|n|usize::try_from(n).ok()).ok_or_else(||format!("source denoiser {name} must be an integer"));
    config.denoiser.precision=serde_json::from_value(head["precision"].clone()).map_err(|e|e.to_string())?;
    config.denoiser.hidden=integer("hidden")?;config.denoiser.heads=integer("heads")?;config.denoiser.head_dim=integer("head_dim")?;
    config.denoiser.graph_hidden=integer("graph_hidden")?;config.denoiser.labels=integer("labels")?;config.denoiser.circuit_states=integer("circuit_states")?;
    config.denoiser.slot_chunk=options.slot_chunk;
    config.train.optimizer=serde_json::from_value::<OptimizerConfig>(value["train"]["optimizer"].clone()).map_err(|e|e.to_string())?;
    if options.learning_rate!=config.train.optimizer.learning_rate||options.warmup_steps!=config.train.optimizer.warmup_steps {
        return Err("one-time import options must retain the exact source optimizer profile".into());
    }
    config.train.freeze_encoder=options.freeze_encoder;
    config.train.max_document_tokens=config.encoder.max_tokens;
    config.train.sampling_seed=options.seed;
    config.validate().map_err(|e|e.to_string())?;Ok(config)
}

#[cfg(test)]
#[path = "triplet_conversion_tests.rs"]
mod tests;
