//! Explicit native output schemas shared by training and extraction.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock};

use burn::prelude::*;
use dre_relations::{SlotPlan, joint_circuit::RelationDomains};

use crate::config::{OntologyConfig, RelationExtractorConfig};

pub const SCHEMA_POLICY: &str = "explicit_native_output_schema_v1";

#[derive(Config, Debug)]
pub struct OutputSchemaConfig {
    pub id: String,
    pub labels: Vec<String>,
    /// Exact label-to-property identities copied from the frozen source metadata.
    #[config(default = "BTreeMap::new()")]
    pub relation_properties: BTreeMap<String, String>,
    #[config(default = "None")]
    pub metadata_source: Option<String>,
}

static NATIVE_PROPERTIES: LazyLock<BTreeMap<String, String>> = LazyLock::new(|| {
    let value: serde_json::Value = serde_json::from_str(include_str!("../data/ontology_constraints/manifest.json"))
        .expect("frozen relation metadata");
    let mut properties = BTreeMap::new();
    for source in value["label_properties"].as_object().expect("native source metadata").values() {
        for (property, labels) in source.as_object().expect("native property metadata") {
            for label in labels.as_array().expect("native property labels") {
                let label = label.as_str().expect("native relation label").to_owned();
                if let Some(previous) = properties.insert(label, property.clone()) {
                    assert_eq!(previous, *property, "ambiguous native relation metadata");
                }
            }
        }
    }
    properties
});

/// Construct declarations while preparing a new configuration or explicitly importing a bundle.
/// Namespace parsing is confined to this construction; inference never guesses a requested schema.
pub fn schemas_for_ontology(ontology: &OntologyConfig) -> Result<(Vec<OutputSchemaConfig>, Option<String>), String> {
    let mut by_schema: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for label in &ontology.labels {
        if label == &ontology.no_relation { continue; }
        let id = label.split_once(':').map_or("synthetic", |(namespace, _)| namespace);
        if id.is_empty() { return Err("output schema identifier must not be empty".into()); }
        by_schema.entry(id.to_owned()).or_default().push(label.clone());
    }
    if by_schema.is_empty() { by_schema.insert("synthetic".into(), Vec::new()); }
    let mut schemas = Vec::with_capacity(by_schema.len());
    for (id, mut labels) in by_schema {
        labels.insert(0, ontology.no_relation.clone());
        let properties = labels.iter().filter_map(|label| NATIVE_PROPERTIES.get(label)
            .map(|property| (label.clone(), property.clone()))).collect::<BTreeMap<_, _>>();
        let metadata_source = if properties.is_empty() { None } else {
            Some("data/ontology_constraints/manifest.json:label_properties".into())
        };
        schemas.push(OutputSchemaConfig::new(id, labels).with_relation_properties(properties)
            .with_metadata_source(metadata_source));
    }
    let default = if schemas.len() == 1 { Some(schemas[0].id.clone()) } else { None };
    Ok((schemas, default))
}

#[derive(Debug, Clone)]
pub struct SchemaDomain {
    id: Arc<str>,
    labels: Arc<[usize]>,
    properties: Arc<BTreeMap<usize, String>>,
}

impl SchemaDomain {
    pub fn id(&self) -> &str { &self.id }
    pub fn labels(&self) -> &[usize] { &self.labels }
    pub fn contains(&self, label: usize) -> bool { self.labels.binary_search(&label).is_ok() }
    /// Compatibility never enlarges the legal output domain or changes native label spelling.
    pub fn compatible(&self, left: usize, right: usize) -> bool {
        self.contains(left) && self.contains(right) && (left == right ||
            self.properties.get(&left).is_some_and(|property| self.properties.get(&right) == Some(property)))
    }
    pub fn validate_gold(&self, labels: impl IntoIterator<Item = usize>) -> Result<(), String> {
        for label in labels {
            if !self.contains(label) { return Err(format!("gold label {label} is outside output schema {}", self.id)); }
        }
        Ok(())
    }
}

pub fn schema_domain(config: &RelationExtractorConfig, requested: Option<&str>) -> Result<SchemaDomain, String> {
    let id = requested.or(config.default_output_schema.as_deref())
        .ok_or("an explicit output schema or bundle default is required")?;
    let schema = config.output_schemas.iter().find(|schema| schema.id == id)
        .ok_or_else(|| format!("unknown output schema {id}"))?;
    let indices = config.ontology.labels.iter().enumerate().map(|(index, label)| (label.as_str(), index))
        .collect::<BTreeMap<_, _>>();
    let mut labels = Vec::with_capacity(schema.labels.len());
    let mut properties = BTreeMap::new();
    for label in &schema.labels {
        let index = *indices.get(label.as_str()).ok_or_else(|| format!("schema {id} has unknown label {label}"))?;
        labels.push(index);
        if let Some(property) = schema.relation_properties.get(label) { properties.insert(index, property.clone()); }
    }
    labels.sort_unstable();
    if labels.is_empty() || labels.windows(2).any(|pair| pair[0] == pair[1])
        || labels.binary_search(&config.no_relation_label()).is_err() {
        return Err(format!("schema {id} requires unique labels including NO_RELATION"));
    }
    Ok(SchemaDomain { id: Arc::from(id), labels: Arc::from(labels), properties: Arc::new(properties) })
}

pub fn validate_schemas(config: &RelationExtractorConfig) -> Result<(), String> {
    if config.schema_policy != SCHEMA_POLICY { return Err("unsupported output schema policy".into()); }
    let mut ids = BTreeSet::new();
    let mut covered = BTreeSet::new();
    for schema in &config.output_schemas {
        if schema.id.is_empty() || !ids.insert(schema.id.as_str()) { return Err("output schema identifiers must be unique and nonempty".into()); }
        let domain = schema_domain(config, Some(&schema.id))?;
        covered.extend(domain.labels().iter().copied());
        if matches!(schema.id.as_str(), "sredfm" | "redfm" | "redocred" | "klue" | "webred") {
            for label in &schema.labels {
                if label != &config.ontology.no_relation && label.split_once(':').map(|(id, _)| id) != Some(schema.id.as_str()) {
                    return Err(format!("native schema {} contains foreign label {label}", schema.id));
                }
            }
        }
        for (label, property) in &schema.relation_properties {
            if !schema.labels.contains(label) || property.is_empty() || schema.metadata_source.as_deref().is_none_or(str::is_empty) {
                return Err("relation property identity requires an exact schema label and metadata source".into());
            }
            if (matches!(schema.id.as_str(), "sredfm" | "redfm" | "redocred" | "klue" | "webred")
                && NATIVE_PROPERTIES.get(label) != Some(property))
                || NATIVE_PROPERTIES.get(label).is_some_and(|expected| expected != property) {
                return Err(format!("relation property metadata disagrees for {label}"));
            }
        }
    }
    if covered.len() != config.ontology.labels.len() { return Err("every ontology label must belong to an explicit output schema".into()); }
    if let Some(default) = &config.default_output_schema { schema_domain(config, Some(default))?; }
    Ok(())
}

pub fn example_domain(config: &RelationExtractorConfig, example: &crate::train::production_data::ProductionExample)
    -> Result<SchemaDomain, String> {
    let domain = schema_domain(config, Some(&example.output_schema))?;
    domain.validate_gold(example.gold.iter().map(|gold| gold.label))?;
    Ok(domain)
}

pub fn relation_target(config: &RelationExtractorConfig, output_schema: &str, label: usize) -> Result<bool, String> {
    let schema = config.output_schemas.iter().find(|schema| schema.id == output_schema)
        .ok_or_else(|| format!("unknown output schema {output_schema}"))?;
    Ok(config.ontology.labels.get(label).is_some_and(|label| schema.labels.contains(label)))
}

pub fn example_relation_domains(config: &RelationExtractorConfig, plan: &SlotPlan,
    examples: &[crate::train::production_data::ProductionExample], placement: &[Vec<usize>],
    device: &Device) -> Result<RelationDomains, String> {
    let mut documents=Vec::new();
    for (row, indices) in placement.iter().enumerate() {
        for (document, &index) in indices.iter().enumerate() {
            let example=examples.get(index).ok_or("schema placement references a missing example")?;
            example_domain(config,example)?;
            documents.push((row,document,example.output_schema.as_str()));
        }
    }
    relation_domains(config,plan,&documents,device)
}

/// Resolve document identities once; every downstream query uses the resulting compact view.
pub fn relation_domains(config: &RelationExtractorConfig, plan: &SlotPlan,
    documents: &[(usize, usize, &str)], device: &Device) -> Result<RelationDomains, String> {
    let documents = documents.iter().map(|&(row, document, id)| {
        Ok((row, document, schema_domain(config, Some(id))?.labels().to_vec()))
    }).collect::<Result<Vec<_>, String>>()?;
    RelationDomains::new(plan, &documents, config.ontology.labels.len(), config.no_relation_label(), device)
}

/// Semantic sharing is metadata-based and independent of output legality; it never relabels predictions.
pub fn equivalent_labels(config: &RelationExtractorConfig, left: usize, right: usize) -> bool {
    if left == right { return left < config.ontology.labels.len(); }
    let Some(left) = config.ontology.labels.get(left) else { return false; };
    let Some(right) = config.ontology.labels.get(right) else { return false; };
    let property = |label: &String| config.output_schemas.iter()
        .find_map(|schema| schema.relation_properties.get(label));
    property(left).is_some_and(|left| property(right) == Some(left))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> RelationExtractorConfig {
        RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(), "0".repeat(64), 32),
            OntologyConfig::new(vec!["NO_RELATION", "redfm:country", "sredfm:country of origin", "sredfm:country",
                "redfm:place of birth", "sredfm:place of birth", "toy:country"].into_iter().map(str::to_owned).collect(), "NO_RELATION".into()))
    }
    #[test]
    fn native_schema_is_required_and_metadata_does_not_project_labels() {
        let config = config();
        assert!(schema_domain(&config, None).unwrap_err().contains("explicit output schema"));
        let redfm = schema_domain(&config, Some("redfm")).unwrap();
        assert!(redfm.contains(0) && redfm.contains(1) && !redfm.contains(2));
        assert!(!redfm.compatible(1, 2));
        assert!(equivalent_labels(&config, 4, 5), "same frozen P19 metadata can share semantics");
        assert!(!equivalent_labels(&config, 1, 2), "REDFM country P17 is not SREDFM country of origin P495");
        assert!(equivalent_labels(&config, 1, 3), "same frozen P17 metadata can share semantics");
        assert!(!equivalent_labels(&config, 1, 6), "same suffix alone is not semantic evidence");
        assert!(redfm.validate_gold([2]).is_err());
    }
    #[test]
    fn single_schema_default_is_a_recorded_contract() {
        let mut config = RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(), "0".repeat(64), 32), OntologyConfig::synthetic());
        assert_eq!(schema_domain(&config, None).unwrap().id(), "synthetic");
        config.default_output_schema = None;
        assert!(schema_domain(&config, None).is_err());
        assert_eq!(schema_domain(&config, Some("synthetic")).unwrap().labels(), &[0, 1, 2, 3, 4]);
    }
}
