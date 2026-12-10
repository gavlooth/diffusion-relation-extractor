//! Explicit native output schemas shared by training and extraction.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock};

use burn::prelude::*;
use dre_relations::{SlotPlan, relation_domains::RelationDomains};

use crate::config::{OntologyConfig, RelationExtractorConfig};

pub const SCHEMA_POLICY: &str = "explicit_native_to_canonical_output_schema_v2";

#[derive(Config, Debug)]
pub struct OutputSchemaConfig {
    pub id: String,
    pub labels: Vec<String>,
    /// Exact native output alias -> canonical semantic identity, including EMPTY.
    pub label_mapping: BTreeMap<String, String>,
    /// Exact label-to-property identities copied from the frozen source metadata.
    #[config(default = "BTreeMap::new()")]
    pub relation_properties: BTreeMap<String, String>,
    #[config(default = "None")]
    pub metadata_source: Option<String>,
}

static NATIVE_PROPERTIES: LazyLock<BTreeMap<String, String>> = LazyLock::new(|| {
    let value: serde_json::Value = serde_json::from_str(include_str!("../../data/ontology_constraints/manifest.json"))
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
    ontology.validate_definitions()?;
    let canonical = ontology.labels.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let mut by_schema: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut covered = BTreeSet::new();
    for relation in crate::ontology::native_relations() {
        if canonical.contains(relation.canonical.as_str()) {
            by_schema.entry(relation.source.clone()).or_default().insert(relation.label.clone(), relation.canonical.clone());
            covered.insert(relation.canonical.as_str());
        }
    }
    for label in &ontology.labels {
        if label == &ontology.no_relation || covered.contains(label.as_str()) { continue; }
        let id = label.split_once(':').map_or("synthetic", |(namespace, _)| namespace);
        if id.is_empty() { return Err("output schema identifier must not be empty".into()); }
        by_schema.entry(id.to_owned()).or_default().insert(label.clone(), label.clone());
    }
    if by_schema.is_empty() { by_schema.insert("synthetic".into(), BTreeMap::new()); }
    let mut schemas = Vec::with_capacity(by_schema.len());
    for (id, mut mapping) in by_schema {
        mapping.insert(ontology.no_relation.clone(), ontology.no_relation.clone());
        let mut labels = mapping.keys().filter(|label| *label != &ontology.no_relation).cloned().collect::<Vec<_>>();
        labels.insert(0, ontology.no_relation.clone());
        let properties = labels.iter().filter_map(|label| NATIVE_PROPERTIES.get(label)
            .map(|property| (label.clone(), property.clone()))).collect::<BTreeMap<_, _>>();
        let metadata_source = if properties.is_empty() { None } else {
            Some("data/ontology_constraints/manifest.json:label_properties".into())
        };
        schemas.push(OutputSchemaConfig::new(id, labels, mapping).with_relation_properties(properties)
            .with_metadata_source(metadata_source));
    }
    let default = if schemas.len() == 1 { Some(schemas[0].id.clone()) } else { None };
    Ok((schemas, default))
}

/// Production annotation labels remain native; only this boundary resolves model indices.
pub fn native_label_indices(ontology: &OntologyConfig) -> Result<BTreeMap<String, usize>, String> {
    let (schemas, _) = schemas_for_ontology(ontology)?;
    let indices = ontology.labels.iter().enumerate().map(|(index, id)| (id.as_str(), index)).collect::<BTreeMap<_, _>>();
    let mut labels = BTreeMap::new();
    for schema in schemas {
        for (native, canonical) in schema.label_mapping {
            let index = *indices.get(canonical.as_str()).ok_or_else(|| format!("unknown canonical identity {canonical}"))?;
            if labels.insert(native.clone(), index).is_some_and(|previous| previous != index) {
                return Err(format!("conflicting native label mapping for {native}"));
            }
        }
    }
    Ok(labels)
}

pub fn schema_label_indices(config: &RelationExtractorConfig, schema: &str) -> Result<BTreeMap<String, usize>, String> {
    let schema = config.output_schemas.iter().find(|candidate| candidate.id == schema)
        .ok_or_else(|| format!("unknown output schema {schema}"))?;
    schema.labels.iter().map(|alias| Ok((alias.clone(), native_label_index(config, &schema.id, alias)?))).collect()
}

pub fn native_label_index(config: &RelationExtractorConfig, schema: &str, alias: &str) -> Result<usize, String> {
    let schema = config.output_schemas.iter().find(|candidate| candidate.id == schema)
        .ok_or_else(|| format!("unknown output schema {schema}"))?;
    if !schema.labels.iter().any(|label| label == alias) { return Err(format!("unknown native label {alias} in schema {}", schema.id)); }
    let id = schema.label_mapping.get(alias).ok_or_else(|| format!("schema {} lacks mapping for {alias}", schema.id))?;
    config.ontology.labels.iter().position(|label| label == id)
        .ok_or_else(|| format!("schema {} maps {alias} to unknown canonical identity {id}", schema.id))
}

pub fn native_label<'a>(config: &'a RelationExtractorConfig, schema: &str, index: usize) -> Result<&'a str, String> {
    let id = config.ontology.labels.get(index).ok_or_else(|| format!("unknown model label index {index}"))?;
    let schema = config.output_schemas.iter().find(|candidate| candidate.id == schema)
        .ok_or_else(|| format!("unknown output schema {schema}"))?;
    schema.label_mapping.iter().find_map(|(alias, canonical)| (canonical == id).then_some(alias.as_str()))
        .ok_or_else(|| format!("canonical identity {id} has no native alias in schema {}", schema.id))
}

#[derive(Debug, Clone)]
pub struct SchemaDomain {
    id: Arc<str>,
    labels: Arc<[usize]>,
}

impl SchemaDomain {
    pub fn id(&self) -> &str { &self.id }
    pub fn labels(&self) -> &[usize] { &self.labels }
    pub fn contains(&self, label: usize) -> bool { self.labels.binary_search(&label).is_ok() }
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
    // Simplification X22 (task adaptation): inference requires an explicit schema/native-label mapping; it never guesses a dataset from relation-ID text or admits labels from other schemas.
    let schema = config.output_schemas.iter().find(|schema| schema.id == id)
        .ok_or_else(|| format!("unknown output schema {id}"))?;
    let mut labels = Vec::with_capacity(schema.labels.len());
    for label in &schema.labels { labels.push(native_label_index(config, id, label)?); }
    labels.sort_unstable();
    if labels.is_empty() || labels.windows(2).any(|pair| pair[0] == pair[1])
        || labels.binary_search(&config.no_relation_label()).is_err() {
        return Err(format!("schema {id} requires unique labels including NO_RELATION"));
    }
    Ok(SchemaDomain { id: Arc::from(id), labels: Arc::from(labels) })
}

pub fn validate_schemas(config: &RelationExtractorConfig) -> Result<(), String> {
    if config.schema_policy != SCHEMA_POLICY { return Err("unsupported output schema policy".into()); }
    let mut ids = BTreeSet::new();
    let mut covered = BTreeSet::new();
    for schema in &config.output_schemas {
        if schema.id.is_empty() || !ids.insert(schema.id.as_str()) { return Err("output schema identifiers must be unique and nonempty".into()); }
        let domain = schema_domain(config, Some(&schema.id))?;
        if schema.labels.len() != schema.label_mapping.len() || schema.label_mapping.keys().any(|label| !schema.labels.contains(label)) {
            return Err(format!("schema {} requires exactly one explicit mapping per native label", schema.id));
        }
        if schema.label_mapping.get(&config.ontology.no_relation) != Some(&config.ontology.no_relation) {
            return Err(format!("schema {} must preserve the NO_RELATION identity", schema.id));
        }
        if config.ontology.version == crate::ontology::ONTOLOGY_VERSION {
            for (alias, canonical) in &schema.label_mapping {
                if alias == &config.ontology.no_relation { continue; }
                let expected = crate::ontology::native_relations().iter().find(|relation| &relation.label == alias)
                    .ok_or_else(|| format!("unknown audited native label {alias}"))?;
                if &expected.canonical != canonical || expected.source != schema.id {
                    return Err(format!("schema {} disagrees with audited mapping for {alias}", schema.id));
                }
            }
        }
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
    Ok(config.ontology.labels.get(label).is_some_and(|id| schema.label_mapping.values().any(|canonical| canonical == id)))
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


#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> RelationExtractorConfig {
        RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(), "0".repeat(64), 32),
            OntologyConfig::from_native_labels(vec!["NO_RELATION", "redfm:country", "sredfm:country of origin", "sredfm:country",
                "redfm:place of birth", "sredfm:place of birth", "klue:per:place_of_birth"].into_iter().map(str::to_owned).collect()).unwrap())
    }
    #[test]
    fn native_schema_is_required_and_aliases_share_only_approved_identity() {
        let config = config();
        assert!(schema_domain(&config, None).unwrap_err().contains("explicit output schema"));
        let redfm = schema_domain(&config, Some("redfm")).unwrap();
        let birth = native_label_index(&config, "redfm", "redfm:place of birth").unwrap();
        assert_eq!(birth, native_label_index(&config, "sredfm", "sredfm:place of birth").unwrap());
        assert_eq!(config.ontology.labels[birth], "wikidata:P19");
        let klue = native_label_index(&config, "klue", "klue:per:place_of_birth").unwrap();
        assert_ne!(birth, klue);
        assert!(redfm.contains(config.no_relation_label()) && redfm.contains(birth) && !redfm.contains(klue));
        assert!(redfm.validate_gold([klue]).is_err());
        assert_eq!(native_label(&config, "redfm", birth).unwrap(), "redfm:place of birth");
        assert_eq!(native_label(&config, "sredfm", birth).unwrap(), "sredfm:place of birth");
        assert_ne!(native_label_index(&config,"redfm","redfm:country").unwrap(),
            native_label_index(&config,"sredfm","sredfm:country").unwrap());
    }
    #[test]
    fn rated_only_webred_predicates_extend_only_their_native_schema() {
        let ontology = OntologyConfig::from_native_labels(crate::ontology::native_relations().iter()
            .map(|relation|relation.label.clone()).collect()).unwrap();
        let config = RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("unused.model".into(), "0".repeat(64), 32), ontology);
        validate_schemas(&config).unwrap();
        assert_eq!(config.ontology.labels.len(), 638);
        for (schema, count) in [("klue", 30), ("redfm", 33), ("redocred", 97), ("sredfm", 401), ("webred", 522)] {
            assert_eq!(schema_domain(&config, Some(schema)).unwrap().labels().len(), count, "{schema}");
        }
        let unemployment = native_label_index(&config, "webred", "webred:P1198").unwrap();
        assert_eq!(unemployment, native_label_index(&config, "redocred", "redocred:P1198").unwrap());
        assert_eq!(config.ontology.labels[unemployment], "wikidata:P1198");
        let marriageable_age = native_label_index(&config, "webred", "webred:P3000").unwrap();
        assert_eq!(config.ontology.labels[marriageable_age], "wikidata:P3000");
        assert!(schema_domain(&config, Some("webred")).unwrap().contains(marriageable_age));
        for schema in ["klue", "redfm", "redocred", "sredfm"] {
            assert!(!schema_domain(&config, Some(schema)).unwrap().contains(marriageable_age), "{schema}");
        }
    }
    #[test]
    fn single_schema_default_is_a_recorded_contract() {
        let mut config = RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(), "0".repeat(64), 32), OntologyConfig::synthetic());
        assert_eq!(schema_domain(&config, None).unwrap().id(), "synthetic");
        config.default_output_schema = None;
        assert!(schema_domain(&config, None).is_err());
        assert_eq!(schema_domain(&config, Some("synthetic")).unwrap().labels(), &[0, 1, 2, 3, 4]);
    }
    #[test]
    fn missing_duplicate_or_reassigned_alias_mappings_are_rejected() {
        let mut config = config();
        validate_schemas(&config).unwrap();
        let schema = config.output_schemas.iter_mut().find(|schema|schema.id=="redfm").unwrap();
        schema.label_mapping.remove("redfm:place of birth");
        assert!(validate_schemas(&config).is_err());
        let mut config = self::config();
        let schema = config.output_schemas.iter_mut().find(|schema|schema.id=="redfm").unwrap();
        schema.label_mapping.insert("redfm:place of birth".into(),"NO_RELATION".into());
        assert!(validate_schemas(&config).is_err());
    }
}
