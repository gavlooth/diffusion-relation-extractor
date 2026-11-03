//! Audited predicate identity and semantic text, independent of neural relation indices.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use burn::prelude::*;
use serde::Deserialize;

use crate::config::{NO_RELATION, OntologyConfig};

pub const ONTOLOGY_VERSION: &str = "audited-directed-529-v1";
const EMPTY_NAME: &str = "No relation";
const EMPTY_DESCRIPTION: &str = "No relationship is asserted between the directed subject and object.";

#[derive(Config, Debug, PartialEq, Eq)]
pub struct RelationDefinition {
    pub id: String,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct NativeRelation {
    pub label: String,
    pub canonical: String,
    pub source: String,
}

#[derive(Debug, Deserialize)]
struct CanonicalInventory {
    version: String,
    relations: Vec<RelationDefinition>,
    native_labels: Vec<NativeRelation>,
}

static INVENTORY: LazyLock<CanonicalInventory> = LazyLock::new(|| {
    let inventory: CanonicalInventory = serde_json::from_str(include_str!("../data/ontology_constraints/canonical_relations.json"))
        .expect("tracked canonical metadata");
    assert_eq!(inventory.version, ONTOLOGY_VERSION);
    inventory
});

pub(crate) fn native_relations() -> &'static [NativeRelation] { &INVENTORY.native_labels }

pub fn validate_definitions(definitions: &[RelationDefinition], no_relation: &str) -> Result<(), String> {
    if no_relation != NO_RELATION { return Err("EMPTY must have the explicit NO_RELATION identity".into()); }
    let mut ids = BTreeSet::new();
    for definition in definitions {
        if definition.id.trim().is_empty() || definition.name.trim().is_empty() || definition.description.trim().is_empty() {
            return Err("relation ID, name and definition must be nonempty".into());
        }
        if !ids.insert(definition.id.as_str()) { return Err(format!("duplicate relation ID {}", definition.id)); }
    }
    if !ids.contains(no_relation) { return Err("relation definitions must include NO_RELATION".into()); }
    let empty = definitions.iter().find(|definition| definition.id == no_relation).expect("checked EMPTY");
    if empty.name != EMPTY_NAME || empty.description != EMPTY_DESCRIPTION {
        return Err("NO_RELATION requires its stable no-relationship-asserted name and definition".into());
    }
    Ok(())
}

pub fn empty_definition() -> RelationDefinition {
    RelationDefinition::new(NO_RELATION.into(), EMPTY_NAME.into(), EMPTY_DESCRIPTION.into())
}

pub(crate) fn validate_audited_definitions(definitions: &[RelationDefinition]) -> Result<(), String> {
    for definition in definitions {
        if !INVENTORY.relations.iter().any(|expected| expected == definition) {
            return Err(format!("relation {} disagrees with the frozen audited metadata", definition.id));
        }
    }
    Ok(())
}

/// Convert source-native labels only through the reviewed, tracked inventory.
/// Unknown labels require explicit user definitions, never guessed property semantics.
pub fn from_native_labels(native_labels: Vec<String>) -> Result<OntologyConfig, String> {
    let native = native_relations().iter().map(|relation| (relation.label.as_str(), relation.canonical.as_str()))
        .collect::<BTreeMap<_, _>>();
    let mut canonical = BTreeSet::new();
    for label in native_labels {
        if label == NO_RELATION { continue; }
        let id = native.get(label.as_str()).ok_or_else(|| format!("native label {label} lacks an audited definition; supply explicit semantic metadata"))?;
        canonical.insert(*id);
    }
    let mut definitions = vec![empty_definition()];
    definitions.extend(INVENTORY.relations.iter().filter(|definition| canonical.contains(definition.id.as_str())).cloned());
    let labels = definitions.iter().map(|definition| definition.id.clone()).collect();
    Ok(OntologyConfig::new(labels, NO_RELATION.into(), definitions).with_version(ONTOLOGY_VERSION.into()))
}

/// Configuration-only portion of the explicit fixed-inventory checkpoint cutover.
/// Parameter and optimizer migration remains the checkpoint converter's responsibility.
pub fn canonicalize_config_value(value: &mut serde_json::Value) -> Result<(), String> {
    let old = value.get("ontology").and_then(|ontology| ontology.get("labels"))
        .and_then(serde_json::Value::as_array).ok_or("checkpoint lacks native ontology labels")?;
    let labels = old.iter().map(|label| label.as_str().map(str::to_owned).ok_or("non-string ontology label"))
        .collect::<Result<Vec<_>, _>>()?;
    let ontology = if labels.iter().all(|label| crate::config::SYNTHETIC_LABELS.contains(&label.as_str())) {
        let synthetic = OntologyConfig::synthetic();
        let relations = labels.iter().map(|label| synthetic.relations.iter().find(|definition| &definition.id == label)
            .cloned().ok_or_else(|| format!("missing synthetic definition {label}"))).collect::<Result<Vec<_>, _>>()?;
        OntologyConfig::new(labels, NO_RELATION.into(), relations)
    } else { from_native_labels(labels)? };
    let (generated, default) = crate::schema_domain::schemas_for_ontology(&ontology)?;
    let mut schemas = Vec::new();
    if let Some(old_schemas) = value.get("output_schemas").and_then(serde_json::Value::as_array) {
        let aliases = generated.iter().flat_map(|schema| schema.label_mapping.iter())
            .map(|(alias, canonical)| (alias.as_str(), canonical.as_str())).collect::<BTreeMap<_, _>>();
        for old in old_schemas {
            let id = old.get("id").and_then(serde_json::Value::as_str).ok_or("schema lacks ID")?;
            let labels = old.get("labels").and_then(serde_json::Value::as_array).ok_or("schema lacks native labels")?
                .iter().map(|label| label.as_str().map(str::to_owned).ok_or("non-string native schema label"))
                .collect::<Result<Vec<_>, _>>()?;
            let mapping = labels.iter().map(|alias| Ok((alias.clone(), aliases.get(alias.as_str())
                .ok_or_else(|| format!("schema {id} has unaudited alias {alias}"))?.to_string())))
                .collect::<Result<BTreeMap<_, _>, String>>()?;
            let mut schema = old.clone();
            schema["label_mapping"] = serde_json::to_value(mapping).map_err(|e| e.to_string())?;
            schemas.push(schema);
        }
    } else {
        schemas = generated.into_iter().map(serde_json::to_value).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    }
    value["ontology"] = serde_json::to_value(ontology).map_err(|e| e.to_string())?;
    value["output_schemas"] = schemas.into();
    if value.get("default_output_schema").is_none() {
        value["default_output_schema"] = serde_json::to_value(default).map_err(|e| e.to_string())?;
    }
    value["schema_policy"] = crate::schema_domain::SCHEMA_POLICY.into();
    value["model"] = crate::config::TRIPLET_MODEL.into();
    value["learned_output_policy"] = crate::config::LEARNED_OUTPUT_POLICY.into();
    if let Some(denoiser) = value.get_mut("denoiser").and_then(serde_json::Value::as_object_mut) { denoiser.remove("labels"); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_audited_inventory_has_529_positive_identities_and_native_exceptions() {
        let ontology = from_native_labels(native_relations().iter().map(|relation| relation.label.clone()).collect()).unwrap();
        ontology.validate_definitions().unwrap();
        assert_eq!(ontology.labels.len(), 530);
        assert_eq!(native_relations().len(), 941);
        assert_eq!(ontology.relations.iter().filter(|relation| relation.id.starts_with("klue:")).count(), 29);
        assert!(!ontology.labels.iter().any(|id| id == "wikidata:P17" || id == "wikidata:P450"));
        let unresolved = ontology.relations.iter().filter(|relation| relation.name == "astronaut mission").collect::<Vec<_>>();
        assert_eq!(unresolved.len(), 2);
        assert!(unresolved.iter().all(|relation| relation.description.contains("unavailable")));
        assert_eq!(ontology.labels.iter().filter(|id| id.starts_with("wikidata:")).count(), 494);
    }

    #[test]
    fn relation_definitions_reject_missing_empty_duplicates_blank_text_and_order_mismatch() {
        let mut ontology = OntologyConfig::synthetic();
        ontology.relations[1].description.clear();
        assert!(ontology.validate_definitions().is_err());
        let mut ontology = OntologyConfig::synthetic();
        ontology.relations.swap(1, 2);
        assert!(ontology.validate_definitions().is_err());
        let mut ontology = OntologyConfig::synthetic();
        ontology.relations.push(ontology.relations[1].clone());
        assert!(ontology.validate_definitions().is_err());
        assert!(validate_definitions(&[], NO_RELATION).is_err());
        assert!(from_native_labels(vec!["source:unreviewed".into()]).is_err());
    }
}

#[cfg(test)]
mod migration_tests {
    use super::*;

    #[test]
    fn explicit_cutover_preserves_declared_native_domains_and_default() {
        let mut value = serde_json::json!({
            "ontology": {"labels": ["NO_RELATION", "redfm:place of birth", "sredfm:place of birth"]},
            "denoiser": {"labels": 3, "hidden": 16},
            "output_schemas": [
                {"id": "redfm", "labels": ["NO_RELATION", "redfm:place of birth"], "relation_properties": {"redfm:place of birth": "P19"}, "metadata_source": "frozen"},
                {"id": "sredfm", "labels": ["NO_RELATION", "sredfm:place of birth"], "relation_properties": {"sredfm:place of birth": "P19"}, "metadata_source": "frozen"}
            ],
            "default_output_schema": "redfm"
        });
        canonicalize_config_value(&mut value).unwrap();
        assert_eq!(value["ontology"]["labels"], serde_json::json!(["NO_RELATION", "wikidata:P19"]));
        assert_eq!(value["output_schemas"].as_array().unwrap().len(), 2);
        assert_eq!(value["output_schemas"][0]["labels"], serde_json::json!(["NO_RELATION", "redfm:place of birth"]));
        assert_eq!(value["output_schemas"][0]["label_mapping"]["redfm:place of birth"], "wikidata:P19");
        assert_eq!(value["default_output_schema"], "redfm");
        assert!(value["denoiser"].get("labels").is_none());
        assert_eq!(value["denoiser"]["hidden"], 16);
    }
}
