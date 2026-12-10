//! Audited predicate identity and semantic text, independent of neural relation indices.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use burn::prelude::*;
use serde::Deserialize;

use crate::config::{NO_RELATION, OntologyConfig};

pub const ONTOLOGY_VERSION: &str = "audited-directed-637-v2";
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
    let inventory: CanonicalInventory = serde_json::from_str(include_str!("../../data/ontology_constraints/canonical_relations.json"))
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


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_audited_inventory_covers_source_rated_candidates_and_native_exceptions() {
        let ontology = from_native_labels(native_relations().iter().map(|relation| relation.label.clone()).collect()).unwrap();
        ontology.validate_definitions().unwrap();
        assert_eq!(ontology.labels.len(), 638);
        assert_eq!(native_relations().len(), 1078);
        assert_eq!(ontology.relations.iter().filter(|relation| relation.id.starts_with("klue:")).count(), 29);
        assert!(!ontology.labels.iter().any(|id| id == "wikidata:P17" || id == "wikidata:P450"));
        let missions = ontology.relations.iter().filter(|relation| relation.name == "astronaut mission").collect::<Vec<_>>();
        assert_eq!(missions.len(), 2);
        assert_eq!(ontology.labels.iter().filter(|id| id.starts_with("wikidata:")).count(), 602);
        let webred = native_relations().iter().filter(|relation| relation.source == "webred").collect::<Vec<_>>();
        assert_eq!(webred.len(), 521);
        assert_eq!(webred.iter().map(|relation| &relation.canonical).collect::<BTreeSet<_>>().len(), 521);
        for native in ["webred:P1198", "webred:P1086"] {
            let relation = webred.iter().find(|relation| relation.label == native).unwrap();
            assert!(ontology.labels.contains(&relation.canonical));
        }
        assert_ne!(native_relations().iter().find(|relation| relation.label == "klue:per:place_of_birth").unwrap().canonical,
            native_relations().iter().find(|relation| relation.label == "redfm:place of birth").unwrap().canonical);
        assert_ne!(native_relations().iter().find(|relation| relation.label == "redocred:P1365").unwrap().canonical,
            native_relations().iter().find(|relation| relation.label == "redocred:P1366").unwrap().canonical);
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

