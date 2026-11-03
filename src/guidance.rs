//! Terminal hard-constraint projection reporting for selected grounded triplets.
use dre_relations::factor_constraints::{ConstraintReport,ConstraintSolver,OntologyConstraints};
use serde::{Serialize,Deserialize};
use crate::config::RelationExtractorConfig;
/// Preserve supplied canonical identities without claiming a complete native NER type closure.
pub fn record_facts(record:&crate::data::Record)->Vec<dre_relations::factor_constraints::EntityFacts>{
    use dre_relations::factor_constraints::{EntityFacts,TypeProvenance};
    record.entities.iter().map(|entity|EntityFacts{id:format!("e{}",entity.id),canonical_id:entity.source_id.clone(),
        types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false}).collect()
}
pub(crate) struct PreparedOntology {pub(crate) solver:ConstraintSolver}
impl PreparedOntology {
    pub(crate) fn for_schema(config:&RelationExtractorConfig,schema:&str)->Result<Self,String> {
        let domain=crate::schema_domain::schema_domain(config,Some(schema))?;
        let mut labels=(0..config.ontology.labels.len()).map(|index|format!("__outside_schema_{index}")).collect::<Vec<_>>();
        for &index in domain.labels() {
            labels[index]=crate::schema_domain::native_label(config,schema,index)?.to_owned();
        }
        let specs=config.guidance.constraint_specs.iter().filter(|spec|spec.namespace==schema).cloned().collect::<Vec<_>>();
        Ok(Self {solver:OntologyConstraints::compile_many(&specs,&labels,config.no_relation_label())?})
    }
}
pub fn builtin_constraint_specs()->Vec<OntologyConstraints> {
    [include_str!("../data/ontology_constraints/sredfm.json"),include_str!("../data/ontology_constraints/redfm.json"),
        include_str!("../data/ontology_constraints/redocred.json"),include_str!("../data/ontology_constraints/webred.json"),
        include_str!("../data/ontology_constraints/klue.json")].iter().map(|json|OntologyConstraints::from_json(json).expect("pinned ontology constraints")).collect()
}
#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct DocumentConstraintReport {pub row:usize,pub document:usize,#[serde(flatten)]pub report:ConstraintReport}
pub fn output_constraints(reports:&[DocumentConstraintReport])->Vec<dre_text::output::ConstraintOutput> {
    use dre_relations::factor_constraints::ComponentStatus;
    reports.iter().map(|document|dre_text::output::ConstraintOutput {namespace:document.report.namespace.clone(),fallback:document.report.fallback,
        components:document.report.components.iter().map(|component|dre_text::output::ConstraintComponentOutput {
            slots:component.slots.clone(),assignments:component.assignments,status:match component.status {
                ComponentStatus::Exact=>"exact",ComponentStatus::FallbackSizeLimit=>"fallback_size_limit",ComponentStatus::NoFeasibleAssignment=>"no_feasible_assignment"}.into(),
        }).collect()}).collect()
}
