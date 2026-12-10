//! Explicit ontology rules, Level 1 masks, and the hard-rule check of a complete document (§7.2).
//! Empirical training regularities are candidates, never automatically hard ontology rules;
//! `scripts/prepare_ontology_constraints.py` derives them from the training shards.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, LazyLock};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use burn::prelude::*;
use crate::plan::float;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OntologyConstraints {
    pub version: u32,
    pub namespace: String,
    pub rules: Vec<ConstraintRule>,
    #[serde(default)]
    pub candidates: Vec<RuleCandidate>,
    #[serde(default)]
    pub notes: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstraintRule {
    pub id: String,
    /// Only independently validated mandatory ontology definitions can be hard.
    pub hard: bool,
    pub source: String,
    #[serde(default)]
    pub exceptions: Vec<String>,
    #[serde(flatten)]
    pub rule: Rule,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Rule {
    TypeDomainRange { label: String, domain: Vec<String>, range: Vec<String> },
    Antisymmetric { label: String },
    MutualExclusion { labels: Vec<String>, scope: Scope },
    Cardinality { label: String, anchor: Anchor, maximum: usize },
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Anchor { Subject, Object }
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope { DirectedPair, UnorderedPair, Subject, Object }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypeProvenance { Gold, Provided, Predicted, Unknown }
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EntityFacts {
    pub id: String,
    /// Optional trusted ontology identity (e.g. Q42), separate from the output entity ID.
    #[serde(default)]
    pub canonical_id: Option<String>,
    /// Types plus their known ontology ancestors. Coarse NER tags are not Wikidata classes.
    pub types: Vec<String>,
    pub provenance: TypeProvenance,
    /// True only for an exhaustive, ontology-compatible type closure. Incomplete knowledge
    /// cannot demonstrate incompatibility. Predicted tags remain uncertain even if complete.
    pub types_complete: bool,
}

#[derive(Clone,Copy)]
struct CanonicalPair<'a>{subject:&'a str,object:&'a str}
fn canonical_pair(slot:ConstraintSlot,entities:&[EntityFacts])->CanonicalPair<'_>{
    let key=|i:usize|entities[i].canonical_id.as_deref().unwrap_or(&entities[i].id);
    CanonicalPair{subject:key(slot.subject),object:key(slot.object)}
}

/// Internal structural equivalence is the transitive union of learned links and trusted native
/// identities. It never renames provided entities or changes the learned head's public groups.
fn projection_groups(group_ids: &[usize], entities: &[EntityFacts]) -> Vec<usize> {
    fn root(parents: &mut [usize], mut index: usize) -> usize {
        let mut representative = index;
        while parents[representative] != representative { representative = parents[representative]; }
        while parents[index] != index {
            let next = parents[index];
            parents[index] = representative;
            index = next;
        }
        representative
    }
    fn join(parents: &mut [usize], left: usize, right: usize) {
        let left = root(parents, left);
        let right = root(parents, right);
        parents[left.max(right)] = left.min(right);
    }
    let mut parents: Vec<_> = (0..entities.len()).collect();
    let mut learned = HashMap::new();
    let mut canonical = HashMap::new();
    for (index, entity) in entities.iter().enumerate() {
        if let Some(previous) = learned.insert(group_ids[index], index) { join(&mut parents, index, previous); }
        if let Some(identity) = entity.canonical_id.as_deref() {
            if let Some(previous) = canonical.insert(identity, index) { join(&mut parents, index, previous); }
        }
    }
    for index in 0..parents.len() { parents[index] = root(&mut parents, index); }
    parents
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct ConstraintSlot { pub subject: usize, pub object: usize }
#[derive(Clone, Copy, Debug)]
pub struct SolverLimits {
    pub max_component_slots: usize,
    pub max_assignments: usize,
    /// Shared deterministic enumeration budget across this document's components.
    pub max_total_assignments: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComponentStatus { Exact, FallbackSizeLimit }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentReport { pub slots: Vec<usize>, pub status: ComponentStatus, pub assignments: usize }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstraintReport {
    pub namespace: String,
    pub fallback: bool,
    pub components: Vec<ComponentReport>,
}
#[derive(Clone, Debug)]
struct CompiledRule { declaration: ConstraintRule, labels: Vec<usize> }
#[derive(Clone, Debug)]
pub struct ConstraintSolver { rules: Arc<[CompiledRule]>, labels: usize, no_relation: usize }

// Content keys include mutable public declarations and labels: namespace alone cannot identify a
// compiled ontology. This size-limited cache never holds tensors.
static COMPILED: LazyLock<Mutex<VecDeque<(Vec<u8>, ConstraintSolver)>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
static INFERENCE_CPU_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    rayon::ThreadPoolBuilder::new().num_threads(8).thread_name(|i| format!("dre-constraints-{i}"))
        .start_handler(|_| {
            // Linux nice is per-thread; never raise priority inherited from a nicer service.
            #[cfg(target_os = "linux")]
            unsafe {
                let priority = libc::getpriority(libc::PRIO_PROCESS, 0).max(10);
                libc::setpriority(libc::PRIO_PROCESS, 0, priority);
            }
        }).build().expect("constraint CPU pool")
});

/// Shared inference CPU budget: eight workers at a nice level no better than the caller's.
pub fn inference_cpu_pool() -> &'static rayon::ThreadPool { &INFERENCE_CPU_POOL }

impl OntologyConstraints {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let spec: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if spec.version != 1 || spec.namespace.is_empty() { return Err("unsupported constraint version/namespace".into()); }
        Ok(spec)
    }
    /// A source namespace can be a subset of a mixed-label checkpoint. Rules for absent labels
    /// are ignored, not remapped across namespaces. NO_RELATION can never be constrained.
    pub fn compile(&self, labels: &[String], no_relation: usize) -> Result<ConstraintSolver, String> {
        self.compile_mode(labels,no_relation,true)
    }
    fn compile_mode(&self,labels:&[String],no_relation:usize,hard:bool)->Result<ConstraintSolver,String>{
        let key = serde_json::to_vec(&(self, labels, no_relation, hard)).map_err(|e| e.to_string())?;
        if let Some((_, solver)) = COMPILED.lock().iter().find(|(k, _)| *k == key) {
            return Ok(solver.clone());
        }
        let solver = self.compile_uncached(labels, no_relation, hard)?;
        let mut cache = COMPILED.lock();
        if cache.len() >= 32 { cache.pop_front(); }
        cache.push_back((key, solver.clone()));
        Ok(solver)
    }
    fn compile_uncached(&self,labels:&[String],no_relation:usize,hard:bool)->Result<ConstraintSolver,String>{
        if self.version!=1||self.namespace.is_empty(){return Err("unsupported constraint version/namespace".into());}
        if no_relation >= labels.len() { return Err("NO_RELATION outside labels".into()); }
        let map: HashMap<_, _> = labels.iter().enumerate().map(|(i,s)| (s.as_str(), i)).collect();
        let mut rules = Vec::new();
        let mut ids = BTreeSet::new();
        for declaration in self.rules.iter().filter(|r| r.hard==hard) {
            if !ids.insert(&declaration.id) { return Err(format!("duplicate rule {}", declaration.id)); }
            let names: Vec<&str> = match &declaration.rule {
                Rule::TypeDomainRange { label, .. } | Rule::Antisymmetric { label } | Rule::Cardinality { label, .. } => vec![label],
                Rule::MutualExclusion { labels, .. } => labels.iter().map(String::as_str).collect(),
            };
            if names.is_empty() || names.iter().any(|s| s.split_once(':').is_none_or(|(namespace,_)|namespace!=self.namespace)) {
                return Err(format!("rule {} has empty or foreign labels", declaration.id));
            }
            let indices: Vec<usize> = names.iter().filter_map(|s| map.get(s).copied()).collect();
            if indices.contains(&no_relation) { return Err("NO_RELATION cannot be constrained".into()); }
            if indices.len() == names.len() { rules.push(CompiledRule { declaration: declaration.clone(), labels: indices }); }
        }
        Ok(ConstraintSolver { rules: rules.into(), labels: labels.len(), no_relation })
    }

    pub fn compile_many(specs: &[Self], labels: &[String], no_relation: usize) -> Result<ConstraintSolver,String> {
        let mut rules = Vec::new();
        for spec in specs { rules.extend(spec.compile(labels,no_relation)?.rules.iter().cloned()); }
        Ok(ConstraintSolver { rules: rules.into(), labels: labels.len(), no_relation })
    }

}
impl ConstraintSolver {
    fn excepted(rule: &CompiledRule, slot: ConstraintSlot, entities: &[EntityFacts]) -> bool {
        if rule.declaration.exceptions.is_empty() { return false; }
        let pair=canonical_pair(slot,entities);
        rule.declaration.exceptions.iter().any(|id| id==pair.subject||id==pair.object)
    }
    fn type_incompatible(rule:&CompiledRule,slot:ConstraintSlot,entities:&[EntityFacts])->bool{
        let Rule::TypeDomainRange{domain,range,..}=&rule.declaration.rule else{return false;};
        if Self::excepted(rule,slot,entities){return false;}
        let subject=&entities[slot.subject];let object=&entities[slot.object];
        let certain=|e:&EntityFacts|e.types_complete&&matches!(e.provenance,TypeProvenance::Gold|TypeProvenance::Provided);
        // Both endpoints must be known, including for a one-sided rule.
        if !certain(subject)||!certain(object){return false;}
        let incompatible=|required:&[String],e:&EntityFacts|!required.is_empty()&&!required.iter().any(|t|e.types.contains(t));
        incompatible(domain,subject)||incompatible(range,object)
    }
    /// One document, one boolean row per candidate slot. Uncertain entity types never mask.
    pub fn allowed_labels(&self, slots: &[ConstraintSlot], entities: &[EntityFacts]) -> Vec<Vec<bool>> {
        let mut allowed = vec![vec![true; self.labels]; slots.len()];
        for (i, &slot) in slots.iter().enumerate() {
            assert!(slot.subject < entities.len() && slot.object < entities.len());
            for rule in self.rules.iter() {
                if Self::excepted(rule, slot, entities) { continue; }
                if Self::type_incompatible(rule,slot,entities){allowed[i][rule.labels[0]]=false;}
                if matches!(rule.declaration.rule,Rule::Cardinality{maximum:0,..}){allowed[i][rule.labels[0]]=false;}
            }
            allowed[i][self.no_relation] = true;
        }
        allowed
    }
    /// Add this [1,M,R] tensor to logits before softmax (0 allowed, -inf disallowed).
    pub fn logit_mask(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], device: &Device) -> Tensor<3> {
        let values = self.allowed_labels(slots, entities).into_iter().flatten()
            .map(|allowed| if allowed { 0.0 } else { f32::NEG_INFINITY }).collect();
        float(values, [1, slots.len(), self.labels], device)
    }
    fn valid(&self, assigned: &[(usize, usize)], slots: &[ConstraintSlot], entities: &[EntityFacts],
        pairs: &[CanonicalPair<'_>]) -> bool {
        for rule in self.rules.iter().filter(|r| !matches!(r.declaration.rule, Rule::TypeDomainRange { .. })) {
            let selected = |(i,r): (usize,usize)| rule.labels.contains(&r) && !Self::excepted(rule, slots[i], entities);
            for (a,&(i,ri)) in assigned.iter().enumerate().filter(|(_,x)| selected(**x)) {
                let s = pairs[i];
                if let Rule::Cardinality { anchor, maximum, .. } = rule.declaration.rule {
                    let ends = |j: usize| {let pair=pairs[j];if anchor==Anchor::Subject{(pair.subject,pair.object)}else{(pair.object,pair.subject)}};
                    let key = ends(i).0;
                    let count = assigned.iter().enumerate().filter(|(index, entry)| {
                        let (j,r) = **entry;
                        selected((j,r)) && ends(j).0 == key
                            && !assigned[..*index].iter().any(|&(k,q)| selected((k,q)) && ends(k) == ends(j))
                    }).count();
                    if count > maximum { return false; }
                }
                for &(j,rj) in assigned[a+1..].iter().filter(|x| selected(**x)) {
                    let t = pairs[j];
                    match rule.declaration.rule {
                        Rule::Antisymmetric { .. } if s.subject == t.object && s.object == t.subject => return false,
                        Rule::MutualExclusion { scope, .. } if ri != rj => {
                            let same = match scope {
                                Scope::DirectedPair => s.subject == t.subject && s.object == t.object,
                                Scope::UnorderedPair => (s.subject == t.subject && s.object == t.object) || (s.subject == t.object && s.object == t.subject),
                                Scope::Subject => s.subject == t.subject,
                                Scope::Object => s.object == t.object,
                            };
                            if same { return false; }
                        },
                        _ => {},
                    }
                }
            }
        }
        true
    }
    fn check_slots(&self, slots: &[ConstraintSlot], entities: &[EntityFacts]) -> Result<(), String> {
        if self.no_relation >= self.labels || self.labels < 2 {
            return Err("fact projection requires a positive ontology label and NO_RELATION".into());
        }
        if slots.iter().any(|slot| slot.subject >= entities.len() || slot.object >= entities.len()) {
            return Err("fact projection entity outside its document".into());
        }
        Ok(())
    }

    /// Full label-axis mask for learned Fact-true candidates. NO_RELATION is not a positive
    /// alternative. Entity/group equality alone never excludes a relation.
    pub fn allowed_positive_labels(&self, slots: &[ConstraintSlot], entities: &[EntityFacts])
        -> Result<Vec<Vec<bool>>, String> {
        self.check_slots(slots, entities)?;
        let mut allowed = self.allowed_labels(slots, entities);
        for row in &mut allowed { row[self.no_relation] = false; }
        Ok(allowed)
    }

    /// Recheck a complete document after learned grouping or any later label decision. Structural
    /// rules use the union of learned groups and trusted canonical equivalence. Declared
    /// exceptions and type certainty still use the original source facts, never predicted types.
    pub fn validate_assignments(&self, slots: &[ConstraintSlot], entities: &[EntityFacts],
        group_ids: &[usize], selected: &[usize]) -> Result<bool, String> {
        self.check_slots(slots, entities)?;
        if group_ids.len() != entities.len() || selected.len() != slots.len()
            || selected.iter().any(|&r| r >= self.labels) {
            return Err("grouped assignment shape or label".into());
        }
        let allowed = self.allowed_labels(slots, entities);
        if selected.iter().enumerate().any(|(i,&r)| !allowed[i][r]) { return Ok(false); }
        let groups = projection_groups(group_ids, entities);
        let mut names = BTreeMap::new();
        for &group in &groups { names.entry(group).or_insert_with(|| group.to_string()); }
        let pairs: Vec<_> = slots.iter().map(|slot| CanonicalPair {
            subject: names[&groups[slot.subject]].as_str(),
            object: names[&groups[slot.object]].as_str(),
        }).collect();
        let assigned: Vec<_> = selected.iter().copied().enumerate().collect();
        Ok(self.valid(&assigned, slots, entities, &pairs))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleCandidate {
    pub rule: Rule,
    pub support: usize,
    pub opportunities: usize,
    pub violations: usize,
    pub active: bool,
    pub source: String,
}
