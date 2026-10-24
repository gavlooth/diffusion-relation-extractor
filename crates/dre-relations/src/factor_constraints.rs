//! Explicit ontology rules, Level 1 masks, and exact small-component MAP decoding (§7.2).
//! Empirical training regularities are candidates, never automatically hard ontology rules.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, LazyLock};
use parking_lot::Mutex;
use rayon::prelude::*;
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
#[derive(Clone, Debug, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ConstraintSlot { pub subject: usize, pub object: usize }
#[derive(Clone, Copy, Debug)]
pub struct SolverLimits {
    pub max_component_slots: usize,
    pub max_assignments: usize,
    /// Shared deterministic enumeration budget across this document's components.
    pub max_total_assignments: usize,
}
impl Default for SolverLimits {
    fn default() -> Self { Self { max_component_slots: 10, max_assignments: 65_536, max_total_assignments: 65_536 } }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComponentStatus { Exact, FallbackSizeLimit, NoFeasibleAssignment }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentReport { pub slots: Vec<usize>, pub status: ComponentStatus, pub assignments: usize }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstraintReport {
    pub namespace: String,
    pub fallback: bool,
    pub components: Vec<ComponentReport>,
}
#[derive(Clone, Debug)]
pub struct ConstraintSolution { pub labels: Vec<usize>, pub report: ConstraintReport }

/// Final projection of Boundary-valid, Fact-true representatives after learned entity grouping.
#[derive(Clone, Debug)]
pub struct FactProjection {
    pub solution: ConstraintSolution,
    /// Input fact indices removed only to repair the hard rules.
    pub repaired: Vec<usize>,
    /// Repairs where limited search found no positive extension of the higher-priority facts.
    /// These are local extension conflicts, not proofs of global positive infeasibility.
    pub limited_search_conflicts: Vec<usize>,
}
#[derive(Clone, Debug, Serialize)]
struct CompiledRule { declaration: ConstraintRule, labels: Vec<usize> }
#[derive(Clone, Debug)]
pub struct ConstraintSolver { namespace: String, rules: Arc<[CompiledRule]>, labels: usize, no_relation: usize }

// Content keys include mutable public declarations, labels, facts and topology: namespace alone
// cannot identify a compiled ontology or a document's factors. These size-limited caches never hold tensors.
static COMPILED: LazyLock<Mutex<VecDeque<(Vec<u8>, ConstraintSolver)>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
type FactorTemplate = Arc<Vec<crate::energy_guidance::SoftFactor>>;
static FACTORS: LazyLock<Mutex<VecDeque<(Vec<u8>, FactorTemplate)>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
const FACTOR_CACHE_BYTES: usize = 64 * 1024 * 1024;
static SOLVER_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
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

/// Shared inference/constraint CPU budget. Nested component solves reuse these same eight workers.
pub fn inference_cpu_pool() -> &'static rayon::ThreadPool { &SOLVER_POOL }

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
        Ok(ConstraintSolver { namespace: self.namespace.clone(), rules: rules.into(), labels: labels.len(), no_relation })
    }

    pub fn compile_many(specs: &[Self], labels: &[String], no_relation: usize) -> Result<ConstraintSolver,String> {
        let mut rules = Vec::new();
        for spec in specs { rules.extend(spec.compile(labels,no_relation)?.rules.iter().cloned()); }
        Ok(ConstraintSolver { namespace: specs.iter().map(|s| s.namespace.as_str()).collect::<Vec<_>>().join("+"),
            rules: rules.into(), labels: labels.len(), no_relation })
    }

    /// Sparse expected-violation features for nonmandatory rules only. Each term has a learned
    /// coefficient in the graph energy; these features never remove a label. `flat_slots`
    /// addresses the complete batch's slot axis, preserving packed-document separation.
    pub fn soft_factors(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], labels: &[String],
        no_relation: usize, flat_slots: &[usize], document: usize) -> Result<Vec<crate::energy_guidance::SoftFactor>,String> {
        if slots.len()!=flat_slots.len(){return Err("soft factor slot mapping".into());}
        let template=self.relative_soft_factors(slots,entities,labels,no_relation)?;
        let variable=|v:usize|flat_slots[v/labels.len()]*labels.len()+v%labels.len();
        Ok(template.iter().map(|f|crate::energy_guidance::SoftFactor{document,left:variable(f.left),
            right:f.right.map(variable),feature:f.feature}).collect())
    }

    /// Compile nonmandatory rules once before preparing multiple documents.
    pub fn compile_soft(&self,labels:&[String],no_relation:usize)->Result<ConstraintSolver,String>{
        self.compile_mode(labels,no_relation,false)
    }

    pub fn relative_soft_factors(&self,slots:&[ConstraintSlot],entities:&[EntityFacts],labels:&[String],
        no_relation:usize)->Result<Arc<Vec<crate::energy_guidance::SoftFactor>>,String>{
        self.compile_soft(labels,no_relation)?.relative_soft_factors(slots,entities)
    }


    /// Exact integer sufficient statistics of the same soft-factor polynomial on a categorical
    /// graph. Duplicate resolved pointer pairs remain distinct slots; grouping counts every i<j
    /// term without materializing their potentially quadratic list.
    pub fn discrete_features(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], labels: &[String],
        no_relation: usize, selected: &[usize]) -> Result<[u64;4],String> {
        if slots.len() != selected.len() || selected.iter().any(|&r| r >= labels.len()) {
            return Err("discrete soft factor shape".into());
        }
        let compiled = self.compile_mode(labels,no_relation,false)?;
        if compiled.rules.is_empty() { return Ok([0;4]); }
        let pairs: Vec<_> = slots.iter().map(|&s| canonical_pair(s,entities)).collect();
        let mut counts = [0u128;4];
        let certain = entities.iter().any(|e| e.types_complete && matches!(e.provenance,TypeProvenance::Gold|TypeProvenance::Provided));
        for rule in compiled.rules.iter() {
            if matches!(rule.declaration.rule,Rule::TypeDomainRange { .. }) {
                if certain {
                    counts[0] += slots.iter().enumerate().filter(|&(i,&s)|
                        selected[i] == rule.labels[0] && ConstraintSolver::type_incompatible(rule,s,entities)).count() as u128;
                }
                continue;
            }
            let eligible = |i: usize| !ConstraintSolver::excepted(rule,slots[i],entities);
            if matches!(rule.declaration.rule,Rule::Cardinality { maximum, .. } if maximum != 1)
                && (0..slots.len()).filter(|&i|eligible(i)).take(2).count() == 2 {
                return Err("soft cardinality features require maximum=1".into());
            }
            let kind = interaction_kind(&rule.declaration.rule).expect("non-unary discrete rule");
            let cardinality = matches!(rule.declaration.rule,Rule::Cardinality { .. });
            let mut groups: HashMap<(&str,&str),HashMap<usize,u128>> = HashMap::new();
            let mut directed: HashMap<(&str,&str),u128> = HashMap::new();
            for i in 0..slots.len() {
                if !eligible(i) || !rule.labels.contains(&selected[i]) { continue; }
                let pair = pairs[i];
                if kind == 0 || cardinality {
                    let key = if cardinality && kind == 4 { (pair.object,pair.subject) } else { (pair.subject,pair.object) };
                    *directed.entry(key).or_default() += 1;
                } else {
                    let key = group_key(pair,kind,false);
                    let multiplicity = rule.labels.iter().filter(|&&r| r == selected[i]).count() as u128;
                    *groups.entry(key).or_default().entry(selected[i]).or_default() += multiplicity;
                }
            }
            if kind == 0 {
                for (&(s,o),&n) in &directed {
                    if s == o { counts[1] += n*(n-1)/2; }
                    else if s < o { counts[1] += n*directed.get(&(o,s)).copied().unwrap_or(0); }
                }
            } else if cardinality {
                // Mention aliases of the same canonical target are one bucket, but all slot
                // combinations with a different target contribute to the soft polynomial.
                let mut anchors: HashMap<&str,(u128,u128)> = HashMap::new();
                for ((anchor,_),n) in directed {
                    let entry = anchors.entry(anchor).or_default(); entry.0 += n; entry.1 += n*n;
                }
                counts[3] += anchors.values().map(|&(total,squares)|(total*total-squares)/2).sum::<u128>();
            } else {
                for group in groups.values() {
                    let total: u128 = group.values().sum();
                    let squares: u128 = group.values().map(|n|n*n).sum();
                    counts[2] += (total*total-squares)/2;
                }
            }
        }
        let mut result = [0;4];
        for (out,count) in result.iter_mut().zip(counts) {
            *out = u64::try_from(count).map_err(|_|"discrete soft factor count overflow")?;
        }
        Ok(result)
    }
}
impl ConstraintSolver {
    /// Immutable document-local factors. Consumers with changing live rows can filter this
    /// template without repeating rule expansion or serializing the same ontology and facts.
    pub fn relative_soft_factors(&self,slots:&[ConstraintSlot],entities:&[EntityFacts])
        ->Result<Arc<Vec<crate::energy_guidance::SoftFactor>>,String>{
        let key=serde_json::to_vec(&(self.rules.as_ref(),self.labels,slots,entities)).map_err(|e|e.to_string())?;
        let cached=FACTORS.lock().iter().find(|(k,_)|*k==key).map(|(_,factors)|factors.clone());
        let template=if let Some(factors)=cached{factors}else{
            let relative: Vec<_> = (0..slots.len()).collect();
            let factors=Arc::new(self.build_soft_factors(slots,entities,&relative,0)?);
            let bytes = key.len() + factors.len() * std::mem::size_of::<crate::energy_guidance::SoftFactor>();
            if bytes <= FACTOR_CACHE_BYTES {
                let mut cache = FACTORS.lock();
                let mut used: usize = cache.iter().map(|(k, v)| k.len() + v.len() * std::mem::size_of::<crate::energy_guidance::SoftFactor>()).sum();
                while used + bytes > FACTOR_CACHE_BYTES {
                    if let Some((k, v)) = cache.pop_front() {
                        used -= k.len() + v.len() * std::mem::size_of::<crate::energy_guidance::SoftFactor>();
                    } else { break; }
                }
                cache.push_back((key, factors.clone()));
            }
            factors
        };
        Ok(template)
    }
    fn build_soft_factors(&self,slots:&[ConstraintSlot],entities:&[EntityFacts],flat_slots:&[usize],document:usize)
        ->Result<Vec<crate::energy_guidance::SoftFactor>,String>{
        use crate::energy_guidance::SoftFactor;
        let mut terms = Vec::new();
        let pairs: Vec<_> = if self.rules.iter().any(|r| !matches!(r.declaration.rule, Rule::TypeDomainRange { .. })) {
            slots.iter().map(|&s| canonical_pair(s, entities)).collect()
        } else { Vec::new() };
        for rule in self.rules.iter() {
            let eligible = |i| !ConstraintSolver::excepted(rule,slots[i],entities);
            let variable=|i:usize,r|flat_slots[i]*self.labels+r;
            if matches!(rule.declaration.rule,Rule::TypeDomainRange { .. }) {
                for (i,&slot) in slots.iter().enumerate() {
                    if ConstraintSolver::type_incompatible(rule,slot,entities) {
                        terms.push(SoftFactor { document, left: variable(i,rule.labels[0]), right: None, feature: 0 });
                    }
                }
                continue;
            }
            let kind = interaction_kind(&rule.declaration.rule).expect("non-unary soft rule");
            let mut groups: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
            let eligible_slots: Vec<_> = (0..slots.len()).filter(|&i| eligible(i)).collect();
            if matches!(rule.declaration.rule, Rule::Cardinality { maximum, .. } if maximum != 1) && eligible_slots.len() >= 2 {
                return Err("soft cardinality features require maximum=1".into());
            }
            for &i in &eligible_slots { groups.entry(group_key(pairs[i], kind, false)).or_default().push(i); }
            for i in eligible_slots {
                let Some(neighbors) = groups.get(&group_key(pairs[i], kind, true)) else { continue; };
                for &j in neighbors.iter().filter(|&&j| j > i) {
                    let (s,t) = (pairs[i],pairs[j]);
                    let feature = match rule.declaration.rule {
                        Rule::Antisymmetric { .. } if s.subject == t.object && s.object == t.subject => Some(1),
                        Rule::MutualExclusion { scope, .. } => {
                            let same = match scope {
                                Scope::DirectedPair => s.subject == t.subject && s.object == t.object,
                                Scope::UnorderedPair => (s.subject == t.subject && s.object == t.object) || (s.subject == t.object && s.object == t.subject),
                                Scope::Subject => s.subject == t.subject,
                                Scope::Object => s.object == t.object,
                            };
                            same.then_some(2)
                        },
                        Rule::Cardinality { anchor, maximum: 1, .. } => {
                            let same = if anchor == Anchor::Subject { s.subject == t.subject && s.object != t.object } else { s.object == t.object && s.subject != t.subject };
                            same.then_some(3)
                        },
                        Rule::Cardinality { maximum, .. } if maximum != 1 => return Err("soft cardinality features require maximum=1".into()),
                        _ => None,
                    };
                    if let Some(feature) = feature {
                        for &r in &rule.labels { for &q in &rule.labels {
                            if feature != 2 || r != q { terms.push(SoftFactor { document, left: variable(i,r), right: Some(variable(j,q)), feature }); }
                        }}
                    }
                }
            }
        }
        Ok(terms)
    }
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
    #[cfg(test)]
    fn interacts(&self,s:ConstraintSlot,t:ConstraintSlot,entities:&[EntityFacts])->bool{
        self.rules.iter().any(|rule|{
            if Self::excepted(rule,s,entities)||Self::excepted(rule,t,entities){return false;}
            let (s,t)=(canonical_pair(s,entities),canonical_pair(t,entities));
            match rule.declaration.rule {
                Rule::TypeDomainRange{..}=>false,
                Rule::Antisymmetric{..}=>s.subject==t.object&&s.object==t.subject,
                Rule::Cardinality{anchor,..}=>if anchor==Anchor::Subject{s.subject==t.subject}else{s.object==t.object},
                Rule::MutualExclusion{scope,..}=>match scope{
                    Scope::DirectedPair=>s.subject==t.subject&&s.object==t.object,
                    Scope::UnorderedPair=>(s.subject==t.subject&&s.object==t.object)||(s.subject==t.object&&s.object==t.subject),
                    Scope::Subject=>s.subject==t.subject,
                    Scope::Object=>s.object==t.object,
                },
            }
        })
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
    fn components(&self, slots: &[ConstraintSlot], entities: &[EntityFacts],
        pairs: &[CanonicalPair<'_>]) -> Vec<Vec<usize>> {
        // Indexed groups preserve ascending-neighbor BFS order without a quadratic slot scan.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut membership = vec![Vec::new(); slots.len()];
        let mut patterns = BTreeSet::new();
        for rule in self.rules.iter() {
            let Some(kind) = interaction_kind(&rule.declaration.rule) else { continue; };
            if !patterns.insert(serde_json::to_vec(&(kind, &rule.declaration.exceptions)).expect("interaction key")) { continue; }
            let mut by_key: HashMap<(&str, &str), usize> = HashMap::new();
            let eligible: Vec<_> = (0..slots.len()).filter(|&i| !Self::excepted(rule, slots[i], entities)).collect();
            for &i in &eligible {
                let key = group_key(pairs[i], kind, false);
                let group = *by_key.entry(key).or_insert_with(|| { groups.push(Vec::new()); groups.len()-1 });
                groups[group].push(i);
            }
            for i in eligible {
                if let Some(&group) = by_key.get(&group_key(pairs[i], kind, true)) { membership[i].push(group); }
            }
        }
        let mut expanded = vec![false; groups.len()];
        let mut seen = vec![false; slots.len()];
        let mut components = Vec::new();
        for root in 0..slots.len() {
            if seen[root] { continue; }
            let mut component = vec![root]; seen[root] = true;
            let mut cursor = 0;
            while cursor < component.len() {
                let mut neighbors = Vec::new();
                for &group in &membership[component[cursor]] {
                    if !expanded[group] {
                        expanded[group] = true;
                        neighbors.extend(groups[group].iter().copied().filter(|&j| !seen[j]));
                    }
                }
                neighbors.sort_unstable(); neighbors.dedup();
                for j in neighbors { if !seen[j] { seen[j] = true; component.push(j); } }
                cursor += 1;
            }
            components.push(component);
        }
        components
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
    /// Exact maximum sum of input log-scores on tractable entity-sharing components. Dense
    /// components retain Level 1's masked independent decisions, explicitly marked as fallback.
    /// No candidate pruning is used to make an otherwise intractable problem look exact.
    pub fn solve(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], log_scores: &[Vec<f64>], limits: SolverLimits) -> Result<ConstraintSolution,String> {
        if log_scores.len() != slots.len() || log_scores.iter().any(|s| s.len() != self.labels || s.iter().any(|x| x.is_nan() || *x == f64::INFINITY)) {
            return Err("constraint score shape or nonfinite score".into());
        }
        let allowed = self.allowed_labels(slots, entities);
        let domains: Vec<Vec<usize>> = log_scores.iter().zip(&allowed).map(|(scores,mask)| (0..self.labels).filter(|&r| mask[r] && scores[r].is_finite()).collect()).collect();
        let mut labels: Vec<_> = domains.iter().enumerate().map(|(i,rs)| rs.iter().copied().max_by(|&a,&b| log_scores[i][a].total_cmp(&log_scores[i][b])).unwrap_or(self.no_relation)).collect();
        let pairs: Vec<_> = slots.iter().map(|&s| canonical_pair(s, entities)).collect();
        let mut remaining = limits.max_total_assignments;
        let work: Vec<_> = self.components(slots, entities, &pairs).into_iter().map(|component| {
            let combinations = component.iter().try_fold(1usize, |n,&i| n.checked_mul(domains[i].len()));
            let count = if component.len() <= limits.max_component_slots {
                combinations.filter(|&n| n <= limits.max_assignments && n <= remaining)
            } else { None };
            if let Some(count) = count { remaining -= count; }
            (component, count)
        }).collect();
        let solved: Vec<_> = SOLVER_POOL.install(|| work.into_par_iter().map(|(component, count)| {
            let mut status = ComponentStatus::FallbackSizeLimit;
            let mut best_assignment = None;
            let mut assignments = 0;
            if let Some(count) = count {
                status = ComponentStatus::Exact;
                let mut best = f64::NEG_INFINITY;
                let mut assignment = Vec::with_capacity(component.len());
                for mut code in 0..count {
                    assignment.clear();
                    let mut score = 0.0;
                    for &i in &component {
                        let r = domains[i][code % domains[i].len()]; code /= domains[i].len();
                        assignment.push((i,r)); score += log_scores[i][r];
                    }
                    assignments += 1;
                    if score > best && self.valid(&assignment, slots, entities, &pairs) { best = score; best_assignment = Some(assignment.clone()); }
                }
                if best_assignment.is_none() { status = ComponentStatus::NoFeasibleAssignment; }
            }
            (ComponentReport { slots: component, status, assignments }, best_assignment)
        }).collect());
        let mut components = Vec::with_capacity(solved.len());
        for (report, assignment) in solved {
            if let Some(assignment) = assignment { for (i,r) in assignment { labels[i] = r; } }
            components.push(report);
        }
        let fallback = components.iter().any(|c| c.status != ComponentStatus::Exact);
        Ok(ConstraintSolution { labels, report: ConstraintReport { namespace: self.namespace.clone(), fallback, components } })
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

    /// Project already Boundary-valid, Fact-true, duplicate-reduced candidates for one document.
    ///
    /// NO_RELATION's input score is ignored. Without a fixed label, every hard-allowed
    /// positive remains an alternative, including a score of -infinity (underflow is
    /// not a hard rule). A fixed label restricts the positive domain to that label;
    /// NO_RELATION remains an unconditional rejection option, never a replacement label.
    /// Exact components maximize retained Fact probability, then retained count, then
    /// positive posterior/energy score. Ties prefer earlier facts and smaller label IDs.
    /// Learned group IDs add equivalences; they never erase trusted canonical IDs.
    ///
    /// A limited component instead extends a hard-valid graph in descending learned Fact
    /// probability/source-index order, trying every allowed positive label. A removed fact then
    /// has no positive extension of the higher-priority retained facts; this is reported as a
    /// local limited-search conflict, never as a proof of global infeasibility.
    pub fn project_facts(&self, slots: &[ConstraintSlot], entities: &[EntityFacts],
        group_ids: &[usize], positive_scores: &[Vec<f64>], fact_probabilities: &[f64],
        fixed_labels: Option<&[Option<usize>]>, limits: SolverLimits) -> Result<FactProjection, String> {
        self.check_slots(slots, entities)?;
        if group_ids.len() != entities.len() || positive_scores.len() != slots.len()
            || fact_probabilities.len() != slots.len()
            || fixed_labels.is_some_and(|fixed|fixed.len()!=slots.len()
                ||fixed.iter().flatten().any(|&label|label>=self.labels))
            || fact_probabilities.iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
            || positive_scores.iter().any(|row| row.len() != self.labels
                || row.iter().enumerate().any(|(r,&score)| r != self.no_relation
                    && (score.is_nan() || score == f64::INFINITY))) {
            return Err("grouped fact projection shape, probability or positive score".into());
        }
        let allowed = self.allowed_positive_labels(slots, entities)?;
        let domains: Vec<Vec<usize>> = allowed.iter().enumerate().map(|(i, row)| {
            let mut domain: Vec<_> = (0..self.labels).filter(|&r| row[r]
                &&fixed_labels.and_then(|fixed|fixed[i]).is_none_or(|fixed|fixed==r)).collect();
            domain.sort_unstable_by(|&a,&b| positive_scores[i][b].total_cmp(&positive_scores[i][a]).then(a.cmp(&b)));
            domain
        }).collect();
        let groups = projection_groups(group_ids, entities);
        let mut names = BTreeMap::new();
        for &group in &groups { names.entry(group).or_insert_with(|| group.to_string()); }
        let pairs: Vec<_> = slots.iter().map(|slot| CanonicalPair {
            subject: names[&groups[slot.subject]].as_str(),
            object: names[&groups[slot.object]].as_str(),
        }).collect();
        let mut remaining = limits.max_total_assignments;
        let work: Vec<_> = self.components(slots, entities, &pairs).into_iter().map(|mut component| {
            component.sort_unstable();
            // One repair option in addition to each hard-allowed positive domain.
            let combinations = component.iter().try_fold(1usize, |n,&i| n.checked_mul(domains[i].len()+1));
            let count = if component.len() <= limits.max_component_slots {
                combinations.filter(|&n| n <= limits.max_assignments && n <= remaining)
            } else { None };
            if let Some(count) = count { remaining -= count; }
            (component, count)
        }).collect();
        let solved: Vec<_> = SOLVER_POOL.install(|| work.into_par_iter().map(|(component, count)| {
            let mut chosen = Vec::with_capacity(component.len());
            let mut limited = Vec::new();
            let status = if let Some(count) = count {
                let mut best = None;
                let mut assigned = Vec::with_capacity(component.len());
                for mut code in 0..count {
                    assigned.clear();
                    let mut retained = 0.0;
                    let mut kept = 0usize;
                    let mut score = 0.0;
                    // Earlier source indices vary slowest, so equal objectives keep them first.
                    for &i in component.iter().rev() {
                        let choice = code % (domains[i].len()+1);
                        code /= domains[i].len()+1;
                        let label = domains[i].get(choice).copied().unwrap_or(self.no_relation);
                        assigned.push((i,label));
                        if label != self.no_relation {
                            retained += fact_probabilities[i];
                            kept += 1;
                            score += positive_scores[i][label];
                        }
                    }
                    let objective = (retained, kept, score);
                    let better = best.is_none_or(|(p,n,s)| retained.total_cmp(&p)
                        .then(kept.cmp(&n)).then(score.total_cmp(&s)).is_gt());
                    if better && self.valid(&assigned, slots, entities, &pairs) {
                        best = Some(objective);
                        chosen.clear();
                        chosen.extend_from_slice(&assigned);
                    }
                }
                ComponentStatus::Exact
            } else {
                let mut priority = component.clone();
                priority.sort_unstable_by(|&a,&b| fact_probabilities[b].total_cmp(&fact_probabilities[a]).then(a.cmp(&b)));
                for i in priority {
                    let mut accepted = false;
                    for &label in &domains[i] {
                        chosen.push((i,label));
                        if self.valid(&chosen, slots, entities, &pairs) {
                            accepted = true;
                            break;
                        }
                        chosen.pop();
                    }
                    if !accepted {
                        chosen.push((i,self.no_relation));
                        if !domains[i].is_empty() { limited.push(i); }
                    }
                }
                ComponentStatus::FallbackSizeLimit
            };
            (ComponentReport { slots: component, status, assignments: count.unwrap_or(0) }, chosen, limited)
        }).collect());
        let mut labels = vec![self.no_relation; slots.len()];
        let mut reports = Vec::with_capacity(solved.len());
        let mut limited_search_conflicts = Vec::new();
        for (report, assigned, limited) in solved {
            for (i,label) in assigned { labels[i] = label; }
            reports.push(report);
            limited_search_conflicts.extend(limited);
        }
        let assigned: Vec<_> = labels.iter().copied().enumerate().collect();
        if !self.valid(&assigned, slots, entities, &pairs) {
            return Err("grouped fact projection did not satisfy the hard rules".into());
        }
        let repaired = labels.iter().enumerate().filter_map(|(i,&r)| (r == self.no_relation).then_some(i)).collect();
        limited_search_conflicts.sort_unstable();
        let fallback = reports.iter().any(|report| report.status != ComponentStatus::Exact);
        Ok(FactProjection {
            solution: ConstraintSolution { labels, report: ConstraintReport {
                namespace: self.namespace.clone(), fallback, components: reports,
            }},
            repaired,
            limited_search_conflicts,
        })
    }
}

// 0 reverse directed pair, 1 directed pair, 2 unordered pair, 3 subject, 4 object.
fn interaction_kind(rule: &Rule) -> Option<u8> {
    match rule {
        Rule::TypeDomainRange { .. } => None,
        Rule::Antisymmetric { .. } => Some(0),
        Rule::Cardinality { anchor, .. } => Some(if *anchor == Anchor::Subject { 3 } else { 4 }),
        Rule::MutualExclusion { scope, .. } => Some(match scope {
            Scope::DirectedPair => 1, Scope::UnorderedPair => 2, Scope::Subject => 3, Scope::Object => 4,
        }),
    }
}
fn group_key<'a>(pair: CanonicalPair<'a>, kind: u8, lookup: bool) -> (&'a str, &'a str) {
    match kind {
        0 if lookup => (pair.object, pair.subject),
        0 | 1 => (pair.subject, pair.object),
        2 if pair.subject > pair.object => (pair.object, pair.subject),
        2 => (pair.subject, pair.object),
        3 => (pair.subject, ""),
        4 => ("", pair.object),
        _ => unreachable!("interaction kind"),
    }
}

#[cfg(test)]
mod indexed_components_tests {
    use super::*;
    #[test]
    fn indexed_components_preserve_serial_bfs_and_ties() {
        let entities: Vec<_> = (0..5).map(|i| EntityFacts { id: format!("e{i}"),
            canonical_id: Some(format!("Q{}", i.min(3))), types: vec![], provenance: TypeProvenance::Unknown,
            types_complete: false }).collect();
        let labels = vec!["NO_RELATION".into(), "toy:a".into(), "toy:b".into()];
        let rules = vec![Rule::Antisymmetric { label: "toy:a".into() },
            Rule::Cardinality { label: "toy:a".into(), anchor: Anchor::Subject, maximum: 1 },
            Rule::Cardinality { label: "toy:a".into(), anchor: Anchor::Object, maximum: 1 },
            Rule::MutualExclusion { labels: labels[1..].to_vec(), scope: Scope::DirectedPair },
            Rule::MutualExclusion { labels: labels[1..].to_vec(), scope: Scope::UnorderedPair },
            Rule::MutualExclusion { labels: labels[1..].to_vec(), scope: Scope::Subject },
            Rule::MutualExclusion { labels: labels[1..].to_vec(), scope: Scope::Object }];
        for mask in 1..(1 << rules.len()) {
            let spec = OntologyConstraints { version: 1, namespace: "toy".into(), candidates: vec![], notes: vec![],
                rules: rules.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0).map(|(i, r)| ConstraintRule {
                    id: i.to_string(), hard: true, source: "test".into(),
                    exceptions: if i % 2 == 0 { vec!["Q2".into()] } else { vec![] }, rule: r.clone() }).collect() };
            let solver = spec.compile(&labels, 0).unwrap();
            let mut slots: Vec<_> = (0..5).flat_map(|s| (0..5).filter(move |&o| o != s)
                .map(move |o| ConstraintSlot { subject: s, object: o })).collect();
            slots.rotate_left(mask % 20);
            let mut seen = vec![false; slots.len()];
            let mut expected = Vec::new();
            for root in 0..slots.len() {
                if seen[root] { continue; }
                seen[root] = true;
                let mut component = vec![root];
                let mut cursor = 0;
                while cursor < component.len() {
                    for j in 0..slots.len() {
                        if !seen[j] && solver.interacts(slots[component[cursor]], slots[j], &entities) {
                            seen[j] = true; component.push(j);
                        }
                    }
                    cursor += 1;
                }
                expected.push(component);
            }
            let scores = vec![vec![0.0; labels.len()]; slots.len()];
            let result = solver.solve(&slots, &entities, &scores, SolverLimits {
                max_component_slots: 0, ..SolverLimits::default() }).unwrap();
            assert_eq!(result.report.components.iter().map(|c| c.slots.clone()).collect::<Vec<_>>(), expected);
            assert!(result.labels.iter().all(|&r| r == 2), "fallback retains last-label ties");
        }
        let spec = OntologyConstraints { version: 1, namespace: "toy".into(), rules: vec![],
            candidates: vec![], notes: vec![] };
        let exact = spec.compile(&labels, 0).unwrap().solve(&[ConstraintSlot { subject: 0, object: 1 }],
            &entities, &[vec![0.0; 3]], SolverLimits::default()).unwrap();
        assert_eq!(exact.labels, vec![0], "exact enumeration retains first-label ties");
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
#[derive(Clone, Copy, Debug)]
pub struct DerivationThresholds { pub min_support: usize, pub min_opportunities: usize }
impl Default for DerivationThresholds {
    fn default() -> Self { Self { min_support: 1000, min_opportunities: 100 } }
}
/// Streaming, train-only observed-hard candidate derivation. Completeness must mean exhaustive
/// relation annotation, not just presence of positive labels. Incomplete silver graphs cannot
/// establish antisymmetry, exclusions or functionality by absence of an annotation.
#[derive(Default)]
pub struct TrainingRuleDeriver {
    support: BTreeMap<String,usize>,
    opportunities: BTreeMap<String,usize>,
    reverse_violations: BTreeMap<String,usize>,
    functional_violations: BTreeMap<String,usize>,
    domains: BTreeMap<String,BTreeSet<String>>,
    ranges: BTreeMap<String,BTreeSet<String>>,
    typed: BTreeMap<String,usize>,
    complete_support: BTreeMap<String,usize>,
    cooccurrence: BTreeMap<(String,String),usize>,
}
impl TrainingRuleDeriver {
    pub fn observe(&mut self, split: &str, complete: bool, entities: &[EntityFacts], relations: &[(usize,usize,String)]) -> Result<(),String> {
        if split != "train" { return Err("ontology candidates may use only training records".into()); }
        let mut by_label: BTreeMap<&str,BTreeSet<(usize,usize)>> = BTreeMap::new();
        for (s,o,r) in relations {
            if *s >= entities.len() || *o >= entities.len() { return Err("training relation entity outside graph".into()); }
            by_label.entry(r).or_default().insert((*s,*o));
        }
        if complete {
            for (index,(&r,pairs)) in by_label.iter().enumerate(){
                *self.complete_support.entry(r.into()).or_default()+=pairs.len();
                for (&q,other) in by_label.iter().skip(index+1){
                    *self.cooccurrence.entry((r.into(),q.into())).or_default()+=pairs.intersection(other).count();
                }
            }
        }
        for (r,pairs) in by_label {
            *self.support.entry(r.into()).or_default() += pairs.len();
            for &(s,o) in &pairs {
                let certain = |e: &EntityFacts| e.types_complete && matches!(e.provenance, TypeProvenance::Gold | TypeProvenance::Provided);
                if certain(&entities[s]) && certain(&entities[o]) {
                    *self.typed.entry(r.into()).or_default() += 1;
                    self.domains.entry(r.into()).or_default().extend(entities[s].types.iter().cloned());
                    self.ranges.entry(r.into()).or_default().extend(entities[o].types.iter().cloned());
                }
            }
            if complete {
                *self.opportunities.entry(r.into()).or_default() += pairs.iter().map(|(s,_)| s).collect::<BTreeSet<_>>().len();
                *self.reverse_violations.entry(r.into()).or_default() += pairs.iter().filter(|&&(s,o)| pairs.contains(&(o,s))).count();
                let mut targets: BTreeMap<usize,BTreeSet<usize>> = BTreeMap::new();
                for &(s,o) in &pairs { targets.entry(s).or_default().insert(o); }
                *self.functional_violations.entry(r.into()).or_default() += targets.values().filter(|set| set.len() > 1).count();
            }
        }
        Ok(())
    }
    pub fn candidates(&self, thresholds: DerivationThresholds) -> Vec<RuleCandidate> {
        let mut result = Vec::new();
        for (r,&support) in &self.support {
            if support < thresholds.min_support { continue; }
            let opportunities = self.opportunities.get(r).copied().unwrap_or(0);
            let mut push = |rule, opportunities| result.push(RuleCandidate { rule, support, opportunities, violations: 0, active: false, source: "training-only zero-observed-violation candidate; requires ontology review".into() });
            if opportunities >= thresholds.min_opportunities && self.complete_support.get(r).copied().unwrap_or(0)>=thresholds.min_support {
                if self.reverse_violations.get(r).copied().unwrap_or(0) == 0 { push(Rule::Antisymmetric { label: r.clone() }, opportunities); }
                if self.functional_violations.get(r).copied().unwrap_or(0) == 0 { push(Rule::Cardinality { label: r.clone(), anchor: Anchor::Subject, maximum: 1 }, opportunities); }
            }
            if self.typed.get(r).copied().unwrap_or(0) == support {
                push(Rule::TypeDomainRange { label: r.clone(), domain: self.domains[r].iter().cloned().collect(), range: self.ranges[r].iter().cloned().collect() }, support);
            }
        }
        for (index,(r,&support)) in self.complete_support.iter().enumerate(){
            if support<thresholds.min_support{continue;}
            for (q,&other_support) in self.complete_support.iter().skip(index+1){
                if other_support<thresholds.min_support||r.split(':').next()!=q.split(':').next(){continue;}
                let opportunities=support+other_support;
                if opportunities>=thresholds.min_opportunities&&self.cooccurrence.get(&(r.clone(),q.clone())).copied().unwrap_or(0)==0{
                    result.push(RuleCandidate{rule:Rule::MutualExclusion{labels:vec![r.clone(),q.clone()],scope:Scope::DirectedPair},
                        support:support.min(other_support),opportunities,violations:0,active:false,
                        source:"training-only exhaustive same-pair label sets; ontology review required".into()});
                }
            }
        }
        result
    }
}
