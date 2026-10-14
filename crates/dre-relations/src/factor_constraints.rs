//! Explicit ontology rules, Level 1 masks, and exact small-component MAP decoding (§7.2).
//! Empirical training regularities are candidates, never automatically hard ontology rules.
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
#[derive(Clone, Copy, Debug)]
pub struct ConstraintSlot { pub subject: usize, pub object: usize }
#[derive(Clone, Copy, Debug)]
pub struct SolverLimits { pub max_component_slots: usize, pub max_assignments: usize }
impl Default for SolverLimits {
    fn default() -> Self { Self { max_component_slots: 10, max_assignments: 1_000_000 } }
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
#[derive(Clone, Debug)]
struct CompiledRule { declaration: ConstraintRule, labels: Vec<usize> }
#[derive(Clone, Debug)]
pub struct ConstraintSolver { namespace: String, rules: Vec<CompiledRule>, labels: usize, no_relation: usize }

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
        Ok(ConstraintSolver { namespace: self.namespace.clone(), rules, labels: labels.len(), no_relation })
    }

    pub fn compile_many(specs: &[Self], labels: &[String], no_relation: usize) -> Result<ConstraintSolver,String> {
        let mut combined = ConstraintSolver { namespace: specs.iter().map(|s| s.namespace.as_str()).collect::<Vec<_>>().join("+"), rules: Vec::new(), labels: labels.len(), no_relation };
        for spec in specs { combined.rules.extend(spec.compile(labels,no_relation)?.rules); }
        Ok(combined)
    }

    /// Sparse expected-violation features for nonmandatory rules only. Each term has a learned
    /// coefficient in the graph energy; these features never remove a label. `flat_slots`
    /// addresses the complete batch's slot axis, preserving packed-document separation.
    pub fn soft_factors(&self, slots: &[ConstraintSlot], entities: &[EntityFacts], labels: &[String],
        no_relation: usize, flat_slots: &[usize], document: usize) -> Result<Vec<crate::energy_guidance::SoftFactor>,String> {
        use crate::energy_guidance::SoftFactor;
        if slots.len() != flat_slots.len() { return Err("soft factor slot mapping".into()); }
        let compiled = self.compile_mode(labels,no_relation,false)?;
        let mut terms = Vec::new();
        for rule in &compiled.rules {
            let eligible = |i| !ConstraintSolver::excepted(rule,slots[i],entities);
            let variable = |i: usize,r| flat_slots[i]*labels.len()+r;
            if matches!(rule.declaration.rule,Rule::TypeDomainRange { .. }) {
                for (i,&slot) in slots.iter().enumerate() {
                    if ConstraintSolver::type_incompatible(rule,slot,entities) {
                        terms.push(SoftFactor { document, left: variable(i,rule.labels[0]), right: None, feature: 0 });
                    }
                }
                continue;
            }
            for i in 0..slots.len() {
                if !eligible(i) { continue; }
                for j in i+1..slots.len() {
                    if !eligible(j) { continue; }
                    let (s,t) = (canonical_pair(slots[i],entities),canonical_pair(slots[j],entities));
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
}
impl ConstraintSolver {
    fn excepted(rule: &CompiledRule, slot: ConstraintSlot, entities: &[EntityFacts]) -> bool {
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
            for rule in &self.rules {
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
    fn valid(&self, assigned: &[(usize, usize)], slots: &[ConstraintSlot], entities: &[EntityFacts]) -> bool {
        for rule in &self.rules {
            let selected = |(i,r): (usize,usize)| rule.labels.contains(&r) && !Self::excepted(rule, slots[i], entities);
            for (a,&(i,ri)) in assigned.iter().enumerate().filter(|(_,x)| selected(**x)) {
                let s = canonical_pair(slots[i],entities);
                if let Rule::Cardinality { anchor, maximum, .. } = rule.declaration.rule {
                    let ends = |j: usize| {let pair=canonical_pair(slots[j],entities);if anchor==Anchor::Subject{(pair.subject,pair.object)}else{(pair.object,pair.subject)}};
                    let key = ends(i).0;
                    let count = assigned.iter().enumerate().filter(|(index, entry)| {
                        let (j,r) = **entry;
                        selected((j,r)) && ends(j).0 == key
                            && !assigned[..*index].iter().any(|&(k,q)| selected((k,q)) && ends(k) == ends(j))
                    }).count();
                    if count > maximum { return false; }
                }
                for &(j,rj) in assigned[a+1..].iter().filter(|x| selected(**x)) {
                    let t = canonical_pair(slots[j],entities);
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
        let mut seen = vec![false; slots.len()];
        let mut components = Vec::new();
        for root in 0..slots.len() {
            if seen[root] { continue; }
            let mut component = vec![root]; seen[root] = true;
            let mut cursor = 0;
            while cursor < component.len() {
                let s = slots[component[cursor]];
                for (j,t) in slots.iter().enumerate() {
                    if !seen[j] && self.interacts(s,*t,entities) {
                        seen[j] = true; component.push(j);
                    }
                }
                cursor += 1;
            }
            let combinations = component.iter().try_fold(1usize, |n,&i| n.checked_mul(domains[i].len()));
            let mut status = ComponentStatus::Exact;
            let mut assignments = 0;
            if component.len() > limits.max_component_slots || combinations.is_none_or(|n| n > limits.max_assignments) {
                status = ComponentStatus::FallbackSizeLimit;
            } else {
                // Iterative mixed-radix enumeration avoids recursion depth from external schemas.
                let count = combinations.unwrap();
                let mut best = f64::NEG_INFINITY;
                let mut best_assignment = None;
                let mut assignment = Vec::with_capacity(component.len());
                for mut code in 0..count {
                    assignment.clear();
                    let mut score = 0.0;
                    for &i in &component {
                        let r = domains[i][code % domains[i].len()]; code /= domains[i].len();
                        assignment.push((i,r)); score += log_scores[i][r];
                    }
                    assignments += 1;
                    if score > best && self.valid(&assignment, slots, entities) { best = score; best_assignment = Some(assignment.clone()); }
                }
                if let Some(assignment) = best_assignment { for (i,r) in assignment { labels[i] = r; } }
                else { status = ComponentStatus::NoFeasibleAssignment; }
            }
            components.push(ComponentReport { slots: component, status, assignments });
        }
        let fallback = components.iter().any(|c| c.status != ComponentStatus::Exact);
        Ok(ConstraintSolution { labels, report: ConstraintReport { namespace: self.namespace.clone(), fallback, components } })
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
