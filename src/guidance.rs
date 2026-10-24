//! Shared training/inference guidance context. Source bytes and token IDs are not inputs.
use burn::prelude::*;
use burn::tensor::{IndexingUpdateOp, activation::{softmax,softplus}};
use dre_relations::{SlotPlan, SoftState, StepOutput};
use dre_relations::energy_guidance::{EnergyGuidance,EnergyTopology,SoftConstraintFactors,corrupt_plausible_graph_per_document};
use dre_relations::factor_constraints::{ConstraintReport, ConstraintSlot, ConstraintSolver, EntityFacts, OntologyConstraints, SolverLimits, TypeProvenance};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use crate::{config::RelationExtractorConfig, model::RelationExtractor};
use std::collections::VecDeque;
use std::sync::LazyLock;
use parking_lot::Mutex;
use std::sync::Arc;
use dre_relations::energy_guidance::SoftFactor;

struct SoftTemplate {
    key:Vec<u8>,factors:SoftConstraintFactors,bytes:usize,
}
static SOFT_TEMPLATES: LazyLock<Mutex<VecDeque<SoftTemplate>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
const SOFT_TEMPLATE_BYTES: usize = 256 * 1024 * 1024;

fn insert_soft_template(cache:&mut VecDeque<SoftTemplate>,key:Vec<u8>,factors:&SoftConstraintFactors) {
    // Clones may populate lazy incident indices later; eviction must subtract the same snapshot.
    let bytes=key.len()+factors.index_bytes();
    if bytes>SOFT_TEMPLATE_BYTES {return;}
    let mut used:usize=cache.iter().map(|entry|entry.bytes).sum();
    while used+bytes>SOFT_TEMPLATE_BYTES||cache.len()>=16 {
        if let Some(entry)=cache.pop_front() {used-=entry.bytes;}else{break;}
    }
    cache.push_back(SoftTemplate {key,factors:factors.clone(),bytes});
}

fn soft_templates(config: &RelationExtractorConfig,
    documents: &[(Vec<usize>,Vec<ConstraintSlot>,Vec<EntityFacts>)], shape: [usize;3],
    device: &Device) -> Result<SoftConstraintFactors,String> {
    if !config.guidance.energy_enabled {
        return Ok(SoftConstraintFactors::new(&[],documents.len(),shape.iter().product(),device));
    }
    let key = serde_json::to_vec(&(&config.guidance.constraint_specs,&config.ontology.labels,
        config.no_relation_label(),documents,shape,format!("{device:?}"))).map_err(|e|e.to_string())?;
    {
        let mut cache = SOFT_TEMPLATES.lock();
        if let Some(index) = cache.iter().position(|entry| entry.key == key) {
            let entry = cache.remove(index).expect("soft template cache position");
            let result = entry.factors.clone();
            cache.push_back(entry);
            return Ok(result);
        }
    }
    let mut terms = Vec::new();
    let classes=config.ontology.labels.len();
    let solvers=config.guidance.constraint_specs.iter().map(|spec|
        spec.compile_soft(&config.ontology.labels,config.no_relation_label())).collect::<Result<Vec<_>,_>>()?;
    for (document,(flats,slots,entities)) in documents.iter().enumerate(){
        let variable=|relative:usize|flats[relative/classes]*classes+relative%classes;
        for solver in &solvers{
            let template=solver.relative_soft_factors(slots,entities)?;
            terms.extend(template.iter().map(|factor|SoftFactor{document,left:variable(factor.left),
                right:factor.right.map(variable),feature:factor.feature}));
        }
    }
    let result = SoftConstraintFactors::new(&terms,documents.len(),shape.iter().product(),device);
    insert_soft_template(&mut SOFT_TEMPLATES.lock(),key,&result);
    Ok(result)
}

type RelativeOutputFactors=Vec<Vec<Arc<Vec<SoftFactor>>>>;
struct OutputHeadTemplate {
    documents:Vec<(Vec<usize>,Vec<ConstraintSlot>,Vec<EntityFacts>)>,
    relative:std::sync::OnceLock<RelativeOutputFactors>,
    classes:usize,
}

impl OutputHeadTemplate {
    fn relative(&self,config:&RelationExtractorConfig)->Result<&RelativeOutputFactors,String>{
        if self.relative.get().is_none(){
            let solvers=if config.guidance.energy_enabled{config.guidance.constraint_specs.iter().map(|spec|
                spec.compile_soft(&config.ontology.labels,config.no_relation_label())).collect::<Result<Vec<_>,_>>()?}
                else{Vec::new()};
            let relative=self.documents.iter().map(|(_,slots,entities)|{
                solvers.iter().map(|solver|solver.relative_soft_factors(slots,entities)).collect::<Result<Vec<_>,_>>()
            }).collect::<Result<Vec<_>,String>>()?;
            let _=self.relative.set(relative);
        }
        Ok(self.relative.get().expect("prepared relative output factors"))
    }

    fn factors(&self,config:&RelationExtractorConfig,pairs:&[Option<(usize,usize)>],device:&Device)->Result<SoftConstraintFactors,String>{
        let mut terms=Vec::new();let classes=self.classes;
        for (document,((flats,_,_),templates)) in self.documents.iter().zip(self.relative(config)?).enumerate(){
            let variable=|relative:usize|flats[relative/classes]*classes+relative%classes;
            for template in templates{
                terms.extend(template.iter().filter_map(|factor|{
                    let left=variable(factor.left);let right=factor.right.map(variable);
                    if pairs[left/classes].is_none()||right.is_some_and(|right|pairs[right/classes].is_none()){return None;}
                    Some(SoftFactor{document,left,right,feature:factor.feature})
                }));
            }
        }
        Ok(SoftConstraintFactors::new(&terms,self.documents.len(),pairs.len()*classes,device))
    }
}

pub(crate) struct OutputHeadGraph {
    pub topology:EnergyTopology,
    pub factors:SoftConstraintFactors,
    pub allowed_positive:Vec<Vec<bool>>,
    template:Arc<OutputHeadTemplate>,
}

/// Pre-link graph metadata for the shared training/inference output-head features. Proposed
/// endpoint instances are not merged here; supplied entity clusters remain observed inputs.
pub(crate) fn output_head_graph(config:&RelationExtractorConfig,plan:&SlotPlan,
    pairs:&[Option<(usize,usize)>],facts:&[Vec<Vec<EntityFacts>>],device:&Device)->Result<OutputHeadGraph,String>{
    let topology=EnergyTopology::from_resolved_pairs(plan,pairs,device);
    let r=config.ontology.labels.len();let nr=config.no_relation_label();
    let mut allowed_positive=vec![vec![false;r];plan.batch()*plan.slots_per_row()];
    let solver=OntologyConstraints::compile_many(&config.guidance.constraint_specs,&config.ontology.labels,nr)?;
    let mut documents=Vec::with_capacity(topology.documents.len());
    for &(row,document) in &topology.documents{
        let entities=facts.get(row).and_then(|documents|documents.get(document)).ok_or("missing output-head facts")?;
        let mut flats=Vec::new();let mut slots=Vec::new();
        for (query,_) in plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document){
            let flat=row*plan.slots_per_row()+query;
            if let Some((subject,object))=pairs[flat]{
                if subject>=entities.len()||object>=entities.len(){return Err("output-head pair has missing entity facts".into());}
                flats.push(flat);slots.push(ConstraintSlot{subject,object});
            }
        }
        let masks=solver.allowed_positive_labels(&slots,entities)?;
        for (&flat,mask) in flats.iter().zip(masks){allowed_positive[flat]=mask;}
        documents.push((flats,slots,entities.clone()));
    }
    let factors=soft_templates(config,&documents,[plan.batch(),plan.slots_per_row(),r],device)?;
    let template=Arc::new(OutputHeadTemplate{documents,relative:std::sync::OnceLock::new(),classes:r});
    Ok(OutputHeadGraph{topology,factors,allowed_positive,template})
}

impl OutputHeadGraph {
    /// Removing rows cannot change any surviving unary/pair rule. Filtering each immutable
    /// document template preserves rule, slot and label order, including duplicate pairs.
    pub(crate) fn with_live_pairs(&self,config:&RelationExtractorConfig,plan:&SlotPlan,pairs:&[Option<(usize,usize)>],device:&Device)->Result<Self,String>{
        let topology=EnergyTopology::from_resolved_pairs(plan,pairs,device);
        let mut allowed_positive=self.allowed_positive.clone();
        for (pair,allowed) in pairs.iter().zip(&mut allowed_positive){
            if pair.is_none(){allowed.fill(false);}
        }
        let factors=self.template.factors(config,pairs,device)?;
        Ok(Self{topology,factors,allowed_positive,template:self.template.clone()})
    }
}

/// Frozen per-namespace definitions are copied into config.json, so checkpoint execution does
/// not depend on a writable external ontology path or on live Wikidata responses.
pub fn builtin_constraint_specs()->Vec<OntologyConstraints>{
    [
        include_str!("../data/ontology_constraints/sredfm.json"),
        include_str!("../data/ontology_constraints/redfm.json"),
        include_str!("../data/ontology_constraints/redocred.json"),
        include_str!("../data/ontology_constraints/webred.json"),
        include_str!("../data/ontology_constraints/klue.json"),
    ].iter().map(|json|OntologyConstraints::from_json(json).expect("pinned ontology constraint schema")).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentConstraintReport {
    pub row: usize,
    pub document: usize,
    #[serde(flatten)]
    pub report: ConstraintReport,
}
#[derive(Clone, Debug)]
pub struct GuidanceDecision {
    /// Flat [B*M] label choices; padding is NO_RELATION. Posterior probabilities are deliberately
    /// not replaced by one-hot decisions: energy ranking is not a calibrated probability model.
    pub labels: Vec<usize>,
    pub constraints: Vec<DocumentConstraintReport>,
    pub energy_candidates: usize,
}

/// Optional attribution of terminal decisions on the exact same posterior and feasible graphs.
#[derive(Clone,Debug,Serialize)]
pub struct GuidanceDiagnostics {
    pub pre_terminal_probabilities: Vec<f32>,
    pub base_labels: Vec<usize>,
    pub constrained_labels: Vec<usize>,
    pub posterior_labels: Vec<usize>,
    pub candidate_labels: Vec<Vec<usize>>,
    pub candidate_constraints: Vec<Vec<DocumentConstraintReport>>,
    pub posterior_log_scores: Vec<Vec<Option<f64>>>,
    pub energy_scores: Vec<Vec<f64>>,
    pub soft_feature_counts: Vec<Vec<[u64;4]>>,
    pub energy_features: dre_relations::energy_guidance::DiscreteEnergyDiagnostics,
    pub selected_energy_candidates: Vec<usize>,
    pub selected_posterior_candidates: Vec<usize>,
    pub document_flats: Vec<Vec<usize>>,
    pub forbidden_labels: Vec<Vec<usize>>,
}

fn posterior_candidates(scores:&[Vec<f64>])->Vec<usize> {
    (0..scores[0].len()).map(|document|(0..scores.len()).max_by(|&a,&b|
        scores[a][document].total_cmp(&scores[b][document]).then(b.cmp(&a))).unwrap()).collect()
}
#[derive(Debug)]
pub struct GuidanceContext {
    pub topology: EnergyTopology,
    pub soft_factors: SoftConstraintFactors,
    solver:ConstraintSolver,
    documents: Vec<(Vec<usize>,Vec<ConstraintSlot>,Vec<EntityFacts>)>,
    mask: Option<Tensor<3>>,
    shape: [usize;3],
}
impl GuidanceContext {
    /// `facts[row][document][entity]`. If unavailable, use `unknown_facts`: no type exclusion.
    pub fn new(config: &RelationExtractorConfig, plan: &SlotPlan, facts: &[Vec<Vec<EntityFacts>>], device: &Device) -> Result<Self,String> {
        Self::new_with_soft_energy(config,plan,facts,true,device)
    }
    fn new_with_soft_energy(config:&RelationExtractorConfig,plan:&SlotPlan,facts:&[Vec<Vec<EntityFacts>>],
        soft_energy:bool,device:&Device)->Result<Self,String>{
        let topology=EnergyTopology::from_plan(plan,device);
        let r=config.ontology.labels.len(); let shape=[plan.batch(),plan.slots_per_row(),r];
        let solver=OntologyConstraints::compile_many(&config.guidance.constraint_specs,&config.ontology.labels,config.no_relation_label())?;
        let mut documents=Vec::new(); let mut mask:Option<Vec<f32>>=None;
        for &(row,document) in &topology.documents {
            let entities=facts.get(row).and_then(|docs|docs.get(document)).ok_or("missing guidance document facts")?.clone();
            let mut flats=Vec::new();let mut slots=Vec::new();
            for (k,slot) in plan.rows()[row].iter().enumerate().filter(|(_,s)|s.document==document) {
                let flat=row*shape[1]+k;
                let (subject,object)=(slot.subject,slot.object);
                if subject>=entities.len()||object>=entities.len(){return Err("missing guidance entity facts".into());}
                flats.push(flat);slots.push(ConstraintSlot{subject,object});
            }
            for (&flat,allowed) in flats.iter().zip(solver.allowed_labels(&slots,&entities)){
                for (label,allowed) in allowed.into_iter().enumerate(){
                    if !allowed{mask.get_or_insert_with(||vec![0.0;shape.iter().product()])[flat*r+label]=f32::NEG_INFINITY;}
                }
            }
            documents.push((flats,slots,entities));
        }
        let soft_factors=if soft_energy {soft_templates(config,&documents,shape,device)?}
            else {SoftConstraintFactors::new(&[],documents.len(),shape.iter().product(),device)};
        Ok(Self{topology,soft_factors,solver,documents,mask:mask.map(|values|Tensor::from_data(TensorData::new(values,shape),device)),shape})
    }
    /// Full-state derivative includes stopped neighbors; only selected active output logits are
    /// changed. The normal update performs softmax once, at its configured temperature.
    pub fn transform(&self, config:&RelationExtractorConfig, model:&RelationExtractor, context:Tensor<3>, state:&SoftState, mut output:StepOutput, active:&[usize]) -> StepOutput {
        let energy=config.guidance.energy_enabled&&config.guidance.energy_step_guidance;
        if !energy&&self.mask.is_none(){return output;}
        let device=output.relation.device(); let n=active.len();
        debug_assert!(active.iter().all(|&index|index<self.shape[0]*self.shape[1]&&index<=i32::MAX as usize),
            "guidance active index outside full physical query axis");
        debug_assert_eq!(output.relation.dims()[0]*output.relation.dims()[1],n);
        debug_assert_eq!(output.relation.dims()[2],self.shape[2]);
        let indices=Tensor::<1,Int>::from_data(TensorData::new(active.iter().map(|&i|i as i32).collect::<Vec<_>>(),[n]),&device);
        let output_shape=output.relation.dims();
        let select=|x:Tensor<3>|{debug_assert_eq!(x.dims(),self.shape);
            x.reshape([self.shape[0]*self.shape[1],self.shape[2]]).select(0,indices.clone()).reshape(output_shape)};
        if energy {
            let gradient=model.energy.gradient_with_factors(context,state.relation.clone(),&self.topology,&self.soft_factors);
            output.relation=output.relation.clone()-select(gradient).mul_scalar(config.guidance.energy_lambda*config.schedule().temperature);
        }
        if let Some(mask)=&self.mask{output.relation=output.relation.clone()+select(mask.clone());}
        output
    }
    pub fn mask_posterior(&self, posterior:Tensor<3>)->Tensor<3>{
        match &self.mask{Some(mask)=>softmax(posterior.clamp_min(1e-30).log()+mask.clone(),2),None=>posterior}
    }

    /// Project each finished proposal independently, then energy-rank the valid finished graphs.
    /// This ordering prevents a later unconstrained energy choice from undoing exact rules.
    /// Gumbel perturbations provide plausible alternatives from the same final posterior.
    pub fn finish(&self, config:&RelationExtractorConfig, model:&RelationExtractor, context:Tensor<3>, state:&mut SoftState, seed:u64) -> Result<GuidanceDecision,String> {
        self.finish_observed(config,model,context,state,seed,false).map(|(decision,_)|decision)
    }

    /// The capture flag records host features only; all candidate/solver/ranking decisions are shared.
    pub fn finish_observed(&self,config:&RelationExtractorConfig,model:&RelationExtractor,context:Tensor<3>,
        state:&mut SoftState,seed:u64,capture:bool)->Result<(GuidanceDecision,Option<GuidanceDiagnostics>),String> {
        let pre_terminal=capture.then(||state.relation.to_data().try_to_vec_as::<f32>().expect("pre-terminal FP32 posterior"));
        state.relation=self.mask_posterior(state.relation.clone());
        let probabilities=state.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())?;
        let probabilities: Vec<f64> = probabilities.into_iter().map(|p| f64::from(p).ln()).collect();
        let count=if config.guidance.energy_enabled{config.guidance.energy_rerank_candidates}else{1};
        if config.guidance.energy_enabled && !(2..=8).contains(&count){return Err("energy rerank candidates must be 2–8".into());}
        let mut rng=StdRng::seed_from_u64(seed);let mut decisions=Vec::new();
        let labels=self.shape[2];
        for candidate in 0..count {
            let mut selected=vec![config.no_relation_label();self.shape[0]*self.shape[1]];let mut reports=Vec::new();
            for (d,(flats,slots,entities)) in self.documents.iter().enumerate() {
                let scores:Vec<Vec<f64>>=flats.iter().map(|&flat| (0..labels).map(|r|{
                    let base=probabilities[flat*labels+r];
                    if base==f64::NEG_INFINITY{return base;}
                    let noise=if candidate==0{0.0}else{-(-rng.random::<f64>().clamp(1e-12,1.0-1e-12).ln()).ln()};
                    base+noise
                }).collect()).collect();
                let solution=self.solver.solve(slots,entities,&scores,SolverLimits{
                    max_component_slots:config.guidance.max_component_slots,max_assignments:config.guidance.max_assignments,
                    max_total_assignments:config.guidance.max_total_assignments.unwrap_or(usize::MAX)})?;
                let (row,document)=self.topology.documents[d];
                reports.push(DocumentConstraintReport{row,document,report:solution.report});let assigned=solution.labels;
                for (&flat,r) in flats.iter().zip(assigned){selected[flat]=r;}
            }
            decisions.push(GuidanceDecision{labels:selected,constraints:reports,energy_candidates:count});
        }
        if count==1 && !capture {return Ok((decisions.remove(0),None));}
        let candidates: Vec<_> = decisions.iter().map(|d| d.labels.as_slice()).collect();
        let feature_counts = decisions.iter().map(|decision| {
            self.documents.iter().map(|(flats,slots,entities)| {
                let selected: Vec<_> = flats.iter().map(|&flat| decision.labels[flat]).collect();
                let mut counts = [0u64;4];
                for spec in &config.guidance.constraint_specs {
                    let features = spec.discrete_features(slots,entities,&config.ontology.labels,config.no_relation_label(),&selected)?;
                    for (total,value) in counts.iter_mut().zip(features) {
                        *total = total.checked_add(value).ok_or("soft factor count overflow")?;
                    }
                }
                Ok(counts)
            }).collect::<Result<Vec<_>,String>>()
        }).collect::<Result<Vec<_>,_>>()?;
        let (energies,energy_features)=model.energy.discrete_energies_observed(context,&candidates,&self.topology,&feature_counts,capture);
        let selected=if count==1 {vec![0;self.documents.len()]} else {
            dre_relations::energy_guidance::select_energy_candidates(&energies)
        };
        let mut result=GuidanceDecision{labels:vec![config.no_relation_label();self.shape[0]*self.shape[1]],constraints:Vec::new(),energy_candidates:count};
        for (d,(flats,_,_)) in self.documents.iter().enumerate(){
            let best = selected[d];
            for &flat in flats{result.labels[flat]=decisions[best].labels[flat];}
            result.constraints.push(decisions[best].constraints[d].clone());
        }
        let diagnostics=if let Some(pre_terminal_probabilities)=pre_terminal {
            let base_labels=pre_terminal_probabilities.chunks(labels).map(|p|
                p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).expect("label posterior").0).collect();
            let posterior_scores:Vec<Vec<f64>>=decisions.iter().map(|decision|self.documents.iter().map(|(flats,_,_)|
                flats.iter().map(|&flat|probabilities[flat*labels+decision.labels[flat]]).sum()).collect()).collect();
            let posterior_selected=posterior_candidates(&posterior_scores);
            let mut posterior_labels=vec![config.no_relation_label();self.shape[0]*self.shape[1]];
            for (d,(flats,_,_)) in self.documents.iter().enumerate() {
                for &flat in flats {posterior_labels[flat]=decisions[posterior_selected[d]].labels[flat];}
            }
            let forbidden_labels=match &self.mask {
                Some(mask)=>mask.to_data().try_to_vec_as::<f32>().expect("hard label mask").chunks(labels)
                    .map(|row|row.iter().enumerate().filter(|(_,value)|!value.is_finite()).map(|(label,_)|label).collect()).collect(),
                None=>vec![Vec::new();self.shape[0]*self.shape[1]],
            };
            Some(GuidanceDiagnostics {
                pre_terminal_probabilities,base_labels,constrained_labels:decisions[0].labels.clone(),posterior_labels,
                candidate_constraints:decisions.iter().map(|d|d.constraints.clone()).collect(),
                candidate_labels:decisions.into_iter().map(|d|d.labels).collect(),
                posterior_log_scores:posterior_scores.into_iter().map(|scores|scores.into_iter().map(|v|v.is_finite().then_some(v)).collect()).collect(),
                energy_scores:energies,soft_feature_counts:feature_counts,
                energy_features:energy_features.expect("requested categorical energy features"),
                selected_energy_candidates:selected,selected_posterior_candidates:posterior_selected,
                document_flats:self.documents.iter().map(|(flats,_,_)|flats.clone()).collect(),forbidden_labels,
            })
        } else {None};
        Ok((result,diagnostics))
    }
}

pub fn unknown_facts(plan:&SlotPlan)->Vec<Vec<Vec<EntityFacts>>>{
    plan.rows().iter().enumerate().map(|(row,_)|{
        let mut docs=Vec::new();let mut document=0;
        while plan.try_document_range(row,document).is_some(){
            let count=plan.rows()[row].iter().filter(|s|s.document==document).map(|s|s.subject.max(s.object)+1).max().unwrap_or(0);
            docs.push((0..count).map(|i|EntityFacts{id:format!("e{i}"),canonical_id:None,types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false}).collect());document+=1;
        }docs
    }).collect()
}

/// Preserve trusted native identities for exception lists and distinct-value cardinalities.
/// Native coarse NER tags are not a complete Wikidata type closure.
pub fn record_facts(record:&crate::data::Record)->Vec<EntityFacts>{
    record.entities.iter().map(|entity|EntityFacts{id:format!("e{}",entity.id),canonical_id:entity.source_id.clone(),
        types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false}).collect()
}

fn splice_unknown_relation_context(gold:&mut [f32],posterior:&[f32],known:&[bool],labels:usize) {
    assert_eq!(gold.len(),posterior.len());assert_eq!(gold.len(),known.len()*labels);
    for (slot,&known) in known.iter().enumerate() {
        if !known {gold[slot*labels..(slot+1)*labels].copy_from_slice(&posterior[slot*labels..(slot+1)*labels]);}
    }
}

/// One ranking loss per real document in a physical mode, in row/document order. Targets must
/// come from this plan. Gold label sets and eligibility stay on the host; only the detached
/// proposal is read back, once for the entire mode. Each RNG continues its existing document
/// stream after the query losses have consumed it.
///
/// `local_energy` is the attached projection of the original supplied-pair context. Reuse the
/// learned-output feature builder's projection only when its pair context is identical; partially
/// observed output boundaries may instead require a separate physical-mode projection.
/// The ranking graph deliberately retains the previous unknown-fact identity semantics instead
/// of reusing the output heads' trusted-canonical graph. No eligible corruption means a true
/// constant zero: energy parameters receive no gradient entry or optimizer decay from this loss.
pub fn energy_training_losses<R:Rng>(energy:&EnergyGuidance,config:&RelationExtractorConfig,
    local_energy:Tensor<3>,plan:&SlotPlan,targets:&dre_relations::RelationTargets,
    proposal_probabilities:Tensor<3>,rngs:&mut[R])->Result<Tensor<1>,String>{
    let [b,m,r]=local_energy.dims();
    if [b,m]!=[plan.batch(),plan.slots_per_row()] || r!=config.ontology.labels.len()
        || proposal_probabilities.dims()!=[b,m,r] {
        return Err("batched energy projection/proposal shape mismatch".into());
    }
    let documents=plan.rows().iter().map(|slots|usize::from(!slots.is_empty())
        +slots.windows(2).filter(|pair|pair[0].document!=pair[1].document).count()).sum::<usize>();
    if rngs.len()!=documents{return Err("one energy RNG is required per real document".into());}
    let eligibility=targets.eligibility();
    if eligibility.is_some_and(|mask|mask.relation.len()!=b*m){
        return Err("energy relation eligibility shape mismatch".into());
    }
    let mut gold=vec![0.0;b*m*r];
    let mut known=vec![false;b*m];
    for flat in 0..b*m {
        let labels=targets.labels(flat);
        for &label in labels {
            if label>=r{return Err("energy gold label outside ontology".into());}
            gold[flat*r+label]=1.0/labels.len() as f32;
        }
        known[flat]=targets.relation_weight(flat)>0.0
            &&eligibility.is_none_or(|mask|mask.relation[flat]);
    }
    // Singleton native targets with no posterior-filled real slots are categorical by construction.
    // Do not infer this from tensor values: label sets and unknown model context stay soft.
    let categorical=plan.rows().iter().enumerate().all(|(row,slots)|{
        slots.iter().enumerate().all(|(query,_)|{
            let flat=row*m+query;
            targets.labels(flat).len()==1&&(eligibility.is_none()||known[flat])
        })
    });
    let proposal=proposal_probabilities.to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    if eligibility.is_some(){splice_unknown_relation_context(&mut gold,&proposal,&known,r);}
    let (negative,eligible)=corrupt_plausible_graph_per_document(plan,&gold,&proposal,&known,r,rngs);
    debug_assert_eq!(eligible.len(),documents);
    let active:Vec<i32>=eligible.iter().enumerate().filter_map(|(index,&weight)|{
        if weight>0.0{
            debug_assert!(index<documents&&index<=i32::MAX as usize,"energy rank index outside document axis");
            Some(index as i32)
        }else{None}
    }).collect();
    let device=local_energy.device();
    if active.is_empty(){return Ok(Tensor::zeros([documents],&device));}
    let context=GuidanceContext::new(config,plan,&unknown_facts(plan),&device)?;
    let (good,bad)=if categorical{
        let gold_labels=(0..b*m).map(|flat|targets.labels(flat)[0] as i32).collect::<Vec<_>>();
        // The corruption law changes one categorical label; padding never contributes a term.
        let negative_labels=negative.chunks_exact(r).map(|values|{
            values.iter().position(|&value|value==1.0).unwrap_or(config.no_relation_label()) as i32
        }).collect::<Vec<_>>();
        let gold=Tensor::<2,Int>::from_data(TensorData::new(gold_labels,[b,m]),&device);
        let negative=Tensor::<2,Int>::from_data(TensorData::new(negative_labels,[b,m]),&device);
        (energy.forward_projected_categorical_with_factors(local_energy.clone(),gold,&context.topology,&context.soft_factors),
            energy.forward_projected_categorical_with_factors(local_energy,negative,&context.topology,&context.soft_factors))
    }else{
        let gold=Tensor::from_data(TensorData::new(gold,[b,m,r]),&device);
        let negative=Tensor::from_data(TensorData::new(negative,[b,m,r]),&device);
        (energy.forward_projected_with_factors(local_energy.clone(),gold,&context.topology,&context.soft_factors),
            energy.forward_projected_with_factors(local_energy,negative,&context.topology,&context.soft_factors))
    };
    debug_assert_eq!(good.dims(),[documents]);debug_assert_eq!(bad.dims(),[documents]);
    let count=active.len();
    let indices=Tensor::<1,Int>::from_data(TensorData::new(active,[count]),&device);
    let losses=softplus(good.select(0,indices.clone())-bad.select(0,indices.clone())
        +config.train.energy_rank_margin,1.0);
    Ok(Tensor::<1>::zeros([documents],&device).select_assign(0,indices,losses,IndexingUpdateOp::Assign))
}

#[derive(Debug)]
pub struct GuidedInference {
    pub state:SoftState,
    pub decision:GuidanceDecision,
    pub slot_steps:Vec<usize>,
    pub average_steps:f64,
}

/// Annotation-only synthetic regression episode. Deployment extraction uses the joint pointer
/// episode followed by the shared learned output decisions.
pub fn run_guided_episode(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,
    slots:&dre_relations::SlotTensors,pairs:&dre_relations::PairFeatures,cache:&dre_relations::DocumentCache,
    facts:&[Vec<Vec<EntityFacts>>],observe:impl FnMut(usize))->Result<GuidedInference,String>{
    let context=GuidanceContext::new_with_soft_energy(config,plan,facts,config.guidance.energy_step_guidance,&pairs.pairs.device())?;
    let transform=|state:&SoftState,output,active:&[usize]|context.transform(config,model,pairs.pairs.clone(),state,output,active);
    let result=model.denoiser.run_annotation_with_hooks(plan,pairs,cache,slots,&config.schedule(),None,transform,observe);
    let mut state=result.output.state;
    let decision=context.finish(config,model,pairs.pairs.clone(),&mut state,config.train.sampling_seed)?;
    Ok(GuidedInference{state,decision,slot_steps:result.slot_steps,average_steps:result.average_steps})
}

#[cfg(all(test,feature="cuda"))]
/// Match training's raw joint terminal output. Hard rule projection happens after learned
/// boundaries, output decisions, duplicate links and entity links have all resolved.
pub(crate) fn run_pointer_episode(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,
    slots:&dre_relations::SlotTensors,pairs:&dre_relations::PairFeatures,cache:&dre_relations::DocumentCache,
    context:&dre_relations::SourcePointerContext,initial:Option<&dre_relations::PointerState>,
    uniforms:&[Tensor<3>],observe:impl FnMut(usize))->dre_relations::ScheduledPointerOutput{
    model.denoiser.run_pointer_with_hooks(plan,pairs,cache,slots,context,initial,&config.schedule(),
        None,config.no_relation_label(),uniforms,|_,output,_|output,observe)
}

pub fn output_constraints(reports:&[DocumentConstraintReport])->Vec<dre_text::output::ConstraintOutput>{
    use dre_relations::factor_constraints::ComponentStatus;
    reports.iter().map(|d|dre_text::output::ConstraintOutput{
        namespace:d.report.namespace.clone(),fallback:d.report.fallback,
        components:d.report.components.iter().map(|c|dre_text::output::ConstraintComponentOutput{
            slots:c.slots.clone(),assignments:c.assignments,
            status:match c.status{ComponentStatus::Exact=>"exact",ComponentStatus::FallbackSizeLimit=>"fallback_size_limit",ComponentStatus::NoFeasibleAssignment=>"no_feasible_assignment"}.into(),
        }).collect(),
    }).collect()
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;


    #[test]
    fn output_live_templates_match_fresh_graph_values_gradients_and_masks_cpu(){
        use dre_relations::{Candidates,DocumentEntities,Entity,TokenSpan};
        use dre_relations::energy_guidance::EnergyGuidanceConfig;
        let device=Device::ndarray().autodiff();
        let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"0".repeat(64),16),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
        config.guidance.energy_enabled=true;
        config.guidance.constraint_specs=vec![OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[
            {"id":"types","hard":false,"source":"test","kind":"type_domain_range","label":"toy:a","domain":["Q5"],"range":[]},
            {"id":"reverse","hard":false,"source":"test","kind":"antisymmetric","label":"toy:a","exceptions":["excepted"]},
            {"id":"exclude","hard":false,"source":"test","kind":"mutual_exclusion","labels":["toy:a","toy:b"],"scope":"subject"},
            {"id":"functional","hard":false,"source":"test","kind":"cardinality","label":"toy:b","anchor":"object","maximum":1},
            {"id":"hard","hard":true,"source":"test","kind":"type_domain_range","label":"toy:b","domain":[],"range":["Q5"]}
        ]}"#).unwrap()];
        let entities=|n|DocumentEntities{entities:(0..n).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![4,3],vec![3],vec![]],7),
            &[vec![entities(4),entities(3)],vec![entities(3)],vec![]],&Candidates::AllOrderedPairs).unwrap().with_slot_padding(24);
        let (b,m,r)=(plan.batch(),plan.slots_per_row(),3);
        let mut pairs=vec![None;b*m];
        for (row,slots) in plan.rows().iter().enumerate(){for (query,slot) in slots.iter().enumerate(){
            pairs[row*m+query]=Some((slot.subject,slot.object));
        }}
        let mut facts=unknown_facts(&plan);
        for documents in &mut facts{for entities in documents{for (index,entity) in entities.iter_mut().enumerate(){
            entity.types=vec![if index%2==0{"Q5".into()}else{"Q1".into()}];entity.provenance=TypeProvenance::Provided;entity.types_complete=true;
            if index==1{entity.canonical_id=Some("excepted".into());}
            if index==2{entity.canonical_id=Some("shared".into());}
        }}}
        let full=output_head_graph(&config,&plan,&pairs,&facts,&device).unwrap();
        let model=EnergyGuidanceConfig::new(2,r).init(&device);
        for pass in 0..4{
            let live=pairs.iter().enumerate().map(|(flat,pair)|if pass==3||flat%4==pass{None}else{*pair}).collect::<Vec<_>>();
            let before=burn::backend::autodiff::profile::registration_counts();
            let reused=full.with_live_pairs(&config,&plan,&live,&device).unwrap();
            let fresh=output_head_graph(&config,&plan,&live,&facts,&device).unwrap();
            let after=burn::backend::autodiff::profile::registration_counts();
            if pass==0{eprintln!("live graph metadata registration calls/new steps: {}/{}",after.0-before.0,after.1-before.1);}
            assert_eq!(reused.allowed_positive,fresh.allowed_positive);
            assert_eq!(reused.topology.documents,fresh.topology.documents);
            assert_eq!(reused.topology.edge_count(),fresh.topology.edge_count());
            let terms=|graph:&OutputHeadGraph|graph.template.documents.iter().zip(graph.template.relative(&config).unwrap())
                .enumerate().flat_map(|(document,((flats,_,_),templates))|{
                let live=&live;
                templates.iter().flat_map(move|factors|factors.iter().filter_map(move|factor|{
                    let variable=|index:usize|flats[index/r]*r+index%r;
                    let left=variable(factor.left);let right=factor.right.map(variable);
                    (live[left/r].is_some()&&right.is_none_or(|right|live[right/r].is_some()))
                        .then_some((document,left,right,factor.feature))
                }))
            }).collect::<Vec<_>>();
            assert_eq!(terms(&reused),terms(&fresh),"live filtering must preserve factor order and duplicates");
            let run=|graph:&OutputHeadGraph|{
                let context=Tensor::<3>::from_data(TensorData::new((0..b*m*2).map(|i|(i%17) as f32/32.0).collect::<Vec<_>>(),[b,m,2]),&device).require_grad();
                let z=Tensor::<3>::from_data(TensorData::new((0..b*m*r).map(|i|((i%7)+1) as f32/16.0).collect::<Vec<_>>(),[b,m,r]),&device).require_grad();
                let (local,features)=model.output_features(context.clone(),z.clone(),&graph.topology,&graph.factors);
                let energy=model.forward_with_factors(context.clone(),z.clone(),&graph.topology,&graph.factors);
                let mut values=vec![local.to_data().try_to_vec_as::<f32>().unwrap(),features.to_data().try_to_vec_as::<f32>().unwrap(),
                    energy.to_data().try_to_vec_as::<f32>().unwrap()];
                let gradients=(local.square().sum()+features.square().sum()+energy.sum()).backward();
                values.extend([context.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
                    z.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()]);
                let rules=model.rule_weights.val().grad(&gradients).map(|gradient|gradient.to_data().try_to_vec_as::<f32>().unwrap());
                (values,rules)
            };
            assert_eq!(run(&reused),run(&fresh),"live graph values and gradients must remain bitwise identical");
        }
    }

    #[test]
    fn soft_template_eviction_uses_insertion_size_after_lazy_incident_growth_cpu() {
        use dre_relations::energy_guidance::SoftFactor;
        let device=Device::ndarray();
        let factors=SoftConstraintFactors::new(&[
            SoftFactor {document:0,left:1,right:Some(4),feature:1},
        ],1,6,&device);
        let mut cache=VecDeque::new();
        insert_soft_template(&mut cache,vec![0],&factors);
        let inserted=cache[0].bytes;
        let _=factors.incident_terms(Tensor::ones([1,2,3],&device),Tensor::ones([4],&device));
        assert!(1+factors.index_bytes()>inserted,"a shared clone must populate actual lazy incident indices");
        assert_eq!(cache[0].bytes,inserted,"cache accounting must keep the insertion snapshot");
        for key in 1..=16 {insert_soft_template(&mut cache,vec![key],&factors);}
        assert_eq!(cache.len(),16);
        assert_eq!(cache.front().unwrap().key,vec![1],"the grown oldest entry must be evicted");
        let expected=1+factors.index_bytes();
        assert!(cache.iter().all(|entry|entry.bytes==expected));
        assert_eq!(cache.iter().map(|entry|entry.bytes).sum::<usize>(),16*expected);
    }

    #[test]
    fn categorical_energy_training_equals_dense_values_gradients_and_rng_cpu(){
        use burn::module::Param;
        use crate::{TextConfig,OntologyConfig};
        use dre_relations::{Candidates,DocumentEntities,Entity,GoldRelation,RelationTargets,TokenSpan};
        use dre_relations::energy_guidance::EnergyGuidanceConfig;
        use dre_relations::training::TargetEligibility;
        fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32>{tensor.to_data().try_to_vec_as::<f32>().unwrap()}
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("unused.model".into(),"0".repeat(64),16),
            OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
        config.train.energy_rank_margin=0.0;
        config.guidance.constraint_specs=vec![OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[
            {"id":"reverse","hard":false,"source":"test","kind":"antisymmetric","label":"toy:a"},
            {"id":"exclude","hard":false,"source":"test","kind":"mutual_exclusion","labels":["toy:a","toy:b"],"scope":"subject"},
            {"id":"functional","hard":false,"source":"test","kind":"cardinality","label":"toy:a","anchor":"subject","maximum":1}
        ]}"#).unwrap()];
        let entities=|n|DocumentEntities{entities:(0..n).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],5),
            &[vec![entities(3),entities(2)],vec![entities(2)],vec![]],&Candidates::AllOrderedPairs).unwrap();
        let [b,m]=[plan.batch(),plan.slots_per_row()];
        let device=Device::ndarray().autodiff();
        let mut model=EnergyGuidanceConfig::new(2,3).init(&device);
        // Label-independent dyadic energies give an exact 0.5 rank derivative and live parameter
        // derivatives; no tolerance can hide a changed categorical gradient or corruption draw.
        model.local.weight=Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![0.125f32,0.125,0.125,-0.25,-0.25,-0.25],[2,3]),&device));
        model.local.bias=Some(Param::from_tensor(Tensor::full([3],0.125,&device)));
        model.interaction.weight=Param::from_tensor(Tensor::full([3,3],0.25,&device));
        model.rule_weights=Param::from_tensor(Tensor::zeros([4],&device));
        let x=(0..b*m*2).map(|i|((i%7) as f32-3.0)/16.0).collect::<Vec<_>>();
        let proposal=(0..b*m).flat_map(|_|[0.25f32,0.5,0.25]).collect::<Vec<_>>();
        let gold=plan.rows().iter().enumerate().flat_map(|(row,slots)|{
            slots.iter().enumerate().map(move |(query,slot)|GoldRelation{
                row,document:slot.document,subject:slot.subject,object:slot.object,label:1+query%2,evidence:None,
            })
        }).collect::<Vec<_>>();
        for explicit_eligibility in [false,true]{
            let targets=if explicit_eligibility{
                let mut eligibility=TargetEligibility::none(&plan);
                for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
                    eligibility.relation[row*m+query]=true;
                }}
                RelationTargets::new_with_eligibility(&plan,&gold,3,0,0.1,eligibility).unwrap()
            }else{RelationTargets::new(&plan,&gold,3,0,0.1).unwrap()};
            let run=|categorical:bool|{
                let context=Tensor::<3>::from_data(TensorData::new(x.clone(),[b,m,2]),&device).require_grad();
                let proposal_tensor=Tensor::<3>::from_data(TensorData::new(proposal.clone(),[b,m,3]),&device).require_grad();
                let mut streams=[13u64,17,19].into_iter().enumerate().map(|(i,seed)|{
                    let mut rng=StdRng::seed_from_u64(seed);
                    for _ in 0..i+3{let _=rng.random::<u64>();}rng
                }).collect::<Vec<_>>();
                let local=model.local.forward(context.clone());
                let losses=if categorical{
                    energy_training_losses(&model,&config,local,&plan,&targets,proposal_tensor.clone(),&mut streams).unwrap()
                }else{
                    let mut gold=vec![0.0;b*m*3];
                    let known=(0..b*m).map(|flat|targets.relation_weight(flat)>0.0).collect::<Vec<_>>();
                    for flat in 0..b*m{gold[flat*3+targets.labels(flat)[0]]=1.0;}
                    if targets.eligibility().is_some(){splice_unknown_relation_context(&mut gold,&proposal,&known,3);}
                    let (negative,eligible)=corrupt_plausible_graph_per_document(&plan,&gold,&proposal,&known,3,&mut streams);
                    assert!(eligible.iter().all(|&value|value==1.0));
                    let graph=GuidanceContext::new(&config,&plan,&unknown_facts(&plan),&device).unwrap();
                    let state=|values|Tensor::from_data(TensorData::new(values,[b,m,3]),&device);
                    let good=model.forward_projected_with_factors(local.clone(),state(gold),&graph.topology,&graph.soft_factors);
                    let bad=model.forward_projected_with_factors(local,state(negative),&graph.topology,&graph.soft_factors);
                    softplus(good-bad,1.0)
                };
                let mut observed=vec![host(losses.clone())];
                let gradients=losses.sum().backward();
                observed.push(host(context.grad(&gradients).unwrap()));
                observed.push(host(model.local.weight.val().grad(&gradients).unwrap()));
                observed.push(host(model.local.bias.as_ref().unwrap().val().grad(&gradients).unwrap()));
                let interaction=host(model.interaction.weight.val().grad(&gradients).unwrap());
                let rules=host(model.rule_weights.val().grad(&gradients).unwrap());
                assert!(interaction.iter().any(|&value|value!=0.0));
                assert!(rules.iter().any(|&value|value!=0.0));
                observed.extend([interaction,rules]);
                assert!(proposal_tensor.grad(&gradients).is_none());
                (observed,streams.iter_mut().map(|rng|rng.random::<u64>()).collect::<Vec<_>>())
            };
            assert_eq!(run(true),run(false),"categorical rank callsite, explicit_eligibility={explicit_eligibility}");
        }
    }
    #[test]
    fn unknown_energy_context_uses_posterior_without_changing_known_label_sets() {
        let mut gold=vec![0.0,0.5,0.5,1.0,0.0,0.0];
        splice_unknown_relation_context(&mut gold,&[0.8,0.1,0.1,0.2,0.3,0.5],&[true,false],3);
        assert_eq!(gold,vec![0.0,0.5,0.5,0.2,0.3,0.5]);
    }
    #[test]
    fn posterior_candidate_ties_keep_first_feasible_graph_cpu() {
        assert_eq!(posterior_candidates(&[vec![-3.0,-1.0],vec![-2.0,-1.0]]),vec![1,0]);
    }
    #[test]
    fn guidance_capture_is_decision_and_posterior_identical_cpu() {
        use crate::{TextConfig,OntologyConfig};
        use dre_relations::{Candidates,DocumentEntities,Entity,TokenSpan};
        let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
        config.guidance.constraint_specs=vec![OntologyConstraints::from_json(
            r#"{"version":1,"namespace":"toy","rules":[{"id":"antisymmetric","hard":true,"source":"test","kind":"antisymmetric","label":"toy:a"}]}"#).unwrap()];
        let device=Device::ndarray();
        let model=config.init(&device).unwrap();
        let document=DocumentEntities {entities:(0..2).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::one_document_per_row(&[2],2),
            &[vec![document]],&Candidates::AllOrderedPairs).unwrap();
        let slots=plan.tensors(&device);
        let facts=unknown_facts(&plan);
        for energy in [false,true] {
            config.guidance.energy_enabled=energy;
            let context=GuidanceContext::new(&config,&plan,&facts,&device).unwrap();
            let mut state=SoftState::initial(&plan,&slots,3,None,&device);
            state.relation=Tensor::from_data(TensorData::new(vec![0.1,0.8,0.1,0.2,0.7,0.1],[1,2,3]),&device);
            let pair_features=Tensor::zeros([1,2,config.energy.hidden],&device);
            let mut ordinary_state=state.clone();let mut observed_state=state.clone();
            let ordinary=context.finish(&config,&model,pair_features.clone(),&mut ordinary_state,17).unwrap();
            let (off,absent)=context.finish_observed(&config,&model,pair_features.clone(),&mut state,17,false).unwrap();
            let (on,present)=context.finish_observed(&config,&model,pair_features,&mut observed_state,17,true).unwrap();
            assert_eq!(ordinary.labels,off.labels);assert_eq!(ordinary.labels,on.labels);assert!(absent.is_none());
            assert_eq!(serde_json::to_value(&ordinary.constraints).unwrap(),serde_json::to_value(&on.constraints).unwrap());
            let bits=|state:&SoftState|state.relation.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(&ordinary_state),bits(&observed_state));assert_eq!(bits(&ordinary_state),bits(&state));
            let trace=present.unwrap();assert_eq!(trace.base_labels,vec![1,1]);
            assert_eq!(trace.candidate_labels.len(),if energy {config.guidance.energy_rerank_candidates}else{1});
            assert_eq!(trace.energy_features.local_logits.len(),6);
            assert!(trace.candidate_labels.iter().all(|labels|labels.iter().filter(|&&label|label==1).count()<=1));
        }
    }
}
