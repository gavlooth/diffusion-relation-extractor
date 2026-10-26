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
use std::sync::{Arc,LazyLock};
use parking_lot::Mutex;

/// One immutable ontology identity and combined hard solver per preparation scope. Pair-chain
/// graphs share this value; their changing live rows must still run context-dependent masks.
pub(crate) struct PreparedOntology {
    pub(crate) solver:ConstraintSolver,
    identity:Option<Arc<[u8]>>,
}
impl PreparedOntology {
    pub(crate) fn new(config:&RelationExtractorConfig)->Result<Self,String>{
        let solver=OntologyConstraints::compile_many(&config.guidance.constraint_specs,
            &config.ontology.labels,config.no_relation_label())?;
        let identity=if config.guidance.energy_enabled {
            Some(Arc::from(serde_json::to_vec(&(&config.guidance.constraint_specs,&config.ontology.labels,
                config.no_relation_label())).map_err(|error|error.to_string())?.into_boxed_slice()))
        }else{None};
        Ok(Self{solver,identity})
    }
}

struct SoftTemplateDocument {
    flats:Box<[usize]>,slots:Box<[ConstraintSlot]>,entities:Box<[EntityFacts]>,
}
struct SoftTemplateKey {
    ontology:Arc<[u8]>,documents:Box<[SoftTemplateDocument]>,shape:[usize;3],device:String,
}
impl SoftTemplateKey {
    fn matches<T:AsRef<[EntityFacts]>>(&self,ontology:&Arc<[u8]>,
        documents:&[(Vec<usize>,Vec<ConstraintSlot>,T)],shape:[usize;3],device:&str)->bool{
        self.shape==shape&&self.device==device
            &&(Arc::ptr_eq(&self.ontology,ontology)||self.ontology==*ontology)
            &&self.documents.len()==documents.len()
            &&self.documents.iter().zip(documents).all(|(cached,(flats,slots,entities))|
                cached.flats.as_ref()==flats.as_slice()&&cached.slots.as_ref()==slots.as_slice()
                    &&cached.entities.as_ref()==entities.as_ref())
    }
    fn new<T:AsRef<[EntityFacts]>>(ontology:Arc<[u8]>,
        documents:&[(Vec<usize>,Vec<ConstraintSlot>,T)],shape:[usize;3],device:String)->Self{
        let documents=documents.iter().map(|(flats,slots,entities)|SoftTemplateDocument{
            flats:flats.clone().into_boxed_slice(),slots:slots.clone().into_boxed_slice(),
            entities:entities.as_ref().to_vec().into_boxed_slice(),
        }).collect::<Vec<_>>().into_boxed_slice();
        Self{ontology,documents,shape,device}
    }
    fn bytes(&self)->usize{
        // Count all resident key payloads, conservatively charging a shared ontology in full
        // for every entry. Boxed axes have exact lengths; strings/type vectors retain capacity.
        std::mem::size_of::<Self>()+2*std::mem::size_of::<usize>()+self.ontology.len()+self.device.capacity()
            +self.documents.len()*std::mem::size_of::<SoftTemplateDocument>()
            +self.documents.iter().map(|document|{
                document.flats.len()*std::mem::size_of::<usize>()
                    +document.slots.len()*std::mem::size_of::<ConstraintSlot>()
                    +document.entities.len()*std::mem::size_of::<EntityFacts>()
                    +document.entities.iter().map(|entity|entity.id.capacity()
                        +entity.canonical_id.as_ref().map_or(0,String::capacity)
                        +entity.types.capacity()*std::mem::size_of::<String>()
                        +entity.types.iter().map(String::capacity).sum::<usize>()).sum::<usize>()
            }).sum::<usize>()
    }
}
struct SoftTemplate {
    key:SoftTemplateKey,factors:SoftConstraintFactors,bytes:usize,
}
static SOFT_TEMPLATES: LazyLock<Mutex<VecDeque<SoftTemplate>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));
const SOFT_TEMPLATE_BYTES: usize = 256 * 1024 * 1024;

fn insert_soft_template(cache:&mut VecDeque<SoftTemplate>,key:SoftTemplateKey,factors:&SoftConstraintFactors,byte_limit:usize) {
    // Reserve every possible later lazy incident payload up front. The fixed charge remains
    // valid as shared clones warm/reclassify the CSR, and is also the exact eviction subtraction.
    let Some(bytes)=key.bytes().checked_add(factors.max_index_bytes())else{return;};
    if bytes>byte_limit {return;}
    let mut used:usize=cache.iter().map(|entry|entry.bytes).sum();
    while used>byte_limit-bytes||cache.len()>=16 {
        if let Some(entry)=cache.pop_front() {used-=entry.bytes;}else{break;}
    }
    cache.push_back(SoftTemplate {key,factors:factors.clone(),bytes});
}

fn soft_templates<T:AsRef<[EntityFacts]>>(config: &RelationExtractorConfig,ontology:&PreparedOntology,
    documents: &[(Vec<usize>,Vec<ConstraintSlot>,T)], shape: [usize;3],
    device: &Device) -> Result<SoftConstraintFactors,String> {
    if !config.guidance.energy_enabled {
        return Ok(SoftConstraintFactors::new(&[],documents.len(),shape.iter().product(),device));
    }
    let identity=ontology.identity.as_ref().expect("enabled prepared ontology identity");
    let device_key=format!("{device:?}");
    {
        let mut cache = SOFT_TEMPLATES.lock();
        if let Some(index) = cache.iter().position(|entry| entry.key.matches(identity,documents,shape,&device_key)) {
            let entry = cache.remove(index).expect("soft template cache position");
            let result = entry.factors.clone();
            cache.push_back(entry);
            return Ok(result);
        }
    }
    let mut terms = Vec::new();
    for (d,(flats,slots,entities)) in documents.iter().enumerate() {
        for spec in &config.guidance.constraint_specs {
            terms.extend(spec.soft_factors(slots,entities.as_ref(),&config.ontology.labels,config.no_relation_label(),flats,d)?);
        }
    }
    let result = SoftConstraintFactors::new(&terms,documents.len(),shape.iter().product(),device);
    let key=SoftTemplateKey::new(identity.clone(),documents,shape,device_key);
    insert_soft_template(&mut SOFT_TEMPLATES.lock(),key,&result,SOFT_TEMPLATE_BYTES);
    Ok(result)
}

pub(crate) struct OutputHeadGraph {
    pub topology:EnergyTopology,
    pub factors:SoftConstraintFactors,
    pub allowed_positive:Vec<Vec<bool>>,
}

/// Pre-link graph metadata for the shared training/inference output-head features. Proposed
/// endpoint instances are not merged here; supplied entity clusters remain observed inputs.
pub(crate) fn output_head_graph(config:&RelationExtractorConfig,ontology:&PreparedOntology,plan:&SlotPlan,
    pairs:&[Option<(usize,usize)>],facts:&[Vec<Vec<EntityFacts>>],device:&Device)->Result<OutputHeadGraph,String>{
    let topology=EnergyTopology::from_resolved_pairs(plan,pairs,device);
    let r=config.ontology.labels.len();
    let mut allowed_positive=vec![vec![false;r];plan.batch()*plan.slots_per_row()];
    let documents=constraint_documents(plan,Some(pairs),facts)?;
    for (flats,slots,entities) in &documents{
        let masks=ontology.solver.allowed_positive_labels(slots,entities)?;
        for (&flat,mask) in flats.iter().zip(masks){allowed_positive[flat]=mask;}
    }
    let factors=soft_templates(config,ontology,&documents,[plan.batch(),plan.slots_per_row(),r],device)?;
    Ok(OutputHeadGraph{topology,factors,allowed_positive})
}

/// Borrow immutable facts while preparing a graph. SlotPlan keeps each document contiguous,
/// so this visits each real slot once instead of scanning the full row for every document.
fn constraint_documents<'a>(plan:&SlotPlan,pairs:Option<&[Option<(usize,usize)>]>,facts:&'a [Vec<Vec<EntityFacts>>])
    ->Result<Vec<(Vec<usize>,Vec<ConstraintSlot>,&'a [EntityFacts])>,String>{
    let mut documents=Vec::new();
    let missing_document=if pairs.is_some(){"missing output-head facts"}else{"missing guidance document facts"};
    let missing_entity=if pairs.is_some(){"output-head pair has missing entity facts"}else{"missing guidance entity facts"};
    for (row,queries) in plan.rows().iter().enumerate(){
        let mut query=0;
        while query<queries.len(){
            let document=queries[query].document;
            let entities=facts.get(row).and_then(|docs|docs.get(document)).ok_or(missing_document)?.as_slice();
            let mut flats=Vec::new();let mut slots=Vec::new();
            while query<queries.len()&&queries[query].document==document{
                let slot=&queries[query];let flat=row*plan.slots_per_row()+query;
                if let Some((subject,object))=pairs.map_or(Some((slot.subject,slot.object)),|pairs|pairs[flat]){
                    if subject>=entities.len()||object>=entities.len(){return Err(missing_entity.into());}
                    flats.push(flat);slots.push(ConstraintSlot{subject,object});
                }
                query+=1;
            }
            documents.push((flats,slots,entities));
        }
    }
    Ok(documents)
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
        let ontology=PreparedOntology::new(config)?;
        let documents=constraint_documents(plan,None,facts)?;let mut mask:Option<Vec<f32>>=None;
        for (flats,slots,entities) in &documents {
            for (&flat,allowed) in flats.iter().zip(ontology.solver.allowed_labels(slots,entities)){
                for (label,allowed) in allowed.into_iter().enumerate(){
                    if !allowed{mask.get_or_insert_with(||vec![0.0;shape.iter().product()])[flat*r+label]=f32::NEG_INFINITY;}
                }
            }
        }
        let soft_factors=if soft_energy {soft_templates(config,&ontology,&documents,shape,device)?}
            else {SoftConstraintFactors::new(&[],documents.len(),shape.iter().product(),device)};
        let documents=documents.into_iter().map(|(flats,slots,entities)|(flats,slots,entities.to_vec())).collect();
        Ok(Self{topology,soft_factors,solver:ontology.solver,documents,mask:mask.map(|values|Tensor::from_data(TensorData::new(values,shape),device)),shape})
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
    plan.rows().iter().enumerate().map(|(row,slots)|{
        let mut counts=vec![0;plan.documents_in_row(row)];
        for slot in slots {counts[slot.document]=counts[slot.document].max(slot.subject.max(slot.object)+1);}
        counts.into_iter().map(|count|(0..count).map(|i|EntityFacts{id:format!("e{i}"),
            canonical_id:None,types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false}).collect()).collect()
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

/// Ranking consumes only topology and soft factors, never GuidanceContext's posterior mask or
/// terminal solver. Keep compilation and fact/index validation, but do not allocate/evaluate
/// an unused hard mask or clone the unknown entity metadata into a terminal context.
fn energy_training_graph(config:&RelationExtractorConfig,plan:&SlotPlan,device:&Device)
    ->Result<(EnergyTopology,SoftConstraintFactors),String>{
    let topology=EnergyTopology::from_plan(plan,device);
    let ontology=PreparedOntology::new(config)?;
    let facts=unknown_facts(plan);
    let documents=constraint_documents(plan,None,&facts)?;
    let factors=soft_templates(config,&ontology,&documents,
        [plan.batch(),plan.slots_per_row(),config.ontology.labels.len()],device)?;
    Ok((topology,factors))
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
    local_energy:Tensor<3>,plan:&SlotPlan,domains:&dre_relations::joint_circuit::RelationDomains,targets:&dre_relations::RelationTargets,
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
    // Submit existing GPU work before dense host target preparation; this never waits for it.
    let device=local_energy.device();
    dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing energy preparation: {error:?}"))?;
    let mut gold=vec![0.0;b*m*r];
    let mut known=vec![false;b*m];
    for flat in 0..b*m {
        let labels=targets.labels(flat);
        for &label in labels {
            if label>=r || (flat % m < plan.rows()[flat / m].len() && !domains.contains(flat / m, flat % m, label)) {
                return Err("energy gold label outside requested output schema".into());
            }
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
    let mut proposal=proposal_probabilities.to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    for (row, slots) in plan.rows().iter().enumerate() {
        for query in 0..slots.len() {
            let base=(row*m+query)*r;
            let mut removed=false;
            for label in 0..r {
                if !domains.contains(row,query,label) {
                    removed|=proposal[base+label]!=0.0;
                    proposal[base+label]=0.0;
                }
            }
            if removed {
                let total: f32=proposal[base..base+r].iter().sum();
                if total>0.0 { for probability in &mut proposal[base..base+r] { *probability/=total; } }
            }
        }
    }
    if eligibility.is_some(){splice_unknown_relation_context(&mut gold,&proposal,&known,r);}
    let (negative,eligible)=corrupt_plausible_graph_per_document(plan,domains,&gold,&proposal,&known,r,rngs);
    debug_assert_eq!(eligible.len(),documents);
    let active:Vec<i32>=eligible.iter().enumerate().filter_map(|(index,&weight)|{
        if weight>0.0{
            debug_assert!(index<documents&&index<=i32::MAX as usize,"energy rank index outside document axis");
            Some(index as i32)
        }else{None}
    }).collect();
    if active.is_empty(){return Ok(Tensor::zeros([documents],&device));}
    let (topology,factors)=energy_training_graph(config,plan,&device)?;
    let (good,bad)=if categorical{
        let gold_labels=(0..b*m).map(|flat|targets.labels(flat)[0] as i32).collect::<Vec<_>>();
        // The corruption law changes one categorical label; padding never contributes a term.
        let negative_labels=negative.chunks_exact(r).map(|values|{
            values.iter().position(|&value|value==1.0).unwrap_or(config.no_relation_label()) as i32
        }).collect::<Vec<_>>();
        let gold=Tensor::<2,Int>::from_data(TensorData::new(gold_labels,[b,m]),&device);
        let negative=Tensor::<2,Int>::from_data(TensorData::new(negative_labels,[b,m]),&device);
        (energy.forward_projected_categorical_with_factors(local_energy.clone(),gold,&topology,&factors),
            energy.forward_projected_categorical_with_factors(local_energy,negative,&topology,&factors))
    }else{
        let gold=Tensor::from_data(TensorData::new(gold,[b,m,r]),&device);
        let negative=Tensor::from_data(TensorData::new(negative,[b,m,r]),&device);
        (energy.forward_projected_with_factors(local_energy.clone(),gold,&topology,&factors),
            energy.forward_projected_with_factors(local_energy,negative,&topology,&factors))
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
    context:&dre_relations::SourcePointerContext,domains:&dre_relations::joint_circuit::RelationDomains,
    initial:Option<&dre_relations::PointerState>,uniforms:&[Tensor<3>],action_uniforms:&[Tensor<3>],
    observe:impl FnMut(usize))->dre_relations::ScheduledPointerOutput{
    model.denoiser.run_pointer_with_hooks(plan,pairs,cache,slots,context,domains,initial,&config.schedule(),
        None,config.no_relation_label(),uniforms,action_uniforms,|_,output,_|output,observe)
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
    fn soft_template_budget_reserves_lazy_incident_growth_and_eviction_cpu() {
        use dre_relations::energy_guidance::SoftFactor;
        let device=Device::ndarray();
        let factors=SoftConstraintFactors::new(&[
            SoftFactor {document:0,left:1,right:Some(4),feature:1},
            SoftFactor {document:0,left:2,right:None,feature:0},
            SoftFactor {document:0,left:3,right:Some(3),feature:2},
        ],1,6,&device);
        let key=|tag:u8|SoftTemplateKey::new(Arc::from(vec![tag].into_boxed_slice()),&[
            (vec![0,1],vec![ConstraintSlot{subject:0,object:1}],vec![
                EntityFacts{id:"entity".into(),canonical_id:Some("Q1".into()),types:vec!["Type".into()],
                    provenance:TypeProvenance::Provided,types_complete:true},
            ]),
        ],[1,2,3],"ndarray".into());
        let reserved=key(0).bytes()+factors.max_index_bytes();
        let byte_limit=2*reserved;
        let mut cache=VecDeque::new();
        for tag in 0..2 {insert_soft_template(&mut cache,key(tag),&factors,byte_limit);}
        let initial=factors.index_bytes();
        let shared=cache.front().unwrap().factors.clone();
        for classes in [3,1,6,3]{
            let shape=[1,6/classes,classes];
            let actual=shared.incident_terms(Tensor::ones(shape,&device),Tensor::ones([4],&device))
                .to_data().try_to_vec_as::<f32>().unwrap();
            let mut expected=vec![0.0;shape[1]*4];
            expected[1/classes*4+1]=1.0;
            if 4/classes!=1/classes {expected[4/classes*4+1]=1.0;}
            expected[2/classes*4]=1.0;
            expected[3/classes*4+2]=1.0;
            assert_eq!(actual,expected,"the real incident consumer must retain every endpoint");
            assert!(factors.index_bytes()>initial,"shared cache entries must actually acquire lazy indices");
            let current=cache.iter().map(|entry|entry.key.bytes()+entry.factors.index_bytes()).sum::<usize>();
            let charged=cache.iter().map(|entry|entry.bytes).sum::<usize>();
            assert!(current<=charged&&charged<=byte_limit,"future incident growth must fit the original byte reservation");
            assert!(cache.iter().all(|entry|entry.bytes==reserved),"warm/reclassified entries keep their fixed charge");
        }
        insert_soft_template(&mut cache,key(2),&factors,byte_limit);
        assert_eq!(cache.len(),2,"the byte limit, not the entry-count limit, must evict the oldest template");
        assert_eq!(cache.front().unwrap().key.ontology.as_ref(),&[1]);
        assert_eq!(cache.iter().map(|entry|entry.bytes).sum::<usize>(),byte_limit);
        let mut entry_limited=VecDeque::new();
        for tag in 0..=16 {insert_soft_template(&mut entry_limited,key(tag),&factors,SOFT_TEMPLATE_BYTES);}
        assert_eq!(entry_limited.len(),16);
        assert_eq!(entry_limited.front().unwrap().key.ontology.as_ref(),&[1]);
        assert!(entry_limited.iter().all(|entry|entry.bytes==reserved));
        let empty=SoftConstraintFactors::new(&[],1,6,&device);
        let zeros=empty.incident_terms(Tensor::ones([1,2,3],&device),Tensor::ones([4],&device))
            .to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(zeros,vec![0.0;8]);
        assert_eq!(empty.index_bytes(),0);
        assert_eq!(empty.max_index_bytes(),0,"empty consumers never allocate lazy incident indices");
    }

    #[test]
    fn prepared_soft_templates_match_fresh_energy_values_and_gradients_after_metadata_changes_cpu(){
        use burn::module::Param;
        use crate::{TextConfig,OntologyConfig};
        use dre_relations::{Candidates,DocumentEntities,Entity,TokenSpan};
        use dre_relations::energy_guidance::EnergyGuidanceConfig;
        fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32>{tensor.to_data().try_to_vec_as::<f32>().unwrap()}
        let device=Device::ndarray().autodiff();
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("unused.model".into(),"0".repeat(64),16),
            OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
        config.guidance.energy_enabled=true;
        config.guidance.constraint_specs=vec![OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[
            {"id":"hard_type","hard":true,"source":"test","kind":"type_domain_range","label":"toy:a","domain":["TypeA"],"range":["TypeA"]},
            {"id":"soft_type","hard":false,"source":"test","kind":"type_domain_range","label":"toy:b","domain":["TypeA"],"range":["TypeA"]},
            {"id":"reverse","hard":false,"source":"test","kind":"antisymmetric","label":"toy:a"},
            {"id":"exclude","hard":false,"source":"test","kind":"mutual_exclusion","labels":["toy:a","toy:b"],"scope":"subject"},
            {"id":"functional","hard":false,"source":"test","kind":"cardinality","label":"toy:a","anchor":"subject","maximum":1}
        ]}"#).unwrap()];
        let entities=DocumentEntities{entities:(0..3).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![3,3],vec![]],6),
            &[vec![entities.clone(),entities],vec![]],&Candidates::AllOrderedPairs).unwrap();
        let facts=unknown_facts(&plan);
        let pairs=plan.rows().iter().flat_map(|row|row.iter().map(|slot|Some((slot.subject,slot.object)))
            .chain(std::iter::repeat_n(None,plan.slots_per_row()-row.len()))).collect::<Vec<_>>();
        let mut model=EnergyGuidanceConfig::new(2,3).init(&device);
        model.interaction.weight=Param::from_tensor(Tensor::full([3,3],0.125,&device));
        model.rule_weights=Param::from_tensor(Tensor::from_data([0.125f32,-0.25,0.375,0.5],&device));
        let verify=|config:&RelationExtractorConfig,ontology:&PreparedOntology,plan:&SlotPlan,
            pairs:&[Option<(usize,usize)>],facts:&[Vec<Vec<EntityFacts>>]|{
            let actual=output_head_graph(config,ontology,plan,pairs,facts,&device).unwrap();
            let reference_topology=EnergyTopology::from_resolved_pairs(plan,pairs,&device);
            let solver=OntologyConstraints::compile_many(&config.guidance.constraint_specs,&config.ontology.labels,config.no_relation_label()).unwrap();
            let mut terms=Vec::new();let mut allowed=vec![vec![false;3];plan.batch()*plan.slots_per_row()];
            for (d,&(row,document)) in reference_topology.documents.iter().enumerate(){
                let (flats,slots):(Vec<_>,Vec<_>)=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|{
                    let flat=row*plan.slots_per_row()+query;
                    (slot.document==document).then_some(pairs[flat]).flatten()
                        .map(|(subject,object)|(flat,ConstraintSlot{subject,object}))
                }).unzip();
                for (&flat,mask) in flats.iter().zip(solver.allowed_positive_labels(&slots,&facts[row][document]).unwrap()){allowed[flat]=mask;}
                if config.guidance.energy_enabled{
                    for spec in &config.guidance.constraint_specs{
                        terms.extend(spec.soft_factors(&slots,&facts[row][document],&config.ontology.labels,
                            config.no_relation_label(),&flats,d).unwrap());
                    }
                }
            }
            assert_eq!(actual.allowed_positive,allowed,"context-dependent hard masks changed");
            let shape=[plan.batch(),plan.slots_per_row(),3];let variables=shape.iter().product();
            let reference=SoftConstraintFactors::new(&terms,reference_topology.documents.len(),variables,&device);
            let evaluate=|topology:&EnergyTopology,factors:&SoftConstraintFactors|{
                let local=Tensor::<3>::from_data(TensorData::new((0..variables).map(|i|(i%11) as f32/32.0)
                    .collect::<Vec<_>>(),shape),&device).require_grad();
                let z=Tensor::<3>::from_data(TensorData::new((0..variables).map(|i|[0.125f32,0.25,0.625][i%3])
                    .collect::<Vec<_>>(),shape),&device).require_grad();
                let energy=model.forward_projected_with_factors(local.clone(),z.clone(),topology,factors);
                let values=host(energy.clone());let gradients=energy.sum().backward();
                (values,host(local.grad(&gradients).unwrap()),host(z.grad(&gradients).unwrap()),
                    model.interaction.weight.val().grad(&gradients).map(host),
                    model.rule_weights.val().grad(&gradients).map(host))
            };
            assert_eq!(evaluate(&actual.topology,&actual.factors),evaluate(&reference_topology,&reference),
                "a cached graph must equal freshly assembled factors and parameter/input adjoints");
        };
        let ontology=PreparedOntology::new(&config).unwrap();
        verify(&config,&ontology,&plan,&pairs,&facts);
        for change in 0..8{
            let mut changed_facts=facts.clone();let mut changed_pairs=pairs.clone();
            let entity=&mut changed_facts[0][0][0];
            match change{
                0=>{entity.canonical_id=Some("same".into());changed_facts[0][0][1].canonical_id=Some("same".into());},
                1=>entity.id="e1".into(),
                2..=4=>{entity.types=vec!["Other".into()];entity.types_complete=change!=4;
                    entity.provenance=if change==3{TypeProvenance::Predicted}else{TypeProvenance::Provided};},
                5=>changed_pairs[0]=None,
                6=>changed_pairs[0]=Some((0,2)),
                7=>changed_facts[0][0][1].canonical_id=Some("exception".into()),
                _=>unreachable!(),
            }
            verify(&config,&ontology,&plan,&changed_pairs,&changed_facts);
            verify(&config,&ontology,&plan,&pairs,&facts);
        }
        for change in 0..4{
            let mut changed=config.clone();
            match change{
                0=>changed.guidance.constraint_specs[0].rules[2].exceptions=vec!["e0".into()],
                1=>changed.guidance.constraint_specs[0].rules[2].rule=
                    dre_relations::factor_constraints::Rule::Antisymmetric{label:"toy:b".into()},
                2=>{changed.ontology.labels.swap(0,2);changed.train.denoiser.no_relation_label=2;},
                3=>changed.guidance.energy_enabled=false,
                _=>unreachable!(),
            }
            let prepared=PreparedOntology::new(&changed).unwrap();
            verify(&changed,&prepared,&plan,&pairs,&facts);
            verify(&config,&ontology,&plan,&pairs,&facts);
        }
        let padded=plan.clone().with_slot_padding(plan.slots_per_row()+2);
        let padded_pairs=plan.rows().iter().enumerate().flat_map(|(row,slots)|{
            pairs[row*plan.slots_per_row()..row*plan.slots_per_row()+slots.len()].iter().copied()
                .chain(std::iter::repeat_n(None,padded.slots_per_row()-slots.len()))
        }).collect::<Vec<_>>();
        verify(&config,&ontology,&padded,&padded_pairs,&facts);
        verify(&config,&ontology,&plan,&pairs,&facts);
    }

    #[test]
    fn ranking_graph_keeps_guidance_configuration_and_fact_validation_cpu(){
        use crate::{TextConfig,OntologyConfig};
        use dre_relations::{Candidates,DocumentEntities,Entity,GoldRelation,RelationTargets,TokenSpan};
        use dre_relations::energy_guidance::EnergyGuidanceConfig;
        let device=Device::ndarray();
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("unused.model".into(),"0".repeat(64),16),
            OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
        let entities=DocumentEntities{entities:(0..2).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![2]],2),&[vec![entities]],&Candidates::AllOrderedPairs).unwrap();
        let targets=RelationTargets::new(&plan,&[GoldRelation{row:0,document:0,subject:0,object:1,label:1,evidence:None}],3,0,0.1).unwrap();
        let model=EnergyGuidanceConfig::new(2,3).init(&device);
        let facts=unknown_facts(&plan);
        config.guidance.constraint_specs=vec![OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[
            {"id":"invalid","hard":true,"source":"test","kind":"antisymmetric","label":"foreign:a"}
        ]}"#).unwrap()];
        let expected=GuidanceContext::new(&config,&plan,&facts,&device).unwrap_err();
        let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
        let error=energy_training_losses(&model,&config,Tensor::zeros([1,2,3],&device),&plan,&domains,&targets,
            Tensor::full([1,2,3],1.0/3.0,&device),&mut [StdRng::seed_from_u64(17)]).unwrap_err();
        assert_eq!(error,expected,"ranking must keep hard-declaration validation even without an unused mask");
        config.guidance.constraint_specs.clear();
        assert_eq!(GuidanceContext::new(&config,&plan,&[],&device).unwrap_err(),"missing guidance document facts");
        let mut missing=facts;missing[0][0].pop();
        assert_eq!(GuidanceContext::new(&config,&plan,&missing,&device).unwrap_err(),"missing guidance entity facts");
        let ontology=PreparedOntology::new(&config).unwrap();
        let pairs=[Some((0,1)),Some((1,0))];
        assert_eq!(output_head_graph(&config,&ontology,&plan,&pairs,&[],&device).err().unwrap(),"missing output-head facts");
        assert_eq!(output_head_graph(&config,&ontology,&plan,&pairs,&missing,&device).err().unwrap(),
            "output-head pair has missing entity facts");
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
                    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
                    energy_training_losses(&model,&config,local,&plan,&domains,&targets,proposal_tensor.clone(),&mut streams).unwrap()
                }else{
                    let mut gold=vec![0.0;b*m*3];
                    let known=(0..b*m).map(|flat|targets.relation_weight(flat)>0.0).collect::<Vec<_>>();
                    for flat in 0..b*m{gold[flat*3+targets.labels(flat)[0]]=1.0;}
                    if targets.eligibility().is_some(){splice_unknown_relation_context(&mut gold,&proposal,&known,3);}
                    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
                    let (negative,eligible)=corrupt_plausible_graph_per_document(&plan,&domains,&gold,&proposal,&known,3,&mut streams);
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
