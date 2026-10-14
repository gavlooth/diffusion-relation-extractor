//! Shared training/inference guidance context. Source bytes and token IDs are not inputs.
use burn::prelude::*;
use burn::tensor::activation::softmax;
use dre_relations::{SlotPlan, SoftState, StepOutput};
use dre_relations::energy_guidance::{EnergyTopology, SoftConstraintFactors, energy_rank_loss, corrupt_plausible_graph};
use dre_relations::factor_constraints::{ConstraintReport, ConstraintSlot, ConstraintSolver, EntityFacts, OntologyConstraints, SolverLimits, TypeProvenance};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use crate::{config::RelationExtractorConfig, model::RelationExtractor};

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
#[derive(Debug)]
pub struct GuidanceContext {
    pub topology: EnergyTopology,
    pub soft_factors: SoftConstraintFactors,
    solver: Option<ConstraintSolver>,
    documents: Vec<(Vec<usize>,Vec<ConstraintSlot>,Vec<EntityFacts>)>,
    mask: Option<Tensor<3>>,
    shape: [usize;3],
}
impl GuidanceContext {
    /// `facts[row][document][entity]`. If unavailable, use `unknown_facts`: no type exclusion.
    pub fn new(config: &RelationExtractorConfig, plan: &SlotPlan, facts: &[Vec<Vec<EntityFacts>>], device: &Device) -> Result<Self,String> {
        Self::new_resolved(config,plan,facts,None,device)
    }
    fn new_resolved(config: &RelationExtractorConfig, plan: &SlotPlan, facts: &[Vec<Vec<EntityFacts>>],
        resolved:Option<&[Option<(usize,usize)>]>,device:&Device)->Result<Self,String>{
        let topology=resolved.map_or_else(||EnergyTopology::from_plan(plan,device),|pairs|EnergyTopology::from_resolved_pairs(plan,pairs,device));
        let r=config.ontology.labels.len(); let shape=[plan.batch(),plan.slots_per_row(),r];
        let solver=config.guidance.constraints_enabled.then(||OntologyConstraints::compile_many(&config.guidance.constraint_specs,&config.ontology.labels,config.no_relation_label())).transpose()?;
        let mut documents=Vec::new(); let mut mask:Option<Vec<f32>>=None; let mut terms=Vec::new();
        for (d,&(row,document)) in topology.documents.iter().enumerate() {
            let entities=facts.get(row).and_then(|docs|docs.get(document)).ok_or("missing guidance document facts")?.clone();
            let mut flats=Vec::new();let mut slots=Vec::new();
            for (k,slot) in plan.rows()[row].iter().enumerate().filter(|(_,s)|s.document==document) {
                let flat=row*shape[1]+k;
                let pair=resolved.map_or(Some((slot.subject,slot.object)),|pairs|pairs[flat]);
                let (subject,object)=pair.unwrap_or((0,0));
                if subject>=entities.len() || object>=entities.len(){return Err("missing guidance entity facts".into());}
                if pair.is_none(){for label in 0..r{if label!=config.no_relation_label(){mask.get_or_insert_with(||vec![0.0;shape.iter().product()])[flat*r+label]=f32::NEG_INFINITY;}}}
                flats.push(flat);slots.push(ConstraintSlot{subject,object});
            }
            if let Some(solver)=&solver {
                for (&flat,allowed) in flats.iter().zip(solver.allowed_labels(&slots,&entities)) {
                    for (label,allowed) in allowed.into_iter().enumerate(){if !allowed{mask.get_or_insert_with(||vec![0.0;shape.iter().product()])[flat*r+label]=f32::NEG_INFINITY;}}
                }
            }
            if config.guidance.energy_enabled {
                for spec in &config.guidance.constraint_specs {
                    terms.extend(spec.soft_factors(&slots,&entities,&config.ontology.labels,config.no_relation_label(),&flats,d)?);
                }
            }
            documents.push((flats,slots,entities));
        }
        let soft_factors=SoftConstraintFactors::new(&terms,topology.documents.len(),shape.iter().product(),device);
        Ok(Self{topology,soft_factors,solver,documents,mask:mask.map(|values|Tensor::from_data(TensorData::new(values,shape),device)),shape})
    }
    /// Full-state derivative includes stopped neighbors; only selected active output logits are
    /// changed. The normal update performs softmax once, at its configured temperature.
    pub fn transform(&self, config:&RelationExtractorConfig, model:&RelationExtractor, context:Tensor<3>, state:&SoftState, mut output:StepOutput, active:&[usize]) -> StepOutput {
        let energy=config.guidance.energy_enabled&&config.guidance.energy_step_guidance;
        if !energy&&self.mask.is_none(){return output;}
        let device=output.relation.device(); let n=active.len();
        let indices=Tensor::<1,Int>::from_data(TensorData::new(active.iter().map(|&i|i as i32).collect::<Vec<_>>(),[n]),&device);
        let output_shape=output.relation.dims();
        let select=|x:Tensor<3>|x.reshape([self.shape[0]*self.shape[1],self.shape[2]]).select(0,indices.clone()).reshape(output_shape);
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
        state.relation=self.mask_posterior(state.relation.clone());
        let probabilities=state.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())?;
        let count=if config.guidance.energy_enabled{config.guidance.energy_rerank_candidates}else{1};
        if config.guidance.energy_enabled && !(2..=8).contains(&count){return Err("energy rerank candidates must be 2–8".into());}
        let mut rng=StdRng::seed_from_u64(seed);let mut candidates=Vec::new();let mut decisions=Vec::new();
        let labels=self.shape[2];let device=state.relation.device();
        for candidate in 0..count {
            let mut selected=vec![config.no_relation_label();self.shape[0]*self.shape[1]];let mut reports=Vec::new();
            for (d,(flats,slots,entities)) in self.documents.iter().enumerate() {
                let scores:Vec<Vec<f64>>=flats.iter().map(|&flat| (0..labels).map(|r|{
                    let base=f64::from(probabilities[flat*labels+r]);
                    if base==0.0{return f64::NEG_INFINITY;}
                    let noise=if candidate==0{0.0}else{-(-rng.random::<f64>().clamp(1e-12,1.0-1e-12).ln()).ln()};
                    base.ln()+noise
                }).collect()).collect();
                let assigned=if let Some(solver)=&self.solver {
                    let solution=solver.solve(slots,entities,&scores,SolverLimits{max_component_slots:config.guidance.max_component_slots,max_assignments:config.guidance.max_assignments})?;
                    let (row,document)=self.topology.documents[d];reports.push(DocumentConstraintReport{row,document,report:solution.report});solution.labels
                }else{scores.iter().map(|s|s.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0).collect()};
                for (&flat,r) in flats.iter().zip(assigned){selected[flat]=r;}
            }
            if count>1{
                let mut graph=vec![0.0;probabilities.len()];for (flat,&r) in selected.iter().enumerate(){graph[flat*labels+r]=1.0;}
                candidates.push(Tensor::<3>::from_data(TensorData::new(graph,self.shape),&device));
            }
            decisions.push(GuidanceDecision{labels:selected,constraints:reports,energy_candidates:count});
        }
        if count==1{return Ok(decisions.remove(0));}
        let energies:Vec<Vec<f32>>=candidates.into_iter().map(|graph|model.energy.forward_with_factors(context.clone(),graph,&self.topology,&self.soft_factors).to_data().try_to_vec_as::<f32>().expect("FP32 energy")).collect();
        let mut result=GuidanceDecision{labels:vec![config.no_relation_label();self.shape[0]*self.shape[1]],constraints:Vec::new(),energy_candidates:count};
        for (d,(flats,_,_)) in self.documents.iter().enumerate(){
            let best=(0..count).min_by(|&a,&b|energies[a][d].total_cmp(&energies[b][d])).unwrap();
            for &flat in flats{result.labels[flat]=decisions[best].labels[flat];}
            if self.solver.is_some(){result.constraints.push(decisions[best].constraints[d].clone());}
        }
        Ok(result)
    }
    pub fn rank_loss<R:Rng+?Sized>(&self, model:&RelationExtractor, context:Tensor<3>, plan:&SlotPlan, gold:Tensor<3>, proposal:Tensor<3>, known:&[bool], margin:f64,rng:&mut R)->Tensor<1>{
        let values=gold.to_data().try_to_vec_as::<f32>().expect("gold FP32");let proposal=proposal.to_data().try_to_vec_as::<f32>().expect("proposal FP32");
        let (negative,eligible)=corrupt_plausible_graph(plan,&values,&proposal,known,self.shape[2],rng);let device=gold.device();
        let negative=Tensor::from_data(TensorData::new(negative,self.shape),&device);
        let eligible=Tensor::from_data(TensorData::new(eligible,[self.topology.documents.len()]),&device);
        energy_rank_loss(model.energy.forward_with_factors(context.clone(),gold,&self.topology,&self.soft_factors),model.energy.forward_with_factors(context,negative,&self.topology,&self.soft_factors),eligible,margin)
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

/// Shared ordinary/production training term. A zero target weight marks unknown silver or
/// unrated candidate supervision and cannot become an energy negative.
pub fn energy_training_loss<R:Rng+?Sized>(model:&RelationExtractor, config:&RelationExtractorConfig,
    plan:&SlotPlan, pairs:&dre_relations::PairFeatures, targets:&dre_relations::TargetTensors,
    proposal_probabilities:Tensor<3>, rng:&mut R)->Result<Tensor<1>,String>{
    let device=proposal_probabilities.device();
    let facts=unknown_facts(plan);
    let context=GuidanceContext::new(config,plan,&facts,&device)?;
    let known=targets.weights.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())?.into_iter().map(|w|w>0.0).collect::<Vec<_>>();
    Ok(context.rank_loss(model,pairs.pairs.clone(),plan,targets.relation_distribution.clone(),
        proposal_probabilities,&known,config.train.energy_rank_margin,rng))
}

#[derive(Debug)]
pub struct GuidedInference {
    pub state: SoftState,
    pub pointers: Option<dre_relations::PointerState>,
    pub decision: GuidanceDecision,
    pub slot_steps: Vec<usize>,
    pub average_steps: f64,
}

/// Shared extraction, calibration and validation episode. Encoder banks and pair features are
/// prepared by the caller exactly once. The observer runs after each actual scheduler iteration.
pub fn run_guided_episode(model:&RelationExtractor, config:&RelationExtractorConfig, plan:&SlotPlan,
    slots:&dre_relations::SlotTensors, pairs:&dre_relations::PairFeatures, cache:&dre_relations::DocumentCache,
    pointer_bank:Option<&dre_relations::PointerBank>, facts:&[Vec<Vec<EntityFacts>>],
    observe:impl FnMut(usize))->Result<GuidedInference,String>{
    let device=pairs.pairs.device();
    let mut context=GuidanceContext::new(config,plan,facts,&device)?;
    // A masked pointer is not its original candidate endpoint. Apply hard type rules only
    // after pointers resolve; final factors below use the actual source-entity assignments.
    if pointer_bank.is_some(){context.mask=None;}
    let transform=|state:&SoftState,output,active:&[usize]|context.transform(config,model,pairs.pairs.clone(),state,output,active);
    let schedule=config.schedule();let policy=config.refinement_policy();
    let (mut state,pointers,slot_steps,average_steps)=if let Some(bank)=pointer_bank {
        let output=model.denoiser.run_pointer_with_policy_hooks(plan,pairs,cache,slots,bank,None,&schedule,None,&policy,transform,observe);
        (output.output.annotations,Some(output.output.pointers),output.slot_steps,output.average_steps)
    }else{
        let output=model.denoiser.run_with_policy_hooks(plan,pairs,cache,slots,&schedule,None,&policy,transform,observe);
        (output.output.state,None,output.slot_steps,output.average_steps)
    };
    let mut resolved=pointers.as_ref().map(|p|{
        let subject=p.subject.to_data().try_to_vec_as::<f32>().expect("FP32 subject pointers");
        let object=p.object.to_data().try_to_vec_as::<f32>().expect("FP32 object pointers");
        let e=p.subject.dims()[2];let none=pointer_bank.unwrap().none;
        let argmax=|p:&[f32]|p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0;
        subject.chunks(e).zip(object.chunks(e)).map(|(s,o)|{
            let (s,o)=(argmax(s),argmax(o));(s!=none&&o!=none&&s!=o).then_some((s,o))
        }).collect::<Vec<_>>()
    });
    if let Some(resolved)=&mut resolved{
        for (row,entries) in plan.rows().iter().enumerate(){for (k,slot) in entries.iter().enumerate(){
            let flat=row*plan.slots_per_row()+k;
            if let Some((subject,object))=&mut resolved[flat]{
                let first=(0..slot.document).map(|d|plan.document_entity_count(row,d)).sum::<usize>();
                let end=first+plan.document_entity_count(row,slot.document);
                if !(first..end).contains(subject)||!(first..end).contains(object){return Err("resolved pointer is outside its source document".into());}
                *subject-=first;*object-=first;
            }
        }}
    }
    let final_context=if let Some(resolved)=&resolved {GuidanceContext::new_resolved(config,plan,facts,Some(resolved),&device)?}else{context};
    let final_pairs=if let Some(resolved)=&resolved {
        let [b,m,h]=pairs.pairs.dims();let mut indices=(0..b*m).map(|i|i as i32).collect::<Vec<_>>();
        for (row,entries) in plan.rows().iter().enumerate(){
            for (k,slot) in entries.iter().enumerate(){
                let flat=row*m+k;
                if let Some((subject,object))=resolved[flat]{
                    let target=entries.iter().position(|s|s.document==slot.document&&s.subject==subject&&s.object==object)
                        .ok_or("resolved pointer pair is absent from the inference candidate plan")?;
                    indices[flat]=(row*m+target) as i32;
                }
            }
        }
        let indices=Tensor::<1,Int>::from_data(TensorData::new(indices,[b*m]),&device);
        pairs.pairs.clone().reshape([b*m,h]).select(0,indices).reshape([b,m,h])
    }else{pairs.pairs.clone()};
    let decision=final_context.finish(config,model,final_pairs,&mut state,config.train.sampling_seed)?;
    Ok(GuidedInference{state,pointers,decision,slot_steps,average_steps})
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
