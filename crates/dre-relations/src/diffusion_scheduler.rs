//! Shared circuit-sampled, absorbing commitments over fixed query layouts.
use burn::prelude::*;
use burn::tensor::{DType, activation::softmax};
use crate::{AnnotationDenoiser, DenoiseOutput, DocumentCache, PairFeatures, SlotPlan, SlotTensors};
use crate::pointer::{SourcePointerContext, PointerDenoiseOutput, PointerFeatures, PointerLogits, PointerState, PointerStepOutput};
use crate::denoiser::PointerStepFeatures;
use crate::commitment::{CommitState, select_commitments, writing_statistics};
use crate::state::{DenoiseSchedule, EVIDENCE, FIELDS, MASKED_FIELDS, RELATION, SoftState, StepOutput};
use crate::state_circuit::{ProvisionalEvidence,StateReadout,StateSchedule,STATE_FULL_MASK_PROBABILITY,gold_evidence_levels,next_provisional_evidence};
use crate::joint_circuit::{CircuitCall, CircuitEvidence, EndpointTables, PreparedJointGoldEvents, RelationDomains, CIRCUIT_FIELDS};

/// Half-open global call indices. Span calls leave one relation call available.
#[derive(Clone,Copy,Debug)]
pub struct RefinementWindow {pub first_round:usize,pub end_round:usize,pub spans_only:bool}
impl RefinementWindow {
    pub fn full(horizon:usize)->Self {Self {first_round:0,end_round:horizon,spans_only:false}}
    pub fn len(self)->usize {self.end_round-self.first_round}
    fn validate(self,horizon:usize) {assert!(self.first_round<self.end_round&&self.end_round<=horizon);}
}

fn normal_distribution(old:&Tensor<3>,logits:&Tensor<3>,schedule:&DenoiseSchedule)->Tensor<3> {
    if schedule.eta==0.0 {return old.clone().cast(DType::F32);}
    let logits=logits.clone().cast(DType::F32);
    let absent=logits.clone().max_dim(2).equal_elem(f32::NEG_INFINITY).expand(logits.dims());
    let prediction=softmax(logits.mask_fill(absent.clone(),0.0).div_scalar(schedule.temperature),2);
    let old=old.clone().cast(DType::F32);
    let next=if schedule.eta==1.0 {prediction}else{old.clone().mul_scalar(1.0-schedule.eta)+prediction.mul_scalar(schedule.eta)};
    next.mask_where(absent,old)
}

/// Annotation-only experiments retain their original uncoupled soft update.
pub fn normal_update(state:&SoftState,output:&StepOutput,schedule:&DenoiseSchedule)->SoftState {
    let increment=Tensor::<1>::from_floats(MASKED_FIELDS,&state.visibility.device())
        .mul_scalar(schedule.visibility_step()).reshape([1,1,FIELDS]);
    SoftState {relation:normal_distribution(&state.relation,&output.relation,schedule),
        evidence_start:normal_distribution(&state.evidence_start,&output.evidence_start,schedule),
        evidence_end:normal_distribution(&state.evidence_end,&output.evidence_end,schedule),
        visibility:(state.visibility.clone()+increment).clamp(0.0,1.0),subject:state.subject.clone(),object:state.object.clone(),
        step:state.step.clone().add_scalar(1)}
}

#[derive(Debug,Clone)]
pub struct RefinementRound {
    pub output:PointerStepOutput,
    /// Differentiable likelihood call: its neural evidence-gradient mask is E_sup, not E_commit.
    pub circuit:CircuitCall,
    pub supplied:CircuitEvidence,
    /// Pre-call proposal evidence, including earlier model commitments.
    pub commit_evidence:CircuitEvidence,
    /// Readouts for auxiliary heads, never soft visible circuit answers.
    pub conditional_relation:Option<Tensor<3>>,
    pub conditional_tokens:Option<[Tensor<3>;4]>,
    pub(crate) loss_denominator:std::sync::OnceLock<Tensor<3>>,
    pub annotations:SoftState,
    pub pointers:PointerState,
    pub active:Tensor<2>,
    pub proposals:Tensor<3,Int>,
    pub candidates:Tensor<3,Bool>,
    pub dependence:Tensor<3>,
    pub committed:Tensor<3,Bool>,
    pub commit:CommitState,
    pub actions:crate::refinement_action::ActionRecord,
    pub forced:Tensor<3,Bool>,
    pub policy_relation:Tensor<3>,
    /// `[B,Q,1]`: the exact draw was defined; invalid placeholder proposals are never state centers.
    pub proposal_valid:Tensor<3,Bool>,
    /// State-circuit soft state this call's denoiser read; `None` when the state circuit is off.
    pub state:Option<StateReadout>,
    /// Shrink/hold/remask decisions after this call; `None` when off or at the window's last call.
    /// Provisional evidence the state read this call, kept for its per-call gold likelihood.
    pub state_evidence:Option<ProvisionalEvidence>,
}
impl RefinementRound {
    pub fn conditional_relation(&self)->&Tensor<3> {self.conditional_relation.as_ref().expect("conditional readouts requested")}
    pub fn conditional_tokens(&self)->&[Tensor<3>;4] {self.conditional_tokens.as_ref().expect("conditional readouts requested")}
    /// Shared attached `[B,Q,2]` high/residual supplied-evidence denominator for event losses.
    pub fn loss_log_evidence(&self)->&Tensor<3> {
        self.loss_denominator.get_or_init(||self.circuit.loss_log_evidence(&self.supplied))
    }
    pub fn joint_event_nll(&self,gold:&PreparedJointGoldEvents)->Tensor<1> {
        self.circuit.joint_event_nll_prepared(gold,self.loss_log_evidence())
    }
    pub fn slot_view(&self,row:usize,slots:std::ops::Range<usize>)->Self {
        let view=|tensor:&Tensor<3>|tensor.clone().slice([row..row+1,slots.clone()]);
        Self {output:self.output.slot_view(row,slots.clone()),circuit:self.circuit.slot_view(row,slots.clone()),
            supplied:self.supplied.slot_view(row,slots.clone()),commit_evidence:self.commit_evidence.slot_view(row,slots.clone()),
            conditional_relation:self.conditional_relation.as_ref().map(view),
            conditional_tokens:self.conditional_tokens.as_ref().map(|tokens|tokens.each_ref().map(view)),
            loss_denominator:std::sync::OnceLock::new(),
            annotations:self.annotations.slot_view(row,slots.clone()),pointers:self.pointers.slot_view(row,slots.clone()),
            active:self.active.clone().slice([row..row+1,slots.clone()]),proposals:self.proposals.clone().slice([row..row+1,slots.clone()]),
            candidates:self.candidates.clone().slice([row..row+1,slots.clone()]),dependence:view(&self.dependence),
            committed:self.committed.clone().slice([row..row+1,slots.clone()]),commit:self.commit.slot_view(row,slots.clone()),
            actions:self.actions.slot_view(row,slots.clone()),forced:self.forced.clone().slice([row..row+1,slots.clone()]),
            policy_relation:view(&self.policy_relation),proposal_valid:self.proposal_valid.clone().slice([row..row+1,slots.clone()]),
            state:self.state.as_ref().map(|state|state.slot_view(row,slots.clone())),
            state_evidence:self.state_evidence.as_ref().map(|evidence|evidence.slot_view(row,slots.clone()))}
    }
}

/// `log p` restricted to its `k` largest values per row and renormalized; ties at the k-th
/// value enter together, and fewer than `k` finite values keep all of them.
pub fn top_k_log_marginal(log:Tensor<3>,k:usize)->Tensor<3> {
    let [b,q,width]=log.dims();
    let k=k.min(width);
    let threshold=log.clone().sort_descending(2).slice([0..b,0..q,k-1..k]);
    let kept=log.clone().mask_fill(log.lower(threshold.expand([b,q,width])),f32::NEG_INFINITY);
    let total=kept.clone().exp().sum_dim(2).log();
    let absent=total.clone().equal_elem(f32::NEG_INFINITY);
    (kept-total.mask_fill(absent.clone(),0.0)).mask_fill(absent.expand([b,q,width]),f32::NEG_INFINITY)
}

/// Only uncoupled evidence uses eta/visibility increments. Circuit inputs are exact values or masks.
fn advance_committed_state(annotations:&SoftState,pointers:&PointerState,output:&PointerStepOutput,
    commit:&CommitState,supplied:&CircuitEvidence,schedule:&DenoiseSchedule,valid:&Tensor<2>,active:&Tensor<2>,spans_only:bool)->(SoftState,PointerState) {
    let [b,q,r]=annotations.relation.dims();let device=annotations.relation.device();
    let real=active.clone().greater_elem(0.5).unsqueeze_dim(2);
    let invalid=real.clone().bool_not();
    let visible=commit.evidence(supplied,valid);
    let labels=Tensor::<1,Int>::arange(0..r as i64,&device).reshape([1,1,r]).expand([b,q,r]);
    let relation_known=visible.known.clone().slice([0..b,0..q,0..1]);
    let mut next=annotations.clone();
    next.relation=annotations.relation.clone().mask_where(relation_known.clone().expand([b,q,r]),
        labels.equal(visible.values.clone().slice([0..b,0..q,0..1]).expand([b,q,r])).float());
    next.visibility=next.visibility.slice_assign([0..b,0..q,RELATION..RELATION+1],relation_known.float());
    if !spans_only {
        let evidence_schedule=DenoiseSchedule {steps:schedule.steps,..*schedule};
        next.evidence_start=normal_distribution(&annotations.evidence_start,
            &output.annotations.evidence_start.clone().mask_fill(invalid.clone(),0.0),&evidence_schedule)
            .mask_where(invalid.clone().expand(annotations.evidence_start.dims()),annotations.evidence_start.clone());
        next.evidence_end=normal_distribution(&annotations.evidence_end,
            &output.annotations.evidence_end.clone().mask_fill(invalid.clone(),0.0),&evidence_schedule)
            .mask_where(invalid.clone().expand(annotations.evidence_end.dims()),annotations.evidence_end.clone());
        let rho=(annotations.visibility.clone().slice([0..b,0..q,EVIDENCE..EVIDENCE+1])+schedule.visibility_step())
            .clamp(0.0,1.0).mask_where(invalid.clone(),annotations.visibility.clone().slice([0..b,0..q,EVIDENCE..EVIDENCE+1]));
        next.visibility=next.visibility.slice_assign([0..b,0..q,EVIDENCE..EVIDENCE+1],rho);
    }
    next.step=annotations.step.clone().add_scalar(1).mask_where(active.clone().lower_elem(0.5),annotations.step.clone());
    let width=pointers.token[0].dims()[2];
    let positions=Tensor::<1,Int>::arange(0..width as i64,&device).reshape([1,1,width]).expand([b,q,width]);
    let token=std::array::from_fn(|field| {
        let known=visible.known.clone().slice([0..b,0..q,field+1..field+2]);
        let delta=positions.clone().equal(visible.values.clone().slice([0..b,0..q,field+1..field+2]).expand([b,q,width])).float();
        pointers.token[field].clone().mask_where(known.expand([b,q,width]),delta)
    });
    let next_pointers=PointerState {token,visibility:visible.known.slice([0..b,0..q,1..5]).float(),
        observed:pointers.observed.clone(),observed_offsets:pointers.observed_offsets.clone(),fixed_fields:pointers.fixed_fields.clone(),
        host_observations:pointers.host_observations.clone()};
    (next,next_pointers)
}

#[allow(clippy::too_many_arguments)]
pub fn refinement_transition_window(annotations:&SoftState,pointers:&PointerState,output:PointerStepOutput,
    commit:&mut CommitState,context:&SourcePointerContext,domains:&RelationDomains,denoiser:&AnnotationDenoiser,tables:&EndpointTables,
    supplied:&CircuitEvidence,schedule:&DenoiseSchedule,no_relation:usize,valid:&Tensor<2>,round:usize,
    uniforms:&Tensor<3>,action_uniforms:&Tensor<3>,detach_between_steps:bool,window:RefinementWindow)->RefinementRound {
    let features=PointerStepFeatures {annotations:output.annotations,hidden:output.hidden,
        pointers:PointerFeatures {token:output.pointers.token,byte_queries:output.pointers.byte_queries}};
    refinement_transition_features(annotations,pointers,features,commit,context,domains,denoiser,tables,supplied,
        schedule,no_relation,valid,valid,&annotations.relation,round,uniforms,action_uniforms,detach_between_steps,window,true,None)
}

#[allow(clippy::too_many_arguments)]
fn refinement_transition_features(annotations:&SoftState,pointers:&PointerState,output:PointerStepFeatures,
    commit:&mut CommitState,context:&SourcePointerContext,domains:&RelationDomains,denoiser:&AnnotationDenoiser,tables:&EndpointTables,
    supplied:&CircuitEvidence,schedule:&DenoiseSchedule,no_relation:usize,valid:&Tensor<2>,active:&Tensor<2>,previous_relation:&Tensor<3>,round:usize,
    uniforms:&Tensor<3>,action_uniforms:&Tensor<3>,detach_between_steps:bool,window:RefinementWindow,readouts:bool,
    self_evidence:Option<&[Option<Tensor<3>>;CIRCUIT_FIELDS]>)->RefinementRound {
    let [b,q,_]=output.hidden.dims();assert!(no_relation<output.annotations.relation.dims()[2]);
    assert_eq!(uniforms.dims(),[b,q,CIRCUIT_FIELDS]);
    let invalid=valid.clone().lower_elem(0.5).unsqueeze_dim(2);
    let mut output=output;
    output.annotations.relation=domains.mask_logits(output.annotations.relation);
    let token=output.pointers.token.each_ref().map(|field|field.clone().mask_fill(context.outside.clone(),f32::NEG_INFINITY));
    let circuit=denoiser.joint_circuit.call(output.hidden.clone(),output.annotations.relation.clone(),&token,tables,valid,supplied);
    // Learned soft evidence from the previous draw conditions sampling, readouts and the loss alike.
    let circuit=match self_evidence {Some(weights)=>circuit.weighted(weights),None=>circuit};
    let commit_evidence=commit.evidence(supplied,valid);
    let active_fields=Tensor::<1,Bool>::from_data(
        if window.spans_only {[false,true,true,true,true]}else{[true;CIRCUIT_FIELDS]},&output.hidden.device())
        .reshape([1,1,CIRCUIT_FIELDS]).expand([b,q,CIRCUIT_FIELDS]);
    let candidates=active_fields.bool_and(commit_evidence.known.clone().bool_not())
        .bool_and(active.clone().greater_elem(0.5).unsqueeze_dim(2));
    // Temperature is applied only to neural potentials, never to a circuit posterior or transition.
    let decision_circuit=if schedule.temperature==1.0 {circuit.clone()}else{
        let tokens=token.each_ref().map(|field|field.clone().div_scalar(schedule.temperature));
        let call=denoiser.joint_circuit.call(output.hidden.clone(),output.annotations.relation.clone().div_scalar(schedule.temperature),
            &tokens,tables,valid,&commit_evidence);
        match self_evidence {Some(weights)=>call.weighted(weights),None=>call}};
    let prepared=decision_circuit.prepared_decisions(&commit_evidence);
    let sample=if pointers.all_endpoints_observed()&&!window.spans_only {
        prepared.sample_observed_endpoints(uniforms)
    }else{prepared.sample(&candidates,uniforms)};
    crate::refinement_action::diagnostic_proposals(&sample.values);
    let dependence=if pointers.all_endpoints_observed()&&!window.spans_only {
        Tensor::zeros([b,q,CIRCUIT_FIELDS],&output.hidden.device())
    }else{prepared.absolute_dependence(&sample.values,&candidates)};
    let (proposal_relation,proposal_tokens)=prepared.conditional_log_marginals(true);
    let (action,actions)=crate::refinement_action::decide(&denoiser.refinement_actions,&output.hidden,
        &proposal_relation,&proposal_tokens,previous_relation,&dependence,&candidates,&sample.valid,
        context,action_uniforms,round,schedule.steps,window.spans_only,round+1==window.end_round);
    let committed=select_commitments(&action,&candidates,&sample.valid);
    let forced_queries=actions.owners.iter().zip(&actions.queries).zip(&actions.forced)
        .filter(|(_,forced)|**forced).flat_map(|(((row,document),query),_)| {
            context.slot_documents[*row].iter().enumerate().filter_map(move |(index,owner)|
                (owner==&Some(*document)&&query.is_none_or(|query|query==index)).then_some(*row*q+index))
        }).collect::<std::collections::BTreeSet<_>>();
    let forced=Tensor::<2,Bool>::from_data(TensorData::new((0..b*q).map(|index|forced_queries.contains(&index)).collect::<Vec<_>>(),[b,q]),
        &output.hidden.device()).unsqueeze_dim::<3>(2).expand([b,q,CIRCUIT_FIELDS]).bool_and(committed.clone());
    let byte=std::array::from_fn(|field| {
        let proposed=sample.values.clone().slice([0..b,0..q,field+1..field+2]).reshape([b,q]);
        // Undefined proposals do not commit. NONE here selects only unused legal byte support.
        let proposed=proposed.mask_fill(sample.valid.clone().bool_not().reshape([b,q]),context.none as i64);
        denoiser.pointer_head.byte_logits(output.pointers.byte_queries[field].clone().mask_fill(invalid.clone(),0.0),context,proposed)
            .mask_fill(invalid.clone(),0.0)
    });
    let output=PointerStepOutput {annotations:output.annotations,hidden:output.hidden,
        pointers:PointerLogits {token:output.pointers.token,byte_queries:output.pointers.byte_queries,byte}};
    if pointers.all_endpoints_observed() {
        commit.write_relation(&sample.values,&committed,round);
    }else{
        let bytes=Tensor::cat(output.pointers.byte.iter().map(|field|field.clone().argmax(2)).collect(),2);
        let proposal_tokens=&proposal_tokens;
        let statistics=Tensor::cat((0..4).map(|field| {
            let probability=proposal_tokens[field].clone().exp();
            let byte=softmax(output.pointers.byte[field].clone().cast(DType::F32).mask_fill(invalid.clone(),0.0),2);
            writing_statistics(&probability,&byte,&sample.values.clone().slice([0..b,0..q,field+1..field+2]),context.none)
        }).collect(),2);
        commit.write(&sample.values,&bytes,&statistics,&committed,round);
    }
    // Auxiliary readouts are explicitly absent for supplied-pair training, whose fact head
    // constructs its own relation posterior. The likelihood still uses E_sup alone.
    let readout=readouts.then(|| {
        let next_evidence=commit.evidence(supplied,valid);
        if pointers.all_endpoints_observed()&&detach_between_steps {
            circuit.prepared_decisions(&next_evidence).conditional_log_marginals(true)
        }else{
            circuit.with_gradient_evidence(&next_evidence).prepared(&next_evidence).conditional_log_marginals(true)
        }
    });
    let (conditional_relation,conditional_tokens)=readout.map_or((None,None),|(relation,tokens)|(Some(relation),Some(tokens)));
    let feedback_schedule=DenoiseSchedule {steps:window.len(),..*schedule};
    let (annotations,pointers)=if detach_between_steps&&output.hidden.device().is_autodiff() {
        let detached=PointerStepOutput {annotations:StepOutput {relation:output.annotations.relation.clone().inner(),
            evidence_start:output.annotations.evidence_start.clone().inner(),evidence_end:output.annotations.evidence_end.clone().inner()},
            pointers:output.pointers.without_autodiff(),hidden:output.hidden.clone().inner()};
        let detached_commit=CommitState {known:commit.known.clone().inner(),values:commit.values.clone().inner(),
            bytes:commit.bytes.clone().inner(),rounds:commit.rounds.clone().inner(),statistics:commit.statistics.clone().inner()};
        let detached_supplied=CircuitEvidence {known:supplied.known.clone().inner(),values:supplied.values.clone().inner()};
        let (next,pointers)=advance_committed_state(&annotations.without_autodiff(),&pointers.without_autodiff(),&detached,
            &detached_commit,&detached_supplied,&feedback_schedule,&valid.clone().inner(),&active.clone().inner(),window.spans_only);
        (next.with_autodiff(),pointers.with_autodiff())
    }else{advance_committed_state(annotations,pointers,&output,commit,supplied,&feedback_schedule,valid,active,window.spans_only)};
    RefinementRound {output,circuit,supplied:supplied.clone(),commit_evidence,conditional_relation,conditional_tokens,
        annotations,pointers,active:active.clone(),proposals:sample.values,candidates,dependence,committed,commit:commit.clone(),
        actions,forced,policy_relation:proposal_relation.exp(),proposal_valid:sample.valid,state:None,state_evidence:None,loss_denominator:std::sync::OnceLock::new()}
}

#[derive(Debug,Clone)]
pub struct ScheduledOutput {pub output:DenoiseOutput,pub slot_steps:Vec<usize>,pub average_steps:f64}
#[derive(Debug,Clone)]
pub struct ScheduledPointerOutput {pub output:PointerDenoiseOutput,pub rounds:Vec<RefinementRound>,pub commit:CommitState,
    pub slot_steps:Vec<usize>,pub average_steps:f64,
    /// Unrestricted state-circuit call of this window, for its direct gold likelihood.
    pub state_potentials:Option<CircuitCall>}
fn valid_slots(plan:&SlotPlan,slots:&SlotTensors)->Vec<bool> {
    let mut valid=vec![false;slots.batch*slots.slots_per_row];
    for (row,entries) in plan.rows().iter().enumerate() {valid[row*slots.slots_per_row..row*slots.slots_per_row+entries.len()].fill(true);}
    valid
}
impl AnnotationDenoiser {
    /// Real annotation-only primitive for non-production synthetic relation experiments.
    pub fn run_annotation_with_hooks(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,
        schedule:&DenoiseSchedule,relation_prior:Option<&[f32]>,
        mut transform:impl FnMut(&SoftState,StepOutput,&[usize])->StepOutput,mut observe:impl FnMut(usize))->ScheduledOutput {
        self.check_schedule(schedule);let device=pairs.pairs.device();let (b,q,t)=(slots.batch,slots.slots_per_row,slots.tokens);
        let mut state=SoftState::initial(plan,slots,self.labels(),relation_prior,&device);let steps=if q==0 {0}else{schedule.steps};
        let mut last=StepOutput {relation:Tensor::empty([b,0,self.labels()],&device),evidence_start:Tensor::empty([b,0,t],&device),
            evidence_end:Tensor::empty([b,0,t],&device)};let indices:Vec<_>=(0..b*q).collect();
        for step in 0..steps {
            let output=self.step(pairs,cache,slots,&state,schedule.slot_chunk);
            let output=transform(&state,StepOutput {relation:output.relation.reshape([1,b*q,self.labels()]),
                evidence_start:output.evidence_start.reshape([1,b*q,t]),evidence_end:output.evidence_end.reshape([1,b*q,t])},&indices);
            let output=StepOutput {relation:output.relation.reshape([b,q,self.labels()]),evidence_start:output.evidence_start.reshape([b,q,t]),
                evidence_end:output.evidence_end.reshape([b,q,t])};state=normal_update(&state,&output,schedule);last=output;observe(step+1);
        }
        let valid=valid_slots(plan,slots);
        ScheduledOutput {output:DenoiseOutput {state,last,steps},slot_steps:valid.iter().map(|&real|if real {steps}else{0}).collect(),
            average_steps:if valid.iter().any(|&real|real){steps as f64}else{0.0}}
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run_pointer_window_with_hooks(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,
        slots:&SlotTensors,context:&SourcePointerContext,domains:&RelationDomains,initial_pointers:Option<&PointerState>,schedule:&DenoiseSchedule,
        no_relation:usize,window:RefinementWindow,uniforms:&[Tensor<3>],action_uniforms:&[Tensor<3>],prior:Option<&[Tensor<2>;2]>,observe:impl FnMut(usize))->ScheduledPointerOutput {
        let initial=initial_pointers.cloned().unwrap_or_else(||PointerState::masked(context));
        self.refinement_rollout_window(plan,pairs,cache,slots,context,domains,initial,schedule,None,no_relation,uniforms,action_uniforms,false,
            window,prior,None,true,None,|_,output,_|output,observe)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run_pointer_with_hooks(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,
        context:&SourcePointerContext,domains:&RelationDomains,initial_pointers:Option<&PointerState>,schedule:&DenoiseSchedule,relation_prior:Option<&[f32]>,
        no_relation:usize,uniforms:&[Tensor<3>],action_uniforms:&[Tensor<3>],transform:impl FnMut(&SoftState,StepOutput,&[usize])->StepOutput,
        observe:impl FnMut(usize))->ScheduledPointerOutput {
        let initial=initial_pointers.cloned().unwrap_or_else(||PointerState::masked(context));
        self.refinement_rollout_window(plan,pairs,cache,slots,context,domains,initial,schedule,relation_prior,no_relation,uniforms,action_uniforms,false,
            RefinementWindow::full(schedule.steps),None,None,true,None,transform,observe)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refinement_rollout_window(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,
        context:&SourcePointerContext,domains:&RelationDomains,initial_pointers:PointerState,schedule:&DenoiseSchedule,relation_prior:Option<&[f32]>,
        no_relation:usize,uniforms:&[Tensor<3>],action_uniforms:&[Tensor<3>],detach_between_steps:bool,window:RefinementWindow,prior:Option<&[Tensor<2>;2]>,
        tables:Option<&EndpointTables>,readouts:bool,state_schedule:Option<&StateSchedule>,
        mut transform:impl FnMut(&SoftState,StepOutput,&[usize])->StepOutput,mut observe:impl FnMut(usize))->ScheduledPointerOutput {
        self.check_schedule(schedule);window.validate(schedule.steps);assert_eq!(uniforms.len(),window.len());
        assert_eq!(action_uniforms.len(),window.len());
        let (b,q)=(slots.batch,slots.slots_per_row);let device=pairs.pairs.device();
        for uniform in uniforms {assert_eq!(uniform.dims(),[b,q,CIRCUIT_FIELDS]);}
        for uniform in action_uniforms {assert_eq!(uniform.dims(),[b,q,2]);}
        // Measure only actual training trajectories, not an arithmetic proxy.
        // Draining here excludes cached source encoding and previous objectives.
        let preparation_timer=device.is_autodiff().then(||crate::refinement_action::ExecutionTimer::start(&device));
        let mut annotations=SoftState::initial(plan,slots,self.labels(),relation_prior,&device);
        annotations.step=annotations.step.add_scalar(window.first_round as i64);
        annotations.relation=softmax(domains.mask_logits(annotations.relation.clamp_min(1e-30).log()),2);
        let mut previous_relation=annotations.relation.clone();
        let mut pointers=initial_pointers;let mut commit=CommitState::empty(b,q,&device);
        let local_tables;
        let tables=if let Some(tables)=tables {tables}else{local_tables=self.joint_circuit.endpoint_tables(context);&local_tables};
        let supplied=pointers.host_circuit_evidence(context).unwrap_or_else(||pointers.circuit_evidence(&slots.slot_valid));
        let prepared=self.prepare_refinement(pairs,slots,&pointers,schedule.slot_chunk);
        // Encoder-only state circuit: potentials once per batch, one soft readout per call.
        let state_potentials=self.state_circuit.as_ref()
            .map(|state|state.potentials(pairs.pairs.clone(),context,domains,&slots.slot_valid));
        let full_probability=state_schedule.map_or(STATE_FULL_MASK_PROBABILITY,|schedule|schedule.full_probability);
        if let Some(draws)=state_schedule.and_then(|schedule|schedule.evidence_uniforms.as_ref()) {assert_eq!(draws.len(),window.len());}
        // Provisional evidence from earlier draws: one center per field and a level (PLAN §0.7).
        let mut provisional=ProvisionalEvidence::masked(b,q,&device);
        provisional.top_k_sets=self.state_circuit.as_ref().is_some_and(|state|state.uses_top_k_sets());
        let mut repeats=Tensor::<3,Int>::zeros([b,q,CIRCUIT_FIELDS],&device);
        // Codpula's own previous draws, the source of its learned soft evidence.
        let mut previous_draws:Option<crate::codpula_self_evidence::PreviousDraws>=None;
        let mut rounds=Vec::with_capacity(window.len());let mut last:Option<PointerStepOutput>=None;let indices:Vec<_>=(0..b*q).collect();
        let mut active=slots.slot_valid.clone();
        let mut executed=vec![0usize;b*q];
        let preparation_seconds=preparation_timer.map_or(0.0,|timer|timer.finish(&device));
        if q>0 {for round in window.first_round..window.end_round {
            let active_host=active.clone().to_data().try_to_vec_as::<f32>().expect("active refinement queries");
            if !active_host.iter().any(|&value|value>0.5) {break;}
            for (index,&value) in active_host.iter().enumerate() {executed[index]+=usize::from(value>0.5);}
            let execution_timer=device.is_autodiff().then(||crate::refinement_action::ExecutionTimer::start(&device));
            let call_uniforms=&uniforms[round-window.first_round];
            let state_read=state_potentials.as_ref().map(|potentials| {
                let mut evidence=provisional.clone();
                if let Some((gold,mode))=state_schedule.and_then(|schedule|schedule.gold.as_ref()) {
                    // Training gold episodes center known gold fields at replayable levels.
                    let gold_fields=mode.clone().unsqueeze_dim::<3>(2).expand([b,q,CIRCUIT_FIELDS]).bool_and(gold.known.clone());
                    let draws=state_schedule.and_then(|schedule|schedule.evidence_uniforms.as_ref())
                        .expect("gold episodes need evidence level draws");
                    let levels=gold_evidence_levels(&draws[round-window.first_round],full_probability);
                    evidence.centers=CircuitEvidence {values:evidence.centers.values.mask_where(gold_fields.clone(),gold.values.clone()),
                        known:evidence.centers.known.bool_or(gold_fields.clone())};
                    evidence.level=evidence.level.mask_where(gold_fields,levels);
                }
                // Supplied facts and finalized queries are exact evidence, never provisional.
                let exact=commit.evidence(&supplied,&slots.slot_valid);
                evidence.level=evidence.level.mask_fill(exact.known.clone(),0.0);
                let state=self.state_circuit.as_ref().expect("state potentials need the state circuit")
                    .read(potentials,&evidence,&exact,call_uniforms);
                (state,evidence)
            });
            let (soft_state,state_evidence)=match state_read {Some((state,evidence))=>(Some(state),Some(evidence)),None=>(None,None)};
            // Soft top-k feedback: the previous call's Codpula marginals, cut to their top k and
            // renormalized, detached. Call 0 has none and reads plain MASK.
            let soft_state=soft_state.or_else(|| {
                let gate=self.soft_top_k_gate.as_ref()?;let previous:&RefinementRound=rounds.last()?;
                let detach=|log:&Tensor<3>|{let value=top_k_log_marginal(log.clone().inner(),self.soft_top_k());
                    if device.is_autodiff(){value.autodiff()}else{value}};
                Some(StateReadout {relation:detach(previous.conditional_relation()),
                    tokens:previous.conditional_tokens().each_ref().map(detach),gate:gate.val(),tuples:None})
            });
            let mut output=self.step_pointer_features(pairs,cache,slots,&annotations,&pointers,context,&commit,schedule.slot_chunk,
                &prepared,soft_state.as_ref());
            if let Some(prior)=prior {for field in 0..4 {
                let value=prior[field%2].clone().unsqueeze_dim::<3>(1).expand([b,q,slots.tokens+1]);
                output.pointers.token[field]=(output.pointers.token[field].clone()+value).mask_fill(context.outside.clone(),f32::NEG_INFINITY);
            }}
            let t=slots.tokens;
            let transformed=transform(&annotations,StepOutput {relation:output.annotations.relation.reshape([1,b*q,self.labels()]),
                evidence_start:output.annotations.evidence_start.reshape([1,b*q,t]),evidence_end:output.annotations.evidence_end.reshape([1,b*q,t])},&indices);
            output.annotations=StepOutput {relation:transformed.relation.reshape([b,q,self.labels()]),
                evidence_start:transformed.evidence_start.reshape([b,q,t]),evidence_end:transformed.evidence_end.reshape([b,q,t])};
            if let Some(previous)=&last
                && plan.rows().iter().enumerate().any(|(row,slots)|active_host[row*q..row*q+slots.len()].iter().any(|&value|value<0.5)) {
                // Output heads consume the last call that each query actually
                // chose to execute, even when its neighbors keep refining.
                let inactive=active.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
                let preserve=|current:Tensor<3>,previous:&Tensor<3>| {
                    let shape=current.dims();current.mask_where(inactive.clone().expand(shape),previous.clone())
                };
                output.hidden=preserve(output.hidden,&previous.hidden);
                output.annotations.relation=preserve(output.annotations.relation,&previous.annotations.relation);
                output.annotations.evidence_start=preserve(output.annotations.evidence_start,&previous.annotations.evidence_start);
                output.annotations.evidence_end=preserve(output.annotations.evidence_end,&previous.annotations.evidence_end);
                for field in 0..4 {
                    output.pointers.token[field]=preserve(output.pointers.token[field].clone(),&previous.pointers.token[field]);
                    output.pointers.byte_queries[field]=preserve(output.pointers.byte_queries[field].clone(),&previous.pointers.byte_queries[field]);
                }
            }
            let self_evidence=self.codpula_self_evidence.as_ref().zip(previous_draws.as_ref()).zip(rounds.last()).map(
                |((module,draws),previous):((&crate::codpula_self_evidence::CodpulaSelfEvidence,_),&RefinementRound)| {
                let progress=(round-window.first_round) as f32/window.len() as f32;
                let features=draws.features(previous.conditional_relation(),previous.conditional_tokens(),progress);
                draws.log_weights(&module.strength(features),[self.labels(),slots.tokens+1,slots.tokens+1,slots.tokens+1,slots.tokens+1])
            });
            let mut readout=refinement_transition_features(&annotations,&pointers,output,&mut commit,context,domains,self,tables,&supplied,
                schedule,no_relation,&slots.slot_valid,&active,&previous_relation,round,&uniforms[round-window.first_round],
                &action_uniforms[round-window.first_round],detach_between_steps,window,readouts,self_evidence.as_ref());
            if self.codpula_self_evidence.is_some() {
                let drawn=readout.candidates.clone().inner().bool_and(readout.proposal_valid.clone().inner().expand([b,q,CIRCUIT_FIELDS]));
                previous_draws=Some(crate::codpula_self_evidence::PreviousDraws::next(previous_draws.as_ref(),readout.proposals.clone().inner(),drawn));
            }
            readout.state=soft_state;readout.state_evidence=state_evidence;
            annotations=readout.annotations.clone();pointers=readout.pointers.clone();last=Some(readout.output.clone());
            if self.state_circuit.is_some() {
                // Next call's evidence: this call's exact draws on its candidate fields.
                let drawn=readout.candidates.clone().inner().bool_and(readout.proposal_valid.clone().inner().expand([b,q,CIRCUIT_FIELDS]));
                (provisional,repeats)=next_provisional_evidence(&provisional,&repeats,&readout.proposals.clone().inner(),&drawn);
            }
            previous_relation=if device.is_autodiff(){readout.policy_relation.clone().inner().autodiff()}else{readout.policy_relation.clone()};
            if window.spans_only {
                let finished=readout.actions.owners.iter().enumerate().filter_map(|(index,&owner)|
                    (readout.actions.eligible[index]&&(readout.actions.selected[index]||readout.actions.forced[index])).then_some(owner))
                    .collect::<std::collections::BTreeSet<_>>();
                let keep=context.slot_documents.iter().flat_map(|slots|slots.iter()).enumerate().map(|(index,document)|
                    f32::from(document.is_some_and(|document|!finished.contains(&(index/q,document))))).collect::<Vec<_>>();
                active=active*Tensor::<2>::from_data(TensorData::new(keep,[b,q]),&device);
            }else{
                let remaining=commit.known.clone().slice([0..b,0..q,0..1]).bool_not();
                active=active*remaining.squeeze_dim(2).float();
            }
            if let Some(timer)=execution_timer {
                let seconds=timer.finish(&device)+if rounds.is_empty(){preparation_seconds}else{0.0};
                readout.actions.add_shared_seconds(seconds);
            }
            rounds.push(readout);observe(round+1);
        }}
        let steps=rounds.len();let valid=valid_slots(plan,slots);
        let sum=executed.iter().sum::<usize>();let count=valid.iter().filter(|&&real|real).count();
        ScheduledPointerOutput {output:PointerDenoiseOutput {annotations,pointers,last,steps},rounds,commit,
            slot_steps:executed,average_steps:if count>0 {sum as f64/count as f64}else{0.0},state_potentials}
    }
}
#[cfg(test)]
#[path="diffusion_scheduler_tests.rs"]
mod tests;
