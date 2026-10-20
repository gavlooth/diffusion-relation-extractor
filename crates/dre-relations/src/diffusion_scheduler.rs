//! One eight-call proposal/retained-answer rollout shared by training and extraction.
use burn::prelude::*;
use burn::tensor::{DType, activation::softmax};
use crate::{AnnotationDenoiser, DenoiseOutput, DocumentCache, PairFeatures, SlotPlan, SlotTensors};
use crate::pointer::{SourcePointerContext, PointerDenoiseOutput, PointerLogits, PointerState, PointerStepOutput};
use crate::remask::{REMASK_FIELDS, REFINEMENT_ROUNDS, RefinementDecider, RemaskFrame,
    RetainedAnswer, RetainedSnapshot, coherent_fields, observed_fields, outcome_actions};
use crate::state::{DenoiseSchedule, EVIDENCE, FIELDS, MASKED_FIELDS, RELATION, SoftState, StepOutput};

fn normal_distribution(old:&Tensor<3>,logits:&Tensor<3>,schedule:&DenoiseSchedule)->Tensor<3> {
    if schedule.eta==0.0 {return old.clone().cast(DType::F32);}
    let prediction=softmax(logits.clone().cast(DType::F32).div_scalar(schedule.temperature),2);
    if schedule.eta==1.0 {return prediction;}
    old.clone().cast(DType::F32).mul_scalar(1.0-schedule.eta)+prediction.mul_scalar(schedule.eta)
}

/// Normal convex annotation update and visibility gain. Learned actions are applied afterwards.
pub fn normal_update(state: &SoftState, output: &StepOutput, schedule: &DenoiseSchedule) -> SoftState {
    let increment = Tensor::<1>::from_floats(MASKED_FIELDS, &state.visibility.device())
        .mul_scalar(schedule.visibility_step()).reshape([1, 1, FIELDS]);
    SoftState {relation: normal_distribution(&state.relation, &output.relation,schedule),
        evidence_start: normal_distribution(&state.evidence_start, &output.evidence_start,schedule),
        evidence_end: normal_distribution(&state.evidence_end, &output.evidence_end,schedule),
        visibility: (state.visibility.clone() + increment).clamp(0.0, 1.0),
        subject: state.subject.clone(), object: state.object.clone(), step: state.step.clone().add_scalar(1)}
}

pub fn normal_field(old: &Tensor<3>, logits: &Tensor<3>, rho: &Tensor<3>,
    schedule: &DenoiseSchedule) -> (Tensor<3>, Tensor<3>) {
    (normal_distribution(old,logits,schedule),
        (rho.clone() + schedule.visibility_step()).clamp(0.0, 1.0))
}

/// Shared training/inference controller: normal updates, then chosen masked-field resets.
/// Inactive rows are made finite before normalization and restored with boolean selection afterwards.
/// Supplied token values and raw byte offsets never change; remasking does not reset or harden Z.
pub fn advance_with_remask(annotations: &SoftState, pointers: &PointerState, output: &PointerStepOutput,
    schedule: &DenoiseSchedule, remasked: &Tensor<3>, active: &Tensor<2>) -> (SoftState, PointerState) {
    let [b, m, _] = remasked.dims();
    assert_eq!(remasked.dims(), [b, m, REMASK_FIELDS]);
    assert_eq!(active.dims(), [b, m]);
    let inactive2 = active.clone().lower_elem(0.5);
    let inactive = inactive2.clone().unsqueeze_dim(2);
    let clean = StepOutput {
        relation: output.annotations.relation.clone().mask_fill(inactive.clone(), 0.0),
        evidence_start: output.annotations.evidence_start.clone().mask_fill(inactive.clone(), 0.0),
        evidence_end: output.annotations.evidence_end.clone().mask_fill(inactive.clone(), 0.0),
    };
    let clean_pointers = PointerLogits {
        token: output.pointers.token.each_ref().map(|field| field.clone().mask_fill(inactive.clone(), 0.0)),
        byte: output.pointers.byte.clone(), byte_queries: output.pointers.byte_queries.clone(),
    };
    let mut next = normal_update(annotations, &clean, schedule);
    let mut pointer_next = pointers.update(&clean_pointers, schedule);
    let relation_mask = remasked.clone().slice([0..b, 0..m, 0..1]).greater_elem(0.5);
    let evidence_mask = remasked.clone().slice([0..b, 0..m, 5..6]).greater_elem(0.5);
    let relation = next.visibility.clone().slice([0..b, 0..m, RELATION..RELATION + 1]).mask_fill(relation_mask, 0.0);
    let evidence = next.visibility.clone().slice([0..b, 0..m, EVIDENCE..EVIDENCE + 1]).mask_fill(evidence_mask, 0.0);
    next.visibility = next.visibility.slice_assign([0..b, 0..m, RELATION..RELATION + 1], relation)
        .slice_assign([0..b, 0..m, EVIDENCE..EVIDENCE + 1], evidence);
    let selected = remasked.clone().slice([0..b, 0..m, 1..5]).greater_elem(0.5)
        .bool_and(pointers.observed.clone().lower_elem(0.5));
    pointer_next.visibility = pointer_next.visibility.mask_fill(selected, 0.0);
    next.relation = next.relation.mask_where(inactive.clone().expand(annotations.relation.dims()), annotations.relation.clone());
    next.evidence_start = next.evidence_start.mask_where(inactive.clone().expand(annotations.evidence_start.dims()), annotations.evidence_start.clone());
    next.evidence_end = next.evidence_end.mask_where(inactive.clone().expand(annotations.evidence_end.dims()), annotations.evidence_end.clone());
    next.visibility = next.visibility.mask_where(inactive.clone().expand(annotations.visibility.dims()), annotations.visibility.clone());
    next.step = next.step.mask_where(inactive2, annotations.step.clone());
    pointer_next.token = std::array::from_fn(|field|
        pointer_next.token[field].clone().mask_where(inactive.clone().expand(pointers.token[field].dims()), pointers.token[field].clone()));
    pointer_next.visibility = pointer_next.visibility.mask_where(inactive.expand(pointers.visibility.dims()), pointers.visibility.clone());
    (next, pointer_next)
}

#[derive(Debug, Clone)]
pub struct RefinementRound {
    pub output: PointerStepOutput,
    pub annotations: SoftState,
    pub pointers: PointerState,
    /// Every real query is live on every call; padding alone is inactive.
    pub active: Tensor<2>,
    pub acceptance_logits: Tensor<3>,
    pub acceptance_eligible: Tensor<3>,
    pub outcome_logits: Option<Tensor<3>>,
    pub acceptance_features: Tensor<3>,
    pub outcome_features: Option<Tensor<3>>,
    pub policy_remasked: Tensor<3>,
    pub remasked: Tensor<3>,
    pub exploration_flipped: Tensor<3>,
    pub observed: Tensor<3>,
    pub argmaxes: Tensor<3, Int>,
    pub retained: RetainedSnapshot,
    pub accepted: Tensor<3>,
    pub replaced: Tensor<3>,
}
impl RefinementRound {
    pub fn slot_view(&self,row:usize,slots:std::ops::Range<usize>)->Self {
        let view=|tensor:&Tensor<3>|tensor.clone().slice([row..row+1,slots.clone()]);
        Self {output:self.output.slot_view(row,slots.clone()),annotations:self.annotations.slot_view(row,slots.clone()),
            pointers:self.pointers.slot_view(row,slots.clone()),active:self.active.clone().slice([row..row+1,slots.clone()]),
            acceptance_logits:view(&self.acceptance_logits),acceptance_eligible:view(&self.acceptance_eligible),
            outcome_logits:self.outcome_logits.as_ref().map(view),acceptance_features:view(&self.acceptance_features),
            outcome_features:self.outcome_features.as_ref().map(view),policy_remasked:view(&self.policy_remasked),
            remasked:view(&self.remasked),exploration_flipped:view(&self.exploration_flipped),observed:view(&self.observed),
            argmaxes:self.argmaxes.clone().slice([row..row+1,slots.clone()]),retained:self.retained.slot_view(row,slots.clone()),
            accepted:view(&self.accepted),replaced:view(&self.replaced)}
    }
}

/// Detach before convex updates, rather than registering unreachable operations then detaching.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_query_training_state(annotations:&SoftState,pointers:&PointerState,output:&PointerStepOutput,
    schedule:&DenoiseSchedule,remasked:&Tensor<3>,valid:&Tensor<2>,detach_between_steps:bool)->(SoftState,PointerState) {
    if detach_between_steps&&annotations.relation.device().is_autodiff() {
        let output=PointerStepOutput {annotations:StepOutput {relation:output.annotations.relation.clone().inner(),
            evidence_start:output.annotations.evidence_start.clone().inner(),evidence_end:output.annotations.evidence_end.clone().inner()},
            pointers:output.pointers.without_autodiff(),hidden:output.hidden.clone().inner()};
        let (next,pointers)=advance_with_remask(&annotations.without_autodiff(),&pointers.without_autodiff(),
            &output,schedule,&remasked.clone().inner(),&valid.clone().inner());
        (next.with_autodiff(),pointers.with_autodiff())
    } else {advance_with_remask(annotations,pointers,output,schedule,remasked,valid)}
}

/// Shared hard transitions, also usable with a dense graph oracle in CPU behavior checks.
#[allow(clippy::too_many_arguments)]
pub fn refinement_transition(annotations:&SoftState,pointers:&PointerState,output:PointerStepOutput,
    retained:&mut RetainedAnswer,previous:Option<&RemaskFrame>,context:&SourcePointerContext,schedule:&DenoiseSchedule,
    decider:&RefinementDecider,no_relation:usize,valid:&Tensor<2>,round:usize,exploration_flips:Option<&Tensor<3>>,
    detach_between_steps:bool)->(RefinementRound,RemaskFrame) {
    let [b,m,_]=output.hidden.dims();let invalid=valid.clone().lower_elem(0.5).unsqueeze_dim(2);
    let observed=observed_fields(pointers).mask_fill(invalid.clone(),0.0);
    // Enforce the identical owning-document normalization used by terminal candidate production.
    let mut normalized_output=output.clone();
    normalized_output.pointers.token=std::array::from_fn(|field|output.pointers.token[field].clone()
        .mask_fill(context.outside.clone(),f32::NEG_INFINITY));
    let frame=RemaskFrame::from_output(&normalized_output,pointers,no_relation,context.none,valid);
    let base=frame.features(previous,&observed).mask_fill(invalid.clone(),0.0);
    let visibility=Tensor::cat(vec![annotations.visibility.clone().slice([0..b,0..m,RELATION..RELATION+1]),
        pointers.visibility.clone(),annotations.visibility.clone().slice([0..b,0..m,EVIDENCE..EVIDENCE+1])],2)
        .mask_fill(invalid.clone(),0.0);
    retained.age_one_call();
    let acceptance_features=retained.features(&frame,base.clone(),visibility.clone()).mask_fill(invalid.clone(),0.0);
    let hidden=output.hidden.clone().mask_fill(invalid.clone(),0.0);
    let acceptance_logits=decider.acceptance(hidden.clone(),acceptance_features.clone(),round);
    let acceptance_eligible=coherent_fields(&frame,pointers,context,valid);
    let (accepted,replaced)=retained.update(&frame,&base,&acceptance_logits,&acceptance_eligible);
    let (outcome_features,outcome_logits,policy_remasked,remasked,exploration_flipped)=if round+1<REFINEMENT_ROUNDS {
        let features=retained.features(&frame,base,visibility).mask_fill(invalid,0.0);
        let logits=decider.outcomes(hidden,features.clone(),round);
        let (policy,taken,flipped)=outcome_actions(&logits,&observed,valid,exploration_flips);
        (Some(features),Some(logits),policy,taken,flipped)
    } else {
        let zero=Tensor::zeros([b,m,REMASK_FIELDS],&output.hidden.device());
        (None,None,zero.clone(),zero.clone(),zero)
    };
    let (next,next_pointers)=advance_query_training_state(annotations,pointers,&output,schedule,&remasked,valid,detach_between_steps);
    let argmaxes=frame.argmaxes();let history=if detach_between_steps {frame.detached()}else{frame};
    (RefinementRound {output,annotations:next,pointers:next_pointers,active:valid.clone(),acceptance_logits,acceptance_eligible,
        outcome_logits,acceptance_features,outcome_features,policy_remasked,remasked,exploration_flipped,observed,argmaxes,
        retained:retained.snapshot(),accepted,replaced},history)
}

#[derive(Debug, Clone)]
pub struct ScheduledOutput {
    pub output: DenoiseOutput,
    pub slot_steps: Vec<usize>,
    pub average_steps: f64,
}
#[derive(Debug, Clone)]
pub struct ScheduledPointerOutput {
    pub output: PointerDenoiseOutput,
    pub rounds: Vec<RefinementRound>,
    pub retained: RetainedAnswer,
    pub slot_steps: Vec<usize>,
    pub average_steps: f64,
}

fn valid_slots(plan: &SlotPlan, slots: &SlotTensors) -> Vec<bool> {
    let mut valid = vec![false; slots.batch * slots.slots_per_row];
    debug_assert_eq!(plan.batch(),slots.batch);
    debug_assert_eq!(plan.slots_per_row(),slots.slots_per_row);
    debug_assert_eq!(plan.tokens(),slots.tokens);
    debug_assert_eq!(plan.rows().len(),slots.batch);
    for (row, entries) in plan.rows().iter().enumerate() {
        debug_assert!(entries.len()<=slots.slots_per_row);
        valid[row * slots.slots_per_row..row * slots.slots_per_row + entries.len()].fill(true);
    }
    valid
}

impl AnnotationDenoiser {
    /// Real annotation-only primitive for non-production synthetic relation experiments.
    /// No learned stop or obsolete hand-adaptive policy is applied to this path.
    pub fn run_annotation_with_hooks(&self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache,
        slots: &SlotTensors, schedule: &DenoiseSchedule, relation_prior: Option<&[f32]>,
        mut transform: impl FnMut(&SoftState, StepOutput, &[usize]) -> StepOutput,
        mut observe: impl FnMut(usize)) -> ScheduledOutput {
        self.check_schedule(schedule);
        let device = pairs.pairs.device();let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
        debug_assert_eq!(plan.batch(),b);
        debug_assert_eq!(plan.slots_per_row(),m);
        debug_assert_eq!(plan.tokens(),t);
        let mut state = SoftState::initial(plan, slots, self.labels(), relation_prior, &device);
        let steps = if m == 0 {0} else {schedule.steps};
        let mut last = StepOutput {relation: Tensor::empty([b, 0, self.labels()], &device),
            evidence_start: Tensor::empty([b, 0, t], &device), evidence_end: Tensor::empty([b, 0, t], &device)};
        let indices: Vec<_> = (0..b * m).collect();
        for step in 0..steps {
            let output = self.step(pairs, cache, slots, &state, schedule.slot_chunk);
            let transformed = transform(&state, StepOutput {relation: output.relation.reshape([1, b * m, self.labels()]),
                evidence_start: output.evidence_start.reshape([1, b * m, t]), evidence_end: output.evidence_end.reshape([1, b * m, t])}, &indices);
            let output = StepOutput {relation: transformed.relation.reshape([b, m, self.labels()]),
                evidence_start: transformed.evidence_start.reshape([b, m, t]), evidence_end: transformed.evidence_end.reshape([b, m, t])};
            state = normal_update(&state, &output, schedule);last = output;observe(step + 1);
        }
        let valid = valid_slots(plan, slots);
        ScheduledOutput {output: DenoiseOutput {state, last, steps},
            slot_steps: valid.iter().map(|&real| if real {steps} else {0}).collect(),
            average_steps: if valid.iter().any(|&real| real) {steps as f64} else {0.0}}
    }

    pub fn run_pointer_with_remask_hooks(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,
        slots:&SlotTensors,context:&SourcePointerContext,initial_pointers:Option<&PointerState>,
        schedule:&DenoiseSchedule,relation_prior:Option<&[f32]>,decider:&RefinementDecider,no_relation:usize,
        transform:impl FnMut(&SoftState,StepOutput,&[usize])->StepOutput,observe:impl FnMut(usize))->ScheduledPointerOutput {
        let initial=initial_pointers.cloned().unwrap_or_else(||PointerState::masked(context));
        self.refinement_rollout(plan,pairs,cache,slots,context,initial,schedule,relation_prior,decider,no_relation,None,false,transform,observe)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refinement_rollout(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,
        slots:&SlotTensors,context:&SourcePointerContext,initial_pointers:PointerState,schedule:&DenoiseSchedule,
        relation_prior:Option<&[f32]>,decider:&RefinementDecider,no_relation:usize,exploration_flips:Option<&Tensor<4>>,
        detach_between_steps:bool,mut transform:impl FnMut(&SoftState,StepOutput,&[usize])->StepOutput,
        mut observe:impl FnMut(usize))->ScheduledPointerOutput {
        self.check_schedule(schedule);assert_eq!(schedule.steps,REFINEMENT_ROUNDS);
        let (b,m)=(slots.batch,slots.slots_per_row);let device=pairs.pairs.device();
        if let Some(flips)=exploration_flips {assert_eq!(flips.dims(),[REFINEMENT_ROUNDS-1,b,m,REMASK_FIELDS]);}
        let mut annotations=SoftState::initial(plan,slots,self.labels(),relation_prior,&device);
        let mut pointers=initial_pointers;let mut retained=RetainedAnswer::empty(b,m,self.labels(),&device);
        let mut masked=Tensor::zeros([b,m,REMASK_FIELDS],&device);
        let mut previous=None;let mut rounds=Vec::with_capacity(REFINEMENT_ROUNDS);let mut last=None;
        let indices:Vec<_>=(0..b*m).collect();
        if m>0 {for round in 0..REFINEMENT_ROUNDS {
            let mut output=self.step_pointer_retained(pairs,cache,slots,&annotations,&pointers,context,&retained,&masked,schedule.slot_chunk);
            let t=slots.tokens;
            let transformed=transform(&annotations,StepOutput {relation:output.annotations.relation.reshape([1,b*m,self.labels()]),
                evidence_start:output.annotations.evidence_start.reshape([1,b*m,t]),evidence_end:output.annotations.evidence_end.reshape([1,b*m,t])},&indices);
            output.annotations=StepOutput {relation:transformed.relation.reshape([b,m,self.labels()]),
                evidence_start:transformed.evidence_start.reshape([b,m,t]),evidence_end:transformed.evidence_end.reshape([b,m,t])};
            let flips=exploration_flips.filter(|_|round+1<REFINEMENT_ROUNDS)
                .map(|flips|flips.clone().slice([round..round+1]).reshape([b,m,REMASK_FIELDS]));
            let (readout,history)=refinement_transition(&annotations,&pointers,output,&mut retained,previous.as_ref(),context,
                schedule,decider,no_relation,&slots.slot_valid,round,flips.as_ref(),detach_between_steps);
            annotations=readout.annotations.clone();pointers=readout.pointers.clone();masked=readout.remasked.clone();
            last=Some(readout.output.clone());previous=Some(history);rounds.push(readout);observe(round+1);
        }}
        let steps=rounds.len();let valid=valid_slots(plan,slots);
        ScheduledPointerOutput {output:PointerDenoiseOutput {annotations,pointers,last,steps},rounds,retained,
            slot_steps:valid.iter().map(|&real|if real {steps}else{0}).collect(),
            average_steps:if valid.iter().any(|&real|real) {steps as f64}else{0.0}}
    }
}

#[cfg(test)]
#[path = "diffusion_scheduler_tests.rs"]
mod tests;
