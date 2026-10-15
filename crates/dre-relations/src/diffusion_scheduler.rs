//! Eight-round learned remasking and settlement. No hand confidence or regret policy remains.
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::softmax};
use crate::{AnnotationDenoiser, DenoiseOutput, DocumentCache, PairFeatures, SlotPlan, SlotTensors};
use crate::plan::int;
use crate::pointer::{SourcePointerContext, PointerDenoiseOutput, PointerLogits, PointerState, PointerStepOutput};
use crate::remask::{REMASK_FIELDS, REMASK_FEATURES, REMASK_FACTORS, REFINEMENT_ROUNDS,
    RemaskDecider, RemaskFrame, RemaskOutput, observed_fields};
use crate::sparse_global_attention::SourceBank;
use crate::state::{DenoiseSchedule, EVIDENCE, FIELDS, MASKED_FIELDS, RELATION, SoftState, StepOutput};
use dre_core::project;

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
    /// Post-normal-update and learned-remask annotation state.
    pub annotations: SoftState,
    pub pointers: PointerState,
    pub remask: RemaskOutput,
    /// One only where this round actually ran the denoiser and decider.
    pub active: Tensor<2>,
    /// Effective learned actions, excluding observed fields and inactive/padded slots.
    pub remasked: Tensor<3>,
    pub settled: Tensor<2>,
    /// Exact non-hidden, non-round-embedding inputs to the decider.
    pub features: Tensor<3>,
    pub observed: Tensor<3>,
    /// R, SS token/byte, SE token/byte, OS token/byte, OE token/byte, evidence start/end.
    pub argmaxes: Tensor<3, Int>,
}
impl RefinementRound {
    pub fn slot_view(&self, row: usize, slots: std::ops::Range<usize>) -> Self {
        let [batch,queries]=self.active.dims();
        debug_assert!(row<batch&&slots.start<=slots.end&&slots.end<=queries);
        Self {output: self.output.slot_view(row, slots.clone()),
            annotations: self.annotations.slot_view(row, slots.clone()), pointers: self.pointers.slot_view(row, slots.clone()),
            remask: self.remask.slot_view(row, slots.clone()),
            active: self.active.clone().slice([row..row + 1, slots.clone()]),
            remasked: self.remasked.clone().slice([row..row + 1, slots.clone()]),
            settled: self.settled.clone().slice([row..row + 1, slots.clone()]),
            features: self.features.clone().slice([row..row + 1, slots.clone()]),
            observed: self.observed.clone().slice([row..row + 1, slots.clone()]),
            argmaxes: self.argmaxes.clone().slice([row..row + 1, slots])}
    }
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
    /// Readouts cover the requested horizon; after global exit these are immutable frozen snapshots.
    pub rounds: Vec<RefinementRound>,
    pub slot_steps: Vec<usize>,
    /// First learned settled decision, one-based; None means the hard horizon was reached instead.
    pub settled_rounds: Vec<Option<usize>>,
    pub average_steps: f64,
}

/// Host-produced IDs stay in the original flattened slot axis, never the compact query axis.
fn slot_indices(indices:&[usize],total:usize,device:&Device)->Tensor<1,Int> {
    debug_assert!(indices.iter().all(|&index|index<total&&index<=i32::MAX as usize));
    debug_assert!(indices.windows(2).all(|pair|pair[0]<pair[1]),"slot assignments require unique ordered IDs");
    int(indices.iter().map(|&index|index as i32).collect(),[indices.len()],device)
}

fn gather3(tensor: &Tensor<3>, indices: &Tensor<1, Int>) -> Tensor<3> {
    let [b, m, width] = tensor.dims();
    debug_assert!(indices.dims()[0]<=b*m);
    tensor.clone().reshape([b * m, width]).select(0, indices.clone()).unsqueeze_dim(0)
}
fn assign3(tensor: &Tensor<3>, indices: &Tensor<1, Int>, values: Tensor<3>) -> Tensor<3> {
    let [b, m, width] = tensor.dims();
    let count = indices.dims()[0];
    debug_assert!(count<=b*m);
    debug_assert_eq!(values.dims(),[1,count,width]);
    tensor.clone().reshape([b * m, width])
        .select_assign(0, indices.clone(), values.reshape([count, width]), IndexingUpdateOp::Assign).reshape([b, m, width])
}
fn assign2(tensor: &Tensor<2>, indices: &Tensor<1, Int>, values: Tensor<2>) -> Tensor<2> {
    let [b, m] = tensor.dims();
    assign3(&tensor.clone().reshape([b, m, 1]), indices, values.unsqueeze_dim(2)).reshape([b, m])
}
fn gather_state(state: &SoftState, indices: &Tensor<1, Int>) -> SoftState {
    let count = indices.dims()[0];
    let gather = |tensor: &Tensor<2, Int>| {
        let [b, m] = tensor.dims(); tensor.clone().reshape([b * m]).select(0, indices.clone()).reshape([1, count])
    };
    SoftState {relation: gather3(&state.relation, indices), evidence_start: gather3(&state.evidence_start, indices),
        evidence_end: gather3(&state.evidence_end, indices), visibility: gather3(&state.visibility, indices),
        subject: gather(&state.subject), object: gather(&state.object), step: gather(&state.step)}
}
fn assign_state(state: &SoftState, indices: &Tensor<1, Int>, values: SoftState) -> SoftState {
    let [b, m] = state.step.dims();let count = indices.dims()[0];
    debug_assert_eq!(values.step.dims(),[1,count]);
    SoftState {relation: assign3(&state.relation, indices, values.relation),
        evidence_start: assign3(&state.evidence_start, indices, values.evidence_start),
        evidence_end: assign3(&state.evidence_end, indices, values.evidence_end),
        visibility: assign3(&state.visibility, indices, values.visibility), subject: state.subject.clone(), object: state.object.clone(),
        step: state.step.clone().reshape([b * m]).select_assign(0, indices.clone(), values.step.reshape([count]),
            IndexingUpdateOp::Assign).reshape([b, m])}
}
fn gather_pointers(state: &PointerState, indices: &Tensor<1, Int>) -> PointerState {
    let [b, m, fields] = state.observed_offsets.dims();
    PointerState {token: state.token.each_ref().map(|field| gather3(field, indices)),
        observed_offsets: state.observed_offsets.clone().reshape([b * m, fields]).select(0, indices.clone()).unsqueeze_dim(0),
        visibility: gather3(&state.visibility, indices), observed: gather3(&state.observed, indices)}
}
fn assign_pointers(state: &PointerState, indices: &Tensor<1, Int>, values: PointerState) -> PointerState {
    PointerState {token: std::array::from_fn(|field| assign3(&state.token[field], indices, values.token[field].clone())),
        observed_offsets: state.observed_offsets.clone(), visibility: assign3(&state.visibility, indices, values.visibility),
        observed: state.observed.clone()}
}
fn gather_output(output: &PointerStepOutput, indices: &Tensor<1, Int>) -> PointerStepOutput {
    PointerStepOutput {annotations: StepOutput {relation: gather3(&output.annotations.relation, indices),
        evidence_start: gather3(&output.annotations.evidence_start, indices), evidence_end: gather3(&output.annotations.evidence_end, indices)},
        pointers: PointerLogits {token: output.pointers.token.each_ref().map(|field| gather3(field, indices)),
            byte: output.pointers.byte.each_ref().map(|field| gather3(field, indices)),
            byte_queries: output.pointers.byte_queries.each_ref().map(|field| gather3(field, indices))}, hidden: gather3(&output.hidden, indices)}
}
fn assign_output(last: &PointerStepOutput, indices: &Tensor<1, Int>, values: PointerStepOutput) -> PointerStepOutput {
    PointerStepOutput {annotations: StepOutput {relation: assign3(&last.annotations.relation, indices, values.annotations.relation),
        evidence_start: assign3(&last.annotations.evidence_start, indices, values.annotations.evidence_start),
        evidence_end: assign3(&last.annotations.evidence_end, indices, values.annotations.evidence_end)},
        pointers: PointerLogits {token: std::array::from_fn(|field| assign3(&last.pointers.token[field], indices, values.pointers.token[field].clone())),
            byte: std::array::from_fn(|field| assign3(&last.pointers.byte[field], indices, values.pointers.byte[field].clone())),
            byte_queries: std::array::from_fn(|field| assign3(&last.pointers.byte_queries[field], indices, values.pointers.byte_queries[field].clone()))},
        hidden: assign3(&last.hidden, indices, values.hidden)}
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

    pub fn run_pointer_with_remask_hooks(&self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache,
        slots: &SlotTensors, context: &SourcePointerContext, initial_pointers: Option<&PointerState>,
        schedule: &DenoiseSchedule, relation_prior: Option<&[f32]>, decider: &RemaskDecider, no_relation: usize,
        mut transform: impl FnMut(&SoftState, StepOutput, &[usize]) -> StepOutput,
        mut observe: impl FnMut(usize)) -> ScheduledPointerOutput {
        self.check_schedule(schedule);
        assert_eq!(schedule.steps, REFINEMENT_ROUNDS, "learned refinement uses an eight-round horizon");
        let device = pairs.pairs.device();assert!(!device.is_autodiff(), "learned inference stopping needs an inference device");
        let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
        debug_assert_eq!(pairs.pairs.dims()[..2],[b,m]);
        debug_assert_eq!(context.prior.dims(),[b,m,t+1]);
        debug_assert_eq!(context.none,t);
        debug_assert_eq!(cache.early_bank.key.dims()[0],b);
        debug_assert_eq!(cache.final_bank.key.dims()[0],b);
        debug_assert!(no_relation<self.labels());
        debug_assert!(schedule.steps<=self.step_embedding.weight.dims()[0]);
        let mut annotations = SoftState::initial(plan, slots, self.labels(), relation_prior, &device);
        let mut pointers = initial_pointers.cloned().unwrap_or_else(|| PointerState::masked(context));
        let valid = valid_slots(plan, slots);let mut active = valid.clone();
        let mut slot_steps = vec![0; b * m];let mut settled_rounds = vec![None; b * m];
        let mut last = PointerStepOutput {annotations: StepOutput {relation: Tensor::zeros([b, m, self.labels()], &device),
            evidence_start: Tensor::zeros([b, m, t], &device), evidence_end: Tensor::zeros([b, m, t], &device)},
            pointers: PointerLogits::empty(b, m, context), hidden: Tensor::zeros([b, m, pairs.pairs.dims()[2]], &device)};
        let mut last_remask = RemaskOutput {field_logits: Tensor::zeros([b, m, REMASK_FIELDS], &device),
            settled_logits: Tensor::zeros([b, m], &device)};
        let mut features = Tensor::zeros([b, m, REMASK_FEATURES], &device);
        let observed = observed_fields(&pointers);
        let mut argmaxes = Tensor::<3, Int>::zeros([b, m, REMASK_FACTORS], &device);
        let mut previous: Option<RemaskFrame> = None;
        let (mut keys, mut values) = self.graph.active_cache(b * m, &device);
        let mut rounds = Vec::with_capacity(schedule.steps);let mut executed = 0;
        for round in 0..schedule.steps {
            let active_indices: Vec<_> = active.iter().enumerate().filter_map(|(index, &active)| active.then_some(index)).collect();
            if active_indices.is_empty() {break;}
            // Source reads/graph queries stay compact by row; the learned MLP is one global active-slot call.
            for row in 0..b {
                let row_active: Vec<_> = (row * m..(row + 1) * m).filter(|&index| active[index]).collect();
                if row_active.is_empty() {continue;}
                let indices = slot_indices(&row_active,b*m,&device);
                let compact_state = gather_state(&annotations, &indices);
                let pointer_state = gather_pointers(&pointers, &indices);
                let mut output = self.active_row_step(plan, pairs, cache, slots, &compact_state, row, &row_active,
                    &indices, &mut keys, &mut values, schedule.slot_chunk, &pointer_state, context);
                output.annotations = transform(&annotations, output.annotations, &row_active);
                last = assign_output(&last, &indices, output);
            }
            let indices = slot_indices(&active_indices,b*m,&device);
            let compact_output = gather_output(&last, &indices);
            let compact_pointers = gather_pointers(&pointers, &indices);
            let previous_compact = previous.as_ref().map(|previous| previous.select(&indices));
            let compact_active = Tensor::ones([1, active_indices.len()], &device);
            let evaluated = decider.evaluate_round(&compact_output, &compact_pointers, previous_compact.as_ref(),
                no_relation, context.none, &compact_active, round);
            let frame = evaluated.frame;
            let compact_features = evaluated.features;
            let prediction = evaluated.remask;
            let decisions = evaluated.decisions;
            let compact_state = gather_state(&annotations, &indices);
            let (next, next_pointers) = advance_with_remask(&compact_state, &compact_pointers,
                &compact_output, schedule, &decisions.remasked, &compact_active);
            annotations = assign_state(&annotations, &indices, next);
            pointers = assign_pointers(&pointers, &indices, next_pointers);
            features = assign3(&features, &indices, compact_features);
            last_remask.field_logits = assign3(&last_remask.field_logits, &indices, prediction.field_logits);
            last_remask.settled_logits = assign2(&last_remask.settled_logits, &indices, prediction.settled_logits);
            let round_active = assign2(&Tensor::zeros([b, m], &device), &indices, compact_active);
            let remasked = assign3(&Tensor::zeros([b, m, REMASK_FIELDS], &device), &indices, decisions.remasked);
            let settled = assign2(&Tensor::zeros([b, m], &device), &indices, decisions.settled.clone());
            let history = frame.scatter(previous.as_ref(), &indices, b, m);
            argmaxes = history.argmaxes();
            previous = Some(history);
            let settled_values = decisions.settled.to_data().try_to_vec_as::<f32>().expect("learned settled decisions");
            for (&index, decision) in active_indices.iter().zip(settled_values) {
                slot_steps[index] += 1;
                if decision >= 0.5 {active[index] = false;settled_rounds[index] = Some(round + 1);}
            }
            rounds.push(RefinementRound {output: last.clone(), annotations: annotations.clone(), pointers: pointers.clone(),
                remask: last_remask.clone(), active: round_active, remasked, settled, features: features.clone(),
                observed: observed.clone(), argmaxes: argmaxes.clone()});
            executed += 1;observe(executed);
        }
        // Readout snapshots fill the requested horizon without any neural forward or changed state.
        if executed > 0 {
            while rounds.len() < schedule.steps {
                rounds.push(RefinementRound {output: last.clone(), annotations: annotations.clone(), pointers: pointers.clone(),
                    remask: last_remask.clone(), active: Tensor::zeros([b, m], &device),
                    remasked: Tensor::zeros([b, m, REMASK_FIELDS], &device), settled: Tensor::zeros([b, m], &device),
                    features: features.clone(), observed: observed.clone(), argmaxes: argmaxes.clone()});
            }
        }
        let real = valid.iter().filter(|&&valid| valid).count();
        let average_steps = slot_steps.iter().sum::<usize>() as f64 / real.max(1) as f64;
        ScheduledPointerOutput {output: PointerDenoiseOutput {annotations, pointers,
            last: (executed > 0).then_some(last), steps: executed}, rounds, slot_steps, settled_rounds, average_steps}
    }

    fn active_row_step(&self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, row: usize, active: &[usize], indices: &Tensor<1, Int>, keys: &mut Tensor<3>,
        values: &mut Tensor<3>, chunk: usize, pointers: &PointerState, context: &SourcePointerContext) -> PointerStepOutput {
        let device = pairs.pairs.device();let (b, m, c) = (slots.batch, slots.slots_per_row, active.len());
        debug_assert!(row<b&&c>0&&chunk>0);
        debug_assert!(active.iter().all(|&index|index<b*m&&index/m==row&&plan.slot(row,index%m).is_some()));
        debug_assert_eq!(indices.dims(),[c]);
        debug_assert_eq!(state.step.dims(),[1,c]);
        debug_assert_eq!(pointers.visibility.dims(),[1,c,4]);
        debug_assert_eq!(keys.dims()[0],b*m);
        debug_assert_eq!(values.dims(),keys.dims());
        debug_assert_eq!(slots.pair_entities.dims(),[b*m,2]);
        let mut compact = slots.clone();compact.batch = 1;compact.slots_per_row = c;
        let gather = |tensor: &Tensor<2, Int>| {
            debug_assert_eq!(tensor.dims(),[b,m]);
            tensor.clone().reshape([b * m]).select(0, indices.clone()).reshape([1, c])
        };
        compact.slot_first = gather(&slots.slot_first);compact.slot_last = gather(&slots.slot_last);
        compact.pair_entities = slots.pair_entities.clone().select(0, indices.clone());
        compact.subject_pointer = gather(&slots.subject_pointer);compact.object_pointer = gather(&slots.object_pointer);
        compact.slot_valid = Tensor::ones([1, c], &device);
        let select_bank = |bank: &SourceBank| SourceBank {key: bank.key.clone().slice([row..row + 1]),value: bank.value.clone().slice([row..row + 1])};
        let cache = DocumentCache {early_bank: select_bank(&cache.early_bank),final_bank: select_bank(&cache.final_bank),
            evidence_values: cache.evidence_values.clone().slice([row..row + 1]),
            evidence_start_keys: cache.evidence_start_keys.clone().slice([row..row + 1]),
            evidence_end_keys: cache.evidence_end_keys.clone().slice([row..row + 1])};
        let pairs = PairFeatures {entities: pairs.entities.clone(),pairs: gather3(&pairs.pairs, indices)};
        let context = context.compact(row, indices, active);
        let query = self.queries_pointer(&pairs, &cache, &compact, state, pointers, &context);
        let ranges: Vec<_> = (0..c).step_by(chunk).map(|first| first..(first + chunk).min(c)).collect();
        let early = Tensor::cat(ranges.iter().map(|range| self.sparse_global_attention_1.forward(
            query.clone().slice([0..1, range.clone()]), &cache.early_bank, compact.outside_document(range.clone()))).collect(), 1);
        let mut offsets = vec![0i32];let mut edges = Vec::new();
        for &original in active {
            for &neighbour in plan.neighbors(original) {
                debug_assert!(neighbour<b*m&&neighbour<=i32::MAX as usize&&neighbour/m==row);
                edges.push(neighbour as i32);
            }
            debug_assert!(edges.len()<=i32::MAX as usize);
            offsets.push(edges.len() as i32);
        }
        let edge_count = edges.len();
        debug_assert_eq!(offsets.len(),c+1);
        debug_assert_eq!(offsets.first(),Some(&0));
        debug_assert_eq!(offsets.last().copied(),Some(edge_count as i32));
        debug_assert!(offsets.windows(2).all(|pair|pair[0]<=pair[1]));
        let graph = self.graph.forward_active(early, indices.clone(), int(offsets, [c + 1], &device),int(edges, [edge_count], &device),keys,values);
        let h = pairs.pairs.dims()[2];let mut relation = Vec::with_capacity(ranges.len());
        let mut start = Vec::with_capacity(ranges.len());let mut end = Vec::with_capacity(ranges.len());
        let mut pointer_chunks = Vec::with_capacity(ranges.len());let mut hidden = Vec::with_capacity(ranges.len());
        for range in ranges {
            let outside = compact.outside_document(range.clone());
            let normed = self.head_norm.forward(self.sparse_global_attention_2.forward(
                graph.clone().slice([0..1, range.clone()]), &cache.final_bank, outside.clone()));
            pointer_chunks.push(self.pointer_head.logits(normed.clone(), &context, range));hidden.push(normed.clone());
            relation.push(project(&self.relation_head, normed.clone(), false));
            let boundary = |projection: &burn::nn::Linear, keys: &Tensor<3>| {
                project(projection, normed.clone(), false).matmul(keys.clone().swap_dims(1, 2))
                    .mul_scalar(1.0 / (h as f64).sqrt()).mask_fill(outside.clone(), f32::NEG_INFINITY)
            };
            start.push(boundary(&self.evidence_start_query, &cache.evidence_start_keys));
            end.push(boundary(&self.evidence_end_query, &cache.evidence_end_keys));
        }
        PointerStepOutput {annotations: StepOutput {relation: Tensor::cat(relation, 1),evidence_start: Tensor::cat(start, 1),
            evidence_end: Tensor::cat(end, 1)},pointers: PointerLogits::cat(pointer_chunks),hidden: Tensor::cat(hidden, 1)}
    }
}

#[cfg(test)]
#[path = "diffusion_scheduler_tests.rs"]
mod tests;
