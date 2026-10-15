//! CPU acceptance runs actual query assembly, both source reads, graph oracle, normalization and heads.
use super::*;
use crate::denoiser::AnnotationDenoiserConfig;
use crate::pointer::{POINTER_FIELDS, PointerEndpoint, SourcePointerDocument};
use crate::training::DenoiserTrainingConfig;
use crate::training::query_chain::QueryForwardInputs;
use dre_core::{BatchLayout, DocumentLayout};

struct Fixture {
    model: AnnotationDenoiser,
    plan: SlotPlan,
    slots: SlotTensors,
    pairs: PairFeatures,
    cache: DocumentCache,
    context: SourcePointerContext,
    observed: Vec<[Option<PointerEndpoint>; 4]>,
    schedule: DenoiseSchedule,
}
fn fixture(device: &Device) -> Fixture {
    let layout = DocumentLayout::packed(vec![vec![2, 2], vec![1]], 4);
    let plan = SlotPlan::queries(&layout, &[vec![1, 1], vec![0]]).unwrap();
    let slots = plan.tensors(device);
    let batch = BatchLayout::new(layout, device);
    let model = AnnotationDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_labels(3).with_slot_chunk(1).init(device);
    let source = Tensor::from_data(TensorData::new((0..16).map(|index| (index as f32 * 0.37).sin()).collect::<Vec<_>>(), [2, 4, 2]), device);
    let context = SourcePointerContext::new(&plan, source.clone(), &[
        SourcePointerDocument {row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)]},
        SourcePointerDocument {row: 0, document: 1, first_token: 2, text: "éx", token_offsets: &[(0, 2), (2, 3)]},
        SourcePointerDocument {row: 1, document: 0, first_token: 0, text: "Z", token_offsets: &[(0, 1)]},
    ], model.pointer_head.none.val()).unwrap();
    let cache = model.prepare(source.clone(), source, &batch);
    let pairs = model.source_pairs(&plan);
    let mut observed = vec![[None; 4]; slots.batch * slots.slots_per_row];
    observed[0][0] = Some(PointerEndpoint {token: 0, byte_offset: 0});
    observed[0][2] = Some(PointerEndpoint {token: 1, byte_offset: 0});
    Fixture {model, plan, slots, pairs, cache, context, observed,
        schedule: DenoiseSchedule {steps: REFINEMENT_ROUNDS, eta: 0.5, temperature: 1.0, slot_chunk: 1}}
}
fn head(device: &Device, settled: bool) -> RemaskDecider {
    let mut head = RemaskDecider::new(2, REFINEMENT_ROUNDS, device);
    head.output.weight = burn::module::Param::from_tensor(Tensor::zeros(head.output.weight.val().dims(), device));
    head.output.bias = Some(burn::module::Param::from_tensor(Tensor::from_data(
        TensorData::new(vec![100.0f32, 100.0, -100.0, 100.0, -100.0, 100.0, if settled {100.0} else {-100.0}], [7]), device)));
    head
}
fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
fn bits<const D: usize>(tensor: &Tensor<D>) -> Vec<u32> {host(tensor).into_iter().map(f32::to_bits).collect()}
fn same_output(left: &PointerStepOutput, right: &PointerStepOutput) {
    assert_eq!(bits(&left.hidden), bits(&right.hidden));
    assert_eq!(bits(&left.annotations.relation), bits(&right.annotations.relation));
    assert_eq!(bits(&left.annotations.evidence_start), bits(&right.annotations.evidence_start));
    assert_eq!(bits(&left.annotations.evidence_end), bits(&right.annotations.evidence_end));
    for field in 0..POINTER_FIELDS {
        assert_eq!(bits(&left.pointers.token[field]), bits(&right.pointers.token[field]));
        assert_eq!(bits(&left.pointers.byte[field]), bits(&right.pointers.byte[field]));
        assert_eq!(bits(&left.pointers.byte_queries[field]), bits(&right.pointers.byte_queries[field]));
    }
}
fn same_state(left: &RefinementRound, right: &RefinementRound) {
    same_output(&left.output, &right.output);
    for (left, right) in [(&left.annotations.relation, &right.annotations.relation),
        (&left.annotations.evidence_start, &right.annotations.evidence_start),
        (&left.annotations.evidence_end, &right.annotations.evidence_end),
        (&left.annotations.visibility, &right.annotations.visibility), (&left.pointers.visibility, &right.pointers.visibility)] {
        assert_eq!(bits(left), bits(right));
    }
    assert_eq!(left.annotations.step.to_data(), right.annotations.step.to_data());
    assert_eq!(left.annotations.subject.to_data(), right.annotations.subject.to_data());
    assert_eq!(left.annotations.object.to_data(), right.annotations.object.to_data());
    assert_eq!(left.pointers.observed_offsets.to_data(), right.pointers.observed_offsets.to_data());
    assert_eq!(left.pointers.observed.to_data(), right.pointers.observed.to_data());
    for field in 0..POINTER_FIELDS {assert_eq!(bits(&left.pointers.token[field]), bits(&right.pointers.token[field]));}
    assert_eq!(bits(&left.features), bits(&right.features));
    assert_eq!(bits(&left.observed), bits(&right.observed));
    assert_eq!(bits(&left.remask.field_logits), bits(&right.remask.field_logits));
    assert_eq!(bits(&left.remask.settled_logits), bits(&right.remask.settled_logits));
    assert_eq!(left.argmaxes.to_data(), right.argmaxes.to_data());
}

#[test]
fn exp004_remask_resets_only_chosen_unobserved_fields_and_freezes_padding_cpu() {
    let device = Device::ndarray();let fixture = fixture(&device);
    let annotations = SoftState::initial(&fixture.plan, &fixture.slots, 3, None, &device);
    let pointers = PointerState::initial(&fixture.context, &fixture.observed).unwrap();
    let output = fixture.model.step_pointer(&fixture.pairs, &fixture.cache, &fixture.slots,
        &annotations, &pointers, &fixture.context, 1);
    let decisions = head(&device, false).evaluate_round(&output, &pointers, None, 0,
        fixture.context.none, &fixture.slots.slot_valid, 0);
    let (next, pointer_next) = advance_with_remask(&annotations, &pointers, &output, &fixture.schedule,
        &decisions.decisions.remasked, &fixture.slots.slot_valid);
    let actions = host(&decisions.decisions.remasked);
    assert_eq!(&actions[..6], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(&actions[6..12], &[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    assert!(actions[12..].iter().all(|&value| value == 0.0));
    let visibility = host(&pointer_next.visibility);
    assert_eq!(&visibility[..4], &[1.0, 0.125, 1.0, 0.125]);
    assert_eq!(&visibility[4..8], &[0.0, 0.125, 0.0, 0.125]);
    let rho = host(&next.visibility);
    for real in rho[..8].chunks(FIELDS) {assert_eq!(real[RELATION], 0.0);assert_eq!(real[EVIDENCE], 0.0);}
    assert_eq!(&rho[8..], &host(&annotations.visibility)[8..]);
    assert_eq!(next.step.to_data().try_to_vec_as::<i32>().unwrap(), vec![1, 1, 0, 0]);
    assert_eq!(pointers.observed_offsets.to_data(), pointer_next.observed_offsets.to_data());
    for field in [0, 2] {
        assert_eq!(&host(&pointers.token[field])[..5], &host(&pointer_next.token[field])[..5]);
    }
    for factor in &decisions.frame.factors {assert!(host(factor).iter().all(|value| value.is_finite()));}
}

#[test]
fn exp004_settled_slots_keep_entire_state_hidden_and_masked_outputs_cpu() {
    let device = Device::ndarray();let fixture = fixture(&device);
    let initial = PointerState::initial(&fixture.context, &fixture.observed).unwrap();
    let mut observed_rounds = Vec::new();
    let output = fixture.model.run_pointer_with_remask_hooks(&fixture.plan, &fixture.pairs, &fixture.cache, &fixture.slots,
        &fixture.context, Some(&initial), &fixture.schedule, None, &head(&device, true), 0,
        |_, output, _| output, |round| observed_rounds.push(round));
    assert_eq!(output.output.steps, 1);assert_eq!(observed_rounds, vec![1]);
    assert_eq!(output.slot_steps, vec![1, 1, 0, 0]);
    assert_eq!(output.settled_rounds, vec![Some(1), Some(1), None, None]);
    assert_eq!(output.rounds.len(), REFINEMENT_ROUNDS);
    let first = &output.rounds[0];
    // Both real documents retain actual out-of-document -inf head logits, not arithmetic-masked NaNs.
    let evidence = host(&first.output.annotations.evidence_start);
    assert_eq!(&evidence[2..4], &[f32::NEG_INFINITY; 2]);
    assert_eq!(&evidence[4..6], &[f32::NEG_INFINITY; 2]);
    for round in &output.rounds[1..] {
        same_state(first, round);
        assert!(host(&round.active).iter().all(|&value| value == 0.0));
        assert!(host(&round.remasked).iter().all(|&value| value == 0.0));
        let frame = RemaskFrame::from_output(&round.output, &round.pointers, 0, fixture.context.none, &fixture.slots.slot_valid);
        for factor in &frame.factors {assert!(host(factor).iter().all(|value| value.is_finite()));}
    }
    same_output(output.output.last.as_ref().unwrap(), &first.output);
}

#[test]
fn exp004_training_executes_all_eight_real_network_rounds_despite_settled_cpu() {
    let device = Device::ndarray();let fixture = fixture(&device);
    let refinement = fixture.model.joint_query_forward(QueryForwardInputs {plan: &fixture.plan, slots: &fixture.slots,
        pairs: &fixture.pairs, cache: &fixture.cache, context: &fixture.context, observed: &fixture.observed},
        &fixture.schedule, &DenoiserTrainingConfig::new(), &head(&device, true), 0).unwrap();
    assert_eq!(refinement.rounds.len(), REFINEMENT_ROUNDS);
    for (index, round) in refinement.rounds.iter().enumerate() {
        assert_eq!(host(&round.active), vec![1.0, 1.0, 0.0, 0.0]);
        assert_eq!(host(&round.settled), vec![1.0, 1.0, 0.0, 0.0]);
        assert_eq!(round.annotations.step.to_data().try_to_vec_as::<i32>().unwrap(), vec![(index + 1) as i32, (index + 1) as i32, 0, 0]);
        assert!(host(&round.features).iter().all(|value| value.is_finite()));
        assert_eq!(round.argmaxes.dims(), [2, 2, REMASK_FACTORS]);
        for field in [0, 2] {
            assert_eq!(&host(&round.pointers.token[field])[..5], &host(&refinement.initial_pointers.token[field])[..5]);
        }
    }
    assert_ne!(bits(&refinement.rounds[0].output.hidden), bits(&refinement.rounds[7].output.hidden));
}

#[test]
fn exp004_round_readouts_are_immutable_and_hard_maximum_is_eight_cpu() {
    let device = Device::ndarray();let fixture = fixture(&device);
    let output = fixture.model.run_pointer_with_remask_hooks(&fixture.plan, &fixture.pairs, &fixture.cache, &fixture.slots,
        &fixture.context, None, &fixture.schedule, None, &head(&device, false), 0,
        |_, output, _| output, |_| {});
    assert_eq!(output.output.steps, REFINEMENT_ROUNDS);
    assert_eq!(output.slot_steps, vec![8, 8, 0, 0]);
    assert!(output.settled_rounds.iter().all(Option::is_none));
    let before: Vec<_> = output.rounds.iter().map(|round| (bits(&round.output.hidden), bits(&round.annotations.relation), round.argmaxes.to_data())).collect();
    for round in &output.rounds {
        let _relation_choices = round.output.annotations.relation.clone().argmax(2).to_data();
        let _cached_choices = round.argmaxes.to_data();
        let _field_actions = round.remask.probabilities();
    }
    let after: Vec<_> = output.rounds.iter().map(|round| (bits(&round.output.hidden), bits(&round.annotations.relation), round.argmaxes.to_data())).collect();
    assert_eq!(before, after);
}

#[test]
fn exp004_mixed_settlement_preserves_stopped_slot_during_actual_later_rounds_cpu() {
    let device = Device::ndarray();
    let fixture = fixture(&device);
    let initial = PointerState::initial(&fixture.context, &fixture.observed).unwrap();
    let mut decider = head(&device, false);
    // Route only the supplied subject-start flag through both real 512-wide GELU/LN layers.
    // The other slot has no observed boundary and therefore keeps the negative settled bias.
    let [inputs, width] = decider.mlp.first.weight.val().dims();
    let observed_subject_start = fixture.pairs.pairs.dims()[2] + REMASK_FEATURES - REMASK_FIELDS + 1;
    let mut first = vec![0.0f32; inputs * width];
    first[observed_subject_start * width] = 1.0;
    decider.mlp.first.weight = burn::module::Param::from_tensor(Tensor::from_data(
        TensorData::new(first, [inputs, width]), &device));
    decider.mlp.first.bias = Some(burn::module::Param::from_tensor(Tensor::zeros([width], &device)));
    let mut second = vec![0.0f32; width * width];
    second[0] = 1.0;
    decider.mlp.second.weight = burn::module::Param::from_tensor(Tensor::from_data(
        TensorData::new(second, [width, width]), &device));
    decider.mlp.second.bias = Some(burn::module::Param::from_tensor(Tensor::zeros([width], &device)));
    decider.mlp.first_dropout = burn::nn::DropoutConfig::new(0.0).init();
    decider.mlp.second_dropout = burn::nn::DropoutConfig::new(0.0).init();
    let mut projection = vec![0.0f32; width * (REMASK_FIELDS + 1)];
    projection[REMASK_FIELDS] = 1.0;
    decider.output.weight = burn::module::Param::from_tensor(Tensor::from_data(
        TensorData::new(projection, [width, REMASK_FIELDS + 1]), &device));
    decider.output.bias = Some(burn::module::Param::from_tensor(Tensor::from_data(
        TensorData::new(vec![100.0f32, 100.0, -100.0, 100.0, -100.0, 100.0, -1.0], [7]), &device)));

    let mut executed = Vec::new();
    let result = fixture.model.run_pointer_with_remask_hooks(
        &fixture.plan, &fixture.pairs, &fixture.cache, &fixture.slots, &fixture.context,
        Some(&initial), &fixture.schedule, None, &decider, 0,
        |_, output, _| output, |round| executed.push(round));
    assert_eq!(executed, (1..=REFINEMENT_ROUNDS).collect::<Vec<_>>());
    assert_eq!(result.output.steps, REFINEMENT_ROUNDS);
    assert_eq!(result.rounds.len(), REFINEMENT_ROUNDS);
    assert_eq!(result.slot_steps, vec![1, 8, 0, 0]);
    assert_eq!(result.settled_rounds, vec![Some(1), None, None, None]);

    let stopped = result.rounds[0].slot_view(0, 0..1);
    assert!(host(&stopped.remask.settled_logits)[0] > 0.0);
    assert_eq!(&host(&stopped.output.annotations.evidence_start)[2..4], &[f32::NEG_INFINITY; 2]);
    let active_first = result.rounds[0].slot_view(0, 1..2);
    for (index, round) in result.rounds.iter().enumerate() {
        let current_stopped = round.slot_view(0, 0..1);
        same_state(&stopped, &current_stopped);
        assert_eq!(host(&round.active), if index == 0 {
            vec![1.0, 1.0, 0.0, 0.0]
        } else {
            vec![0.0, 1.0, 0.0, 0.0]
        });
        assert_eq!(round.annotations.step.to_data().try_to_vec_as::<i32>().unwrap(),
            vec![1, (index + 1) as i32, 0, 0]);
        assert!(host(&round.remask.settled_logits)[1] < 0.0);
        if index > 0 {
            assert_eq!(host(&current_stopped.active), vec![0.0]);
            assert_eq!(host(&current_stopped.remasked), vec![0.0; REMASK_FIELDS]);
            let current_active = round.slot_view(0, 1..2);
            assert_ne!(bits(&active_first.pointers.visibility), bits(&current_active.pointers.visibility));
            assert_eq!(host(&current_active.pointers.visibility)[1], (index + 1) as f32 / 8.0);
            assert_eq!(host(&current_active.pointers.visibility)[3], (index + 1) as f32 / 8.0);
        }
        let frame = RemaskFrame::from_output(&round.output, &round.pointers, 0,
            fixture.context.none, &fixture.slots.slot_valid);
        for factor in &frame.factors {
            assert!(host(factor).iter().all(|value| value.is_finite()));
        }
    }
    same_output(&stopped.output, &result.output.last.as_ref().unwrap().slot_view(0, 0..1));
}

#[test]
fn exp004_normal_update_eta_endpoints_ignore_unused_nan_operands_and_gradients_cpu() {
    let device=Device::ndarray().autodiff();
    for eta in [0.0,1.0] {
        let old=Tensor::<3>::from_data(TensorData::new(
            if eta==1.0 {vec![f32::NAN;3]}else{vec![0.2f32,0.3,0.5]},[1,1,3]),&device).require_grad();
        let logits=Tensor::<3>::from_data(TensorData::new(
            if eta==0.0 {vec![f32::NAN;3]}else{vec![0.2f32,-0.3,0.7]},[1,1,3]),&device).require_grad();
        let schedule=DenoiseSchedule {steps:REFINEMENT_ROUNDS,eta,temperature:1.0,slot_chunk:1};
        let rho=Tensor::zeros([1,1,1],&device);
        let (next,_)=normal_field(&old,&logits,&rho,&schedule);
        assert!(host(&next).iter().all(|value|value.is_finite()));
        assert!((host(&next).iter().sum::<f32>()-1.0).abs()<1e-6);
        let gradients=next.slice([0..1,0..1,0..1]).sum().backward();
        let used=if eta==0.0 {
            assert!(logits.grad(&gradients).is_none());old.grad(&gradients).unwrap()
        }else{
            assert!(old.grad(&gradients).is_none());logits.grad(&gradients).unwrap()
        };
        assert!(host(&used).iter().all(|value|value.is_finite()));
        assert!(host(&used).iter().any(|value|value.abs()>1e-8));
    }
}
