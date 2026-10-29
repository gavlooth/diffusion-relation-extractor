use super::*;
use crate::triplet_influence::{evaluate_influence, MINIMUM_INFLUENCE};
use dre_core::DocumentLayout;

fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap()
}
fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite() && b.is_finite() { assert!((a - b).abs() <= tolerance * (1.0 + b.abs()), "{index}: {a} != {b}"); }
        else { assert_eq!(a, b, "{index}"); }
    }
}
fn matrix(values: &[f32], rows: usize, columns: usize, device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values.to_vec(), [rows, columns]), device)
}
fn tiny_head(device: &Device) -> TripletDenoiser {
    TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(device)
}
fn layout(device: &Device) -> (BatchLayout, SlotPlan) {
    let host = DocumentLayout::one_document_per_row(&[2], 2);
    let plan = SlotPlan::queries(&host, &[vec![2]]).unwrap();
    (BatchLayout::new(host, device), plan)
}
fn source(head: &TripletDenoiser, layout: &BatchLayout, plan: &SlotPlan, device: &Device)
    -> (TripletSourceCache, SourcePointerContext) {
    let features = float(vec![-1.0, 0.2, 1.0, -0.3], [1, 2, 2], device);
    let context = SourcePointerContext::new(plan, features.clone(), &[
        crate::pointer::SourcePointerDocument { row: 0, document: 0, first_token: 0,
            text: "aéx", token_offsets: &[(0, 3), (3, 4)] },
    ], head.pointer_head.none.val()).unwrap();
    (head.prepare(features.clone(), features, layout), context)
}
fn draw(which: usize, relation: usize, probability: f64) -> TripletCandidate {
    let (subject, tokens, byte_offsets) = match which {
        0 => (RawSpan { start: 0, end: 1 }, [0, 0, 1, 1], [0, 1, 0, 1]),
        1 => (RawSpan { start: 1, end: 3 }, [0, 0, 1, 1], [1, 3, 0, 1]),
        2 => (RawSpan { start: 3, end: 4 }, [1, 1, 1, 1], [0, 1, 0, 1]),
        _ => unreachable!(),
    };
    TripletCandidate { value: TripletValue::Fact { subject, relation, object: RawSpan { start: 3, end: 4 } },
        tokens, byte_offsets, probability }
}

#[test]
fn tensor_slerp_values_match_scalar_geometry_in_regular_and_edge_cases_cpu() {
    let device = Device::ndarray();
    for (left, right, fraction) in [
        (vec![2.0, 0.0, 0.0], vec![0.0, 4.0, 0.0], 0.5),
        (vec![2.0, 0.0, 0.0], vec![5.0, 0.0, 0.0], 0.4),
        (vec![2.0, 0.0, 0.0], vec![-2.0, 0.0, 0.0], 0.5),
        (vec![0.0, 0.0, 0.0], vec![2.0, 0.0, 0.0], 0.25),
        (vec![2.0, 0.0, 0.0], vec![0.0, 0.0, 0.0], 0.25),
        (vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0], 0.25),
        (vec![1.0, 0.0, 0.0], vec![1.0, 1e-6, 0.0], 0.5),
    ] {
        let actual = tensor_slerp(matrix(&left, 1, 3, &device), matrix(&right, 1, 3, &device),
            matrix(&[fraction as f32], 1, 1, &device), 0);
        let expected = crate::triplet::slerp(&left, &right, fraction, 0).unwrap();
        close(&host(&actual), &expected, 3e-5);
    }
}

#[test]
fn tensor_slerp_embedding_and_confidence_gradients_match_finite_differences_cpu() {
    let device = Device::ndarray().autodiff();
    let left_values = [0.7, -0.3, 1.2]; let right_values = [-0.4, 0.9, 0.6]; let fraction_value = 0.37;
    let left = matrix(&left_values, 1, 3, &device).require_grad();
    let right = matrix(&right_values, 1, 3, &device).require_grad();
    let fraction = matrix(&[fraction_value], 1, 1, &device).require_grad();
    let coefficients = matrix(&[0.2, -0.7, 1.1], 1, 3, &device);
    let loss = (tensor_slerp(left.clone(), right.clone(), fraction.clone(), 2) * coefficients).sum();
    let gradients = loss.backward();
    let mut actual = host(&left.grad(&gradients).expect("left tuple embedding gradient"));
    actual.extend(host(&right.grad(&gradients).expect("right tuple embedding gradient")));
    actual.extend(host(&fraction.grad(&gradients).expect("learned confidence gradient")));
    assert!(actual.iter().all(|value| value.is_finite()));
    assert!(actual.iter().any(|value| value.abs() > 1e-4));
    let plain = Device::ndarray();
    let objective = |values: &[f32]| -> f32 {
        let output = tensor_slerp(matrix(&values[..3], 1, 3, &plain), matrix(&values[3..6], 1, 3, &plain),
            matrix(&values[6..7], 1, 1, &plain), 2);
        (output * matrix(&[0.2, -0.7, 1.1], 1, 3, &plain)).sum().into_scalar()
    };
    let base = [left_values[0], left_values[1], left_values[2], right_values[0], right_values[1], right_values[2], fraction_value];
    let expected: Vec<_> = (0..base.len()).map(|index| {
        let mut plus = base; let mut minus = base; plus[index] += 1e-3; minus[index] -= 1e-3;
        (objective(&plus) - objective(&minus)) / 2e-3
    }).collect();
    close(&actual, &expected, 3e-3);
    assert!(actual[6].abs() > 1e-4, "confidence must remain attached");
}

#[test]
fn tensor_slerp_edge_branches_have_finite_gradients_cpu() {
    let device = Device::ndarray().autodiff();
    for (a, b) in [([0.0, 0.0], [0.0, 0.0]), ([0.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [0.0, 0.0]), ([1.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [-1.0, 0.0])] {
        let left = matrix(&a, 1, 2, &device).require_grad(); let right = matrix(&b, 1, 2, &device).require_grad();
        let fraction = matrix(&[0.41], 1, 1, &device).require_grad();
        let value = tensor_slerp(left.clone(), right.clone(), fraction.clone(), 0);
        assert!(host(&value).iter().all(|value| value.is_finite()));
        let gradients = (value * matrix(&[0.3, -0.8], 1, 2, &device)).sum().backward();
        for gradient in [left.grad(&gradients), right.grad(&gradients), fraction.grad(&gradients)] {
            assert!(host(&gradient.expect("edge branch gradient")).iter().all(|value| value.is_finite()));
        }
    }
}

fn controlled_tuple_encoder(head: &mut TripletDenoiser, device: &Device) {
    let mut span_weight = vec![0.0; 14 * 2]; span_weight[0] = 1.0;
    head.span_input.weight = Param::from_tensor(matrix(&span_weight, 14, 2, device));
    head.span_input.bias = Some(Param::from_tensor(Tensor::zeros([2], device)));
    let mut tuple_weight = vec![0.0; 18 * 2]; tuple_weight[0] = 1.0; tuple_weight[2 * 2] = 1.0;
    head.tuple_input.weight = Param::from_tensor(matrix(&tuple_weight, 18, 2, device));
    head.tuple_input.bias = Some(Param::from_tensor(Tensor::zeros([2], device)));
    head.relation_labels = Param::from_tensor(matrix(&[-1.0, 0.0, 1.0, 0.0, 0.0, 0.0], 3, 2, device));
}

#[test]
fn nonlinear_whole_tuple_feedback_distinguishes_equal_field_marginals_cpu() {
    let device = Device::ndarray().autodiff(); let mut head = tiny_head(&device);
    controlled_tuple_encoder(&mut head, &device);
    let (layout, plan) = layout(&device); let (cache, context) = source(&head, &layout, &plan, &device);
    // Distributions (A,R0)/(B,R1) versus (A,R1)/(B,R0): identical
    // subject/object/relation marginals, different whole-tuple correlation.
    let a0 = draw(0, 0, 0.5); let b1 = draw(2, 1, 0.5);
    let a1 = draw(0, 1, 0.5); let b0 = draw(2, 0, 0.5);
    let slot = Tensor::zeros([1, 2], &device);
    let correlated = (head.tuple_embedding(&cache, &context, 0, 0, &a0, slot.clone(), 2)
        + head.tuple_embedding(&cache, &context, 0, 0, &b1, slot.clone(), 2)) * 0.5;
    let anticorrelated = (head.tuple_embedding(&cache, &context, 0, 0, &a1, slot.clone(), 2)
        + head.tuple_embedding(&cache, &context, 0, 0, &b0, slot, 2)) * 0.5;
    let difference = correlated - anticorrelated;
    assert!(host(&difference).iter().any(|value| value.abs() > 0.05));
    let gradients = difference.square().sum().backward();
    for gradient in [head.tuple_input.weight.val().grad(&gradients), head.span_input.weight.val().grad(&gradients),
        head.relation_labels.val().grad(&gradients)] {
        assert!(host(&gradient.expect("nonlinear tuple score gradient")).iter().any(|value| value.is_finite() && value.abs() > 1e-6));
    }
}

#[test]
fn batched_tuple_encoder_matches_candidate_oracle_cpu() {
    let device = Device::ndarray(); let head = tiny_head(&device);
    let (layout, plan) = layout(&device); let (cache, context) = source(&head, &layout, &plan, &device);
    let hidden = float(vec![0.3, 0.1, 0.7, -0.2], [1, 2, 2], &device);
    let entries = vec![(0usize, draw(0, 0, 0.4)), (1, draw(2, 1, 0.3)), (0, draw(1, 1, 0.2)),
        (1, TripletCandidate { value: TripletValue::Empty, tokens: [0; 4], byte_offsets: [0; 4], probability: 0.1 })];
    let actual = head.tuple_embeddings(&cache, &context, &hidden, &entries, 2);
    let expected = Tensor::cat(entries.iter().map(|(owner, candidate)| head.tuple_embedding(&cache, &context, 0, *owner,
        candidate, hidden.clone().slice([0..1, *owner..*owner + 1]).reshape([1, 2]), 2)).collect(), 0);
    close(&host(&actual), &host(&expected), 2e-5);
}

#[test]
fn sparse_byte_feedback_matches_fp64_token_times_offset_enumeration_cpu() {
    let device = Device::ndarray(); device.seed(8812); let head = tiny_head(&device);
    let (layout, plan) = layout(&device); let (cache, context) = source(&head, &layout, &plan, &device);
    let slots = plan.tensors(&device); let domains = RelationDomains::all(&plan, 3, 2, &device);
    let initial = head.initial_state(&plan, 2);
    let base = head.round(&plan, &slots, &cache, &context, &domains, &initial, None).unwrap();
    let mut state = initial.clone();
    state.feedback[0] = TripletFeedback::from_candidates(&[draw(0, 0, 0.35), draw(1, 1, 0.25), draw(2, 1, 0.2),
        TripletCandidate { value: TripletValue::Empty, tokens: [0; 4], byte_offsets: [0; 4], probability: 0.1 }], 8).unwrap();
    let mut weighted = head.round(&plan, &slots, &cache, &context, &domains, &state, None).unwrap();
    close(&host(&weighted.hidden), &host(&base.hidden), 1e-6); // Initial tuple residual is exactly zero.
    let factors = weighted.feedback_weights(&state, 3).unwrap();
    let token_prior = [0.2, 0.3, 0.5]; let width = context.none + 1;
    assert_eq!(width, token_prior.len());
    for field in 0..4 {
        let effective = host(factors[field + 1].as_ref().unwrap());
        let evidence = &weighted.byte_evidence[0][field];
        let mut base_bytes = Vec::new(); let mut changed_bytes = Vec::new();
        let mut raw = Vec::new(); let mut direct_effective = Vec::new(); let mut total = 0.0;
        for token in 0..width {
            let before = host(&base.byte_log_distribution(0, field, token));
            let after = host(&weighted.byte_log_distribution(0, field, token));
            let mut mass = 0.0;
            for byte in 0..context.byte_classes {
                let likelihood = evidence.weights.get(&(token, byte)).copied().unwrap_or(evidence.baseline);
                assert!(likelihood >= FEEDBACK_FLOOR && likelihood <= 1.0);
                let probability = f64::from(before[byte]).exp();
                let joint = token_prior[token] * probability * likelihood;
                raw.push(joint); total += joint; mass += probability * likelihood;
            }
            assert!(mass > 0.0);
            assert!((f64::from(effective[token]).exp() - mass).abs() < 2e-6);
            direct_effective.push(mass); base_bytes.push(before); changed_bytes.push(after);
        }
        let factored_total: f64 = token_prior.iter().zip(&direct_effective).map(|(p, mass)| p * mass).sum();
        assert!((factored_total - total).abs() < 1e-12);
        for token in 0..width { for byte in 0..context.byte_classes {
            let oracle = raw[token * context.byte_classes + byte] / total;
            let actual = token_prior[token] * f64::from(effective[token]).exp() / factored_total
                * f64::from(changed_bytes[token][byte]).exp();
            assert!((actual - oracle).abs() < 3e-6, "field {field}, token {token}, byte {byte}: {actual} != {oracle}");
            if base_bytes[token][byte].is_finite() {
                assert!(oracle > 0.0 && actual > 0.0, "unretained legal raw values must keep support");
            } else { assert_eq!(actual, 0.0, "soft evidence cannot legalize invalid UTF-8 offsets"); }
        }}
        assert!(effective[width..].iter().all(|value| value.abs() < 1e-7), "other slot has no byte evidence");
    }
}

#[test]
fn physical_slot_permutation_preserves_feedback_conditioned_predictions_and_draws_cpu() {
    let device = Device::ndarray(); device.seed(54321); let mut head = tiny_head(&device);
    head.tuple_output.weight = Param::from_tensor(matrix(&[0.1, 0.0, 0.0, 0.1], 2, 2, &device));
    head.root_output.weight = Param::from_tensor(matrix(&[0.1, 0.2, -0.3, 0.1], 2, 2, &device));
    let (layout, plan) = layout(&device); let (cache, context) = source(&head, &layout, &plan, &device);
    let slots = plan.tensors(&device); let domains = RelationDomains::all(&plan, 3, 2, &device);
    let mut state = head.initial_state(&plan, 2); state.round = 3; state.document_keys = vec![vec![771]];
    state.feedback = vec![TripletFeedback::from_candidates(&[draw(0, 0, 0.4), draw(2, 1, 0.3)], 8).unwrap(),
        TripletFeedback::from_candidates(&[draw(1, 1, 0.6)], 8).unwrap()];
    state.chosen = vec![Some(draw(0, 0, 0.4)), Some(draw(1, 1, 0.6))]; state.hard_visible = vec![true, false];
    state.field_entropy = vec![[0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, 1.0]];
    let permuted = plan.permute_slots(&[vec![1, 0]]).unwrap();
    let (other_cache, other_context) = source(&head, &layout, &permuted, &device);
    let other_slots = permuted.tensors(&device); let other_domains = RelationDomains::all(&permuted, 3, 2, &device);
    let mut other = state.clone();
    other.feedback.swap(0, 1); other.chosen.swap(0, 1); other.hard_visible.swap(0, 1);
    other.logical_ids.swap(0, 1); other.field_entropy.swap(0, 1);
    let round = head.round(&plan, &slots, &cache, &context, &domains, &state, None).unwrap();
    let other_round = head.round(&permuted, &other_slots, &other_cache, &other_context, &other_domains, &other, None).unwrap();
    for (a, b) in [(&round.hidden, &other_round.hidden), (&round.relation_logits, &other_round.relation_logits)] {
        let width = a.dims()[2]; let expected = host(a); let actual = host(b);
        close(&actual[..width], &expected[width..], 3e-5); close(&actual[width..], &expected[..width], 3e-5);
    }
    let (relation, _) = round.circuit.prepared(&round.supplied).conditional_log_marginals(false);
    let (other_relation, _) = other_round.circuit.prepared(&other_round.supplied).conditional_log_marginals(false);
    close(&host(&other_relation)[..3], &host(&relation)[3..], 5e-5);
    close(&host(&other_relation)[3..], &host(&relation)[..3], 5e-5);
    head.advance(&round, &context, &mut state, 19, 3).unwrap();
    head.advance(&other_round, &other_context, &mut other, 19, 3).unwrap();
    for q in 0..2 {
        for field in 0..5 { assert!((state.field_entropy[q][field] - other.field_entropy[1 - q][field]).abs() < 5e-5); }
        assert_eq!(state.chosen[q].map(|candidate| candidate.value), other.chosen[1 - q].map(|candidate| candidate.value));
        let a = &state.feedback[q]; let b = &other.feedback[1 - q];
        assert_eq!(a.candidates.iter().map(|candidate| candidate.value).collect::<Vec<_>>(),
            b.candidates.iter().map(|candidate| candidate.value).collect::<Vec<_>>());
        for (a, b) in a.candidates.iter().zip(&b.candidates) { assert!((a.probability - b.probability).abs() < 5e-5); }
    }
}

fn correlated_gold(label: usize, device: &Device) -> JointGoldEvents {
    JointGoldEvents::from_host(vec![0, 1], vec![label as i64, 0, 0, 0, 0, label as i64, 0, 0, 0, 0],
        vec![0, 1], [true, false, false, false, false].repeat(2), 2, device)
}
fn trainable_root_fixture(head: &mut TripletDenoiser, device: &Device) {
    // Strong state-specific relation emissions make a small real training gate
    // meaningful; all new root-output residuals still start at exactly zero.
    head.joint_circuit.relation_table = Param::from_tensor(matrix(&[3.0, -3.0, -3.0, 3.0, -4.0, -4.0], 3, 2, device));
    head.relation_head.weight = Param::from_tensor(Tensor::zeros([2, 3], device));
    head.relation_head.bias = Some(Param::from_tensor(Tensor::from_floats([0.0, 0.0, -5.0], device)));
    let mut root_input = vec![0.0; (4 + DOCUMENT_STATES) * 2];
    for z in 0..DOCUMENT_STATES {
        root_input[(4 + z) * 2] = (if z < DOCUMENT_STATES / 2 { 3.0 } else { -1.0 }) / (1.0 + z as f32 / DOCUMENT_STATES as f32);
    }
    head.root_input.weight = Param::from_tensor(matrix(&root_input, 4 + DOCUMENT_STATES, 2, device));
    head.root_input.bias = Some(Param::from_tensor(Tensor::zeros([2], device)));
    head.root_output.weight = Param::from_tensor(Tensor::zeros([2, 2], device));
    head.root_output.bias = Some(Param::from_tensor(Tensor::zeros([2], device)));
}
fn mean_training_nll(head: &TripletDenoiser, layout: &BatchLayout, plan: &SlotPlan, device: &Device) -> f64 {
    let (cache, context) = source(head, layout, plan, device); let slots = plan.tensors(device);
    let domains = RelationDomains::all(plan, 3, 2, device); let state = head.initial_state(plan, 2);
    let round = head.round(plan, &slots, &cache, &context, &domains, &state, None).unwrap();
    let empty_bytes = vec![Vec::new(); 2];
    let a: f32 = round.document_raw_event_nll(&correlated_gold(0, device), &empty_bytes).mean().inner().into_scalar();
    let b: f32 = round.document_raw_event_nll(&correlated_gold(1, device), &empty_bytes).mean().inner().into_scalar();
    f64::from(a + b) * 0.5
}

#[test]
fn actually_trained_root_passes_frozen_cross_slot_influence_gate_cpu() {
    let device = Device::ndarray().autodiff(); device.seed(20261101);
    let mut head = tiny_head(&device); trainable_root_fixture(&mut head, &device);
    let (layout, plan) = layout(&device); let initial_nll = mean_training_nll(&head, &layout, &plan, &device);
    let slots = plan.tensors(&device); let domains = RelationDomains::all(&plan, 3, 2, &device);
    let state = head.initial_state(&plan, 2); let empty_bytes = vec![Vec::new(); 2];
    for step in 0..48 {
        // Real SGD on alternating correlated examples. No delta is manually
        // installed, no neural logits/source features are updated, no fake run.
        let (cache, context) = source(&head, &layout, &plan, &device);
        let round = head.round(&plan, &slots, &cache, &context, &domains, &state, None).unwrap();
        let loss = round.document_raw_event_nll(&correlated_gold(step % 2, &device), &empty_bytes).mean();
        let value: f32 = loss.clone().inner().into_scalar(); assert!(value.is_finite());
        let gradients = loss.backward();
        let weight = head.root_output.weight.val(); let bias = head.root_output.bias.as_ref().unwrap().val();
        let dw = weight.grad(&gradients).expect("actual root coupling gradient");
        let db = bias.grad(&gradients).expect("actual root bias gradient");
        assert!(host(&dw).iter().all(|value| value.is_finite()));
        head.root_output.weight = Param::from_tensor((weight - dw * 0.5).detach().require_grad());
        head.root_output.bias = Some(Param::from_tensor((bias - db * 0.5).detach().require_grad()));
    }
    let final_nll = mean_training_nll(&head, &layout, &plan, &device);
    let (cache, context) = source(&head, &layout, &plan, &device);
    let round = head.round(&plan, &slots, &cache, &context, &domains, &state, None).unwrap();
    let frozen = round.circuit.detach(); let zero = frozen.zero_coupling();
    let intervention = [Some(float(vec![0.0, 0.0, 0.0, -2.0, 0.0, 0.0], [1, 2, 3], &device)), None, None, None, None];
    let mut report = evaluate_influence(&frozen, &zero, &round.supplied, &intervention,
        &[vec![vec![0, 1]]], MINIMUM_INFLUENCE).unwrap();
    let zero_a: f32 = zero.joint_event_nll_with_log_factors(&correlated_gold(0, &device), &round.supplied,
        &Tensor::zeros([2], &device)).mean().inner().into_scalar();
    let zero_b: f32 = zero.joint_event_nll_with_log_factors(&correlated_gold(1, &device), &round.supplied,
        &Tensor::zeros([2], &device)).mean().inner().into_scalar();
    report.training_nll_before = Some(initial_nll); report.training_nll_after = Some(final_nll);
    report.frozen_zero_coupling_nll = Some(f64::from(zero_a + zero_b) * 0.5);
    eprintln!("{}", serde_json::json!({"kind":"trained_triplet_influence_gate","updates":48,"report":report}));
    assert!(report.passed, "actual trained coupling must pass the predeclared frozen-feature gate");
    assert!(report.maximum_cross_slot_tv > 1e-3, "selected examples require meaningful influence, not oracle noise");
    assert!(report.maximum_zero_coupling_tv < MINIMUM_INFLUENCE);
    assert!(final_nll < initial_nll - 1e-3, "report likelihood gain from actual training, not just nonzero parameters");
    let control = evaluate_influence(&zero, &zero, &round.supplied, &intervention,
        &[vec![vec![0, 1]]], MINIMUM_INFLUENCE).unwrap();
    assert!(!control.passed, "zero-init independent head must not pass a joint-use gate");
}

#[test]
fn influence_gate_rejects_noops_invalid_support_and_ambiguous_attribution_cpu() {
    let device = Device::ndarray(); let head = tiny_head(&device);
    let (layout, plan) = layout(&device); let (cache, context) = source(&head, &layout, &plan, &device);
    let slots = plan.tensors(&device); let domains = RelationDomains::all(&plan, 3, 2, &device);
    let state = head.initial_state(&plan, 2);
    let round = head.round(&plan, &slots, &cache, &context, &domains, &state, None).unwrap();
    let frozen = round.circuit.detach(); let zero = frozen.zero_coupling();
    let mapping = [vec![vec![0, 1]]];
    let none = std::array::from_fn(|_| None);
    let noop = evaluate_influence(&frozen, &zero, &round.supplied, &none, &mapping, MINIMUM_INFLUENCE).unwrap();
    assert!(!noop.passed && noop.documents.is_empty());
    let constant = [Some(float(vec![0.0, 0.0, 0.0, -0.7, -0.7, -0.7], [1, 2, 3], &device)), None, None, None, None];
    let report = evaluate_influence(&frozen, &zero, &round.supplied, &constant, &mapping, MINIMUM_INFLUENCE).unwrap();
    assert!(!report.passed && report.maximum_cross_slot_tv < MINIMUM_INFLUENCE);
    assert!(evaluate_influence(&frozen, &zero, &round.supplied, &constant, &mapping, 1e-7).is_err());
    let ambiguous = [Some(float(vec![-1.0, 0.0, 0.0, -1.0, 0.0, 0.0], [1, 2, 3], &device)), None, None, None, None];
    assert!(evaluate_influence(&frozen, &zero, &round.supplied, &ambiguous, &mapping, MINIMUM_INFLUENCE).is_err());
    let hard_zero = [Some(float(vec![0.0, 0.0, 0.0, f32::NEG_INFINITY, 0.0, 0.0], [1, 2, 3], &device)), None, None, None, None];
    assert!(evaluate_influence(&frozen, &zero, &round.supplied, &hard_zero, &mapping, MINIMUM_INFLUENCE).is_err());
    assert!(evaluate_influence(&frozen, &zero, &round.supplied, &constant, &[vec![vec![0]]], MINIMUM_INFLUENCE).is_err());
}
