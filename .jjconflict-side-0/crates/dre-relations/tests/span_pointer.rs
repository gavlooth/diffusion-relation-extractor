//! EXP-004 CPU acceptance: source-query counts, four token heads, and exact UTF-8 byte endpoints.
use burn::prelude::*;
use burn::module::Param;
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::{AnnotationDenoiserConfig, PointerEndpoint, PointerHead, PointerState,
    PointerTargets, SlotPlan, SourcePointerContext, SourcePointerDocument, SourceQueryConfig};
use dre_relations::pointer::{OBJECT_END, POINTER_FIELDS, SUBJECT_END};

fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}
fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap()
}
fn endpoint(token: usize, byte_offset: usize) -> PointerEndpoint { PointerEndpoint {token, byte_offset} }
fn softmax64(values: &[f64]) -> Vec<f64> {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = values.iter().map(|&value| (value - max).exp()).sum();
    values.iter().map(|&value| (value - max).exp() / total).collect()
}
fn close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        if !expected.is_finite() { assert_eq!(f64::from(actual), expected); }
        else { assert!((f64::from(actual) - expected).abs() < 2e-5 + 2e-4 * expected.abs(), "{actual} != {expected}"); }
    }
}
fn fixture_documents() -> [SourcePointerDocument<'static>; 3] {
    [
        SourcePointerDocument {row: 0, document: 0, first_token: 0, text: "Aé🙂Z", token_offsets: &[(0, 1), (1, 1), (1, 3), (3, 7), (7, 8)]},
        SourcePointerDocument {row: 0, document: 1, first_token: 5, text: "李e\u{301}!", token_offsets: &[(0, 3), (3, 6), (6, 7)]},
        SourcePointerDocument {row: 1, document: 0, first_token: 0, text: "α x", token_offsets: &[(0, 2), (2, 4)]},
    ]
}

fn fixture(device: &Device) -> (SlotPlan, BatchLayout, SourcePointerContext, PointerHead) {
    let layout = DocumentLayout::packed(vec![vec![5, 3], vec![2]], 10);
    let plan = SlotPlan::queries(&layout, &[vec![2, 1], vec![1]]).unwrap();
    let head = PointerHead::new(4, device);
    let features = tensor((0..80).map(|i| (i as f32 - 23.25) / 41.0).collect(), [2, 10, 4], device);
    let context = SourcePointerContext::new(&plan, features, &fixture_documents(), head.none.val()).unwrap();
    (plan, BatchLayout::new(layout, device), context, head)
}
fn boundary_choices(head:&PointerHead,context:&SourcePointerContext,state:&PointerState,logits:&dre_relations::PointerLogits)
    ->dre_relations::boundary_pair::BoundaryPairOutput {
    let [batch,queries,_]=state.token[0].dims();
    let hidden=context.h_final.dims()[2];
    let device=context.h_final.device();
    let step=dre_relations::PointerStepOutput {
        annotations:dre_relations::StepOutput {
            relation:Tensor::zeros([batch,queries,1],&device),
            evidence_start:Tensor::zeros([batch,queries,context.none],&device),
            evidence_end:Tensor::zeros([batch,queries,context.none],&device),
        },
        pointers:logits.clone(),hidden:Tensor::zeros([batch,queries,hidden],&device),
    };
    let scorer=dre_relations::boundary_pair::BoundaryPairScorer::new(hidden,&device);
    let conditional_tokens=std::array::from_fn(|field|burn::tensor::activation::log_softmax(logits.token[field].clone(),2));
    let candidates=scorer.candidates(head,context,state,&step,&conditional_tokens,None);
    if candidates.scored_roles.is_empty() {candidates.fixed_output()}
    else {scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()])}
}

#[test]
fn exp004_query_formula_and_entity_independent_plan_cpu() {
    let config = SourceQueryConfig::new();
    assert_eq!([512, 2048, 4096].map(|tokens| config.count(tokens)), [177, 707, 1413]);
    assert!(config.count(10_000) > config.count(4096));
    assert_eq!(SourceQueryConfig::new().with_minimum(2).with_density_numerator(7).with_density_denominator(3).count(5), 12);
    assert!(SourceQueryConfig::new().with_density_denominator(0).validate().is_err());
    let device = Device::ndarray();
    let (plan, _, _, _) = fixture(&device);
    assert!(plan.is_source_query_plan());
    assert_eq!((plan.entity_count(), plan.mention_count(), plan.slot_count()), (0, 0, 4));
    assert_eq!(plan.neighbors(0), &[0]);
    assert_eq!(plan.neighbors(1), &[1], "unknown endpoints do not denote a shared entity");
    assert_eq!(plan.neighbors(2), &[2]);
    assert_eq!(plan.neighbors(3), &[3]);
    assert!(plan.rows().iter().flatten().all(|slot| slot.subject == usize::MAX && slot.object == usize::MAX));
    let denoiser = AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let pairs = denoiser.source_pairs(&plan);
    assert_eq!(pairs.entities.dims(), [0, 4]);
    let values = host(&pairs.pairs);
    assert_eq!(&values[0..4], &values[8..12], "query IDs restart independently for each document");
    assert_ne!(&values[0..4], &values[4..8]);
    assert!(values[16..].iter().all(|&value| value == 0.0), "padded queries must remain zero");
}

#[test]
fn exp004_unicode_inpiece_decode_and_none_cpu() {
    let device = Device::ndarray();
    let (plan, _, context, head) = fixture(&device);
    assert!(context.endpoints(0, 0, 2).is_empty(), "inside é is not a UTF-8 boundary");
    assert!(context.endpoints(0, 0, 1).contains(&endpoint(1, 0)), "empty byte-fallback covers retain their exact offset");
    assert!(context.endpoints(0, 1, 4).contains(&endpoint(6, 1)), "in-piece combining-character start is retained");
    assert!(context.endpoints(0, 1, 5).is_empty());
    let mut observed = vec![[None; POINTER_FIELDS]; 6];
    observed[0] = [Some(endpoint(2, 0)), Some(endpoint(2, 2)), Some(endpoint(3, 0)), Some(endpoint(3, 4))];
    observed[1] = [Some(endpoint(0, 0)), Some(endpoint(0, 1)), Some(endpoint(context.none, 0)), Some(endpoint(context.none, 0))];
    observed[2] = [Some(endpoint(6, 1)), Some(endpoint(6, 3)), Some(endpoint(5, 0)), Some(endpoint(5, 3))];
    observed[3] = [Some(endpoint(0, 0)), Some(endpoint(0, 2)), Some(endpoint(1, 1)), Some(endpoint(1, 2))];
    let state = PointerState::initial(&context, &observed).unwrap();
    let logits = head.logits(Tensor::zeros([2, 3, 4], &device), &context, 0..3);
    let decoded=boundary_choices(&head,&context,&state,&logits);
    assert_eq!(decoded.chosen,vec![Some((1,3)),Some((3,7)),Some((0,1)),None,Some((4,6)),Some((0,3)),Some((0,2)),Some((3,4))]);
    for (owner,span) in decoded.chosen.iter().enumerate() {
        if let Some((start,end))=span {
            let text=match owner/2 {0|1=>"Aé🙂Z",2=>"李e\u{301}!",3=>"α x",_=>panic!("unexpected document")};
            assert!(text.get(*start..*end).is_some_and(|value|!value.is_empty()));
        }
    }
    let schedule = dre_relations::DenoiseSchedule {steps: 8, eta: 0.5, temperature: 1.0, slot_chunk: 2};
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).with_circuit_states(2).init(&device);
    let slots=plan.tensors(&device);
    let annotations=dre_relations::SoftState::initial(&plan,&slots,3,None,&device);
    let supplied=state.circuit_evidence(&slots.slot_valid);
    let mut commit=dre_relations::CommitState::empty(2,3,&device);
    let step=dre_relations::PointerStepOutput {annotations:dre_relations::StepOutput {
        relation:Tensor::zeros([2,3,3],&device),evidence_start:Tensor::zeros([2,3,10],&device),
        evidence_end:Tensor::zeros([2,3,10],&device)},pointers:logits.clone(),hidden:Tensor::zeros([2,3,4],&device)};
    let tables=model.joint_circuit.endpoint_tables(&context);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let next=dre_relations::diffusion_scheduler::refinement_transition_window(&annotations,&state,step,&mut commit,
        &context,&domains,&model,&tables,&supplied,&schedule,0,&slots.slot_valid,0,&Tensor::zeros([2,3,5],&device),
        &Tensor::zeros([2,3,2],&device),
        false,dre_relations::diffusion_scheduler::RefinementWindow::full(8)).pointers;
    for field in 0..POINTER_FIELDS {assert_eq!(&host(&state.token[field])[..44], &host(&next.token[field])[..44]);}
    assert_eq!(state.observed_offsets.to_data(), next.observed_offsets.to_data());
    let mut reversed = observed.clone();
    reversed[0][0] = Some(endpoint(3, 4));
    reversed[0][1] = Some(endpoint(0, 0));
    let reversed = PointerState::initial(&context, &reversed).unwrap();
    let invalid=boundary_choices(&head,&context,&reversed,&logits);
    assert_eq!(&invalid.chosen[..2],&[None,Some((3,7))]);
    assert_eq!(invalid.selected_indices.dims(),[0],"observed roles have no learned option index");
    assert_eq!(host(&invalid.none_probability)[0],1.0,"invalid raw order cannot be clamped or replaced");
    assert!(!context.span_endpoints(0, 0, 1, 3).is_empty());
    assert!(context.span_endpoints(0, 0, 2, 3).is_empty());
    observed[0][0] = Some(endpoint(2, 1));
    assert!(PointerState::initial(&context, &observed).is_err());
    observed[0][0] = Some(endpoint(5, 0));
    assert!(PointerState::initial(&context, &observed).is_err(), "packed rows must not mix documents");
    let mask = context.outside.to_data().try_to_vec_as::<bool>().unwrap();
    assert!(mask[5..10].iter().all(|&value| value));
    assert!(mask[22..27].iter().all(|&value| value));
}

#[test]
fn exp004_variable_piece_width_has_no_byte_cap_cpu() {
    let device = Device::ndarray();
    let text = "a".repeat(513);
    let layout = DocumentLayout::one_document_per_row(&[1], 1);
    let plan = SlotPlan::queries(&layout, &[vec![1]]).unwrap();
    let head = PointerHead::new(4, &device);
    let context = SourcePointerContext::new(&plan, Tensor::zeros([1, 1, 4], &device),
        &[SourcePointerDocument {row: 0, document: 0, first_token: 0, text: &text, token_offsets: &[(0, 513)]}], head.none.val()).unwrap();
    assert_eq!(context.byte_classes, 514);
    let state = PointerState::initial(&context, &[[Some(endpoint(0, 400)), Some(endpoint(0, 500)), Some(endpoint(0, 1)), Some(endpoint(0, 513))]]).unwrap();
    let logits = head.logits(Tensor::zeros([1, 1, 4], &device), &context, 0..1);
    assert_eq!(boundary_choices(&head,&context,&state,&logits).chosen,vec![Some((400,500)),Some((1,513))]);
}

#[test]
fn exp004_full_source_end_factorization_reference_and_gradient_cpu() {
    let device = Device::ndarray().autodiff();
    let (plan, _, mut context, mut head) = fixture(&device);
    context.values = context.values.clone().inner().autodiff().require_grad();
    let diagonal = |diagonal: [f32; 4]| tensor((0..16).map(|i| if i / 4 == i % 4 {diagonal[i / 4]} else {0.0}).collect(), [4, 4], &device);
    head.subject_start_query.weight = Param::from_tensor(diagonal([1.0; 4]));
    head.subject_end_query.weight = Param::from_tensor(diagonal([1.0; 4]));
    head.object_start_query.weight = Param::from_tensor(diagonal([0.7, 1.1, -0.3, 0.5]));
    head.object_end_query.weight = Param::from_tensor(diagonal([-0.2, 0.4, 0.8, 0.6]));
    let hidden = tensor((0..24).map(|i| (i as f32 - 7.75) / 19.0).collect(), [2, 3, 4], &device).require_grad();
    let logits = head.logits(hidden.clone(), &context, 0..3);
    let source = host(&context.values);
    let queries = host(&hidden);
    let outside = context.outside.to_data().try_to_vec_as::<bool>().unwrap();
    let mut reference: [Vec<f64>; POINTER_FIELDS] = std::array::from_fn(|_| Vec::new());
    for flat in 0..6 {
        let row = flat / 3;
        if plan.slot(row, flat % 3).is_none() {
            for field in &mut reference {field.extend([0.0; 11]);}
            continue;
        }
        let input: Vec<f64> = queries[flat * 4..flat * 4 + 4].iter().map(|&value| f64::from(value)).collect();
        for (role, start_diagonal, end_diagonal) in [(0, [1.0; 4], [1.0; 4]), (1, [0.7, 1.1, -0.3, 0.5], [-0.2, 0.4, 0.8, 0.6])] {
            let score = |query: &[f64], diagonal: [f64; 4]| (0..11).map(|token| {
                if outside[flat * 11 + token] {f64::NEG_INFINITY} else {
                    (0..4).map(|channel| query[channel] * diagonal[channel] * f64::from(source[(row * 11 + token) * 4 + channel])).sum::<f64>() / 2.0
                }
            }).collect::<Vec<_>>();
            let start = score(&input, start_diagonal);
            let probabilities = softmax64(&start);
            let end_query: Vec<_> = (0..4).map(|channel| input[channel] + (0..11).map(|token|
                probabilities[token] * f64::from(source[(row * 11 + token) * 4 + channel])).sum::<f64>()).collect();
            reference[role * 2].extend(start);
            reference[role * 2 + 1].extend(score(&end_query, end_diagonal));
        }
    }
    for field in 0..POINTER_FIELDS {
        assert_eq!(logits.token[field].dims(), [2, 3, 11]);
        assert_eq!(logits.byte[field].dims(), [2, 3, 5]);
        close(&host(&logits.token[field]), &reference[field]);
        assert!(host(&logits.token[field])[44..].iter().all(|&value| value == 0.0));
        assert!(host(&logits.byte[field])[20..].iter().all(|&value| value == 0.0));
    }
    let loss = logits.token[SUBJECT_END].clone().mask_fill(context.outside.clone(), 0.0).square().sum()
        + logits.token[OBJECT_END].clone().mask_fill(context.outside.clone(), 0.0).square().sum();
    let gradients = loss.backward();
    for weight in [&head.subject_start_query.weight, &head.object_start_query.weight] {
        assert!(host(&weight.val().grad(&gradients).expect("end scores must train the corresponding start projection")).iter().any(|value| value.abs() > 1e-7));
    }
    assert!(hidden.grad(&gradients).is_some());
    assert!(context.values.grad(&gradients).is_some());
}

#[test]
fn exp004_sparse_boundary_loss_unknowns_and_adjoints_cpu() {
    let device = Device::ndarray().autodiff();
    let (_, _, context, head) = fixture(&device);
    let hidden = tensor((0..24).map(|i| (i as f32 - 9.25) / 17.0).collect(), [2, 3, 4], &device).require_grad();
    let mut logits = head.logits(hidden.clone(), &context, 0..3);
    // Byte supervision masks supplied fields; raw token potentials belong only to the joint objective.
    logits.token[OBJECT_END] = logits.token[OBJECT_END].clone().inner().autodiff().require_grad();
    logits.byte_queries[OBJECT_END] = logits.byte_queries[OBJECT_END].clone().inner().autodiff().require_grad();
    let mut observed = vec![[None; POINTER_FIELDS]; 6];
    observed[0][OBJECT_END] = Some(endpoint(3, 4));
    let state = PointerState::initial(&context, &observed).unwrap();
    let mut alternatives: Vec<[Vec<PointerEndpoint>; POINTER_FIELDS]> = (0..6).map(|_| std::array::from_fn(|_| Vec::new())).collect();
    alternatives[0] = [vec![endpoint(1, 0), endpoint(2, 0)], vec![endpoint(2, 2), endpoint(2, 2)], vec![endpoint(3, 0)], vec![endpoint(3, 4)]];
    alternatives[3] = [vec![endpoint(0, 0)], vec![endpoint(0, 2)], vec![endpoint(1, 1)], vec![endpoint(1, 2)]];
    let mut weights = vec![[1.0; POINTER_FIELDS]; 6];
    weights[0] = [0.1; POINTER_FIELDS]; weights[3] = [0.25; POINTER_FIELDS];
    let targets = PointerTargets::new(&context, &alternatives, &weights, &device).unwrap();
    let fields = head.loss_fields(&logits, &state, &context, &targets);
    let source = host(&context.values);
    let offsets = host(&context.offset_features);
    let legal_bytes = context.byte_outside.to_data().try_to_vec_as::<bool>().unwrap();
    let mut total = Tensor::zeros([1], &device);
    for field in 0..POINTER_FIELDS {
        let byte_queries = host(&logits.byte_queries[field]);
        let mut numerator = 0.0f64; let mut mass = 0.0f64;
        for flat in 0..6 {
            if observed[flat][field].is_some() {continue;}
            let choices: std::collections::BTreeSet<_> = alternatives[flat][field].iter().copied().collect();
            if choices.is_empty() {continue;}
            let weight = f64::from(weights[flat][field]); mass += weight;
            for choice in &choices {
                let source_base = ((flat / 3) * 11 + choice.token) * 4;
                let scores: Vec<_> = (0..5).map(|offset| {
                    if legal_bytes[((flat / 3) * 11 + choice.token) * 5 + offset] {f64::NEG_INFINITY} else {
                        (0..4).map(|channel| (f64::from(byte_queries[flat * 4 + channel]) + f64::from(source[source_base + channel]))
                            * f64::from(offsets[offset * 4 + channel])).sum::<f64>() / 2.0
                    }
                }).collect();
                let bytes = softmax64(&scores);
                numerator -= weight * bytes[choice.byte_offset].ln() / choices.len() as f64;
            }
        }
        close(&host(&fields[field].numerator), &[numerator]);
        close(&host(&fields[field].mass), &[mass]);
        total = total + fields[field].mean();
    }
    let gradients = total.backward();
    let hidden_gradient = host(&hidden.grad(&gradients).unwrap());
    for flat in [1, 2, 4, 5] {assert!(hidden_gradient[flat * 4..flat * 4 + 4].iter().all(|&value| value == 0.0), "unknown query cannot become a negative pointer target");}
    assert!(logits.token[OBJECT_END].grad(&gradients).is_none(),"conditional byte NLL must not add raw token CE");
    let observed_gradient = host(&logits.byte_queries[OBJECT_END].grad(&gradients).unwrap());
    assert!(observed_gradient[..4].iter().all(|&value| value == 0.0));
    assert!(observed_gradient[12..16].iter().any(|&value| value.abs() > 1e-8),
        "the same byte field must still train its unobserved supervised query");
    assert!(host(&head.subject_end_byte_query.weight.val().grad(&gradients).unwrap()).iter().any(|value| value.abs() > 1e-8));
    let empty = PointerTargets::new(&context, &(0..6).map(|_| std::array::from_fn(|_| Vec::new())).collect::<Vec<_>>(), &weights, &device).unwrap();
    for loss in head.loss_fields(&logits, &state, &context, &empty) {assert_eq!(loss.mean().into_scalar::<f32>(), 0.0);}
}

#[test]
fn exp004_partial_progress_and_context_detach_cpu() {
    let device = Device::ndarray().autodiff();
    let (plan, _, context, head) = fixture(&device);
    let mut state = PointerState::masked(&context);
    let source = host(&context.values);
    let schedule = dre_relations::DenoiseSchedule {steps: 8, eta: 0.5, temperature: 1.0, slot_chunk: 2};
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).with_circuit_states(2).init(&device);
    let slots=plan.tensors(&device);
    let mut annotations=dre_relations::SoftState::initial(&plan,&slots,3,None,&device);
    let supplied=state.circuit_evidence(&slots.slot_valid);
    let tables=model.joint_circuit.endpoint_tables(&context);
    let mut commit=dre_relations::CommitState::empty(2,3,&device);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    for round in 0..3 {
        let logits = head.logits(Tensor::ones([2, 3, 4], &device), &context, 0..3);
        let step=dre_relations::PointerStepOutput {annotations:dre_relations::StepOutput {
            relation:Tensor::zeros([2,3,3],&device),evidence_start:Tensor::zeros([2,3,10],&device),
            evidence_end:Tensor::zeros([2,3,10],&device)},pointers:logits,hidden:Tensor::ones([2,3,4],&device)};
        let next=dre_relations::diffusion_scheduler::refinement_transition_window(&annotations,&state,step,&mut commit,
            &context,&domains,&model,&tables,&supplied,&schedule,0,&slots.slot_valid,round,&Tensor::full([2,3,5],0.5,&device),
            &Tensor::zeros([2,3,2],&device),
            true,dre_relations::diffusion_scheduler::RefinementWindow {first_round:0,end_round:3,spans_only:true});
        state=next.pointers;annotations=next.annotations;
        for field in 0..POINTER_FIELDS {for row in host(&state.token[field]).chunks(11) {assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);}}
        assert!(host(&state.visibility).iter().all(|&value|value==0.0||value==1.0));
    }
    let visibility=host(&state.visibility);
    for flat in 0..6 {assert!(visibility[flat*4..flat*4+4].iter().all(|&value|value==if flat<4 {1.0}else{0.0}));}
    assert_eq!(host(&context.values), source);
    let detached = context.without_autodiff();
    assert_eq!(host(&detached.values), source);
    assert_eq!(detached.h_final.dims(), [2, 10, 4]);
    assert_eq!(host(&detached.h_final), host(&context.h_final));
    assert_eq!(context.token_offsets.as_ptr(), detached.token_offsets.as_ptr(), "detaching must share immutable host metadata");
    let logits = head.logits(Tensor::ones([2, 3, 4], &device), &context, 0..3);
    let detached_logits = logits.without_autodiff();
    for field in 0..POINTER_FIELDS {
        assert_eq!(host(&logits.token[field]), host(&detached_logits.token[field]));
        assert_eq!(host(&logits.byte[field]), host(&detached_logits.byte[field]));
        assert_eq!(host(&logits.byte_queries[field]), host(&detached_logits.byte_queries[field]));
        assert!(!detached_logits.token[field].device().is_autodiff());
    }
    let indices = Tensor::<1, Int>::from_data(TensorData::new(vec![3i32], [1]), &device);
    let compact = context.compact(1, &indices, &[3]);
    assert_eq!(compact.prior.dims(), [1, 1, 11]);
    assert_eq!(compact.h_final.dims(), [1, 10, 4]);
    assert_eq!(compact.slot_documents[0][0], Some(0));
    assert_eq!(compact.raw_offset(0, endpoint(0, 2)), Some(2));
    assert_eq!(head.byte_logits(Tensor::zeros([1, 7, 4], &device), &compact,
        Tensor::<2, Int>::zeros([1, 7], &device)).dims(), [1, 7, 5], "gold-conditioned byte queries accept arbitrary repeated query counts");
}

#[test]
fn exp004_full_document_heads_score_distant_tokens_cpu() {
    let device = Device::ndarray().autodiff();
    let tokens = 513;
    let text = "a".repeat(tokens);
    let offsets: Vec<_> = (0..tokens).map(|position| (position, position + 1)).collect();
    let plan = SlotPlan::queries(&DocumentLayout::one_document_per_row(&[tokens], tokens), &[vec![2]]).unwrap();
    let mut head = PointerHead::new(4, &device);
    for query in [&mut head.subject_start_query, &mut head.subject_end_query,
        &mut head.object_start_query, &mut head.object_end_query] {
        query.weight = Param::from_tensor(tensor((0..16).map(|index|
            if index / 4 == index % 4 {1.0} else {0.0}).collect(), [4, 4], &device));
    }
    let mut values: Vec<_> = (0..tokens).flat_map(|_| [0.1, 0.2, 0.3, 0.4]).collect();
    values[(tokens - 1) * 4..tokens * 4].copy_from_slice(&[0.7, 0.8, 0.9, 1.0]);
    let source = tensor(values.clone(), [1, tokens, 4], &device).require_grad();
    let documents = [SourcePointerDocument {row: 0, document: 0, first_token: 0, text: &text, token_offsets: &offsets}];
    let context = SourcePointerContext::new(&plan, source.clone(), &documents, head.none.val()).unwrap();
    let query = tensor(vec![1.0, 0.5, 0.25, 0.125, 0.25, 1.0, 0.5, 0.125], [1, 2, 4], &device);
    let logits = head.logits(query.clone(), &context, 0..2);
    for field in 0..POINTER_FIELDS {
        assert_eq!(logits.token[field].dims(), [1, 2, tokens + 1]);
        assert!(host(&logits.token[field]).iter().all(|value| value.is_finite()),
            "every source token and NONE must be scored by every endpoint head");
    }
    assert!(context.outside.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&outside| !outside));
    for value in &mut values[(tokens - 1) * 4..tokens * 4] { *value += 0.25; }
    let changed = SourcePointerContext::new(&plan, tensor(values, [1, tokens, 4], &device),
        &documents, head.none.val()).unwrap();
    let changed_logits = head.logits(query, &changed, 0..2);
    let mut loss = Tensor::zeros([1], &device);
    for field in 0..POINTER_FIELDS {
        let original = logits.token[field].clone().slice([0..1, 0..2, tokens - 1..tokens]);
        let perturbed = changed_logits.token[field].clone().slice([0..1, 0..2, tokens - 1..tokens]);
        assert!(host(&original).iter().zip(host(&perturbed)).all(|(&left, right)| (left - right).abs() > 1e-5),
            "the remote final token must remain individually addressable outside a ±128 window");
        loss = loss + original.sum();
    }
    let gradients = loss.backward();
    let gradient = host(&source.grad(&gradients).expect("full-source pointer gradient"));
    assert!(gradient[(tokens - 1) * 4..tokens * 4].iter().all(|value| value.is_finite() && value.abs() > 1e-6),
        "all four source features of the remote endpoint must receive gradient");
}

#[test]
fn exp004_provided_query_embeddings_parity_cpu() {
    use dre_relations::{Candidates, DocumentEntities, Entity, PairEncoderConfig, SoftState, TokenSpan};
    let device = Device::ndarray();
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[3], 3), &device);
    let entities = [vec![DocumentEntities {entities: vec![
        Entity::provided(vec![TokenSpan::new(0, 1)]),
        Entity::provided(vec![TokenSpan::new(2, 3)]),
    ]}]];
    let plan = SlotPlan::new(&layout.host, &entities, &Candidates::AllOrderedPairs).unwrap();
    let slots = plan.tensors(&device);
    assert!(!slots.source_queries);
    assert!(!slots.without_autodiff().source_queries);
    let source = tensor((0..12).map(|index| (index as f32 - 3.25) / 7.0).collect(), [1, 3, 4], &device);
    let pair_encoder = PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device);
    let pairs = pair_encoder.forward(source.clone(), &slots);
    let denoiser = AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let cache = denoiser.prepare(source.clone(), source.clone(), &layout);
    let documents = [SourcePointerDocument {row: 0, document: 0, first_token: 0, text: "A B", token_offsets: &[(0, 1), (1, 2), (2, 3)]}];
    let context = SourcePointerContext::new(&plan, source.clone(), &documents, denoiser.pointer_head.none.val()).unwrap();
    let observed = [
        [Some(endpoint(0, 0)), Some(endpoint(0, 1)), Some(endpoint(2, 0)), Some(endpoint(2, 1))],
        [Some(endpoint(2, 0)), Some(endpoint(2, 1)), Some(endpoint(0, 0)), Some(endpoint(0, 1))],
    ];
    let pointers = PointerState::initial(&context, &observed).unwrap();
    let state = SoftState::initial(&plan, &slots, 3, None, &device);
    assert_eq!(host(&denoiser.queries(&pairs, &cache, &slots, &state)),
        host(&denoiser.queries_pointer(&pairs, &cache, &slots, &state, &pointers, &context)),
        "given entity field inputs must remain the original pooled entity vectors");
    let source_plan = SlotPlan::queries(&layout.host, &[vec![2]]).unwrap();
    let source_slots = source_plan.tensors(&device);
    assert!(source_slots.source_queries);
    let source_pairs = denoiser.source_pairs(&source_plan);
    let source_context = context.for_plan(&source_plan).unwrap();
    let masked = PointerState::masked(&source_context);
    let fixed = PointerState::initial(&source_context, &observed).unwrap();
    let source_state = SoftState::initial(&source_plan, &source_slots, 3, None, &device);
    assert_ne!(host(&denoiser.queries_pointer(&source_pairs, &cache, &source_slots, &source_state, &masked, &source_context)),
        host(&denoiser.queries_pointer(&source_pairs, &cache, &source_slots, &source_state, &fixed, &source_context)),
        "source-query mode must still consume its learned boundary state");
}

#[test]
fn exp004_execution_buckets_context_reuse_and_slot_views_cpu() {
    use dre_relations::{query_axis_bucket, source_byte_bucket, Candidates, DocumentEntities, Entity, SoftState, TokenSpan};
    let device = Device::ndarray();
    let (plan, layout, context, head) = fixture(&device);
    assert_eq!([0, 1, 64, 65, 1413].map(query_axis_bucket), [0, 64, 64, 128, 2048]);
    assert_eq!([1, 5, 32, 33, 514].map(source_byte_bucket), [32, 32, 32, 64, 1024]);
    let padded_plan = plan.clone().with_slot_padding(query_axis_bucket(plan.slots_per_row()));
    assert_eq!(padded_plan.rows(), plan.rows());
    assert_eq!(padded_plan.slot_count(), plan.slot_count());
    assert_eq!(padded_plan.slots_per_row(), 64);
    assert_eq!(padded_plan.neighbors(0), &[0]);
    assert_eq!(padded_plan.neighbors(1), &[1]);
    assert_eq!(padded_plan.neighbors(2), &[2]);
    assert_eq!(padded_plan.neighbors(64), &[64]);
    assert_eq!(padded_plan.neighbors(65), &[65]);
    let padded = SourcePointerContext::new_padded(&padded_plan, context.h_final.clone(), &fixture_documents(),
        head.none.val(), source_byte_bucket(context.byte_classes)).unwrap();
    assert_eq!(padded.byte_classes, 32);
    assert_eq!(host(&padded.offset_features.clone().slice([0..5])), host(&context.offset_features));
    let mask = padded.byte_outside.to_data().try_to_vec_as::<bool>().unwrap();
    for token in mask.chunks(32) {assert!(token[5..].iter().all(|&outside| outside), "new byte classes must remain masked");}
    assert!(SourcePointerContext::new_padded(&plan, context.h_final.clone(), &fixture_documents(), head.none.val(), 4).is_err());
    let entities = vec![
        vec![
            DocumentEntities {entities: vec![Entity::provided(vec![TokenSpan::new(0, 1)]), Entity::provided(vec![TokenSpan::new(3, 4)])]},
            DocumentEntities {entities: vec![Entity::provided(vec![TokenSpan::new(0, 1)]), Entity::provided(vec![TokenSpan::new(1, 2)])]},
        ],
        vec![DocumentEntities {entities: vec![Entity::provided(vec![TokenSpan::new(0, 1)]), Entity::provided(vec![TokenSpan::new(1, 2)])]}],
    ];
    let provided_plan = SlotPlan::new(&layout.host, &entities, &Candidates::AllOrderedPairs).unwrap().with_slot_padding(64);
    let reused = padded.for_plan(&provided_plan).unwrap();
    let rebuilt = SourcePointerContext::new_padded(&provided_plan, context.h_final.clone(), &fixture_documents(), head.none.val(), 32).unwrap();
    assert_eq!(reused.outside.to_data(), rebuilt.outside.to_data());
    assert_eq!(host(&reused.prior), host(&rebuilt.prior));
    assert!(std::sync::Arc::ptr_eq(&reused.token_offsets, &padded.token_offsets));
    let view = reused.slot_view(0, 2..4);
    assert_eq!(view.prior.dims(), [1, 2, 11]);
    assert_eq!(&view.slot_documents[0][..], &[Some(1), Some(1)]);
    assert!(std::sync::Arc::ptr_eq(&view.token_offsets[0], &reused.token_offsets[0]));
    assert!(!view.span_endpoints(0, 1, 4, 6).is_empty());
    let mismatched = SlotPlan::queries(&DocumentLayout::packed(vec![vec![4, 4], vec![2]], 10), &[vec![2, 1], vec![1]]).unwrap();
    assert!(padded.for_plan(&mismatched).is_err());
    let slots = padded_plan.tensors(&device);
    let state = SoftState::initial(&padded_plan, &slots, 3, None, &device);
    assert_eq!(state.slot_view(1, 0..1).relation.dims(), [1, 1, 3]);
    let pointer_state = PointerState::masked(&padded);
    assert_eq!(pointer_state.slot_view(1, 0..1).token[0].dims(), [1, 1, 11]);
    let logits = head.logits(Tensor::ones([2, 64, 4], &device), &padded, 0..64);
    let output = dre_relations::PointerStepOutput {annotations: dre_relations::StepOutput {
        relation: Tensor::ones([2, 64, 3], &device), evidence_start: Tensor::ones([2, 64, 10], &device), evidence_end: Tensor::ones([2, 64, 10], &device),
    }, pointers: logits, hidden: Tensor::ones([2, 64, 4], &device)};
    let output_view = output.slot_view(0, 2..3);
    assert_eq!(output_view.annotations.relation.dims(), [1, 1, 3]);
    assert_eq!(output_view.pointers.byte[0].dims(), [1, 1, 32]);
    assert_eq!(output_view.hidden.dims(), [1, 1, 4]);
    assert_eq!(host(&output_view.hidden), vec![1.0; 4]);
    assert_eq!(host(&output_view.pointers.byte[0]), host(&output.pointers.byte[0].clone().slice([0..1, 2..3])));
}

#[test]
fn exp004_masked_byte_and_query_padding_value_gradient_equivalence_cpu() {
    use dre_relations::{query_axis_bucket, source_byte_bucket};
    let device = Device::ndarray().autodiff();
    let (plan, _, context, head) = fixture(&device);
    let padded_plan = plan.clone().with_slot_padding(query_axis_bucket(plan.slots_per_row()));
    let source = context.h_final.clone().inner().autodiff().require_grad();
    let padded_source = context.h_final.clone().inner().autodiff().require_grad();
    let exact = SourcePointerContext::new(&plan, source.clone(), &fixture_documents(), head.none.val()).unwrap();
    let padded = SourcePointerContext::new_padded(&padded_plan, padded_source.clone(), &fixture_documents(), head.none.val(), source_byte_bucket(exact.byte_classes)).unwrap();
    let values: Vec<_> = (0..24).map(|index| (index as f32 - 9.25) / 17.0).collect();
    let hidden = tensor(values.clone(), [2, 3, 4], &device).require_grad();
    let mut padded_values = vec![0.0; 2 * 64 * 4];
    for row in 0..2 {padded_values[row * 64 * 4..row * 64 * 4 + 12].copy_from_slice(&values[row * 12..row * 12 + 12]);}
    let padded_hidden = tensor(padded_values, [2, 64, 4], &device).require_grad();
    let logits = head.logits(hidden.clone(), &exact, 0..3);
    let padded_logits = head.logits(padded_hidden.clone(), &padded, 0..64);
    for field in 0..POINTER_FIELDS {
        for row in 0..2 {
            close(&host(&padded_logits.token[field].clone().slice([row..row + 1, 0..3])),
                &host(&logits.token[field].clone().slice([row..row + 1])).into_iter().map(f64::from).collect::<Vec<_>>());
            close(&host(&padded_logits.byte[field].clone().slice([row..row + 1, 0..3, 0..5])),
                &host(&logits.byte[field].clone().slice([row..row + 1])).into_iter().map(f64::from).collect::<Vec<_>>());
        }
    }
    let mut alternatives: Vec<[Vec<PointerEndpoint>; 4]> = (0..6).map(|_| std::array::from_fn(|_| Vec::new())).collect();
    alternatives[0] = [vec![endpoint(2, 0)], vec![endpoint(2, 2)], vec![endpoint(3, 0)], vec![endpoint(3, 4)]];
    alternatives[2] = [vec![endpoint(6, 1)], vec![endpoint(6, 3)], vec![endpoint(5, 0)], vec![endpoint(5, 3)]];
    alternatives[3] = [vec![endpoint(0, 0)], vec![endpoint(0, 2)], vec![endpoint(1, 1)], vec![endpoint(1, 2)]];
    let mut padded_alternatives: Vec<[Vec<PointerEndpoint>; 4]> = (0..128).map(|_| std::array::from_fn(|_| Vec::new())).collect();
    let mut weights = vec![[0.0; 4]; 6]; let mut padded_weights = vec![[0.0; 4]; 128];
    for flat in [0, 2, 3] {
        weights[flat] = [0.25; 4];
        let target = (flat / 3) * 64 + flat % 3;
        padded_alternatives[target] = alternatives[flat].clone();
        padded_weights[target] = weights[flat];
    }
    let targets = PointerTargets::new(&exact, &alternatives, &weights, &device).unwrap();
    let padded_targets = PointerTargets::new(&padded, &padded_alternatives, &padded_weights, &device).unwrap();
    let fields = head.loss_fields(&logits, &PointerState::masked(&exact), &exact, &targets);
    let padded_fields = head.loss_fields(&padded_logits, &PointerState::masked(&padded), &padded, &padded_targets);
    let loss = fields.iter().fold(Tensor::zeros([1], &device), |sum, field| sum + field.mean());
    let padded_loss = padded_fields.iter().fold(Tensor::zeros([1], &device), |sum, field| sum + field.mean());
    close(&host(&padded_loss), &host(&loss).into_iter().map(f64::from).collect::<Vec<_>>());
    let gradients = loss.backward();
    let padded_gradients = padded_loss.backward();
    close(&host(&padded_source.grad(&padded_gradients).unwrap()), &host(&source.grad(&gradients).unwrap()).into_iter().map(f64::from).collect::<Vec<_>>());
    let original_gradient = host(&hidden.grad(&gradients).unwrap());
    let padded_gradient = host(&padded_hidden.grad(&padded_gradients).unwrap());
    for row in 0..2 {
        close(&padded_gradient[row * 64 * 4..row * 64 * 4 + 12],
            &original_gradient[row * 12..row * 12 + 12].iter().copied().map(f64::from).collect::<Vec<_>>());
        assert!(padded_gradient[row * 64 * 4 + 12..(row + 1) * 64 * 4].iter().all(|&value| value == 0.0));
    }
}

#[test]
fn exp004_source_token_padding_keeps_all_keys_and_none_cpu() {
    let device = Device::ndarray().autodiff();
    let head = PointerHead::new(4, &device);
    let counts = [vec![2]];
    let plan = SlotPlan::queries(&DocumentLayout::one_document_per_row(&[3], 3), &counts).unwrap();
    let padded_plan = SlotPlan::queries(&DocumentLayout::one_document_per_row(&[3], 256), &counts).unwrap();
    let values: Vec<_> = (0..12).map(|index| (index as f32 - 3.25) / 7.0).collect();
    let source = tensor(values.clone(), [1, 3, 4], &device).require_grad();
    let mut padded_values = vec![0.0; 256 * 4];
    padded_values[..12].copy_from_slice(&values);
    let padded_source = tensor(padded_values, [1, 256, 4], &device).require_grad();
    let documents = [SourcePointerDocument {row: 0, document: 0, first_token: 0, text: "Aé", token_offsets: &[(0, 1), (1, 1), (1, 3)]}];
    let context = SourcePointerContext::new_padded(&plan, source.clone(), &documents, head.none.val(), 32).unwrap();
    let padded = SourcePointerContext::new_padded(&padded_plan, padded_source.clone(), &documents, head.none.val(), 32).unwrap();
    let hidden = tensor(vec![1.0, 0.5, 0.25, 0.125, 0.25, 1.0, 0.5, 0.125], [1, 2, 4], &device);
    let logits = head.logits(hidden.clone(), &context, 0..2);
    let padded_logits = head.logits(hidden, &padded, 0..2);
    for field in 0..POINTER_FIELDS {
        let expected = host(&logits.token[field]);
        let actual = host(&padded_logits.token[field]);
        for query in 0..2 {
            close(&actual[query * 257..query * 257 + 3],
                &expected[query * 4..query * 4 + 3].iter().copied().map(f64::from).collect::<Vec<_>>());
            close(&actual[query * 257 + 256..query * 257 + 257], &[f64::from(expected[query * 4 + 3])]);
            assert!(actual[query * 257 + 3..query * 257 + 256].iter().all(|&value| value == f32::NEG_INFINITY));
        }
    }
    let known = [vec![endpoint(0, 0)], vec![endpoint(0, 1)], vec![endpoint(2, 0)], vec![endpoint(2, 2)]];
    let alternatives = [known.clone(), std::array::from_fn(|_| vec![endpoint(context.none, 0)])];
    let padded_alternatives = [known, std::array::from_fn(|_| vec![endpoint(padded.none, 0)])];
    let weights = [[0.25; 4], [1.0; 4]];
    let targets = PointerTargets::new(&context, &alternatives, &weights, &device).unwrap();
    let padded_targets = PointerTargets::new(&padded, &padded_alternatives, &weights, &device).unwrap();
    let fields = head.loss_fields(&logits, &PointerState::masked(&context), &context, &targets);
    let padded_fields = head.loss_fields(&padded_logits, &PointerState::masked(&padded), &padded, &padded_targets);
    let loss = fields.iter().fold(Tensor::zeros([1], &device), |sum, field| sum + field.mean());
    let padded_loss = padded_fields.iter().fold(Tensor::zeros([1], &device), |sum, field| sum + field.mean());
    close(&host(&padded_loss), &host(&loss).into_iter().map(f64::from).collect::<Vec<_>>());
    let gradients = loss.backward();
    let padded_gradients = padded_loss.backward();
    let padded_gradient = host(&padded_source.grad(&padded_gradients).unwrap());
    close(&padded_gradient[..12], &host(&source.grad(&gradients).unwrap()).into_iter().map(f64::from).collect::<Vec<_>>());
    assert!(padded_gradient[12..].iter().all(|&value| value == 0.0));
}

#[test]
fn exp004_actual_tokenizer_reaches_every_raw_boundary_cpu() {
    use dre_text::{ByteSpan, PieceKind, SentencePieceTokenizer, SourceText, normalize_nfc};
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../dre-text/tests/fixtures/fixture_unigram_4099.json");
    let (tokenizer,_)=SentencePieceTokenizer::load(&path).unwrap();
    let device=Device::ndarray();
    let head=PointerHead::new(4,&device);
    let mut saw_empty_byte_piece=false;
    for raw in [
        "  leading and trailing  ",
        "a  b   c",
        "   ",
        "\t\r\n",
        " \t\r\n  A  é🙂  \n ",
        "\0\u{0001}\u{001b}\u{007f}",
        "a\0b\u{001b}c\u{007f}d",
        "A\u{000b}\u{000c}B",
        "\u{200b}\u{00ad}\u{2060}\u{feff}",
        " e\u{0301}\u{0323} \u{1100}\u{1161}\u{11a8} ",
        "\u{212b}\u{034f}\u{200d}\u{fe0f}",
        "x𐀀🙂",
        "\u{2581} a\u{2581}b ",
    ] {
        let source=SourceText::new(raw);
        let checksum=*source.sha256();
        let normalized=normalize_nfc(&source);
        let encoding=tokenizer.encode(&normalized).unwrap();
        assert!(!encoding.is_empty(),"nonempty whitespace/control input cannot disappear: {raw:?}");
        saw_empty_byte_piece|=encoding.tokens().iter().any(|token|token.kind==PieceKind::Byte&&token.raw.is_empty());
        let offsets:Vec<_>=encoding.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
        let boundaries:Vec<_>=raw.char_indices().map(|(offset,_)|offset).chain(std::iter::once(raw.len())).collect();
        let characters=boundaries.len()-1;
        let tokens=encoding.len();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[tokens],tokens),&[vec![characters]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,tokens,4],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}],
            head.none.val()).unwrap();
        for &boundary in &boundaries {
            let choices=context.endpoints(0,0,boundary);
            assert!(!choices.is_empty(),"unreachable original UTF-8 boundary {boundary} in {raw:?}");
            for choice in choices {
                assert_eq!(context.raw_offset(0,choice),Some(boundary));
                assert!(raw.is_char_boundary(boundary));
            }
        }
        let mut observations=Vec::with_capacity(characters);
        for character in 0..characters {
            let object=(character+1)%characters;
            let subject=context.span_endpoints(0,0,boundaries[character],boundaries[character+1]);
            let object=context.span_endpoints(0,0,boundaries[object],boundaries[object+1]);
            let subject=subject.first().expect("every adjacent pair of raw boundaries must form a span");
            let object=object.first().expect("the adjacent object character must have an exact representation");
            observations.push([Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])]);
        }
        let state=PointerState::initial(&context,&observations).unwrap();
        assert!(host(&state.observed).iter().all(|&value|value==1.0));
        for (character,pointer) in observations.iter().enumerate() {
            let object=(character+1)%characters;
            let expected=[boundaries[character],boundaries[character+1],boundaries[object],boundaries[object+1]];
            let offsets:Vec<_>=pointer.iter().map(|endpoint|context.raw_offset(0,endpoint.unwrap()).expect("exact UTF-8 source boundary")).collect();
            assert_eq!(offsets,expected,"{raw:?}");
            for role in 0..2 {
                let start=offsets[role*2];let end=offsets[role*2+1];
                assert_eq!(source.slice(ByteSpan::new(start,end).unwrap()).unwrap(),&raw[start..end]);
            }
        }
        assert_eq!(source.as_bytes(),raw.as_bytes());
        assert_eq!(source.sha256(),&checksum);
        assert!(source.is_intact());
    }
    assert!(saw_empty_byte_piece,"the actual fixture must exercise empty leading byte-fallback covers");
}
