//! Real root head-objective CPU fixtures; deterministic source choices never become observed fields.
use super::*;
use dre_relations::pointer::{PointerEndpoint,PointerState,PointerStepOutput};
use dre_relations::training::query_chain::QueryRefinement;
use dre_relations::{SoftState,StepOutput};
use dre_relations::diffusion_scheduler::{refinement_transition_window,RefinementWindow};
use dre_relations::commitment::CommitState;
const DIAGNOSTIC_STEPS:usize=8;

struct Fixture {
    model:RelationExtractor,config:RelationExtractorConfig,example:ProductionExample,
    plan:SlotPlan,pairs:dre_relations::PairFeatures,context:SourcePointerContext,refinement:QueryRefinement,
    offsets:Vec<(usize,usize)>,streams:Tensor<4>,gold:BoundaryGoldSpans,omitted:OmittedGold,
    provided:bool,
}
fn fixture()->Fixture {fixture_in_mode(false)}
fn fixture_in_mode(provided:bool)->Fixture {head_fixture(provided)}
fn head_fixture(provided:bool)->Fixture {
    let device=Device::ndarray().autodiff();device.seed(20261019);
    let (mut example,mut config)=super::super::exp004_tests::example();
    let mut second=example.record.relations[0].clone();second.object=2;example.record.relations.push(second);
    for target in &mut example.gold {if target.subject==0&&target.object==2 {target.label=1;}}
    config.denoiser.refinement_steps=8;config.denoiser.max_refinement_steps=8;
    config.guidance.energy_enabled=true;config.train.energy_rank_weight=0.1;
    let mut model=config.init(&device).unwrap();model.pairs=pair_parameters_for_phase(model.pairs,2);
    if !provided {
        // A common large FP32 bias makes finite scores tie without removing any score-weight gradient.
        // The stable first option then selects the controlled top-ranked source boundaries below.
        model.boundary_pair_scorer.score_projection.bias=Some(burn::module::Param::from_tensor(Tensor::full([1],1e12,&device)));
    }
    let tokens=example.tokenized.len();let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens],tokens),&device);
    let plan=if provided {
        SlotPlan::new(&layout.host,&[vec![DocumentEntities {entities:example.entities.iter().cloned().map(Entity::provided).collect()}]],
            &Candidates::Supplied(vec![vec![vec![(0,1),(0,2)]]])).unwrap()
    } else {SlotPlan::queries(&layout.host,&[vec![2]]).unwrap()};
    let slots=plan.tensors(&device);
    let streams=Tensor::from_data(TensorData::new((0..tokens*4*512).map(|index|((index%129) as f32-64.0)/71.0).collect::<Vec<_>>(),
        [1,tokens,4,512]),&device).require_grad();
    // Actual encoder readouts stay differentiable. The preceding encoder kernels require a GPU.
    let early=model.encoder.backbone.early_readout.readout(streams.clone());
    let source=model.encoder.backbone.final_readout.readout(streams.clone());
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let document=SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets};
    let context=SourcePointerContext::new_padded(&plan,source.clone(),&[document],model.denoiser.pointer_head.none.val(),32).unwrap();
    let subject=context.span_endpoints(0,0,1,4)[0];
    let objects=[context.span_endpoints(0,0,14,18)[0],context.span_endpoints(0,0,20,23)[0]];
    let endpoints=objects.iter().map(|object|[subject[0],subject[1],object[0],object[1]]).collect::<Vec<_>>();
    let observed=if provided {endpoints.iter().map(|fields|fields.map(Some)).collect::<Vec<_>>()}else{vec![[None;4];2]};
    let pairs=if provided {model.pairs.forward(source.clone(),&slots)}else{model.denoiser.source_pairs(&plan)};
    let cache=model.denoiser.prepare(early,source,&layout);
    let mut annotations=SoftState::initial(&plan,&slots,config.ontology.labels.len(),None,&device);
    let initial_pointers=PointerState::initial(&context,&observed).unwrap();
    // Compose the exact public S1 -> dense-CSR oracle -> S2 -> head norm with the real weights.
    // The production CSR kernel has no ndarray dispatch in a downstream crate's unit tests.
    let mut pointers=initial_pointers.clone();
    let mut commit=CommitState::empty(1,2,&device);
    let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
    let supplied=initial_pointers.circuit_evidence(&slots.slot_valid);
    let mut rounds=Vec::with_capacity(DIAGNOSTIC_STEPS);
    for round in 0..DIAGNOSTIC_STEPS {
    let query=model.denoiser.queries_pointer_committed(&pairs,&cache,&slots,&annotations,&pointers,&context,&commit);
    let outside=slots.outside_document(0..2);
    let first=model.denoiser.sparse_global_attention_1.forward(query,&cache.early_bank,outside.clone());
    let adjacency=Tensor::<3,Bool>::from_data(TensorData::new(plan.dense_adjacency(),[1,2,2]),&device);
    let graph=model.denoiser.graph.forward_dense(first,adjacency);
    let second=model.denoiser.sparse_global_attention_2.forward(graph,&cache.final_bank,outside.clone());
    let hidden=model.denoiser.head_norm.forward(second);
    let valid=slots.slot_valid.clone().unsqueeze_dim::<3>(2);
    let boundary=|linear:&burn::nn::Linear,keys:&Tensor<3>| {
        (linear.forward(hidden.clone()).matmul(keys.clone().swap_dims(1,2))/(512.0f64).sqrt())
            *valid.clone().expand([1,2,tokens])
    };
    let output_annotations=StepOutput {relation:model.denoiser.relation_head.forward(hidden.clone())*valid.clone()
        +Tensor::<1>::from_floats([0.0,8.0],&device).reshape([1,1,2]),
        evidence_start:boundary(&model.denoiser.evidence_start_query,&cache.evidence_start_keys).mask_fill(outside.clone(),f32::NEG_INFINITY),
        evidence_end:boundary(&model.denoiser.evidence_end_query,&cache.evidence_end_keys).mask_fill(outside,f32::NEG_INFINITY)};
    let mut logits=model.denoiser.pointer_head.logits(hidden.clone(),&context,0..2);
    if !provided {
        control_endpoints(&model.denoiser.pointer_head,&context,&mut logits,&endpoints);
    }
    let output=PointerStepOutput {annotations:output_annotations,pointers:logits,hidden};
    let frame=refinement_transition_window(&annotations,&pointers,output,&mut commit,
        &context,&model.denoiser,&tables,&supplied,&config.schedule(),config.no_relation_label(),&slots.slot_valid,round,
        &Tensor::full([1,2,5],0.5,&device),config.train.denoiser.detach_between_steps,
        RefinementWindow {first_round:0,end_round:DIAGNOSTIC_STEPS,spans_only:false});
    annotations=frame.annotations.clone();pointers=frame.pointers.clone();rounds.push(frame);
    }
    let refinement=QueryRefinement {rounds,initial_pointers,commit};
    let mut gold=BoundaryGoldSpans::new();
    for (query,object) in [(14,18),(20,23)].into_iter().enumerate() {
        gold.insert((0,query,0),vec![(1,4)]);gold.insert((0,query,1),vec![object]);
    }
    Fixture {model,config,example,plan,pairs,context,refinement,offsets,streams,gold,omitted:OmittedGold::new(),provided}
}

// Unit-only controls ensure known candidate coverage, never production candidate augmentation.
fn control_endpoints(head:&dre_relations::pointer::PointerHead,context:&SourcePointerContext,
    logits:&mut dre_relations::pointer::PointerLogits,endpoints:&[[PointerEndpoint;4]]) {
    let [batch,queries,positions]=logits.token[0].dims();assert_eq!(batch,1);assert_eq!(queries,endpoints.len());
    let hidden=context.h_final.dims()[2];let device=context.h_final.device();
    for field in 0..4 {
        let mut bias=vec![0.0f32;queries*positions];
        for query in 0..queries {bias[query*positions+endpoints[query][field].token]=1024.0;}
        logits.token[field]=logits.token[field].clone()+Tensor::from_data(TensorData::new(bias,[1,queries,positions]),&device);
        let offsets=Tensor::<1,Int>::from_data(TensorData::new(endpoints.iter().map(|fields|fields[field].byte_offset as i32).collect::<Vec<_>>(),[queries]),&device);
        let byte_bias=context.offset_features.clone().select(0,offsets).reshape([1,queries,hidden])*1024.0;
        logits.byte_queries[field]=logits.byte_queries[field].clone()+byte_bias;
        logits.byte[field]=head.byte_logits(logits.byte_queries[field].clone(),context,
            logits.token[field].clone().argmax(2).reshape([1,queries]));
    }
}
fn refresh_terminal_circuit(fixture:&mut Fixture) {
    let valid=fixture.plan.tensors(&fixture.context.h_final.device()).slot_valid;
    let tables=fixture.model.denoiser.joint_circuit.endpoint_tables(&fixture.context);
    let supplied=fixture.refinement.initial_pointers.circuit_evidence(&valid);
    let terminal=fixture.refinement.rounds.last_mut().unwrap();
    terminal.circuit=fixture.model.denoiser.joint_circuit.call(terminal.output.hidden.clone(),
        terminal.output.annotations.relation.clone(),&terminal.output.pointers.token,&tables,&valid,&supplied);
    let (relation,tokens)=terminal.circuit.conditional_log_marginals(&supplied,true);
    terminal.conditional_relation=Some(relation);terminal.conditional_tokens=Some(tokens);
    terminal.supplied=supplied;
    terminal.pointers=fixture.refinement.initial_pointers.clone();
}


fn prepare_fixture_head_batch(fixture:&Fixture,candidates:&dre_relations::boundary_pair::BoundaryCandidates,
    boundary:&dre_relations::boundary_pair::BoundaryPairOutput)->crate::learned_output::PreparedOutputHeads {
    let terminal=fixture.refinement.rounds.last().unwrap();let last=&terminal.output;
    let source_documents=[SourcePointerDocument {row:0,document:0,first_token:0,
        text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
    let facts=crate::guidance::record_facts(&fixture.example.record);
    let supplied=fixture.example.record.entities.iter().enumerate().map(|(entity,record)|crate::learned_output::ProvidedEntity {
        row:0,document:0,entity,id:format!("e{entity}"),
        mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),facts:Some(facts[entity].clone()),
    }).collect::<Vec<_>>();
    crate::learned_output::prepare_head_batch(&fixture.model,&fixture.config,&fixture.plan,&fixture.pairs,
        &fixture.context,last,&terminal.circuit,&terminal.supplied,candidates,boundary,&source_documents,Some(&supplied),None,Some(&fixture.refinement.commit)).unwrap()
}
fn run(fixture:&Fixture)->LearnedHeadObjective {
    let documents=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:fixture.provided}];
    let source_documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
    objective(LearnedHeadInputs {model:&fixture.model,config:&fixture.config,plan:&fixture.plan,pairs:&fixture.pairs,context:&fixture.context,
        refinement:&fixture.refinement,examples:std::slice::from_ref(&fixture.example),documents:&documents,source_documents:&source_documents,
        boundary_gold:&fixture.gold,omitted_gold:&fixture.omitted,provided:fixture.provided,profile_context:profile::Context::default()}).unwrap()
}
fn assert_nonzero<const D:usize>(value:Tensor<D>) {
    let values=host(value);assert!(values.iter().all(|value|value.is_finite()));assert!(values.iter().any(|value|value.abs()>1e-9));
}

#[test]
fn exp004_joint_root_output_objective_trains_all_four_heads_and_encoder_boundary_path_cpu() {
    let fixture=head_fixture(false);let losses=run(&fixture);
    assert_eq!(losses.known,[4,2,1,6],"every actual output head must receive its known decoded targets");
    assert_eq!(losses.positive,[4,2,0,1]);
    let total=losses.boundary+losses.fact+losses.duplicate+losses.entity;
    assert!(host(total.clone())[0].is_finite());let gradients=total.backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.fact_output_decider.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.duplicate_fact_detector.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).expect("joint boundary/link loss must reach encoder streams"));
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
}

#[test]
fn exp004_retained_roles_restrict_candidates_keep_writing_statistics_and_skip_missing_gold_cpu() {
    let mut fixture=head_fixture(false);let device=fixture.context.h_final.device();
    let last=&fixture.refinement.rounds.last().unwrap().output;
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,fixture.refinement.rounds.last().unwrap().conditional_tokens(),Some(&fixture.refinement.commit));
    assert_eq!(candidates.scored_roles,vec![0,1,2,3]);
    assert!(host(candidates.field_observed.clone()).iter().all(|&value|value==0.0));
    for (spans,valid) in candidates.spans.iter().zip(&candidates.valid) {
        assert_eq!(valid.iter().filter(|&&value|value).count(),2);
        assert!(valid[0]&&valid[64]);assert!(spans[0].is_some());
    }
    let (gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,false);
    let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
    assert_eq!(targets.count,4);
    let boundary=fixture.model.boundary_pair_scorer.forward(&candidates,&targets.score_gradients);
    let prepared=prepare_fixture_head_batch(&fixture,&candidates,&boundary);
    let stats=host(fixture.refinement.commit.statistics.clone());
    let entropies=host(prepared.fact.entropies);
    let bytes=host(prepared.fact.byte_probabilities);
    for query in 0..2 {for field in 0..4 {
        let summary=query*28+field*7;
        assert_eq!(entropies[query*11+3+field],stats[summary+2]);
        assert_eq!(bytes[query*4+field],stats[summary+4]);
        assert_eq!(entropies[query*11+7+field],stats[summary+6]);
    }}
    for spans in fixture.gold.values_mut(){*spans=vec![(6,13)];}
    let losses=run(&fixture);
    assert_eq!(losses.known[0],0,"an absent retained gold candidate is never relabeled NONE");
    assert_eq!(host(losses.boundary),vec![0.0]);
    let mut writing=fixture.refinement.rounds.last().unwrap().output.clone();
    for field in 0..4{
        writing.pointers.token[field]=writing.pointers.token[field].clone()+Tensor::cat(vec![
            Tensor::zeros([1,2,fixture.context.none],&device),Tensor::full([1,2,1],4096.0,&device)],2);
        writing.pointers.byte[field]=fixture.model.denoiser.pointer_head.byte_logits(
            writing.pointers.byte_queries[field].clone(),&fixture.context,writing.pointers.token[field].clone().argmax(2).reshape([1,2]));
    }
    let mut none=CommitState::empty(1,2,&device);
    let tables=fixture.model.denoiser.joint_circuit.endpoint_tables(&fixture.context);
    let supplied=fixture.refinement.initial_pointers.circuit_evidence(&fixture.plan.tensors(&device).slot_valid);
    let frame=refinement_transition_window(&fixture.refinement.rounds[6].annotations,&fixture.refinement.initial_pointers,writing,
        &mut none,&fixture.context,&fixture.model.denoiser,&tables,&supplied,&fixture.config.schedule(),
        fixture.config.no_relation_label(),&fixture.plan.tensors(&device).slot_valid,7,&Tensor::full([1,2,5],0.5,&device),true,
        RefinementWindow {first_round:0,end_round:8,spans_only:false});
    let none_candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,&frame.output,frame.conditional_tokens(),Some(&none));
    for valid in &none_candidates.valid{
        assert_eq!(valid.iter().filter(|&&value|value).count(),1);assert!(valid[64]);
    }
    let (gold,weights)=boundary_labels(&none_candidates.owners,&fixture.gold,false);
    let targets=BoundaryTargets::new(&none_candidates,&gold,&weights,&device).unwrap();
    assert_eq!(targets.count,0,"retained NONE does not turn an unavailable positive span into a NONE target");
    let output=fixture.model.boundary_pair_scorer.forward(&none_candidates,&targets.score_gradients);
    assert_eq!(output.chosen,vec![None;4]);assert_eq!(host(output.none_probability),vec![1.0;4]);
}

#[test]
fn committed_relation_keeps_label_but_uses_current_circuit_confidence_and_allows_rejection_cpu() {
    use burn::module::Param;
    let mut fixture=fixture_in_mode(true);let device=fixture.context.h_final.device();
    let proposals=Tensor::<3,Int>::from_data(TensorData::new(vec![1,0,0,0,0].repeat(2),[1,2,5]),&device);
    let selected=Tensor::<3,Bool>::from_data(TensorData::new(vec![true,false,false,false,false].repeat(2),[1,2,5]),&device);
    let mut commit=CommitState::empty(1,2,&device);
    commit.write(&proposals,&Tensor::<3,Int>::zeros([1,2,4],&device),&Tensor::zeros([1,2,28],&device),&selected,0);
    fixture.refinement.commit=commit;
    fixture.refinement.rounds.last_mut().unwrap().output.annotations.relation=Tensor::<1>::from_floats([2.0,0.0],&device)
        .reshape([1,1,2]).expand([1,2,2]);
    refresh_terminal_circuit(&mut fixture);
    let terminal=fixture.refinement.rounds.last().unwrap();let last=&terminal.output;
    let expected=host(burn::tensor::activation::softmax(terminal.circuit.relation_given_spans(&terminal.supplied),2));
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,terminal.conditional_tokens(),Some(&fixture.refinement.commit));
    let boundary=candidates.fixed_output();
    let prepared=prepare_fixture_head_batch(&fixture,&candidates,&boundary);
    assert_eq!(prepared.fixed_labels,vec![Some(1);2]);
    assert_eq!(host(prepared.fact.relation_probabilities.clone()),expected,"confidence must use the current circuit, not a writing-call cache");
    assert!(expected[1]<expected[0],"the committed positive label is retained despite a conflicting current mode");
    fixture.model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_data([-1000.0f32],&device)));
    let decided=crate::learned_output::decide_outputs(&fixture.model,&fixture.config,&fixture.plan,&fixture.context,
        &candidates,&prepared,false).unwrap();
    assert!(decided.emitted.iter().all(|&emitted|!emitted));assert_eq!(decided.labels,vec![1;2]);
    let mut absent=CommitState::empty(1,2,&device);
    absent.write(&Tensor::<3,Int>::zeros([1,2,5],&device),&Tensor::<3,Int>::zeros([1,2,4],&device),
        &Tensor::zeros([1,2,28],&device),&selected,0);
    fixture.refinement.commit=absent;
    let empty=prepare_fixture_head_batch(&fixture,&candidates,&boundary);
    assert!(empty.fact_rows.is_empty()&&empty.query_indices.is_empty()&&empty.owner_indices.is_empty());
    assert_eq!(empty.fact.query_hidden.dims(),[0,512]);
    assert_eq!(fixture.model.fact_output_decider.probabilities(&empty.fact).dims(),[0]);
}

#[test]
fn exp004_root_fact_objective_detaches_encoder_pointer_boundary_and_energy_inputs_cpu() {
    let fixture=fixture();let losses=run(&fixture);assert_eq!(losses.known[1],2);
    let gradients=losses.fact.backward();
    assert_nonzero(fixture.model.fact_output_decider.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert!(fixture.streams.grad(&gradients).is_none());
    assert!(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).is_none());
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.denoiser.pointer_head.none.val().grad(&gradients).is_none());
    assert!(fixture.model.energy.local.weight.val().grad(&gradients).is_none());
}

#[test]
fn exp004_root_fact_soft_f1_diagnostic_matches_existing_loss_without_changing_gradients_cpu() {
    let mut fixture=fixture_in_mode(true);
    let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],&device)));
    let losses=run(&fixture);
    assert_eq!((losses.known[1],losses.positive[1]),(2,2));
    let numerator=2.0f64+1e-7;let denominator=3.0f64+1e-7;
    let expected_soft_f1=1.0-numerator/denominator;
    assert!((f64::from(host(losses.fact_soft_f1.clone())[0])-expected_soft_f1).abs()<1e-6);
    assert!(!losses.fact_soft_f1.is_require_grad(),"logging must not retain a second loss gradient path");
    assert!((f64::from(host(losses.fact.clone())[0])-(2.0f64.ln()+expected_soft_f1)).abs()<1e-6);
    let gradients=losses.fact.backward();
    let actual=host(fixture.model.fact_output_decider.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap())[0];
    let expected=-0.5-(denominator-numerator*0.5)/denominator.powi(2);
    assert!((f64::from(actual)-expected).abs()<1e-5,"diagnostic must not add or reweight soft-F1: {actual} != {expected}");
    let targets=binary_targets([Some(true),None,Some(false),None]);
    assert_eq!(binary_counts(&targets),(2,1),"unknown rows must contribute neither denominator nor numerator");
}

#[test]
fn exp004_root_unknown_head_targets_are_constant_zero_without_input_or_head_gradient_cpu() {
    let mut fixture=fixture();fixture.example.record.source="klue".into();fixture.example.record.relations.clear();
    fixture.example.record.entities.clear();fixture.example.entities.clear();fixture.example.gold.clear();fixture.example.candidate_pairs.clear();fixture.gold.clear();
    let losses=run(&fixture);assert_eq!(losses.known,[0;4]);assert_eq!(losses.positive,[0;4]);
    assert_eq!(host(losses.fact_soft_f1.clone()),vec![0.0]);
    assert!(!losses.fact_soft_f1.is_require_grad());
    let total=losses.boundary+losses.fact+losses.duplicate+losses.entity;assert_eq!(host(total.clone()),vec![0.0]);
    let anchor=Tensor::<1>::ones([1],&Device::ndarray().autodiff()).require_grad();let gradients=(total+anchor).backward();
    assert!(fixture.streams.grad(&gradients).is_none());
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.fact_output_decider.output.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.same_entity_linker.output.weight.val().grad(&gradients).is_none());
}

#[test]
fn exp004_root_partial_known_entities_without_rated_relations_train_only_decoded_entity_links_cpu() {
    let mut fixture=fixture();fixture.example.record.source="klue".into();fixture.example.record.relations.clear();
    fixture.example.gold.clear();fixture.example.candidate_pairs.clear();fixture.gold.clear();
    let losses=run(&fixture);assert_eq!(losses.known,[0,0,0,6]);assert_eq!(losses.positive,[0,0,0,1]);
    assert_eq!(host(losses.boundary+losses.fact+losses.duplicate),vec![0.0]);
    let gradients=losses.entity.backward();
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.fact_output_decider.output.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).is_none());
}

#[test]
fn exp004_root_boundary_gold_outside_candidate_set_never_becomes_a_none_negative_cpu() {
    let mut fixture=fixture();
    for spans in fixture.gold.values_mut() {*spans=vec![(19,20)];}
    let losses=run(&fixture);assert_eq!(losses.known[0],0);assert_eq!(host(losses.boundary.clone()),vec![0.0]);
    let anchor=Tensor::<1>::ones([1],&Device::ndarray().autodiff()).require_grad();let gradients=(losses.boundary+anchor).backward();
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
    assert!(fixture.streams.grad(&gradients).is_none());
}

#[test]
fn exp004_root_provided_boundaries_are_fixed_and_never_get_boundary_ce_targets_cpu() {
    let owners=[BoundaryOwner {row:0,document:0,query:0,role:BoundaryRole::Subject},
        BoundaryOwner {row:0,document:0,query:0,role:BoundaryRole::Object}];
    let gold=BoundaryGoldSpans::from([((0,0,0),vec![(1,4)]),((0,0,1),vec![(14,18)])]);
    let (labels,weights)=boundary_labels(&owners,&gold,true);
    assert!(labels.iter().all(|label|matches!(label,BoundaryGold::Unknown)));assert_eq!(weights,vec![0.0,0.0]);
    let (labels,weights)=boundary_labels(&owners,&gold,false);
    assert!(labels.iter().all(|label|matches!(label,BoundaryGold::Spans(_))));assert_eq!(weights,vec![1.0,1.0]);
}

#[test]
fn exp004_root_matching_overflow_omits_only_unassigned_available_gold_cpu() {
    let endpoint=PointerEndpoint {token:0,byte_offset:0};
    let span=SpanTarget {start:endpoint,end:PointerEndpoint {token:0,byte_offset:1}};
    let identities=(0..3).map(|object|GoldTriple {subject:0,object,label:1}).collect::<Vec<_>>();
    let gold=vec![QueryGold {label:1,subject:vec![span],object:vec![span],evidence:Vec::new()},
        QueryGold {label:1,subject:vec![span],object:vec![span],evidence:Vec::new()},
        QueryGold {label:1,subject:Vec::new(),object:vec![span],evidence:Vec::new()}];
    let matching=match_queries(&gold,&[0],|_,_|0.0,|_,_,_|0.0).unwrap();
    assert_eq!(matching.overflow_gold,1);assert_eq!(matching.unavailable_gold,1);
    let omitted=omitted_identities(&identities,&gold,&matching);
    assert_eq!(omitted.len(),1);assert!(!omitted.contains(&identities[matching.matches[0].gold]));
    assert!(!omitted.contains(&identities[2]),"unavailable targets are not silently counted as overflow");
}

#[test]
fn exp004_root_overflow_fact_has_no_fact_duplicate_or_boundary_loss_but_keeps_entity_identity_cpu() {
    let mut fixture=fixture();
    fixture.omitted.insert((0,0),BTreeSet::from([GoldTriple {subject:0,object:2,label:1}]));
    fixture.gold.remove(&(0,1,0));fixture.gold.remove(&(0,1,1));
    let losses=run(&fixture);
    assert_eq!(losses.known,[2,1,0,6]);assert_eq!(losses.positive,[2,1,0,1]);
    assert_eq!(host(losses.duplicate),vec![0.0]);
}

#[test]
fn exp004_root_boundary_objective_alone_reaches_encoder_readout_parameters_cpu() {
    let fixture=fixture();let losses=run(&fixture);assert_eq!(losses.known[0],4);
    let gradients=losses.boundary.backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
    assert!(fixture.model.fact_output_decider.output.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.same_entity_linker.output.weight.val().grad(&gradients).is_none());
}

#[test]
fn exp004_root_provided_boundaries_stay_fixed_and_energy_cache_keeps_encoder_gradients_cpu() {
    let fixture=fixture_in_mode(true);let losses=run(&fixture);
    assert_eq!(losses.known,[0,2,1,3]);assert_eq!(losses.positive,[0,2,0,0]);
    assert_eq!(host(losses.boundary),vec![0.0]);
    let cache=losses.rank_cache.expect("provided energy ranking must reuse the actual local projection");
    let gradients=cache.local_energy.square().mean().backward();
    assert_nonzero(fixture.model.energy.local.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
    assert!(fixture.model.pairs.pair_projection.weight.val().grad(&gradients).is_none(),"cached projection must preserve pair-parameter freeze");
}

#[test]
fn root_joint_event_training_reaches_circuit_and_retained_output_heads_cpu() {
    let fixture=fixture();let heads=run(&fixture);let device=fixture.context.h_final.device();
    let values=(0..2).flat_map(|query| {
        let subject=fixture.context.span_endpoints(0,0,1,4)[0];
        let object=fixture.context.span_endpoints(0,0,if query==0 {14}else{20},if query==0 {18}else{23})[0];
        [1,subject[0].token as i64,subject[1].token as i64,object[0].token as i64,object[1].token as i64]
    }).collect();
    let events=dre_relations::joint_circuit::JointGoldEvents::from_host(vec![0,1],values,vec![0,1],vec![true;10],2,&device);
    let joint=fixture.refinement.rounds.iter().fold(Tensor::zeros([1],&device),|sum,round|
        sum+round.circuit.joint_nll_from_call(&events,&round.supplied).0/8.0);
    let gradients=(heads.boundary+heads.fact+heads.duplicate+heads.entity+joint).backward();
    assert_nonzero(fixture.model.denoiser.joint_circuit.relation_table.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.fact_output_decider.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.duplicate_fact_detector.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
}

#[test]
fn exp004_root_zero_boundary_targets_keep_duplicate_encoder_span_gradients_without_score_gradients_cpu() {
    for provided in [false,true] {
    let mut fixture=fixture_in_mode(provided);fixture.gold.clear();
    // Isolate the selected-span route: duplicate query and relation inputs cannot reach the encoder.
    let last=&mut fixture.refinement.rounds.last_mut().unwrap().output;
    last.hidden=last.hidden.clone().inner().autodiff();
    last.annotations.relation=last.annotations.relation.clone().inner().autodiff();
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.is_require_grad());
    let losses=run(&fixture);
    assert_eq!(losses.known[0],0);assert_eq!(losses.known[2],1);assert_eq!(host(losses.boundary),vec![0.0]);
    let gradients=losses.duplicate.backward();
    assert_nonzero(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).expect("selected spans must pool original encoder features"));
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert!(fixture.model.boundary_pair_scorer.mlp.first.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.boundary_pair_scorer.attention_query.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.denoiser.relation_head.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.is_require_grad(),
        "the temporary scoring view must not change the trainable original module");
    }
}

#[test]
fn exp004_root_observed_roles_bypass_scoring_and_feed_fixed_fact_confidences_cpu() {
    let fixture=fixture_in_mode(true);let last=&fixture.refinement.rounds.last().unwrap().output;
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,fixture.refinement.rounds.last().unwrap().conditional_tokens(),None);
    assert_eq!(candidates.owners.len(),4);assert!(candidates.scored_roles.is_empty());
    assert!(candidates.spans.is_empty()&&candidates.valid.is_empty(),
        "supplied roles must not allocate top-eight candidate rows");
    let boundary=candidates.fixed_output();
    assert_eq!(boundary.logits.dims(),[0,65]);assert_eq!(boundary.probabilities.dims(),[0,65]);
    assert_eq!(boundary.chosen,vec![Some((1,4)),Some((14,18)),Some((1,4)),Some((20,23))]);
    let prepared=prepare_fixture_head_batch(&fixture,&candidates,&boundary);
    assert_eq!(host(prepared.fact.span_probabilities),vec![1.0;4]);
    assert_eq!(host(prepared.fact.none_probabilities),vec![0.0;4]);
    assert_eq!(host(prepared.fact.byte_probabilities),vec![1.0;8]);
    for row in host(prepared.fact.entropies).chunks_exact(11) {
        assert!(row[0].is_finite());
        assert!(row[1..].iter().all(|&value|value==0.0),
            "fixed span, token and byte entropy must not report raw uncertain predictions");
    }
}

#[test]
fn exp004_root_source_fixture_keeps_unobserved_gold_choices_and_real_head_gradients_cpu() {
    let fixture=fixture();let device=fixture.context.h_final.device();
    assert!(host(fixture.refinement.initial_pointers.observed().clone()).iter().all(|&value|value==0.0));
    let ties=Tensor::<2>::full([1,3],1e12,&device).argmax(1).into_data().try_to_vec_as::<i32>().unwrap();
    assert_eq!(ties,vec![0],"the CPU fixture deliberately uses the backend's first-equal-maximum contract");
    let last=&fixture.refinement.rounds.last().unwrap().output;
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,fixture.refinement.rounds.last().unwrap().conditional_tokens(),None);
    assert_eq!(candidates.scored_roles,vec![0,1,2,3]);
    let (gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,false);
    let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();assert_eq!(targets.count,4);
    let output=fixture.model.boundary_pair_scorer.forward(&candidates,&targets.score_gradients);
    let scores=host(output.logits.clone());let mut finite=0;
    for score in scores {if score.is_finite() {finite+=1;assert_eq!(score,1e12);}else{assert_eq!(score,f32::NEG_INFINITY);}}
    assert!(finite>4,"the fixture must compare real alternatives, not a one-option shortcut");
    assert_eq!(output.chosen,vec![Some((1,4)),Some((14,18)),Some((1,4)),Some((20,23))],
        "gold annotations are fixed independently of the prediction and must remain exact raw spans");
    let gradients=targets.loss(&output).backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.mlp.first.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.boundary_pair_scorer.attention_query.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
}

#[test]
fn exp004_root_partial_provided_ranking_keeps_original_pairs_labels_and_encoder_gradients_cpu() {
    let mut fixture=fixture_in_mode(true);let device=fixture.context.h_final.device();
    fixture.example.record.source="klue".into();
    let original_record=serde_json::to_value(&fixture.example.record).unwrap();
    let positions=fixture.context.none+1;
    fixture.refinement.initial_pointers.set_observed(fixture.refinement.initial_pointers.observed().clone()
        .slice_assign([0..1,0..1,0..2],Tensor::zeros([1,1,2],&device)));
    fixture.refinement.initial_pointers.visibility=fixture.refinement.initial_pointers.visibility.clone()
        .slice_assign([0..1,0..1,0..2],Tensor::zeros([1,1,2],&device));
    for field in 0..2 {
        fixture.refinement.initial_pointers.set_token(field,fixture.refinement.initial_pointers.token()[field].clone()
            .slice_assign([0..1,0..1,0..positions],fixture.context.prior.clone().slice([0..1,0..1,0..positions])));
    }
    // A fixed, independently specified source span is not any supplied alias.
    let predicted=fixture.context.span_endpoints(0,0,6,13)[0];
    let subject=fixture.context.span_endpoints(0,0,1,4)[0];
    let objects=[fixture.context.span_endpoints(0,0,14,18)[0],fixture.context.span_endpoints(0,0,20,23)[0]];
    let endpoints=[[predicted[0],predicted[1],objects[0][0],objects[0][1]],
        [subject[0],subject[1],objects[1][0],objects[1][1]]];
    fixture.model.boundary_pair_scorer.score_projection.bias=Some(burn::module::Param::from_tensor(Tensor::full([1],1e12,&device)));
    control_endpoints(&fixture.model.denoiser.pointer_head,&fixture.context,
        &mut fixture.refinement.rounds.last_mut().unwrap().output.pointers,&endpoints);
    refresh_terminal_circuit(&mut fixture);
    let last=&fixture.refinement.rounds.last().unwrap().output;
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,fixture.refinement.rounds.last().unwrap().conditional_tokens(),None);
    assert_eq!(candidates.scored_roles,vec![0],"only the genuinely unobserved subject needs prediction");
    let (gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,true);
    let boundary_targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
    assert_eq!(boundary_targets.count,0);assert_eq!(boundary_targets.score_gradients,vec![false]);
    let boundary=fixture.model.boundary_pair_scorer.forward(&candidates,&boundary_targets.score_gradients);
    assert_eq!(boundary.chosen,vec![Some((6,13)),Some((14,18)),Some((1,4)),Some((20,23))]);
    let prepared=prepare_fixture_head_batch(&fixture,&candidates,&boundary);
    let row=&prepared.fact_rows[0];let mention_index=row.subject_mention.unwrap();
    let mention=&prepared.link_batch.mentions()[mention_index];
    assert_eq!((mention.byte_start,mention.byte_end,mention.text.as_str()),(6,13,"founded"));
    assert_eq!(&fixture.example.record.text[mention.byte_start..mention.byte_end],mention.text);
    assert_eq!(prepared.observed_entities[mention_index],None);
    assert_eq!(entity_identity(&fixture.example.record,std::iter::once((6,13))),super::super::head_targets::EntityIdentity::Missing);
    assert_eq!(entity_identity(&fixture.example.record,std::iter::once((1,4))),super::super::head_targets::EntityIdentity::Known(0));
    let (new_subject,object)=prepared.prelink_pairs[0].unwrap();
    assert!(new_subject>=fixture.example.record.entities.len());assert_eq!(object,1);
    assert_eq!(prepared.prelink_pairs[1],Some((0,2)),"unaffected supplied identities must not change");
    let unknown=&prepared.prelink_facts[0][0][new_subject];
    assert_eq!(unknown.provenance,dre_relations::factor_constraints::TypeProvenance::Unknown);
    assert!(unknown.canonical_id.is_none()&&unknown.types.is_empty()&&!unknown.types_complete);
    let facts=prepared.fact_rows.iter().map(|row|fact_target(&fixture.example.record,&fixture.config,
        row.positive_label,row.subject_span,row.object_span,None)).collect::<Vec<_>>();
    assert_eq!(facts[0].value,None,"a source-only prediction is not an invented partial-source negative");
    assert_eq!(facts[1].value,Some(true));
    let duplicates=duplicate_targets(&facts.iter().map(|target|target.gold.map(|gold|DuplicateIdentity {
        document:0,subject:gold.subject,object:gold.object,relation:gold.label,
    })).collect::<Vec<_>>(),&prepared.duplicate_pairs);
    assert_eq!(duplicates.weights,vec![0.0],"the real mixed pair is unknown, not a negative training example");
    let identities=prepared.link_batch.mentions().iter().map(|mention|entity_identity(&fixture.example.record,
        std::iter::once((mention.byte_start,mention.byte_end))).known()).collect::<Vec<_>>();
    assert_eq!(identities[mention_index],None);
    let links=link_targets(&prepared.link_batch,&identities);assert_eq!(links.len(),6);
    assert_eq!(links.iter().filter(|target|matches!(target,LinkTarget::Unknown)).count(),3);
    let expected=host(fixture.model.energy.local.forward(fixture.pairs.pairs.clone().cast(burn::tensor::DType::F32)));
    let plain_source=fixture.context.h_final.clone().inner();let plain_device=plain_source.device();
    let tokens=fixture.example.tokenized.len();let layout=DocumentLayout::one_document_per_row(&[tokens],tokens);
    let align=|start,end|dre_relations::plan::raw_covers_to_tokens(fixture.offsets.iter().copied(),start,end).unwrap();
    let decoded_plan=SlotPlan::new(&layout,&[vec![DocumentEntities {entities:vec![
        Entity::provided(vec![align(6,13)]),Entity::provided(vec![align(14,18)])]}]],
        &Candidates::Supplied(vec![vec![vec![(0,1)]]])).unwrap();
    let decoded=fixture.model.pairs.valid().forward(plain_source,&decoded_plan.tensors(&plain_device)).pairs;
    let decoded_expected=host(fixture.model.energy.valid().local.forward(decoded));
    let actual_feature_energy=host(prepared.full_local_energy);let labels=fixture.config.ontology.labels.len();
    assert_eq!(&actual_feature_energy[..labels],decoded_expected.as_slice(),"affected feature context must use the actual decoded spans");
    assert_eq!(&actual_feature_energy[labels..],&expected[labels..],"unaffected supplied context must remain exact");
    assert!(actual_feature_energy[..labels].iter().zip(&expected).any(|(actual,original)|(actual-original).abs()>1e-6));
    let selected_values=(0..2).flat_map(|query| {
        let subject=boundary.chosen_tokens[2*query];let object=boundary.chosen_tokens[2*query+1];
        [0,subject[0] as i64,subject[1] as i64,object[0] as i64,object[1] as i64]
    }).collect();
    let selected_spans=dre_relations::joint_circuit::CircuitEvidence::from_host(selected_values,
        vec![false,true,true,true,true].repeat(2),1,2,&device);
    let expected_proposal=host(burn::tensor::activation::softmax(
        fixture.refinement.rounds.last().unwrap().circuit.relation_given_spans(&selected_spans),2));
    let targets=RelationTargets::new(&fixture.plan,&fixture.example.gold,labels,
        fixture.config.no_relation_label(),fixture.config.train.denoiser.no_relation_weight).unwrap();
    for slot in 0..2 {assert!(targets.relation_weight(slot)>0.0);assert_eq!(targets.labels(slot),&[1]);}
    let cache=run(&fixture).rank_cache.expect("partial supplied episodes must retain their original ranking task");
    assert_eq!(host(cache.local_energy.clone()),expected,
        "actual decoded Fact contexts must never be ranked under the original supplied-pair labels");
    assert_eq!(host(cache.proposal),expected_proposal,"ranking retains the native chosen-span circuit proposal");
    assert_eq!(serde_json::to_value(&fixture.example.record).unwrap(),original_record);
    let gradients=cache.local_energy.square().mean().backward();
    assert_nonzero(fixture.model.energy.local.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
    assert!(fixture.model.pairs.pair_projection.weight.val().grad(&gradients).is_none());
}

#[test]
fn exp004_root_provided_onehot_fact_features_and_real_head_gradients_are_finite_cpu() {
    let mut fixture=fixture_in_mode(true);let device=fixture.context.h_final.device();
    assert_eq!(fixture.config.ontology.labels.len(),2);
    fixture.refinement.rounds.last_mut().unwrap().output.annotations.relation=Tensor::from_data(
        TensorData::new(vec![-1024.0,0.0,-1024.0,0.0],[1,2,2]),&device);
    refresh_terminal_circuit(&mut fixture);
    let last=&fixture.refinement.rounds.last().unwrap().output;
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,last,fixture.refinement.rounds.last().unwrap().conditional_tokens(),None);
    assert!(candidates.scored_roles.is_empty());
    let fixed=candidates.fixed_output();let prepared=prepare_fixture_head_batch(&fixture,&candidates,&fixed);
    assert_eq!(host(prepared.fact.relation_probabilities.clone()),vec![0.0,1.0,0.0,1.0]);
    assert_eq!(host(prepared.fact.entropies.clone()),vec![0.0;22],
        "provided one-hot span/token/byte and exact one-hot relation entropy must be finite zero");
    let groups=[("query_hidden",&prepared.fact.query_hidden),("relation",&prepared.fact.relation_probabilities),
        ("span",&prepared.fact.span_probabilities),("none",&prepared.fact.none_probabilities),
        ("byte",&prepared.fact.byte_probabilities),("entropies",&prepared.fact.entropies),
        ("local_relation_energy",&prepared.fact.local_energy),("incident_energy",&prepared.fact.energy_terms),
        ("geometry",&prepared.fact.geometry)];
    for (name,input) in groups {
        assert!(host(input.clone()).iter().all(|value|value.is_finite()),"{name} contains nonfinite provided features");
    }
    let probabilities=host(fixture.model.fact_output_decider.probabilities(&prepared.fact));
    assert!(probabilities.iter().all(|value|value.is_finite()&&(0.0..=1.0).contains(value)));
    let loss=fixture.model.fact_output_decider.loss(&prepared.fact,
        &KnownBinaryTargets {labels:vec![1.0;2],weights:vec![1.0;2]});
    assert!(host(loss.bce.clone()).iter().all(|value|value.is_finite()));
    assert!(host(loss.soft_f1.clone()).iter().all(|value|value.is_finite()));
    let gradients=loss.total.backward();
    assert_nonzero(fixture.model.fact_output_decider.mlp.first.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.fact_output_decider.mlp.second.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.fact_output_decider.output.weight.val().grad(&gradients).unwrap());
    for (name,input) in groups {assert!(input.grad(&gradients).is_none(),"{name} must remain detached from Fact supervision");}
    assert!(fixture.streams.grad(&gradients).is_none());
}

#[test]
fn exp004_a5_fact_reduction_weights_documents_not_pair_counts_cpu() {
    let device=Device::ndarray().autodiff();
    let logits=Tensor::<1>::from_floats([0.0,10.0,-5.0],&device).require_grad();
    let targets=KnownBinaryTargets {labels:vec![1.0,f32::NAN,0.0,1.0],weights:vec![1.0,0.0,1.0,1.0]};
    let (losses,soft)=document_binary_losses(logits.clone(),&targets,&[(0,0),(0,1),(0,1)],true);
    assert_eq!(losses.documents.len(),2);assert_eq!(soft.documents.len(),2);
    let binary=|values:Tensor<1>,labels|dre_relations::learned_output::binary_bce_soft_f1(values,
        &KnownBinaryTargets {labels,weights:vec![1.0;2]});
    let first=dre_relations::learned_output::binary_bce_soft_f1(logits.clone().slice([0..1]),
        &KnownBinaryTargets {labels:vec![1.0],weights:vec![1.0]});
    let second=binary(logits.clone().slice([1..3]),vec![0.0,1.0]);
    let actual=losses.losses.sum();
    assert!((host(actual.clone())[0]-host(first.total+second.total)[0]).abs()<1e-6,
        "a document with twice as many known pair rows receives the same document weight");
    assert!((host(soft.losses.sum())[0]-host(first.soft_f1+second.soft_f1)[0]).abs()<1e-6);
    let gradients=actual.backward();assert!(host(logits.grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));
}

#[test]
fn a5_boundary_round_objective_reuses_source_projection_and_preserves_round_targets_cpu() {
    let mut fixture=head_fixture(false);let device=fixture.context.h_final.device();
    fixture.refinement.rounds.truncate(3);
    fixture.model.boundary_pair_scorer.mlp.first_dropout.prob=0.0;
    fixture.model.boundary_pair_scorer.mlp.second_dropout.prob=0.0;
    // One predicted role has no supervision; retained roles still use their writing-round candidates.
    fixture.gold.remove(&(0,1,1));
    let documents=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}];
    let source_documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
    let inputs=LearnedHeadInputs {model:&fixture.model,config:&fixture.config,plan:&fixture.plan,pairs:&fixture.pairs,context:&fixture.context,
        refinement:&fixture.refinement,examples:std::slice::from_ref(&fixture.example),documents:&documents,source_documents:&source_documents,
        boundary_gold:&fixture.gold,omitted_gold:&fixture.omitted,provided:false,profile_context:profile::Context::default()};
    let mut expected=Tensor::zeros([1],&device);let mut known=[0;4];let mut positive=[0;4];
    for round in 0..3 {
        let losses=objective_impl(inputs,Some(round),None,None).unwrap();
        expected=expected+losses.document_losses.unwrap().into_iter().next().unwrap().losses.sum()/3.0;
        for head in 0..4 {known[head]+=losses.known[head];positive[head]+=losses.positive[head];}
    }
    let actual=mentions_first_objective(inputs,None).unwrap();
    let snapshot=actual.final_boundary_snapshot.as_ref().expect("last source boundary commitment snapshot");
    let commit=&fixture.refinement.rounds.last().unwrap().commit;
    assert_eq!(snapshot.known,commit.known.clone().int().to_data().try_to_vec_as::<i32>().unwrap());
    assert_eq!(snapshot.values,commit.values.to_data().try_to_vec_as::<i32>().unwrap());
    assert_eq!(snapshot.bytes,commit.bytes.to_data().try_to_vec_as::<i32>().unwrap());
    assert_eq!(snapshot.statistics,commit.statistics.to_data().try_to_vec_as::<f32>().unwrap());
    assert_eq!(actual.known,known);assert_eq!(actual.positive,positive);
    assert!(known[0]>0&&known[0]<12,"known and prediction-only boundary roles must coexist");
    let expected=host(expected)[0];let value=host(actual.boundary.clone())[0];
    assert!(value.is_finite()&&(value-expected).abs()<2e-5+2e-4*expected.abs(),"{value} != {expected}");
    assert_eq!(host(actual.fact),vec![0.0]);assert_eq!(host(actual.duplicate),vec![0.0]);assert_eq!(host(actual.entity),vec![0.0]);
    let gradients=actual.boundary.backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.mlp.first.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.boundary_pair_scorer.width_embedding.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).expect("shared boundary source projection must remain differentiable"));
}

#[test]
fn a5_document_round_reduction_preserves_eligibility_values_gradients_and_tape_cpu() {
    let device=Device::ndarray().autodiff();
    let owners=[vec![(0,0),(0,1),(1,0)],vec![(0,0),(1,0)],vec![(0,1),(1,0)]];
    let evaluate=|batched:bool| {
        let inputs=owners.iter().enumerate().map(|(round,documents)|Tensor::<1>::from_data(
            TensorData::new((0..documents.len()).map(|index|(round*3+index+1) as f32/8.0).collect::<Vec<_>>(),[documents.len()]),&device).require_grad()).collect::<Vec<_>>();
        let before=burn::backend::autodiff::profile::registration_counts();
        let loss=if batched {
            mean_document_rounds(owners.iter().zip(&inputs).map(|(documents,losses)|DocumentLosses {
                documents:documents.clone(),losses:losses.clone()}).collect(),&device)
        }else {
            let mut documents=BTreeMap::<(usize,usize),(Tensor<1>,usize)>::new();
            for (owners,input) in owners.iter().zip(&inputs) {
                for (row,&owner) in owners.iter().enumerate() {
                    let entry=documents.entry(owner).or_insert_with(||(Tensor::zeros([1],&device),0));
                    entry.0=entry.0.clone()+input.clone().slice([row..row+1]);entry.1+=1;
                }
            }
            documents.into_values().fold(Tensor::zeros([1],&device),|sum,(loss,count)|sum+loss/count as f64)
        };
        let after=burn::backend::autodiff::profile::registration_counts();
        let value=host(loss.clone());let gradients=loss.backward();
        (value,inputs.iter().map(|input|host(input.grad(&gradients).unwrap())).collect::<Vec<_>>(),(after.0-before.0,after.1-before.1))
    };
    let old=evaluate(false);let new=evaluate(true);
    assert_eq!(new.0,old.0);assert_eq!(new.1,old.1);
    assert_eq!(new.1,vec![vec![0.5,0.5,1.0/3.0],vec![0.5,1.0/3.0],vec![0.5,1.0/3.0]]);
    eprintln!("document_rounds registration_counts old={:?} new={:?}",old.2,new.2);
    if old.2.0>0 {assert!(new.2.0<old.2.0);assert!(new.2.1<old.2.1);}
    let empty=mean_document_rounds(Vec::new(),&device);
    assert_eq!(host(empty),vec![0.0]);
}

#[test]
fn a5_boundary_document_batch_matches_known_union_losses_gradients_and_tape_cpu() {
    let fixture=head_fixture(false);let device=fixture.context.h_final.device();
    let terminal=fixture.refinement.rounds.last().unwrap();
    let mut candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,&terminal.output,terminal.conditional_tokens(),None);
    let (mut gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,false);
    gold[1]=BoundaryGold::Unknown;
    for (owner,(row,document)) in candidates.owners.iter_mut().zip([(0,0),(0,0),(0,1),(1,0)]) {
        owner.row=row;owner.document=document;
    }
    let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
    let rows=candidates.scored_roles.len();
    let raw=(0..rows).flat_map(|row|(0..65).map(move |option|if row==1 {f32::NAN}
        else {((row*17+option*13)%41) as f32/19.0})).collect::<Vec<_>>();
    let evaluate=|batched:bool| {
        let logits=Tensor::from_data(TensorData::new(raw.clone(),[rows,65]),&device).require_grad();
        let before=burn::backend::autodiff::profile::registration_counts();
        let losses=if batched {boundary_document_losses(&candidates,&targets,&logits).losses}else {
            let mut losses=Vec::new();
            for document in [(0,0),(0,1),(1,0)] {
                let weights=candidates.owners.iter().zip(&weights).map(|(owner,&weight)|
                    if (owner.row,owner.document)==document {weight}else{0.0}).collect::<Vec<_>>();
                let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
                let output=dre_relations::boundary_pair::BoundaryPairOutput {logits:logits.clone(),
                    probabilities:Tensor::zeros([0,65],&device),selected_indices:Tensor::zeros([0],&device),
                    chosen:Vec::new(),chosen_tokens:Vec::new(),selected_span_features:Tensor::zeros([0,0],&device),
                    selected_byte_probability:Tensor::zeros([0,2],&device),selected_probability:Tensor::zeros([0],&device),
                    selected_byte_entropies:Tensor::zeros([0,2],&device),selected_byte_offsets:Tensor::zeros([0,2],&device),
                    none_probability:Tensor::zeros([0],&device),entropies:Tensor::zeros([0],&device)};
                losses.push(targets.loss(&output));
            }
            Tensor::cat(losses,0)
        };
        let after=burn::backend::autodiff::profile::registration_counts();
        let values=host(losses.clone());let gradients=losses.sum().backward();
        (values,host(logits.grad(&gradients).unwrap()),(after.0-before.0,after.1-before.1))
    };
    let old=evaluate(false);let new=evaluate(true);
    assert_eq!(new.0,old.0);
    for (&actual,&expected) in new.1.iter().zip(&old.1) {assert!((actual-expected).abs()<1e-6);}
    assert_eq!(&new.1[65..130],&[0.0;65],"unknown dirty logits are selected out, not masked after nonlinear arithmetic");
    eprintln!("boundary_document registration_counts old={:?} new={:?}; documents=3 known_rows=3",old.2,new.2);
    if old.2.0>0 {assert!(new.2.0<old.2.0);assert!(new.2.1<old.2.1);}
}

#[test]
fn a5_boundary_multidocument_union_matches_base_values_gradients_and_round_eligibility_cpu() {
    use dre_relations::boundary_pair::BoundaryPairScorer;
    use dre_relations::pointer::{PointerHead,PointerLogits};
    use burn::tensor::activation::log_softmax;
    let device=Device::ndarray().autodiff();device.seed(20261024);
    let layout=DocumentLayout::packed(vec![vec![5;5],vec![5;3]],32);
    let plan=SlotPlan::queries(&layout,&[vec![4,3,2,2,1],vec![3,2,1]]).unwrap().with_slot_padding(16);
    let offsets=[(0,1),(0,1),(1,2),(2,3),(3,4)];
    let mut documents=Vec::new();
    for row in 0..2 {for document in 0..if row==0 {5}else{3} {
        documents.push(SourcePointerDocument {row,document,first_token:document*5,text:"ABCD",token_offsets:&offsets});
    }}
    let source=Tensor::from_data(TensorData::new((0..2*32*4).map(|index| {
        let row=index/(32*4);let token=index/4%32;
        if token<if row==0 {25}else{15} {(token/5*7+index%4) as f32/19.0}else{f32::NAN}
    }).collect::<Vec<_>>(),[2,32,4]),&device);
    let head=PointerHead::new(4,&device);
    let context=SourcePointerContext::new(&plan,source,&documents,head.none.val()).unwrap();
    let hidden=Tensor::from_data(TensorData::new((0..2*16*4).map(|index| {
        let row=index/(16*4);let query=index/4%16;
        if query<if row==0 {12}else{6} {(index%23) as f32/31.0}else{f32::NAN}
    }).collect::<Vec<_>>(),[2,16,4]),&device);
    let scores=Tensor::from_data(TensorData::new((0..2*16*33).map(|index|4.0-(index%33) as f32/9.0)
        .collect::<Vec<_>>(),[2,16,33]),&device).mask_fill(context.outside.clone(),f32::NEG_INFINITY);
    let step=PointerStepOutput {hidden:hidden.clone(),pointers:PointerLogits {
        token:std::array::from_fn(|_|scores.clone()),byte:std::array::from_fn(|_|Tensor::zeros([2,16,2],&device)),
        byte_queries:std::array::from_fn(|field|hidden.clone()+Tensor::from_data(TensorData::new(
            if field%2==0 {vec![0.0,32.0,0.0,0.0]}else{vec![32.0,0.0,0.0,0.0]},[1,1,4]),&device)),
    },annotations:StepOutput {relation:Tensor::zeros([2,16,3],&device),
        evidence_start:Tensor::zeros([2,16,32],&device),evidence_end:Tensor::zeros([2,16,32],&device)}};
    let conditional=std::array::from_fn(|field|log_softmax(step.pointers.token[field].clone(),2));
    let candidates=BoundaryPairScorer::new(4,&device).candidates_unobserved(&head,&context,&PointerState::masked(&context),
        &step,&conditional,None);
    assert_eq!(candidates.owners.len(),36,"physical query padding never becomes a loss row");
    let mut duplicate_events=0;
    let gold=candidates.scored_roles.iter().enumerate().map(|(row,&full)| {
        if full%9==0 {return BoundaryGold::Unknown;}
        if full%11==1 {return BoundaryGold::Spans(vec![(99,100)]);}
        if full%13==2 {return BoundaryGold::None;}
        let mut spans=BTreeMap::<RawSpan,usize>::new();
        for option in 0..64 {if candidates.valid[row][option] {
            if let Some(span)=candidates.spans[row][option] {*spans.entry(span).or_default()+=1;}
        }}
        let span=spans.into_iter().find_map(|(span,count)|(count>1).then_some(span)).expect("equivalent source coordinates");
        duplicate_events+=1;BoundaryGold::Spans(vec![span])
    }).collect::<Vec<_>>();
    assert!(duplicate_events>16,"several gold events must contain multiple equivalent options");
    let weights=(0..gold.len()).map(|full|if full%10==3 {0.0}else{0.25+(full%7) as f32}).collect::<Vec<_>>();
    let round_weights=(0..3).map(|round|candidates.owners.iter().zip(&weights).map(|(owner,&weight)|
        if round>0&&(owner.row+owner.document+round)%4==0 {0.0}else{weight}).collect::<Vec<_>>()).collect::<Vec<_>>();
    let targets=round_weights.iter().map(|weights|BoundaryTargets::new(&candidates,&gold,weights,&device).unwrap()).collect::<Vec<_>>();
    let rows=candidates.scored_roles.len();
    let raw=targets.iter().enumerate().map(|(round,target)|(0..rows).flat_map(|row| {
        let valid=&candidates.valid[row];let known=target.score_gradients[row];
        (0..65).map(move |option|if !known {if row%2==0 {f32::NAN}else{f32::NEG_INFINITY}}
            else if !valid[option] {f32::NEG_INFINITY}
            else {match round {0=>((row*17+option*13)%41) as f32/19.0-1.0,
                1=>1e12,_=>((row*11+option*37)%101) as f32*13.0-650.0}})
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    // Independent pmxzttrt formula: rebuild and select each document's targets BEFORE
    // log_softmax, then reduce its weighted union-event CE and eligible-round mean.
    let base_documents=|logits:&Tensor<2>,weights:&[f32]| {
        let mut grouped=BTreeMap::<(usize,usize),Vec<(i32,[f32;65],f32)>>::new();
        for (row,&full) in candidates.scored_roles.iter().enumerate() {
            let matching=match &gold[full] {BoundaryGold::Unknown=>Vec::new(),BoundaryGold::None=>vec![64],
                BoundaryGold::Spans(spans)=>(0..64).filter(|&option|candidates.valid[row][option]
                    &&candidates.spans[row][option].is_some_and(|span|spans.contains(&span))).collect::<Vec<_>>()};
            if weights[full]==0.0||matching.is_empty() {continue;}
            let mut label=[0.0;65];for option in matching {label[option]=1.0;}
            let owner=&candidates.owners[full];
            grouped.entry((owner.row,owner.document)).or_default().push((row as i32,label,weights[full]));
        }
        let mut documents=Vec::new();let mut losses=Vec::new();
        for (document,rows) in grouped {
            let count=rows.len();documents.push(document);
            let selected=Tensor::<1,Int>::from_data(TensorData::new(rows.iter().map(|row|row.0).collect::<Vec<_>>(),[count]),&device);
            let labels=Tensor::<2>::from_data(TensorData::new(rows.iter().flat_map(|row|row.1).collect::<Vec<_>>(),[count,65]),&device);
            let weights=Tensor::from_data(TensorData::new(rows.iter().map(|row|row.2).collect::<Vec<_>>(),[count]),&device);
            let logs=log_softmax(logits.clone().select(0,selected),1).mask_fill(labels.equal_elem(0.0),f32::NEG_INFINITY);
            let maximum=logs.clone().max_dim(1);
            let event=(logs-maximum.clone()).exp().sum_dim(1).log()+maximum;
            losses.push((event.reshape([count]).neg()*weights.clone()).sum()/weights.sum());
        }
        DocumentLosses {documents,losses:Tensor::cat(losses,0)}
    };
    let evaluate=|batched:bool| {
        let inputs=raw.iter().map(|raw|Tensor::from_data(TensorData::new(raw.clone(),[rows,65]),&device).require_grad()).collect::<Vec<_>>();
        let documents=inputs.iter().enumerate().map(|(round,logits)|if batched {
            boundary_document_losses(&candidates,&targets[round],logits)
        }else{base_documents(logits,&round_weights[round])}).collect::<Vec<_>>();
        let eligibility=documents.iter().map(|round|round.documents.clone()).collect::<Vec<_>>();
        let value=if batched {mean_document_rounds(documents,&device)}else {
            let mut sums=BTreeMap::<(usize,usize),(Tensor<1>,usize)>::new();
            for round in documents {for (index,document) in round.documents.into_iter().enumerate() {
                let entry=sums.entry(document).or_insert_with(||(Tensor::zeros([1],&device),0));
                entry.0=entry.0.clone()+round.losses.clone().slice([index..index+1]);entry.1+=1;
            }}
            sums.into_values().fold(Tensor::zeros([1],&device),|sum,(loss,count)|sum+loss/count as f64)
        };
        let result=host(value.clone());let gradients=value.backward();
        (result,inputs.iter().map(|input|host(input.grad(&gradients).unwrap())).collect::<Vec<_>>(),eligibility)
    };
    let old=evaluate(false);let new=evaluate(true);
    assert_eq!(old.2,new.2);assert!(new.2[1].len()<new.2[0].len(),"eligibility must vary by document and round");
    let close=|name:&str,actual:&[f32],reference:&[f32],scale:f64| {
        let rms=(reference.iter().map(|&value|f64::from(value).powi(2)).sum::<f64>()/reference.len() as f64).sqrt();
        let mut maximum=0.0f64;
        for (index,(&actual,&expected)) in actual.iter().zip(reference).enumerate() {
            assert!(actual.is_finite()&&expected.is_finite(),"{name}[{index}] must be finite");
            let error=(f64::from(actual)-f64::from(expected)).abs();maximum=maximum.max(error);
            assert!(error<=1e-5*rms.max(scale)+1e-4*f64::from(expected).abs(),"{name}[{index}]: {actual} != {expected}");
        }
        eprintln!("boundary base union {name}: max_abs={maximum:.6e}");
    };
    close("value",&new.0,&old.0,1.0);
    for round in 0..3 {
        close(&format!("gradient round {round}"),&new.1[round],&old.1[round],0.0);
        for row in 0..rows {if !targets[round].score_gradients[row] {
            assert!(new.1[round][row*65..(row+1)*65].iter().all(|&value|value==0.0),"dirty unknown gradient");
        }}
    }
}

#[test]
fn a5_fact_document_rounds_match_old_gradients_with_empty_unknown_and_single_class_documents_cpu() {
    let device=Device::ndarray().autodiff();
    // Document (0,0) is empty; (0,1) is entirely unknown. The other documents
    // are intermittent, positive-only, negative-only and mixed respectively.
    let owners=[(0,1),(0,1),(0,2),(0,2),(0,3),(0,3),(1,0),(1,0),(1,1),(1,1)];
    let base_labels=[None,None,Some(true),Some(false),Some(true),Some(true),Some(false),Some(false),Some(true),Some(false)];
    let evaluate=|batched:bool| {
        let parameter=Tensor::<1>::from_data([1.0f32],&device).require_grad();
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        let mut inputs=Vec::new();let mut rounds=Vec::new();let mut diagnostics=Vec::new();
        let mut old=BTreeMap::<(usize,usize),(Tensor<1>,Tensor<1>,usize)>::new();
        for round in 0..7 {
            let labels=base_labels.iter().enumerate().map(|(row,&label)| {
                if round==6||(owners[row]==(0,2)&&round%2==1)||(owners[row]==(1,1)&&round==2) {None}else{label}
            }).collect::<Vec<_>>();
            let targets=binary_targets(labels.iter().copied());
            let raw=labels.iter().enumerate().map(|(row,label)|if label.is_none() {f32::NAN}else{
                [-1000.0f32,1000.0,-100.0,100.0,-30.0,30.0,-1e-40,1e-40,-0.75,0.625][(row+round)%10]
            }).collect::<Vec<_>>();
            let input=Tensor::<1>::from_data(TensorData::new(raw,[owners.len()]),&device).require_grad();
            let selected=targets.prepare(&device);let count=selected.count;
            let known_owners=owners.iter().zip(&targets.weights).filter_map(|(&owner,&weight)|(weight>0.0).then_some(owner)).collect::<Vec<_>>();
            if count==0 {
                let (loss,soft)=document_binary_losses(Tensor::zeros([0],&device),&targets,&[],true);
                assert!(loss.documents.is_empty()&&soft.documents.is_empty());
                inputs.push((input,false));continue;
            }
            // Production selects unknown features before the head, not after a parameterized forward.
            let logits=selected.select_logits(input.clone())*parameter.clone();
            if batched {
                let (loss,soft)=document_binary_losses(logits,&targets,&known_owners,true);
                assert!(!soft.losses.is_require_grad(),"soft-F1 diagnostics remain detached");
                rounds.push(loss);diagnostics.push(soft);
            }else {
                let known_labels=targets.labels.iter().zip(&targets.weights).filter_map(|(&label,&weight)|(weight>0.0).then_some(label)).collect::<Vec<_>>();
                let mut documents=BTreeMap::<(usize,usize),Vec<usize>>::new();
                for (row,&owner) in known_owners.iter().enumerate() {documents.entry(owner).or_default().push(row);}
                for (document,rows) in documents {
                    let indices=Tensor::<1,Int>::from_data(TensorData::new(rows.iter().map(|&row|row as i32).collect::<Vec<_>>(),[rows.len()]),&device);
                    let targets=KnownBinaryTargets {labels:rows.iter().map(|&row|known_labels[row]).collect(),weights:vec![1.0;rows.len()]};
                    let loss=dre_relations::learned_output::binary_bce_soft_f1(logits.clone().select(0,indices),&targets);
                    let entry=old.entry(document).or_insert_with(||(Tensor::zeros([1],&device),Tensor::zeros([1],&device),0));
                    entry.0=entry.0.clone()+loss.total;entry.1=entry.1.clone()+loss.soft_f1.inner().autodiff();entry.2+=1;
                }
            }
            inputs.push((input,true));
        }
        let (loss,diagnostic)=if batched {(mean_document_rounds(rounds,&device),mean_document_rounds(diagnostics,&device))}else {
            old.into_values().fold((Tensor::zeros([1],&device),Tensor::zeros([1],&device)),|(total,soft),(loss,diagnostic,count)|
                (total+loss/count as f64,soft+diagnostic/count as f64))
        };
        let value=host(loss.clone());let diagnostic=host(diagnostic);
        let gradients=(loss+anchor).backward();
        let parameter_gradient=host(parameter.grad(&gradients).unwrap());
        let input_gradients=inputs.into_iter().map(|(input,known)| {
            let gradient=input.grad(&gradients);
            assert_eq!(gradient.is_some(),known,"wholly unsupervised rounds have absent gradients");
            gradient.map(host)
        }).collect::<Vec<_>>();
        (value,diagnostic,parameter_gradient,input_gradients)
    };
    let old=evaluate(false);let new=evaluate(true);
    for (actual,expected) in new.0.iter().zip(&old.0).chain(new.1.iter().zip(&old.1)).chain(new.2.iter().zip(&old.2)) {
        assert!(actual.is_finite()&&expected.is_finite());
        assert!((actual-expected).abs()<=1e-6*(1.0+expected.abs()),"{actual} != {expected}");
    }
    for (actual,expected) in new.3.iter().zip(&old.3) {
        match (actual,expected) {
            (Some(actual),Some(expected))=>for (row,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
                assert!(actual.is_finite()&&expected.is_finite());
                assert!((actual-expected).abs()<=1e-6*(1.0+expected.abs()),"row {row}: {actual} != {expected}");
                if row<2 {assert_eq!(actual.to_bits(),0.0f32.to_bits(),"unknown NaN rows have exact zero gradients");}
            },
            (None,None)=>{},
            _=>panic!("old and batched gradient presence differ"),
        }
    }
}
