//! Real root head-objective CPU fixtures; deterministic source choices never become observed fields.
use super::*;
use dre_relations::pointer::{PointerEndpoint,PointerState,PointerStepOutput};
use dre_relations::training::query_chain::QueryRefinement;
use dre_relations::{SoftState,StepOutput};
use dre_relations::diffusion_scheduler::{refinement_transition_window,RefinementWindow};
use dre_relations::commitment::CommitState;
const DIAGNOSTIC_STEPS:usize=10;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gpu_cuda_publication_drains_lazy_work_and_keeps_shared_gradients() {
    use burn::cubecl::logging::{LaunchObservation, LaunchObserver};
    use dre_core::{gpu_device, publish_pending_cuda_work};
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    struct Launches(AtomicUsize);
    impl LaunchObserver for Launches {
        fn launched(&self, _kernel: &'static str) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let input = Tensor::<1>::from_floats([-2.0, -1.0, 0.0, 1.0, 2.0], &device).require_grad();
    publish_pending_cuda_work(&device).unwrap();
    let launches = Arc::new(Launches(AtomicUsize::new(0)));
    let observation = LaunchObservation::new(launches.clone());

    let shared = input.clone() * 2.0 + 1.0;
    let left = shared.clone().square();
    publish_pending_cuda_work(&device).unwrap();
    // A real lazy GPU consumer must have reached kernel dispatch before
    // any result read. Merely publishing an empty downstream queue fails this.
    assert!(launches.0.load(Ordering::Acquire) > 0, "fusion work remained queued");
    let right = shared * 3.0;
    publish_pending_cuda_work(&device).unwrap();
    let loss = (left + right).sum();
    publish_pending_cuda_work(&device).unwrap();
    publish_pending_cuda_work(&device).unwrap();
    drop(observation);

    // Both consumers outlive publication and the original shared tensor.
    // Reads are deliberately after the dispatch assertion, not part of publication.
    assert_eq!(loss.clone().into_scalar::<f32>(), 60.0);
    let gradients = loss.backward();
    publish_pending_cuda_work(&device).unwrap();
    let gradient = input.grad(&gradients).unwrap().into_data().try_into_vec::<f32>().unwrap();
    assert_eq!(gradient, vec![-6.0, 2.0, 10.0, 18.0, 26.0]);
}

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
    config.denoiser.refinement_steps=DIAGNOSTIC_STEPS;config.denoiser.max_refinement_steps=DIAGNOSTIC_STEPS;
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
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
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
        &context,&domains,&model.denoiser,&tables,&supplied,&config.schedule(),config.no_relation_label(),&slots.slot_valid,round,
        &Tensor::full([1,2,5],0.5,&device),&Tensor::full([1,2,2],0.5,&device),config.train.denoiser.detach_between_steps,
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
        selected_alias:(record.mentions[0].start,record.mentions[0].end),
    }).collect::<Vec<_>>();
    let domains=dre_relations::joint_circuit::RelationDomains::all(&fixture.plan,fixture.config.ontology.labels.len(),fixture.config.no_relation_label(),&fixture.context.h_final.device());
    crate::learned_output::prepare_head_batch(&fixture.model,&fixture.config,&fixture.plan,&domains,&fixture.pairs,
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
    let mut fixture=head_fixture(false);let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],&device)));
    let losses=run(&fixture);
    assert_eq!(losses.known,[4,2,6,6],"utility, endpoint equivalence and admission train on actual accepted candidates");
    assert_eq!(losses.positive,[4,2,3,1]);
    let total=losses.boundary+losses.fact+losses.duplicate+losses.entity;
    assert!(host(total.clone())[0].is_finite());let gradients=total.backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.fact_output_decider.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.duplicate_fact_detector.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.output_selection.admission.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.output_selection.representative.weight.val().grad(&gradients).unwrap());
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
        &mut none,&fixture.context,&dre_relations::joint_circuit::RelationDomains::all(&fixture.plan,fixture.config.ontology.labels.len(),fixture.config.no_relation_label(),&device),&fixture.model.denoiser,&tables,&supplied,&fixture.config.schedule(),
        fixture.config.no_relation_label(),&fixture.plan.tensors(&device).slot_valid,7,&Tensor::full([1,2,5],0.5,&device),&Tensor::full([1,2,2],0.5,&device),true,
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
    assert_eq!(host(prepared.fact.selected_relation.clone()),vec![0.0,1.0,0.0,1.0],
        "exact selected label follows the committed assertion, not the current posterior argmax");
    assert_eq!(host(prepared.fact.selected_relation_probability.clone()),vec![expected[1],expected[3]]);
    fixture.model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_data([-1000.0f32],&device)));
    let decided=crate::learned_output::decide_outputs(&fixture.model,&fixture.config,&fixture.context,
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
fn source_known_endpoints_without_rated_assertions_train_equivalence_but_not_validity_cpu() {
    let mut fixture=fixture();fixture.example.record.source="klue".into();fixture.example.record.relations.clear();
    fixture.example.gold.clear();fixture.example.candidate_pairs.clear();fixture.gold.clear();
    let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],&device)));
    let losses=run(&fixture);assert_eq!(losses.known,[0,0,2,6]);assert_eq!(losses.positive,[0,0,1,1]);
    assert_eq!(host(losses.boundary+losses.fact),vec![0.0]);
    let gradients=(losses.entity+losses.duplicate).backward();
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.output_selection.admission.weight.val().grad(&gradients).unwrap());
    assert!(fixture.model.output_selection.representative.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.fact_output_decider.output.weight.val().grad(&gradients).is_none());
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
    let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],&device)));
    fixture.omitted.insert((0,0),BTreeSet::from([GoldTriple {subject:0,object:2,label:1}]));
    fixture.gold.remove(&(0,1,0));fixture.gold.remove(&(0,1,1));
    let losses=run(&fixture);
    let terminal=fixture.refinement.rounds.last().unwrap();
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&terminal.pointers,&terminal.output,terminal.conditional_tokens(),Some(&fixture.refinement.commit));
    let (gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,false);
    let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
    for (&role,&known) in candidates.scored_roles.iter().zip(&targets.score_gradients) {
        assert_eq!(known,candidates.owners[role].query==0,
            "only the assigned query's available boundaries receive score supervision");
    }
    assert_eq!(losses.known[0],targets.count);
    let retained=fact_target(&fixture.example.record,&fixture.config,&fixture.example.output_schema,1,
        Some((1,4)),Some((14,18)),fixture.omitted.get(&(0,0)));
    let overflow=fact_target(&fixture.example.record,&fixture.config,&fixture.example.output_schema,1,
        Some((1,4)),Some((20,23)),fixture.omitted.get(&(0,0)));
    assert_eq!(retained.value,Some(true));
    assert!(overflow.value.is_none()&&overflow.gold.is_none(),
        "overflow cannot become a Fact or representative-validity negative");
    assert_eq!(losses.known[1],usize::from(retained.value.is_some())+usize::from(overflow.value.is_some()));
    assert_eq!(losses.positive[1],losses.known[1]);
    assert!(losses.known[2]>losses.known[1],"accepted overflow still supplies known endpoint comparisons");
    let gradients=(losses.duplicate+losses.entity).backward();
    let admission=host(fixture.model.output_selection.admission.bias.as_ref().unwrap().val()
        .grad(&gradients).expect("known endpoint identities must train group comparisons"));
    assert_eq!([admission[0],admission[3],admission[4]],[0.0;3],
        "unknown assertion equivalence and admission must have no gradient");
    assert!(admission[1].abs()>1e-9&&admission[2].abs()>1e-9,
        "shared subject and distinct object identities remain supervised");
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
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
    assert_eq!(losses.known[0],0);
    assert!(losses.known[1]>0);assert_eq!(losses.positive[1],losses.known[1]);
    let terminal=fixture.refinement.rounds.last().unwrap();
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&terminal.pointers,&terminal.output,terminal.conditional_tokens(),Some(&fixture.refinement.commit));
    assert!(candidates.scored_roles.is_empty(),"provided boundaries must bypass the learned scorer");
    let boundary=candidates.fixed_output();
    let expected=candidates.owners.iter().map(|owner| {
        let role=match owner.role {BoundaryRole::Subject=>0,BoundaryRole::Object=>1};
        Some(fixture.gold[&(owner.row,owner.query,role)][0])
    }).collect::<Vec<_>>();
    assert_eq!(boundary.chosen,expected,"fixed boundaries retain their supplied source aliases");
    assert!(host(boundary.selected_probability).iter().all(|&value|value==1.0));
    assert!(host(boundary.none_probability).iter().all(|&value|value==0.0));
    assert_eq!(host(losses.boundary),vec![0.0]);
    let cache=losses.rank_cache.expect("provided energy ranking must reuse the actual local projection");
    let gradients=cache.local_energy.square().mean().backward();
    assert_nonzero(fixture.model.energy.local.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
    assert!(fixture.model.pairs.pair_projection.weight.val().grad(&gradients).is_none(),"cached projection must preserve pair-parameter freeze");
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).is_none());
}

#[test]
fn root_joint_event_training_reaches_circuit_and_retained_output_heads_cpu() {
    for accepted in [true,false] {
    let mut fixture=fixture();let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(
        Tensor::full([1],if accepted {0.0}else{-1000.0},&device)));
    let heads=run(&fixture);
    // Representative validity trains every known row. Only accepted assertions
    // can add visited comparison targets and connect duplicate embeddings to loss.
    if accepted {assert!(heads.known[2]>heads.known[1]);}
    else {assert_eq!(heads.known[2],heads.known[1]);}
    let terminal=fixture.refinement.rounds.last().unwrap();
    let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&terminal.pointers,&terminal.output,terminal.conditional_tokens(),Some(&fixture.refinement.commit));
    let boundary=fixture.model.boundary_pair_scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()]);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,
        text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
    let domains=dre_relations::joint_circuit::RelationDomains::all(&fixture.plan,fixture.config.ontology.labels.len(),
        fixture.config.no_relation_label(),&device);
    let prepared=crate::learned_output::prepare_head_batch(&fixture.model,&fixture.config,&fixture.plan,&domains,
        &fixture.pairs,&fixture.context,&terminal.output,&terminal.circuit,&terminal.supplied,&candidates,&boundary,
        &documents,None,None,Some(&fixture.refinement.commit)).unwrap();
    let decisions=crate::learned_output::decide_outputs(&fixture.model,&fixture.config,&fixture.context,
        &candidates,&prepared,false).unwrap();
    assert!(!decisions.fact_probabilities.is_empty());
    assert!(decisions.fact_probabilities.iter().all(|&probability|(probability>=0.5)==accepted));
    if accepted {assert!(decisions.duplicate_pairs_scored>0,"accepted assertions must actually visit a comparison");}
    else {
        assert_eq!(decisions.duplicate_pairs_scored,0);
        assert!(decisions.emitted.iter().all(|&emitted|!emitted));
    }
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
    if accepted {
        assert_nonzero(fixture.model.duplicate_fact_detector.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
        assert_nonzero(fixture.model.output_selection.admission.weight.val().grad(&gradients).unwrap());
    }else{
        assert!(fixture.model.duplicate_fact_detector.output.bias.as_ref().unwrap().val().grad(&gradients).is_none());
        assert!(fixture.model.output_selection.admission.weight.val().grad(&gradients).is_none());
    }
    assert_nonzero(fixture.model.output_selection.representative.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.same_entity_linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap());
    assert_nonzero(fixture.model.encoder.backbone.final_readout.norm.gamma.val().grad(&gradients).unwrap());
    }
}

#[test]
fn exp004_root_zero_boundary_targets_keep_duplicate_encoder_span_gradients_without_score_gradients_cpu() {
    for provided in [false,true] {
    for accepted in [true,false] {
    let mut fixture=fixture_in_mode(provided);fixture.gold.clear();
    let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(
        Tensor::full([1],if accepted {0.0}else{-1000.0},&device)));
    // Isolate the selected-span route: duplicate query and relation inputs cannot reach the encoder.
    let last=&mut fixture.refinement.rounds.last_mut().unwrap().output;
    last.hidden=last.hidden.clone().inner().autodiff();
    last.annotations.relation=last.annotations.relation.clone().inner().autodiff();
    assert!(fixture.model.boundary_pair_scorer.score_projection.weight.is_require_grad());
    let losses=run(&fixture);
    assert_eq!(losses.known[0],0);assert_eq!(host(losses.boundary),vec![0.0]);
    assert!(losses.known[1]>0);
    if accepted {assert!(losses.known[2]>losses.known[1],"accepted candidates must add comparison supervision");}
    else {assert_eq!(losses.known[2],losses.known[1],"Fact rejection leaves only representative validity targets");}
    let gradients=losses.duplicate.backward();
    if accepted {
        assert_nonzero(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).unwrap());
        assert_nonzero(fixture.model.output_selection.admission.weight.val().grad(&gradients).unwrap());
    }else{
        assert!(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients).is_none());
        assert!(fixture.model.output_selection.admission.weight.val().grad(&gradients).is_none());
    }
    assert_nonzero(fixture.model.output_selection.representative.weight.val().grad(&gradients).unwrap());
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
    assert!(host(fixture.refinement.initial_pointers.observed.clone()).iter().all(|&value|value==0.0));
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
    fixture.refinement.initial_pointers.observed=fixture.refinement.initial_pointers.observed.clone()
        .slice_assign([0..1,0..1,0..2],Tensor::zeros([1,1,2],&device));
    fixture.refinement.initial_pointers.visibility=fixture.refinement.initial_pointers.visibility.clone()
        .slice_assign([0..1,0..1,0..2],Tensor::zeros([1,1,2],&device));
    for field in 0..2 {
        fixture.refinement.initial_pointers.token[field]=fixture.refinement.initial_pointers.token[field].clone()
            .slice_assign([0..1,0..1,0..positions],fixture.context.prior.clone().slice([0..1,0..1,0..positions]));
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
    let facts=prepared.fact_rows.iter().map(|row|fact_target(&fixture.example.record,&fixture.config,&fixture.example.output_schema,
        row.positive_label,row.subject_span,row.object_span,None)).collect::<Vec<_>>();
    assert_eq!(facts[0].value,None,"a source-only prediction is not an invented partial-source negative");
    assert_eq!(facts[1].value,Some(true));
    assert!(facts[0].gold.is_none(),"an unmatched source-only prediction has no assertion identity");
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
    let prepared=targets.prepare(&device);
    let reduction=DocumentRoundReduction::new(&[(0,0,0),(0,0,1),(0,0,1)],&[1.0;3],&device);
    let losses=prepared.document_round_bce_soft_f1(logits.clone(),&reduction);
    let first=dre_relations::learned_output::binary_bce_soft_f1(logits.clone().slice([0..1]),
        &KnownBinaryTargets {labels:vec![1.0],weights:vec![1.0]});
    let second=dre_relations::learned_output::binary_bce_soft_f1(logits.clone().slice([1..3]),
        &KnownBinaryTargets {labels:vec![0.0,1.0],weights:vec![1.0;2]});
    assert!((host(losses.total.clone())[0]-host(first.total+second.total)[0]).abs()<1e-6,
        "a document with twice as many known pair rows receives the same document weight");
    assert!((host(losses.soft_f1)[0]-host(first.soft_f1+second.soft_f1)[0]).abs()<1e-6);
    let gradients=losses.total.backward();assert!(host(logits.grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));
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
        let terminal=&fixture.refinement.rounds[round];
        let candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,&fixture.context,
            &terminal.pointers,&terminal.output,terminal.conditional_tokens(),Some(&terminal.commit));
        let (gold,weights)=boundary_labels(&candidates.owners,&fixture.gold,false);
        let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
        let output=fixture.model.boundary_pair_scorer.forward(&candidates,&targets.score_gradients);
        expected=expected+targets.loss(&output)/3.0;
        known[0]+=targets.count;positive[0]+=targets.count;
    }
    let actual=mentions_first_objective(inputs,None).unwrap();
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

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn a5_boundary_documents_cuda_masked_rounds_and_late_readback() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    // Candidate construction is host metadata; only the deployed per-document loss graph is under test on CUDA.
    let fixture=head_fixture(false);let terminal=fixture.refinement.rounds.last().unwrap();
    let mut candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,&terminal.output,terminal.conditional_tokens(),None);
    let rows=129;let rounds=7;let device=dre_core::gpu_device().autodiff();
    let owner=candidates.owners[0];
    candidates.owners=(0..rows).map(|row|BoundaryOwner {row:row%2,document:row%3,..owner}).collect();
    candidates.scored_roles=(0..rows).collect();
    candidates.valid=(0..rows).map(|_|std::array::from_fn(|option|option<3||option==64)).collect();
    candidates.spans=(0..rows).map(|_|std::array::from_fn(|option|match option {
        0|1=>Some((1,4)),2=>Some((4,7)),_=>None,
    })).collect();
    let gold=(0..rows).map(|row|if row%17==16 {BoundaryGold::Unknown}
        else if row%5==0 {BoundaryGold::None}else{BoundaryGold::Spans(vec![(1,4)])}).collect::<Vec<_>>();
    let weights=(0..rounds).map(|round|(0..rows).map(|row|if round%3==0&&row%3==1 {0.0}
        else if row%2==0 {0.5}else{1.0}).collect::<Vec<_>>()).collect::<Vec<_>>();
    let raw=(0..rounds*rows*65).map(|index|((index*17%97) as f32-48.0)/19.0).collect::<Vec<_>>();
    let outside=Tensor::<2,Bool>::from_data(TensorData::new((0..rounds*rows*65)
        .map(|index|index%65>=3&&index%65!=64).collect::<Vec<_>>(),[rounds*rows,65]),&device);
    let unknown=Tensor::<2,Bool>::from_data(TensorData::new((0..rounds*rows*65)
        .map(|index|index/65%rows%17==16).collect::<Vec<_>>(),[rounds*rows,65]),&device);
    let oracle_gold=Tensor::<2>::from_data(TensorData::new((0..rows).flat_map(|row|(0..65).map({
        let candidates=&candidates;let gold=&gold;
        move |option|match &gold[row] {
            BoundaryGold::Unknown=>0.0,BoundaryGold::None=>f32::from(option==64),
            BoundaryGold::Spans(spans)=>f32::from(candidates.valid[row][option]
                &&candidates.spans[row][option].is_some_and(|span|spans.contains(&span))),
        }
    })).collect::<Vec<_>>(),[rows,65]),&device);
    let oracle_weights=Tensor::<2>::from_data(TensorData::new(weights.iter().flatten().copied().collect::<Vec<_>>(),[rounds,rows]),&device);
    let oracle_owners=Tensor::<2,Int>::from_data(TensorData::new(candidates.owners.iter()
        .flat_map(|owner|[owner.row as i32,owner.document as i32]).collect::<Vec<_>>(),[rows,2]),&device);
    let evaluate=|| {
        let leaf=Tensor::from_data(TensorData::new(raw.clone(),[rounds*rows,65]),&device).require_grad();
        let logits=(leaf.clone()*0.75+0.125).mask_fill(outside.clone(),f32::NEG_INFINITY)
            .mask_fill(unknown.clone(),f32::NAN);
        let mut reference=BTreeMap::<(usize,usize),(Tensor<1>,usize)>::new();
        for (round,weights) in weights.iter().enumerate() {
            let logits=logits.clone().slice([round*rows..(round+1)*rows]);
            let targets=BoundaryTargets::new(&candidates,&gold,weights,&device).unwrap();
            let documents=candidates.scored_roles.iter().zip(&targets.score_gradients).filter_map(|(&full,&known)| {
                let owner=&candidates.owners[full];known.then_some((owner.row,owner.document))
            }).collect::<BTreeSet<_>>();
            for document in documents {
                let weights=candidates.owners.iter().zip(weights).map(|(owner,&weight)|
                    if (owner.row,owner.document)==document {weight}else{0.0}).collect::<Vec<_>>();
                let targets=BoundaryTargets::new(&candidates,&gold,&weights,&device).unwrap();
                let output=dre_relations::boundary_pair::BoundaryPairOutput {logits:logits.clone(),
                    probabilities:Tensor::zeros([0,65],&device),selected_indices:Tensor::zeros([0],&device),
                    chosen:Vec::new(),chosen_tokens:Vec::new(),selected_span_features:Tensor::zeros([0,0],&device),
                    selected_byte_probability:Tensor::zeros([0,2],&device),selected_probability:Tensor::zeros([0],&device),
                    selected_byte_entropies:Tensor::zeros([0,2],&device),selected_byte_offsets:Tensor::zeros([0,2],&device),
                    none_probability:Tensor::zeros([0],&device),entropies:Tensor::zeros([0],&device)};
                let entry=reference.entry(document).or_insert_with(||(Tensor::zeros([1],&device),0));
                entry.0=entry.0.clone()+targets.loss(&output);entry.1+=1;
            }
        }
        let loss=reference.into_values().fold(Tensor::zeros([1],&device),|sum,(loss,count)|sum+loss/count as f64);
        let sibling=logits.clone().mask_fill(unknown.clone(),0.0).mask_fill(outside.clone(),0.0).sum();
        let gradients=loss.clone().backward();
        // Download only after backward, preserving the original per-document oracle's lazy graph.
        let stored_logits=host(logits.reshape([rounds*rows*65]));
        let stored_outside=outside.to_data().try_to_vec_as::<bool>().unwrap();
        let stored_unknown=unknown.to_data().try_to_vec_as::<bool>().unwrap();
        let stored_gold=host(oracle_gold.clone().reshape([rows*65]));
        let stored_weights=host(oracle_weights.clone().reshape([rounds*rows]));
        let stored_owners=oracle_owners.to_data().try_to_vec_as::<i32>().unwrap();
        let mut document_rounds=BTreeMap::<(i32,i32),Vec<(f64,f64)>>::new();
        let mut row_events=Vec::new();
        for round in 0..rounds {
            let mut documents=BTreeMap::<(i32,i32),(f64,f64)>::new();
            for row in 0..rows {
                let weight=f64::from(stored_weights[round*rows+row]);
                let first=(round*rows+row)*65;let gold=&stored_gold[row*65..(row+1)*65];
                if weight==0.0||gold.iter().all(|&label|label==0.0) {continue;}
                assert!(!stored_unknown[first..first+65].iter().any(|&value|value));
                let values=&stored_logits[first..first+65];
                for (option,&value) in values.iter().enumerate() {
                    if stored_outside[first+option] {assert_eq!(value,f32::NEG_INFINITY);}
                    else {assert!(value.is_finite());}
                }
                let maximum=values.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max);
                let mass=values.iter().map(|&value|(f64::from(value)-maximum).exp()).collect::<Vec<_>>();
                let denominator=mass.iter().sum::<f64>();
                let event=mass.iter().zip(gold).filter_map(|(&value,&label)|(label!=0.0).then_some(value)).sum::<f64>();
                let owner=(stored_owners[row*2],stored_owners[row*2+1]);
                let entry=documents.entry(owner).or_default();
                entry.0+=-(event/denominator).ln()*weight;entry.1+=weight;
                row_events.push((round,row,owner,weight,mass,denominator,event));
            }
            for (owner,(loss,mass)) in documents {document_rounds.entry(owner).or_default().push((loss,mass));}
        }
        let oracle=document_rounds.values().map(|rounds|rounds.iter().map(|(loss,mass)|loss/mass).sum::<f64>()/rounds.len() as f64).sum::<f64>();
        let mut oracle_gradient=vec![0.0f64;rounds*rows*65];
        for (round,row,owner,weight,mass,denominator,event) in row_events {
            let round_mass=(0..rows).filter(|&other|(stored_owners[other*2],stored_owners[other*2+1])==owner
                &&stored_gold[other*65..(other+1)*65].iter().any(|&label|label!=0.0))
                .map(|other|f64::from(stored_weights[round*rows+other])).sum::<f64>();
            let scale=0.75*weight/round_mass/document_rounds[&owner].len() as f64;
            for option in 0..65 {
                let label=stored_gold[row*65+option];
                oracle_gradient[(round*rows+row)*65+option]=scale*(mass[option]/denominator
                    -if label==0.0 {0.0}else{mass[option]/event});
            }
        }
        (host(loss)[0],host(leaf.grad(&gradients).unwrap().reshape([rounds*rows*65])),host(sibling)[0],oracle,oracle_gradient)
    };
    let actual=evaluate();
    let error=(f64::from(actual.0)-actual.3).abs();
    let gradient_error=actual.1.iter().zip(&actual.4).fold(0.0f64,|error,(&actual,&expected)|
        if !actual.is_finite() {f64::INFINITY}else{error.max((f64::from(actual)-expected).abs())});
    eprintln!("boundary oracle per_document={} expected={} error={} gradient_max_error={} sibling={}",
        actual.0,actual.3,error,gradient_error,actual.2);
    assert!(error<=3e-5+2e-4*actual.3.abs(),"per-document boundary graph differs from f64 oracle: {error}");
    assert!(gradient_error<=3e-5,"per-document boundary gradient differs from f64 oracle: {gradient_error}");
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn a5_empty_placeholder_preserves_nonempty_initializer_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    for scalar_value in [7.0f32,11.0] {
        let leaf=Tensor::<1>::from_floats([2.0,3.0,5.0],&device).require_grad();
        // These consecutive initializers may share a trace, but an empty reference domain
        // cannot execute the nonempty scalar write. Retain both until after backward.
        let empty=Tensor::<1>::zeros([0],&device);
        let scalar=Tensor::<1>::full([1],scalar_value,&device);
        let vector=leaf.clone()*scalar.clone();
        let loss=vector.clone().sum();
        let gradients=loss.clone().backward();
        assert_eq!(host(scalar),vec![scalar_value]);
        assert_eq!(host(vector),vec![2.0*scalar_value,3.0*scalar_value,5.0*scalar_value]);
        assert_eq!(host(loss),vec![10.0*scalar_value]);
        assert_eq!(host(leaf.grad(&gradients).unwrap()),vec![scalar_value;3]);
        assert!(host(empty).is_empty());
    }
}

#[test]
fn output_selection_objective_includes_committed_assertions_without_reactivating_fact_states_cpu() {
    let mut fixture=head_fixture(true);let device=fixture.context.h_final.device();
    fixture.model.fact_output_decider.output.weight=burn::module::Param::from_tensor(Tensor::zeros([512,1],&device));
    fixture.model.fact_output_decider.output.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],&device)));
    for (round,frame) in fixture.refinement.rounds.iter_mut().enumerate(){
        frame.active=Tensor::from_floats([[0.0f32,if round<3{1.0}else{0.0}]],&device);
        let mut filled=frame.commit.known.to_data().try_to_vec_as::<bool>().unwrap();
        let mut values=frame.commit.values.to_data().try_to_vec_as::<i32>().unwrap();
        for query in 0..2{filled[query*5]=true;values[query*5]=1;}
        frame.commit.known=Tensor::from_data(TensorData::new(filled,[1,2,5]),&device);
        frame.commit.values=Tensor::from_data(TensorData::new(values,[1,2,5]),&device);
    }
    let supplied=fixture.example.record.entities.iter().enumerate().map(|(entity,record)|crate::learned_output::ProvidedEntity{
        row:0,document:0,entity,id:format!("e{entity}"),mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),
        selected_alias:(record.mentions[0].start,record.mentions[0].end),facts:None,
    }).collect::<Vec<_>>();
    let documents=[PackedDocument{example:0,row:0,document:0,first_token:0,queries:0..2,provided:true}];
    let source_documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
    let evaluate=|fixture:&Fixture|mentions_first_objective(LearnedHeadInputs{model:&fixture.model,config:&fixture.config,plan:&fixture.plan,pairs:&fixture.pairs,context:&fixture.context,
        refinement:&fixture.refinement,examples:std::slice::from_ref(&fixture.example),documents:&documents,source_documents:&source_documents,
        boundary_gold:&fixture.gold,omitted_gold:&fixture.omitted,provided:true,profile_context:profile::Context::default()},Some(&supplied)).unwrap();
    device.seed(8821);let loss=evaluate(&fixture);
    assert_eq!(loss.known[1],3,"only the still-active query trains Fact; committed tensor states stay inactive");
    assert_eq!(loss.known[2],18,"both retained assertions train grouping during the document's three executed calls");
    assert_eq!(loss.positive[2],9);
    for frame in fixture.refinement.rounds.iter().skip(3) {
        assert_eq!(host(frame.active.clone()),vec![0.0;2],"selection admission must not reactivate committed tensor states");
    }
    let cache=loss.rank_cache.unwrap();assert!(host(cache.local_energy).iter().all(|value|value.is_finite()));
    assert!(host(cache.proposal).iter().all(|value|value.is_finite()));
    // Trailing calls can exist only because a packed neighbor is still executing. Removing
    // those calls must preserve this finished document's loss and its entire gradient.
    fixture.refinement.rounds.truncate(3);
    device.seed(8821);let unpacked=evaluate(&fixture);
    assert_eq!(loss.known,unpacked.known);
    assert_eq!(host(loss.duplicate.clone()),host(unpacked.duplicate.clone()));
    let gradients=(loss.duplicate-unpacked.duplicate).backward();
    let zero=|value:Option<Tensor<2>>| {
        if let Some(value)=value {assert!(host(value).iter().all(|value|value.is_finite()&&value.abs()<1e-6));}
    };
    zero(fixture.model.output_selection.admission.weight.val().grad(&gradients));
    zero(fixture.model.output_selection.representative.weight.val().grad(&gradients));
    zero(fixture.model.duplicate_fact_detector.output.weight.val().grad(&gradients));
    if let Some(value)=fixture.streams.grad(&gradients) {
        assert!(host(value).iter().all(|value|value.is_finite()&&value.abs()<1e-6));
    }
    assert!(fixture.model.energy.local.weight.val().grad(&gradients).is_none());
    assert!(fixture.model.pairs.pair_projection.weight.val().grad(&gradients).is_none());
    struct ZeroDifference<'a>(&'a GradientsParams);
    impl burn::module::ModuleVisitor for ZeroDifference<'_> {
        fn visit_float<const D:usize>(&mut self,param:&burn::module::Param<Tensor<D>>) {
            if let Some(value)=self.0.get::<D>(param.id) {
                assert!(host(value).iter().all(|value|value.is_finite()&&value.abs()<1e-6),
                    "finished-document grouping gradient changed with trailing packed-neighbor calls");
            }
        }
    }
    let gradients=GradientsParams::from_grads(gradients,&fixture.model);
    fixture.model.visit(&mut ZeroDifference(&gradients));
}

#[test]
fn a5_posthoc_unknown_only_rows_leave_all_head_and_source_gradients_absent_cpu() {
    for provided in [false,true] {
        let mut fixture=head_fixture(provided);let device=fixture.context.h_final.device();
        fixture.refinement.rounds.truncate(if provided {7}else{3});
        fixture.example.record.source="klue".into();fixture.example.record.relations.clear();fixture.gold.clear();
        let facts=crate::guidance::record_facts(&fixture.example.record);
        let supplied=fixture.example.record.entities.iter().enumerate().map(|(entity,record)|crate::learned_output::ProvidedEntity {
            row:0,document:0,entity,id:format!("e{entity}"),
            mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),facts:Some(facts[entity].clone()),
            selected_alias:(record.mentions[0].start,record.mentions[0].end),
        }).collect::<Vec<_>>();
        fixture.example.record.entities.clear();
        let documents=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided}];
        let source_documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
        let loss=mentions_first_objective(LearnedHeadInputs {model:&fixture.model,config:&fixture.config,plan:&fixture.plan,pairs:&fixture.pairs,
            context:&fixture.context,refinement:&fixture.refinement,examples:std::slice::from_ref(&fixture.example),
            documents:&documents,source_documents:&source_documents,boundary_gold:&fixture.gold,omitted_gold:&fixture.omitted,
            provided,profile_context:profile::Context::default()},provided.then_some(supplied.as_slice())).unwrap();
        assert_eq!(loss.known,[0;4]);assert_eq!(loss.positive,[0;4]);
        let total=loss.boundary+loss.fact+loss.duplicate+loss.entity;
        assert_eq!(host(total.clone()),vec![0.0]);assert_eq!(host(loss.fact_soft_f1),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(total+anchor).backward();
        assert!(fixture.streams.grad(&gradients).is_none());
        assert!(fixture.model.boundary_pair_scorer.mlp.first.weight.val().grad(&gradients).is_none());
        assert!(fixture.model.fact_output_decider.mlp.first.weight.val().grad(&gradients).is_none());
        assert!(fixture.model.duplicate_fact_detector.mlp.first.weight.val().grad(&gradients).is_none());
    }
}

fn grouped_boundary_f64_reference(device:&Device) {
    let fixture=head_fixture(false);let terminal=fixture.refinement.rounds.last().unwrap();
    let mut candidates=fixture.model.boundary_pair_scorer.candidates(&fixture.model.denoiser.pointer_head,
        &fixture.context,&fixture.refinement.initial_pointers,&terminal.output,terminal.conditional_tokens(),None);
    let rows=129;let rounds=7;let owner=candidates.owners[0];
    candidates.owners=(0..rows).map(|row|BoundaryOwner {row:row%2,document:row%3,..owner}).collect();
    candidates.scored_roles=(0..rows).collect();
    candidates.valid=(0..rows).map(|_|std::array::from_fn(|option|option<3||option==64)).collect();
    candidates.spans=(0..rows).map(|_|std::array::from_fn(|option|match option {
        0|1=>Some((1,4)),2=>Some((4,7)),_=>None,
    })).collect();
    let gold=(0..rows).map(|row|if row%17==16 {BoundaryGold::Unknown}
        else if row%5==0 {BoundaryGold::None}else{BoundaryGold::Spans(vec![(1,4)])}).collect::<Vec<_>>();
    let raw=(0..rounds*rows*65).map(|index|((index*17%97) as f32-48.0)/19.0).collect::<Vec<_>>();
    let leaf=Tensor::<2>::from_data(TensorData::new(raw.clone(),[rounds*rows,65]),device).require_grad();
    let outside=Tensor::<2,Bool>::from_data(TensorData::new((0..rounds*rows*65)
        .map(|index|index%65>=3&&index%65!=64).collect::<Vec<_>>(),[rounds*rows,65]),device);
    let unknown=Tensor::<2,Bool>::from_data(TensorData::new((0..rounds*rows*65)
        .map(|index|index/65%rows%17==16).collect::<Vec<_>>(),[rounds*rows,65]),device);
    let logits=(leaf.clone()*0.75+0.125).mask_fill(outside.clone(),f32::NEG_INFINITY).mask_fill(unknown.clone(),f32::NAN);
    let mut all_targets=Vec::new();let mut indices=Vec::new();let mut owners=Vec::new();let mut known_weights=Vec::new();
    let mut groups=BTreeMap::<(usize,usize,usize),(f64,f64)>::new();let mut events=Vec::new();
    for round in 0..rounds {
        let weights=(0..rows).map(|row|if round%3==0&&row%3==1 {0.0}else if row%2==0 {0.5}else{1.0}).collect::<Vec<_>>();
        let targets=BoundaryTargets::new(&candidates,&gold,&weights,device).unwrap();
        for (row,&known) in targets.score_gradients.iter().enumerate() {
            if !known {continue;}
            let owner=candidates.owners[row];let key=(round,owner.row,owner.document);
            indices.push((round*rows+row) as i32);owners.push(key);known_weights.push(weights[row]);
            let values=(0..65).map(|option|if candidates.valid[row][option] {
                f64::from(raw[(round*rows+row)*65+option]*0.75+0.125)
            }else{f64::NEG_INFINITY}).collect::<Vec<_>>();
            let maximum=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let mass=values.iter().map(|value|(value-maximum).exp()).collect::<Vec<_>>();
            let denominator=mass.iter().sum::<f64>();
            let is_gold=|option|if row%5==0 {option==64}else{option<2};
            let event=(0..65).filter(|&option|is_gold(option)).map(|option|mass[option]).sum::<f64>();
            let weight=f64::from(weights[row]);let group=groups.entry(key).or_default();
            group.0+=-(event/denominator).ln()*weight;group.1+=weight;
            events.push((round*rows+row,key,weight,mass,denominator,event,row%5==0));
        }
        all_targets.push(targets);
    }
    let selected=Tensor::<1,Int>::from_data(TensorData::new(indices,[owners.len()]),device);
    let reduction=DocumentRoundReduction::new(&owners,&known_weights,device);
    let loss=reduction.mean_sum(BoundaryTargets::round_row_losses(&all_targets,logits.clone().select(0,selected)));
    let sibling=logits.mask_fill(unknown,0.0).mask_fill(outside,0.0).sum();
    let gradients=loss.clone().backward();
    let mut live=BTreeMap::<(usize,usize),usize>::new();
    for &(_,row,document) in groups.keys() {*live.entry((row,document)).or_default()+=1;}
    let expected=groups.iter().map(|(&(_,row,document),&(loss,mass))|loss/mass/live[&(row,document)] as f64).sum::<f64>();
    let mut expected_gradient=vec![0.0;rounds*rows*65];
    for (row,key,weight,mass,denominator,event,none) in events {
        let scale=0.75*weight/groups[&key].1/live[&(key.1,key.2)] as f64;
        for option in 0..65 {
            let gold=if none {option==64}else{option<2};
            expected_gradient[row*65+option]=scale*(mass[option]/denominator-if gold {mass[option]/event}else{0.0});
        }
    }
    let actual=host(loss)[0];let actual_gradient=host(leaf.grad(&gradients).unwrap());
    assert!(actual.is_finite()&&(f64::from(actual)-expected).abs()<=3e-5+2e-4*expected.abs(),"{actual} != {expected}");
    for (index,(&actual,&expected)) in actual_gradient.iter().zip(&expected_gradient).enumerate() {
        assert!(actual.is_finite()&&(f64::from(actual)-expected).abs()<=3e-5,"grouped boundary gradient {index}: {actual} != {expected}");
    }
    assert!(host(sibling)[0].is_finite());
}

#[test]
fn a5_grouped_boundary_129_rows_seven_rounds_masked_unknown_and_missing_rounds_f64_cpu() {
    grouped_boundary_f64_reference(&Device::ndarray().autodiff());
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn a5_grouped_boundary_129_rows_seven_rounds_masked_unknown_and_missing_rounds_f64_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    grouped_boundary_f64_reference(&dre_core::gpu_device().autodiff());
}

#[test]
fn boundary_objective_excludes_inactive_calls_but_trains_live_source_candidates_cpu(){
    let mut fixture=head_fixture(false);let device=fixture.context.h_final.device();
    let evaluate=|fixture:&Fixture|{
        let documents=[PackedDocument{example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}];
        let source_documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:&fixture.example.record.text,token_offsets:&fixture.offsets}];
        mentions_first_objective(LearnedHeadInputs{model:&fixture.model,config:&fixture.config,plan:&fixture.plan,pairs:&fixture.pairs,context:&fixture.context,
            refinement:&fixture.refinement,examples:std::slice::from_ref(&fixture.example),documents:&documents,source_documents:&source_documents,
            boundary_gold:&fixture.gold,omitted_gold:&fixture.omitted,provided:false,profile_context:profile::Context::default()},None).unwrap()
    };
    for frame in &mut fixture.refinement.rounds{frame.active=Tensor::zeros([1,2],&device);}
    let inactive=evaluate(&fixture);assert_eq!(inactive.known,[0;4]);assert_eq!(host(inactive.boundary),vec![0.0]);
    fixture.refinement.rounds[0].active=Tensor::ones([1,2],&device);
    let live=evaluate(&fixture);assert_eq!(live.known[0],4,"only the first live call contributes source-boundary targets");
    let gradients=live.boundary.backward();
    assert_nonzero(fixture.model.boundary_pair_scorer.score_projection.weight.val().grad(&gradients).unwrap());
    assert_nonzero(fixture.streams.grad(&gradients).unwrap());
}
