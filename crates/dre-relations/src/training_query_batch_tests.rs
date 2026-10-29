//! Loss-only references exercise ragged labels, aliases, observed fields and independent RNG streams.
use super::*;
use super::super::{QueryRefinement,MentionBoundaryDocument};
use super::super::super::query::{QuerySupervision,SpanTarget};
use crate::denoiser::{AnnotationDenoiser,AnnotationDenoiserConfig};
use crate::pointer::{PointerState,PointerTargets,PointerStepOutput,SourcePointerDocument};
use crate::state::{DenoiseSchedule,SoftState,StepOutput};
use crate::diffusion_scheduler::RefinementRound;
use crate::commitment::CommitState;
use crate::SlotPlan;
use rand::{Rng,SeedableRng};

fn point(token:usize,byte_offset:usize)->PointerEndpoint {PointerEndpoint {token,byte_offset}}
fn span(start:PointerEndpoint,end:PointerEndpoint)->SpanTarget {SpanTarget {start,end}}
fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
fn seeds()->Vec<StdRng> {(0..4).map(|index|StdRng::seed_from_u64(4301+index*71)).collect()}
// Loss-only references keep the actual differentiable circuit but do not perform commitments.
fn synthetic_refinement(outputs:Vec<PointerStepOutput>,initial:PointerState,model:&AnnotationDenoiser,
    context:&SourcePointerContext,plan:&SlotPlan)->QueryRefinement {
    let device=initial.observed.device();let (batch,slots)=(plan.batch(),plan.slots_per_row());
    let slot_tensors=plan.tensors(&device);
    let annotations=SoftState::initial(plan,&slot_tensors,3,None,&device);
    let commit=CommitState::empty(batch,slots,&device);
    let tables=model.joint_circuit.endpoint_tables(context);
    let supplied=initial.circuit_evidence(&slot_tensors.slot_valid);
    let rounds=outputs.into_iter().map(|output| {
        let circuit=model.joint_circuit.call(output.hidden.clone(),output.annotations.relation.clone(),
            &output.pointers.token,&tables,&slot_tensors.slot_valid,&supplied);
        let (conditional_relation,conditional_tokens)=circuit.conditional_log_marginals(&supplied,true);
        RefinementRound {
            output,circuit,supplied:supplied.clone(),commit_evidence:supplied.clone(),
            policy_relation:conditional_relation.clone().exp(),
            actions:crate::refinement_action::ActionRecord {
                log_probability:Tensor::zeros([0],&device),baseline:Tensor::zeros([0],&device),
                owners:Vec::new(),queries:Vec::new(),selected:Vec::new(),forced:Vec::new(),eligible:Vec::new(),
                executed_rows:0,padded_rows:0,costs:Vec::new(),at_cap:false,
            },
            forced:Tensor::<3,Bool>::from_data(TensorData::new(vec![false;batch*slots*5],[batch,slots,5]),&device),
            conditional_relation:Some(conditional_relation),conditional_tokens:Some(conditional_tokens),
            loss_denominator:std::sync::OnceLock::new(),
            annotations:annotations.clone(),pointers:initial.clone(),active:slot_tensors.slot_valid.clone().reshape([batch,slots]),
            proposals:Tensor::<3,Int>::zeros([batch,slots,5],&device),
            candidates:Tensor::<3,Bool>::from_data(TensorData::new(vec![false;batch*slots*5],[batch,slots,5]),&device),
            dependence:Tensor::zeros([batch,slots,5],&device),
            committed:Tensor::<3,Bool>::from_data(TensorData::new(vec![false;batch*slots*5],[batch,slots,5]),&device),
            commit:commit.clone(),
            proposal_valid:Tensor::<3,Bool>::from_data(TensorData::new(vec![false;batch*slots],[batch,slots,1]),&device),
            state:None,state_evidence:None,
        }
    }).collect();
    QueryRefinement {rounds,initial_pointers:initial,commit,state_potentials:None}
}
type Fixture=(SourcePointerContext,RelationTargets,Vec<QueryLossDocument>,Vec<[Option<PointerEndpoint>;4]>,Tensor<3>,SlotPlan);
fn fixture_with_batch_padding(model:&AnnotationDenoiser,device:&Device,padded_rows:usize)->Fixture {
    let batch=2+padded_rows;
    let mut rows=vec![vec![2,2],vec![3,1]];rows.extend((0..padded_rows).map(|_|vec![]));
    let layout=dre_core::DocumentLayout::packed(rows,4);
    let layout=if padded_rows>0 {layout.with_document_padding(8)}else{layout};
    let mut counts=vec![vec![2,1],vec![2,1]];counts.extend((0..padded_rows).map(|_|vec![]));
    let plan=SlotPlan::queries(&layout,&counts).unwrap().with_slot_padding(8);
    let source=Tensor::<3>::from_data(TensorData::new((0..batch*16).map(|index|if index<32 {(index as f32-13.0)/23.0}else{0.0}).collect::<Vec<_>>(),[batch,4,4]),device).require_grad();
    let context=SourcePointerContext::new_padded(&plan,source.clone(),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:"éa",token_offsets:&[(0,2),(2,3)]},
        SourcePointerDocument {row:0,document:1,first_token:2,text:"bc",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument {row:1,document:0,first_token:0,text:"xyz",token_offsets:&[(0,1),(1,2),(2,3)]},
        SourcePointerDocument {row:1,document:1,first_token:3,text:"q",token_offsets:&[(0,1)]},
    ],model.pointer_head.none.val(),32).unwrap();
    let mut supervision=vec![QuerySupervision::default();batch*8];
    supervision[0]=QuerySupervision {labels:vec![1,2,1],evidence:vec![(0,0),(1,1)],relation_weight:0.2};
    supervision[1]=QuerySupervision {labels:vec![0],relation_weight:0.25,..Default::default()};
    supervision[8]=QuerySupervision {labels:vec![1],evidence:vec![(0,1),(1,2),(2,2)],relation_weight:0.5};
    supervision[9]=QuerySupervision {labels:vec![2],evidence:vec![(1,1),(0,2)],relation_weight:1.5};
    let mut targets=RelationTargets::from_queries(&plan,&supervision,3,0);
    targets.eligibility.as_mut().unwrap().evidence[9]=false;
    let none=point(4,0);
    let mut documents=vec![
        QueryLossDocument {row:0,queries:0..2,pointer_alternatives:vec![
            [vec![point(0,0)],vec![point(0,2),point(1,0),point(0,2)],vec![point(1,0)],vec![point(1,1)]],
            std::array::from_fn(|_|vec![none]),
        ],pointer_weights:vec![[1.0,0.2,0.5,1.0],[0.25;4]],mentions:vec![
            vec![span(point(0,0),point(0,2)),span(point(0,0),point(1,0)),span(point(0,0),point(0,2))],
            vec![],vec![span(point(0,2),point(1,1)),span(point(1,0),point(1,1))],
        ]},
        QueryLossDocument {row:0,queries:2..3,pointer_alternatives:vec![std::array::from_fn(|_|vec![])],pointer_weights:vec![[0.0;4]],mentions:vec![]},
        QueryLossDocument {row:1,queries:0..2,pointer_alternatives:vec![
            [vec![point(0,0)],vec![point(0,1),point(1,0)],vec![point(2,0)],vec![point(2,1)]],
            [vec![point(1,0)],vec![point(1,1)],vec![point(2,0)],vec![point(2,1)]],
        ],pointer_weights:vec![[1.0,0.3,0.0,2.0],[0.25,1.0,0.7,1.0]],mentions:vec![
            vec![span(point(0,0),point(0,1)),span(point(0,0),point(1,0))],
            vec![span(point(1,0),point(2,1)),span(point(0,1),point(2,1))],
        ]},
        QueryLossDocument {row:1,queries:2..3,pointer_alternatives:vec![std::array::from_fn(|_|vec![])],pointer_weights:vec![[0.0;4]],mentions:vec![]},
    ];
    // Unknown slots may carry unused coordinates, but zero weights must still remove their loss.
    documents[1].pointer_alternatives[0][0]=vec![point(2,0)];
    let mut observed=vec![[None;4];batch*8];observed[1][1]=Some(none);observed[9][2]=Some(point(2,0));
    (context,targets,documents,observed,source,plan)
}
fn fixture(model:&AnnotationDenoiser,device:&Device)->Fixture {fixture_with_batch_padding(model,device,0)}
struct Snapshot {terms:[f32;4],gradient:Vec<Vec<f32>>,next:Vec<u64>,unknown_relation:Vec<f32>}
fn evaluate(model:&AnnotationDenoiser,physical:bool,chunk:usize,device:&Device)->Snapshot {
    let (context,targets,documents,observed,source,plan)=fixture(model,device);
    let leaf=|size,shape|Tensor::<3>::from_data(TensorData::new((0..size).map(|index|((index%19) as f32-8.0)/13.0).collect::<Vec<_>>(),shape),device).require_grad();
    let relation=leaf(48,[2,8,3]);let start=leaf(64,[2,8,4]);let end=leaf(64,[2,8,4]);
    let token:[Tensor<3>;4]=std::array::from_fn(|_|leaf(80,[2,8,5]));
    let bytes:[Tensor<3>;4]=std::array::from_fn(|field|Tensor::from_data(TensorData::new(
        (0..64).map(|index|((index%19) as f32-8.0)*(1+field) as f32/13.0).collect::<Vec<_>>(),[2,8,4]),device).require_grad());
    let initial=PointerState::initial(&context,&observed).unwrap();
    let outside=plan.tensors(device).outside_document(0..8);
    let outputs=(0..2).map(|step| {
        let scale=1.0+step as f64*0.1;
        PointerStepOutput {
            hidden:Tensor::zeros([2,8,4],device),
            annotations:StepOutput {relation:relation.clone()*scale,evidence_start:(start.clone()*scale).mask_fill(outside.clone(),f32::NEG_INFINITY),
                evidence_end:(end.clone()*scale).mask_fill(outside.clone(),f32::NEG_INFINITY)},
            pointers:PointerLogits {token:std::array::from_fn(|field|(token[field].clone()*scale).mask_fill(context.outside.clone(),f32::NEG_INFINITY)),
                byte:std::array::from_fn(|_|Tensor::full([2,8,32],99.0,device)),byte_queries:bytes.clone().map(|query|query*scale)},
        }
    }).collect();
    let refinement=synthetic_refinement(outputs,initial,model,&context,&plan);
    let schedule=DenoiseSchedule {steps:2,eta:0.5,temperature:0.8,slot_chunk:8};let mut rngs=seeds();
    let mut terms=[0.0;4];let mut total=Tensor::zeros([1],device);
    if physical {
        let loss=model.joint_query_batch_loss(refinement,&context,&targets,&documents,&schedule,&mut rngs,chunk);
        terms=[0.0,host(&loss.evidence)[0],host(&loss.pointer)[0],host(&loss.mention)[0]];
        total=total+loss.evidence+loss.pointer+loss.mention;
    } else {
        for (document,rng) in documents.iter().zip(&mut rngs) {
            let view=context.slot_view(document.row,document.queries.clone());
            let pointers=PointerTargets::new(&view,&document.pointer_alternatives,&document.pointer_weights,device).unwrap();
            let mentions=if document.mentions.is_empty() {vec![]}else{vec![MentionBoundaryDocument {
                row:0,queries:(0,document.queries.len()),mentions:document.mentions.clone()}]};
            let loss=model.joint_query_loss(refinement.slot_view(document.row,document.queries.clone()),&view,
                &targets.slot_view(document.row,document.queries.clone()),&pointers,&mentions,&schedule,rng);
            for (sum,value) in terms.iter_mut().zip([0.0,host(&loss.evidence)[0],host(&loss.pointer)[0],host(&loss.mention)[0]]) {*sum+=value;}
            total=total+loss.evidence+loss.pointer+loss.mention;
        }
    }
    let next=rngs.iter_mut().map(|rng|rng.random::<u64>()).collect();
    let gradients=total.backward();
    let mut gradient=vec![relation.grad(&gradients).map(|value|host(&value)).unwrap_or_else(||vec![0.0;48]),host(&start.grad(&gradients).unwrap()),host(&end.grad(&gradients).unwrap()),
        host(&source.grad(&gradients).unwrap()),host(&model.pointer_head.none.val().grad(&gradients).unwrap())];
    for field in 0..4 {gradient.push(host(&token[field].grad(&gradients).unwrap()));gradient.push(host(&bytes[field].grad(&gradients).unwrap()));}
    let unknown_relation=[&gradient[0][6..9],&gradient[0][30..33]].concat();
    Snapshot {terms,gradient,next,unknown_relation}
}
#[test]
fn exp004_batch_loss_matches_document_means_rng_and_sparse_gradients() {
    let device=Device::ndarray().autodiff();
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let reference=evaluate(&model,false,65_536,&device);
    for chunk in [1,3,65_536] {
        let actual=evaluate(&model,true,chunk,&device);
        assert_eq!(actual.next,reference.next,"each document must retain its exact RNG continuation");
        assert!(actual.unknown_relation.iter().all(|gradient|gradient.is_finite()),"unknown relation is marginalized, not a negative target");
        for (actual,expected) in actual.terms.iter().zip(reference.terms) {assert!((actual-expected).abs()<3e-5+2e-5*expected.abs(),"term {actual} != {expected}");}
        for (actual,expected) in actual.gradient.iter().zip(&reference.gradient) {for (&actual,&expected) in actual.iter().zip(expected) {
            assert!(actual.is_finite()&&expected.is_finite()&&(actual-expected).abs()<3e-5+2e-4*expected.abs(),"gradient {actual} != {expected}");
        }}
    }
}
#[test]
fn exp004_batch_loss_deduplicates_boundaries_and_prepares_rng_once() {
    let device=Device::ndarray().autodiff();
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let (context,targets,documents,observed,_,plan)=fixture(&model,&device);
    let refinement=synthetic_refinement(vec![],PointerState::initial(&context,&observed).unwrap(),&model,&context,&plan);
    let mut actual=seeds();let mut expected=seeds();
    let prepared=PreparedBatchLoss::new(&refinement,&context,&targets,&documents,&mut actual);
    for (document,rng) in documents.iter().zip(&mut expected) {let _=targets.slot_view(document.row,document.queries.clone()).sampled_tensors(&device,rng);}
    assert_eq!(actual.iter_mut().map(|rng|rng.random::<u64>()).collect::<Vec<_>>(),expected.iter_mut().map(|rng|rng.random::<u64>()).collect::<Vec<_>>());
    assert!(prepared.boundary_count<prepared.pointer_count+2*prepared.mention_scores,"shared endpoints should be evaluated once");
    assert_eq!(prepared.mentions,4);
    assert_eq!(prepared.evidence_count,2);
    assert_eq!(prepared.query_count,16,"one byte query projection per referenced field/query");
    assert_eq!(prepared.source_byte_scores.as_ref().unwrap().dims()[0],6,"only referenced source tokens and NONE are projected");
    let owners=prepared.query_owners.to_data().try_to_vec_as::<i32>().unwrap();
    assert!(owners.iter().all(|&owner|[0,1,8,9].contains(&(owner as usize%16))));
    assert!(host(&prepared.pointer_weight).iter().any(|&weight|weight==0.0),"observed fields retain zero direct pointer loss");
}

#[test]
fn exp004_batch_mention_segments_keep_stable_logsumexp_and_f64_gradients() {
    let device=Device::ndarray().autodiff();
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let (context,targets,documents,observed,_,plan)=fixture(&model,&device);
    let refinement=synthetic_refinement(vec![],PointerState::initial(&context,&observed).unwrap(),&model,&context,&plan);
    let prepared=PreparedBatchLoss::new(&refinement,&context,&targets,&documents,&mut seeds());
    let values=(0..prepared.boundary_count).map(|index|1000.0f32+(index%7) as f32/10.0).collect::<Vec<_>>();
    let nll=Tensor::<1>::from_data(TensorData::new(values.clone(),[values.len()]),&device).require_grad();
    let start=prepared.mention_start.to_data().try_to_vec_as::<i32>().unwrap();
    let end=prepared.mention_end.to_data().try_to_vec_as::<i32>().unwrap();
    let owner=prepared.mention_owner.to_data().try_to_vec_as::<i32>().unwrap();
    let weights=host(&prepared.mention_weight);let normalizer=host(&prepared.mention_normalizer);
    let scores=start.iter().zip(&end).map(|(&start,&end)|-f64::from(values[start as usize])-f64::from(values[end as usize])).collect::<Vec<_>>();
    let mut maximum=vec![f64::NEG_INFINITY;prepared.mentions];
    for (&owner,&score) in owner.iter().zip(&scores) {maximum[owner as usize]=maximum[owner as usize].max(score);}
    let mut sum=vec![0.0;prepared.mentions];
    for (&owner,&score) in owner.iter().zip(&scores) {sum[owner as usize]+=(score-maximum[owner as usize]).exp();}
    let expected=(0..prepared.mentions).map(|mention|f64::from(weights[mention])*
        (-maximum[mention]-sum[mention].ln()+f64::from(normalizer[mention]))).sum::<f64>();
    let mut expected_gradient=vec![0.0;values.len()];
    for index in 0..scores.len() {
        let mention=owner[index] as usize;
        let probability=f64::from(weights[mention])*(scores[index]-maximum[mention]).exp()/sum[mention];
        expected_gradient[start[index] as usize]+=probability;expected_gradient[end[index] as usize]+=probability;
    }
    let groups=prepared.mention_events.as_ref().unwrap().groups;
    let loss=prepared.mention_loss(nll.clone(),Tensor::zeros([groups],&device),
        &Tensor::ones([plan.batch()*plan.slots_per_row()],&device));
    assert!((f64::from(host(&loss)[0])-expected).abs()<1e-3,"stable mention likelihood at large NLL");
    let gradient=host(&nll.grad(&loss.backward()).unwrap());
    for (&actual,&expected) in gradient.iter().zip(&expected_gradient) {
        assert!(actual.is_finite()&&(f64::from(actual)-expected).abs()<2e-5,"segment gradient {actual} != {expected}");
    }
}

#[test]
fn exp004_batch_zero_source_row_and_unknown_later_document_have_finite_zero_mass() {
    let device=Device::ndarray().autodiff();
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let (base,_,_,_,_,_)=fixture(&model,&device);
    let layout=dre_core::DocumentLayout::packed(vec![vec![2,2],vec![3,1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![0,0]]).unwrap().with_slot_padding(8);
    let context=base.for_plan(&plan).unwrap();
    let mut supervision=vec![QuerySupervision::default();16];
    supervision[0]=QuerySupervision {labels:vec![1],evidence:vec![(1,1)],relation_weight:1.0};
    let targets=RelationTargets::from_queries(&plan,&supervision,3,0);
    assert_eq!(targets.document_first[1],2,"later unknown document keeps physical evidence fallback");
    assert!(plan.rows()[1].is_empty(),"the second physical row belongs wholly to the other mode");
    let documents=(0..2).map(|query|QueryLossDocument {row:0,queries:query..query+1,
        pointer_alternatives:vec![std::array::from_fn(|_|vec![])],pointer_weights:vec![[0.0;4]],mentions:vec![]}).collect::<Vec<_>>();
    let relation_leaf=Tensor::<3>::zeros([2,8,3],&device).require_grad();
    let evidence_leaf=Tensor::<3>::zeros([2,8,4],&device).require_grad();
    let relation_outside=Tensor::<3,Bool>::from_data(TensorData::new((0..48).map(|index|index>=3).collect::<Vec<_>>(),[2,8,3]),&device);
    let evidence_outside=Tensor::<3,Bool>::from_data(TensorData::new((0..64).map(|index|index>=2).collect::<Vec<_>>(),[2,8,4]),&device);
    // Unknown and padded rows deliberately contain no finite class: they must not enter CE at all.
    let relation=relation_leaf.clone().mask_fill(relation_outside,f32::NEG_INFINITY);
    let evidence=evidence_leaf.clone().mask_fill(evidence_outside,f32::NEG_INFINITY);
    let refinement=synthetic_refinement(vec![PointerStepOutput {
        hidden:Tensor::zeros([2,8,4],&device),
        annotations:StepOutput {relation,evidence_start:evidence.clone(),evidence_end:evidence},
        pointers:PointerLogits::empty(2,8,&context),
    }],PointerState::masked(&context),&model,&context,&plan);
    let schedule=DenoiseSchedule {steps:1,eta:0.5,temperature:1.0,slot_chunk:8};
    let mut rngs=seeds();rngs.truncate(2);
    let loss=model.joint_query_batch_loss(refinement,&context,&targets,&documents,&schedule,&mut rngs,65_536);
    assert!((host(&loss.evidence)[0]-2.0*(2.0f32).ln()).abs()<1e-6);
    assert_eq!(host(&loss.pointer),vec![0.0]);assert_eq!(host(&loss.mention),vec![0.0]);
    let gradients=loss.evidence.backward();
    assert!(relation_leaf.grad(&gradients).is_none(),"no independent relation CE remains in auxiliaries");
    let evidence_gradient=host(&evidence_leaf.grad(&gradients).unwrap());
    assert!(evidence_gradient.iter().all(|value|value.is_finite()));
    assert!(evidence_gradient[2..].iter().all(|&value|value==0.0));
    assert!(evidence_gradient[1]<0.0);
    let expected=seeds().into_iter().take(2).map(|mut rng|rng.random::<u64>()).collect::<Vec<_>>();
    assert_eq!(rngs.iter_mut().map(|rng|rng.random::<u64>()).collect::<Vec<_>>(),expected);
}

struct PaddingSnapshot {terms:Vec<f32>,source:Vec<f32>,queries:Vec<f32>,parameters:Vec<Vec<f32>>,next:Vec<u64>}
fn padding_snapshot(model:&AnnotationDenoiser,padded_rows:usize,device:&Device)->PaddingSnapshot {
    let (context,targets,documents,observed,source,plan)=fixture_with_batch_padding(model,device,padded_rows);
    let batch=plan.batch();let slots=plan.slots_per_row();
    assert_eq!(context.none,4);assert_eq!(context.byte_classes,32);
    assert!(plan.rows()[2..].iter().all(Vec::is_empty));
    let queries=Tensor::<3>::from_data(TensorData::new((0..batch*slots*4).map(|index|
        if index<64 {((index%17) as f32-7.0)/19.0}else{0.0}).collect::<Vec<_>>(),[batch,slots,4]),device).require_grad();
    let outside=plan.tensors(device).outside_document(0..slots);
    let start_key=model.evidence_start_key.forward(context.h_final.clone()).swap_dims(1,2);
    let end_key=model.evidence_end_key.forward(context.h_final.clone()).swap_dims(1,2);
    let outputs=(0..2).map(|step| {
        let hidden=queries.clone()*(1.0+step as f64*0.1);
        PointerStepOutput {
            hidden:hidden.clone(),
            annotations:StepOutput {
                relation:model.relation_head.forward(hidden.clone()),
                evidence_start:(model.evidence_start_query.forward(hidden.clone()).matmul(start_key.clone())/2.0).mask_fill(outside.clone(),f32::NEG_INFINITY),
                evidence_end:(model.evidence_end_query.forward(hidden.clone()).matmul(end_key.clone())/2.0).mask_fill(outside.clone(),f32::NEG_INFINITY),
            },
            pointers:model.pointer_head.logits(hidden,&context,0..slots),
        }
    }).collect();
    let refinement=synthetic_refinement(outputs,PointerState::initial(&context,&observed).unwrap(),model,&context,&plan);
    let schedule=DenoiseSchedule {steps:2,eta:0.5,temperature:1.0,slot_chunk:8};let mut rngs=seeds();
    let loss=model.joint_query_batch_loss(refinement,&context,&targets,&documents,&schedule,&mut rngs,65_536);
    let terms=vec![host(&loss.evidence)[0],host(&loss.pointer)[0],host(&loss.mention)[0]];
    let gradients=(loss.evidence+loss.pointer+loss.mention).backward();
    macro_rules! gradient {($tensor:expr)=>{host(&$tensor.grad(&gradients).unwrap())};}
    let parameters=vec![gradient!(model.pointer_head.subject_start_query.weight.val()),gradient!(model.pointer_head.subject_end_query.weight.val()),
        gradient!(model.pointer_head.object_start_query.weight.val()),gradient!(model.pointer_head.object_end_query.weight.val()),
        gradient!(model.pointer_head.subject_start_byte_query.weight.val()),gradient!(model.pointer_head.subject_end_byte_query.weight.val()),
        gradient!(model.pointer_head.object_start_byte_query.weight.val()),gradient!(model.pointer_head.object_end_byte_query.weight.val()),
        gradient!(model.pointer_head.none.val())];
    PaddingSnapshot {terms,source:gradient!(source),queries:gradient!(queries),parameters,next:rngs.iter_mut().map(|rng|rng.random::<u64>()).collect()}
}

#[test]
fn exp004_batch_padding_preserves_loss_source_query_pointer_gradients_and_rng() {
    let device=Device::ndarray().autodiff();
    let model=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let expected=padding_snapshot(&model,0,&device);
    let close=|actual:&[f32],expected:&[f32]| {
        assert_eq!(actual.len(),expected.len());
        for (&actual,&expected) in actual.iter().zip(expected) {
            assert!(actual.is_finite()&&expected.is_finite()&&(actual-expected).abs()<3e-5+3e-4*expected.abs(),"{actual} != {expected}");
        }
    };
    for padded_rows in [1,2] {
        let actual=padding_snapshot(&model,padded_rows,&device);
        close(&actual.terms,&expected.terms);assert_eq!(actual.next,expected.next,"physical padding must not consume document RNG");
        for (actual,expected) in [(&actual.source,&expected.source),(&actual.queries,&expected.queries)] {
            close(&actual[..expected.len()],expected);
            assert!(actual[expected.len()..].iter().all(|&gradient|gradient==0.0),"inactive batch rows have exactly zero leaf gradient");
        }
        for (actual,expected) in actual.parameters.iter().zip(&expected.parameters) {close(actual,expected);}
        assert!(actual.source.iter().any(|gradient|gradient.abs()>1e-8)&&actual.queries.iter().any(|gradient|gradient.abs()>1e-8));
        assert!(actual.parameters.iter().flatten().any(|gradient|gradient.abs()>1e-8),"actual pointer projections must train");
    }
}
