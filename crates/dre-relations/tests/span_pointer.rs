use burn::prelude::*;
use dre_core::{DocumentLayout,gpu_device};
use dre_relations::{Candidates,DocumentEntities,Entity,PairFeatures,SlotPlan,TokenSpan};
use dre_relations::pointer::{PointerBank,PointerLogits,PointerState,pointer_loss};
use dre_relations::span_proposer::{ProposalDocument,SpanProposal,SpanProposerConfig,SpanScores,SpanTargets,span_proposal_loss,threshold_for_recall};
fn tensor<const D:usize>(values:Vec<f32>,shape:[usize;D],device:&Device)->Tensor<D>{Tensor::from_data(TensorData::new(values,shape),device)}

#[test]
fn span_recall_target_cpu() {
    let proposal=|s,e,c| SpanProposal {tokens:TokenSpan::new(s,e),start:s,end:e,confidence:c,entity_type:None};
    let proposals=vec![proposal(0,1,0.9),proposal(2,3,0.6),proposal(4,5,0.2)];
    assert_eq!(threshold_for_recall(&proposals,&[(0,1),(2,3)],1.0).unwrap(),0.6);
    assert!(threshold_for_recall(&proposals,&[(0,1),(8,9)],1.0).is_err());
}
#[test]
fn span_proposer() {
    let device=gpu_device();
    let scores=SpanScores {start:tensor(vec![2.0,1.0,-1.0,2.0,99.0],[1,5],&device),end:tensor(vec![1.0,2.0,-1.0,2.0,99.0],[1,5],&device),types:None};
    let offsets_a=[(0,2),(2,3)];let offsets_b=[(0,3),(3,4)];
    let documents=[ProposalDocument {row:0,first_token:0,text:"é!",token_offsets:&offsets_a},ProposalDocument {row:0,first_token:2,text:"中?",token_offsets:&offsets_b}];
    let config=SpanProposerConfig::new().with_max_span_tokens(2).with_min_confidence(0.0);
    let proposals=scores.propose(&documents,&config);
    assert_eq!(proposals.iter().map(Vec::len).collect::<Vec<_>>(),vec![3,3]);
    for (doc,spans) in documents.iter().zip(&proposals) {for span in spans {assert!(doc.text.get(span.start..span.end).is_some());assert!(span.tokens.end<=doc.token_offsets.len());}}
    let expected=(1.0f64/(1.0+(-2.0f64).exp())*1.0/(1.0+(-2.0f64).exp())).sqrt();
    assert!((proposals[0].iter().find(|p|p.start==0&&p.end==3).unwrap().confidence as f64-expected).abs()<1e-6);
    let targets=SpanTargets::new(1,5,&[(0,TokenSpan::new(0,2),None)],vec![1.0,1.0,0.0,0.0,0.0],&device);
    let actual=span_proposal_loss(&scores,&targets).into_scalar::<f32>() as f64;
    let softplus=|x:f64| (1.0+x.exp()).ln();
    let reference=(softplus(2.0)-2.0+softplus(1.0)+softplus(1.0)+softplus(2.0)-2.0)/2.0;
    assert!((actual-reference).abs()<2e-6,"{actual} != {reference}");
    let partial=SpanTargets::new(1,5,&[(0,TokenSpan::new(0,2),None)],vec![0.0;5],&device);
    assert_eq!(partial.start_weights.to_data().try_to_vec::<f32>().unwrap(),vec![1.0,0.0,0.0,0.0,0.0]);
    assert_eq!(partial.end_weights.to_data().try_to_vec::<f32>().unwrap(),vec![0.0,1.0,0.0,0.0,0.0]);
    let positive_loss=span_proposal_loss(&scores,&partial).into_scalar::<f32>() as f64;
    assert!((positive_loss-2.0*(softplus(2.0)-2.0)).abs()<2e-6);
    let observed=partial.mask_observed(Tensor::ones([1,5],&device),Tensor::ones([1,5],&device));
    assert_eq!(span_proposal_loss(&scores,&observed).into_scalar::<f32>(),0.0);
}
fn fixture(device:&Device)->(SlotPlan,PointerBank) {
    let docs=vec![vec![DocumentEntities {entities:vec![Entity::provided(vec![TokenSpan::new(0,1)]),Entity::provided(vec![TokenSpan::new(1,2)])]},DocumentEntities {entities:vec![Entity::provided(vec![TokenSpan::new(0,1)]),Entity::provided(vec![TokenSpan::new(1,2)])]}]];
    let plan=SlotPlan::new(&DocumentLayout::packed(vec![vec![2,2]],5),&docs,&Candidates::AllOrderedPairs).unwrap();
    let pairs=PairFeatures {entities:tensor(vec![1.0,0.0,0.0,1.0,2.0,0.0,0.0,2.0],[4,2],device),pairs:Tensor::zeros([1,4,2],device)};
    let bank=PointerBank::from_plan(&plan,&pairs,Tensor::zeros([2],device));(plan,bank)
}
#[test]
fn pointer_mode() {
    let device=gpu_device();let (_plan,bank)=fixture(&device);
    let state=PointerState::initial(&bank,&[Some(0),None,None,None],&[None,None,Some(3),None]);
    let logits=PointerLogits {subject:Tensor::zeros([1,4,5],&device).mask_fill(bank.outside.clone(),f32::NEG_INFINITY),object:Tensor::zeros([1,4,5],&device).mask_fill(bank.outside.clone(),f32::NEG_INFINITY)};
    let schedule=dre_relations::DenoiseSchedule {steps:4,eta:0.5,temperature:1.0,slot_chunk:2};
    let next=state.update(&logits,&schedule);
    let subject=next.subject.clone().into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(&subject[..5],&[1.0,0.0,0.0,0.0,0.0]);
    for row in subject.chunks(5) {assert!((row.iter().sum::<f32>()-1.0).abs()<1e-6);}
    let rho=next.visibility.clone().into_data().try_to_vec::<f32>().unwrap();assert_eq!(rho,vec![1.0,0.25,0.25,0.25,0.25,1.0,0.25,0.25]);
    let loss=pointer_loss(&logits,&state,bank.prior.clone(),bank.prior.clone(),Tensor::ones([1,4,2],&device)).into_scalar::<f32>() as f64;
    assert!((loss-2.0*3.0f64.ln()).abs()<2e-6);
}
#[test]
fn packed_row_isolation() {
    let device=gpu_device();let (_,bank)=fixture(&device);
    let values=bank.prior.clone().into_data().try_to_vec::<f32>().unwrap();
    for (slot,row) in values.chunks(5).enumerate() {if slot<2 {assert_eq!(&row[2..4],&[0.0,0.0]);} else {assert_eq!(&row[..2],&[0.0,0.0]);}}
}
#[test]
fn mode_separation() {
    let device=gpu_device();let (plan,bank)=fixture(&device);let slots=plan.tensors(&device);
    let provided=dre_relations::SoftState::initial(&plan,&slots,2,None,&device);
    let pointer=PointerState::masked(&bank);
    let visible=provided.visibility.into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(&visible[..4],&[1.0,0.0,1.0,0.0]);
    assert!(pointer.visibility.into_data().try_to_vec::<f32>().unwrap().iter().all(|&x|x==0.0));
}

#[test]
fn pointer_unrolled_training() {
    use dre_relations::{AnnotationDenoiserConfig,PairEncoderConfig,PointerTargets,RelationTargets,TrainingInputs};
    let device=gpu_device().autodiff();device.seed(72);
    let (plan,_)=fixture(&device);let slots=plan.tensors(&device);
    let layout=dre_core::BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],5),&device);
    let features=tensor((0..20).map(|i|(i as f32-7.0)/11.0).collect(),[1,5,4],&device);
    let pair_encoder=PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device);
    let pairs=pair_encoder.forward(features.clone(),&slots);
    let denoiser=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).init(&device);
    let bank=PointerBank::from_plan(&plan,&pairs,denoiser.pointer_head.none.val());
    let cache=denoiser.prepare(features.clone(),features.clone(),&layout);
    let targets=RelationTargets::new(&plan,&[],3,0,0.1).unwrap();
    let pointer_targets=PointerTargets::from_pairs(&plan,&bank,targets.tensors(&device).weights);
    let schedule=dre_relations::DenoiseSchedule {steps:4,eta:0.5,temperature:1.0,slot_chunk:1};
    let inputs=TrainingInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,targets:&targets,relation_prior:None};
    let loss=denoiser.pointer_training_loss(inputs,&bank,&pointer_targets,&schedule,8,1.0,1.0,&mut rand::SeedableRng::seed_from_u64(81));
    assert!(loss.total.clone().inner().into_scalar::<f32>().is_finite());
    let gradients=loss.total.backward();
    let pointer_gradient=denoiser.pointer_head.subject_query.weight.val().grad(&gradients).expect("subject pointer gradient");
    assert!(pointer_gradient.into_data().try_to_vec::<f32>().unwrap().iter().any(|v|v.abs()>0.0));
    let pairs=pairs.without_autodiff();let bank=PointerBank::from_plan(&plan,&pairs,denoiser.valid().pointer_head.none.val());
    let output=denoiser.valid().run_pointer(&plan,&pairs,&cache.without_autodiff(),&slots.without_autodiff(),&bank,&schedule,None);
    assert_eq!(output.steps,4);
    assert_eq!(output.pointers.subject.dims(),[1,4,5]);
    let proposer=SpanProposerConfig::new().with_hidden(4).init(&device);
    let span_targets=SpanTargets::new(1,5,&[(0,TokenSpan::new(0,1),None)],vec![1.0,1.0,1.0,1.0,0.0],&device);
    let span_loss=span_proposal_loss(&proposer.forward(features),&span_targets);
    let gradients=span_loss.backward();
    assert!(proposer.start.weight.val().grad(&gradients).is_some());
}

fn pointer_partition_regression(device:Device) {
    use dre_relations::pointer::pointer_loss_fields;
    let parameter=tensor(vec![0.2,-0.1,0.5,-0.4,0.3,0.1],[2,3],&device).require_grad();
    let state=PointerState {
        subject:Tensor::ones([1,4,3],&device)/3.0,object:Tensor::ones([1,4,3],&device)/3.0,
        visibility:Tensor::zeros([1,4,2],&device),
        observed:tensor(vec![1.0,0.0,0.0,1.0,0.0,1.0,0.0,0.0],[1,4,2],&device),
    };
    let target=tensor(vec![1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0],[1,4,3],&device);
    let objective=|split:bool| {
        let logits=PointerLogits {
            subject:parameter.clone().slice([0..1,0..3]).reshape([1,1,3]).expand([1,4,3]),
            object:parameter.clone().slice([1..2,0..3]).reshape([1,1,3]).expand([1,4,3]),
        };
        let weights=Tensor::ones([1,4,2],&device)*0.1;
        let whole=pointer_loss_fields(&logits,&state,target.clone(),target.clone(),weights.clone());
        assert!((whole[0].mass.clone().into_scalar::<f32>()-0.3).abs()<1e-6);
        assert!((whole[1].mass.clone().into_scalar::<f32>()-0.2).abs()<1e-6);
        if !split {return whole[0].mean()+whole[1].mean();}
        let mut loss=Tensor::zeros([1],&device);
        for range in [0..2,2..4] {
            let slice=|x:Tensor<3>|x.slice([0..1,range.clone(),0..3]);
            let fields=|x:Tensor<3>|x.slice([0..1,range.clone(),0..2]);
            let local=PointerState {subject:slice(state.subject.clone()),object:slice(state.object.clone()),
                visibility:fields(state.visibility.clone()),observed:fields(state.observed.clone())};
            let logits=PointerLogits {subject:slice(logits.subject.clone()),object:slice(logits.object.clone())};
            let [s,o]=pointer_loss_fields(&logits,&local,slice(target.clone()),slice(target.clone()),fields(weights.clone()));
            loss=loss+s.numerator/whole[0].mass.clone()+o.numerator/whole[1].mass.clone();
        }
        loss
    };
    let whole=objective(false);
    let whole_value=whole.clone().into_scalar::<f32>();
    let whole_grad=parameter.grad(&whole.backward()).unwrap().into_data().try_to_vec::<f32>().unwrap();
    let split=objective(true);
    assert!((whole_value-split.clone().into_scalar::<f32>()).abs()<1e-6);
    let split_grad=parameter.grad(&split.backward()).unwrap().into_data().try_to_vec::<f32>().unwrap();
    assert!(whole_grad.iter().any(|x|x.abs()>1e-5));
    for (a,b) in whole_grad.iter().zip(split_grad) {assert!((a-b).abs()<1e-6,"{a} != {b}");}
    let logits=PointerLogits {subject:Tensor::zeros([1,4,3],&device),object:Tensor::zeros([1,4,3],&device)};
    assert_eq!(pointer_loss(&logits,&state,target.clone(),target,Tensor::zeros([1,4,2],&device)).into_scalar::<f32>(),0.0);
}

#[test]
fn pointer_partition_loss_and_gradient_cpu() {
    pointer_partition_regression(Device::ndarray().autodiff());
}

#[test]
fn pointer_partition_loss_and_gradient_gpu() {
    pointer_partition_regression(gpu_device().autodiff());
}

#[test]
fn evidence_alternative_sampling_restarts_deterministically_cpu() {
    use dre_relations::{GoldRelation,RelationTargets};
    use rand::{SeedableRng,rngs::StdRng};
    let document=DocumentEntities {entities:vec![Entity::provided(vec![TokenSpan::new(0,1)]),Entity::provided(vec![TokenSpan::new(2,3)])]};
    let plan=SlotPlan::new(&DocumentLayout::one_document_per_row(&[4],4),&[vec![document]],&Candidates::Supplied(vec![vec![vec![(0,1)]]])).unwrap();
    let gold:Vec<_>=[TokenSpan::new(0,1),TokenSpan::new(2,3)].into_iter().map(|span|GoldRelation {
        row:0,document:0,subject:0,object:1,label:1,evidence:Some(span)
    }).collect();
    let targets=RelationTargets::new(&plan,&gold,2,0,0.1).unwrap();
    let device=Device::ndarray();
    let mut seen=std::collections::BTreeSet::new();
    for step in 0..32 {
        let mut rng=StdRng::seed_from_u64(step);
        let mut resumed=StdRng::seed_from_u64(step);
        let first=targets.sampled_tensors(&device,&mut rng).evidence_start.into_data().try_to_vec_as::<i32>().unwrap();
        let replay=targets.sampled_tensors(&device,&mut resumed).evidence_start.into_data().try_to_vec_as::<i32>().unwrap();
        assert_eq!(first,replay);seen.insert(first[0]);
    }
    assert_eq!(seen.into_iter().collect::<Vec<_>>(),vec![0,2]);
}

#[test]
fn pointer_training_samples_evidence_alternatives() {
    use dre_relations::{AnnotationDenoiserConfig,PairEncoderConfig,PointerTargets,RelationTargets,TrainingInputs,GoldRelation,SoftState};
    use rand::{SeedableRng,Rng,rngs::StdRng};
    let device=gpu_device().autodiff();device.seed(912);
    let (plan,_)=fixture(&device);let slots=plan.tensors(&device);
    let layout=dre_core::BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],5),&device);
    let features=tensor((0..20).map(|i|i as f32/17.0).collect(),[1,5,4],&device);
    let pairs=PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device).forward(features.clone(),&slots);
    let denoiser=AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(4).with_labels(3).init(&device);
    let bank=PointerBank::from_plan(&plan,&pairs,denoiser.pointer_head.none.val());
    let cache=denoiser.prepare(features.clone(),features,&layout);
    let gold:Vec<_>=[TokenSpan::new(0,1),TokenSpan::new(1,2)].into_iter().map(|span|GoldRelation {
        row:0,document:0,subject:0,object:1,label:1,evidence:Some(span)
    }).collect();
    let targets=RelationTargets::new(&plan,&gold,3,0,0.1).unwrap();
    let pointer_targets=PointerTargets::from_pairs(&plan,&bank,targets.tensors(&device).weights);
    let schedule=dre_relations::DenoiseSchedule {steps:1,eta:0.5,temperature:1.0,slot_chunk:4};
    let mut seen=std::collections::BTreeSet::new();
    for seed in 0..16 {
        let mut rng=StdRng::seed_from_u64(seed);
        let mut replay=StdRng::seed_from_u64(seed);
        let sampled=targets.sampled_tensors(&device,&mut replay);
        seen.insert(sampled.evidence_start.clone().into_data().try_to_vec_as::<i32>().unwrap()[0]);
        let output=denoiser.step_pointer(&pairs,&cache,&slots,&SoftState::initial(&plan,&slots,3,None,&device),&PointerState::masked(&bank),&bank,4);
        let expected=dre_relations::evidence_loss(output.annotations.evidence_start,output.annotations.evidence_end,&sampled).into_scalar::<f32>();
        let loss=denoiser.pointer_training_loss(TrainingInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,targets:&targets,relation_prior:None},
            &bank,&pointer_targets,&schedule,1,1.0,1.0,&mut rng);
        assert!((loss.evidence.into_scalar::<f32>()-expected).abs()<1e-6);
        assert_eq!(rng.random::<u64>(),replay.random::<u64>(),"restart must replay evidence choices and RNG consumption");
    }
    assert_eq!(seen.into_iter().collect::<Vec<_>>(),vec![0,1],"both disjoint evidence alternatives must be trained");
}
