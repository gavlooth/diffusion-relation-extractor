use super::*;
use crate::plan::{Candidates,DocumentEntities,Entity};
use crate::pointer::{PointerEndpoint, PointerHead, PointerState, PointerTargets, SourcePointerContext, SourcePointerDocument};
use dre_core::DocumentLayout;
fn plan()->SlotPlan {
    let layout=DocumentLayout::one_document_per_row(&[4],4);
    SlotPlan::new(&layout,&[vec![DocumentEntities {entities:vec![Entity::provided(vec![TokenSpan::new(0,1)]),Entity::provided(vec![TokenSpan::new(2,3)])]}]],&Candidates::AllOrderedPairs).unwrap()
}
fn context(plan: &SlotPlan, device: &Device) -> SourcePointerContext {
    SourcePointerContext::new(plan, Tensor::zeros([1, 4, 2], device),
        &[SourcePointerDocument {row: 0, document: 0, first_token: 0, text: "abcd", token_offsets: &[(0, 1), (1, 2), (2, 3), (3, 4)]}],
        Tensor::zeros([2], device)).unwrap()
}
fn values<const D:usize>(tensor:Tensor<D>)->Vec<f32> {tensor.into_data().try_to_vec_as::<f32>().unwrap()}
#[test]
fn eligibility_masks_unknown_relation_and_unavailable_evidence_cpu() {
    let plan=plan();let device=Device::ndarray();let mut mask=TargetEligibility::none(&plan);
    mask.relation[0]=true;mask.subject[0]=true;
    let gold=[GoldRelation {row:0,document:0,subject:0,object:1,label:1,evidence:Some(TokenSpan::new(0,2))}];
    let targets=RelationTargets::new_with_eligibility(&plan,&gold,2,0,0.25,mask).unwrap();
    let tensors=targets.tensors(&device);
    assert_eq!(values(tensors.weights),vec![1.0,0.0]);
    assert_eq!(values(tensors.evidence_weights),vec![0.0,0.0]);
    assert_eq!(targets.relation_weight(1),0.0,"unknown reverse is never a NO_RELATION training target");
}
#[test]
fn exp004_pointer_missing_field_is_zero_mass_not_none_cpu() {
    let plan = plan(); let device = Device::ndarray(); let context = context(&plan, &device);
    let mut alternatives: Vec<[Vec<PointerEndpoint>; 4]> = (0..2).map(|_| std::array::from_fn(|_| Vec::new())).collect();
    alternatives[0][0] = vec![PointerEndpoint {token: 0, byte_offset: 0}, PointerEndpoint {token: 1, byte_offset: 0}];
    let targets = PointerTargets::new(&context, &alternatives, &[[1.0; 4]; 2], &device).unwrap();
    assert_eq!(values(targets.weights.clone()), vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(targets.fields[0].count, 2);
    assert_eq!(targets.fields[1].count, 0);
    let head = PointerHead::new(2, &device);
    let logits = head.logits(Tensor::zeros([1, 2, 2], &device), &context, 0..2);
    let loss = head.loss_fields(&logits, &PointerState::masked(&context), &context, &targets);
    assert_eq!(values(loss[0].mass.clone()), vec![1.0]);
    assert_eq!(values(loss[1].mass.clone()), vec![0.0]);
    assert_eq!(values(loss[1].mean()), vec![0.0]);
}
#[test]
fn explicit_full_eligibility_preserves_legacy_targets_cpu() {
    let plan=plan();let device=Device::ndarray();
    let mask=TargetEligibility {relation:vec![true;2],evidence:vec![true;2],subject:vec![true;2],object:vec![true;2]};
    let gold=[GoldRelation {row:0,document:0,subject:0,object:1,label:1,evidence:Some(TokenSpan::new(0,2))}];
    let legacy=RelationTargets::new(&plan,&gold,2,0,0.25).unwrap();
    let explicit=RelationTargets::new_with_eligibility(&plan,&gold,2,0,0.25,mask.clone()).unwrap();
    let a=legacy.tensors(&device);let b=explicit.tensors(&device);
    assert_eq!(values(a.relation_distribution),values(b.relation_distribution));
    assert_eq!(values(a.weights.clone()),values(b.weights));assert_eq!(values(a.evidence_weights),values(b.evidence_weights));
    use rand::SeedableRng;
    let sampled=|targets:&RelationTargets|targets.sampled_tensors(&device,&mut StdRng::seed_from_u64(731));
    let old=sampled(&legacy);let new=sampled(&explicit);
    assert_eq!(values(old.relation_distribution),values(new.relation_distribution));
    assert_eq!(values(old.evidence_weights),values(new.evidence_weights));
    let ints=|tensor:Tensor<2,Int>|tensor.into_data().try_to_vec_as::<i64>().unwrap();
    assert_eq!(ints(old.evidence_start),ints(new.evidence_start));
    assert_eq!(ints(old.evidence_end),ints(new.evidence_end));
}
