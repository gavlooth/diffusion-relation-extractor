use super::*;
use dre_relations::pointer::SourcePointerDocument;
#[test]
fn inference_proposals_replay_by_source_query_round_field_not_padding_or_call_slices_cpu() {
    let device=Device::ndarray();
    let layout=DocumentLayout::one_document_per_row(&[3],4);
    let plan=SlotPlan::queries(&layout,&[vec![3]]).unwrap();
    let padded=plan.clone().with_slot_padding(plan.slots_per_row()+8);
    let digest=sha256(b"same immutable document");
    let draws=|plan:&SlotPlan,seed,id:&str,first,end| {
        let source=[SourcePointerDocument {row:0,document:0,first_token:0,text:"abc",token_offsets:&[(0,1),(1,2),(2,3)]}];
        let context=SourcePointerContext::new(plan,Tensor::zeros([1,4,1],&device),&source,Tensor::zeros([1],&device)).unwrap();
        let observed=vec![[None;4];plan.batch()*plan.slots_per_row()];
        crate::proposal_identity::inference_proposal_uniforms(plan,seed,id,&digest,"synthetic",&context,&observed,first,end,&device)
    };
    let full=draws(&plan,17,"source-id",0,10);
    let padded_draws=draws(&padded,17,"source-id",0,10);
    let window=draws(&plan,17,"source-id",3,10);
    for round in 0..10 {
        let original=full[round].clone().slice([0..1,0..3]).to_data().try_to_vec_as::<f32>().unwrap();
        let padded=padded_draws[round].clone().slice([0..1,0..3]).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(original,padded);assert!(original.iter().all(|&value|(0.0..1.0).contains(&value)));
        if round>=3 {assert_eq!(full[round].to_data(),window[round-3].to_data());}
        assert!(original.windows(2).any(|pair|pair[0]!=pair[1]),"fields have independently indexed variates");
    }
    let changed=draws(&plan,18,"source-id",0,1);
    assert_ne!(full[0].to_data(),changed[0].to_data());
    let changed=draws(&plan,17,"other-source",0,1);
    assert_ne!(full[0].to_data(),changed[0].to_data());
}
