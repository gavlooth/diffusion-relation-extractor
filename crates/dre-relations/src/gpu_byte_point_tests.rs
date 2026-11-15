#![cfg(feature="cuda")]
use super::*;
use crate::plan::{boolean,float,SlotPlan};
use crate::pointer::SourcePointerDocument;
use dre_core::DocumentLayout;

fn values<const D:usize>(tensor:Tensor<D>)->Vec<f32> {
    tensor.inner().to_data().try_to_vec_as::<f32>().unwrap()
}
fn close(name:&str,actual:&[f32],expected:&[f32]) {
    assert_eq!(actual.len(),expected.len());
    for (i,(&a,&e)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite()&&e.is_finite(),"{name}[{i}] finite: {a}, {e}");
        assert!((a-e).abs()<=3e-4*(1.0+e.abs()),"{name}[{i}]: {a} != {e}");
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn byte_point_compaction_preserves_ordinals_values_and_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],Tensor::zeros([2],&device)).unwrap();
    let classes=context.byte_classes;let width=context.none+1;
    let query=float((0..4*2*classes).map(|i|(i%7) as f32*0.13-0.4).collect(),[4,2,classes],&device).require_grad();
    let source=float((0..width*classes).map(|i|(i%5) as f32*0.17-0.3).collect(),[1,width,classes],&device).require_grad();
    let sampling=GpuSamplingSource::new(&context,None).unwrap();
    let support=sampling.canonical_width;
    let weights=float((0..2*4*support).map(|i|(i%11) as f32*1.2-3.0).collect(),[2,4,support],&device).require_grad();
    let evidence=sampling.canonical_byte_evidence(weights.clone());
    let projection=GpuByteProjection{query:query.clone(),source:source.clone()};
    let owner=vec![1,-1,0,1,0,0,99,0,1,0];
    let field=vec![3,0,0,3,1,0,0,4,3,0];
    let token=vec![1,0,0,1,0,1,0,0,1,0];
    let byte=vec![1,0,0,0,1,1,0,0,1,0];
    let live=vec![true,true,true,true,true,false,true,true,true,false];
    let n=owner.len();
    let actual=projection.point_log_probs(&context,int(owner.clone(),[n],&device),int(field.clone(),[n],&device),
        int(token.clone(),[n],&device),int(byte.clone(),[n],&device),boolean(live,[n],&device),Some(&evidence));
    let selected=vec![0i32,2,3,4,8];let selected_count=selected.len();
    let actual_values=values(actual.clone());
    for (i,&value) in actual_values.iter().enumerate() {
        if selected.contains(&(i as i32)) {assert!(value.is_finite());}else{assert_eq!(value,f32::NEG_INFINITY);}
    }
    assert_eq!(actual_values[0],actual_values[8],"duplicate byte points retain their original ordinals");
    let coefficients=float(vec![0.7,-1.2,0.5,-0.3,2.0],[selected_count],&device);
    let selected_tensor=int(selected.clone(),[selected_count],&device);
    let actual_gradient=(actual.select(0,selected_tensor)*coefficients.clone()).sum().backward();
    let actual_query=values(query.grad(&actual_gradient).expect("query gradient"));
    let actual_source=values(source.grad(&actual_gradient).expect("source gradient"));
    let actual_weights=values(weights.grad(&actual_gradient).expect("signed evidence gradient"));
    let rq=query.detach().require_grad();let rs=source.detach().require_grad();let rw=weights.detach().require_grad();
    let mut reference=Vec::new();
    for &i in &selected {
        let i=i as usize;let owner=owner[i] as usize;let field=field[i] as usize;let token=token[i] as usize;let byte=byte[i] as usize;
        let logits=rq.clone().slice([field..field+1,owner..owner+1,0..classes]).reshape([classes])
            +rs.clone().slice([0..1,token..token+1,0..classes]).reshape([classes]);
        let outside=context.byte_outside.clone().slice([0..1,token..token+1,0..classes]).reshape([classes]);
        let base=log_softmax(logits.mask_fill(outside.clone(),f32::NEG_INFINITY),0);
        let evidence=rw.clone().slice([owner..owner+1,field..field+1,0..support]).reshape([support])
            .select(0,int((0..classes).map(|byte|(token+byte) as i32).collect(),[classes],&device));
        reference.push(log_softmax((base+evidence).mask_fill(outside,f32::NEG_INFINITY),0).slice([byte..byte+1]));
    }
    let reference=Tensor::cat(reference,0);
    close("values",&selected.iter().map(|&i|actual_values[i as usize]).collect::<Vec<_>>(),&values(reference.clone()));
    let reference_gradient=(reference*coefficients).sum().backward();
    close("query",&actual_query,&values(rq.grad(&reference_gradient).expect("reference query")));
    close("source",&actual_source,&values(rs.grad(&reference_gradient).expect("reference source")));
    close("signed evidence",&actual_weights,&values(rw.grad(&reference_gradient).expect("reference evidence")));
    let empty=projection.point_log_probs(&context,int(vec![-1;n],[n],&device),int(vec![99;n],[n],&device),
        int(vec![-1;n],[n],&device),int(vec![-1;n],[n],&device),boolean(vec![false;n],[n],&device),None);
    assert!(!empty.is_tracked(),"no live points must not build a zero-contribution graph");
    assert!(values(empty).iter().all(|&v|v==f32::NEG_INFINITY));
}
