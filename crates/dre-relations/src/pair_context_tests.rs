#![cfg(feature="cuda")]
use super::*;

fn values<const D:usize>(x:Tensor<D>)->Vec<f32>{x.inner().to_data().try_to_vec_as::<f32>().unwrap()}
fn close(name:&str,a:&[f32],b:&[f32]){
    assert_eq!(a.len(),b.len(),"{name}");
    for (i,(&a,&b)) in a.iter().zip(b).enumerate(){assert!(a.is_finite()&&b.is_finite()&&(a-b).abs()<3e-4*(1.0+b.abs()),"{name}[{i}]: {a} != {b}");}
}
fn source(device:&Device)->Tensor<3>{
    float((0..160).flat_map(|index|{
        let row=index/80;let token=index%80;
        let valid=if row==0{token<75}else{token<40};
        [0,1].map(|h|if !valid{f32::NAN}else{((token*3+h*7+row) as f32*0.13).sin()+if row==0&&token>=65{1000.0}else{0.0}})
    }).collect(),[2,80,2],device).require_grad()
}
fn direct(source:&Tensor<3>,row:usize,first:usize,last:usize,tokens:[usize;4])->Tensor<2>{
    let [ss,se,os,oe]=tokens;let left=ss.min(os);let right=se.max(oe)+1;
    let radius=dre_attention::LOCAL_ATTENTION_RADIUS;let device=source.device();
    let mean=|lo:usize,hi:usize|if lo<hi{source.clone().slice([row..row+1,lo..hi]).mean_dim(1).reshape([1,2])}else{Tensor::zeros([1,2],&device)};
    Tensor::cat(vec![mean(left.saturating_sub(radius).max(first),left),mean(se.min(oe)+1,ss.max(os)),mean(right,(right+radius).min(last+1))],1)
}

#[test]
#[ignore="Controlled CUDA pair-context boundary/value/source-gradient oracle; requires DRE_TEST_GPU=1"]
fn gpu_pair_context_document_bounds_values_and_source_gradients(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device().autodiff();
    let actual_source=source(&device);let reference_source=actual_source.clone().detach().require_grad();
    let ranges=vec![vec![(0,64),(65,74)],vec![(0,39)]];
    // Full gap >24, swapped roles, adjacency, overlap, identical mentions,
    // document ends, another packed document, another row, EMPTY, cross-doc,
    // negatives, padding, inverted bounds, out-of-range row and false validity.
    let cases:[([i32;8],bool,Option<(usize,usize,usize,[usize;4])>);15]=[
        ([0,0,0,1,5,8,50,52],true,Some((0,0,64,[5,8,50,52]))),
        ([0,1,0,2,50,52,5,8],true,Some((0,0,64,[50,52,5,8]))),
        ([0,0,0,1,3,4,5,6],true,Some((0,0,64,[3,4,5,6]))),
        ([0,0,0,1,3,8,5,10],true,Some((0,0,64,[3,8,5,10]))),
        ([0,0,0,1,3,8,3,8],true,Some((0,0,64,[3,8,3,8]))),
        ([0,0,0,1,0,0,64,64],true,Some((0,0,64,[0,0,64,64]))),
        ([0,2,1,1,65,66,72,74],true,Some((0,65,74,[65,66,72,74]))),
        ([1,3,2,1,1,3,35,39],true,Some((1,0,39,[1,3,35,39]))),
        ([0,0,0,0,5,8,50,52],true,None),
        ([0,0,0,1,63,64,65,66],true,None),
        ([0,0,0,1,-3,-1,5,6],true,None),
        ([0,0,0,1,75,76,77,79],true,None),
        ([0,0,0,1,8,3,10,11],true,None),
        ([7,0,0,1,0,1,3,4],true,None),
        ([-7,-7,-7,-7,-7,-7,-7,-7],false,None),
    ];let n=cases.len();
    let addresses=int(cases.iter().flat_map(|c|c.0).collect(),[n,8],&device);
    let valid=boolean(cases.iter().map(|c|c.1).collect(),[n],&device);
    let prefix=SourcePrefix::new(actual_source.clone(),&ranges);
    let actual=prefix.summaries(&addresses,valid,0);
    let expected=Tensor::cat(cases.iter().map(|case|match case.2{
        Some((row,first,last,tokens))=>direct(&reference_source,row,first,last,tokens),
        None=>Tensor::zeros([1,6],&device),
    }).collect(),0);
    close("document-reset means",&values(actual.clone()),&values(expected.clone()));
    let projected=float((0..24).map(|i|(i as f32*0.17).cos()*0.1).collect(),[6,4],&device).require_grad();
    let reference_weight=projected.clone().detach().require_grad();
    let objective=|x:Tensor<2>|(x.clone()*x*0.03).sum();
    let a=objective(actual.matmul(projected.clone())).backward();let b=objective(expected.matmul(reference_weight.clone())).backward();
    let actual_gradient=values(actual_source.grad(&a).unwrap());let expected_gradient=values(reference_source.grad(&b).unwrap());
    close("attached source gradient",&actual_gradient,&expected_gradient);
    close("projection gradient",&values(projected.grad(&a).unwrap()),&values(reference_weight.grad(&b).unwrap()));
    assert!(actual_gradient.iter().any(|v|v.abs()>1e-7));
    assert!(actual_gradient[75*2..80*2].iter().all(|v|*v==0.0),"poisoned padding never participates");
    assert!(actual_gradient[(80+40)*2..].iter().all(|v|*v==0.0));
}

#[test]
#[ignore="Controlled CUDA unique-pair grouping/storage oracle; requires DRE_TEST_GPU=1"]
fn gpu_pair_context_repeated_relations_slots_and_swaps_share_projection(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device().autodiff();
    let source=source(&device);let prefix=SourcePrefix::new(source.clone(),&[vec![(0,64),(65,74)],vec![(0,39)]]);
    let n=32769;let addresses=int((0..n).flat_map(|i|if i%2==0{[0,(i%32) as i32,0,1,5,8,50,52]}else{[0,(i%32) as i32,0,2,50,52,5,8]}).collect(),[n,8],&device);
    let span_ids=int((0..n).flat_map(|i|if i%2==0{[1,2]}else{[2,1]}).collect(),[n,2],&device);
    let weight=float((0..24).map(|i|(i as f32*0.13).sin()*0.2).collect(),[6,4],&device).require_grad();
    let cache=project_pairs(&prefix,&weight,&addresses,&boolean(vec![true;n],[n],&device),&span_ids,3,0);
    assert_eq!(cache.unique_count,2,"only EMPTY and one physical pair");assert_eq!(cache.values.dims(),[2,4]);assert_eq!(cache.ids.dims(),[n]);
    let ids=cache.ids.clone().to_data().try_to_vec_as::<i64>().unwrap();assert!(ids.iter().all(|id|*id==1));
    close("cached versus independent direct projection",&values(cache.values.clone().slice([1..2])),&values(direct(&source,0,0,64,[5,8,50,52]).matmul(weight.clone())));
    let gradients=cache.values.select(0,cache.ids).mean().backward();
    assert!(values(weight.grad(&gradients).unwrap()).iter().any(|v|v.abs()>1e-8));
    assert!(values(source.grad(&gradients).unwrap()).iter().any(|v|v.abs()>1e-8));
}
