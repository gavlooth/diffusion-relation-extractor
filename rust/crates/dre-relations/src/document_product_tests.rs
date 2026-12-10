use std::sync::Arc;
use burn::{prelude::*, tensor::{DType, TensorData}, nn::LinearConfig};
use dre_core::{DocumentLayout, gpu_device};
use crate::{plan::SlotPlan, pointer::{SourcePointerContext, SourcePointerDocument}, document_product::DocumentProducts};

fn download<const R: usize>(value: Tensor<R>) -> Vec<f32> { value.to_data().try_to_vec_as::<f32>().unwrap() }
fn close(actual: &[f32], expected: &[f32], mixed: bool, label: &str) {
    assert_eq!(actual.len(), expected.len());
    let (absolute, relative) = if mixed { (0.0025f32, 0.025f32) } else { (3e-5, 6e-4) };
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && e.is_finite(), "{label}[{index}] nonfinite: {a}, {e}");
        assert!((a-e).abs() <= absolute+relative*e.abs(), "{label}[{index}] {a} != {e}");
    }
}
fn plan() -> SlotPlan {
    let layout = DocumentLayout::packed(vec![vec![1,3,65],vec![5],vec![]],83);
    SlotPlan::queries(&layout,&[vec![3,2,1],vec![4],vec![]]).unwrap().with_slot_padding(12)
        .permute_slots(&[vec![5,0,3,1,4,2],vec![3,1,0,2],vec![]]).unwrap()
}
fn metadata(plan: &SlotPlan, device: &Device) -> DocumentProducts {
    let docs: Vec<_> = (0..plan.batch()).map(|row| Arc::new((0..plan.slots_per_row())
        .map(|query|plan.slot(row,query).map(|slot|slot.document)).collect())).collect();
    let ranges: Vec<_> = (0..plan.batch()).map(|row|Arc::new((0..plan.documents_in_row(row))
        .map(|document|plan.document_range(row,document)).collect())).collect();
    DocumentProducts::new(&docs,&ranges,plan.tokens(),device)
}
fn outside(plan: &SlotPlan, sources: usize, device: &Device) -> Tensor<3,Bool> {
    let mut mask=vec![true;plan.batch()*plan.slots_per_row()*sources];
    for row in 0..plan.batch() {for q in 0..plan.slots_per_row() {
        if let Some(slot)=plan.slot(row,q) {let (first,last)=plan.document_range(row,slot.document);
            for t in first..=last {mask[(row*plan.slots_per_row()+q)*sources+t]=false;}}
        if sources>plan.tokens() {mask[(row*plan.slots_per_row()+q)*sources+plan.tokens()]=false;}
    }}
    Tensor::from_data(TensorData::new(mask,[plan.batch(),plan.slots_per_row(),sources]),device)
}
fn operand(shape:[usize;3], field:usize, strided:bool, device:&Device)->(Tensor<3>,Tensor<3>) {
    let [b,m,n]=shape;
    if strided {
        let values=(0..b*n*(m+2)).map(|i|0.2+((i*13+field*23) as f32*0.03).sin()*0.07).collect::<Vec<_>>();
        let original=Tensor::from_data(TensorData::new(values,[b,n,m+2]),device).require_grad();
        let view=original.clone().swap_dims(1,2).slice([0..b,1..m+1,0..n]);
        (original,view)
    } else {
        let values=(0..b*m*n).map(|i|0.2+((i*13+field*23) as f32*0.03).sin()*0.07).collect::<Vec<_>>();
        let original=Tensor::from_data(TensorData::new(values,shape),device).require_grad();
        (original.clone(),original)
    }
}
fn snapshot(plan:&SlotPlan, products:&DocumentProducts, expected_product:bool, sources:usize, strided:bool, mixed:bool, grouped:bool, device:&Device)->(Vec<f32>,[Vec<f32>;2]) {
    let [batch,queries,h]=[plan.batch(),plan.slots_per_row(),17];
    let (a,input)=operand([batch,queries,if expected_product{sources}else{h}],0,strided,device);
    let (b,source)=operand([batch,sources,h],1,strided,device);
    let mask=outside(plan,sources,device);
    let input=if expected_product {input.mask_fill(mask.clone(),0.0)}else{input};
    let input=if mixed {input.cast(DType::BF16)}else{input};
    let source=if mixed {source.cast(DType::BF16)}else{source};
    // Public CUDA matmul is the independent dense mathematical oracle. It is
    // not a copy of the production grouped operation or a CPU model backend.
    let output=if expected_product {
        if grouped {products.expected(input,source)}else{input.matmul(source)}
    } else {
        let output=if grouped {products.scores(input,source)}else{input.matmul(source.swap_dims(1,2))};
        output.mask_fill(mask,0.0)
    }.cast(DType::F32);
    let shape=output.dims();
    let upstream=Tensor::from_data(TensorData::new((0..shape.iter().product()).map(|i|0.7+((i*7) as f32*0.02).cos()*0.1).collect::<Vec<_>>(),shape),device);
    let values=download(output.clone());let grads=(output*upstream).sum().backward();
    (values,[download(a.grad(&grads).unwrap()),download(b.grad(&grads).unwrap())])
}
#[test]
#[ignore="CUDA; requires DRE_TEST_GPU=1"]
fn document_products_values_and_full_adjoints_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let base=gpu_device();let device=base.clone().autodiff();let plan=plan();let products=metadata(&plan,&base);
    for expected_product in [false,true] {for sources in [plan.tokens(),plan.tokens()+1] {for strided in [false,true] {for mixed in [false,true] {
        let a=snapshot(&plan,&products,expected_product,sources,strided,mixed,true,&device);
        let e=snapshot(&plan,&products,expected_product,sources,strided,mixed,false,&device);
        let case=format!("expected={expected_product}, sources={sources}, strided={strided}, dtype={}",if mixed{"BF16"}else{"F32"});
        let width=if expected_product{17}else{sources};
        for row in 0..plan.batch(){for query in 0..plan.slots_per_row(){
            let first=(row*plan.slots_per_row()+query)*width;
            close(&a.0[first..first+width],&e.0[first..first+width],mixed,&format!("values row={row}, query={query}, {case}"));
        }}
        for input in 0..2 {close(&a.1[input],&e.1[input],mixed,&format!("input {input} adjoint, {case}"));}
    }}}}
    // The real source graph shares one NONE vector across every row and document.
    // Check that grouped source adjoints reach it and learned query projections.
    let layer=LinearConfig::new(17,17).with_bias(false)
        .with_initializer(burn::nn::Initializer::Constant{value:0.125}).init(&device);
    for mixed in [false,true] {
        let run=|grouped:bool| {
            let (q,input)=operand([3,12,17],2,false,&device);
            let (source,tokens)=operand([3,83,17],3,false,&device);
            let none=Tensor::<1>::full([17],0.3,&device).require_grad();
            let values=Tensor::cat(vec![tokens,none.clone().reshape([1,1,17]).expand([3,1,17])],1);
            let query=layer.forward(input);
            let query=if mixed {query.cast(DType::BF16)}else{query};
            let values=if mixed {values.cast(DType::BF16)}else{values};
            let result=if grouped {products.scores(query,values)}else{query.matmul(values.swap_dims(1,2))}
                .mask_fill(outside(&plan,84,&device),0.0).cast(DType::F32);
            let values=download(result.clone());let grads=result.sum().backward();
            (values,[download(q.grad(&grads).unwrap()),download(source.grad(&grads).unwrap()),download(none.grad(&grads).unwrap()),download(layer.weight.val().grad(&grads).unwrap())])
        };
        let actual=run(true);let expected=run(false);close(&actual.0,&expected.0,mixed,"projection values");
        for input in 0..4 {close(&actual.1[input],&expected.1[input],mixed,"projection/NONE adjoint");}
        assert!(actual.1[2].iter().any(|x|x.abs()>0.1),"shared NONE adjoint must participate");
        assert!(actual.1[3].iter().any(|x|x.abs()>0.1),"query projection must participate");
    }
    device.sync().unwrap();
}
fn context(plan:&SlotPlan,device:&Device)->SourcePointerContext {
    let h=Tensor::from_data(TensorData::new((0..plan.batch()*plan.tokens()*7).map(|i|0.1+(i as f32*0.013).sin()*0.02).collect::<Vec<_>>(),[plan.batch(),plan.tokens(),7]),device);
    let mut texts=Vec::new();let mut offsets=Vec::new();let mut locations=Vec::new();
    for row in 0..plan.batch(){for doc in 0..plan.documents_in_row(row){let (first,last)=plan.document_range(row,doc);let n=last-first+1;
        texts.push("a".repeat(n));offsets.push((0..n).map(|i|(i,i+1)).collect::<Vec<_>>());locations.push((row,doc,first));}}
    let documents:Vec<_>=locations.iter().enumerate().map(|(i,&(row,document,first_token))|SourcePointerDocument{row,document,first_token,text:&texts[i],token_offsets:&offsets[i]}).collect();
    SourcePointerContext::new(plan,h,&documents,Tensor::full([7],0.3,device)).unwrap()
}
#[test]
#[ignore="CUDA; requires DRE_TEST_GPU=1"]
fn document_pointer_context_views_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let base=gpu_device();let device=base.autodiff();let plan=plan();let original=context(&plan,&device);
    let changed=SlotPlan::queries(&DocumentLayout::packed(vec![vec![1,3,65],vec![5],vec![]],83),&[vec![2,4,0],vec![1],vec![]]).unwrap().with_slot_padding(12);
    let contexts=[original.clone(),original.for_plan(&changed).unwrap()];
    for context in contexts {
        let [b,q,_]=context.outside.dims();
        let run=|grouped:bool| {let (leaf,query)=operand([b,q,7],4,true,&device);let result=if grouped {context.products.scores(query,context.values.clone())}else{query.matmul(context.values.clone().swap_dims(1,2))}.mask_fill(context.outside.clone(),0.0);let value=download(result.clone());let grads=result.sum().backward();(value,download(leaf.grad(&grads).unwrap()))};
        let a=run(true);let e=run(false);close(&a.0,&e.0,false,"context values");close(&a.1,&e.1,false,"context query adjoint");
        let again=run(true);close(&again.0,&a.0,false,"context repeat after backward");close(&again.1,&a.1,false,"context repeat adjoint");
    }
    device.sync().unwrap();
}

#[test]
fn shared_source_pack_preserves_scores_expectations_and_gradients_cube_cpu() {
    let base=Device::cpu();
    let device=base.clone().autodiff();
    let layout=DocumentLayout::packed(vec![vec![2,1],vec![2]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![1]]).unwrap().with_slot_padding(2);
    let products=metadata(&plan,&base);
    let (b,q,h)=(plan.batch(),plan.slots_per_row(),4);
    for positions in [plan.tokens(),plan.tokens()+1] {
        let run=|grouped| {
            let (query_leaf,query)=operand([b,q,h],0,true,&device);
            let (source_leaf,source)=operand([b,positions,h],1,true,&device);
            let (weight_leaf,weight)=operand([b,q,positions],2,false,&device);
            let mask=outside(&plan,positions,&device);
            let weight=weight.mask_fill(mask.clone(),0.0);
            let (scores,expected)=if grouped {
                let prepared=products.prepare(source);
                (prepared.scores(query),prepared.expected(weight))
            } else {
                (query.matmul(source.clone().swap_dims(1,2)),weight.matmul(source))
            };
            let scores=scores.mask_fill(mask,0.0);
            let loss=scores.clone().square().sum()+expected.clone().square().sum()*0.7;
            let grads=loss.backward();
            [download(scores),download(expected),download(query_leaf.grad(&grads).unwrap()),
                download(source_leaf.grad(&grads).unwrap()),download(weight_leaf.grad(&grads).unwrap())]
        };
        let actual=run(true);
        let reference=run(false);
        for (index,(a,e)) in actual.iter().zip(&reference).enumerate() {
            close(a,e,false,&format!("source positions {positions}, output or adjoint {index}"));
        }
    }
}
