use super::*;
use crate::plan::SlotPlan;
use crate::pointer::{PointerLogits,PointerTargets,SourcePointerDocument};
use crate::state::{DenoiseSchedule,StepOutput};
use burn::module::Param;
use dre_core::DocumentLayout;

fn close(left:Vec<f32>,right:Vec<f32>) {
    assert_eq!(left.len(),right.len());
    for (a,b) in left.into_iter().zip(right) {
        if a.is_finite()&&b.is_finite() {assert!((a-b).abs()<2e-5+2e-4*b.abs(),"{a} != {b}");}
        else {assert_eq!(a,b);}
    }
}
fn padded_case(head:&PointerHead,device:&Device,dirty:bool)->(SlotPlan,SourcePointerContext,Tensor<3>,Tensor<3>) {
    let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],8),&[vec![1,1],vec![1],vec![]]).unwrap().with_slot_padding(4);
    let mut values=Vec::with_capacity(96);
    for row in 0..3 {for token in 0..8 {for channel in 0..4 {
        let valid=token<match row {0=>5,1=>2,_=>0};
        values.push(if valid {((row*32+token*4+channel) as f32-37.5)/51.0}
            else if dirty {if channel%2==0 {f32::NAN}else{f32::INFINITY}} else {0.0});
    }}}
    let source=float(values,[3,8,4],device).require_grad();
    let documents=[
        SourcePointerDocument{row:0,document:0,first_token:0,text:"AéZ",token_offsets:&[(0,1),(1,3),(3,4)]},
        SourcePointerDocument{row:0,document:1,first_token:3,text:"xy",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument{row:1,document:0,first_token:0,text:"β!",token_offsets:&[(0,2),(2,3)]},
    ];
    let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.none.val()).unwrap();
    let mut queries=Vec::with_capacity(48);
    for row in 0..3 {for query in 0..4 {for channel in 0..4 {
        let valid=query<match row {0=>2,1=>1,_=>0};
        queries.push(if valid {((row*16+query*4+channel) as f32-19.0)/31.0}
            else if dirty {if channel%2==0 {f32::NAN}else{f32::NEG_INFINITY}} else {0.0});
    }}}
    (plan,context,source,float(queries,[3,4,4],device).require_grad())
}
fn step(context:&SourcePointerContext,hidden:Tensor<3>,pointers:PointerLogits)->PointerStepOutput {
    let [b,m,h]=hidden.dims();let device=hidden.device();assert_eq!(h,4);
    PointerStepOutput{hidden,pointers,annotations:StepOutput{relation:Tensor::zeros([b,m,3],&device),
        evidence_start:Tensor::zeros([b,m,context.none],&device),evidence_end:Tensor::zeros([b,m,context.none],&device)}}
}

#[test]
fn exp004_pointer_dirty_padding_preserves_real_outputs_and_gradients_cpu() {
    let device=Device::ndarray().autodiff();let head=PointerHead::new(4,&device);
    let (_,clean,clean_source,clean_hidden)=padded_case(&head,&device,false);
    let (plan,dirty,dirty_source,dirty_hidden)=padded_case(&head,&device,true);
    assert!(host_float(&dirty.h_final).iter().all(|value|value.is_finite()));
    close(host_float(&clean.h_final),host_float(&dirty.h_final));
    close(host_float(&clean.query_missing.clone().float()),host_float(&dirty.for_plan(&plan).unwrap().query_missing.float()));
    assert_eq!(host_float(&dirty.slot_view(1,0..4).query_missing.float()),vec![0.0,1.0,1.0,1.0]);
    let compact=dirty.compact(1,&int(vec![4,6],[2],&device),&[4,6]);
    assert_eq!(host_float(&compact.query_missing.clone().float()),vec![0.0,1.0]);
    close(host_float(&dirty.query_missing.clone().float()),host_float(&dirty.without_autodiff().with_autodiff().query_missing.float()));
    let evaluate=|context:&SourcePointerContext,hidden:&Tensor<3>| {
        let output=head.logits(hidden.clone(),context,0..4);
        let mut loss=Tensor::zeros([1],&device);
        for field in 0..4 {
            let tokens=output.token[field].clone().mask_fill(context.outside.clone(),0.0);
            assert!(host_float(&tokens).iter().all(|value|value.is_finite()));
            loss=loss+tokens.sum()+output.byte[field].clone().slice([0..3,0..4,0..1]).sum();
            assert_eq!(host_float(&output.byte_queries[field].clone().mask_fill(context.query_missing.clone().bool_not(),0.0)),vec![0.0;48]);
        }
        (output,loss)
    };
    let (a,loss)=evaluate(&clean,&clean_hidden);let (b,dirty_loss)=evaluate(&dirty,&dirty_hidden);
    close(host_float(&loss),host_float(&dirty_loss));
    for field in 0..4 {close(host_float(&a.token[field]),host_float(&b.token[field]));close(host_float(&a.byte[field]),host_float(&b.byte[field]));}
    let gradients=loss.backward();let dirty_gradients=dirty_loss.backward();
    let source_gradient=host_float(&dirty_source.grad(&dirty_gradients).unwrap());
    let query_gradient=host_float(&dirty_hidden.grad(&dirty_gradients).unwrap());
    assert!(source_gradient.iter().chain(&query_gradient).all(|value|value.is_finite()));
    close(host_float(&clean_source.grad(&gradients).unwrap()),source_gradient.clone());
    close(host_float(&clean_hidden.grad(&gradients).unwrap()),query_gradient.clone());
    for (row,tokens,queries) in [(0,5,2),(1,2,1),(2,0,0)] {
        assert!(source_gradient[(row*8+tokens)*4..(row+1)*32].iter().all(|&value|value==0.0));
        assert!(query_gradient[(row*4+queries)*4..(row+1)*16].iter().all(|&value|value==0.0));
    }
    let actual=host_float(&head.object_start_query.weight.val().grad(&dirty_gradients).unwrap());
    assert!(actual.iter().all(|value|value.is_finite()));assert!(actual.iter().any(|value|value.abs()>1e-8));
    close(host_float(&head.object_start_query.weight.val().grad(&gradients).unwrap()),actual);
    close(host_float(&head.none.val().grad(&gradients).unwrap()),host_float(&head.none.val().grad(&dirty_gradients).unwrap()));
}

#[test]
fn exp004_pointer_inactive_visibility_and_observed_operands_are_selected_cpu() {
    let device=Device::ndarray().autodiff();let head=PointerHead::new(4,&device);
    for rho in [0.0,1.0] {
        let (_,mut context,_,_)=padded_case(&head,&device,true);
        let values=if rho==0.0 {Tensor::full(context.values.dims(),f32::NAN,&device)} else {context.values.clone()};
        context.values=values.inner().autodiff().require_grad();
        let mut state=PointerState::masked(&context);
        state.visibility=Tensor::full([3,4,4],rho,&device).mask_fill(context.query_missing.clone(),f32::NAN);
        state.observed=state.observed.mask_fill(context.query_missing.clone(),f32::NAN);
        state.observed_offsets=Tensor::full([3,4,4],i32::MAX as i64,&device);
        for field in 0..4 {
            let token=if rho==0.0 {Tensor::full([3,4,9],f32::NAN,&device)} else {
                state.token[field].clone().mask_fill(context.outside.clone(),f32::NAN).mask_fill(context.query_missing.clone(),f32::NAN)
            };
            state.token[field]=token.inner().autodiff().require_grad();
        }
        let mut scorer=head.clone();
        if rho==1.0 {scorer.masks=Param::from_tensor(Tensor::full([4,4],f32::NAN,&device).require_grad());}
        let (subject,object)=scorer.fields(&state,&context);
        assert!(host_float(&subject).iter().chain(&host_float(&object)).all(|value|value.is_finite()));
        assert_eq!(host_float(&subject.clone().mask_fill(context.query_missing.clone().bool_not(),0.0)),vec![0.0;48]);
        let gradients=(subject.sum()+object.sum()).backward();
        let value_gradient=host_float(&context.values.grad(&gradients).unwrap());
        assert!(value_gradient.iter().all(|value|value.is_finite()));
        for field in 0..4 {
            let gradient=host_float(&state.token[field].grad(&gradients).unwrap());
            assert!(gradient.iter().all(|value|value.is_finite()));
            if rho==0.0 {assert!(gradient.iter().all(|&value|value==0.0));}
        }
        let masks=host_float(&scorer.masks.val().grad(&gradients).unwrap());
        assert!(masks.iter().all(|value|value.is_finite()));
        if rho==1.0 {assert!(masks.iter().all(|&value|value==0.0));}
        else {assert!(value_gradient.iter().all(|&value|value==0.0));assert!(masks.iter().any(|value|value.abs()>1e-8));}
    }
    let (_,mut context,_,_)=padded_case(&head,&device,false);
    context.prior=context.prior.mask_fill(context.query_missing.clone().bool_not(),f32::NAN);
    let mut observed=vec![[None;4];12];
    for (flat,token,end) in [(0,0,1),(1,3,1),(4,0,2)] {
        observed[flat]=[Some(PointerEndpoint{token,byte_offset:0}),Some(PointerEndpoint{token,byte_offset:end}),
            Some(PointerEndpoint{token,byte_offset:0}),Some(PointerEndpoint{token,byte_offset:end})];
    }
    let state=PointerState::initial(&context,&observed).unwrap();
    let raw: [Tensor<3>;4]=std::array::from_fn(|_|Tensor::zeros([3,4,9],&device)
        .mask_fill(context.query_missing.clone().bool_not(),f32::NAN).inner().autodiff().require_grad());
    let output=PointerLogits{token:raw.clone(),byte:std::array::from_fn(|_|Tensor::zeros([3,4,3],&device)),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([3,4,4],&device))};
    let updated=state.update(&output,&DenoiseSchedule{steps:8,eta:0.5,temperature:1.0,slot_chunk:4});
    let anchor=Tensor::<1>::ones([1],&device).require_grad();let mut loss=anchor.clone();
    for field in 0..4 {
        let selected=updated.token[field].clone().mask_fill(context.query_missing.clone(),0.0);
        assert!(host_float(&selected).iter().all(|value|value.is_finite()));
        close(host_float(&selected),host_float(&state.token[field].clone().mask_fill(context.query_missing.clone(),0.0)));
        loss=loss+selected.sum();
    }
    let gradients=loss.backward();assert_eq!(host_float(&anchor.grad(&gradients).unwrap()),vec![1.0]);
    for field in raw {assert!(host_float(&field.grad(&gradients).unwrap()).iter().all(|&value|value==0.0));}
}

#[test]
fn exp004_pointer_zero_weight_dirty_logits_have_zero_gradients_cpu() {
    let device=Device::ndarray().autodiff();let head=PointerHead::new(4,&device);
    let evaluate=|dirty:bool| {
        let (_,mut context,_,_)=padded_case(&head,&device,false);
        if dirty {
            let mut unused=vec![true;27];unused[0]=false;
            context.values=context.values.clone().mask_fill(boolean(unused,[3,9,1],&device),f32::NAN);
        }
        context.values=context.values.clone().inner().autodiff().require_grad();
        let mut observations=vec![[None;4];12];observations[1]=[Some(PointerEndpoint{token:3,byte_offset:0});4];
        let state=PointerState::initial(&context,&observations).unwrap();
        let mut alternatives:Vec<[Vec<PointerEndpoint>;4]>=(0..12).map(|_|std::array::from_fn(|_|Vec::new())).collect();
        alternatives[0]=std::array::from_fn(|field|vec![PointerEndpoint{token:0,byte_offset:field%2}]);
        alternatives[1]=std::array::from_fn(|_|vec![PointerEndpoint{token:3,byte_offset:0}]);
        let mut weights=vec![[0.0;4];12];weights[0]=[1.0;4];weights[1]=[1.0;4];
        let mut targets=PointerTargets::new(&context,&alternatives,&weights,&device).unwrap();
        if dirty {targets.weights=targets.weights.mask_fill(context.query_missing.clone(),f32::NAN);}
        let ignored=boolean((0..12).map(|row|row!=0).collect(),[3,4,1],&device);
        let token: [Tensor<3>;4]=std::array::from_fn(|_|float((0..108).map(|i|(i%9) as f32/13.0).collect(),[3,4,9],&device)
            .mask_fill(context.outside.clone(),f32::NEG_INFINITY).mask_fill(ignored.clone(),if dirty {f32::NAN}else{0.0}).inner().autodiff().require_grad());
        let byte: [Tensor<3>;4]=std::array::from_fn(|_|float((0..48).map(|i|(i%4) as f32/11.0).collect(),[3,4,4],&device)
            .mask_fill(ignored.clone(),if dirty {f32::NAN}else{0.0}).inner().autodiff().require_grad());
        let output=PointerLogits{token:token.clone(),byte:std::array::from_fn(|_|Tensor::zeros([3,4,3],&device)),byte_queries:byte.clone()};
        let fields=head.loss_fields(&output,&state,&context,&targets);
        let mut loss=Tensor::zeros([1],&device);
        for field in fields {assert_eq!(host_float(&field.mass),vec![1.0]);loss=loss+field.mean();}
        assert!(host_float(&loss)[0].is_finite());
        (context,token,byte,loss)
    };
    let (a,at,ab,loss)=evaluate(false);let (b,bt,bb,other)=evaluate(true);
    close(host_float(&loss),host_float(&other));
    let gradients=loss.backward();let other_gradients=other.backward();
    close(host_float(&a.values.grad(&gradients).unwrap()),host_float(&b.values.grad(&other_gradients).unwrap()));
    for field in 0..4 {
        let token=host_float(&bt[field].grad(&other_gradients).unwrap());let bytes=host_float(&bb[field].grad(&other_gradients).unwrap());
        assert!(token.iter().chain(&bytes).all(|value|value.is_finite()));
        assert!(token[9..].iter().chain(&bytes[4..]).all(|&value|value==0.0));
        close(host_float(&at[field].grad(&gradients).unwrap()),token);
        close(host_float(&ab[field].grad(&gradients).unwrap()),bytes);
    }
}

fn prefix_case(head:&PointerHead,device:&Device,dirty:bool,scored:bool,used_nan:bool)
    ->(SourcePointerContext,PointerState,PointerStepOutput,Tensor<3>) {
    let lengths=if scored {vec![1,3]}else{vec![4]};
    let counts=if scored {vec![0,1]}else{vec![1]};
    let plan=SlotPlan::queries(&DocumentLayout::packed(vec![lengths],8),&[counts]).unwrap().with_slot_padding(4);
    let data=(0..32).map(|index| {
        let token=index/4;
        if used_nan&&token==2&&index%4==0 {f32::NAN}
        else if dirty&&(token>=4||if scored {token==0}else{token!=2}) {if token%2==0 {f32::NAN}else{f32::INFINITY}}
        else {(index+1) as f32}
    }).collect();
    let source=float(data,[1,8,4],device).require_grad();
    let documents=if scored {vec![
        SourcePointerDocument{row:0,document:0,first_token:0,text:"z",token_offsets:&[(0,1)]},
        SourcePointerDocument{row:0,document:1,first_token:1,text:"abc",token_offsets:&[(0,1),(1,2),(2,3)]},
    ]}else{vec![SourcePointerDocument{row:0,document:0,first_token:0,text:"abcd",token_offsets:&[(0,1),(1,2),(2,3),(3,4)]}]};
    let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.none.val()).unwrap();
    let mut state=if scored {PointerState::masked(&context)} else {
        PointerState::initial(&context,&[
            [Some(PointerEndpoint{token:2,byte_offset:0}),Some(PointerEndpoint{token:2,byte_offset:1}),Some(PointerEndpoint{token:8,byte_offset:0}),Some(PointerEndpoint{token:8,byte_offset:0})],
            [None;4],[None;4],[None;4],
        ]).unwrap()
    };
    if dirty {for field in 0..4 {state.token[field]=state.token[field].clone().mask_fill(context.query_missing.clone(),f32::NAN);}}
    let logits=float((0..36).map(|i|2.0-(i%9) as f32/3.0).collect(),[1,4,9],device).mask_fill(context.outside.clone(),f32::NEG_INFINITY);
    let pointers=PointerLogits{token:std::array::from_fn(|_|logits.clone()),byte:std::array::from_fn(|_|Tensor::zeros([1,4,2],device)),
        byte_queries:std::array::from_fn(|field|float(if field%2==0 {vec![0.0,32.0,0.0,0.0]}else{vec![32.0,0.0,0.0,0.0]},[1,1,4],device).expand([1,4,4]))};
    let hidden=Tensor::zeros([1,4,4],device).mask_fill(context.query_missing.clone(),if dirty {f32::NAN}else{0.0});
    let output=step(&context,hidden,pointers);
    (context,state,output,source)
}

#[test]
fn exp004_boundary_dirty_unused_source_prefixes_preserve_values_and_gradients_cpu() {
    let device=Device::ndarray().autodiff();let head=PointerHead::new(4,&device);let mut scorer=BoundaryPairScorer::new(4,&device);
    scorer.mlp.first_dropout.prob=0.0;scorer.mlp.second_dropout.prob=0.0;
    let (clean,cs,co,ch)=prefix_case(&head,&device,false,false,false);
    let (dirty,ds,do_,dh)=prefix_case(&head,&device,true,false,false);
    assert!(host_float(&dirty.h_final)[0].is_nan(),"unused real data is not globally replaced");
    let a=BoundaryCandidates::fixed(&clean,&cs,&co);let b=BoundaryCandidates::fixed(&dirty,&ds,&do_);
    for field in 0..4 {assert!(host_float(&b.token_probabilities[field]).iter().all(|value|value.is_finite()));}
    let a=a.fixed_output();let b=b.fixed_output();
    assert_eq!(host_float(&b.selected_span_features),vec![9.0,10.0,11.0,12.0,0.0,0.0,0.0,0.0]);
    close(host_float(&a.selected_span_features),host_float(&b.selected_span_features));
    let (as_,ao)=head.fields(&cs,&clean);let (bs,bo)=head.fields(&ds,&dirty);
    close(host_float(&as_),host_float(&bs));close(host_float(&ao),host_float(&bo));
    let gradients=(a.selected_span_features.sum()+as_.sum()+ao.sum()).backward();
    let other=(b.selected_span_features.sum()+bs.sum()+bo.sum()).backward();
    let actual=host_float(&dh.grad(&other).unwrap());close(host_float(&ch.grad(&gradients).unwrap()),actual.clone());
    for index in 0..32 {assert_eq!(actual[index],if index/4==2 {2.0}else{0.0});}
    let (used,us,uo,_)=prefix_case(&head,&device,true,false,true);
    assert!(host_float(&BoundaryCandidates::fixed(&used,&us,&uo).fixed_output().selected_span_features).iter().any(|value|!value.is_finite()),"a used NaN must remain visible");
    let (clean,cs,co,ch)=prefix_case(&head,&device,false,true,false);
    let (dirty,ds,do_,dh)=prefix_case(&head,&device,true,true,false);
    let a=scorer.candidates(&head,&clean,&cs,&co,&std::array::from_fn(|field|burn::tensor::activation::log_softmax(co.pointers.token[field].clone(),2)),None);
    let b=scorer.candidates(&head,&dirty,&ds,&do_,&std::array::from_fn(|field|burn::tensor::activation::log_softmax(do_.pointers.token[field].clone(),2)),None);
    assert!(host_float(&source_prefix(b.interior_source.clone())).iter().all(|value|value.is_finite()),"unused earlier document cannot contaminate strict interiors");
    close(host_float(&source_prefix(a.interior_source.clone())),host_float(&source_prefix(b.interior_source.clone())));
    let gold=vec![BoundaryGold::Spans(vec![(0,1)]);2];
    let at=BoundaryTargets::new(&a,&gold,&[1.0;2],&device).unwrap();let bt=BoundaryTargets::new(&b,&gold,&[1.0;2],&device).unwrap();
    let ap=scorer.forward(&a,&at.score_gradients);let bp=scorer.forward(&b,&bt.score_gradients);
    assert!(host_float(&bp.probabilities).iter().all(|value|value.is_finite()));
    close(host_float(&ap.selected_span_features),host_float(&bp.selected_span_features));
    let gradients=at.loss(&ap).backward();let other=bt.loss(&bp).backward();
    let actual=host_float(&dh.grad(&other).unwrap());assert!(actual.iter().all(|value|value.is_finite()));
    assert!(actual[..4].iter().all(|&value|value==0.0));assert!(actual[16..].iter().all(|&value|value==0.0));
    close(host_float(&ch.grad(&gradients).unwrap()),actual);
    close(host_float(&scorer.mlp.first.weight.val().grad(&gradients).unwrap()),host_float(&scorer.mlp.first.weight.val().grad(&other).unwrap()));
}
