// Independent FP64 branch oracle: slot zero has relation-only evidence, while
// slot one has endpoint evidence from positive draws. This deliberately does not
// multiply the same evidence into EMPTY or into every slot/field.
const BRANCH_WEIGHTS: [[[f64; 3]; 5]; 2] = [
    [[0.3, 1.0, 0.6], [1.0; 3], [1.0; 3], [1.0; 3], [1.0; 3]],
    [[1.0; 3], [1.0, 0.04, 0.4], [0.25, 0.05, 1.0], [0.2, 0.08, 0.9], [0.8, 0.02, 0.3]],
];
const BRANCH_SPAN_WEIGHTS: [[f64; 2]; 2] = [[0.6, 0.4], [0.7, 0.2]];
fn branch_weights(weights: &[[[f64; 3]; 5]; 2], device: &Device) -> [Option<Tensor<3>>; 5] {
    std::array::from_fn(|field| Some(tensor(&weights.iter().flat_map(|slot| slot[field].map(f64::ln)).collect::<Vec<_>>(),
        [1, 2, 3], device)))
}
fn branch_components(oracle: &RootOracle, events: &[Vec<([usize; 5], [bool; 5])>; 2],
    weights: &[[[f64; 3]; 5]; 2], branches: [Option<bool>; 2], supplied: bool) -> Vec<f64> {
    oracle.prior.iter().enumerate().map(|(z, prior)| prior * (0..2).map(|q| {
        oracle.local[q][z].entries.iter().filter(|(x, _)| {
            branches[q].is_none_or(|positive| positive == (x[0] != 0)) &&
            (events[q].is_empty() || events[q].iter().any(|(value, known)| (0..5).all(|f| !known[f] || value[f] == x[f])))
        }).map(|(x, p)| {
            let endpoints = if x[0] == 0 { 1.0 } else { (1..5).map(|f| weights[q][f][x[f]]).product::<f64>() };
            let spans = if !supplied || x[0] == 0 { 1.0 } else {
                (0..2).map(|role| (0..2).filter(|&span| x[1 + role * 2] == span && x[2 + role * 2] == span)
                    .map(|span| BRANCH_SPAN_WEIGHTS[role][span]).sum::<f64>()).product::<f64>()
            };
            p * weights[q][0][x[0]] * endpoints * spans
        }).sum::<f64>()
    }).product::<f64>()).collect()
}
fn branch_mass(oracle: &RootOracle, events: &[Vec<([usize; 5], [bool; 5])>; 2],
    weights: &[[[f64; 3]; 5]; 2], branches: [Option<bool>; 2], supplied: bool) -> f64 {
    branch_components(oracle, events, weights, branches, supplied).iter().sum()
}
fn branch_gold(device: &Device) -> JointGoldEvents {
    JointGoldEvents::from_host(vec![0, 1, 1], vec![1,0,0,0,0, 1,0,0,1,1, 2,1,1,0,0], vec![0,1,1],
        vec![true,false,false,false,false, true,true,true,true,true], 2, device)
}
fn positive_evidence_oracle_case(device: &Device) {
    let theta = parameters(); let model = make_model(&theta, device);
    let (call, _, _) = two_slots(&model, device);
    let base = call.with_document_root(tensor(&PI,[1,1,3],device),tensor(&DELTA,[1,2,3,2],device));
    let oracle = RootOracle::new(&theta,&DELTA,&PI);
    let empty = CircuitEvidence::empty(1,2,device);
    let weights = branch_weights(&BRANCH_WEIGHTS,device);
    let root = base.weighted(&weights,0);
    let relation_only = base.weighted(&[weights[0].clone(),None,None,None,None],0);
    let mut nr_values=vec![0;10];nr_values[5]=0;
    let mut nr_known=vec![false;10];nr_known[5]=true;
    let nr_evidence=CircuitEvidence::from_host(nr_values,nr_known,1,2,device);
    close(host(&root.prepared(&nr_evidence).log_evidence())[0],host(&relation_only.prepared(&nr_evidence).log_evidence())[0],5e-6);
    let gold = branch_gold(device);
    let events = [vec![([1,0,0,0,0],[true,false,false,false,false])],
        vec![([1,0,0,1,1],[true;5]),([2,1,1,0,0],[true;5])]];
    for supplied in [false,true] {
        let root = if supplied { root.with_supplied_spans(Some(SuppliedSpans {
            spans:vec![vec![supplied_inventory()]],no_relation:0,
            role_log_factors:std::array::from_fn(|role|tensor(&[BRANCH_SPAN_WEIGHTS[role].map(f64::ln),BRANCH_SPAN_WEIGHTS[role].map(f64::ln)].concat(),[1,2,2],device)),
        })) } else { root.clone() };
        let prepared=root.prepared(&empty);
        let denominator=branch_mass(&oracle,&[vec![],vec![]],&BRANCH_WEIGHTS,[None,None],supplied);
        close(host(&prepared.log_evidence())[0].exp(),denominator,1e-5);
        let posterior=host(&prepared.root_log_posterior());
        for (actual,expected) in posterior.into_iter().zip(branch_components(&oracle,&[vec![],vec![]],&BRANCH_WEIGHTS,[None,None],supplied)) {
            close(actual.exp(),expected/denominator,1e-5);
        }
        close(host(&root.joint_event_nll(&gold,&empty))[0],(denominator/branch_mass(&oracle,&events,&BRANCH_WEIGHTS,[None,None],supplied)).ln(),2e-5);
        let factors=tensor(&[0.0,0.25f64.ln(),0.25f64.ln()],[3],device);
        close(host(&root.joint_event_nll_with_log_factors(&gold,&empty,&factors))[0],
            host(&root.joint_event_nll(&gold,&empty))[0]-0.25f64.ln(),2e-5);
        let fields=prepared.conditional_log_marginals(false);
        let (positive,empty_tokens)=prepared.conditional_branch_token_log_marginals();
        for (field,actual) in std::iter::once(fields.0).chain(fields.1).enumerate() {for q in 0..2 {for value in 0..3 {
            let mut e=[vec![],vec![]];let mut values=[0;5];values[field]=value;
            let mut known=[false;5];known[field]=true;e[q].push((values,known));
            close(host(&actual)[q*3+value].exp(),branch_mass(&oracle,&e,&BRANCH_WEIGHTS,[None,None],supplied)/denominator,2e-5);
            if field>0 {
                for (branch,readout) in [(true,&positive[field-1]),(false,&empty_tokens[field-1])] {
                    let mut branches=[None,None];branches[q]=Some(branch);
                    close(host(readout)[q*3+value].exp(),branch_mass(&oracle,&e,&BRANCH_WEIGHTS,branches,supplied)/denominator,2e-5);
                }
                close(host(&actual)[q*3+value].exp(),host(&positive[field-1])[q*3+value].exp()+host(&empty_tokens[field-1])[q*3+value].exp(),2e-6);
            }
        }}}
        if supplied {
            let role_spans=prepared.supplied_positive_span_log_marginals().unwrap();
            for role in 0..2 {for q in 0..2 {for span in 0..2 {
                let mut e=[vec![],vec![]];let mut values=[0;5];values[1+role*2]=span;values[2+role*2]=span;
                let mut known=[false;5];known[1+role*2]=true;known[2+role*2]=true;e[q].push((values,known));
                let mut branches=[None,None];branches[q]=Some(true);
                close(host(&role_spans[role])[q*2+span].exp(),branch_mass(&oracle,&e,&BRANCH_WEIGHTS,branches,true)/denominator,2e-5);
            }}}
        } else { assert!(prepared.supplied_positive_span_log_marginals().is_none()); }
        let candidate=JointGoldEvents::from_host(vec![1],vec![1,0,0,1,1],vec![0],vec![true;5],1,device);
        let candidate_event=[vec![],vec![([1,0,0,1,1],[true;5])]];
        close((-host(&prepared.event_nll(&candidate))[0]).exp(),branch_mass(&oracle,&candidate_event,&BRANCH_WEIGHTS,[None,None],supplied)/denominator,2e-5);
        let mut rng=0x4173ab29u64;let mut random=||{rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);((rng>>40) as f64+0.5)/(1u64<<24) as f64};
        let mut counts=[[0usize;3];3];let mut endpoint=[[0usize;3];2];
        for _ in 0..96 {
            let u=tensor(&(0..10).map(|_|random()).collect::<Vec<_>>(),[1,2,5],device);let du=tensor(&[random()],[1,1],device);
            let draw=prepared.sample_stratified(&du,&u,16);
            assert!(draw.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x|*x));
            let values=host_int(&draw.values);
            for m in 0..16 {let left=values[m*5] as usize;let right=values[(16+m)*5] as usize;
                counts[left][right]+=1;endpoint[usize::from(right!=0)][values[(16+m)*5+1] as usize]+=1;
            }
        }
        for r0 in 0..3 {for r1 in 0..3 {
            let e=[vec![([r0,0,0,0,0],[true,false,false,false,false])],vec![([r1,0,0,0,0],[true,false,false,false,false])]];
            close(counts[r0][r1] as f64/1536.0,branch_mass(&oracle,&e,&BRANCH_WEIGHTS,[None,None],supplied)/denominator,0.04);
        }}
        for branch in 0..2 {for token in 0..3 {
            let e=[vec![],vec![([0,token,0,0,0],[false,true,false,false,false])]];
            close(endpoint[branch][token] as f64/1536.0,branch_mass(&oracle,&e,&BRANCH_WEIGHTS,[None,Some(branch!=0)],supplied)/denominator,0.04);
        }}
    }
    // Gold outside the previous top-k retains finite mass and receives a gradient
    // through the attached endpoint likelihood; no hard admission list is used.
    let rare=JointGoldEvents::from_host(vec![1],vec![1,1,1,1,1],vec![0],vec![true;5],1,device);
    let nll=root.prepared(&empty).event_nll(&rare);
    assert!(host(&nll)[0].is_finite());let gradients=nll.sum().backward();
    for field in 1..5 {
        let gradient=host(&weights[field].as_ref().unwrap().grad(&gradients).unwrap());
        assert!(gradient[4].abs()>1e-5,"missing gold endpoint must train its pre-selection evidence");
    }
    let mut rescued=BRANCH_WEIGHTS;for field in 1..5 {rescued[1][field][1]=1.0;}
    let repaired=base.weighted(&branch_weights(&rescued,device),0);
    assert!(host(&repaired.prepared(&empty).event_nll(&rare))[0]<host(&root.prepared(&empty).event_nll(&rare))[0]);
}
#[test]
fn shared_root_positive_only_mixed_evidence_fp64_cpu(){positive_evidence_oracle_case(&Device::ndarray().autodiff());}
#[test]
#[ignore="CUDA GPU window required; DRE_TEST_GPU=1"]
fn shared_root_positive_only_mixed_evidence_fp64_gpu(){assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));positive_evidence_oracle_case(&dre_core::gpu_device().autodiff());}
#[test]
fn shared_root_event_probability_roundoff_window_is_counted_not_hidden_cpu(){
    let device=Device::ndarray().autodiff();
    let (values,count,_)=nll_roundoff_with_mask(tensor(&[-2e-6,-9e-6,-2e-5,0.0,0.3,f64::INFINITY],[6],&device));
    let actual=host(&values);assert_eq!(actual[0],0.0);assert_eq!(actual[1],0.0);
    assert!(actual[2].is_nan());assert_eq!(actual[3],0.0);close(actual[4],0.3,1e-7);assert_eq!(actual[5],f64::INFINITY);
    assert_eq!(host_int(&count),vec![2]);
}

#[test]
fn signed_strength_bounds_mixed_slots_fp64_cavity_and_sampler_cpu(){
    let device=Device::ndarray().autodiff();
    for strength in [-3.0f64,9.0]{
        let theta=parameters();let model=make_model(&theta,&device);
        let (call,_,_)=two_slots(&model,&device);
        let base=call.with_document_root(tensor(&PI,[1,1,3],&device),tensor(&DELTA,[1,2,3,2],&device));
        let oracle=RootOracle::new(&theta,&DELTA,&PI);
        let mut weights=[[[1.0;3];5];2];
        // Slot zero: EMPTY draw, relation evidence only. Slot one: endpoints only.
        for value in 1..3{weights[0][0][value]=(-strength).exp();}
        for field in 1..5{for value in 0..3{if value!=field%3{weights[1][field][value]=(-strength).exp();}}}
        assert!(weights.iter().flatten().flatten().all(|&w|w>0.0&&w.is_finite()));
        if strength<0.0{close(1.0/weights[0][0][1],(-3.0f64).exp(),1e-12);}
        let tensors=branch_weights(&weights,&device);let root=base.weighted(&tensors,0);
        let none=CircuitEvidence::empty(1,2,&device);let prepared=root.prepared(&none);
        let denominator=branch_mass(&oracle,&[vec![],vec![]],&weights,[None,None],false);
        close(host(&prepared.log_evidence())[0],denominator.ln(),3e-5);
        let fields=prepared.conditional_log_marginals(false);
        for (field,actual) in std::iter::once(fields.0).chain(fields.1).enumerate(){
            for owner in 0..2{for value in 0..3{
                let mut events=[vec![],vec![]];let mut values=[0;5];values[field]=value;
                let mut known=[false;5];known[field]=true;events[owner].push((values,known));
                close(host(&actual)[owner*3+value].exp(),branch_mass(&oracle,&events,&weights,[None,None],false)/denominator,3e-5);
            }}
        }
        let events=[vec![([1,0,0,0,0],[true,false,false,false,false])],
            vec![([1,0,0,1,1],[true;5]),([2,1,1,0,0],[true;5])]];
        let loss=root.joint_event_nll(&branch_gold(&device),&none);
        close(host(&loss)[0],(denominator/branch_mass(&oracle,&events,&weights,[None,None],false)).ln(),3e-5);
        let gradients=loss.sum().backward();
        for tensor in tensors.iter().flatten(){
            assert!(host(&tensor.grad(&gradients).unwrap()).iter().all(|x|x.is_finite()));
        }
        assert!(host(&model.relation_projection.weight.val().grad(&gradients).unwrap()).iter().all(|x|x.is_finite()));
        // Fix slot one's R=NO_RELATION. Its endpoint factors must disappear
        // from raw document mass, root posterior, slot-zero cavity and draws.
        let evidence=CircuitEvidence::from_host(vec![0;10],vec![false,false,false,false,false,true,false,false,false,false],1,2,&device);
        let relation_only=base.weighted(&[tensors[0].clone(),None,None,None,None],0);
        let a=root.prepared(&evidence);let b=relation_only.prepared(&evidence);
        for (x,y) in host(&a.log_evidence()).into_iter().zip(host(&b.log_evidence())){close(x,y,3e-6);}
        for (x,y) in host(&a.root_log_posterior()).into_iter().zip(host(&b.root_log_posterior())){close(x,y,3e-6);}
        let (ar,at)=a.conditional_log_marginals(false);let (br,bt)=b.conditional_log_marginals(false);
        for (x,y) in std::iter::once(ar).chain(at).zip(std::iter::once(br).chain(bt)){
            for (x,y) in host(&x).into_iter().zip(host(&y)){close(x,y,3e-6);}
        }
        let du=tensor(&[0.37],[1,1],&device);
        let u=tensor(&[0.17,0.29,0.41,0.53,0.67,0.23,0.31,0.47,0.59,0.71],[1,2,5],&device);
        let x=a.sample_stratified(&du,&u,512);let y=b.sample_stratified(&du,&u,512);
        assert_eq!(host_int(&x.values),host_int(&y.values));
        assert_eq!(x.valid.to_data().try_to_vec_as::<bool>().unwrap(),y.valid.to_data().try_to_vec_as::<bool>().unwrap());
        let empty_event=JointGoldEvents::from_host(vec![1],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
        let raw_a=host(&prepared.log_evidence())[0]-host(&prepared.event_nll(&empty_event))[0];
        let b=relation_only.prepared(&none);
        let raw_b=host(&b.log_evidence())[0]-host(&b.event_nll(&empty_event))[0];
        close(raw_a,raw_b,3e-6);
    }
}

fn binary_leaf_call(neural: [[f64; 2]; 5], learned: [f64; 5], device: &Device)
    -> (JointCircuit, CircuitCall, Inputs, Tensor<2>) {
    let mut model=JointCircuitConfig::new(2).with_states(1).init(device);
    // Identity semantic vectors realize the original two independent leaf
    // scores through a shared projection, including huge common offsets.
    let relations=tensor(&[1.0,0.0,0.0,1.0],[2,2],device);
    model.relation_projection.weight=Param::from_tensor(tensor(&[learned[0];2],[2,1],device));
    for (field,endpoint) in model.endpoints.iter_mut().enumerate() {
        endpoint.weight=Param::from_tensor(tensor(&[learned[field+1];2],[2,1],device));
    }
    let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]],2),&[vec![1]]).unwrap();
    let context=SourcePointerContext::new(&plan,tensor(&[1.0,0.0,0.0,1.0],[1,2,2],device),
        &[SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],
        tensor(&[0.0;2],[2],device)).unwrap();
    let inputs=Inputs {
        definitions:relations.clone(),
        hidden:tensor(&[0.0;2],[1,1,2],device),
        relation:tensor(&neural[0],[1,1,2],device),
        tokens:std::array::from_fn(|field|tensor(&[neural[field+1][0],neural[field+1][1],f64::NEG_INFINITY],[1,1,3],device)),
    };
    let call=model.call(inputs.hidden.clone(),inputs.relation.clone(),&inputs.tokens,
        &model.endpoint_tables(&context),&relations,&full_relation_domain(&context,2),&Tensor::ones([1,1],device),&CircuitEvidence::empty(1,1,device));
    (model,call,inputs,relations)
}

fn binary_document(call: &CircuitCall, device: &Device) -> SharedRootCircuit {
    call.with_document_root(Tensor::zeros([1,1,1],device),Tensor::zeros([1,1,1,1],device))
}

#[test]
fn shared_root_large_neural_offset_soft_evidence_probability_nll_gradients_cpu() {
    let device=Device::ndarray().autodiff();
    let first=1.0/(1.0+(-3.0f64).exp());
    let second=1.0-first;
    for field in 0..5 {for offset in [0.0,1.0e8] {for repeated in [false,true] {
        let mut neural=[[0.0;2];5];neural[field]=[offset;2];
        let (model,call,inputs,relations)=binary_leaf_call(neural,[0.0;5],&device);
        let weights=tensor(if field==0 {&[0.0,-3.0]} else {&[0.0,-3.0,0.0]},
            [1,1,if field==0 {2}else{3}],&device);
        let factors=std::array::from_fn(|index|(index==field).then(||weights.clone()));
        let root=if repeated {
            let half=std::array::from_fn(|index|factors[index].as_ref().map(|value|value.clone()*0.5));
            binary_document(&call,&device).weighted(&half,0).weighted(&half,0)
        }else{binary_document(&call,&device).weighted(&factors,0)};
        let conditioning=if field==0 {CircuitEvidence::empty(1,1,&device)}
            else{evidence([1,0,0,0,0],[true,false,false,false,false],&device)};
        let prepared=root.prepared(&conditioning);
        let (relation,tokens)=prepared.conditional_log_marginals(false);
        let actual=if field==0 {host(&relation)}else{host(&tokens[field-1])};
        close(actual[0].exp(),first,2e-6);close(actual[1].exp(),second,2e-6);
        if field>0 {assert_eq!(actual[2],f64::NEG_INFINITY);}
        let mass=(1.0+(-3.0f64).exp())/if field==0 {2.0}else{4.0};
        close(host(&prepared.log_evidence())[0],mass.ln(),2e-6);
        let mut values=[0i64;5];values[field]=1;
        let known=(0..5).map(|index|index==field).collect();
        let gold=JointGoldEvents::from_host(vec![0],values.to_vec(),vec![0],known,1,&device);
        let loss=prepared.event_nll(&gold);
        close(host(&loss)[0],-second.ln(),2e-6);
        close(host(&prepared.joint_event_nll(&gold))[0],-second.ln(),2e-6);
        // The local prepared-event path selects value evidence independently
        // from neural terms, just like the document event path.
        close(host(&root.call.joint_event_nll(&gold,&conditioning))[0],-second.ln(),2e-6);
        if field>0 {
            values[0]=1;
            let complete=JointGoldEvents::from_host(vec![0],values.to_vec(),vec![0],vec![true;5],1,&device);
            close(host(&prepared.event_nll(&complete))[0],-second.ln()+3.0*2.0f64.ln(),2e-6);
        }
        let gradients=loss.sum().backward();
        let neural=if field==0 {&inputs.relation}else{&inputs.tokens[field-1]};
        for input in [&weights,neural] {
            let actual=host(&input.grad(&gradients).unwrap());
            close(actual[0],first,3e-6);close(actual[1],-first,3e-6);
            if field>0 {close(actual[2],0.0,3e-6);}
        }
        let table=if field==0 {model.relation_projection.weight.val()}else{model.endpoints[field-1].weight.val()};
        let actual=host(&table.grad(&gradients).unwrap());
        close(actual[0],first,3e-6);close(actual[1],-first,3e-6);
        if field==0 {
            // The zero projection makes semantic-vector adjoints exactly zero;
            // its two weight adjoints still match the original leaf oracle.
            for actual in host(&relations.grad(&gradients).unwrap()) {close(actual,0.0,3e-6);}
        }
    }}}
}

#[test]
fn shared_root_large_table_offset_fixed_uniform_relation_endpoints_cpu() {
    let device=Device::ndarray().autodiff();
    let neural=[[4.0f64.ln(),0.0];5];
    for supplied in [false,true] {for relation in [None,Some(0),Some(1)] {
        // A neutral endpoint likelihood selects the separate EMPTY/positive
        // sampler even though it does not change the distribution.
        let mut draws=Vec::new();
        for offset in [0.0,1.0e8] {
            let (_,call,_,_)=binary_leaf_call(neural,[offset;5],&device);
            let factors=[None,Some(Tensor::zeros([1,1,3],&device)),None,None,None];
            let mut root=binary_document(&call,&device).weighted(&factors,0);
            if supplied {
                root=root.with_supplied_spans(Some(SuppliedSpans {
                    spans:vec![vec![supplied_inventory()]],no_relation:0,
                    role_log_factors:std::array::from_fn(|_|Tensor::zeros([1,1,2],&device)),
                }));
            }
            let conditioning=match relation {
                Some(value)=>evidence([value,0,0,0,0],[true,false,false,false,false],&device),
                None=>CircuitEvidence::empty(1,1,&device),
            };
            let draw=root.prepared(&conditioning).sample_stratified(&tensor(&[0.37],[1,1],&device),
                &tensor(&[0.7;5],[1,1,5],&device),1);
            assert_eq!(draw.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true]);
            let values=host_int(&draw.values);
            assert_eq!(values,vec![relation.unwrap_or(0) as i64,0,0,0,0]);
            draws.push(values);
        }
        assert_eq!(draws[0],draws[1]);
    }}
}

#[test]
fn shared_root_supplied_span_large_factor_offset_fixed_uniform_cpu() {
    let device=Device::ndarray().autodiff();
    let neural=[[0.0;2],[4.0f64.ln(),0.0],[0.0;2],[4.0f64.ln(),0.0],[0.0;2]];
    let mut draws=Vec::new();
    for offset in [0.0,1.0e8] {
        let (_,call,_,_)=binary_leaf_call(neural,[0.0;5],&device);
        let root=binary_document(&call,&device).with_supplied_spans(Some(SuppliedSpans {
            spans:vec![vec![supplied_inventory()]],no_relation:0,
            role_log_factors:std::array::from_fn(|_|tensor(&[offset;2],[1,1,2],&device)),
        }));
        let conditioning=evidence([1,0,0,0,0],[true,false,false,false,false],&device);
        let draw=root.prepared(&conditioning).sample_stratified(&tensor(&[0.37],[1,1],&device),
            &tensor(&[0.7;5],[1,1,5],&device),1);
        assert_eq!(draw.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true]);
        let indices=host_int(&draw.supplied_span_indices.unwrap());
        assert_eq!(indices,vec![0,0]);
        let values=host_int(&draw.values);assert_eq!(values,vec![1,0,0,0,0]);
        draws.push((values,indices));
    }
    assert_eq!(draws[0],draws[1]);
}

#[test]
fn shared_root_supplied_span_backward_offset_fixed_uniform_relation_cpu() {
    let device=Device::ndarray().autodiff();
    // Two diagonal spans have mass 1/2 per role. The positive branch has
    // mass exp(-offset)/4 and EMPTY has mass exp(-offset): odds stay 4:1.
    for uniform in [0.7,0.9] {
        let mut draws=Vec::new();
        for offset in [0.0,1.0e8] {
            let mut neural=[[0.0;2];5];neural[0]=[-offset,0.0];
            let (_,call,_,_)=binary_leaf_call(neural,[0.0;5],&device);
            let root=binary_document(&call,&device).with_supplied_spans(Some(SuppliedSpans {
                spans:vec![vec![supplied_inventory()]],no_relation:0,
                role_log_factors:[tensor(&[-offset;2],[1,1,2],&device),Tensor::zeros([1,1,2],&device)],
            }));
            let prepared=root.prepared(&CircuitEvidence::empty(1,1,&device));
            let draw=prepared.sample_stratified(&tensor(&[0.37],[1,1],&device),
                &tensor(&[uniform,0.3,0.4,0.3,0.4],[1,1,5],&device),1);
            assert_eq!(draw.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true]);
            let values=host_int(&draw.values);
            assert_eq!(values[0],if uniform<0.8 {0}else{1});
            draws.push((values,host_int(&draw.supplied_span_indices.unwrap())));
        }
        assert_eq!(draws[0],draws[1]);
    }
}

#[test]
fn canonical_active_none_event_and_conditioning_exclude_empty_cpu() {
    let device=Device::cpu().autodiff();let model=make_model(&parameters(),&device);
    let (call,_,_)=two_slots(&model,&device);
    let root=call.with_document_root(tensor(&PI,[1,1,3],&device),tensor(&DELTA,[1,2,3,2],&device))
        .weighted(&[None,None,None,None,None],0);
    let prepared=root.prepared(&CircuitEvidence::empty(1,2,&device));
    let active=JointGoldEvents::from_host(vec![0],vec![0,2,0,0,0],vec![0],
        vec![false,true,false,false,false],1,&device);
    let explicit=JointGoldEvents::from_host(vec![0,0],vec![1,2,0,0,0,2,2,0,0,0],vec![0,0],
        vec![true,true,false,false,false],1,&device);
    close(host(&prepared.joint_event_nll(&active))[0],host(&prepared.joint_event_nll(&explicit))[0],2e-5);
    let (draws,_)=prepared.sample_event(&active,&Tensor::zeros([1],&device),&Tensor::full([1,1],0.4,&device),
        &Tensor::full([1,2,5],0.2,&device),&Tensor::full([2],0.5,&device));
    let values=host_int(&draws.values);assert_ne!(values[0],0);assert_eq!(values[1],2);
    assert!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&valid|valid));
    let mut known=vec![false;10];known[1]=true;let mut values=vec![0;10];values[1]=2;
    let conditional=root.prepared(&CircuitEvidence::from_host(values,known,1,2,&device));
    let empty=JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],
        vec![true,false,false,false,false],1,&device);
    assert_eq!(host(&conditional.joint_event_nll(&empty))[0],f64::INFINITY);
    let positive=JointGoldEvents::from_host(vec![0,0],vec![1,0,0,0,0,2,0,0,0,0],vec![0,0],
        vec![true,false,false,false,false],1,&device);
    close(host(&conditional.joint_event_nll(&positive))[0],0.0,2e-5);
}
