// Included in shared_root_tests to reuse the independent grouped-event oracle.
// Compare full VJPs through supplied relation vectors and their shared projection.
fn raw_end_alias_snapshot(device:&Device,factored:bool)->(Vec<f64>,Vec<Option<Vec<f64>>>) {
    const RECORDS:usize=5;const ALIASES:usize=4;const PAIRS:usize=ALIASES*ALIASES;
    let model=make_model(&parameters(),device);
    let relation_vectors=relation_vectors(&model,3);
    let (call,context,inputs)=two_slots_with_relations(&model,device,&relation_vectors);
    let weights=root_weights(device);
    let pi=tensor(&PI,[1,1,3],device);let delta=tensor(&DELTA,[1,2,3,2],device);
    let root=call.with_document_root(pi.clone(),delta.clone()).weighted(&weights,0);
    let prepared=root.prepared(&CircuitEvidence::empty(1,2,device));
    let owners=[1i64,0,1,0,1];let relations=[1i64,2,0,99,1];let valid=[true,true,true,false,true];
    // A diagonal membership mask is deliberately non-Cartesian. The last two
    // alias slots are padding; no independent field factoring may admit crosses.
    let allowed:[Vec<Vec<usize>>;2]=[
        vec![vec![0,5],vec![0],vec![],vec![],vec![]],
        vec![vec![1],vec![0,5],vec![],vec![],vec![]],
    ];
    let masks:[Vec<bool>;2]=std::array::from_fn(|role|{
        let mut values=vec![false;RECORDS*PAIRS];
        for record in 0..RECORDS{for &pair in &allowed[role][record]{values[record*PAIRS+pair]=true;}}
        values
    });
    let factors:[Tensor<2>;2]=std::array::from_fn(|role|tensor(&(0..RECORDS*PAIRS)
        .map(|index|-0.15-((index*7+role*3)%13) as f64/9.0).collect::<Vec<_>>(),[RECORDS,PAIRS],device));
    let (logp,ratios)=if factored {
        let roles=std::array::from_fn(|role|TensorEventRole{
            tokens:int(vec![0i32,0,1,1,-1,-1,-1,-1].repeat(RECORDS),[RECORDS,ALIASES,2],device),
            log_factors:factors[role].clone().mask_fill(boolean(masks[role].iter().map(|&v|!v).collect(),[RECORDS,PAIRS],device),f32::NEG_INFINITY),
            supported:boolean(masks[role].clone(),[RECORDS,PAIRS],device),
        });
        let (logp,ratios)=prepared.tensor_event_evaluation(&int(owners.map(|v|v as i32).to_vec(),[RECORDS],device),
            &int(relations.map(|v|v as i32).to_vec(),[RECORDS],device),&roles,&boolean(valid.to_vec(),[RECORDS],device),0,true,true);
        (logp.unwrap(),ratios.unwrap())
    }else{
        // Enumerate complete alternatives only in this small independent CUDA
        // oracle. Production retains the role factorization, never A^4 rows.
        let mut query=Vec::new();let mut coordinates=Vec::new();let mut groups=Vec::new();
        let mut positive=Vec::new();let mut subject=Vec::new();let mut object=Vec::new();let mut empty=Vec::new();
        for record in 0..RECORDS {
            if !valid[record]||(relations[record]!=0&&(allowed[0][record].is_empty()||allowed[1][record].is_empty())){
                // Strict grouped events require valid coordinates and a named
                // owner. A legal event with log weight -inf is empty support,
                // independently matching the GPU-only invalid99/empty rows.
                query.push(owners[record]);coordinates.extend([1i64,0,0,0,0]);groups.push(record as i64);continue;
            }
            if relations[record]==0{
                empty.push(query.len());
                query.push(owners[record]);coordinates.extend([0i64;5]);groups.push(record as i64);
            }else{
                for &s in &allowed[0][record]{for &o in &allowed[1][record]{
                    positive.push(query.len() as i32);subject.push((record*PAIRS+s) as i32);object.push((record*PAIRS+o) as i32);
                    query.push(owners[record]);groups.push(record as i64);
                    coordinates.extend([relations[record],(s/ALIASES) as i64,(s%ALIASES) as i64,
                        (o/ALIASES) as i64,(o%ALIASES) as i64]);
                }}
            }
        }
        let alternatives=query.len();
        let selected=factors[0].clone().reshape([RECORDS*PAIRS]).select(0,int(subject,[positive.len()],device))
            +factors[1].clone().reshape([RECORDS*PAIRS]).select(0,int(object,[positive.len()],device));
        let mut base=vec![f32::NEG_INFINITY;alternatives];for index in empty{base[index]=0.0;}
        let factors=float(base,[alternatives],device).select_assign(0,int(positive.clone(),[positive.len()],device),
            selected,burn::tensor::IndexingUpdateOp::Assign);
        let mut known=vec![true;RECORDS*5];known[2*5+1..3*5].fill(false);
        let gold=JointGoldEvents::from_host(query,coordinates,groups,known,RECORDS,device);
        (prepared.event_nll_with_log_factors(&gold,&factors).neg(),prepared.event_root_log_ratios(&gold,&factors))
    };
    let mut values=host(&logp);values.extend(host(&ratios));
    assert_eq!(&values[3..RECORDS],&[f64::NEG_INFINITY;2]);
    assert!(values[RECORDS+3*PI.len()..].iter().all(|&value|value==f64::NEG_INFINITY));
    let loss=logp.clone().mask_fill(logp.is_finite().bool_not(),0.0).sum()
        +ratios.clone().mask_fill(ratios.is_finite().bool_not(),0.0).sum()*0.17;
    let gradients=loss.backward();let mut adjoints=Vec::new();
    macro_rules! record {($value:expr)=>{adjoints.push($value.grad(&gradients).map(|value|host(&value)));}}
    record!(model.relation_projection.weight.val());record!(relation_vectors);
    for endpoint in &model.endpoints{record!(endpoint.weight.val());}
    record!(model.initial_log_weights.val());record!(model.transition_log_weights.val());
    for gate in &model.gates{record!(gate.weight.val());record!(gate.bias.as_ref().unwrap().val());}
    record!(inputs.hidden);record!(inputs.relation);for token in &inputs.tokens{record!(token);}
    record!(context.values);record!(pi);record!(delta);
    for weight in &weights{record!(weight.as_ref().unwrap());}
    for factor in &factors{
        let values=factor.grad(&gradients).map(|value|host(&value));
        assert!(values.as_ref().expect("live role-factor adjoints")[2*PAIRS..].iter()
            .all(|&value|value==0.0),"EMPTY, invalid99, and empty-support records have exactly zero role-factor VJP");
        adjoints.push(values);
    }
    (values,adjoints)
}

#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA exact end-alias reuse values/VJP; requires DRE_TEST_GPU=1"]
fn shared_root_end_alias_reuse_noncartesian_values_gradients_cuda(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let reference=raw_end_alias_snapshot(&device,false);let observed=raw_end_alias_snapshot(&device,true);
    assert_eq!(observed.0.len(),reference.0.len());
    for (&actual,&expected) in observed.0.iter().zip(&reference.0){close(actual,expected,8e-5);}
    assert_eq!(observed.1.len(),reference.1.len());
    for (index,(actual,expected)) in observed.1.iter().zip(&reference.1).enumerate(){
        match (actual,expected){
            (Some(actual),Some(expected))=>{assert_eq!(actual.len(),expected.len());
                for (&actual,&expected) in actual.iter().zip(expected){close(actual,expected,4e-4);}},
            (None,None)=>{},
            (Some(values),None)|(None,Some(values))=>assert!(values.iter().all(|value|value.abs()<4e-5),"adjoint {index}"),
        }
    }
}
