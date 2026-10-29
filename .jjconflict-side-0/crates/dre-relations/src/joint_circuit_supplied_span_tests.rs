fn supplied_inventory() -> Vec<[usize; 4]> { vec![[0, 0, 0, 1], [1, 1, 0, 1]] }
fn supplied_root(call: &CircuitCall, device: &Device, inventory: Vec<[usize; 4]>) -> SharedRootCircuit {
    let width = inventory.len();
    let role_log_factors = std::array::from_fn(|role| {
        let values = if role == 0 { [0.6f64, 0.4] } else { [0.7f64, 0.2] };
        tensor(&(0..2).flat_map(|_| values[..width].iter().map(|x| x.ln())).collect::<Vec<_>>(), [1, 2, width], device)
    });
    call.with_document_root(tensor(&PI,[1,1,3],device),tensor(&DELTA,[1,2,3,2],device))
        .with_supplied_spans(Some(SuppliedSpans { spans:vec![vec![inventory]],role_log_factors,no_relation:0 }))
}
fn supplied_mass(oracle:&RootOracle,events:&[Vec<([usize;5],[bool;5])>;2],inventory:&[[usize;4]],factors:&[Vec<f64>;2])->f64 {
    oracle.prior.iter().enumerate().map(|(z,prior)| prior*(0..2).map(|q| {
        oracle.local[q][z].entries.iter().filter(|(x,_)|events[q].is_empty()||events[q].iter().any(|(v,k)|(0..5).all(|f|!k[f]||v[f]==x[f])))
            .map(|(x,p)| {
                let factor=if x[0]==0 {1.0} else {(0..2).map(|role|inventory.iter().enumerate()
                    .filter(|(_,s)|s[0]==x[1+role*2]&&s[1]==x[2+role*2]).map(|(i,_)|factors[role][i].exp()).sum::<f64>()).product()};
                p*(0..5).map(|f|WEIGHT[f][x[f]]).product::<f64>()*factor
            }).sum::<f64>()
    }).product::<f64>()).sum()
}
fn supplied_gold(device:&Device)->JointGoldEvents {
    JointGoldEvents::from_host(vec![0,1],vec![1,0,0,1,1, 0,0,0,0,0],vec![0,1],
        vec![true,true,true,true,true,true,false,false,false,false],2,device)
}
fn supplied_oracle_case(device:&Device) {
    let theta=parameters();let model=make_model(&theta,device);let (call,_,_)=two_slots(&model,device);
    let call=call.weighted(&root_weights(device));let root=supplied_root(&call,device,supplied_inventory());
    let empty=CircuitEvidence::empty(1,2,device);let prepared=root.prepared(&empty);
    let oracle=RootOracle::new(&theta,&DELTA,&PI);let inventory=supplied_inventory();
    let factors=[vec![0.6f64.ln(),0.4f64.ln()],vec![0.7f64.ln(),0.2f64.ln()]];
    let denominator=supplied_mass(&oracle,&[vec![],vec![]],&inventory,&factors);
    close(host(&prepared.log_evidence())[0].exp(),denominator,1e-5);
    let events=[vec![([1,0,0,1,1],[true;5])],vec![([0;5],[true,false,false,false,false])]];
    let expected=(denominator/supplied_mass(&oracle,&events,&inventory,&factors)).ln();
    close(host(&root.joint_event_nll(&supplied_gold(device),&empty))[0],expected,2e-5);
    let fields=prepared.conditional_log_marginals(false);
    for (field,actual) in std::iter::once(fields.0).chain(fields.1).enumerate() {for q in 0..2 {for value in 0..3 {
        let mut events=[vec![],vec![]];let mut values=[0;5];values[field]=value;let mut known=[false;5];known[field]=true;events[q].push((values,known));
        close(host(&actual)[q*3+value].exp(),supplied_mass(&oracle,&events,&inventory,&factors)/denominator,2e-5);
    }}}
    // Byte factors remain attached, including the endpoint factor's denominator.
    let loss=root.joint_event_nll(&supplied_gold(device),&empty).sum();let gradients=loss.backward();
    for role in 0..2 {
        let actual=host(&root.supplied.as_ref().unwrap().role_log_factors[role].grad(&gradients).unwrap());
        for rank in 0..2 {
            let objective=|f:&[Vec<f64>;2]|(supplied_mass(&oracle,&[vec![],vec![]],&inventory,f)/supplied_mass(&oracle,&events,&inventory,f)).ln();
            let mut plus=factors.clone();plus[role][rank]+=1e-5;let mut minus=factors.clone();minus[role][rank]-=1e-5;
            // Two slot-specific inputs share the same oracle factor; sum their derivatives.
            close(actual[rank]+actual[2+rank],(objective(&plus)-objective(&minus))/2e-5,2e-4);
        }
    }
    // Neither a subject nor object can combine the start of one listed span
    // with the end of another. EMPTY deliberately has unconstrained endpoints.
    let mut counts=[[0usize;3];3];let mut rng=0x1234_5678u64;let mut random=|| {rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);((rng>>40) as f64+0.5)/(1u64<<24) as f64};
    let rounds=96;let samples=16;
    for _ in 0..rounds {
        let u=tensor(&(0..10).map(|_|random()).collect::<Vec<_>>(),[1,2,5],device);let du=tensor(&[random()],[1,1],device);
        let draw=prepared.sample_stratified(&du,&u,samples);assert!(draw.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x|*x));
        let values=host_int(&draw.values);let indices=host_int(&draw.supplied_span_indices.unwrap());
        for m in 0..samples {counts[values[m*5] as usize][values[(samples+m)*5] as usize]+=1;}
        for q in 0..2 {for m in 0..samples {let at=(q*samples+m)*5;for role in 0..2 {
            let index=indices[(q*samples+m)*2+role];
            if values[at]==0 {assert_eq!(index,-1);}else {let s=inventory[index as usize];assert_eq!(values[at+1+role*2],s[0] as i64);assert_eq!(values[at+2+role*2],s[1] as i64);}
        }}}
    }
    for r0 in 0..3 {for r1 in 0..3 {
        let events=[vec![([r0,0,0,0,0],[true,false,false,false,false])],vec![([r1,0,0,0,0],[true,false,false,false,false])]];
        close(counts[r0][r1] as f64/(rounds*samples) as f64,supplied_mass(&oracle,&events,&inventory,&factors)/denominator,0.035);
    }}
    // The EMPTY branch has exactly its old absolute (not posterior-normalized)
    // mass even when the inventory is nonempty.
    let single=call.slot_view(0,0..1);
    let old=single.with_document_root(tensor(&PI,[1,1,3],device),tensor(&DELTA[..6],[1,1,3,2],device));
    let constrained=old.with_supplied_spans(Some(SuppliedSpans {spans:vec![vec![inventory]],
        role_log_factors:std::array::from_fn(|role|tensor(&factors[role],[1,1,2],device)),no_relation:0}));
    let nr=evidence([0;5],[true,false,false,false,false],device);
    close(host(&old.prepared(&nr).log_evidence())[0],host(&constrained.prepared(&nr).log_evidence())[0],2e-6);
    let none=old.with_supplied_spans(None);
    assert_eq!(host(&old.prepared(&nr).log_evidence()),host(&none.prepared(&nr).log_evidence()));
    let e=CircuitEvidence::empty(1,1,device);let a=old.prepared(&e);let b=none.prepared(&e);
    assert_eq!(host(&a.log_evidence()),host(&b.log_evidence()));
    assert_eq!(host(&a.root_log_posterior()),host(&b.root_log_posterior()));
    let af=a.conditional_log_marginals(false);let bf=b.conditional_log_marginals(false);
    for (a,b) in std::iter::once(af.0).chain(af.1).zip(std::iter::once(bf.0).chain(bf.1)){assert_eq!(host(&a),host(&b));}
    let gold=JointGoldEvents::from_host(vec![0],GOLD[0].map(|x|x as i64).to_vec(),vec![0],vec![true;5],1,device);
    assert_eq!(host(&a.event_nll(&gold)),host(&b.event_nll(&gold)));
    assert_eq!(host(&old.joint_event_nll(&gold,&e)),host(&none.joint_event_nll(&gold,&e)));
    let u=tensor(&[0.17,0.33,0.49,0.65,0.81],[1,1,5],device);let du=tensor(&[0.29],[1,1],device);
    assert_eq!(host_int(&a.sample_stratified(&du,&u,16).values),host_int(&b.sample_stratified(&du,&u,16).values));
}
#[test]
fn shared_root_supplied_span_fp64_marginals_events_draws_gradients_cpu(){supplied_oracle_case(&Device::ndarray().autodiff());}

#[test]
fn shared_root_supplied_span_uneven_batch_separation_permutation_cpu(){
    let device=Device::ndarray().autodiff();let model=make_model(&parameters(),&device);let (call,_,_)=two_slots(&model,&device);
    let call=call.weighted(&root_weights(&device));let inventories=vec![supplied_inventory(),vec![[0,0,0,1]],vec![]];
    let calls=vec![call.clone(),call.clone(),call];let packed=CircuitCall::cat_rows(&calls);
    let pi=tensor(&[PI,PI,PI].concat(),[3,1,3],&device);let delta=tensor(&[DELTA,DELTA,DELTA].concat(),[3,2,3,2],&device);
    let role_factors=std::array::from_fn(|role|{let base=if role==0 {[0.6f64.ln(),0.4f64.ln()]}else{[0.7f64.ln(),0.2f64.ln()]};
        tensor(&[base,base,[base[0],100.0],[base[0],100.0],[100.0,100.0],[100.0,100.0]].concat(),[3,2,2],&device)});
    let supplied=SuppliedSpans {spans:inventories.iter().map(|s|vec![s.clone()]).collect(),role_log_factors:role_factors,no_relation:0};
    let root=packed.with_document_root(pi.clone(),delta.clone()).with_supplied_spans(Some(supplied.clone()));
    let empty=CircuitEvidence::empty(3,2,&device);let p=root.prepared(&empty);let fields=p.conditional_log_marginals(false);
    let du=tensor(&[0.19,0.47,0.83],[3,1],&device);let u=tensor(&(0..30).map(|i|((i*17+3)%97) as f64/97.0).collect::<Vec<_>>(),[3,2,5],&device);
    let draws=p.sample_stratified(&du,&u,16);
    let nr_gold=|batch:usize|JointGoldEvents::from_host((0..batch*2).map(|q|q as i64).collect(),vec![0;batch*2*5],(0..batch*2).map(|q|q as i64).collect(),
        (0..batch*2).flat_map(|_|[true,false,false,false,false]).collect(),batch*2,&device);
    let joint=root.joint_event_nll(&nr_gold(3),&empty);
    let event=p.event_nll(&nr_gold(3));
    for row in 0..3 {
        let width=inventories[row].len();let one=calls[row].with_document_root(pi.clone().slice([row..row+1]),delta.clone().slice([row..row+1]))
            .with_supplied_spans(Some(SuppliedSpans {spans:vec![vec![inventories[row].clone()]],role_log_factors:supplied.role_log_factors.clone().map(|x|x.slice([row..row+1,0..2,0..width])),no_relation:0}));
        let e=CircuitEvidence::empty(1,2,&device);let op=one.prepared(&e);let f=op.conditional_log_marginals(false);
        close(host(&p.log_evidence())[row],host(&op.log_evidence())[0],2e-6);
        for (a,b) in host(&p.root_log_posterior().slice([row..row+1])).into_iter().zip(host(&op.root_log_posterior())){close(a,b,2e-6);}
        for (a,b) in std::iter::once(fields.0.clone()).chain(fields.1.clone()).zip(std::iter::once(f.0).chain(f.1)){
            for (a,b) in host(&a.slice([row..row+1])).into_iter().zip(host(&b)){close(a,b,2e-6);}}
        close(host(&joint)[row],host(&one.joint_event_nll(&nr_gold(1),&e))[0],2e-6);
        for (a,b) in host(&event.clone().slice([row*2..(row+1)*2])).into_iter().zip(host(&op.event_nll(&nr_gold(1)))){close(a,b,2e-6);}
        let d=op.sample_stratified(&du.clone().slice([row..row+1]),&u.clone().slice([row..row+1]),16);
        assert_eq!(host_int(&draws.values.clone().slice([row..row+1])),host_int(&d.values));
        assert_eq!(host_int(&draws.supplied_span_indices.as_ref().unwrap().clone().slice([row..row+1])),host_int(&d.supplied_span_indices.unwrap()));
        if row==2 {assert!(host_int(&d.values).chunks_exact(5).all(|x|x[0]==0));}
    }
    let permutation=int(vec![2,0,1],[3],&device);
    let permuted=CircuitCall::cat_rows(&[calls[2].clone(),calls[0].clone(),calls[1].clone()])
        .with_document_root(pi.select(0,permutation.clone()),delta.select(0,permutation.clone()))
        .with_supplied_spans(Some(SuppliedSpans {spans:vec![supplied.spans[2].clone(),supplied.spans[0].clone(),supplied.spans[1].clone()],
            role_log_factors:supplied.role_log_factors.map(|x|x.select(0,permutation.clone())),no_relation:0}));
    let pp=permuted.prepared(&empty);let pd=pp.sample_stratified(&du.select(0,permutation.clone()),&u.select(0,permutation.clone()),16);
    assert_eq!(host_int(&pd.values),host_int(&draws.values.select(0,permutation.clone())));
    for (a,b) in host(&pp.log_evidence()).into_iter().zip(host(&p.log_evidence().select(0,permutation.clone()))){close(a,b,2e-6);}
    for (a,b) in host(&pp.root_log_posterior()).into_iter().zip(host(&p.root_log_posterior().select(0,permutation.clone()))){close(a,b,2e-6);}
    let pf=pp.conditional_log_marginals(false);for (a,b) in std::iter::once(pf.0).chain(pf.1).zip(std::iter::once(fields.0).chain(fields.1)){
        for (a,b) in host(&a).into_iter().zip(host(&b.select(0,permutation.clone()))){close(a,b,2e-6);}}
    let event_permutation=int(vec![4,5,0,1,2,3],[6],&device);
    for (a,b) in host(&pp.event_nll(&nr_gold(3))).into_iter().zip(host(&event.select(0,event_permutation))){close(a,b,2e-6);}
    for (a,b) in host(&permuted.joint_event_nll(&nr_gold(3),&empty)).into_iter().zip(host(&joint.select(0,permutation))){close(a,b,2e-6);}
}
#[test]
#[ignore="CUDA GPU window required; DRE_TEST_GPU=1"]
fn shared_root_supplied_span_fp64_oracle_gpu(){assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));supplied_oracle_case(&dre_core::gpu_device().autodiff());}
