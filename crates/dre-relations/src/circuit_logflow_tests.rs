use super::*;
use crate::plan::{float,SlotPlan};
use crate::pointer::{SourcePointerContext,SourcePointerDocument};
use dre_core::DocumentLayout;

const K:usize=4;
const Q:usize=2;
const Z:usize=3;
type Emissions=[[[f64;K];Q];5];
fn tensor<const D:usize>(values:Vec<f64>,shape:[usize;D],device:&Device)->Tensor<D> {
    let value=float(values.into_iter().map(|x|x as f32).collect(),shape,device);
    if device.is_autodiff() {value.require_grad()}else{value}
}
fn host<const D:usize>(value:&Tensor<D>)->Vec<f64> {value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn normalize(values:&[f64])->Vec<f64> {
    let max=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    let sum=values.iter().map(|x|(x-max).exp()).sum::<f64>();values.iter().map(|x|(x-max).exp()/sum).collect()
}
struct Fixture {
    prepared:PreparedSharedRoot,
    rho:Vec<f64>,
    transition:Vec<f64>,
    prior:Vec<f64>,
    condition:Emissions,
    event:Emissions,
}
fn fixture(device:&Device)->Fixture {
    device.seed(0xD0A1_F109);
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![Q]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],device),
        &[SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],Tensor::zeros([2],device)).unwrap();
    let model=JointCircuitConfig::new(2).with_states(K).init(device);
    let domains=RelationDomains::all_source(&context,2,0);let evidence=CircuitEvidence::empty(1,Q,device);
    let mut call=model.call(Tensor::zeros([1,Q,2],device),Tensor::zeros([1,Q,2],device),
        &std::array::from_fn(|_|Tensor::zeros([1,Q,3],device)),&model.endpoint_tables(&context),&Tensor::zeros([2,2],device),
        &domains,&Tensor::ones([1,Q],device),&evidence);
    let a=normalize(&[-0.3,0.5,-0.8,0.2]);let mut initial=Vec::new();let mut raw=Vec::new();let mut transition=Vec::new();
    for owner in 0..Q {
        let scores=(0..K).map(|k|a[k].ln()+(owner as f64+1.0)*(k as f64-1.5)*0.17).collect::<Vec<_>>();
        initial.extend(normalize(&scores).into_iter().map(f64::ln));
        for source in 0..K {
            let w=normalize(&(0..K).map(|target|((source*7+target*3)%11) as f64*0.19-0.8).collect::<Vec<_>>());
            let row=(0..K).map(|target|w[target].ln()+((source/2+target/2+owner)%3) as f64*0.31).collect::<Vec<_>>();
            raw.extend(row.iter().copied());transition.extend(normalize(&row));
        }
    }
    call.initial=LogValue::from_tensor(tensor(initial.clone(),[1,Q,K],device));
    let raw=LogValue::from_tensor(tensor(raw,[1,Q,K,K],device));let normalizer=raw.clone().logsumexp(3);
    call.transitions=std::array::from_fn(|_|raw.clone());call.transition_normalizers=std::array::from_fn(|_|normalizer.clone());
    let delta=(0..Q*Z*K).map(|i|((i*13+5)%17) as f64*0.11-0.8).collect::<Vec<_>>();
    let prior=normalize(&[0.2,-0.6,0.4]);
    let mut rho=Vec::new();for owner in 0..Q {for z in 0..Z {
        rho.extend(normalize(&(0..K).map(|k|initial[owner*K+k]+delta[(owner*Z+z)*K+k]).collect::<Vec<_>>()));
    }}
    let root=call.with_document_root(tensor(vec![0.2,-0.6,0.4],[1,1,Z],device),tensor(delta,[1,Q,Z,K],device));
    let prepared=root.prepared(&evidence);
    let condition=std::array::from_fn(|field|std::array::from_fn(|owner|std::array::from_fn(|state|
        -(((field*7+owner*3+state*5)%13) as f64)*0.09)));
    let event=std::array::from_fn(|field|std::array::from_fn(|owner|std::array::from_fn(|state|
        condition[field][owner][state]-if owner==0 {((field+state*2)%5) as f64*0.23}else{0.0})));
    Fixture {prepared,rho,transition,prior,condition,event}
}
fn nodes(trace:&mut Trace<'_>,values:&Emissions)->Node {
    let emissions=std::array::from_fn(|field|LogValue::from_tensor(tensor(values[field].concat(),[Q,1,K],&trace.transition.device())));
    let owners=Tensor::<1,Int>::arange(0..Q as i64,&trace.transition.device());let message=trace.chain(&emissions,&owners);
    let slots=trace.initial(message,owners);trace.root_partition(slots)
}
struct Counts {initial:Vec<f64>,initial_normalizer:Vec<f64>,edge:Vec<f64>,edge_normalizer:Vec<f64>,partition:f64}
fn enumerate(f:&Fixture,emissions:&Emissions)->Counts {
    enumerate_paths(f,|owner,path|(0..5).map(|field|emissions[field][owner][path[field]].exp()).product())
}
fn enumerate_paths(f:&Fixture,factor:impl Fn(usize,[usize;5])->f64)->Counts {
    let mut mass=vec![0.0;Q*Z];let mut initial=vec![0.0;Q*Z*K];let mut edge=vec![0.0;Q*Z*K*K];
    for owner in 0..Q {for z in 0..Z {for code in 0..K.pow(5) {
        let mut remaining=code;let path:[usize;5]=std::array::from_fn(|_|{let state=remaining%K;remaining/=K;state});
        let mut p=f.rho[(owner*Z+z)*K+path[0]]*factor(owner,path);
        for field in 0..4 {p*=f.transition[(owner*K+path[field])*K+path[field+1]];}
        mass[owner*Z+z]+=p;initial[(owner*Z+z)*K+path[0]]+=p;
        for field in 0..4 {edge[((owner*Z+z)*K+path[field])*K+path[field+1]]+=p;}
    }}}
    let root=(0..Z).map(|z|f.prior[z]*(0..Q).map(|owner|mass[owner*Z+z]).product::<f64>()).collect::<Vec<_>>();
    let partition=root.iter().sum::<f64>();let mut result=Counts {initial:vec![0.0;K],initial_normalizer:vec![0.0;K],
        edge:vec![0.0;K*K],edge_normalizer:vec![0.0;K*K],partition};
    for owner in 0..Q {for z in 0..Z {
        let posterior=root[z]/partition;
        for state in 0..K {
            result.initial[state]+=posterior*initial[(owner*Z+z)*K+state]/mass[owner*Z+z];
            result.initial_normalizer[state]+=posterior*f.rho[(owner*Z+z)*K+state];
            let visit=(0..K).map(|target|edge[((owner*Z+z)*K+state)*K+target]).sum::<f64>()/mass[owner*Z+z];
            for target in 0..K {
                result.edge[state*K+target]+=posterior*edge[((owner*Z+z)*K+state)*K+target]/mass[owner*Z+z];
                result.edge_normalizer[state*K+target]+=posterior*visit*f.transition[(owner*K+state)*K+target];
            }
        }
    }}
    result
}
fn close(actual:&[f64],expected:&[f64]) {
    for (i,(&a,&b)) in actual.iter().zip(expected).enumerate() {
        let b=if b==0.0 {f64::NEG_INFINITY}else{b.ln()};
        if b.is_finite() {assert!((a-b).abs()<1.5e-4*(1.0+b.abs()),"channel entry {i}: {a} != {b}");}else{assert_eq!(a,b);}
    }
}
fn channels(device:&Device) {
    let f=fixture(device);let condition=enumerate(&f,&f.condition);let event=enumerate(&f,&f.event);
    let mut trace=Trace::new(&f.prepared);let denominator=nodes(&mut trace,&f.condition);let numerator=nodes(&mut trace,&f.event);
    assert!((host(&trace.value(numerator).value())[0]-(event.partition.ln())).abs()<2e-5);
    assert!((host(&trace.value(denominator).value())[0]-(condition.partition.ln())).abs()<2e-5);
    let seed=|x:f64|Tensor::full([1,1,1],x.ln(),device);
    trace.seed(numerator,0,seed(0.7));trace.seed(denominator,1,seed(0.7));
    trace.seed(numerator,1,seed(0.2));trace.seed(denominator,0,seed(0.2));let flows=trace.finish();
    let expected=|ep:&[f64],en:&[f64],cp:&[f64],cn:&[f64]|ep.iter().zip(en).zip(cp).zip(cn)
        .map(|(((&ep,&en),&cp),&cn)|0.7*(ep+cn)+0.2*(cp+en)).collect::<Vec<_>>();
    close(&host(&flows.initial_positive),&expected(&event.initial,&event.initial_normalizer,&condition.initial,&condition.initial_normalizer));
    close(&host(&flows.initial_negative),&expected(&condition.initial,&condition.initial_normalizer,&event.initial,&event.initial_normalizer));
    close(&host(&flows.transition_positive),&expected(&event.edge,&event.edge_normalizer,&condition.edge,&condition.edge_normalizer));
    close(&host(&flows.transition_negative),&expected(&condition.edge,&condition.edge_normalizer,&event.edge,&event.edge_normalizer));
    assert!((event.edge.iter().sum::<f64>()-(Q*4) as f64).abs()<1e-10,"all four tied uses are summed");
    assert!(event.initial.iter().zip(&condition.initial).any(|(a,b)|(a-b).abs()>1e-5),"nontrivial root/event posterior");
}
#[cfg(feature="cuda")]
// Full prepared-circuit queries use device-only domain/leaf kernels. The same
// independent FP64 oracle and every assertion run on the actual Spark backend.
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_fp64_channels_root_gates_four_uses_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));channels(&dre_core::gpu_device());
}
fn rare_counts(device:&Device) {
    let message=LogValue::from_tensor(Tensor::zeros([1,1,2],device));let emission=message.clone();
    let transition=LogValue::from_tensor(tensor(vec![0.0,-1000.0,-1000.0,0.0],[1,2,2],device));
    let normalizer=LogValue::from_tensor(Tensor::zeros([1,2,1],device));let output=message.clone();
    let groups=LogFlowGroups::new(int(vec![0],[1],device),1);
    let (input,edges)=reverse(message,emission,&groups,transition,normalizer,output,Tensor::zeros([1,1,2],device));
    for (actual,expected) in host(&edges).into_iter().zip([0.0,-1000.0,-1000.0,0.0]) {assert!((actual-expected).abs()<1e-5);}
    assert!(host(&input).iter().all(|x|x.abs()<1e-5));
    let zero=LogCircuitFlows::zero(device,2);let mixed=zero.clone().add(zero).scaled(0.0);
    assert!(host(&mixed.initial_positive).into_iter().chain(host(&mixed.transition_negative)).all(|x|x==f64::NEG_INFINITY));
}
#[test]
fn intrinsic_dual_flow_logcounts_retain_exp_minus1000_cpu() {rare_counts(&Device::ndarray());}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_logcounts_retain_exp_minus1000_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));rare_counts(&dre_core::gpu_device());
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA exact canonical aliases/supplied/EMPTY; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_document_aliases_supplied_empty_and_identity_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device().autodiff();
    let inventory=SuppliedSpans {spans:vec![vec![vec![[0,0,0,1],[1,1,0,1]]]],
        role_log_factors:std::array::from_fn(|role|tensor(vec![-0.2-role as f64*0.1,-0.7,-0.4,-0.3],[1,Q,2],&device)),no_relation:0};
    let zero=Tensor::full([1,1],f32::NEG_INFINITY,&device);let reward=Tensor::zeros([1,1],&device);
    for supplied in [false,true] {
        let mut f=fixture(&device);let root=f.prepared.root.clone().weighted(&[None,None,None,None,None],0);
        let root=root.with_supplied_spans(supplied.then_some(inventory.clone()));f.prepared=root.prepared(&CircuitEvidence::empty(1,Q,&device));
        // Duplicate aliases are canonicalized on known coordinates. Unknown
        // endpoints are not active positive NONE, and EMPTY retains its chain.
        let gold=JointGoldEvents::from_host(vec![0,0,0,1],vec![1,0,0,0,0,1,9,8,7,6,0,0,0,0,0,1,0,0,0,0],
            vec![0,0,0,1],vec![true,false,false,false,false,true,false,false,false,false],2,&device);
        let factors=Tensor::zeros([gold.queries().len()],&device);
        let (logp,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true,true],Some(&reward),Some(&zero));
        compare_frozen_normalizer_channels(&root,&f.prepared,&gold,&factors,&flows);
        let gradients=logp.clone().sum().backward();
        assert!(host(&logp).iter().all(|x|x.is_finite()));
        for values in [host(&flows.initial_positive),host(&flows.initial_negative),host(&flows.transition_positive),host(&flows.transition_negative)] {
            assert!(values.iter().all(|x|x.is_finite()||*x==f64::NEG_INFINITY));
        }
        // Neural leaves/root/gates remain on the original signed AD graph.
        assert!(root.document_logits.grad(&gradients).is_some());assert!(root.delta.grad(&gradients).is_some());
        let (_,identity)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[false,false],Some(&reward),Some(&zero));
        assert!(host(&identity.initial_positive).into_iter().chain(host(&identity.initial_negative))
            .chain(host(&identity.transition_positive)).chain(host(&identity.transition_negative)).all(|x|x==f64::NEG_INFINITY));
        let empty=JointGoldEvents::from_host(vec![],vec![],vec![],vec![],0,&device);
        let (_,eventless)=f.prepared.joint_event_log_probability_and_flows(&empty,&Tensor::zeros([0],&device),&[],Some(&reward),Some(&zero));
        assert!(host(&eventless.transition_positive).iter().all(|x|*x==f64::NEG_INFINITY));
    }
}

/// Independent ordinary-AD expected counts are sufficient for these moderate
/// fixtures (the separate -1000 test covers what ordinary AD cannot represent).
#[cfg(feature="cuda")]
fn frozen_counts(root:&SharedRootCircuit,gold:&JointGoldEvents,factors:&Tensor<1>,event:bool)->(Vec<f64>,Vec<f64>) {
    let mut root=root.detach();
    let transition=root.call.transitions[0].high.clone().require_grad();
    let raw=LogValue::new(transition.clone(),root.call.transitions[0].low.clone());
    root.call.transitions=std::array::from_fn(|_|raw.clone());
    if let Some(empty)=root.empty_call.as_mut() {empty.transitions=std::array::from_fn(|_|raw.clone());}
    let ready=root.prepared(&CircuitEvidence::empty(1,Q,&transition.device()));
    let rho=ready.rho.value().detach().require_grad();
    let ready=root.finish_preparation(ready.local,ready.empty,ready.conditioning_offsets,
        LogValue::from_tensor(rho.clone()),ready.spans,ready.relation);
    let mass=if event {
        let messages=ready.event_messages(gold,factors);ready.event_root_scores(gold,messages).logsumexp(2).value()
    }else {ready.partition.value()};
    let gradients=mass.sum().backward();
    (host(&rho.grad(&gradients).expect("initial expected counts")),
        host(&transition.grad(&gradients).expect("four-use transition expected counts")))
}
#[cfg(feature="cuda")]
fn compare_frozen_normalizer_channels(root:&SharedRootCircuit,prepared:&PreparedSharedRoot,gold:&JointGoldEvents,
    factors:&Tensor<1>,actual:&LogCircuitFlows) {
    let (ie,ce)=frozen_counts(root,gold,factors,true);let (ic,cc)=frozen_counts(root,gold,factors,false);
    let rho=host(&prepared.rho.value().exp());let p=host(&(root.call.transitions[0].clone()-root.call.transition_normalizers[0].clone()).value().exp());
    let mut ip=vec![0.0;K];let mut im=vec![0.0;K];let mut tp=vec![0.0;K*K];let mut tm=vec![0.0;K*K];
    for owner in 0..Q {
        for z in 0..Z {
            let ue=(0..K).map(|k|ie[(owner*Z+z)*K+k]).sum::<f64>();let uc=(0..K).map(|k|ic[(owner*Z+z)*K+k]).sum::<f64>();
            for k in 0..K {let at=(owner*Z+z)*K+k;ip[k]+=ie[at]+uc*rho[at];im[k]+=ic[at]+ue*rho[at];}
        }
        for i in 0..K {
            let ve=(0..K).map(|j|ce[(owner*K+i)*K+j]).sum::<f64>();let vc=(0..K).map(|j|cc[(owner*K+i)*K+j]).sum::<f64>();
            for j in 0..K {let at=(owner*K+i)*K+j;tp[i*K+j]+=ce[at]+vc*p[at];tm[i*K+j]+=cc[at]+ve*p[at];}
        }
    }
    close(&host(&actual.initial_positive),&ip);close(&host(&actual.initial_negative),&im);
    close(&host(&actual.transition_positive),&tp);close(&host(&actual.transition_negative),&tm);
}

fn supplied_empty_channels(device:&Device) {
    const S:usize=3;
    let f=fixture(device);
    let starts:[[[[f64;K];S];Q];2]=std::array::from_fn(|role|std::array::from_fn(|owner|std::array::from_fn(|choice|
        std::array::from_fn(|state|f.condition[1+role*2][owner][state]-((choice*3+state+role)%7) as f64*0.13))));
    let ends:[[[[f64;K];S];Q];2]=std::array::from_fn(|role|std::array::from_fn(|owner|std::array::from_fn(|choice|
        std::array::from_fn(|state|f.condition[2+role*2][owner][state]-((choice+state*2+owner)%5) as f64*0.17))));
    let weights:[[[f64;S];Q];2]=std::array::from_fn(|role|std::array::from_fn(|owner|std::array::from_fn(|choice|-((role+owner+choice) as f64)*0.11)));
    let positive=|owner:usize,path:[usize;5],event:bool| {
        let relation=if event {f.event[0][owner][path[0]]}else{f.condition[0][owner][path[0]]};
        (relation-2.0f64.ln()).exp()*(0..2).map(|role|(0..S).map(|choice|
            (starts[role][owner][choice][path[1+role*2]]+ends[role][owner][choice][path[2+role*2]]+weights[role][owner][choice]).exp()).sum::<f64>()).product::<f64>()
    };
    let condition=|owner:usize,path:[usize;5]| {
        let empty=(0..5).map(|field|f.condition[field][owner][path[field]].exp()).product::<f64>()*0.5;
        empty+positive(owner,path,false)
    };
    let c=enumerate_paths(&f,condition);let e=enumerate_paths(&f,|owner,path|if owner==0 {positive(owner,path,true)}else{condition(owner,path)});
    let mut trace=Trace::new(&f.prepared);let owners=Tensor::<1,Int>::arange(0..Q as i64,device);
    let st=std::array::from_fn(|role|LogValue::from_tensor(tensor(starts[role].iter().flatten().flatten().copied().collect(),[Q,S,K],device)));
    let en=std::array::from_fn(|role|LogValue::from_tensor(tensor(ends[role].iter().flatten().flatten().copied().collect(),[Q,S,K],device)));
    let wt=std::array::from_fn(|role|tensor(weights[role].concat(),[Q,S],device));
    let span=trace.supplied(&st,&en,&wt,&owners);
    let relation=|emissions:&Emissions|LogValue::from_tensor(tensor(emissions[0].concat().into_iter().map(|x|x-2.0f64.ln()).collect(),[Q,1,K],device));
    let positive_node=trace.add(span,relation(&f.condition));let event=trace.add(span,relation(&f.event));
    let mut empty=std::array::from_fn(|field|LogValue::from_tensor(tensor(f.condition[field].concat(),[Q,1,K],device)));
    empty[0]=relation(&f.condition);let empty=trace.chain(&empty,&owners);let message=trace.union(empty,positive_node);
    let selected=trace.select(event,int(vec![0],[1],device));let event=trace.replace(message,selected,int(vec![0],[1],device));
    let condition=trace.initial(message,owners.clone());let event=trace.initial(event,owners);
    let denominator=trace.root_partition(condition);let numerator=trace.root_partition(event);
    trace.seed(numerator,0,Tensor::zeros([1,1,1],device));trace.seed(denominator,1,Tensor::zeros([1,1,1],device));
    let flows=trace.finish();let plus=|direct:&[f64],normalizer:&[f64]|direct.iter().zip(normalizer).map(|(a,b)|a+b).collect::<Vec<_>>();
    close(&host(&flows.initial_positive),&plus(&e.initial,&c.initial_normalizer));
    close(&host(&flows.initial_negative),&plus(&c.initial,&e.initial_normalizer));
    close(&host(&flows.transition_positive),&plus(&e.edge,&c.edge_normalizer));
    close(&host(&flows.transition_negative),&plus(&c.edge,&e.edge_normalizer));
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA supplied choice log-count reverse; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_fp64_supplied_choices_empty_and_reused_suffix_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));supplied_empty_channels(&dre_core::gpu_device());
}

#[test]
fn intrinsic_dual_flow_original_roundoff_mask_matches_scalar_derivative_cpu() {
    let device=Device::ndarray().autodiff();let tolerance=EVENT_NLL_ROUNDOFF_TOLERANCE;
    let input=tensor(vec![-0.5*tolerance,0.0,0.5*tolerance,-2.0*tolerance],[4],&device);
    let (nll,count,mask)=nll_roundoff_with_mask(input.clone());
    assert_eq!(mask.to_data().try_to_vec_as::<bool>().unwrap(),vec![true,false,false,false]);
    assert_eq!(count.to_data().try_to_vec_as::<i64>().unwrap(),vec![1]);
    assert_eq!(host(&nll)[..2],[0.0,0.0]);assert!(host(&nll)[3].is_nan());
    let safe=nll.clone().mask_fill(nll.clone().inner().is_nan(),0.0);let gradients=safe.sum().backward();
    assert_eq!(host(&input.grad(&gradients).unwrap()),vec![0.0,1.0,1.0,0.0]);
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA original scalar roundoff/flow parity; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_original_scalar_roundoff_zeroes_both_channels_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device().autodiff();
    let f=fixture(&device);let gold=JointGoldEvents::from_host(vec![0,0],vec![0,0,0,0,0,1,0,0,0,0],vec![0,0],
        vec![true,false,false,false,false],1,&device);
    let factors=Tensor::full([2],0.5*EVENT_NLL_ROUNDOFF_TOLERANCE,&device);
    let reward=Tensor::zeros([1,1],&device);let penalty=Tensor::full([1,1],f32::NEG_INFINITY,&device);
    // The explicit informative flag isolates numeric clamp routing from the
    // separate semantic-identity compiler. The factor nudges raw NLL below zero.
    let (logp,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true],Some(&reward),Some(&penalty));
    assert_eq!(host(&logp),vec![0.0]);
    assert!(host(&flows.initial_positive).into_iter().chain(host(&flows.initial_negative))
        .chain(host(&flows.transition_positive)).chain(host(&flows.transition_negative)).all(|x|x==f64::NEG_INFINITY));
    let (_,independent)=f.prepared.event_log_probability_and_flows(&gold,&factors,&[true],
        Some(&reward.reshape([1])),Some(&penalty.reshape([1])));
    assert!(host(&independent.initial_positive).into_iter().chain(host(&independent.initial_negative))
        .chain(host(&independent.transition_positive)).chain(host(&independent.transition_negative)).all(|x|x==f64::NEG_INFINITY));
}

/// Historical partition builder, deliberately confined to tests. In particular,
/// its general Select pullbacks scatter one full alias-parent tensor per group.
#[cfg(feature="cuda")]
fn old_alias_union(trace:&mut Trace<'_>,parent:Node,gold:&JointGoldEvents)->Node {
    let mut groups=Vec::with_capacity(gold.groups);
    for group in 0..gold.groups {
        let indices=int(gold.host_group.iter().enumerate().filter_map(|(i,&g)|(g as usize==group).then_some(i as i32)).collect::<Vec<_>>(),
            [gold.host_group.iter().filter(|&&g|g as usize==group).count()],&trace.transition.device());
        let selected=trace.select(parent,indices);groups.push(trace.reduce(selected,0));
    }
    trace.cat(groups)
}
#[cfg(feature="cuda")]
fn reverse_to_aliases(trace:&mut Trace<'_>,parent:Node)->[Tensor<3>;2] {
    for index in (parent+1..trace.entries.len()).rev() {trace.reverse_entry(index);}
    std::array::from_fn(|channel|trace.entries[parent].adjoint[channel].as_ref().expect("alias channel").clone())
}
#[cfg(feature="cuda")]
fn assert_log_values(actual:&[f64],expected:&[f64],tolerance:impl Fn(f64)->f64) {
    assert_eq!(actual.len(),expected.len());
    for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_finite() {
            assert!((actual-expected).abs()<=tolerance(expected),"log entry {index}: {actual} != {expected}");
        }else {assert_eq!(actual,expected,"log entry {index}");}
    }
}
#[cfg(feature="cuda")]
fn flow_values(flows:&LogCircuitFlows)->[Vec<f64>;4] {
    [host(&flows.initial_positive),host(&flows.initial_negative),host(&flows.transition_positive),host(&flows.transition_negative)]
}
#[cfg(feature="cuda")]
fn alias_operation(prepared:&PreparedSharedRoot,gold:&JointGoldEvents,value:LogValue<3>,seeds:[Tensor<3>;2],reference:bool)
    ->(LogValue<3>,[Tensor<3>;2]) {
    let mut trace=Trace::new(prepared);let parent=trace.constant(value);
    let output=if reference {old_alias_union(&mut trace,parent,gold)}else{trace.alias_union(parent,gold)};
    let value=trace.value(output);
    for (channel,seed) in seeds.into_iter().enumerate() {trace.seed(output,channel,seed);}
    let adjoints=reverse_to_aliases(&mut trace,parent);
    (value,adjoints)
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA partition forward/FP64/dual parent adjoints; requires DRE_TEST_GPU=1"]
fn intrinsic_alias_partition_forward_and_parent_channels_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device();
    let f=fixture(&device);let groups=vec![2,0,2,1,3,0,2,0,3,2,0];
    let coordinates=(0..groups.len()).flat_map(|row|[if row==10 {1}else{row as i64},9,8,7,6]).collect();
    let known=(0..4).flat_map(|_|[true,false,false,false,false]).collect();
    let gold=JointGoldEvents::from_host(groups.iter().map(|group|group%2).collect(),coordinates,groups,known,4,&device);
    assert_eq!(gold.alternative_groups(),&[2,0,2,1,3,0,2,0,3,2]);
    assert!(gold.coordinates().chunks_exact(5).all(|row|row[1..]==[0;4]),"duplicate unknown coordinates are not distinct events");
    let (rows,width,states)=(gold.queries().len(),3,4);
    let mut high=Vec::new();let mut low=Vec::new();
    for row in 0..rows {for w in 0..width {for state in 0..states {
        let group=gold.alternative_groups()[row];
        let value=if group==2&&state==0 {
            if row==0 {-1000.0}else if row==2 {0.0}else{f64::NEG_INFINITY}
        }else if group==3&&w==1&&state==2 {f64::NEG_INFINITY}
        else {-(((row*7+w*3+state)%17) as f64)*0.125};
        high.push(value);
        low.push(if group==2&&state==0||!value.is_finite() {0.0}else{((row+w+state)%3) as f64*1e-8});
    }}}
    let seed_values:[Vec<f64>;2]=std::array::from_fn(|channel|(0..4).flat_map(|group|(0..width).flat_map(move |w|
        (0..states).map(move |state|if group==2&&state==0 {
            if channel==0 {0.0}else{f64::NEG_INFINITY}
        }else if (group+w+state+channel)%5==0 {f64::NEG_INFINITY}
        else {-(((group*3+w+state+channel)%7) as f64)*0.125}))).collect());
    let seeds=seed_values.each_ref().map(|values|tensor(values.clone(),[4,width,states],&device));
    let value=LogValue::new(tensor(high.clone(),[rows,width,states],&device),tensor(low.clone(),[rows,width,states],&device));
    let (actual,adjoints)=alias_operation(&f.prepared,&gold,value.clone(),seeds.clone(),false);
    let (old,old_adjoints)=alias_operation(&f.prepared,&gold,value,seeds,true);
    assert_log_values(&host(&actual.high),&host(&old.high),|_|1e-5);
    assert_log_values(&host(&actual.low),&host(&old.low),|_|1e-5);
    for channel in 0..2 {assert_log_values(&host(&adjoints[channel]),&host(&old_adjoints[channel]),|_|1e-5);}
    let mut expected=vec![f64::NEG_INFINITY;4*width*states];
    for group in 0..4 {for column in 0..width*states {
        let values=(0..rows).filter(|&row|gold.alternative_groups()[row] as usize==group)
            .map(|row|high[row*width*states+column]+low[row*width*states+column]).collect::<Vec<_>>();
        let maximum=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        if maximum.is_finite() {expected[group*width*states+column]=maximum+values.iter().map(|value|(value-maximum).exp()).sum::<f64>().ln();}
    }}
    assert_log_values(&host(&actual.value()),&expected,|_|1e-5);
    for channel in 0..2 {
        let expected_adjoint=(0..rows).flat_map(|row|(0..width*states).map(move |column|(row,column)))
            .map(|(row,column)| {
                let group=gold.alternative_groups()[row] as usize;let output=expected[group*width*states+column];
                if output.is_finite() {high[row*width*states+column]+low[row*width*states+column]-output+seed_values[channel][group*width*states+column]}
                else {f64::NEG_INFINITY}
            }).collect::<Vec<_>>();
        assert_log_values(&host(&adjoints[channel]),&expected_adjoint,|_|1e-5);
    }
    assert_eq!(host(&adjoints[0])[0],-1000.0,"rare responsibilities stay in log coordinates");
    assert_eq!(host(&adjoints[1])[0],f64::NEG_INFINITY,"zero is a separate nonnegative channel");
}

#[cfg(feature="cuda")]
struct AliasEventResult {values:[LogValue<3>;3],adjoints:[Tensor<3>;2],flows:LogCircuitFlows}
#[cfg(feature="cuda")]
fn alias_event_result(prepared:&PreparedSharedRoot,gold:&JointGoldEvents,factors:&Tensor<1>,reference:bool,independent:bool)->AliasEventResult {
    let device=prepared.root.call.initial.device();let mut trace=Trace::new(prepared);
    let aliases=trace.event_alternatives(gold,factors);
    let events=if reference {old_alias_union(&mut trace,aliases,gold)}else{trace.alias_union(aliases,gold)};
    let event_value=trace.value(events);
    let owners=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
    let (numerator,denominator)=if independent {trace.independent_partitions(events,owners)}else{
        let condition=trace.conditioning_message();
        let slots=trace.initial(condition,Tensor::<1,Int>::arange(0..Q as i64,&device));
        let denominator=trace.root_partition(slots);let event_slots=trace.initial(events,owners.clone());
        let slots=trace.replace(slots,event_slots,owners);(trace.root_partition(slots),denominator)
    };
    let count=if independent {gold.groups}else{1};
    let reward=tensor((0..count).map(|row|-(row as f64)*0.125).collect(),[count,1,1],&device);
    let penalty=tensor((0..count).map(|row|if row==1 {f64::NEG_INFINITY}else{-0.75}).collect(),[count,1,1],&device);
    trace.seed(numerator,0,reward.clone());trace.seed(denominator,1,reward);
    trace.seed(numerator,1,penalty.clone());trace.seed(denominator,0,penalty);
    let values=[event_value,trace.value(numerator),trace.value(denominator)];
    let adjoints=reverse_to_aliases(&mut trace,aliases);
    AliasEventResult {values,adjoints,flows:trace.finish()}
}
#[cfg(feature="cuda")]
fn interleaved_event_gold(independent:bool,device:&Device)->JointGoldEvents {
    let (group,query,values,known,groups)=if independent {
        (vec![2,0,2,1,0,0,0],vec![0,0,0,1,0,0,0],
            vec![1,0,1,0,0, 1,0,0,0,0, 1,0,0,0,0, 0,0,0,0,0, 1,1,0,0,0, 0,0,0,0,0, 1,0,9,8,7],
            vec![true,true,false,false,false, true,false,false,false,false, true,false,true,false,false],3)
    }else{
        (vec![0,1,0,0,1,0],vec![0,1,0,0,1,0],
            vec![1,0,0,0,0, 0,0,0,0,0, 1,1,0,0,0, 0,0,0,0,0, 1,0,0,0,0, 1,0,9,8,7],
            vec![true,true,false,false,false, true,false,false,false,false],2)
    };
    let input_rows=query.len();let gold=JointGoldEvents::from_host(query,values,group,known,groups,device);
    assert_eq!(gold.queries().len()+1,input_rows,"known-coordinate duplicate is a union, not repeated mass");gold
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA old/new alias union, root/cavity/context/supplied/EMPTY/tied flows; requires DRE_TEST_GPU=1"]
fn intrinsic_alias_partition_all_four_flows_context_supplied_empty_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device();
    for supplied in [false,true] {for contextual in [false,true] {
        let f=fixture(&device);
        let inventory=SuppliedSpans {spans:vec![vec![vec![[0,0,0,1],[1,1,0,1]]]],
            role_log_factors:std::array::from_fn(|role|tensor(vec![-0.2-role as f64*0.1,-0.7,-0.4,-0.3],[1,Q,2],&device)),no_relation:0};
        let root=f.prepared.root.clone().weighted(&[None,None,None,None,None],0).with_supplied_spans(supplied.then_some(inventory));
        let evidence=if contextual {CircuitEvidence::from_host(vec![0;Q*5],
            vec![false,true,false,false,false,false,false,false,false,false],1,Q,&device)}else{CircuitEvidence::empty(1,Q,&device)};
        let prepared=root.prepared(&evidence);
        for independent in [false,true] {for rare in [false,true] {
            let gold=interleaved_event_gold(independent,&device);
            let factors=tensor((0..gold.queries().len()).map(|row|
                if rare&&row==0 {-1000.0}else{-0.125*(row+1) as f64}).collect(),[gold.queries().len()],&device);
            let actual=alias_event_result(&prepared,&gold,&factors,false,independent);
            let old=alias_event_result(&prepared,&gold,&factors,true,independent);
            for (actual,old) in actual.values.iter().zip(&old.values) {
                assert_log_values(&host(&actual.high),&host(&old.high),|value|5e-5*(1.0+value.abs()));
                assert_log_values(&host(&actual.low),&host(&old.low),|value|5e-5*(1.0+value.abs()));
            }
            for channel in 0..2 {assert_log_values(&host(&actual.adjoints[channel]),&host(&old.adjoints[channel]),|value|5e-5*(1.0+value.abs()));}
            for (actual,old) in flow_values(&actual.flows).iter().zip(flow_values(&old.flows)) {
                assert_log_values(actual,&old,|value|5e-5*(1.0+value.abs()));
            }
        }}
        let gold=interleaved_event_gold(false,&device);let factors=Tensor::full([gold.queries().len()],f32::NEG_INFINITY,&device);
        let zero=Tensor::full([1,1],f32::NEG_INFINITY,&device);let active=Tensor::zeros([1,1],&device);
        let (logp,inactive)=prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true,true],Some(&zero),Some(&zero));
        assert_eq!(host(&logp),vec![f64::NEG_INFINITY]);
        assert!(flow_values(&inactive).iter().flatten().all(|&value|value==f64::NEG_INFINITY));
        let (_,impossible)=prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true,true],Some(&active),Some(&zero));
        assert!(flow_values(&impossible).iter().flatten().all(|value|value.is_nan()));
        let weights=Tensor::full([gold.groups],f32::NEG_INFINITY,&device);
        let (_,inactive)=prepared.event_log_probability_and_flows(&gold,&factors,&[true,true],Some(&weights),Some(&weights));
        assert!(flow_values(&inactive).iter().flatten().all(|&value|value==f64::NEG_INFINITY));
        let (_,impossible)=prepared.event_log_probability_and_flows(&gold,&factors,&[true,true],Some(&Tensor::zeros([gold.groups],&device)),Some(&weights));
        assert!(flow_values(&impossible).iter().flatten().all(|value|value.is_nan()));
    }}
}

#[test]
#[should_panic(expected="joint event groups must be dense and nonempty")]
fn intrinsic_alias_partition_rejects_missing_gold_group_cpu() {
    JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],
        vec![true,false,false,false,false,true,false,false,false,false],2,&Device::ndarray());
}
#[test]
#[should_panic(expected="joint event weights must be positive and finite")]
fn intrinsic_alias_partition_preserves_omitted_zero_weight_contract_cpu() {
    JointGoldEvents::from_host_weighted(vec![0],vec![0;5],vec![0],
        vec![true,false,false,false,false],1,vec![0.0],&Device::ndarray());
}

#[cfg(feature="cuda")]
#[derive(Clone,serde::Serialize)]
struct AliasBenchmarkShape {
    groups:usize,alias_rows:usize,width:usize,states:usize,root_states:usize,
    group_rows_min:usize,group_rows_max:usize,
    old_reverse_scatter_elements:u64,old_reverse_logadd_elements:u64,partition_reverse_parent_elements:u64,
}
#[cfg(feature="cuda")]
fn alias_benchmark_shape(record:&serde_json::Value)->AliasBenchmarkShape {
    let counts:Vec<(String,u64)>=serde_json::from_value(record["counts"].clone()).expect("raw phase_counts pairs");
    let count=|name:&str|counts.iter().find(|(key,_)|key==name).unwrap_or_else(||panic!("missing native counter {name}")).1;
    let size=|name:&str|usize::try_from(count(name)).expect("native dimension fits usize");
    let shape=AliasBenchmarkShape {groups:size("groups"),alias_rows:size("alias_rows"),width:size("width"),
        states:size("states"),root_states:size("root_states"),group_rows_min:size("group_rows_min"),group_rows_max:size("group_rows_max"),
        old_reverse_scatter_elements:count("old_reverse_scatter_elements"),old_reverse_logadd_elements:count("old_reverse_logadd_elements"),
        partition_reverse_parent_elements:count("partition_reverse_parent_elements")};
    assert!(shape.groups>0&&shape.alias_rows>0&&shape.width>0&&shape.root_states>0);
    assert_eq!(shape.states,64,"H040 native intrinsic state count");
    assert_eq!(count("channels"),2);
    let parent=[2,shape.alias_rows as u64,shape.width as u64,shape.states as u64].into_iter()
        .try_fold(1u64,|total,size|total.checked_mul(size)).expect("structural parent cells fit u64");
    assert_eq!(shape.partition_reverse_parent_elements,parent);
    assert_eq!(shape.old_reverse_scatter_elements,parent.checked_mul(shape.groups as u64).expect("structural scatter cells fit u64"));
    assert_eq!(shape.old_reverse_logadd_elements,parent.checked_mul((shape.groups-1) as u64).expect("structural fan-in cells fit u64"));
    shape
}
#[cfg(feature="cuda")]
fn alias_benchmark_cases(manifest:&serde_json::Value)->Vec<(&'static str,usize,AliasBenchmarkShape)> {
    assert_eq!(manifest["experiment"].as_str(),Some("H040"));
    let source=manifest["candidate_source"].as_str().expect("candidate_source commit");
    assert!(source.len()==40&&source.bytes().all(|byte|byte.is_ascii_hexdigit()),"full candidate source identity");
    let records=manifest["phase_counts"].as_array().expect("raw candidate native verification phase_counts records");
    let mut shapes=records.iter().enumerate().filter(|(_,record)|
        record["kind"].as_str()==Some("phase_counts")&&record["phase"].as_str()==Some("circuit.logflow.alias_partition"))
        .map(|(ordinal,record)|(ordinal,alias_benchmark_shape(record))).collect::<Vec<_>>();
    assert!(!shapes.is_empty(),"capture native candidate alias counters before running the microbenchmark");
    // The pre-timing selection is by structural scatter work, never measured
    // speed. Input ordinal breaks ties; the median is the lower order statistic.
    shapes.sort_by_key(|(ordinal,shape)|(shape.old_reverse_scatter_elements,*ordinal));
    let maximum=&shapes[shapes.len()-1];let median=&shapes[(shapes.len()-1)/2];
    vec![("maximum_structural_scatter",maximum.0,maximum.1.clone()),
        ("lower_median_structural_scatter",median.0,median.1.clone())]
}
#[cfg(feature="cuda")]
fn alias_benchmark_partition(shape:&AliasBenchmarkShape)->Vec<i64> {
    let (groups,rows,minimum,maximum)=(shape.groups,shape.alias_rows,shape.group_rows_min,shape.group_rows_max);
    assert!(minimum>0&&minimum<=maximum&&maximum<=rows&&groups<=rows,"valid nonempty native partition extrema");
    let mut sizes=vec![minimum;groups];sizes[groups-1]=maximum;
    let base=sizes.iter().sum::<usize>();
    assert!(base<=rows,"native alias count admits both extrema");
    let mut remaining=rows-base;
    if groups>1 {for size in &mut sizes[1..groups-1] {
        let extra=remaining.min(maximum-minimum);*size+=extra;remaining-=extra;
    }}
    assert_eq!(remaining,0,"native alias count admits both extrema without changing dimensions");
    assert_eq!(sizes.iter().copied().min(),Some(minimum));assert_eq!(sizes.iter().copied().max(),Some(maximum));
    // Round-robin only nonempty groups: O(A+G), even for a very skewed maximum.
    // This matches native dimensions/extrema, NOT the unobserved native layout.
    let mut active=(0..groups).collect::<std::collections::VecDeque<_>>();let mut group=Vec::with_capacity(rows);
    while let Some(id)=active.pop_front() {
        group.push(id as i64);sizes[id]-=1;if sizes[id]>0 {active.push_back(id);}
    }
    assert_eq!(group.len(),rows);group
}
#[cfg(feature="cuda")]
fn alias_benchmark_digest(write_input:impl FnOnce(&mut dyn std::io::Write))->String {
    use std::io::Write;
    // Spark's coreutils supplies SHA-256 without adding a production dependency.
    // Hashing/setup subprocesses are strictly outside all measured intervals.
    let mut child=std::process::Command::new("sha256sum").stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped()).spawn().expect("sha256sum for benchmark provenance");
    {
        let mut input=std::io::BufWriter::new(child.stdin.take().expect("digest stdin"));
        write_input(&mut input);input.flush().expect("flush digest input");
    }
    let output=child.wait_with_output().expect("SHA-256 completion");assert!(output.status.success());
    let text=String::from_utf8(output.stdout).expect("SHA-256 ASCII");let digest=text.split_whitespace().next().expect("SHA-256 digest");
    assert!(digest.len()==64&&digest.bytes().all(|byte|byte.is_ascii_hexdigit()));digest.to_owned()
}
#[cfg(feature="cuda")]
fn alias_benchmark_complete((value,adjoints):(LogValue<3>,[Tensor<3>;2]))->[Vec<f32>;4] {
    // Four full host readbacks are the explicit completion boundary in BOTH
    // arms. Timings include these copies and trace teardown, not comparisons.
    [&value.high,&value.low,&adjoints[0],&adjoints[1]].map(|value|value.to_data().try_to_vec_as::<f32>().unwrap())
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA native-counter-shaped operation benchmark; requires DRE_TEST_GPU=1 and DRE_ALIAS_PARTITION_SHAPES JSON"]
fn intrinsic_alias_partition_operation_microbenchmark_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    const WARMUP:usize=2;const REPEATS:usize=3;
    let path=std::env::var_os("DRE_ALIAS_PARTITION_SHAPES").expect("required native shape JSON path; no synthetic-size fallback");
    let manifest_bytes=std::fs::read(&path).expect("read native shape JSON");
    let manifest:serde_json::Value=serde_json::from_slice(&manifest_bytes).expect("native shape JSON");
    // Select BOTH cases before any GPU setup, warmup, or timing.
    let cases=alias_benchmark_cases(&manifest);
    let manifest_digest=alias_benchmark_digest(|input|input.write_all(&manifest_bytes).unwrap());
    let device=dre_core::gpu_device();let f=fixture(&device);
    for (case_index,(selection,ordinal,shape)) in cases.into_iter().enumerate() {
        let (groups,rows,width,states)=(shape.groups,shape.alias_rows,shape.width,shape.states);
        let group=alias_benchmark_partition(&shape);
        let high=(0..rows*width*states).map(|index|-(((index*7)%29) as f32)*0.125).collect::<Vec<_>>();
        let seed_values:[Vec<f32>;2]=std::array::from_fn(|channel|(0..groups*width*states).map(|index|
            if (index+channel)%11==0 {f32::NEG_INFINITY}else{-(((index+channel)%7) as f32)*0.125}).collect());
        let shape_bytes=serde_json::to_vec(&shape).unwrap();
        let shape_digest=alias_benchmark_digest(|input|input.write_all(&shape_bytes).unwrap());
        let record_bytes=serde_json::to_vec(&manifest["phase_counts"][ordinal]).unwrap();
        let record_digest=alias_benchmark_digest(|input|input.write_all(&record_bytes).unwrap());
        let input_digest=alias_benchmark_digest(|input| {
            input.write_all(b"H040/alias-partition-input-v1\0group:i64le\0high:f32le\0low:zero\0adjoint0:f32le\0adjoint1:f32le\0").unwrap();
            input.write_all(&(shape_bytes.len() as u64).to_le_bytes()).unwrap();input.write_all(&shape_bytes).unwrap();
            for value in &group {input.write_all(&value.to_le_bytes()).unwrap();}
            for values in [&high,&seed_values[0],&seed_values[1]] {for value in values {input.write_all(&value.to_le_bytes()).unwrap();}}
        });
        let coordinates=(0..rows).flat_map(|row|[row as i64,0,0,0,0]).collect();
        let known=(0..groups).flat_map(|_|[true,false,false,false,false]).collect();
        let gold=JointGoldEvents::from_host(vec![0;rows],coordinates,group,known,groups,&device);
        let value=LogValue::from_tensor(float(high,[rows,width,states],&device));
        let seeds=seed_values.map(|values|float(values,[groups,width,states],&device));
        let metadata=serde_json::json!({"experiment":"H040","selection":selection,"record_ordinal":ordinal,
            "shape":shape,"shape_sha256":shape_digest,"input_sha256":input_digest,"record_sha256":record_digest,
            "manifest_sha256":manifest_digest,"candidate_source":manifest["candidate_source"],
            "layout":"deterministic_interleaved_matching_native_dimensions_and_extrema_not_native_alias_layout",
            "structural_counts":"both-channel cell totals; not GPU time, allocated bytes, or peak memory",
            "boundary":"host wall through four full f32 output readbacks and trace teardown; not kernel-only",
            "warmup_per_arm":WARMUP,"timed_operations_per_arm":REPEATS,"completion_readbacks_per_operation":4});
        eprintln!("{}",serde_json::json!({"kind":"alias_partition_microbenchmark_case","metadata":metadata}));
        for reference in [true,false] {for _ in 0..WARMUP {
            drop(alias_benchmark_complete(alias_operation(&f.prepared,&gold,value.clone(),seeds.clone(),reference)));
        }}
        let mut results=[None,None];
        for reference in if case_index==1 {[false,true]}else{[true,false]} {
            device.sync().expect("alias microbenchmark pre-timing boundary");
            let started=std::time::Instant::now();let mut output=None;
            for _ in 0..REPEATS {
                output=Some(alias_benchmark_complete(alias_operation(&f.prepared,&gold,value.clone(),seeds.clone(),reference)));
            }
            results[usize::from(reference)]=Some((started.elapsed().as_secs_f64(),output.unwrap()));
        }
        let (candidate_seconds,candidate)=results[0].take().unwrap();let (old_seconds,old)=results[1].take().unwrap();
        // Only completion readbacks were timed. Conversion, comparison, digest
        // generation, JSON selection and reporting are outside BOTH intervals.
        for (candidate,old) in candidate.into_iter().zip(old) {
            let candidate=candidate.into_iter().map(f64::from).collect::<Vec<_>>();let old=old.into_iter().map(f64::from).collect::<Vec<_>>();
            assert_log_values(&candidate,&old,|_|1e-5);
        }
        eprintln!("{}",serde_json::json!({"kind":"alias_partition_microbenchmark","metadata":metadata,
            "old_seconds":old_seconds,"partition_seconds":candidate_seconds}));
    }
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA absent coefficient/full dual-channel equivalence; requires DRE_TEST_GPU=1"]
fn intrinsic_optional_flow_seeds_preserve_channels_scalar_and_invalid_weighted_events_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();let f=fixture(&device);
    let gold=interleaved_event_gold(false,&device);
    let factors=Tensor::zeros([gold.queries().len()],&device);
    let informative=vec![true;gold.groups];
    let zero=Tensor::full([1,1],f32::NEG_INFINITY,&device);
    let active=Tensor::zeros([1,1],&device);
    for (reward_present,penalty_present) in [(true,false),(false,true),(false,false),(true,true)] {
        let reward=if reward_present {&active}else{&zero};
        let penalty=if penalty_present {&active}else{&zero};
        let (expected,reference)=f.prepared.joint_event_log_probability_and_flows(
            &gold,&factors,&informative,Some(reward),Some(penalty));
        let (actual,optimized)=f.prepared.joint_event_log_probability_and_flows(
            &gold,&factors,&informative,reward_present.then_some(reward),penalty_present.then_some(penalty));
        assert_log_values(&host(&actual),&host(&expected),|_|1e-5);
        for (actual,expected) in flow_values(&optimized).iter().zip(flow_values(&reference)) {
            assert_log_values(actual,&expected,|value|5e-5*(1.0+value.abs()));
        }
        let reward=if reward_present {Tensor::zeros([gold.groups],&device)}else{Tensor::full([gold.groups],f32::NEG_INFINITY,&device)};
        let penalty=if penalty_present {Tensor::zeros([gold.groups],&device)}else{Tensor::full([gold.groups],f32::NEG_INFINITY,&device)};
        let (_,reference)=f.prepared.event_log_probability_and_flows(&gold,&factors,&informative,Some(&reward),Some(&penalty));
        let (_,optimized)=f.prepared.event_log_probability_and_flows(&gold,&factors,&informative,
            reward_present.then_some(&reward),penalty_present.then_some(&penalty));
        for (actual,expected) in flow_values(&optimized).iter().zip(flow_values(&reference)) {
            assert_log_values(actual,&expected,|value|5e-5*(1.0+value.abs()));
        }
    }
    let impossible=Tensor::full([gold.queries().len()],f32::NEG_INFINITY,&device);
    for (reward,penalty) in [(Some(&active),None),(None,Some(&active))] {
        let (_,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&impossible,&informative,reward,penalty);
        assert!(flow_values(&flows).iter().flatten().all(|value|value.is_nan()));
    }
    let (_,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&impossible,&informative,None,None);
    assert!(flow_values(&flows).iter().flatten().all(|&value|value==f64::NEG_INFINITY));
    // Optional coefficient metadata never detaches or replaces the scalar.
    let (scalar,_)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&informative,None,None);
    let gradients=scalar.sum().backward();
    assert!(f.prepared.root.document_logits.grad(&gradients).is_some());
}
