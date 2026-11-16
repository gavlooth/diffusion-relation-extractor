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
#[test]
fn intrinsic_dual_flow_fp64_channels_root_gates_four_uses_cpu() {channels(&Device::ndarray());}
#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_fp64_channels_root_gates_four_uses_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));channels(&dre_core::gpu_device());
}
fn rare_counts(device:&Device) {
    let message=LogValue::from_tensor(Tensor::zeros([1,1,2],device));let emission=message.clone();
    let transition=LogValue::from_tensor(tensor(vec![0.0,-1000.0,-1000.0,0.0],[1,2,2],device));
    let normalizer=LogValue::from_tensor(Tensor::zeros([1,2,1],device));let output=message.clone();
    let (input,edges)=reverse(message,emission,int(vec![0],[1],device),transition,normalizer,output,Tensor::zeros([1,1,2],device));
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
    let mut f=fixture(&device);let root=f.prepared.root.clone().weighted(&[None,None,None,None,None],0);
    let inventory=SuppliedSpans {spans:vec![vec![vec![[0,0,0,1],[1,1,0,1]]]],
        role_log_factors:std::array::from_fn(|role|tensor(vec![-0.2-role as f64*0.1,-0.7,-0.4,-0.3],[1,Q,2],&device)),no_relation:0};
    let zero=Tensor::full([1,1],f32::NEG_INFINITY,&device);let reward=Tensor::zeros([1,1],&device);
    for supplied in [false,true] {
        let root=root.with_supplied_spans(supplied.then_some(inventory.clone()));f.prepared=root.prepared(&CircuitEvidence::empty(1,Q,&device));
        // Duplicate aliases are canonicalized on known coordinates. Unknown
        // endpoints are not active positive NONE, and EMPTY retains its chain.
        let gold=JointGoldEvents::from_host(vec![0,0,0,1],vec![1,0,0,0,0,1,9,8,7,6,0,0,0,0,0,1,0,0,0,0],
            vec![0,0,0,1],vec![true,false,false,false,false,true,false,false,false,false],2,&device);
        let factors=Tensor::zeros([gold.queries().len()],&device);
        let (logp,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true,true],&reward,&zero);
        compare_frozen_normalizer_channels(&root,&f.prepared,&gold,&factors,&flows);
        let gradients=logp.clone().sum().backward();
        assert!(host(&logp).iter().all(|x|x.is_finite()));
        for values in [host(&flows.initial_positive),host(&flows.initial_negative),host(&flows.transition_positive),host(&flows.transition_negative)] {
            assert!(values.iter().all(|x|x.is_finite()||*x==f64::NEG_INFINITY));
        }
        // Neural leaves/root/gates remain on the original signed AD graph.
        assert!(root.document_logits.grad(&gradients).is_some());assert!(root.delta.grad(&gradients).is_some());
        let (_,identity)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[false,false],&reward,&zero);
        assert!(host(&identity.initial_positive).into_iter().chain(host(&identity.initial_negative))
            .chain(host(&identity.transition_positive)).chain(host(&identity.transition_negative)).all(|x|x==f64::NEG_INFINITY));
        let empty=JointGoldEvents::from_host(vec![],vec![],vec![],vec![],0,&device);
        let (_,eventless)=f.prepared.joint_event_log_probability_and_flows(&empty,&Tensor::zeros([0],&device),&[],&reward,&zero);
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
#[test]
fn intrinsic_dual_flow_fp64_supplied_choices_empty_and_reused_suffix_cpu() {supplied_empty_channels(&Device::ndarray());}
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
    let (logp,flows)=f.prepared.joint_event_log_probability_and_flows(&gold,&factors,&[true],&reward,&penalty);
    assert_eq!(host(&logp),vec![0.0]);
    assert!(host(&flows.initial_positive).into_iter().chain(host(&flows.initial_negative))
        .chain(host(&flows.transition_positive)).chain(host(&flows.transition_negative)).all(|x|x==f64::NEG_INFINITY));
    let (_,independent)=f.prepared.event_log_probability_and_flows(&gold,&factors,&[true],
        &reward.reshape([1]),&penalty.reshape([1]));
    assert!(host(&independent.initial_positive).into_iter().chain(host(&independent.initial_negative))
        .chain(host(&independent.transition_positive)).chain(host(&independent.transition_negative)).all(|x|x==f64::NEG_INFINITY));
}
