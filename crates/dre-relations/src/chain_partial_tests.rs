//! Partial-label checked-negative events, without subsequence or suffix assumptions.
use burn::prelude::*;
use crate::chain_circuit::*;
use crate::chain_oracle::Toy;
fn host<const D:usize>(x:Tensor<D>)->Vec<f64>{x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn set(relations:&[usize],subjects:&[[usize;2]],objects:&[[usize;2]])->TupleSet {TupleSet {relations:relations.to_vec(),subjects:subjects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect(),objects:objects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect()}}
#[test]
fn checked_negative_unions_and_fixed_slots_match_enumeration(){
    for soft in [false,true] {
        let toy=Toy::random(981,2,2,2,3,2,soft);let call=toy.call(&Device::ndarray());let hidden=ChainEvidence::hidden(2);
        let mut evidence=hidden.clone();evidence.absent=vec![set(&[1],&[[0,1],[1,0]],&[[0,0]]),set(&[1,2],&[[1,0]],&[[0,0],[1,1]])];
        let mut target=evidence.clone();target.fields[0][0]=FieldEvidence::Values(vec![0]);target.fields[1][0]=FieldEvidence::Values(vec![1]);
        for event in [evidence.clone(),target.clone()] {let expected=toy.log_mass(&event,&event);let actual=host(call.log_evidence(&[event]))[0];assert!((actual-expected).abs()<3e-5,"{actual} vs {expected}");}
        let actual=host(call.event_nll(&[target.clone()],&[evidence.clone()]))[0];
        let expected=toy.log_mass(&evidence,&evidence)-toy.log_mass(&target,&evidence);assert!((actual-expected).abs()<3e-5);
        let mut duplicated=evidence.clone();duplicated.absent.extend(evidence.absent.clone());
        assert!((host(call.log_evidence(&[duplicated]))[0]-host(call.log_evidence(&[evidence]))[0]).abs()<3e-5);
    }
}
#[test]
fn negative_mass_near_one_keeps_nonnegative_finite_flows(){
    let mut toy=Toy::random(982,2,2,1,2,2,false);
    for slot in 0..2 {toy.potential[0][slot]=vec![-14.0,14.0];for field in 1..5 {toy.potential[field][slot]=vec![14.0,-14.0];}}
    let call=toy.call(&Device::ndarray());let hidden=ChainEvidence::hidden(2);let mut target=hidden.clone();target.absent=vec![set(&[1],&[[0,0]],&[[0,0]])];
    let actual=host(call.log_evidence(&[target.clone()]))[0];let expected=toy.log_mass(&target,&target);assert!((actual-expected).abs()<1e-4,"{actual} vs {expected}");
    let flows=call.flows(&[target],&[hidden],&[1.0]);
    for f in [flows.positive,flows.negative] {assert!(host(f.initial).into_iter().chain(host(f.transition)).all(|x|x.is_finite()&&x>=0.0));}
}
#[test]
fn generic_checked_negative_marginals_and_samples_match_enumeration(){
    let toy=Toy::random(983,2,2,2,3,2,false);let call=toy.call(&Device::ndarray());let mut evidence=ChainEvidence::hidden(2);
    evidence.absent=vec![set(&[1],&[[0,0]],&[[0,0]]),set(&[2],&[[1,1]],&[[1,1]])];
    let z=toy.log_mass(&evidence,&evidence).exp();let marginal=host(call.marginals(&[evidence.clone()]).relation);
    for slot in 0..2 {for relation in 0..3 {let expected=toy.sequences().iter().filter(|s|Toy::contains(&evidence,s)&&s[slot][0]==relation).map(|s|toy.probability(s)/z).sum::<f64>();assert!((marginal[slot*3+relation]-expected).abs()<3e-5);}}
    let pass=call.condition_pass(&[evidence.clone()]);let mut histogram=[0usize;3];
    for seed in 0..1024 {let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));assert!(Toy::contains(&evidence,&draw.documents[0].facts));histogram[draw.documents[0].facts[0][0]]+=1;}
    for relation in 0..3 {assert!((histogram[relation] as f64/1024.0-marginal[relation]).abs()<0.08);}
}
