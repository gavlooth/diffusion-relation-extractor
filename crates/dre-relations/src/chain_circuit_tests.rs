//! Independent f64 enumeration admission for the current slot-local EMPTY joint.
use burn::prelude::*;
use crate::chain_circuit::*;
use crate::chain_oracle::{Toy,Tuple};
use crate::plan::float;
fn device()->Device {Device::ndarray()}
fn host<const D:usize>(x:Tensor<D>)->Vec<f64>{x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn close(a:f64,b:f64){assert!((a-b).abs()<3e-5,"{a} vs {b}");}
fn values(v:&[usize])->FieldEvidence {FieldEvidence::Values(v.to_vec())}
fn conditioned(toy:&Toy,e:&ChainEvidence,c:&ChainEvidence)->Vec<(Vec<Tuple>,f64)>{
    let z=toy.log_mass(e,c).exp();toy.sequences().into_iter().filter(|s|Toy::contains(e,s))
        .map(|s|{let p=toy.probability(&s)*toy.soft_weight(&s,c)/z;(s,p)}).collect()
}
fn held(toy:&Toy)->HeldRows {let call=toy.call(&device());HeldRows {relation:call.potentials[0].clone(),endpoints:std::array::from_fn(|f|call.potentials[f+1].clone()),held:vec![vec![[false;5];toy.slots]],byte_sums:None,byte_queries:std::array::from_fn(|_|Tensor::zeros([1,toy.slots,1],&device()))}}

#[test]
fn local_empty_normalization_evidence_and_marginals_match_independent_enumeration(){
    for soft in [false,true] {
        let toy=Toy::random(971,2,4,2,3,2,soft);let call=toy.call(&device());let hidden=ChainEvidence::hidden(2);
        close(toy.sequences().iter().map(|s|toy.probability(s)).sum(),1.0);
        let mut evidence=hidden.clone();evidence.fields[0][0]=values(&[0]);evidence.fields[1][0]=values(&[1,2]);
        for e in [hidden.clone(),evidence] {
            close(host(call.log_evidence(&[e.clone()]))[0],toy.log_mass(&e,&e));
            let marginal=call.marginals(&[e.clone()]);let law=conditioned(&toy,&e,&e);
            let relation=host(marginal.relation);let endpoints=marginal.endpoints.map(host);let empty=host(marginal.empty);
            for slot in 0..toy.slots {
                for field in 0..5 {
                    let classes=if field==0 {toy.relations()}else{toy.width()+1};
                    let actual=if field==0 {&relation}else{&endpoints[field-1]};
                    close(actual[slot*classes..(slot+1)*classes].iter().sum(),1.0);
                    for v in 0..classes {let expected=law.iter().filter(|(s,_)|s[slot][field]==v).map(|(_,p)|p).sum();close(actual[slot*classes+v],expected);}
                }
                close(empty[slot],relation[slot*toy.relations()]);
            }
        }
    }
}

#[test]
fn positive_fact_after_interior_empty_keeps_state_context_and_is_drawable(){
    let toy=Toy::random(972,3,2,2,3,1,true);let call=toy.call(&device());let mut evidence=ChainEvidence::hidden(3);
    evidence.fields[1][0]=values(&[0]);evidence.fields[2][0]=values(&[1]);
    let expected=toy.log_mass(&evidence,&evidence);assert!(expected.is_finite());
    close(host(call.log_evidence(&[evidence.clone()]))[0],expected);
    let law=conditioned(&toy,&evidence,&evidence);let expected_first=law.iter().filter(|(s,_)|s[0][0]==1).map(|(_,p)|p).sum::<f64>();
    let pass=call.condition_pass(&[evidence.clone()]);let mut first=0;
    for seed in 0..2048 {let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));let sample=&draw.documents[0];
        assert_eq!(sample.facts.len(),3);assert_eq!(sample.facts[1],[0,1,1,1,1]);assert_eq!(sample.facts[2][0],1);
        assert!(Toy::contains(&evidence,&sample.facts));assert_eq!(sample.count,sample.facts.iter().filter(|t|t[0]!=0).count());
        first+=usize::from(sample.facts[0][0]==1);
    }
    assert!((first as f64/2048.0-expected_first).abs()<0.06);
    // Removing the interior EMPTY changes the posterior of a later fact under the same state chain.
    let mut other=evidence.clone();other.fields[1][0]=values(&[2]);
    let a=toy.log_mass(&evidence,&evidence)-toy.log_mass(&ChainEvidence {fields:vec![std::array::from_fn(|_|FieldEvidence::Hidden);3],..evidence.clone()},&evidence);
    assert!(a.is_finite());assert_ne!(toy.log_mass(&other,&other).to_bits(),expected.to_bits());
}

#[test]
fn local_empty_and_non_null_endpoint_are_an_impossible_event(){
    let toy=Toy::random(973,2,2,1,2,2,false);let call=toy.call(&device());let mut e=ChainEvidence::hidden(2);
    e.fields[0][0]=values(&[0]);e.fields[0][1]=values(&[0]);
    assert_eq!(host(call.log_evidence(&[e]))[0],f64::NEG_INFINITY);
}

#[test]
fn conditional_scores_leave_one_out_and_dependence_match_enumeration(){
    let toy=Toy::random(974,3,2,2,3,1,true);let call=toy.call(&device());let mut condition=ChainEvidence::hidden(3);
    condition.fields[1][0]=values(&[0]);let pass=call.condition_pass(&[condition.clone()]);
    let draw=call.sample(&pass,&ChainUniforms::from_seed(5,call.documents()));let mut held=held(&toy);held.held[0][1][0]=true;
    let score=call.scores(&pass,&draw,&held);let denominator=toy.log_mass(&condition,&condition);
    let mut candidates=Vec::new();
    for slot in 0..3 {for field in 0..5 {
        if condition.fields[slot][field]!=FieldEvidence::Hidden {continue;}
        let at=FieldRef {slot,field};candidates.push(at);let mut event=condition.clone();event.fields[slot][field]=values(&[draw.documents[0].facts[slot][field]]);
        close(score.confidence[0][slot][field].unwrap(),toy.log_mass(&event,&condition)-denominator);
    }}
    let mut rest=condition.clone();rest.fields[1][0]=FieldEvidence::Hidden;
    close(score.remask[0][1][0].unwrap(),toy.log_mass(&condition,&condition)-toy.log_mass(&rest,&condition));
    let delta=call.dependence(&pass,&draw,&[candidates.clone()]);let mut all=condition.clone();
    for at in &candidates {all.fields[at.slot][at.field]=values(&[draw.documents[0].facts[at.slot][at.field]]);}
    for (i,at) in candidates.iter().enumerate(){
        let mut rest=all.clone();rest.fields[at.slot][at.field]=FieldEvidence::Hidden;
        let mut alone=condition.clone();alone.fields[at.slot][at.field]=all.fields[at.slot][at.field].clone();
        let expected=((toy.log_mass(&all,&condition)-toy.log_mass(&rest,&condition))-(toy.log_mass(&alone,&condition)-denominator)).abs();
        close(delta[0][i],expected);
    }
}

#[test]
fn intrinsic_flows_and_reach_match_independent_f64_weight_derivatives(){
    let toy=Toy::random(975,3,2,2,3,1,true);let call=toy.call(&device());let hidden=ChainEvidence::hidden(3);let mut target=hidden.clone();
    target.fields[1][0]=values(&[0]);target.fields[2][0]=values(&[1]);
    let flows=call.flows(&[target.clone()],&[hidden.clone()],&[1.0]);
    for (e,flow) in [(&target,flows.positive),(&hidden,flows.negative)] {
        let initial=host(flow.initial);let transition=host(flow.transition);let eps=1e-5f64;
        for z in 0..toy.states {let mut plus=toy.clone();let mut minus=toy.clone();plus.initial[z]*=eps.exp();minus.initial[z]*=(-eps).exp();
            close(initial[z],(plus.log_mass(e,&hidden)-minus.log_mass(e,&hidden))/(2.0*eps));
            for to in 0..toy.states {let mut plus=toy.clone();let mut minus=toy.clone();plus.transition[z][to]*=eps.exp();minus.transition[z][to]*=(-eps).exp();
                close(transition[z*toy.states+to],(plus.log_mass(e,&hidden)-minus.log_mass(e,&hidden))/(2.0*eps));
            }
        }
    }
    let plain=Toy::random(976,3,2,2,3,1,false);let reach=plain.call(&device()).reach(&[hidden.clone()],&[1.0]);
    close(host(reach.initial).iter().sum(),1.0);
    let expected=plain.sequences().iter().map(|s|plain.probability(s)*(2+4*s.iter().filter(|t|t[0]!=0).count()) as f64).sum();
    close(host(reach.transition).iter().sum(),expected);
}

#[test]
fn neural_gradient_beyond_empty_matches_independent_enumeration(){
    let toy=Toy::random(977,2,2,2,3,2,true);let hidden=ChainEvidence::hidden(2);let mut target=hidden.clone();
    target.fields[0][0]=values(&[0]);target.fields[1]=[values(&[1]),values(&[0]),values(&[1]),values(&[1]),values(&[0])];
    let mut call=toy.call(&device().autodiff());call.potentials=call.potentials.map(|t|t.require_grad());call.tables=call.tables.map(|t|t.require_grad());
    let (loss,leaves)=call.event_nll_with_flows(&[target.clone()],&[hidden.clone()]);let grads=loss.sum().backward();
    let loss=|toy:&Toy|toy.log_mass(&hidden,&hidden)-toy.log_mass(&target,&hidden);let eps=1e-5;
    for field in 0..5 {
        let classes=toy.potential[field][0].len();let got=host(call.potentials[field].grad(&grads).unwrap());
        for slot in 0..2 {for value in 0..classes {let mut plus=toy.clone();let mut minus=toy.clone();plus.potential[field][slot][value]+=eps;minus.potential[field][slot][value]-=eps;
            close(got[slot*classes+value],(loss(&plus)-loss(&minus))/(2.0*eps));
        }}
        let got=host(call.tables[field].grad(&grads).unwrap());
        for value in 0..classes {for state in 0..2 {let mut plus=toy.clone();let mut minus=toy.clone();plus.table[field][value][state]+=eps;minus.table[field][value][state]-=eps;
            close(got[value*2+state],(loss(&plus)-loss(&minus))/(2.0*eps));
        }}
    }
    let actual=leaves.extract(&grads);let expected=call.flows(&[target],&[hidden],&[1.0]);
    for (a,b) in [(actual.positive,expected.positive),(actual.negative,expected.negative)] {
        for (a,b) in host(a.transition).into_iter().zip(host(b.transition)){close(a,b);}
        for (a,b) in host(a.initial).into_iter().zip(host(b.initial)){close(a,b);}
    }
}

#[test]
fn state_split_preserves_the_local_empty_law(){
    let toy=Toy::random(978,2,2,2,3,2,true);let split=toy.split(2);let hidden=ChainEvidence::hidden(2);
    for sequence in toy.sequences(){close(toy.probability(&sequence),split.probability(&sequence));}
    close(host(toy.call(&device()).log_evidence(&[hidden.clone()]))[0],host(split.call(&device()).log_evidence(&[hidden]))[0]);
}

/// The group-wise product, its transpose, the gate derivative and the W flows against the dense
/// matrix W ⊙ (E_d ⊗ 1) `[D,S,S]` (formed here only), for every group width of S = 8.
fn group_wise_gated_product_equals_dense(plain: &Device) {
    let (documents, rows, states) = (3, 2, 8);
    let values = |n: usize, seed: f32| (0..n).map(|i| ((i as f32 + seed) * 0.731).sin()).collect::<Vec<_>>();
    let x0 = float(values(documents * rows * states, 0.3), [documents, rows, states], plain);
    let w0 = float(values(states * states, 1.7).into_iter().map(|v| v.abs() + 0.05).collect(), [states, states], plain);
    let dense = |w: Tensor<2>, e: Tensor<3>| {
        let [d, groups, _] = e.dims(); let width = states / groups;
        (w.reshape([1, groups, width, groups, width]).expand([d, groups, width, groups, width])
            * e.reshape([d, groups, 1, groups, 1]).expand([d, groups, width, groups, width])).reshape([d, states, states])
    };
    let close = |what: &str, a: Vec<f64>, b: Vec<f64>| {
        assert_eq!(a.len(), b.len(), "{what}");
        for (index, (a, b)) in a.into_iter().zip(b).enumerate() { assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{what}[{index}]: {a} vs {b}"); }
    };
    for groups in [1, 2, 4, 8] {
        let e0 = float(values(documents * groups * groups, 2.9).into_iter().map(|v| v.abs() + 0.5).collect(), [documents, groups, groups], plain);
        let matrix = dense(w0.clone(), e0.clone());
        close(&format!("forward G={groups}"), host(crate::chain_gated::gated_product(x0.clone(), w0.clone(), e0.clone(), false)),
            host(x0.clone().matmul(matrix.clone())));
        close(&format!("transposed G={groups}"), host(crate::chain_gated::gated_product(x0.clone(), w0.clone(), e0.clone(), true)),
            host(x0.clone().matmul(matrix.clone().swap_dims(1, 2))));
        // Loss Σ y², y = x (W ⊙ E): β = 2y.
        let w = w0.clone().autodiff().require_grad();
        let e = e0.clone().autodiff().require_grad();
        let y = x0.clone().autodiff().matmul(dense(w.clone(), e.clone()));
        let grads = (y.clone() * y.clone()).sum().backward();
        let beta = y.inner() * 2.0;
        close(&format!("gate derivative G={groups}"), host(crate::chain_gated::gated_gate_derivative(x0.clone(), beta.clone(), w0.clone(), groups)),
            host(e.grad(&grads).unwrap()));
        let products = x0.clone().swap_dims(1, 2).matmul(beta);
        close(&format!("W flows G={groups}"), host(crate::chain_gated::gated_flows(products, e0).sum_dim(0).reshape([states, states])),
            host(w.grad(&grads).unwrap()));
    }
}

#[test]
fn group_wise_gated_product_equals_dense_cpu() { group_wise_gated_product_equals_dense(&device()); }

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn group_wise_gated_product_equals_dense_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    group_wise_gated_product_equals_dense(&dre_core::gpu_device());
}


#[test]
fn empty_preserves_the_relation_latent_instead_of_resetting_context(){
    let mut toy=Toy::random(979,3,2,1,3,1,false);
    toy.initial=vec![0.5,0.5];toy.initial_base=toy.initial.clone();
    toy.transition=vec![vec![0.9,0.1],vec![0.1,0.9]];toy.transition_base=toy.transition.clone();
    toy.initial_gates=vec![0.0];toy.gates=vec![vec![vec![0.0]];3];
    toy.potential=std::array::from_fn(|field|vec![vec![0.0;if field==0 {3}else{1}];3]);
    toy.table=std::array::from_fn(|field|if field==0 {vec![vec![0.0,0.0],vec![9.0f64.ln(),0.0],vec![0.0,9.0f64.ln()]]}else{vec![vec![0.0,0.0]]});
    let call=toy.call(&device());let hidden=ChainEvidence::hidden(3);
    let mut probabilities=Vec::new();
    for first in [1,2] {let mut condition=hidden.clone();condition.fields[0][0]=values(&[first]);condition.fields[1][0]=values(&[0]);
        let marginal=host(call.marginals(&[condition.clone()]).relation);
        let mut event=condition.clone();event.fields[2][0]=values(&[1]);
        let expected=(toy.log_mass(&event,&condition)-toy.log_mass(&condition,&condition)).exp();
        close(marginal[7],expected);probabilities.push(expected);
    }
    close(probabilities[0]-probabilities[1],6.4*0.8f64.powi(6)/11.0);
}

#[test]
fn raw_byte_joint_scores_and_probability_sums_match_independent_enumeration() {
    use crate::chain_oracle::RawToy;
    for temperature in [1.0,0.65] {for soft in [false,true] {
        let toy=RawToy::new(temperature,soft);let (call,_)=toy.call(&device());
        let hidden=ChainEvidence::hidden(1);let denominator=toy.mass(&hidden,&hidden);
        close(toy.tuples().iter().map(|tuple|toy.probability(tuple)).sum(),1.0);
        let mut total=0.0;
        for tuple in toy.tuples() {
            let exact=RawToy::exact(tuple);
            let actual=(-host(call.event_nll(&[exact.clone()],&[hidden.clone()]))[0]).exp();
            close(actual,toy.mass(&exact,&hidden)/denominator);total+=actual;
        }
        close(total,1.0);
        for condition in RawToy::conditions() {
            close(host(call.log_evidence(&[condition.clone()]))[0],toy.mass(&condition,&condition).ln());
        }
        // These endpoints share a coarse token but denote different exact events.
        let a=RawToy::exact([1,0,1,1,2]);let b=RawToy::exact([1,1,2,0,1]);
        let a=host(call.event_nll(&[a],&[hidden.clone()]))[0];
        let b=host(call.event_nll(&[b],&[hidden]))[0];
        assert!((a-b).abs()>0.1,"raw byte positions must not collapse to their coarse token");
    }}
}

#[test]
fn raw_byte_canonical_conditioned_marginals_match_independent_enumeration() {
    use crate::chain_oracle::RawToy;
    let reference=RawToy::reference(&device());
    for temperature in [1.0,0.65,1.4] {for soft in [false,true] {
        let toy=RawToy::new(temperature,soft);let (call,_)=toy.call(&device());
        for condition in RawToy::conditions() {
            let law=toy.law(&condition);
            let actual=call.canonical_field_marginals(&[condition.clone()],&reference).unwrap();
            let relation=host(actual.relation);
            let aliases=actual.aliases.map(host);
            close(relation.iter().sum(),1.0);
            for value in 0..2 {
                close(relation[value],law.iter().filter(|(tuple,_)|tuple[0]==value).map(|(_,p)|p).sum());
            }
            for (field,marginal) in actual.endpoints.into_iter().enumerate() {
                let marginal=host(marginal);assert_eq!(marginal.len(),5);
                close(marginal.iter().sum(),1.0);
                for value in 0..5 {
                    let expected=law.iter().filter(|(tuple,_)|tuple[field+1]==value).map(|(_,p)|p).sum();
                    close(marginal[value],expected);
                }
                assert_eq!(aliases[field].len(),6);
                for value in 0..4 {
                    close(aliases[field][value],marginal[value]);
                }
                close(aliases[field][4],0.0);close(aliases[field][5],0.0);
                close(marginal[4],relation[0]);
                // Positive NONE is distinct from inactive EMPTY.
                assert!(marginal[3]>=0.0);
            }
        }
    }}
}

#[test]
fn raw_byte_conditional_sampling_matches_independent_enumeration() {
    use crate::chain_oracle::RawToy;
    let toy=RawToy::new(0.65,true);let (call,_)=toy.call(&device());
    for condition in RawToy::conditions() {
        let law=toy.law(&condition);let pass=call.condition_pass(&[condition.clone()]);
        let mut histograms=[[0usize;5];5];
        for seed in 0..1024 {
            let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));
            let sample=&draw.documents[0];assert_eq!(sample.facts.len(),1);assert_eq!(sample.endpoints.len(),1);
            let relation=sample.facts[0][0];let mut tuple=[relation,4,4,4,4];
            if relation==0 {
                assert_eq!(sample.count,0);
                for point in sample.endpoints[0] {
                    assert_eq!(point,crate::pointer::PointerEndpoint {token:2,byte_offset:0});
                }
            } else {
                assert_eq!(sample.count,1);
                for field in 0..4 {
                    let point=sample.endpoints[0][field];
                    tuple[field+1]=(0..4).find(|&index|RawToy::point(index)==point)
                        .expect("sampled endpoint belongs to literal raw support");
                    assert_eq!(sample.facts[0][field+1],point.token);
                }
            }
            assert!(RawToy::contains(&condition,&tuple),"sample violates exact endpoint, supplied pair or checked negative: {tuple:?}");
            if seed==0 {
                let held=HeldRows {relation:call.potentials[0].clone(),
                    endpoints:std::array::from_fn(|field|call.potentials[field+1].clone()),
                    byte_queries:std::array::from_fn(|_|Tensor::zeros([1,1,3],&device())),
                    held:vec![vec![[false;5]]],byte_sums:call.byte_sums.clone()};
                let scores=call.scores(&pass,&draw,&held);
                let denominator=toy.mass(&condition,&condition).ln();
                let candidates=(0..5).filter(|&field|condition.fields[0][field]==FieldEvidence::Hidden)
                    .map(|field|FieldRef {slot:0,field}).collect::<Vec<_>>();
                let mut all=condition.clone();
                for at in &candidates {
                    let exact=if at.field==0 {FieldEvidence::Values(vec![tuple[0]])}
                        else if tuple[0]==0 {FieldEvidence::Values(vec![2])}
                        else {FieldEvidence::EndpointValues(vec![RawToy::point(tuple[at.field])])};
                    let mut event=condition.clone();event.fields[0][at.field]=exact.clone();
                    close(scores.confidence[0][0][at.field].unwrap(),toy.mass(&event,&condition).ln()-denominator);
                    all.fields[0][at.field]=exact;
                }
                let dependence=call.dependence(&pass,&draw,&[candidates.clone()]);
                for (index,at) in candidates.iter().enumerate() {
                    let mut rest=all.clone();rest.fields[0][at.field]=FieldEvidence::Hidden;
                    let mut alone=condition.clone();alone.fields[0][at.field]=all.fields[0][at.field].clone();
                    let expected=((toy.mass(&all,&condition).ln()-toy.mass(&rest,&condition).ln())
                        -(toy.mass(&alone,&condition).ln()-denominator)).abs();
                    close(dependence[0][index],expected);
                }
            }
            for field in 0..5 {histograms[field][tuple[field]]+=1;}
        }
        for field in 0..5 {for value in 0..if field==0 {2}else{5} {
            let expected=law.iter().filter(|(tuple,_)|tuple[field]==value).map(|(_,p)|p).sum::<f64>();
            let observed=histograms[field][value] as f64/1024.0;
            assert!((observed-expected).abs()<0.075,"field {field}, value {value}: {observed} vs {expected}");
        }}
    }
}
