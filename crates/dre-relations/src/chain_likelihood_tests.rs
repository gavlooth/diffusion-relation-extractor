//! Likelihood gradients against central differences on mixed-length documents,
//! local EMPTY, partial labels, supplied mentions and soft evidence. The raw-byte
//! cases use independent f64 enumeration, including distinct byte endpoints inside
//! one coarse token.
use burn::prelude::*;
use burn::tensor::Gradients;

use crate::chain_circuit::*;
use crate::chain_oracle::Toy;
use crate::plan::float;

#[allow(deprecated)]
fn device() -> Device { Device::ndarray() }

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn values(values: &[usize]) -> FieldEvidence { FieldEvidence::Values(values.to_vec()) }

fn set(relations: &[usize], subjects: &[[usize; 2]], objects: &[[usize; 2]]) -> TupleSet {
    TupleSet { relations: relations.to_vec(), subjects: subjects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect(), objects: objects.iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect() }
}

/// (target, condition) per document.
fn cases() -> Vec<(ChainEvidence, ChainEvidence)> {
    let hidden = ChainEvidence::hidden(3);
    let mut out = Vec::new();
    // Revealed fields.
    let mut condition = hidden.clone();
    condition.fields[0][0] = values(&[1]);
    condition.fields[1][3] = values(&[0, 1]);
    let mut target = hidden.clone();
    target.fields[0][1] = values(&[0]);
    target.fields[1][0] = values(&[2]);
    out.push((target, condition));
    // Partial labels and overlapping checked-negative sets.
    let mut condition = hidden.clone();
    condition.absent = vec![set(&[1], &[[0, 1], [1, 1]], &[[0, 0]]), set(&[2], &[[1, 0]], &[[1, 1], [0, 1]])];
    condition.fields[1][0] = values(&[1, 2]);
    let mut target = condition.clone();
    target.fields[1] = [values(&[1, 2]), values(&[0]), values(&[1]), values(&[1]), values(&[0])];
    out.push((target, condition));
    // Supplied mentions with an absent set.
    let mut condition = hidden.clone();
    condition.supplied_endpoint_mentions = Some(vec![[0,0],[0,1],[1,1]].into_iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect());
    condition.absent = vec![set(&[1], &[[0, 1]], &[[1, 1]])];
    let mut target = condition.clone();
    target.fields[0][1] = values(&[0]);
    target.fields[2][0] = values(&[1]);
    out.push((target, condition));
    // An interior EMPTY followed by a positive relation.
    let mut target = hidden.clone();
    target.fields[1][0] = values(&[0]);
    target.fields[2][0] = values(&[1]);
    out.push((target, hidden));
    out
}

/// Every tensor of the call as a gradient leaf.
fn leaves(call: &mut ChainCall) {
    call.potentials = call.potentials.clone().map(|t| t.require_grad());
    other_leaves(call);
}
fn other_leaves(call:&mut ChainCall) {
    call.tables = call.tables.clone().map(|t| t.require_grad());
    call.gates = call.gates.clone().require_grad();
    call.initial_gates = call.initial_gates.clone().require_grad();
    if let Some(v) = call.virtual_evidence.as_mut() {
        v.values = v.values.clone().map(|t| t.require_grad());
        if let Some(factors)=v.byte_factors.as_mut() {
            let dense=factors.dense_mut();
            *dense=dense.clone().map(|t|t.require_grad());
        }
    }
}

/// The tensors of the call that carry a gradient.
#[derive(Debug, Clone, Copy)]
enum Input { Potential(usize), Table(usize), Gates, InitialGates, Soft(usize), ByteSoft(usize) }

fn inputs(call: &ChainCall) -> Vec<Input> {
    let mut out: Vec<Input> = (0..CHAIN_FIELDS).flat_map(|field| [Input::Potential(field), Input::Table(field)]).collect();
    out.extend([Input::Gates, Input::InitialGates]);
    if call.virtual_evidence.is_some() {
        out.extend((0..CHAIN_FIELDS).map(Input::Soft));
        if call.virtual_evidence.as_ref().unwrap().byte_factors.is_some() {
            out.extend((0..4).map(Input::ByteSoft));
        }
    }
    out
}

fn gradient(call: &ChainCall, input: Input, grads: &Gradients) -> Vec<f64> {
    fn one<const D: usize>(t: &Tensor<D>, grads: &Gradients) -> Vec<f64> {
        t.grad(grads).map(host).unwrap_or_else(|| vec![0.0; t.dims().iter().product()])
    }
    let soft = || call.virtual_evidence.as_ref().expect("soft evidence");
    match input {
        Input::Potential(field) => one(&call.potentials[field], grads),
        Input::Table(field) => one(&call.tables[field], grads),
        Input::Gates => one(&call.gates, grads),
        Input::InitialGates => one(&call.initial_gates, grads),
        Input::Soft(field) => one(&soft().values[field], grads),
        Input::ByteSoft(field)=>one(&soft().byte_factors.as_ref().unwrap().dense()[field],grads),
    }
}

/// The plain call with one element of one input moved by `delta`.
fn moved(call: &ChainCall, input: Input, index: usize, delta: f64) -> ChainCall {
    fn shift<const D: usize>(t: &Tensor<D>, index: usize, delta: f64) -> Tensor<D> {
        let mut values: Vec<f32> = host(t.clone()).into_iter().map(|v| v as f32).collect();
        values[index] += delta as f32;
        float(values, t.dims(), &t.device())
    }
    let mut call = call.clone();
    match input {
        Input::Potential(field) => call.potentials[field] = shift(&call.potentials[field], index, delta),
        Input::Table(field) => call.tables[field] = shift(&call.tables[field], index, delta),
        Input::Gates => call.gates = shift(&call.gates, index, delta),
        Input::InitialGates => call.initial_gates = shift(&call.initial_gates, index, delta),
        Input::Soft(field) => { let v = call.virtual_evidence.as_mut().unwrap(); v.values[field] = shift(&v.values[field], index, delta); }
        Input::ByteSoft(field)=>{
            let factors=call.virtual_evidence.as_mut().unwrap().byte_factors.as_mut().unwrap().dense_mut();
            factors[field]=shift(&factors[field],index,delta);
        },
    }
    call
}

/// ψ elements of fields revealed in the condition: their gradient is masked (S2 A.1).
fn masked(call: &ChainCall, input: Input, index: usize, conditions: &[ChainEvidence]) -> bool {
    let Input::Potential(field) = input else { return false };
    let [_, slots, classes] = call.potentials[field].dims();
    let (document, slot) = (index / (slots * classes), index / classes % slots);
    conditions[document].fields.get(slot).is_some_and(|fields| matches!(fields[field], FieldEvidence::Values(_)))
}

/// Every gradient of Σ_d w_d value_d against central differences of the value on the plain device.
fn check(call: &ChainCall, value: &dyn Fn(&ChainCall) -> Tensor<1>, weights: &[f32], conditions: Option<&[ChainEvidence]>, what: &str) {
    let device = call.gates.device();
    let grads = (value(call) * Tensor::<1>::from_floats(weights, &device)).sum().backward();
    let plain = call.without_autodiff();
    let loss = |call: &ChainCall| host(value(call)).iter().zip(weights).map(|(v, &w)| v * f64::from(w)).sum::<f64>();
    let step = 1e-2;
    for input in inputs(call) {
        let got = gradient(call, input, &grads);
        assert!(got.iter().all(|g|g.is_finite()), "{what} {input:?}: finite gradients including structurally zero entries");
        for (index, &g) in got.iter().enumerate() {
            if conditions.is_some_and(|conditions| masked(call, input, index, conditions)) {
                assert_eq!(g, 0.0, "{what} {input:?}[{index}] is masked");
                continue;
            }
            let expected = (loss(&moved(&plain, input, index, step)) - loss(&moved(&plain, input, index, -step))) / (2.0 * step);
            assert!((g - expected).abs() <= 2e-3 + 1e-2 * expected.abs(), "{what} {input:?}[{index}]: {g} vs {expected}");
        }
    }
}

/// (target, condition) for documents of 3, 2, 1 and 2 slots.
fn short_cases() -> Vec<(ChainEvidence, ChainEvidence)> {
    let mut out = vec![cases().swap_remove(0)];
    let mut condition = ChainEvidence::hidden(2);
    condition.absent = vec![set(&[1], &[[0, 1]], &[[0, 0]])];
    let mut target = condition.clone();
    target.fields[0][0] = values(&[2]);
    target.fields[1][0] = values(&[0]);
    out.push((target, condition));
    let mut target = ChainEvidence::hidden(1);
    target.fields[0][1] = values(&[1]);
    out.push((target, ChainEvidence::hidden(1)));
    let mut condition = ChainEvidence::hidden(2);
    condition.supplied_endpoint_mentions = Some(vec![[0,0],[1,1]].into_iter().map(|pair|pair.map(|token|crate::pointer::PointerEndpoint {token,byte_offset:0})).collect());
    let mut target = condition.clone();
    target.fields[1][3] = values(&[1]);
    out.push((target, condition));
    out
}

#[test]
fn likelihood_gradients_match_central_differences() {
    let (targets, conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = cases().into_iter().unzip();
    let joint: Vec<ChainEvidence> = targets.iter().zip(&conditions).map(|(t, c)| conjunction(t, c)).collect();
    let weights = [0.7f32, -1.3, 0.4, 1.1];
    for (seed, soft) in [(81, false), (82, true)] {
        let toy = Toy::random(seed, 3, 4, 2, 3, 2, soft);
        let mut call = toy.call_repeated(&device().autodiff(), targets.len());
        leaves(&mut call);
        check(&call, &|call| call.event_nll(&targets, &conditions), &weights, Some(&conditions), &format!("seed {seed} event"));
        check(&call, &|call| call.log_evidence(&joint), &weights, None, &format!("seed {seed} log evidence"));
        // The event NLL read with its flows has the same gradients.
        let weight = Tensor::<1>::from_floats(weights.as_slice(), &call.gates.device());
        let plain = (call.event_nll(&targets, &conditions) * weight.clone()).sum().backward();
        let (nll, _) = call.event_nll_with_flows(&targets, &conditions);
        let with_flows = (nll * weight).sum().backward();
        for input in inputs(&call) {
            assert_eq!(gradient(&call, input, &with_flows), gradient(&call, input, &plain), "seed {seed} {input:?}");
        }
        // Documents of 3, 2, 1 and 2 slots in one call: their padding slots are never reached.
        let (short_targets, short_conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = short_cases().into_iter().unzip();
        let mut short = call.clone();
        short.counts = short_targets.iter().map(|e| e.fields.len()).collect();
        short.documents = short.counts.iter().enumerate().map(|(row, &n)| ChainDocument { row, source_document:0, slots: (0..n).collect() }).collect();
        check(&short, &|call| call.event_nll(&short_targets, &short_conditions), &weights, Some(&short_conditions),
            &format!("seed {seed} short event"));
    }
}

#[test]
fn raw_byte_likelihood_gradients_match_independent_f64_finite_differences() {
    use crate::chain_oracle::RawToy;
    let epsilon=1e-5;
    for temperature in [1.0,0.65] {for soft in [false,true] {
        let toy=RawToy::new(temperature,soft);
        // A hard endpoint field has a prescribed stop-gradient; use the fully
        // differentiable hidden, pair-constrained and checked-negative programs.
        for condition in RawToy::conditions().into_iter().filter(|event|event.fields[0].iter().all(|field|*field==FieldEvidence::Hidden)) {
            let mut target=RawToy::exact([1,1,2,0,1]);
            target.absent=condition.absent.clone();
            target.supplied_endpoint_mentions=condition.supplied_endpoint_mentions.clone();
            let expected_loss=|toy:&RawToy|toy.tree_mass(&condition,&condition).ln()-toy.tree_mass(&target,&condition).ln();
            let (mut call,byte_logits,potentials)=toy.call_with_potentials(&device().autodiff());
            other_leaves(&mut call);
            let (nll,flow_leaves)=call.event_nll_with_flows(&[target.clone()],&[condition.clone()]);
            let observed=host(nll.clone())[0];
            assert!((observed-expected_loss(&toy)).abs()<3e-5,"byte NLL {observed} vs {}",expected_loss(&toy));
            let grads=nll.sum().backward();
            let close=|actual:f64,expected:f64,what:&str,index:usize| {
                assert!(actual.is_finite()&&(actual-expected).abs()<5e-5,
                    "{what}[{index}] at temperature {temperature}, soft={soft}: {actual} vs {expected}");
            };
            for field in 0..4 {
                let got=host(byte_logits[field].grad(&grads).expect("byte logits participate in exact endpoint likelihood"));
                for byte in 0..3 {
                    let mut plus=toy.clone();let mut minus=toy.clone();
                    plus.byte_logits[field][byte]+=epsilon;minus.byte_logits[field][byte]-=epsilon;
                    close(got[byte],(expected_loss(&plus)-expected_loss(&minus))/(2.0*epsilon),"byte logits",field*3+byte);
                }
                for index in 3..6 {close(got[index],0.0,"NONE/padded byte logits",index);}
            }
            for input in inputs(&call) {
                let got=match input {
                    Input::Potential(field)=>host(potentials[field].grad(&grads).expect("neural potential gradient")),
                    _=>gradient(&call,input,&grads),
                };
                for (index,&actual) in got.iter().enumerate() {
                    let mut plus=toy.clone();let mut minus=toy.clone();
                    match input {
                        Input::Potential(field)=>{
                            plus.toy.potential[field][0][index]+=epsilon;
                            minus.toy.potential[field][0][index]-=epsilon;
                        },
                        Input::Table(field)=>{
                            plus.toy.table[field][index/2][index%2]+=epsilon;
                            minus.toy.table[field][index/2][index%2]-=epsilon;
                        },
                        Input::Gates=>{
                            plus.toy.gates[0][index/2][index%2]+=epsilon;
                            minus.toy.gates[0][index/2][index%2]-=epsilon;
                        },
                        Input::InitialGates=>{
                            plus.toy.initial_gates[index]+=epsilon;
                            minus.toy.initial_gates[index]-=epsilon;
                        },
                        Input::Soft(field)=>{
                            plus.toy.virtual_values.as_mut().unwrap()[field][0][index]+=epsilon;
                            minus.toy.virtual_values.as_mut().unwrap()[field][0][index]-=epsilon;
                        },
                        Input::ByteSoft(field)=>{
                            if index<4 {
                                plus.byte_soft[field][index]+=epsilon;
                                minus.byte_soft[field][index]-=epsilon;
                            }
                        },
                    }
                    close(actual,(expected_loss(&plus)-expected_loss(&minus))/(2.0*epsilon),&format!("{input:?}"),index);
                }
            }
            // Intrinsic flows are f64 log-weight derivatives with their local
            // normalizers held fixed, not answers from another production query.
            let actual=flow_leaves.extract(&grads);
            for (event,flow) in [(&target,actual.positive),(&condition,actual.negative)] {
                let initial=host(flow.initial);let transition=host(flow.transition.sum_dim(0));
                let log_mass=|toy:&RawToy|toy.tree_mass(event,&condition).ln();
                for from in 0..2 {
                    let mut plus=toy.clone();let mut minus=toy.clone();
                    plus.toy.initial[from]*=epsilon.exp();minus.toy.initial[from]*=(-epsilon).exp();
                    close(initial[from],(log_mass(&plus)-log_mass(&minus))/(2.0*epsilon),"initial flows",from);
                    for to in 0..2 {
                        let mut plus=toy.clone();let mut minus=toy.clone();
                        plus.toy.transition[from][to]*=epsilon.exp();minus.toy.transition[from][to]*=(-epsilon).exp();
                        close(transition[from*2+to],(log_mass(&plus)-log_mass(&minus))/(2.0*epsilon),"transition flows",from*2+to);
                    }
                }
            }
            let (mut plain_call,plain_logits,_)=toy.call_with_potentials(&device().autodiff());
            other_leaves(&mut plain_call);
            let plain=plain_call.event_nll(&[target],&[condition]).sum().backward();
            for field in 0..4 {
                let a=host(byte_logits[field].grad(&grads).unwrap());
                let b=host(plain_logits[field].grad(&plain).unwrap());
                for (index,(a,b)) in a.into_iter().zip(b).enumerate() {close(a,b,"event/flow byte gradient parity",index);}
            }
        }
    }}
}

/// The event NLL of the plain call (`without_autodiff`, the value path alone) equals the tracked
/// call's value, which also forms every derivative: the training byte-NLL diagnostic reads the
/// plain path. Token and raw-byte events, soft evidence and γ ≠ 1.
#[test]
fn plain_event_nll_equals_the_tracked_value() {
    use crate::chain_oracle::RawToy;
    let (targets, conditions): (Vec<ChainEvidence>, Vec<ChainEvidence>) = cases().into_iter().unzip();
    for (seed, soft) in [(81, false), (82, true)] {
        let mut call = Toy::random(seed, 3, 4, 2, 3, 2, soft).call_repeated(&device().autodiff(), targets.len());
        leaves(&mut call);
        assert_eq!(host(call.without_autodiff().event_nll(&targets, &conditions)), host(call.event_nll(&targets, &conditions)), "seed {seed}");
    }
    for temperature in [1.0, 0.65] {for soft in [false, true] {
        let toy = RawToy::new(temperature, soft);
        for condition in RawToy::conditions().into_iter().filter(|event|event.fields[0].iter().all(|field|*field==FieldEvidence::Hidden)) {
            let mut target = RawToy::exact([1, 1, 2, 0, 1]);
            target.absent = condition.absent.clone();
            target.supplied_endpoint_mentions = condition.supplied_endpoint_mentions.clone();
            let (mut call, _, _) = toy.call_with_potentials(&device().autodiff());
            other_leaves(&mut call);
            let (target, condition) = ([target], [condition]);
            assert_eq!(host(call.without_autodiff().event_nll(&target, &condition)), host(call.event_nll(&target, &condition)),
                "temperature {temperature}, soft={soft}");
        }
    }}
}

fn paired_close(got: Vec<f64>, expected: Vec<f64>, operand: &str) {
    assert_eq!(got.len(), expected.len());
    for (index, (got, expected)) in got.into_iter().zip(expected).enumerate() {
        assert!(got == expected || (got - expected).abs() <= 4e-5 * (1.0 + expected.abs())
            && got.is_finite() && expected.is_finite(), "{operand}[{index}]: {got} versus {expected}");
    }
}

fn check_paired_events(
    make_call: impl Fn() -> ChainCall,
    targets: &[ChainEvidence], other: &[ChainEvidence], conditions: &[ChainEvidence], forward_rows: &[usize],
) {
    let separate_call = make_call();
    let paired_call = make_call();
    let device = separate_call.gates.device();
    let rows = targets.len();
    let weights = |offset: usize, active: &[usize]| float((0..rows).map(|row| {
        if active.contains(&row) { [0.7, 1.3, 0.4, 1.1][(row + offset) % 4] } else { 0.0 }
    }).collect(), [rows], &device);
    let primary_rows = (0..rows).collect::<Vec<_>>();
    let (a, a_flows) = separate_call.event_nll_with_flows(targets, conditions);
    let (b, b_flows) = separate_call.event_nll_with_flows(other, conditions);
    let (paired_a, paired_b, paired_flows) = paired_call.training_event_nll(targets, conditions, Some((other, forward_rows)));
    let paired_b = paired_b.unwrap();
    let mask = crate::plan::boolean((0..rows).map(|row| !forward_rows.contains(&row)).collect(), [rows], &device);
    let b = b.mask_fill(mask, 0.0);
    paired_close(host(a.clone()), host(paired_a.clone()), "primary NLL");
    paired_close(host(b.clone()), host(paired_b.clone()), "compact forward NLL");
    let separate = (a * weights(0, &primary_rows) + b * weights(1, forward_rows)).sum().backward();
    let paired = (paired_a * weights(0, &primary_rows) + paired_b * weights(1, forward_rows)).sum().backward();
    for input in inputs(&separate_call) {
        paired_close(gradient(&paired_call, input, &paired), gradient(&separate_call, input, &separate), &format!("{input:?}"));
    }
    for (a, b) in separate_call.byte_log_probabilities.iter().zip(&paired_call.byte_log_probabilities) {
        paired_close(b.grad(&paired).map(host).unwrap_or_default(), a.grad(&separate).map(host).unwrap_or_default(), "byte law");
    }
    if let Some(sums) = &separate_call.byte_sums {
        for (a, b) in sums.iter().zip(paired_call.byte_sums.as_ref().unwrap()) {
            paired_close(b.grad(&paired).map(host).unwrap_or_default(), a.grad(&separate).map(host).unwrap_or_default(), "byte sum");
        }
    }
    let a = a_flows.extract(&separate);
    let b = b_flows.extract(&separate);
    let both = paired_flows.unwrap().extract(&paired);
    for (a, b, both) in [(a.positive, b.positive, both.positive), (a.negative, b.negative, both.negative)] {
        paired_close(host(both.initial), host(a.initial + b.initial), "initial flow");
        paired_close(host(both.transition), host(a.transition + b.transition), "five-edge flow");
    }

    let plain = separate_call.without_autodiff();
    let (a, b, leaves) = plain.training_event_nll(targets, conditions, Some((other, forward_rows)));
    assert!(leaves.is_none());
    paired_close(host(a), host(plain.event_nll(targets, conditions)), "plain primary");
    let b = host(b.unwrap());
    let expected = host(plain.event_nll(other, conditions)).into_iter().enumerate()
        .map(|(row, value)| if forward_rows.contains(&row) { value } else { 0.0 }).collect();
    paired_close(b, expected, "plain compact forward");
}

fn check_paired_likelihood(device: &Device) {
    use crate::{chain_oracle::RawToy, pointer::SourceToken};
    use std::sync::Arc;

    for temperature in [1.0, 0.65] {
        for soft in [false, true] {
            let toy = Toy::random(81, 3, 4, 2, 3, 2, soft).at_temperature(temperature);
            for events in [cases(), short_cases()] {
                let (targets, conditions): (Vec<_>, Vec<_>) = events.into_iter().unzip();
                let make_call = || {
                    let mut call = toy.call_repeated(&device.clone().autodiff(), targets.len());
                    call.counts = targets.iter().map(|event| event.fields.len()).collect();
                    call.documents = call.counts.iter().enumerate().map(|(row, &n)| ChainDocument {
                        row, source_document: 0, slots: (0..n).collect(),
                    }).collect();
                    leaves(&mut call);
                    call
                };
                let mut other = conditions.clone();
                other[0].fields[0][RELATION] = values(&[]);
                for (other, target) in other[1..].iter_mut().zip(&targets[1..]) {
                    other.fields[0][RELATION] = target.fields[0][RELATION].clone();
                }
                check_paired_events(make_call, &targets, &other, &conditions, &[1, 2]);
                check_paired_events(make_call, &targets, &other, &conditions, &[0, 1, 2, 3]);
            }
            let raw = RawToy::new(temperature, soft);
            let mut condition = ChainEvidence::hidden(1);
            condition.ordered_endpoints = true;
            let make_call = || {
                let (mut call, _, _) = raw.call_with_potentials(&device.clone().autodiff());
                other_leaves(&mut call);
                call.endpoint_order = Some(EndpointOrder::new(Arc::new(vec![Arc::new(vec![Some(
                    SourceToken { document: 0, start: 0, end: 2, valid_offsets: vec![0, 1, 2] },
                )])]), vec![(0, 0, 0)]));
                call
            };
            let target = RawToy::exact([1, 0, 2, 1, 3]);
            let mut forward = ChainEvidence::hidden(1);
            forward.fields[0][RELATION] = values(&[1]);
            check_paired_events(make_call, &[target], &[forward], &[condition], &[0]);
        }
    }
}

#[test]
fn paired_training_likelihood_and_flows_match_separate_events_cpu() {
    check_paired_likelihood(&device());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn paired_training_likelihood_and_flows_match_separate_events_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check_paired_likelihood(&dre_core::gpu_device());
}

fn check_lazy_likelihood(
    make_call: impl Fn() -> ChainCall,
    targets: &[ChainEvidence],
    conditions: &[ChainEvidence],
) {
    // Both events in each comparison share one upstream graph. Give the
    // eager and lazy comparisons separate graphs for their backward calls.
    let lazy_call = make_call();
    let eager_call = make_call();
    let device = lazy_call.gates.device();
    let rows = targets.len();
    let weights = |offset: usize| float((0..rows).map(|row| match (row + offset) % 4 {
        0 => 0.7, 1 => -1.3, 2 => 0.0, _ => 1.1,
    }).collect(), [rows], &device);
    let (a, a_flows) = lazy_call.event_nll_with_flows(targets, conditions);
    let (b, b_flows) = lazy_call.event_nll_with_flows(conditions, conditions);
    let (eager_a, eager_a_flows) = eager_call.eager_event_nll_with_flows(targets, conditions);
    let (eager_b, eager_b_flows) = eager_call.eager_event_nll_with_flows(conditions, conditions);
    assert_eq!(host(a.clone()), host(eager_a.clone()));
    assert_eq!(host(b.clone()), host(eager_b.clone()));
    let lazy = (a * weights(0) + b * weights(1)).sum().backward();
    let eager = (eager_a * weights(0) + eager_b * weights(1)).sum().backward();
    for input in inputs(&lazy_call) {
        assert_eq!(gradient(&lazy_call, input, &lazy), gradient(&eager_call, input, &eager), "lazy {input:?}");
    }
    for (a, b) in lazy_call.byte_log_probabilities.iter().zip(&eager_call.byte_log_probabilities) {
        assert_eq!(a.grad(&lazy).map(host), b.grad(&eager).map(host));
    }
    if let Some(sums) = &lazy_call.byte_sums {
        for (a, b) in sums.iter().zip(eager_call.byte_sums.as_ref().unwrap()) {
            assert_eq!(a.grad(&lazy).map(host), b.grad(&eager).map(host));
        }
    }
    for (lazy_flows, eager_flows) in [(a_flows, eager_a_flows), (b_flows, eager_b_flows)] {
        let lazy = lazy_flows.extract(&lazy);
        let eager = eager_flows.extract(&eager);
        for (lazy, eager) in [(lazy.positive, eager.positive), (lazy.negative, eager.negative)] {
            assert_eq!(host(lazy.initial), host(eager.initial));
            for (lazy, eager) in host(lazy.transition).into_iter().zip(host(eager.transition)) {
                assert!((lazy-eager).abs() <= 3e-6 * (1.0+eager.abs()), "flow {lazy} versus {eager}");
            }
        }
    }
}

#[test]
fn lazy_likelihood_gradients_and_flows_match_eager_reference() {
    use crate::chain_oracle::RawToy;
    for temperature in [1.0, 0.65] { for soft in [false, true] {
        let toy = Toy::random(81, 3, 4, 2, 3, 2, soft).at_temperature(temperature);
        for events in [cases(), short_cases()] {
            let (targets, conditions): (Vec<_>, Vec<_>) = events.into_iter().unzip();
            let make_call = || {
                let mut call = toy.call_repeated(&device().autodiff(), targets.len());
                call.counts = targets.iter().map(|event| event.fields.len()).collect();
                call.documents = call.counts.iter().enumerate().map(|(row, &n)| ChainDocument {
                    row, source_document: 0, slots: (0..n).collect(),
                }).collect();
                leaves(&mut call);
                call
            };
            check_lazy_likelihood(make_call, &targets, &conditions);
        }
        let raw = RawToy::new(temperature, soft);
        for condition in RawToy::conditions().into_iter().filter(|event|event.fields[0].iter().all(|field|*field==FieldEvidence::Hidden)) {
            let mut target = RawToy::exact([1, 1, 2, 0, 1]);
            target.absent = condition.absent.clone();
            target.supplied_endpoint_mentions = condition.supplied_endpoint_mentions.clone();
            let make_call = || {
                let (mut call, _, _) = raw.call_with_potentials(&device().autodiff());
                other_leaves(&mut call);
                call
            };
            check_lazy_likelihood(make_call, &[target], &[condition]);
        }
    }}
}

#[test]
fn wave4a_likelihood_retains_plain_messages_and_matches_full_sweep_exactly() {
    use crate::chain_kernels::{Differentiate, backward, forward, likelihood_forward};
    let (targets, conditions): (Vec<_>, Vec<_>) = cases().into_iter().unzip();
    let evidence: Vec<_> = targets.iter().zip(&conditions).map(|(target, condition)| conjunction(target, condition)).collect();
    let call = Toy::random(81, 3, 4, 2, 3, 2, true).call_repeated(&device(), targets.len()).conditioned_bytes(&conditions);
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let banks = call.banks(&conditions);
    let inputs = call.inputs_with(&evidence, &conditions, &banks, None, None);
    let full = forward(&inputs, &intrinsic, &transfer, true);
    let compact = likelihood_forward(&inputs, &intrinsic, &transfer, None);
    assert_eq!(host(full.log_evidence.clone()), host(compact.log_evidence.clone()));
    assert_eq!(compact.entry.len(), full.entry.len());
    assert_eq!(compact.plain.is_some(), full.plain.is_some());
    assert_eq!(compact.programs.len(), full.programs.len());
    assert_eq!(compact.relation_entry.len(), full.relation_entry.len());
    assert!(compact.out.is_empty() && compact.positive.is_empty());
    let full = backward(&inputs, &intrinsic, &transfer, &full, Some(Differentiate { posterior: false, flows: true })).derivatives.unwrap();
    let compact = backward(&inputs, &intrinsic, &transfer, &compact, Some(Differentiate { posterior: false, flows: true })).derivatives.unwrap();
    for (full, compact) in full.leaves.into_iter().zip(compact.leaves) { assert_eq!(host(full), host(compact)); }
    assert_eq!(host(full.empty), host(compact.empty));
    assert_eq!(host(full.gates.unwrap()), host(compact.gates.unwrap()));
    assert_eq!(host(full.initial_gates.unwrap()), host(compact.initial_gates.unwrap()));
    let (full, compact) = (full.flows.unwrap(), compact.flows.unwrap());
    assert_eq!(host(full.initial), host(compact.initial));
    assert_eq!(host(full.transition), host(compact.transition));
}

#[test]
fn wave5a_weighted_edge_flows_match_document_sweep_cpu() {
    use crate::chain_kernels::{Differentiate, FlowSigns, WeightedFlows, backward, backward_weighted, likelihood_forward};

    for device in [Device::ndarray()] {
        let (targets, conditions): (Vec<_>, Vec<_>) = cases().into_iter().unzip();
        let documents = targets.len();
        let evidence: Vec<_> = targets.iter().zip(&conditions).map(|(target, condition)| conjunction(target, condition)).collect();
        let mut call = Toy::random(149, 3, 4, 2, 3, 2, true).call_repeated(&device, documents).conditioned_bytes(&conditions);
        call.role_log_transitions = Some(call.log_transition.clone().unsqueeze_dim::<3>(0).expand([5,4,4])
            + float((0..80).map(|i| (i % 7) as f32 * -0.02).collect(), [5,4,4], &device));
        call.gates = call.gates.expand([documents,3,5,2,2]);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let inputs = call.inputs(&evidence, &conditions);
        let pass = likelihood_forward(&inputs, &intrinsic, &transfer, None);
        let full = backward(&inputs, &intrinsic, &transfer, &pass, Some(Differentiate { posterior: false, flows: true }))
            .derivatives.unwrap();
        let weights = float(vec![0.75,-1.25,0.0,0.4], [documents], &device);
        let contract = |tensor, width| weights.clone().reshape([1,documents]).matmul(tensor).reshape([width]);
        let full_flows = full.flows.unwrap();
        let initial = host(contract(full_flows.initial, 4));
        let transition = host(contract(full_flows.transition.reshape([documents,80]), 80));
        let compare = |got: Vec<f64>, expected: &[f64]| {
            assert_eq!(got.len(), expected.len());
            for (index, (got, &expected)) in got.into_iter().zip(expected).enumerate() {
                assert!((got-expected).abs() <= 4e-6 * (1.0+expected.abs()), "{index}: {got} versus {expected}");
            }
        };
        let actual = backward_weighted(&inputs, &intrinsic, &transfer, &pass, true,
            WeightedFlows { documents: &weights, flows_only: false, signs: FlowSigns::Signed }).derivatives.unwrap();
        assert_eq!(host(actual.gates.unwrap()), host(full.gates.unwrap()));
        let flows = actual.flows.unwrap();
        assert_eq!(flows.transition.dims(), [1,5,4,4]);
        compare(host(flows.initial), &initial);
        compare(host(flows.transition), &transition);
    }
}

#[test]
fn raw_byte_supplied_field_stops_byte_potential_and_soft_gradients() {
    use crate::chain_oracle::RawToy;
    let toy=RawToy::new(0.65,true);
    let mut condition=ChainEvidence::hidden(1);
    condition.fields[0][1]=FieldEvidence::EndpointValues(vec![RawToy::point(0),RawToy::point(1)]);
    let target=RawToy::exact([1,1,2,0,1]);
    let (mut call,byte_logits,potentials)=toy.call_with_potentials(&device().autodiff());
    other_leaves(&mut call);
    let gradients=call.event_nll(&[target],&[condition]).sum().backward();
    let bytes=byte_logits[0].grad(&gradients).map(host).unwrap_or_else(||vec![0.0;6]);
    assert!(bytes.iter().all(|&value|value==0.0),"fixed field byte ψ must be stopped: {bytes:?}");
    assert!(host(potentials[1].grad(&gradients).unwrap()).iter().all(|&value|value==0.0),
        "fixed field neural potential must be stopped");
    for input in [Input::Soft(1),Input::ByteSoft(0)] {
        assert!(gradient(&call,input,&gradients).iter().all(|&value|value==0.0),"{input:?} must be stopped");
    }
    assert!(gradient(&call,Input::Table(1),&gradients).iter().any(|value|value.abs()>1e-6),
        "fixing a field stops ψ, not its leaf projection π");
}

#[test]
fn wave5a_tied_edge_warm_start_has_no_adam_weight_gradient_cpu() {
    let toy = Toy::random(149, 2, 4, 2, 3, 2, true);
    let base = toy.call_repeated(&device().autodiff(), 2);
    let mut condition = [ChainEvidence::hidden(2), ChainEvidence::hidden(2)];
    condition[0].fields[1][RELATION] = values(&[1, 2]);
    condition[1].fields[0][RELATION] = values(&[1]);
    let mut target = condition.clone();
    target[0].fields[1][3] = values(&[0]);
    target[1].fields[0][2] = values(&[1]);
    let cotangent = Tensor::<1>::from_floats([0.75, -1.25], &base.gates.device());
    let mut typed = base.clone();
    typed.gates = typed.gates.expand([2, 2, 5, 2, 2]);
    let weights = typed.log_transition.clone().unsqueeze_dim::<3>(0).expand([5, 4, 4]);
    typed.role_log_transitions = Some(weights.clone().require_grad());
    let shared_value = host(base.event_nll(&target, &condition));
    let typed_value = typed.event_nll(&target, &condition);
    for (a, b) in shared_value.into_iter().zip(host(typed_value.clone())) {
        assert!((a - b).abs() < 3e-6, "warm-start shared {a} versus typed {b}");
    }
    let grads = (typed_value * cotangent).sum().backward();
    assert!(typed.role_log_transitions.as_ref().unwrap().grad(&grads).is_none());
}

#[test]
fn h149_endpoint_position_residual_starts_at_zero_and_can_distinguish_positions() {
    use burn::module::Param;
    use crate::{plan::SlotPlan, pointer::{SourcePointerContext, SourcePointerDocument}};

    let device = device().autodiff();
    let layout = dre_core::DocumentLayout::one_document_per_row(&[2], 2);
    let plan = SlotPlan::queries(&layout, &[vec![1]]).unwrap();
    let document = SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] };
    let context = SourcePointerContext::new(&plan, Tensor::ones([1, 2, 2], &device), &[document], Tensor::zeros([2], &device)).unwrap();
    let heads = HeadOutputs {
        relations: Tensor::zeros([2, 2], &device), relation_log_potential: Tensor::zeros([1, 1, 2], &device), no_relation: 0,
        endpoint_log_potential: std::array::from_fn(|_| Tensor::zeros([1, 1, 3], &device)),
        byte_conditionals: ByteConditionals { queries: Tensor::zeros([4, 1, context.byte_classes], &device),
            source: Tensor::zeros([1, 3, context.byte_classes], &device) },
        transition_log_gates: float(vec![0.1, 0.2, 0.3, 0.4], [1, 1, 2, 2], &device),
        initial_log_gates: Tensor::zeros([1, 1, 2], &device), virtual_evidence: None,
    };
    let hidden = Tensor::zeros([1, 1, 2], &device);
    let mut circuit = ChainCircuitConfig::new(2).with_states(2).with_gate_groups(2).init(&device);
    circuit.endpoint_position_hidden.weight = Param::from_tensor(float(vec![0., 0., 0., 0., 1., 0., 0., 1.], [4, 2], &device));
    circuit.endpoint_position_hidden.bias = Some(Param::from_tensor(Tensor::zeros([2], &device)));
    let neutral = circuit.call_with_slot_hidden(&context, &heads, 1.0, &hidden);
    for field in 0..4 {
        assert_eq!(host(neutral.tables[field + 1].clone()), host(circuit.endpoint_projection[field].forward(context.values.clone())));
    }
    let role_gates = host(neutral.gates);
    assert!(role_gates.chunks_exact(4).all(|edge| edge == &role_gates[..4]));
    let grads = neutral.tables[1].clone().sum().backward();
    let output_grad = circuit.endpoint_position_out[0].weight.grad(&grads).expect("zero-initialized position output participates");
    assert!(host(output_grad).iter().any(|value| value.abs() > 0.1));
    circuit.endpoint_position_out[0].weight = Param::from_tensor(float(vec![1., 0., 0., 1.], [2, 2], &device));
    let positioned = host(circuit.call_with_slot_hidden(&context, &heads, 1.0, &hidden).tables[1].clone());
    assert!((positioned[0] - positioned[2]).abs() > 0.1, "equal source values distinguish their position");
}

const COMPLEMENT_COUNTS: [usize; 7] = [5, 1, 3, 2, 4, 0, 1];
const COMPLEMENT_DOCS: usize = COMPLEMENT_COUNTS.len();
const COMPLEMENT_SLOTS: usize = 5;
const COMPLEMENT_RELATIONS: usize = 4;
const COMPLEMENT_STATES: usize = 2;

struct ComplementFixture {
    call: ChainCall,
    byte_query: Tensor<3>,
    byte_source: Tensor<3>,
    canonical: [Tensor<3>; 4],
}

impl ComplementFixture {
    fn new(device: &Device) -> Self {
        use crate::{
            field_state::FieldReference,
            plan::SlotPlan,
            pointer::{SourcePointerContext, SourcePointerDocument},
        };

        let layout = dre_core::DocumentLayout::one_document_per_row(&[1; COMPLEMENT_DOCS], 1);
        let counts = COMPLEMENT_COUNTS.map(|count| vec![count]);
        let plan = SlotPlan::queries(&layout, &counts).unwrap();
        let docs = (0..COMPLEMENT_DOCS)
            .map(|row| SourcePointerDocument {
                row,
                document: 0,
                first_token: 0,
                text: "ab",
                token_offsets: &[(0, 2)],
            })
            .collect::<Vec<_>>();
        let source = SourcePointerContext::new(
            &plan,
            Tensor::zeros([COMPLEMENT_DOCS, 1, 2], device),
            &docs,
            Tensor::zeros([2], device),
        )
        .unwrap();
        let reference = FieldReference::new(&plan, &source).unwrap();
        let input = |dims: [usize; 3], phase: f32| {
            float(
                (0..dims.iter().product())
                    .map(|i| (i as f32 * 0.172 + phase).sin() * 0.4)
                    .collect(),
                dims,
                device,
            )
            .require_grad()
        };
        let canonical = std::array::from_fn(|f| {
            input(
                [
                    COMPLEMENT_DOCS,
                    COMPLEMENT_SLOTS,
                    reference.maximum_support(),
                ],
                f as f32 + 0.9,
            )
        });
        let byte_query = input([4, COMPLEMENT_DOCS * COMPLEMENT_SLOTS, 3], 0.1);
        let byte_source = input([COMPLEMENT_DOCS, 2, 3], 0.3);
        let heads = HeadOutputs {
            relations: Tensor::zeros([COMPLEMENT_RELATIONS, 2], device),
            no_relation: 0,
            relation_log_potential: Tensor::zeros(
                [COMPLEMENT_DOCS, COMPLEMENT_SLOTS, COMPLEMENT_RELATIONS],
                device,
            ),
            endpoint_log_potential: std::array::from_fn(|_| {
                Tensor::zeros([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, 2], device)
            }),
            byte_conditionals: ByteConditionals {
                queries: byte_query.clone(),
                source: byte_source.clone(),
            },
            transition_log_gates: Tensor::zeros([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, 2, 2], device),
            initial_log_gates: Tensor::zeros([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, 2], device),
            virtual_evidence: Some(FieldLogFactors {
                relation: Tensor::zeros(
                    [COMPLEMENT_DOCS, COMPLEMENT_SLOTS, COMPLEMENT_RELATIONS],
                    device,
                ),
                endpoints: reference.alias_factors(canonical.clone()),
            }),
        };
        let circuit = ChainCircuitConfig::new(2)
            .with_states(COMPLEMENT_STATES)
            .with_gate_groups(2)
            .init(device);
        let mut call = circuit.call(&source, &heads, 1.0);
        let classes = |field| {
            if field == RELATION {
                COMPLEMENT_RELATIONS
            } else {
                2
            }
        };
        call.potentials = std::array::from_fn(|f| {
            input(
                [COMPLEMENT_DOCS, COMPLEMENT_SLOTS, classes(f)],
                f as f32 + 0.2,
            )
        });
        call.tables = std::array::from_fn(|f| {
            input(
                [COMPLEMENT_DOCS, classes(f), COMPLEMENT_STATES],
                f as f32 + 1.4,
            )
        });
        call.virtual_evidence.as_mut().unwrap().values = std::array::from_fn(|f| {
            input(
                [COMPLEMENT_DOCS, COMPLEMENT_SLOTS, classes(f)],
                f as f32 + 2.4,
            )
        });
        call.gates = input([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, CHAIN_FIELDS * 4], 0.5)
            .reshape([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, CHAIN_FIELDS, 2, 2])
            .detach()
            .require_grad();
        call.initial_gates = input([COMPLEMENT_DOCS, 1, COMPLEMENT_STATES], 0.8)
            .reshape([COMPLEMENT_DOCS, COMPLEMENT_STATES])
            .detach()
            .require_grad();
        call.log_initial = input([1, 1, COMPLEMENT_STATES], 1.7)
            .reshape([COMPLEMENT_STATES])
            .detach();
        call.role_log_transitions =
            Some(input([CHAIN_FIELDS, COMPLEMENT_STATES, COMPLEMENT_STATES], 0.7).detach());
        assert_eq!(call.counts, COMPLEMENT_COUNTS);
        Self {
            call,
            byte_query,
            byte_source,
            canonical,
        }
    }

    fn gradients(&self, grads: &Gradients) -> Vec<(&'static str, Vec<f64>)> {
        fn read<const D: usize>(tensor: &Tensor<D>, grads: &Gradients) -> Vec<f64> {
            tensor
                .grad(grads)
                .map(host)
                .unwrap_or_else(|| vec![0.0; tensor.dims().iter().product()])
        }
        let mut out = vec![
            ("transition gates", read(&self.call.gates, grads)),
            ("initial gates", read(&self.call.initial_gates, grads)),
            ("byte query", read(&self.byte_query, grads)),
            ("byte source", read(&self.byte_source, grads)),
        ];
        for field in 0..CHAIN_FIELDS {
            out.push(("potential", read(&self.call.potentials[field], grads)));
            out.push(("table", read(&self.call.tables[field], grads)));
            out.push((
                "virtual evidence",
                read(
                    &self.call.virtual_evidence.as_ref().unwrap().values[field],
                    grads,
                ),
            ));
        }
        out.extend(
            self.canonical
                .iter()
                .map(|value| ("canonical byte evidence", read(value, grads))),
        );
        out
    }
}

fn complement_point(index: usize) -> crate::pointer::PointerEndpoint {
    crate::pointer::PointerEndpoint {
        token: usize::from(index == 3),
        byte_offset: if index == 3 { 0 } else { index },
    }
}

fn complement_events_fixture() -> (
    [ChainEvidence; COMPLEMENT_DOCS],
    [ChainEvidence; COMPLEMENT_DOCS],
    [ChainEvidence; COMPLEMENT_DOCS],
) {
    let a = [0, 1].map(complement_point);
    let b = [0, 2].map(complement_point);
    let c = [1, 2].map(complement_point);
    let d = [2, 1].map(complement_point);
    let overlapping = vec![
        TupleSet {
            relations: vec![1, 2],
            subjects: vec![a, b],
            objects: vec![a, c],
        },
        TupleSet {
            relations: vec![1],
            subjects: vec![b, c],
            objects: vec![c, d],
        },
    ];
    let mut condition = COMPLEMENT_COUNTS.map(ChainEvidence::hidden);
    condition[0].absent = overlapping.clone();
    condition[1].supplied_endpoint_mentions = Some(vec![a, b, d]);
    condition[2].slot_absent = vec![overlapping.clone(), Vec::new(), overlapping.clone()];
    condition[2].fields[1][1] =
        FieldEvidence::EndpointValues(vec![complement_point(0), complement_point(2)]);
    condition[3].absent = overlapping.clone();
    condition[3].fields[0][RELATION] = values(&[0, 1, 3]);
    condition[4].absent = overlapping.clone();

    let mut target = COMPLEMENT_COUNTS.map(ChainEvidence::hidden);
    target[0].fields[1][RELATION] = values(&[0]);
    target[0].fields[2][4] = FieldEvidence::EndpointValues(vec![complement_point(2)]);
    target[1].fields[0][RELATION] = values(&[2]);
    target[2].fields[0][RELATION] = values(&[1, 3]);
    target[2].set_slot_endpoint_pairs(2, 0, vec![b, d]);
    target[3].fields[1][0] = values(&[3]);
    // This whole positive event is in the first exclusion, even with live slots after it.
    target[4].fields[0][RELATION] = values(&[1]);
    for (field, point) in [a[0], a[1], c[0], c[1]].into_iter().enumerate() {
        target[4].fields[0][field + 1] = FieldEvidence::EndpointValues(vec![point]);
    }
    target[6].slot_absent = vec![overlapping];

    let mut forward = COMPLEMENT_COUNTS.map(ChainEvidence::hidden);
    forward[1].fields[0][RELATION] = values(&[1, 3]);
    forward[2].fields[2][2] =
        FieldEvidence::EndpointValues(vec![complement_point(1), complement_point(3)]);
    forward[3].fields[1][RELATION] = values(&[1, 2, 3]);
    (condition, target, forward)
}

fn dense_allows(
    evidence: &ChainEvidence,
    slot: usize,
    relation: usize,
    endpoints: Option<[usize; 4]>,
) -> bool {
    use crate::pointer::PointerEndpoint;

    let points = endpoints.map(|values| values.map(complement_point));
    let fields = evidence.fields[slot]
        .iter()
        .enumerate()
        .all(|(field, allowed)| match allowed {
            FieldEvidence::Hidden => true,
            FieldEvidence::Values(values) => values.contains(&if field == RELATION {
                relation
            } else {
                points.map_or(2, |points| points[field - 1].token)
            }),
            FieldEvidence::EndpointValues(values) => {
                points.is_some_and(|points| values.contains(&points[field - 1]))
            }
        });
    fields
        && if let Some([ss, se, os, oe]) = points {
            let subject: [PointerEndpoint; 2] = [ss, se];
            let object: [PointerEndpoint; 2] = [os, oe];
            !evidence.absent_at(slot).any(|set| {
                set.relations.contains(&relation)
                    && set.subjects.contains(&subject)
                    && set.objects.contains(&object)
            }) && evidence
                .supplied_endpoint_mentions
                .as_ref()
                .is_none_or(|pairs| pairs.contains(&subject) && pairs.contains(&object))
                && evidence
                    .endpoint_pairs(slot, 0)
                    .is_none_or(|pairs| pairs.contains(&subject))
                && evidence
                    .endpoint_pairs(slot, 1)
                    .is_none_or(|pairs| pairs.contains(&object))
        } else {
            (0..2).all(|role| evidence.endpoint_pairs(slot, role).is_none())
        }
}

struct DenseFlowProbe {
    initial: Tensor<1>,
    transition: Tensor<3>,
    values: Option<[Tensor<3>; CHAIN_FIELDS]>,
}

impl DenseFlowProbe {
    fn zeros(device: &Device) -> Self {
        Self {
            initial: Tensor::zeros([COMPLEMENT_STATES], device).require_grad(),
            transition: Tensor::zeros([CHAIN_FIELDS, COMPLEMENT_STATES, COMPLEMENT_STATES], device)
                .require_grad(),
            values: None,
        }
    }

    fn gradients(&self, grads: &Gradients, sign: f64) -> FlowSet {
        FlowSet {
            initial: self.initial.grad(grads).unwrap().inner() * sign,
            transition: self.transition.grad(grads).unwrap().inner() * sign,
        }
    }
}

/// Dense temperature-one law. Enumerate tuple support directly, then advance
/// independent fact roots with ordinary sums and products. Autodiff of these
/// operations supplies the reference VJP, including probes on normalized edges.
fn dense_complement_partition(
    fixture: &ComplementFixture,
    condition: &[ChainEvidence],
    target: Option<&[ChainEvidence]>,
    probe: &DenseFlowProbe,
) -> Tensor<1> {
    use crate::plan::{boolean, int};
    use burn::tensor::activation::softmax;

    let d = COMPLEMENT_DOCS;
    let q = COMPLEMENT_SLOTS;
    let s = COMPLEMENT_STATES;
    let device = fixture.call.gates.device();
    let row_flags = |keep: &dyn Fn(usize, usize) -> bool| {
        boolean(
            (0..d * q).map(|row| keep(row / q, row % q)).collect(),
            [d, q, 1],
            &device,
        )
    };
    let hidden = |field| {
        row_flags(&|doc, slot| {
            condition[doc]
                .fields
                .get(slot)
                .is_some_and(|fields| matches!(fields[field], FieldEvidence::Hidden))
        })
    };
    let keep_hidden = |tensor: Tensor<3>, hidden: &Tensor<3, Bool>| {
        let shape = tensor.dims();
        tensor.mask_fill(hidden.clone().bool_not().expand(shape), 0.0)
    };
    let transition: [_; CHAIN_FIELDS] = std::array::from_fn(|edge| {
        let gates = fixture
            .call
            .gates
            .clone()
            .narrow(2, edge, 1)
            .reshape([d, q, s, s]);
        let base = fixture
            .call
            .role_log_transitions
            .as_ref()
            .unwrap()
            .clone()
            .narrow(0, edge, 1)
            .reshape([1, 1, s, s]);
        let perturb = probe
            .transition
            .clone()
            .narrow(0, edge, 1)
            .reshape([1, 1, s, s])
            .exp();
        softmax(gates + base, 3) * perturb
    });
    let tokens = int(vec![0, 0, 0, 1], [4], &device);
    let soft = &fixture.call.virtual_evidence.as_ref().unwrap().values;
    let mut leaf: [_; CHAIN_FIELDS] = std::array::from_fn(|field| {
        let hidden = hidden(field);
        let potential = fixture.call.potentials[field].clone();
        let revealed = hidden.clone().bool_not().expand(potential.dims());
        let potential = potential.clone().mask_where(revealed, potential.detach());
        let table = fixture.call.tables[field]
            .clone()
            .swap_dims(1, 2)
            .unsqueeze_dim::<4>(1);
        let base = softmax(potential.unsqueeze_dim::<4>(2) + table, 3);
        let soft = keep_hidden(soft[field].clone(), &hidden);
        if field == RELATION {
            return base * soft.exp().unsqueeze_dim::<4>(2);
        }

        let query = fixture
            .byte_query
            .clone()
            .narrow(0, field - 1, 1)
            .reshape([d, q, 3]);
        let source = fixture.byte_source.clone().narrow(1, 0, 1);
        let offsets = softmax(query + source, 2);
        let offsets = offsets.clone().mask_where(
            hidden.clone().bool_not().expand([d, q, 3]),
            offsets.detach(),
        );
        let offsets = Tensor::cat(vec![offsets, Tensor::ones([d, q, 1], &device)], 2);
        let canonical = fixture.canonical[field - 1].clone().narrow(2, 0, 4);
        let factor =
            keep_hidden(canonical + soft.select(2, tokens.clone()), &hidden).exp() * offsets;
        base.select(3, tokens.clone()) * factor.unsqueeze_dim::<4>(2)
    });
    if let Some(values) = &probe.values {
        for (leaf, log_weight) in leaf.iter_mut().zip(values) {
            *leaf = leaf.clone() * log_weight.clone().exp().unsqueeze_dim::<4>(2);
        }
    }
    let roles: [_; 2] = std::array::from_fn(|role| {
        let start = 1 + 2 * role;
        let end = transition[start + 1]
            .clone()
            .matmul(leaf[start + 1].clone());
        let pairs = leaf[start].clone().unsqueeze_dim::<5>(4) * end.unsqueeze_dim::<5>(3);
        transition[start]
            .clone()
            .matmul(pairs.reshape([d, q, s, 16]))
    });

    let count = (COMPLEMENT_RELATIONS - 1) * 256;
    let tuple = |index: usize| {
        let (relation, subject, object) = (index / 256 + 1, index / 16 % 16, index % 16);
        (relation, [subject / 4, subject % 4, object / 4, object % 4])
    };
    let allowed = |doc, slot, relation, points| {
        slot < COMPLEMENT_COUNTS[doc]
            && dense_allows(&condition[doc], slot, relation, points)
            && target.is_none_or(|events| dense_allows(&events[doc], slot, relation, points))
    };
    let mask = boolean(
        (0..d * q)
            .flat_map(|row| {
                (0..count).map(move |index| {
                    let (relation, points) = tuple(index);
                    !allowed(row / q, row % q, relation, Some(points))
                })
            })
            .collect(),
        [d, q, 1, count],
        &device,
    )
    .expand([d, q, s, count]);
    let at = |index: fn(usize) -> usize| {
        int(
            (0..count).map(|i| index(i) as i32).collect(),
            [count],
            &device,
        )
    };
    let positive = leaf[RELATION]
        .clone()
        .select(3, at(|index| index / 256 + 1))
        * roles[0].clone().select(3, at(|index| index / 16 % 16))
        * roles[1].clone().select(3, at(|index| index % 16));
    let positive = positive.mask_fill(mask, 0.0).sum_dim(3).reshape([d, q, s]);
    let empty = leaf[RELATION].clone().narrow(3, 0, 1).reshape([d, q, s]);
    let empty = empty.mask_fill(
        row_flags(&|doc, slot| !allowed(doc, slot, 0, None)).expand([d, q, s]),
        0.0,
    );
    let emission = positive + empty;
    let mut roots = softmax(
        fixture.call.initial_gates.clone() + fixture.call.log_initial.clone().unsqueeze_dim::<2>(0),
        1,
    ) * probe.initial.clone().exp().unsqueeze_dim::<2>(0);
    for slot in 0..q {
        let incoming = if slot == 0 {
            roots.clone()
        } else {
            roots
                .clone()
                .unsqueeze_dim::<3>(1)
                .matmul(transition[0].clone().narrow(1, slot, 1).reshape([d, s, s]))
                .reshape([d, s])
        };
        let current = incoming * emission.clone().narrow(1, slot, 1).reshape([d, s]);
        let live = boolean(
            COMPLEMENT_COUNTS
                .iter()
                .map(|&count| slot < count)
                .collect(),
            [d, 1],
            &device,
        );
        roots = roots.mask_where(live.expand([d, s]), current);
    }
    let empty_chain = boolean(
        COMPLEMENT_COUNTS.iter().map(|&count| count == 0).collect(),
        [d],
        &device,
    );
    let mass = roots.sum_dim(1).reshape([d]).mask_fill(empty_chain, 1.0);
    let impossible = mass.clone().equal_elem(0.0);
    mass.mask_fill(impossible.clone(), 1.0)
        .log()
        .mask_fill(impossible, f32::NEG_INFINITY)
}

fn check_skewed_complement_parity(plain: &Device) {
    use crate::plan::boolean;

    let device = plain.clone().autodiff();
    let actual = ComplementFixture::new(&device);
    let dense = ComplementFixture::new(&device);
    let (condition, target, forward) = complement_events_fixture();
    let forward_rows = [1, 2, 3];
    let condition_probe = DenseFlowProbe::zeros(&device);
    let joint_probe = DenseFlowProbe::zeros(&device);
    let z = dense_complement_partition(&dense, &condition, None, &condition_probe);
    let a = dense_complement_partition(&dense, &condition, Some(&target), &joint_probe);
    let b = dense_complement_partition(&dense, &condition, Some(&forward), &joint_probe);
    let forward_mask = boolean(
        (0..COMPLEMENT_DOCS)
            .map(|row| !forward_rows.contains(&row))
            .collect(),
        [COMPLEMENT_DOCS],
        &device,
    );
    let expected_nll = z.clone() - a;
    let expected_forward = (z.clone() - b).mask_fill(forward_mask, 0.0);
    let (nll, extra, flow) =
        actual
            .call
            .training_event_nll(&target, &condition, Some((&forward, &forward_rows)));
    let extra = extra.unwrap();
    let nll_values = host(nll.clone());
    assert_eq!(nll_values[4], f64::INFINITY);
    paired_close(
        nll_values.clone(),
        host(expected_nll.clone()),
        "primary NLL",
    );
    paired_close(
        host(extra.clone()),
        host(expected_forward.clone()),
        "forward NLL",
    );
    let plain = actual.call.without_autodiff();
    let conditioned = plain.conditioned_bytes(&condition);
    let inputs = conditioned.inputs(&condition, &condition);
    let leaves = inputs.programs.iter().flatten().flat_map(|program| {
        program
            .segments
            .iter()
            .flat_map(|part| part.specs.iter().flatten().map(|(_, leaf)| leaf))
    });
    use crate::chain_kernels::Leaf;
    assert!(
        leaves
            .clone()
            .filter(|leaf| matches!(leaf, Leaf::EndpointExcept(..)))
            .count()
            > 1
    );
    assert!(
        leaves
            .filter(|leaf| matches!(leaf, Leaf::Except(..)))
            .count()
            > 1
    );
    paired_close(
        host(plain.event_nll(&target, &condition)),
        nll_values,
        "standalone NLL",
    );
    paired_close(
        host(plain.log_evidence(&condition)),
        host(z.clone()),
        "condition partition",
    );

    let impossible = boolean(
        (0..COMPLEMENT_DOCS).map(|doc| doc == 4).collect(),
        [COMPLEMENT_DOCS],
        &device,
    );
    let objective = |a: Tensor<1>, b: Tensor<1>| {
        let weights = Tensor::from_floats([0.75, 0.4, 0.5, 1.25, 0.0, 0.8, 0.3], &device);
        let extra_weights = Tensor::from_floats([0.0, 0.6, 0.3, 0.2, 0.0, 0.0, 0.0], &device);
        (a.mask_fill(impossible.clone(), 0.0) * weights + b * extra_weights).sum()
    };
    let observed_grads = objective(nll, extra).backward();
    let dense_grads = objective(expected_nll, expected_forward).backward();
    for ((name, observed), (_, expected)) in actual
        .gradients(&observed_grads)
        .into_iter()
        .zip(dense.gradients(&dense_grads))
    {
        paired_close(observed, expected, name);
    }
    let gates = host(actual.call.gates.grad(&observed_grads).unwrap());
    for (doc, count) in COMPLEMENT_COUNTS.into_iter().enumerate() {
        let start = (doc * COMPLEMENT_SLOTS + count) * CHAIN_FIELDS * 4;
        let end = (doc + 1) * COMPLEMENT_SLOTS * CHAIN_FIELDS * 4;
        assert!(
            gates[start..end].iter().all(|&value| value == 0.0),
            "padded gate derivative for document {doc}"
        );
    }
    let flows = flow.unwrap().extract(&observed_grads);
    for (seen, expected) in [
        (flows.negative, condition_probe.gradients(&dense_grads, 1.0)),
        (flows.positive, joint_probe.gradients(&dense_grads, -1.0)),
    ] {
        paired_close(host(seen.initial), host(expected.initial), "initial flow");
        paired_close(
            host(seen.transition),
            host(expected.transition),
            "five-edge flow",
        );
    }

    // Signed flow weights exercise the shared contraction with active and zero owner weights.
    let weights = [0.7, -0.5, 0.0, -0.9, 0.4, 0.1, 0.3];
    let signed = plain.flows(&target, &condition, &weights);
    let condition_probe = DenseFlowProbe::zeros(&device);
    let joint_probe = DenseFlowProbe::zeros(&device);
    let dense = ComplementFixture::new(&device);
    let z = dense_complement_partition(&dense, &condition, None, &condition_probe);
    let a = dense_complement_partition(&dense, &condition, Some(&target), &joint_probe);
    let weights = float(
        weights.map(|weight| weight as f32).to_vec(),
        [COMPLEMENT_DOCS],
        &device,
    );
    let grads = ((z + a.mask_fill(impossible, 0.0)) * weights)
        .sum()
        .backward();
    for (seen, expected) in [
        (signed.negative, condition_probe.gradients(&grads, 1.0)),
        (signed.positive, joint_probe.gradients(&grads, 1.0)),
    ] {
        paired_close(
            host(seen.initial),
            host(expected.initial),
            "signed initial flow",
        );
        paired_close(
            host(seen.transition),
            host(expected.transition),
            "signed five-edge flow",
        );
    }
}

#[test]
fn skewed_complement_likelihood_gradients_and_flows_match_dense_cpu() {
    check_skewed_complement_parity(&device());
}

#[test]
fn repeat_excluded_swept_posteriors_match_dense_alias_and_token_laws_cpu() {
    use crate::chain_kernels::{Differentiate, backward, forward};

    let device = device().autodiff();
    let fixture = ComplementFixture::new(&device);
    let (mut condition, target, _) = complement_events_fixture();
    condition[6].slot_absent = target[6].slot_absent.clone();
    let mut probe = DenseFlowProbe::zeros(&device);
    probe.values = Some(std::array::from_fn(|_| {
        Tensor::zeros([COMPLEMENT_DOCS, COMPLEMENT_SLOTS, 4], &device).require_grad()
    }));
    let dense = dense_complement_partition(&fixture, &condition, None, &probe);
    let gradients = dense.sum().backward();
    let expected = probe.values.unwrap().map(|value| host(value.grad(&gradients).unwrap()));

    let call = fixture.call.without_autodiff().conditioned_bytes(&condition);
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let banks = call.banks(&condition);
    let inputs = call.inputs_with(&condition, &condition, &banks, None, None);
    let pass = forward(&inputs, &intrinsic, &transfer, true);
    let complements = backward(&inputs, &intrinsic, &transfer, &pass,
        Some(Differentiate { posterior: true, flows: false })).derivatives.unwrap();
    assert!(complements.endpoint_complements.iter().flatten().any(|rows| {
        let mut owners = std::collections::BTreeSet::new();
        let mut slots = std::collections::BTreeSet::new();
        let mut repeated_slot = false;
        for (document, slot, _, except) in &rows.entries {
            if *except {
                owners.insert(document);
                repeated_slot |= !slots.insert((document, slot));
            }
        }
        owners.len() > 1 && repeated_slot
    }), "the fixture must merge complement rows on multiple documents and duplicate slots");

    let (alias_relation, aliases, _) =
        call.swept_log_posterior_laws(&condition, &banks, &inputs, &transfer, &pass);
    let (token_relation, tokens, _) =
        call.swept_log_token_laws(&condition, &banks, &inputs, &transfer, &pass);
    let check = |observed: Vec<f64>, probabilities: Vec<f64>, axis: &str| {
        assert_eq!(observed.len(), probabilities.len(), "{axis}");
        for (index, (got, probability)) in observed.into_iter().zip(probabilities).enumerate() {
            let expected = probability.ln();
            assert!(got == expected || (got - expected).abs() <= 1e-5,
                "{axis}[{index}]: {got} versus {expected}");
        }
    };
    check(host(alias_relation), expected[RELATION].clone(), "alias relation");
    check(host(token_relation), expected[RELATION].clone(), "token relation");
    for (field, (aliases, tokens)) in aliases.into_iter().zip(tokens).enumerate() {
        let expected = &expected[field + 1];
        check(host(aliases), expected.chunks_exact(4).flat_map(|row| {
            [row[0], row[1], row[2], row[3], 0.0, 0.0]
        }).collect(), "aliases");
        check(host(tokens), expected.chunks_exact(4).flat_map(|row| {
            [row[0] + row[1] + row[2], row[3]]
        }).collect(), "tokens");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn skewed_complement_likelihood_gradients_and_flows_match_dense_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check_skewed_complement_parity(&dre_core::gpu_device());
}
