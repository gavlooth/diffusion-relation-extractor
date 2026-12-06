//! Independent f64 enumeration admission for the current slot-local EMPTY joint.
use burn::prelude::*;
use crate::chain_circuit::*;
use crate::chain_oracle::{RawToy,Toy,Tuple};
use crate::plan::{float, int};
fn device()->Device {Device::ndarray()}
fn host<const D:usize>(x:Tensor<D>)->Vec<f64>{x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn close(a:f64,b:f64){assert!((a-b).abs()<3e-5,"{a} vs {b}");}
fn values(v:&[usize])->FieldEvidence {FieldEvidence::Values(v.to_vec())}

fn tree_probability(toy:&Toy,sequence:&[Tuple],leaf:impl Fn(usize,usize,usize,usize)->f64)->f64 {
    let mut roots=toy.initial_law();
    for (slot,tuple) in sequence.iter().enumerate() {
        if slot>0 {
            roots=(0..toy.states).map(|state|(0..toy.states).map(|previous|
                roots[previous]*toy.transfer(slot,previous,state)).sum()).collect();
        }
        for (root,mass) in roots.iter_mut().enumerate() {
            *mass*=leaf(slot,0,root,tuple[0]);
            if tuple[0]==0 {continue;}
            for start_field in [1,3] {
                let arm=(0..toy.states).map(|start| {
                    let end=(0..toy.states).map(|end|toy.transfer(slot,start,end)
                        *leaf(slot,start_field+1,end,tuple[start_field+1])).sum::<f64>();
                    toy.transfer(slot,root,start)*leaf(slot,start_field,start,tuple[start_field])*end
                }).sum::<f64>();
                *mass*=arm;
            }
        }
    }
    roots.into_iter().sum()
}

impl Toy {
    pub(crate) fn tree_probability(&self,sequence:&[Tuple])->f64 {
        tree_probability(self,sequence,|slot,field,state,value|self.leaf(slot,field,state,value))
    }

    pub(crate) fn tree_log_mass(&self,evidence:&ChainEvidence,condition:&ChainEvidence)->f64 {
        self.sequences().into_iter().filter(|sequence|Self::contains(evidence,sequence))
            .map(|sequence|self.tree_probability(&sequence)*self.soft_weight(&sequence,condition)).sum::<f64>().ln()
    }
}

impl RawToy {
    pub(crate) fn tree_probability(&self,tuple:&Tuple)->f64 {
        tree_probability(&self.toy,&[*tuple],|_,field,state,value| {
            if field==0 {return self.toy.leaf(0,0,state,value);}
            let logits=self.byte_logits[field-1];
            let byte_norm=logits.iter().map(|value|value.exp()).sum::<f64>().ln();
            let score=|point| {
                let endpoint=Self::point(point);
                let log_byte=if point==3 {0.0} else {logits[point]-byte_norm};
                ((self.toy.potential[field][0][endpoint.token]+log_byte)/self.temperature
                    +self.toy.table[field][endpoint.token][state]).exp()
            };
            score(value)/(0..4).map(score).sum::<f64>()
        })
    }

    fn tree_soft_weight(&self,tuple:&Tuple,condition:&ChainEvidence)->f64 {
        let Some(values)=self.toy.virtual_values.as_ref() else {return 1.0;};
        (0..5).filter(|&field|condition.fields[0][field]==FieldEvidence::Hidden)
            .map(|field|if field==0 {values[0][0][tuple[0]]} else if tuple[0]==0 {0.0}
                else {values[field][0][Self::point(tuple[field]).token]+self.byte_soft[field-1][tuple[field]]})
            .sum::<f64>().exp()
    }

    pub(crate) fn tree_mass(&self,event:&ChainEvidence,condition:&ChainEvidence)->f64 {
        self.tuples().iter().filter(|tuple|Self::contains(event,tuple))
            .map(|tuple|self.tree_probability(tuple)*self.tree_soft_weight(tuple,condition)).sum()
    }

    pub(crate) fn tree_law(&self,condition:&ChainEvidence)->Vec<(Tuple,f64)> {
        let total=self.tree_mass(condition,condition);
        self.tuples().into_iter().filter(|tuple|Self::contains(condition,tuple)).map(|tuple| {
            let probability=self.tree_probability(&tuple)*self.tree_soft_weight(&tuple,condition)/total;
            (tuple,probability)
        }).collect()
    }
}

#[test]
fn wave5a_tree_marginals_reopened_field_and_ffbs_match_scalar_cpu() {
    let toy = Toy::random(5003, 2, 8, 2, 3, 1, false);
    let call = toy.call(&device());
    let hidden = ChainEvidence::hidden(2);
    let log_z = |event: &ChainEvidence, condition: &ChainEvidence| toy.tree_log_mass(event, condition);
    close(host(call.log_evidence(std::slice::from_ref(&hidden)))[0], 0.0);
    let mut condition = hidden.clone();
    condition.fields[0][RELATION] = values(&[0, 1]);
    let pass = call.condition_pass(std::slice::from_ref(&condition));
    let denominator = log_z(&condition, &condition);
    let marginals = host(call.marginals(std::slice::from_ref(&condition)).relation);
    for (slot, probabilities) in marginals.chunks(3).enumerate() {
        for (relation, &actual) in probabilities.iter().enumerate() {
            let mut event = condition.clone();
            event.fields[slot][RELATION] = values(&[relation]);
            let expected = if slot == 0 && relation == 2 { 0.0 } else { (log_z(&event, &condition) - denominator).exp() };
            close(actual, expected);
        }
    }

    let mut held = held(&toy);
    held.held[0][0][RELATION] = true;
    let scores = call.held_log_probabilities(&pass, &held).unwrap();
    close(scores[0][0][RELATION].unwrap(), denominator - log_z(&hidden, &condition));
    let mut target = condition.clone();
    target.fields[1][RELATION] = values(&[0]);
    let expected = (log_z(&target, &condition) - denominator).exp();
    close(host(call.event_nll(&[target], std::slice::from_ref(&condition)))[0], -expected.ln());
    let draws = 256;
    let empty = (0..draws).filter(|&seed| {
        let sample = call.sample(&pass, &ChainUniforms::from_seed(seed,call.documents()));
        assert!(sample.documents[0].facts[0][RELATION] <= 1);
        sample.documents[0].facts[1][RELATION] == 0
    }).count();
    let observed = empty as f64 / draws as f64;
    let standard_error = (expected * (1.0 - expected) / draws as f64).sqrt();
    assert!((observed - expected).abs() <= 4.0 * standard_error + 1.0 / draws as f64,
        "FFBS EMPTY rate {observed}, scalar conditional {expected}");
}

fn conditioned(toy:&Toy,e:&ChainEvidence,c:&ChainEvidence)->Vec<(Vec<Tuple>,f64)>{
    let z=toy.tree_log_mass(e,c).exp();toy.sequences().into_iter().filter(|s|Toy::contains(e,s))
        .map(|s|{let p=toy.tree_probability(&s)*toy.soft_weight(&s,c)/z;(s,p)}).collect()
}
fn held(toy:&Toy)->HeldRows {let call=toy.call(&device());HeldRows {relation:call.potentials[0].clone(),endpoints:std::array::from_fn(|f|call.potentials[f+1].clone()),held:vec![vec![[false;5];toy.slots]],byte_sums:None,byte_queries:std::array::from_fn(|_|Tensor::zeros([1,toy.slots,1],&device()))}}

#[test]
fn wave4a_empty_document_rows_never_read_another_documents_slot_cpu() {
    use crate::{plan::SlotPlan, pointer::{SourcePointerContext, SourcePointerDocument}};
    use std::sync::Arc;

    let device=Device::cpu();
    let layout=dre_core::DocumentLayout::packed(vec![vec![1,1]],2);
    let plan=SlotPlan::queries(&layout,&[vec![0,1]]).unwrap();
    let source=[SourcePointerDocument{row:0,document:0,first_token:0,text:"a",token_offsets:&[(0,1)]},
        SourcePointerDocument{row:0,document:1,first_token:1,text:"b",token_offsets:&[(0,1)]}];
    let mut context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),&source,Tensor::zeros([2],&device)).unwrap();
    let circuit=ChainCircuitConfig::new(2).with_states(2).with_gate_groups(2).init(&device);
    let heads=HeadOutputs {
        relations:Tensor::zeros([2,2],&device), relation_log_potential:float(vec![0.5,-0.5],[1,1,2],&device), no_relation:0,
        endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([1,1,3],&device)),
        byte_conditionals:ByteConditionals {queries:Tensor::zeros([4,1,context.byte_classes],&device),
            source:Tensor::zeros([1,3,context.byte_classes],&device)},
        transition_log_gates:float(vec![-0.5,0.5,1.0,0.0],[1,1,2,2],&device),
        initial_log_gates:float(vec![0.25,-0.75],[1,1,2],&device), virtual_evidence:None,
    };
    let call=circuit.call(&context,&heads,0.5);
    assert_eq!(call.counts,[0,1]);
    assert_eq!(host(call.initial_gates.clone()),[0.0,0.0,0.25,-0.75]);
    assert_eq!(&host(call.potentials[0].clone())[..2],&[f64::NEG_INFINITY;2]);
    for field in 0..4 {
        assert!(host(call.byte_law(field).dense().narrow(0,0,1)).iter().all(|&value|value==f64::NEG_INFINITY));
    }
    let log_evidence=host(call.log_evidence(&[ChainEvidence::hidden(0),ChainEvidence::hidden(1)]));
    assert_eq!(log_evidence[0],0.0);
    close(log_evidence[1],0.0);

    // Keep the physical head slot but remove its owner.
    context.slot_documents=Arc::new(vec![Arc::new(vec![None])]);
    let empty=circuit.call(&context,&heads,0.5);
    assert_eq!(empty.dims(),(2,0,2));
    assert_eq!(empty.gates.dims(),[2,0,1,2,2]);
    assert_eq!(host(empty.log_evidence(&[ChainEvidence::hidden(0),ChainEvidence::hidden(0)])),[0.0,0.0]);
}

#[test]
fn wave4a_impossible_plain_and_program_leaves_never_form_nan_cpu() {
    let device=Device::cpu();
    let mut call=Toy::random(4401,1,2,1,2,2,false).call(&device);
    call.potentials[1]=Tensor::full([1,1,2],f32::NEG_INFINITY,&device);
    let point=crate::pointer::PointerEndpoint{token:0,byte_offset:0};
    let mut evidence=ChainEvidence::hidden(1);
    evidence.fields[0][RELATION]=values(&[1]);
    evidence.fields[0][1]=values(&[0]);
    assert_eq!(host(call.log_evidence(std::slice::from_ref(&evidence)))[0],f64::NEG_INFINITY);
    evidence.set_slot_endpoint_pairs(0,0,vec![[point,point]]);
    assert_eq!(host(call.log_evidence(&[evidence]))[0],f64::NEG_INFINITY);

    call.potentials[RELATION]=Tensor::full([1,1,2],f32::NEG_INFINITY,&device);
    let mut empty=ChainEvidence::hidden(1);
    empty.fields[0][RELATION]=values(&[0]);
    assert_eq!(host(call.log_evidence(&[empty]))[0],f64::NEG_INFINITY);
}

#[test]
fn local_empty_normalization_evidence_and_marginals_match_independent_enumeration(){
    for soft in [false,true] {
        let toy=Toy::random(971,2,4,2,3,2,soft);let call=toy.call(&device());let hidden=ChainEvidence::hidden(2);
        close(toy.sequences().iter().map(|s|toy.tree_probability(s)).sum(),1.0);
        let mut evidence=hidden.clone();evidence.fields[0][0]=values(&[0]);evidence.fields[1][0]=values(&[1,2]);
        for e in [hidden.clone(),evidence] {
            close(host(call.log_evidence(&[e.clone()]))[0],toy.tree_log_mass(&e,&e));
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
    let expected=toy.tree_log_mass(&evidence,&evidence);assert!(expected.is_finite());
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
    let a=toy.tree_log_mass(&evidence,&evidence)-toy.tree_log_mass(&ChainEvidence {fields:vec![std::array::from_fn(|_|FieldEvidence::Hidden);3],..evidence.clone()},&evidence);
    assert!(a.is_finite());assert_ne!(toy.tree_log_mass(&other,&other).to_bits(),expected.to_bits());
}

#[test]
fn local_empty_and_non_null_endpoint_are_an_impossible_event(){
    let toy=Toy::random(973,2,2,1,2,2,false);let call=toy.call(&device());let mut e=ChainEvidence::hidden(2);
    e.fields[0][0]=values(&[0]);e.fields[0][1]=values(&[0]);
    assert_eq!(host(call.log_evidence(&[e]))[0],f64::NEG_INFINITY);
}

#[test]
fn h152_circuit_alias_union_intersects_existing_evidence_and_matches_f64_gradient_cpu() {
    check_h152_alias_union(&Device::ndarray());
    check_h152_alias_union(&Device::cpu());
}

fn check_h152_alias_union(device: &Device) {
    use crate::chain_oracle::RawToy;

    let toy = RawToy::new(0.65, false);
    let point = RawToy::point;
    let pair = |start, end| [point(start), point(end)];
    let mut evidence = ChainEvidence::hidden(1);
    evidence.set_slot_endpoint_pairs(0, 0, vec![pair(0, 1), pair(2, 0), pair(1, 2), pair(0, 1)]);
    evidence.set_slot_endpoint_pairs(0, 1, vec![pair(0, 1), pair(2, 0), pair(3, 3)]);
    evidence.fields[0][1] = FieldEvidence::EndpointValues(vec![point(0), point(2)]);
    evidence.supplied_endpoint_mentions = Some(vec![pair(0, 1), pair(2, 0), pair(3, 3)]);
    evidence.slot_absent = vec![vec![TupleSet { relations: vec![1], subjects: vec![pair(2, 0)], objects: vec![pair(3, 3)] }]];
    let allowed = |tuple: &[usize; 5]| tuple[0] == 1 && [
        [0, 1, 0, 1], [0, 1, 2, 0], [0, 1, 3, 3], [2, 0, 0, 1], [2, 0, 2, 0],
    ].contains(&[tuple[1], tuple[2], tuple[3], tuple[4]]);
    let mass = |toy: &RawToy| toy.tuples().iter().filter(|tuple| allowed(tuple)).map(|tuple| toy.tree_probability(tuple)).sum::<f64>();
    let (call, logits) = toy.call(&device.clone().autodiff());
    let score = call.log_evidence(std::slice::from_ref(&evidence));
    close(host(score.clone())[0], mass(&toy).ln());
    let gradients = score.sum().backward();
    let actual = host(logits[1].grad(&gradients).unwrap());
    let epsilon = 1e-5;
    for (offset, actual) in actual.into_iter().take(3).enumerate() {
        let mut plus = RawToy::new(toy.temperature, false);
        let mut minus = RawToy::new(toy.temperature, false);
        plus.byte_logits[1][offset] += epsilon;
        minus.byte_logits[1][offset] -= epsilon;
        close(actual, (mass(&plus).ln() - mass(&minus).ln()) / (2.0 * epsilon));
    }
    let hidden = ChainEvidence::hidden(1);
    let crossed = RawToy::exact([1, 0, 0, 0, 1]);
    assert_eq!(host(call.event_nll(&[crossed], &[evidence]))[0], f64::INFINITY);
    let mut impossible = hidden;
    impossible.set_slot_endpoint_pairs(0, 0, Vec::new());
    assert_eq!(host(call.log_evidence(&[impossible]))[0], f64::NEG_INFINITY);
}

#[test]
fn h152_circuit_mixed_slots_keep_plain_document_scores_and_gradients_cpu() {
    use crate::pointer::PointerEndpoint;

    let toy = Toy::random(1039, 2, 2, 2, 2, 3, false);
    let device = device().autodiff();
    let point = |token| PointerEndpoint { token, byte_offset: 0 };
    let mut union = ChainEvidence::hidden(2);
    union.set_slot_endpoint_pairs(0, 0, vec![[point(0), point(1)], [point(1), point(0)]]);
    let mut plain = ChainEvidence::hidden(2);
    plain.fields[0][1] = FieldEvidence::EndpointValues(vec![point(0), point(1)]);
    let mut mixed = toy.call_repeated(&device, 3);
    mixed.potentials[1] = mixed.potentials[1].clone().require_grad();
    let evidence = [union, plain, ChainEvidence::hidden(2)];
    let inputs = mixed.inputs(&evidence, &evidence);
    let program = inputs.programs[0].as_ref().unwrap();
    assert_eq!(program.sources, [0]);
    assert_eq!(program.plain_documents, [1, 2]);
    assert!(inputs.programs[1].is_none());

    let score = mixed.log_evidence(&evidence);
    let mixed_scores = host(score.clone());
    close(mixed_scores[2], 0.0);
    let gradients = score.sum().backward();
    let mixed_gradient = host(mixed.potentials[1].grad(&gradients).unwrap());
    let per_document = toy.slots * toy.width();
    for (document, evidence) in evidence.into_iter().enumerate() {
        let mut single = toy.call(&device);
        single.potentials[1] = single.potentials[1].clone().require_grad();
        let score = single.log_evidence(&[evidence]);
        close(mixed_scores[document], host(score.clone())[0]);
        let gradients = score.sum().backward();
        let single_gradient = host(single.potentials[1].grad(&gradients).unwrap());
        for (i, expected) in single_gradient.into_iter().enumerate() {
            close(mixed_gradient[document * per_document + i], expected);
        }
    }
}

#[test]
fn h158_ordered_pair_token_support_normalizes_and_keeps_none_and_empty_cpu() {
    check_h158_ordered_token_support(&Device::ndarray());
    check_h158_ordered_token_support(&Device::cpu());
}

fn check_h158_ordered_token_support(device: &Device) {
    let toy = Toy::random(1038, 1, 2, 2, 2, 3, false);
    let device = device.clone().autodiff();
    let mut call = toy.call(&device);
    call.potentials[1] = call.potentials[1].clone().require_grad();
    let mut evidence = ChainEvidence::hidden(1);
    evidence.ordered_endpoints = true;
    let allowed = |tuple: &Tuple| tuple[0] == 0 || [(tuple[1], tuple[2]), (tuple[3], tuple[4])]
        .into_iter().all(|(start, end)| start == 2 || end == 2 || start <= end);
    let sequences = toy.sequences();
    let mass = |toy: &Toy| sequences.iter().filter(|seq| allowed(&seq[0])).map(|seq| toy.tree_probability(seq)).sum::<f64>();
    let score = call.log_evidence(std::slice::from_ref(&evidence));
    let expected = mass(&toy);
    close(host(score.clone())[0], expected.ln());
    close(host(call.event_nll(std::slice::from_ref(&evidence), std::slice::from_ref(&evidence)))[0], 0.0);
    let gradients = score.sum().backward();
    let actual = host(call.potentials[1].grad(&gradients).unwrap());
    let epsilon = 1e-5;
    for (token, actual) in actual.into_iter().enumerate() {
        let mut plus = toy.clone();
        let mut minus = toy.clone();
        plus.potential[1][0][token] += epsilon;
        minus.potential[1][0][token] -= epsilon;
        close(actual, (mass(&plus).ln() - mass(&minus).ln()) / (2.0 * epsilon));
    }
    let marginals = call.marginals(std::slice::from_ref(&evidence));
    let empty = sequences.iter().filter(|seq| seq[0][0] == 0).map(|seq| toy.tree_probability(seq)).sum::<f64>();
    close(host(marginals.empty)[0], empty / expected);
    for (field, marginal) in marginals.endpoints.into_iter().enumerate() {
        let actual = host(marginal);
        close(actual.iter().sum(), 1.0);
        for (token, actual) in actual.into_iter().enumerate() {
            let token_mass = sequences.iter().filter(|seq| allowed(&seq[0]) && seq[0][field + 1] == token)
                .map(|seq| toy.tree_probability(seq)).sum::<f64>();
            close(actual, token_mass / expected);
        }
    }
    let pass = call.condition_pass(&[evidence]);
    for seed in 0..24 {
        let sample = call.sample(&pass, &ChainUniforms::from_seed(seed, call.documents()));
        assert!(allowed(&sample.documents[0].facts[0]));
    }
}

#[test]
fn h158_ordered_pair_real_same_token_requires_positive_raw_width_cpu() {
    use std::sync::Arc;
    use crate::chain_oracle::RawToy;
    use crate::pointer::SourceToken;

    let toy = RawToy::new(0.65, false);
    let (mut call, _) = toy.call(&device());
    let token = SourceToken { document: 0, start: 7, end: 9, valid_offsets: vec![0, 1, 2] };
    call.endpoint_order = Some(EndpointOrder::new(Arc::new(vec![Arc::new(vec![Some(token)])]), vec![(0, 0, 0)]));
    let mut evidence = ChainEvidence::hidden(1);
    evidence.ordered_endpoints = true;
    let allowed = |tuple: &Tuple| tuple[0] == 0 || [(tuple[1], tuple[2]), (tuple[3], tuple[4])]
        .into_iter().all(|(start, end)| start == 3 || end == 3 || start < end);
    let expected = toy.tuples().iter().filter(|tuple| allowed(tuple)).map(|tuple| toy.tree_probability(tuple)).sum::<f64>();
    close(host(call.log_evidence(std::slice::from_ref(&evidence)))[0], expected.ln());
    for tuple in [[1, 0, 1, 2, 3], [1, 1, 1, 2, 3], [1, 2, 0, 2, 3]] {
        let score = host(call.event_nll(&[RawToy::exact(tuple)], std::slice::from_ref(&evidence)))[0];
        if allowed(&tuple) { close((-score).exp(), toy.tree_probability(&tuple) / expected); }
        else { assert_eq!(score, f64::INFINITY); }
    }
}

#[test]
fn wave5a_ordered_pair_partitions_and_adjoints_match_f64_cpu() {
    use std::sync::Arc;
    use crate::{chain_oracle::RawToy, pointer::SourceToken};

    let toy = RawToy::new(0.65, true);
    let mut condition = ChainEvidence::hidden(1);
    condition.ordered_endpoints = true;
    condition.slot_absent = vec![vec![TupleSet {
        relations: vec![1],
        subjects: vec![[RawToy::point(0), RawToy::point(2)]],
        objects: vec![[RawToy::point(3), RawToy::point(3)]],
    }]];
    let mut target = ChainEvidence::hidden(1);
    target.fields[0][RELATION] = values(&[1]);
    target.fields[0][2] = FieldEvidence::EndpointValues(vec![RawToy::point(3)]);

    let tuples = toy.tuples();
    let allowed = |tuple: &Tuple| RawToy::contains(&condition, tuple)
        && (tuple[0] == 0 || [(tuple[1], tuple[2]), (tuple[3], tuple[4])].into_iter()
            .all(|(start, end)| start == 3 || end == 3 || start < end));
    let weighted = |fixture: &RawToy, tuple: &Tuple| {
        let factors = fixture.toy.virtual_values.as_ref().unwrap();
        let mut log_weight = factors[RELATION][0][tuple[RELATION]];
        if tuple[RELATION] != 0 {
            for field in 1..CHAIN_FIELDS {
                let point = RawToy::point(tuple[field]);
                log_weight += factors[field][0][point.token] + fixture.byte_soft[field - 1][tuple[field]];
            }
        }
        fixture.tree_probability(tuple) * log_weight.exp()
    };
    let masses = |fixture: &RawToy| {
        let mut total = 0.0;
        let mut selected = 0.0;
        for tuple in tuples.iter().filter(|tuple| allowed(tuple)) {
            let probability = weighted(fixture, tuple);
            total += probability;
            if tuple[0] == 1 && tuple[2] == 3 { selected += probability; }
        }
        (total.ln(), total.ln() - selected.ln())
    };
    let oracle = |fixture: &RawToy| {
        let (partition, nll) = masses(fixture);
        partition * 0.7 + nll
    };
    let device = Device::ndarray().autodiff();
    let (mut call, logits, potentials) = toy.call_with_potentials(&device);
    call.endpoint_order = Some(EndpointOrder::new(Arc::new(vec![Arc::new(vec![Some(
        SourceToken { document: 0, start: 0, end: 2, valid_offsets: vec![0, 1, 2] },
    )])]), vec![(0, 0, 0)]));
    let partition = call.log_evidence(std::slice::from_ref(&condition));
    let (nll, flow_leaves) = call.event_nll_with_flows(std::slice::from_ref(&target), std::slice::from_ref(&condition));
    let (expected_partition, expected_nll) = masses(&toy);
    close(host(partition.clone())[0], expected_partition);
    close(host(nll.clone())[0], expected_nll);
    let marginals = call.marginals(std::slice::from_ref(&condition));
    let empty = weighted(&toy, &tuples[0]) / expected_partition.exp();
    close(host(marginals.empty)[0], empty);
    let subject_end = host(marginals.endpoints[1].clone());
    close(subject_end[1], (-expected_nll).exp());
    assert!(subject_end[1] > 0.0 && empty > 0.0);

    let grads = (partition * 0.7 + nll).sum().backward();
    let flows = flow_leaves.extract(&grads);
    for (edge_mass, positive_mass) in [(flows.positive, 1.0), (flows.negative, 1.0 - empty)] {
        close(host(edge_mass.initial).iter().sum(), 1.0);
        let states = toy.toy.states;
        for (edge, mass) in host(edge_mass.transition).chunks(states * states).enumerate() {
            close(mass.iter().sum(), if edge == 0 { 0.0 } else { positive_mass });
        }
    }
    let epsilon = 1e-5;
    let derivative = |change: &dyn Fn(&mut RawToy, f64)| {
        let (mut plus, mut minus) = (toy.clone(), toy.clone());
        change(&mut plus, epsilon);
        change(&mut minus, -epsilon);
        (oracle(&plus) - oracle(&minus)) / (2.0 * epsilon)
    };
    for (field, logit) in logits.iter().enumerate() {
        let gradients = host(logit.grad(&grads).unwrap());
        for (byte, &actual) in gradients[..3].iter().enumerate() {
            close(actual, derivative(&|fixture, shift| fixture.byte_logits[field][byte] += shift));
        }
        assert_eq!(&gradients[3..], &[0.0; 3]);
        for (token, actual) in host(potentials[field + 1].grad(&grads).unwrap()).into_iter().enumerate() {
            close(actual, derivative(&|fixture, shift| fixture.toy.potential[field + 1][0][token] += shift));
        }
    }
}

#[test]
fn h158_streaming_ordered_pair_packed_aliases_match_explicit_unions_cpu() {
    use crate::{plan::SlotPlan, pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument}};
    use dre_core::DocumentLayout;

    let device = Device::cpu().autodiff();
    device.seed(158);
    let layout = DocumentLayout::packed(vec![vec![2, 1]], 4);
    let plan = SlotPlan::queries(&layout, &[vec![2, 1]]).unwrap();
    let source = [
        SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "aéz", token_offsets: &[(0, 3), (3, 4)] },
        SourcePointerDocument { row: 0, document: 1, first_token: 2, text: "é", token_offsets: &[(0, 2)] },
    ];
    let point = |token, byte_offset| PointerEndpoint { token, byte_offset };
    let none = point(4, 0);
    // Both aliases of byte 3 remain separate atoms. Neither can end at that same byte.
    let coordinates = [(point(0, 0), 0), (point(0, 1), 1), (point(0, 3), 3),
        (point(1, 0), 3), (point(1, 1), 4), (none, 0)];
    let mut pairs = Vec::new();
    for &(start, start_byte) in &coordinates {
        for &(end, end_byte) in &coordinates {
            if start == none || end == none || (start.token <= end.token && start_byte < end_byte) {
                pairs.push([start, end]);
            }
        }
    }
    let mut ordered = [ChainEvidence::hidden(2), ChainEvidence::hidden(1)];
    ordered[0].ordered_endpoints = true;
    // The explicit role pair API is positive evidence, so compare positive slots on both arms.
    for slot in &mut ordered[0].fields { slot[RELATION] = values(&[1, 2]); }
    ordered[0].fields[1][1] = FieldEvidence::EndpointValues(vec![point(0, 3), point(1, 0)]);
    ordered[0].slot_absent = vec![Vec::new(), vec![TupleSet {
        relations: vec![1],
        subjects: vec![[point(0, 3), point(1, 1)], [point(1, 0), point(1, 1)]],
        objects: vec![[none, point(0, 0)]],
    }]];
    let mut explicit = ordered.clone();
    explicit[0].ordered_endpoints = false;
    for slot in 0..2 {
        for role in 0..2 { explicit[0].set_slot_endpoint_pairs(slot, role, pairs.clone()); }
    }
    let mut target = [ChainEvidence::hidden(2), ChainEvidence::hidden(1)];
    target[0].fields[0][RELATION] = values(&[1]);
    target[0].fields[1][2] = FieldEvidence::EndpointValues(vec![point(1, 1)]);
    target[1].fields[0][RELATION] = values(&[2]);

    let input = |dims: [usize; 3], phase: f32| float((0..dims.iter().product())
        .map(|i| (i as f32 * 0.172 + phase).sin() * 0.4).collect(), dims, &device).require_grad();
    let circuit = ChainCircuitConfig::new(4).with_states(4).with_gate_groups(2).init(&device);
    let run = |condition: &[ChainEvidence]| {
        let encoded = input([1, 4, 4], 0.7);
        let context = SourcePointerContext::new(&plan, encoded.clone(), &source, Tensor::zeros([4], &device)).unwrap();
        let classes = context.byte_classes;
        let relation = input([1, 3, 3], 0.6);
        let endpoints: [_; 4] = std::array::from_fn(|f| input([1, 3, 5], f as f32 + 0.2));
        let byte_query = input([4, 3, classes], 0.1);
        let byte_source = input([1, 5, classes], 0.3);
        let gates = input([1, 3, 4], 0.5);
        let heads = HeadOutputs {
            relations: input([1, 3, 4], 2.2).reshape([3, 4]),
            no_relation: 0,
            relation_log_potential: relation.clone(),
            endpoint_log_potential: endpoints.each_ref().map(|tensor|
                tensor.clone().mask_fill(context.outside.clone(), f32::NEG_INFINITY)),
            byte_conditionals: ByteConditionals { queries: byte_query.clone(), source: byte_source.clone() },
            transition_log_gates: gates.clone().reshape([1, 3, 2, 2]),
            initial_log_gates: input([1, 3, 2], 0.8),
            virtual_evidence: None,
        };
        let call = circuit.call_with_slot_hidden(&context, &heads, 0.65, &input([1, 3, 4], 1.1));
        let partition = call.log_evidence(condition);
        let nll = call.event_nll(&target, condition);
        let query = |slot: usize, field: usize| {
            let conditioned = condition[0].fields[slot].clone();
            let mut observed = conditioned.clone();
            observed[field] = target[0].fields[slot][field].clone();
            SlotQuery { slot, evidence: observed, condition: conditioned }
        };
        let queries = [query(0, RELATION), query(1, 2)];
        let queried = call.slot_queries(condition, 0, &queries, &queries);
        let scores = [
            host(partition.clone()), host(nll.clone()), queried.log_condition, queried.log_evidence,
            queried.relation.into_iter().flatten().collect(),
        ];
        let grads = (partition * 0.7 + nll).sum().backward();
        let derivatives = [encoded, relation, byte_query, byte_source, gates]
            .into_iter().chain(endpoints)
            .map(|tensor| host(tensor.grad(&grads).unwrap())).collect::<Vec<_>>();
        (scores, derivatives)
    };
    let (scores, derivatives) = crate::chain_partial::ORDERED_TEST_CHUNK_ROWS.with(|rows| {
        let previous = rows.replace(Some(2));
        let result = run(&ordered);
        rows.set(previous);
        result
    });
    let (explicit_scores, explicit_derivatives) = run(&explicit);
    for (actual, expected) in scores.iter().chain(&derivatives).zip(explicit_scores.iter().chain(&explicit_derivatives)) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) { close(actual, expected); }
    }
}

#[test]
fn sparse_alias_factors_match_dense_laws_and_gradients_cpu() {
    use burn::tensor::IndexingUpdateOp;
    use crate::{field_state::FieldReference, plan::SlotPlan,
        pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument}};
    use dre_core::DocumentLayout;

    let device=Device::ndarray().autodiff();
    let layout=DocumentLayout::packed(vec![vec![2,3]],5);
    let plan=SlotPlan::queries(&layout,&[vec![2,1]]).unwrap();
    let input=|shape:[usize;3],seed:f32|float((0..shape.iter().product()).map(|i|
        (i as f32 * 0.172 + seed).sin()*0.4).collect(),shape,&device).require_grad();
    let source=[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument{row:0,document:1,first_token:2,text:"xyz",token_offsets:&[(0,1),(1,2),(2,3)]}];
    let circuit=ChainCircuitConfig::new(4).with_states(4).with_gate_groups(2).init(&device);
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let mut condition=[ChainEvidence::hidden(2),ChainEvidence::hidden(1)];
    condition[0].fields[0][1]=FieldEvidence::EndpointValues(vec![point(0,1),point(1,0)]);
    let mut target=condition.clone();
    target[0].fields[1][2]=FieldEvidence::EndpointValues(vec![point(5,0)]); // NONE
    target[1].fields[0][0]=values(&[1]);
    target[1].fields[0][4]=FieldEvidence::EndpointValues(vec![point(3,1),point(4,0)]);
    let run=|dense:bool, gamma:f32| {
        let context=SourcePointerContext::new(&plan,input([1,5,4],0.7),&source,Tensor::zeros([4],&device)).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let factors:[_;4]=std::array::from_fn(|f|input([1,3,reference.maximum_support()],f as f32+0.9));
        let byte_classes=context.byte_classes;
        let byte_query=input([4,3,byte_classes],0.1);
        let byte_source=input([1,6,byte_classes],0.3);
        let heads=HeadOutputs {
            relations:input([1,3,4],2.2).reshape([3,4]),
            relation_log_potential:input([1,3,3],0.6), no_relation:0,
            endpoint_log_potential:std::array::from_fn(|f|input([1,3,6],f as f32+0.2)
                .mask_fill(context.outside.clone(),f32::NEG_INFINITY)),
            byte_conditionals:ByteConditionals {queries:byte_query.clone(),source:byte_source.clone()},
            transition_log_gates:input([1,3,4],0.5).reshape([1,3,2,2]),
            initial_log_gates:input([1,3,2],0.8),
            virtual_evidence:Some(FieldLogFactors {relation:input([1,3,3],0.4),endpoints:reference.alias_factors(factors.clone())}),
        };
        let mut call=circuit.call(&context,&heads,gamma);
        if dense {
            let [documents,slots,tokens,bytes]=call.byte_dims(0);
            let support=reference.maximum_support();
            let endpoint_layout=call.endpoint_layout.as_ref().unwrap();
            let dense=std::array::from_fn(|field| {
                let canonical=call.to_chain(factors[field].clone());
                let rows=call.documents().iter().enumerate().map(|(d, doc)| {
                    let owner=doc.slots[0]; // This packed fixture has one physical row.
                    let (mut boundaries,mut addresses)=(Vec::new(),Vec::new());
                    for boundary in 0..support {
                        for &point in reference.aliases(owner,boundary) {
                            let point=endpoint_layout.point(d,point).unwrap();
                            boundaries.push(boundary as i32);
                            addresses.push((point.token*bytes+point.byte_offset) as i32);
                        }
                    }
                    let count=addresses.len();
                    let factors=canonical.clone().narrow(0,d,1).reshape([slots,support])
                        .select(1,int(boundaries,[count],&device));
                    Tensor::<2>::zeros([slots,tokens*bytes],&device)
                        .select_assign(1,int(addresses,[count],&device),factors,IndexingUpdateOp::Assign)
                }).collect();
                Tensor::cat(rows,0).reshape([documents,slots,tokens,bytes])
            });
            call.virtual_evidence.as_mut().unwrap().byte_factors=Some(ByteFactors::Dense(dense));
        }
        let compact=call.compact_evidence(&condition);
        let conditioned=call.conditioned_bytes(&compact);
        let mut laws=(0..4).map(|field|host(conditioned.byte_law(field).dense())).collect::<Vec<_>>();
        laws.extend(conditioned.virtual_evidence.unwrap().values.map(host));
        let posterior=call.condition_pass(&condition).canonical_marginals(&reference).unwrap();
        laws.push(host(posterior.log_relation));
        laws.extend(posterior.log_endpoints.map(host));
        laws.push(host(call.documents_subset(&[0]).log_evidence(&condition[..1])));
        let loss=call.event_nll(&target,&condition);
        let z=call.log_evidence(&condition);
        laws.push(host(loss.clone()));
        laws.push(host(z.clone()));
        let grads=(loss.sum()+z.sum()*0.37).backward();
        let mut gd=factors.each_ref().map(|factor|host(factor.grad(&grads).unwrap())).to_vec();
        assert!(gd.iter().all(|field|field.iter().any(|&value| value != 0.0)));
        gd.push(host(byte_query.grad(&grads).unwrap()));
        gd.push(host(byte_source.grad(&grads).unwrap()));
        (laws,gd)
    };
    for gamma in [1.0,0.37] {
        let (sparse, sparse_grad)=run(false,gamma);
        let (dense, dense_grad)=run(true,gamma);
        assert_eq!(sparse,dense);
        assert_eq!(sparse_grad.len(),dense_grad.len());
        for (field,(sparse,dense)) in sparse_grad.iter().zip(&dense_grad).enumerate() {
            assert_eq!(sparse.len(),dense.len());
            for (index,(&sparse,&dense)) in sparse.iter().zip(dense).enumerate() {
                assert!((sparse-dense).abs()<=1e-6,
                    "gradient {field}[{index}] at gamma={gamma}: {sparse} vs {dense}");
            }
        }
    }
}

#[test]
fn compact_endpoints_match_full_width_on_a_packed_row_cpu() {
    use std::sync::Arc;
    use crate::{field_state::FieldReference, plan::SlotPlan,
        pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument}};
    use dre_core::DocumentLayout;

    let device=Device::ndarray().autodiff();
    let lengths=[2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3];
    let tokens=lengths.iter().sum::<usize>();
    let width=tokens+1;
    let counts=[2,1,1,1,0,1,1,1,0,0,0,0,0,0,0,1];
    let slots=counts.iter().sum::<usize>();
    let layout=DocumentLayout::packed(vec![lengths.to_vec()],tokens);
    let plan=SlotPlan::queries(&layout,&[counts.to_vec()]).unwrap();
    let fixture=|shape:[usize;3],seed:f32|float((0..shape.iter().product()).map(|i|
        (i as f32 * 0.172 + seed).sin()*0.4).collect(),shape,&device).require_grad();
    let offsets=lengths.map(|length|(0..length).map(|t|(t,t+1)).collect::<Vec<_>>());
    let source=lengths.iter().enumerate().scan(0,|start,(document,&length)|{
        let entry=SourcePointerDocument{row:0,document,first_token:*start,text:&"abc"[..length],token_offsets:&offsets[document]};
        *start+=length;
        Some(entry)
    }).collect::<Vec<_>>();
    let circuit=ChainCircuitConfig::new(4).with_states(4).with_gate_groups(2).init(&device);
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let mut evidence=counts.map(ChainEvidence::hidden);
    evidence[0].fields[0][1]=FieldEvidence::EndpointValues(vec![point(0,1),point(1,0)]);
    evidence[0].fields[1][0]=values(&[0]);
    evidence[0].fields[1][3]=values(&[width]); // inactive, distinct from NONE
    evidence[2].fields[0][0]=values(&[1,2]);
    evidence[2].fields[0][3]=values(&[5,tokens]);
    let last_document=lengths.len()-1;
    let last=tokens-lengths[last_document];
    let pair=[point(last,0),point(last+2,1)];
    evidence[last_document].supplied_endpoint_mentions=Some(vec![pair]);
    evidence[last_document].slot_absent=vec![vec![TupleSet {relations:vec![2],subjects:vec![pair],objects:vec![pair]}]];
    let mut target=counts.map(ChainEvidence::hidden);
    target[0].fields[0][0]=values(&[1]);
    target[2].fields[0][2]=FieldEvidence::EndpointValues(vec![point(6,1)]);
    target[last_document].fields[0][0]=values(&[1]);
    let same=|a:Vec<f64>,b:Vec<f64>| {
        assert_eq!(a.len(),b.len());
        for (x,y) in a.into_iter().zip(b) { if x!=y { close(x,y); } }
    };
    for gamma in [1.0,0.37] {
        let run=|dense:bool,expected_width| {
            let encoded=fixture([1,tokens,4],0.7);
            let mut context=SourcePointerContext::new(&plan,encoded.clone(),&source,Tensor::zeros([4],&device)).unwrap();
            let reference=FieldReference::new(&plan,&context).unwrap();
            // The full-width oracle admits every source token into each table. The head's ordinary
            // document mask still gives other documents zero mass, as in the original circuit layout.
            if dense {context.document_ranges=Arc::new(vec![Arc::new(vec![(0,tokens-1);lengths.len()])]);}
            let byte_classes=context.byte_classes;
            let relation=fixture([1,slots,3],0.6);
            let endpoint:[_;4]=std::array::from_fn(|f|fixture([1,slots,width],f as f32 + 0.2));
            let byte_query=fixture([4,slots,byte_classes],0.1);
            let byte_source=fixture([1,width,byte_classes],0.3);
            let byte_factors:[_;4]=std::array::from_fn(|f| fixture([1,slots,reference.maximum_support()],f as f32+0.9));
            let heads=HeadOutputs {
                relations:fixture([1,3,4],2.2).reshape([3,4]),
                relation_log_potential:relation.clone(),no_relation:0,
                endpoint_log_potential:endpoint.each_ref().map(|t|t.clone().mask_fill(context.outside.clone(),f32::NEG_INFINITY)),
                byte_conditionals:ByteConditionals {queries:byte_query.clone(),source:byte_source.clone()},
                transition_log_gates:fixture([1,slots,4],0.5).reshape([1,slots,2,2]),
                initial_log_gates:fixture([1,slots,2],0.8),
                virtual_evidence:Some(FieldLogFactors {relation:fixture([1,slots,3],0.4),
                    endpoints:reference.alias_factors(byte_factors.clone())}),
            };
            let call=circuit.call(&context,&heads,gamma);
            assert_eq!(call.tables[1].dims(),[lengths.len(),expected_width,4]);
            assert_eq!(call.potentials[1].dims(),[lengths.len(),2,expected_width]);
            assert_eq!(call.byte_dims(0),[lengths.len(),2,expected_width,byte_classes]);
            let pass=call.condition_pass(&evidence);
            let posterior=pass.canonical_marginals(&reference).unwrap();
            let uniforms=ChainUniforms::from_seed(22,call.documents());
            let draws=call.sample(&pass,&uniforms);
            let proposals=call.proposal_log_probabilities(&pass,&draws);
            let subset=call.documents_subset(&[0]);
            assert_eq!(subset.tables[1].dims()[1],if dense{width}else{lengths[0]+1});
            let subset_pass=subset.condition_pass(&evidence[..1]);
            let subset_uniforms=ChainUniforms{documents:vec![uniforms.documents[0].clone()]};
            assert_eq!(subset.sample(&subset_pass,&subset_uniforms).documents,[draws.documents[0].clone()]);
            let query=SlotQuery{slot:0,evidence:target[0].fields[0].clone(),condition:evidence[0].fields[0].clone()};
            let queries=call.slot_queries(&evidence,0,&[query.clone()],&[query]);
            let mut held=HeldRows {
                relation:relation.clone(),endpoints:heads.endpoint_log_potential.clone(),
                byte_queries:std::array::from_fn(|f|byte_query.clone().slice([f..f+1]).reshape([1,slots,byte_classes])),
                held:counts.iter().map(|&n|vec![[false;CHAIN_FIELDS];n]).collect(),byte_sums:call.byte_sums(),
            };
            held.held[0][0][1]=true;
            held.held[2][0][3]=true;
            let held_scores=call.held_log_probabilities(&pass,&held).unwrap();
            let held_marginals=pass.left_out_canonical_marginals(&held.held,&held,&reference).unwrap();
            let value=host(call.log_evidence(&evidence));
            let loss=call.event_nll(&target,&evidence);
            let objective=host(loss.clone());
            let grads=loss.sum().backward();
            let mut gradient=vec![host(encoded.grad(&grads).unwrap()),host(relation.grad(&grads).unwrap()),
                host(byte_query.grad(&grads).unwrap()),host(byte_source.grad(&grads).unwrap())];
            for f in 0..4 {
                gradient.push(host(endpoint[f].grad(&grads).unwrap()));
                gradient.push(host(byte_factors[f].grad(&grads).unwrap()));
                gradient.push(host(circuit.endpoint_projection[f].weight.grad(&grads).unwrap()));
            }
            (value,objective,posterior,draws,proposals,held_scores,held_marginals,queries,gradient)
        };
        let (z,nll,marginal,draws,scores,held,revised,queries,grad)=run(false,4);
        let (full_z,full_nll,full_marginal,full_draws,full_scores,full_held,full_revised,full_queries,full_grad)=run(true,width);
        same(z,full_z);
        same(nll,full_nll);
        same(host(marginal.log_relation),host(full_marginal.log_relation));
        for (a,b) in marginal.log_endpoints.into_iter().zip(full_marginal.log_endpoints) { same(host(a),host(b)); }
        for (a,b) in marginal.log_aliases.into_iter().zip(full_marginal.log_aliases) { same(host(a),host(b)); }
        assert_eq!(draws,full_draws);
        for (a,b) in scores.into_iter().flatten().flatten().zip(full_scores.into_iter().flatten().flatten())
            .chain(held.into_iter().flatten().flatten().zip(full_held.into_iter().flatten().flatten())) {
            match (a,b) { (Some(a),Some(b))=>close(a,b), (None,None)=>(), _=>panic!("score masks differ") }
        }
        assert_eq!(revised.len(),full_revised.len());
        for ((f,a),(g,b)) in revised.into_iter().zip(full_revised) {
            assert_eq!(f,g);
            for (p,q) in a.log_endpoints.into_iter().zip(b.log_endpoints) { same(host(p),host(q)); }
        }
        same(queries.log_condition,full_queries.log_condition);
        same(queries.log_evidence,full_queries.log_evidence);
        for (a,b) in queries.relation.into_iter().zip(full_queries.relation) {same(a,b);}
        for (a,b) in grad.into_iter().zip(full_grad) { same(a,b); }
    }
}

#[test]
fn conditional_scores_leave_one_out_and_dependence_match_enumeration(){
    let toy=Toy::random(974,3,2,2,3,1,true);let call=toy.call(&device());let mut condition=ChainEvidence::hidden(3);
    condition.fields[1][0]=values(&[0]);let pass=call.condition_pass(&[condition.clone()]);
    let draw=call.sample(&pass,&ChainUniforms::from_seed(5,call.documents()));let mut held=held(&toy);held.held[0][1][0]=true;
    let proposal=call.proposal_log_probabilities(&pass,&draw);let held_scores=call.held_log_probabilities(&pass,&held).unwrap();let denominator=toy.tree_log_mass(&condition,&condition);
    let mut candidates=Vec::new();
    for slot in 0..3 {for field in 0..5 {
        if condition.fields[slot][field]!=FieldEvidence::Hidden {continue;}
        let at=FieldRef {slot,field};candidates.push(at);let mut event=condition.clone();event.fields[slot][field]=values(&[draw.documents[0].facts[slot][field]]);
        close(proposal[0][slot][field].unwrap(),toy.tree_log_mass(&event,&condition)-denominator);
    }}
    let mut rest=condition.clone();rest.fields[1][0]=FieldEvidence::Hidden;
    close(held_scores[0][1][0].unwrap(),toy.tree_log_mass(&condition,&condition)-toy.tree_log_mass(&rest,&condition));
    let delta=call.dependence(&pass,&draw,&[candidates.clone()]);let mut all=condition.clone();
    for at in &candidates {all.fields[at.slot][at.field]=values(&[draw.documents[0].facts[at.slot][at.field]]);}
    for (i,at) in candidates.iter().enumerate(){
        let mut rest=all.clone();rest.fields[at.slot][at.field]=FieldEvidence::Hidden;
        let mut alone=condition.clone();alone.fields[at.slot][at.field]=all.fields[at.slot][at.field].clone();
        let expected=((toy.tree_log_mass(&all,&condition)-toy.tree_log_mass(&rest,&condition))-(toy.tree_log_mass(&alone,&condition)-denominator)).abs();
        close(delta[0][i],expected);
    }
}

#[test]
fn intrinsic_flows_and_reach_match_independent_f64_weight_derivatives(){
    let toy=Toy::random(975,3,2,2,3,1,true);let call=toy.call(&device());let hidden=ChainEvidence::hidden(3);let mut target=hidden.clone();
    target.fields[1][0]=values(&[0]);target.fields[2][0]=values(&[1]);
    let flows=call.flows(&[target.clone()],&[hidden.clone()],&[1.0]);
    for (e,flow) in [(&target,flows.positive),(&hidden,flows.negative)] {
        let initial=host(flow.initial);let transition=host(flow.transition.sum_dim(0));let eps=1e-5f64;
        for z in 0..toy.states {let mut plus=toy.clone();let mut minus=toy.clone();plus.initial[z]*=eps.exp();minus.initial[z]*=(-eps).exp();
            close(initial[z],(plus.tree_log_mass(e,&hidden)-minus.tree_log_mass(e,&hidden))/(2.0*eps));
            for to in 0..toy.states {let mut plus=toy.clone();let mut minus=toy.clone();plus.transition[z][to]*=eps.exp();minus.transition[z][to]*=(-eps).exp();
                close(transition[z*toy.states+to],(plus.tree_log_mass(e,&hidden)-minus.tree_log_mass(e,&hidden))/(2.0*eps));
            }
        }
    }
    let plain=Toy::random(976,3,2,2,3,1,false);let reach=plain.call(&device()).reach(&[hidden.clone()],&[1.0]);
    close(host(reach.initial).iter().sum(),1.0);
    let expected=plain.sequences().iter().map(|s|plain.tree_probability(s)*(2+4*s.iter().filter(|t|t[0]!=0).count()) as f64).sum();
    close(host(reach.transition).iter().sum(),expected);
}

#[test]
fn neural_gradient_beyond_empty_matches_independent_enumeration(){
    let toy=Toy::random(977,2,2,2,3,2,true);let hidden=ChainEvidence::hidden(2);let mut target=hidden.clone();
    target.fields[0][0]=values(&[0]);target.fields[1]=[values(&[1]),values(&[0]),values(&[1]),values(&[1]),values(&[0])];
    let mut call=toy.call(&device().autodiff());call.potentials=call.potentials.map(|t|t.require_grad());call.tables=call.tables.map(|t|t.require_grad());
    let (loss,leaves)=call.event_nll_with_flows(&[target.clone()],&[hidden.clone()]);let grads=loss.sum().backward();
    let loss=|toy:&Toy|toy.tree_log_mass(&hidden,&hidden)-toy.tree_log_mass(&target,&hidden);let eps=1e-5;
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
    for sequence in toy.sequences(){close(toy.tree_probability(&sequence),split.tree_probability(&sequence));}
    close(host(toy.call(&device()).log_evidence(&[hidden.clone()]))[0],host(split.call(&device()).log_evidence(&[hidden]))[0]);
}

/// The production grouped product and its transpose against the dense matrix.
fn group_wise_gated_product_equals_dense(plain:&Device) {
    let (rows,states)=(6,8);
    let values=|n:usize,seed:f32|(0..n).map(|i|((i as f32+seed)*0.731).sin().abs()+0.05).collect::<Vec<_>>();
    let x=float(values(rows*states,0.3),[rows,states],plain);
    let w=float(values(states*states,1.7),[states,states],plain);
    for groups in [1,2,4,8] {
        let width=states/groups;
        let e=float(values(rows*groups*groups,2.9),[rows,groups,groups],plain);
        let dense=w.clone().reshape([1,states,states])
            *e.clone().reshape([rows,groups,1,groups,1]).expand([rows,groups,width,groups,width]).reshape([rows,states,states]);
        let product=crate::chain_gated::GroupedTransition::new(w.clone().log(),groups);
        for transposed in [false,true] {
            let weights=if transposed {dense.clone().swap_dims(1,2)} else {dense.clone()};
            let expected=x.clone().reshape([rows,1,states]).matmul(weights).reshape([rows,states]);
            let actual=product.product(x.clone().log(),e.clone().log(),transposed).exp();
            for (a,b) in host(actual).into_iter().zip(host(expected)) {
                assert!((a-b).abs()<=1e-5*b.abs().max(1.0),"{a} vs {b}");
            }
        }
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
        let expected=(toy.tree_log_mass(&event,&condition)-toy.tree_log_mass(&condition,&condition)).exp();
        close(marginal[7],expected);probabilities.push(expected);
    }
    close(probabilities[0]-probabilities[1],6.4*0.8f64.powi(2)/11.0);
}

#[test]
fn raw_byte_joint_scores_and_probability_sums_match_independent_enumeration() {
    use crate::chain_oracle::RawToy;
    for temperature in [1.0,0.65] {for soft in [false,true] {
        let toy=RawToy::new(temperature,soft);let (call,_)=toy.call(&device());
        let hidden=ChainEvidence::hidden(1);let denominator=toy.tree_mass(&hidden,&hidden);
        close(toy.tuples().iter().map(|tuple|toy.tree_probability(tuple)).sum(),1.0);
        let mut total=0.0;
        for tuple in toy.tuples() {
            let exact=RawToy::exact(tuple);
            let actual=(-host(call.event_nll(&[exact.clone()],&[hidden.clone()]))[0]).exp();
            close(actual,toy.tree_mass(&exact,&hidden)/denominator);total+=actual;
        }
        close(total,1.0);
        for condition in RawToy::conditions() {
            close(host(call.log_evidence(&[condition.clone()]))[0],toy.tree_mass(&condition,&condition).ln());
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
            let law=toy.tree_law(&condition);
            let actual=call.canonical_field_marginals(&[condition.clone()],&reference).unwrap();
            let relation=host(actual.log_relation.exp());
            let aliases=actual.log_aliases.map(|log|host(log.exp()));
            close(relation.iter().sum(),1.0);
            for value in 0..2 {
                close(relation[value],law.iter().filter(|(tuple,_)|tuple[0]==value).map(|(_,p)|p).sum());
            }
            for (field,marginal) in actual.log_endpoints.into_iter().enumerate() {
                let marginal=host(marginal.exp());assert_eq!(marginal.len(),5);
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
        let law=toy.tree_law(&condition);let pass=call.condition_pass(&[condition.clone()]);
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
                let scores=call.proposal_log_probabilities(&pass,&draw);
                let denominator=toy.tree_mass(&condition,&condition).ln();
                let candidates=(0..5).filter(|&field|condition.fields[0][field]==FieldEvidence::Hidden)
                    .map(|field|FieldRef {slot:0,field}).collect::<Vec<_>>();
                let mut all=condition.clone();
                for at in &candidates {
                    let exact=if at.field==0 {FieldEvidence::Values(vec![tuple[0]])}
                        else if tuple[0]==0 {FieldEvidence::Values(vec![2])}
                        else {FieldEvidence::EndpointValues(vec![RawToy::point(tuple[at.field])])};
                    let mut event=condition.clone();event.fields[0][at.field]=exact.clone();
                    close(scores[0][0][at.field].unwrap(),toy.tree_mass(&event,&condition).ln()-denominator);
                    all.fields[0][at.field]=exact;
                }
                let dependence=call.dependence(&pass,&draw,&[candidates.clone()]);
                for (index,at) in candidates.iter().enumerate() {
                    let mut rest=all.clone();rest.fields[0][at.field]=FieldEvidence::Hidden;
                    let mut alone=condition.clone();alone.fields[0][at.field]=all.fields[0][at.field].clone();
                    let expected=((toy.tree_mass(&all,&condition).ln()-toy.tree_mass(&rest,&condition).ln())
                        -(toy.tree_mass(&alone,&condition).ln()-denominator)).abs();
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
