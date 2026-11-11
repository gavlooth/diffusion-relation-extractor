//! Controlled synthetic exercise of the shared state/step, not a second denoising model.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::module::ModuleVisitor;
use burn::store::{BurnpackStore, ModuleSnapshot};
use serde::Deserialize;
use serde_json::{Value, json};
use crate::field_state::{FieldAssignment, FieldConstraint, FieldCorruption, FieldReference, FieldState};

const FIXTURE: &str = include_str!("../tests/fixtures/soft_diffusion_synthetic.json");
const SEED: u64 = 20261111016;
const CHECKPOINTS: [usize; 4] = [40, 48, 56, 64];
#[derive(Deserialize)]
struct Corpus { policy: String, relations: Vec<String>, documents: Vec<Document> }
#[derive(Deserialize)]
struct Document {
    split: String, id: String, text: String, token_offsets: Vec<(usize, usize)>,
    gold: Vec<Fact>, target_slot: usize, record_sha256: String,
}
#[derive(Deserialize)]
struct Fact { relation: usize, subject: [usize; 2], object: [usize; 2], endpoints: [[usize; 2]; 4] }
struct Data {
    documents: Vec<Document>, entities: Vec<[Vec<usize>; 3]>, layout: BatchLayout, plan: SlotPlan,
    slots: SlotTensors, features: Tensor<3>, context: SourcePointerContext, reference: FieldReference,
    domains: RelationDomains, relations: Tensor<2>,
}
impl Data {
    fn new(documents: Vec<Document>, head: &TripletDenoiser) -> Self {
        let device = head.source_query.val().inner().device();
        let tokens = documents[0].token_offsets.len(); let batch = documents.len(); let hidden = 16;
        assert!(documents.iter().all(|d| d.token_offsets.len() == tokens && d.target_slot == 1 && d.gold.len() == 2));
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&vec![tokens; batch], tokens), &device);
        let plan = SlotPlan::queries(&layout.host, &vec![vec![3]; batch]).unwrap(); let slots = plan.tensors(&device);
        let mut features = Vec::with_capacity(batch * tokens * hidden); let mut entities = Vec::with_capacity(batch);
        for document in &documents {
            let words = document.text.split(' ').collect::<Vec<_>>(); assert_eq!(words.len(), tokens);
            let names = [words[0], words[2], words[8]];
            assert!(words[6]=="red"||words[6]=="blue");
            assert!(document.gold.iter().all(|fact|fact.relation==usize::from(words[6]=="blue")),"frozen source context and both gold relations agree");
            entities.push(std::array::from_fn(|entity| words.iter().enumerate().filter_map(|(i, word)| (*word == names[entity]).then_some(i)).collect()));
            for (position, word) in words.iter().enumerate() {
                let hash = dre_text::source::sha256_hex(&dre_text::source::sha256(word.as_bytes()));
                for channel in 0..hidden {
                    let value = match channel {
                        0 => u8::from(*word == "red") as f32, 1 => u8::from(*word == "blue") as f32,
                        2 => u8::from(*word == "sees") as f32, 3 => u8::from(*word == "inherits") as f32,
                        4 => u8::from(*word == "is") as f32, 5 => u8::from(names.contains(word)) as f32,
                        6..=11 => position_features(position, 6).nth(channel - 6).unwrap(),
                        _ => (u8::from_str_radix(&hash[(channel - 12) * 2..(channel - 11) * 2], 16).unwrap() as f32 / 255.0 - 0.5) * 0.1,
                    };
                    features.push(value);
                }
            }
            assert_eq!(&document.text[document.gold[0].subject[0]..document.gold[0].subject[1]], names[0]);
            assert_eq!(&document.text[document.gold[0].object[0]..document.gold[0].object[1]], names[1]);
            assert_eq!(&document.text[document.gold[1].object[0]..document.gold[1].object[1]], names[2]);
        }
        let features = float(features, [batch, tokens, hidden], &device);
        let source = documents.iter().enumerate().map(|(row, document)| crate::pointer::SourcePointerDocument {
            row, document: 0, first_token: 0, text: &document.text, token_offsets: &document.token_offsets,
        }).collect::<Vec<_>>();
        let context = SourcePointerContext::new(&plan, features.clone(), &source, head.pointer_head.none.val().inner()).unwrap();
        let reference = FieldReference::new(&plan, &context).unwrap();
        let domains = RelationDomains::all(&plan, 3, 2, &device);
        let relations = float((0..3 * hidden).map(|i| if i % hidden == i / hidden { 1.0 } else { 0.0 }).collect(), [3, hidden], &device);
        Self { documents, entities, layout, plan, slots, features, context, reference, domains, relations }
    }
    fn inputs(&self, head: &TripletDenoiser) -> (SourcePointerContext, TripletSourceCache, FieldReference, Tensor<2>) {
        let training = head.source_query.val().device().is_autodiff();
        let features = if training { self.features.clone().autodiff() } else { self.features.clone() };
        let mut context = self.context.clone(); context.h_final = features.clone();
        context.values = Tensor::cat(vec![features.clone(), head.pointer_head.none.val().reshape([1, 1, 16]).expand([self.plan.batch(), 1, 16])], 1);
        if training { context.prior = context.prior.autodiff(); context.offset_features = context.offset_features.autodiff(); }
        let cache = head.prepare(features.clone(), features, &self.layout);
        let relations = if training { self.relations.clone().autodiff() } else { self.relations.clone() };
        (context, cache, self.reference.detached_for(training), relations)
    }
    fn assignment(&self, owner: usize) -> FieldAssignment {
        let document = owner / 3; let slot = owner % 3;
        if slot == 2 { return FieldAssignment { relation: 2, endpoints: [PointerEndpoint { token: self.context.none, byte_offset: 0 }; 4] }; }
        let fact = &self.documents[document].gold[slot];
        FieldAssignment { relation: fact.relation, endpoints: fact.endpoints.map(|p| PointerEndpoint { token: p[0], byte_offset: p[1] }) }
    }
}
#[derive(Clone, Copy)]
enum Event { Fact { relation: usize, subject: usize, object: usize }, Relation(usize), Empty }
fn events(data: &Data, requests: &[(usize, Event)], device: &Device) -> (JointGoldEvents, Vec<Vec<[usize; 4]>>) {
    let mut owners = Vec::new(); let mut coordinates = Vec::new(); let mut groups = Vec::new(); let mut known = Vec::new(); let mut bytes = Vec::new();
    for (group, &(owner, event)) in requests.iter().enumerate() {
        let document = owner / 3;
        match event {
            Event::Fact { relation, subject, object } => {
                known.extend([true; 5]);
                for &s in &data.entities[document][subject] { for &o in &data.entities[document][object] {
                    owners.push(owner as i64); groups.push(group as i64); coordinates.extend([relation as i64, s as i64, s as i64, o as i64, o as i64]);
                    let spans = &data.documents[document].token_offsets;
                    bytes.push(vec![[0, spans[s].1 - spans[s].0, 0, spans[o].1 - spans[o].0]]);
                }}
            }
            Event::Relation(relation) => {
                known.extend([true, false, false, false, false]); owners.push(owner as i64); groups.push(group as i64);
                coordinates.extend([relation as i64, 0, 0, 0, 0]); bytes.push(vec![[0; 4]]);
            }
            Event::Empty => {
                known.extend([true, false, false, false, false]); owners.push(owner as i64); groups.push(group as i64);
                coordinates.extend([2, 0, 0, 0, 0]); bytes.push(vec![[0; 4]]);
            }
        }
    }
    (JointGoldEvents::from_host(owners, coordinates, groups, known, requests.len(), device), bytes)
}
fn nll(step: &TripletRound, data: &Data, requests: &[(usize, Event)]) -> Vec<f32> {
    let (gold, bytes) = events(data, requests, &step.hidden.device()); let output = values(&step.raw_event_nll(&gold, &bytes));
    assert!(output.iter().all(|x| x.is_finite() && *x >= -1.0e-5), "finite legal event NLL"); output
}
fn target_nll(step: &TripletRound, data: &Data) -> Vec<f32> {
    nll(step, data, &(0..data.documents.len()).map(|d| (d * 3 + 1, Event::Relation(data.documents[d].gold[1].relation))).collect::<Vec<_>>())
}
fn check_state(state: &FieldState) {
    let relation = values(&state.relation); let [batch, queries, labels] = state.relation.dims(); let width = state.token[0].dims()[2]; let classes = state.byte.dims()[3];
    let tokens = state.token.each_ref().map(values); let bytes = values(&state.byte);
    assert!(!state.relation.is_tracked() && state.token.iter().all(|x| !x.is_tracked()) && !state.byte.is_tracked());
    for owner in 0..batch * queries {
        let r = &relation[owner * labels..(owner + 1) * labels]; let e = r[state.no_relation];
        assert!(r.iter().all(|x| x.is_finite() && *x >= 0.0)); assert!((r.iter().sum::<f32>() - 1.0).abs() < 5.0e-5);
        for field in 0..4 {
            let t = &tokens[field][owner * width..(owner + 1) * width]; let b = &bytes[(owner * 4 + field) * classes..(owner * 4 + field + 1) * classes];
            assert!(t.iter().chain(b).all(|x| x.is_finite() && *x >= 0.0));
            assert!((t.iter().sum::<f32>() + e - 1.0).abs() < 5.0e-5); assert!((b.iter().sum::<f32>() + e - 1.0).abs() < 5.0e-5);
        }
    }
}
fn context_snapshot(context:&SourcePointerContext)->Vec<Vec<f32>>{
    vec![values(&context.h_final),values(&context.values),values(&context.prior),values(&context.offset_features),
        values(&context.outside.clone().float()),values(&context.byte_outside.clone().float())]
}
fn entity_names(documents:&[Document])->BTreeSet<&str>{
    documents.iter().flat_map(|d|d.text.split(' ').enumerate().filter_map(|(i,word)|[0,2,8].contains(&i).then_some(word))).collect()
}
fn step(head: &TripletDenoiser, data: &Data, context: &SourcePointerContext, cache: &TripletSourceCache,
    reference: &FieldReference, relations: &Tensor<2>, state: &FieldState) -> TripletRound {
    head.step(&data.plan, &data.slots, cache, context, relations, &data.domains, state, reference, None).unwrap()
}
fn trajectory(head: &TripletDenoiser, data: &Data, state: FieldState) -> (TripletRound, TripletRound) {
    let (context, cache, reference, relations) = data.inputs(head); let mut state = state;
    let source_before=context_snapshot(&context);
    let first = step(head, data, &context, &cache, &reference, &relations, &state); let mut last = first.clone();
    for k in 1..4 { let prediction = last.predicted_state(); check_state(&prediction); state.advance(&prediction, 0.5).unwrap(); check_state(&state); last = step(head, data, &context, &cache, &reference, &relations, &state); assert!(k < 4); }
    assert_eq!(source_before,context_snapshot(&context),"shared CUDA source/context is immutable through reverse steps");
    (first, last)
}
fn diagnostic_state(data: &Data, kind: &str, k: usize) -> FieldState {
    let mut corruptions = vec![None; data.plan.batch() * 3];
    for document in 0..data.documents.len() {
        let slot = if kind == "neighbor" || kind == "neighbor-wrong" { 0 } else { 1 }; let owner = document * 3 + slot;
        let mut values = data.assignment(owner); let mut shown = [false; 5];
        if kind == "reveal" { for field in 0..k { shown[field + 1] = true; } }
        else { shown[0] = true; if kind == "wrong" || kind == "neighbor-wrong" { values.relation = 1 - values.relation; } }
        corruptions[owner] = Some(FieldCorruption { values, shown, sharpness: [if kind == "reveal" { 1.0 } else { 0.9 }; 5] });
    }
    FieldState::from_shown(&data.plan, &data.domains, &data.reference, 3, 2, &corruptions).unwrap()
}
fn quality(step: &TripletRound, data: &Data) -> Vec<Value> {
    let mut requests = Vec::new();
    for document in 0..data.documents.len() { for slot in 0..3 {
        for relation in 0..2 { for subject in 0..3 { for object in 0..3 { requests.push((document * 3 + slot, Event::Fact { relation, subject, object })); }}}
        requests.push((document * 3 + slot, Event::Empty));
    }}
    let candidates = nll(step, data, &requests);
    let gold_requests = (0..data.documents.len()).flat_map(|d| (0..2).map(move |slot| (d * 3 + slot, Event::Fact { relation: data.documents[d].gold[slot].relation, subject: 0, object: slot + 1 }))).collect::<Vec<_>>();
    let gold = nll(step, data, &gold_requests);
    (0..data.documents.len()).map(|document| {
        let mut emitted = Vec::new(); let mut invalid=0;
        for slot in 0..3 {
            let row = &candidates[(document * 3 + slot) * 19..(document * 3 + slot + 1) * 19];
            let chosen = (0..19).min_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
            if chosen != 18 {
                let subject=chosen%9/3;let object=chosen%3;let spans=&data.documents[document].token_offsets;
                let coherent=[subject,object].into_iter().all(|entity|{
                    let token=data.entities[document][entity][0];
                    data.context.coherent_span(document,slot,PointerEndpoint{token,byte_offset:0},
                        PointerEndpoint{token,byte_offset:spans[token].1-spans[token].0}).is_some()
                });
                if coherent{emitted.push(chosen);}else{invalid+=1;}
            }
            assert!(row.iter().map(|x| (-x).exp()).sum::<f32>() <= 1.0 + 5.0e-5, "candidate events retain full circuit normalization, never pool renormalization");
        }
        let unique = emitted.iter().copied().collect::<BTreeSet<_>>(); let relation = data.documents[document].gold[0].relation;
        let truth = [relation * 9 + 1, relation * 9 + 2]; let tp = unique.iter().filter(|candidate| truth.contains(candidate)).count();
        json!({"gold_nll": f64::from(gold[document * 2] + gold[document * 2 + 1]), "tp": tp, "fp": unique.len() - tp, "fn_": 2 - tp,
            "repeated": emitted.len() - unique.len(), "invalid": invalid, "candidate_count": 19, "selection": "minimum exact event NLL including EMPTY; unique facts, no scorer"})
    }).collect()
}
fn evaluate(head: &TripletDenoiser, data: &Data, checkpoint: usize) -> Vec<Value> {
    let hidden = FieldState::hidden(&data.plan, &data.domains, &data.reference, 3, 2).unwrap(); let (first, last) = trajectory(head, data, hidden);
    let first_counts = quality(&first, data); let last_counts = quality(&last, data);
    let (wrong_first, wrong_last) = trajectory(head, data, diagnostic_state(data, "wrong", 0));
    let wrong_first = target_nll(&wrong_first, data); let wrong_last = target_nll(&wrong_last, data);
    let (correct_first, correct_last) = trajectory(head, data, diagnostic_state(data, "correct", 0));
    let correct_first = target_nll(&correct_first, data); let correct_last = target_nll(&correct_last, data);
    let (context, cache, reference, relations) = data.inputs(head); let mut reveals = Vec::new();
    for k in 0..=4 { reveals.push(target_nll(&step(head, data, &context, &cache, &reference, &relations, &diagnostic_state(data, "reveal", k)), data)); }
    let correct = diagnostic_state(data, "neighbor", 0); let wrong = diagnostic_state(data, "neighbor-wrong", 0);
    let full_correct = target_nll(&step(head, data, &context, &cache, &reference, &relations, &correct), data);
    let full_wrong = target_nll(&step(head, data, &context, &cache, &reference, &relations, &wrong), data);
    let full_repeat = target_nll(&step(head, data, &context, &cache, &reference, &relations, &correct), data);
    let mut self_head = head.clone(); set(&mut self_head.graph_interaction, Tensor::zeros([1], &head.source_query.val().device()));
    let (context, cache, reference, relations) = data.inputs(&self_head);
    let self_correct = target_nll(&step(&self_head, data, &context, &cache, &reference, &relations, &correct), data);
    let self_wrong = target_nll(&step(&self_head, data, &context, &cache, &reference, &relations, &wrong), data);
    let self_repeat = target_nll(&step(&self_head, data, &context, &cache, &reference, &relations, &correct), data);
    (0..data.documents.len()).map(|d| json!({"checkpoint": checkpoint,"first": first_counts[d],"last": last_counts[d],
        "reveal_nll": (0..=4).map(|k| f64::from(reveals[k][d])).collect::<Vec<_>>(),
        "wrong_first_nll": wrong_first[d],"wrong_last_nll": wrong_last[d],"correct_first_nll": correct_first[d],"correct_last_nll": correct_last[d],
        "graph": {"full_correct_nll":full_correct[d],"full_wrong_nll":full_wrong[d],"self_correct_nll":self_correct[d],"self_wrong_nll":self_wrong[d],
            "repeat_full_abs_nll":(full_repeat[d]-full_correct[d]).abs(),"repeat_self_abs_nll":(self_repeat[d]-self_correct[d]).abs()}})).collect()
}
fn corruptions(data: &Data, first: &TripletRound, prediction: &FieldState, update: usize, t: f32) -> Vec<Option<FieldCorruption>> {
    let relation = values(&prediction.relation); let tokens = prediction.token.each_ref().map(values); let width = data.context.none + 1;
    // Exact positive endpoint-pair marginals, not the product of separately normalized token/byte marginals.
    let mut points = Vec::new(); let mut point_groups = Vec::new();
    for owner in 0..data.documents.len() * 3 { for field in 0..4 { for &pair in data.reference.legal_pairs(owner) {
        points.push([field, owner, pair.token, pair.byte_offset]); point_groups.push((owner, field, pair));
    }}}
    let probabilities = values(&first.raw_byte_point_log_probs(&points));
    let mut alternatives = (0..data.documents.len() * 3).map(|owner| data.assignment(owner)).collect::<Vec<_>>();
    let mut best = vec![[-1.0f32; 4]; alternatives.len()];
    for ((owner, field, pair), logp) in point_groups.into_iter().zip(probabilities) {
        let gold = data.assignment(owner).endpoints[field]; let mass = tokens[field][owner * width + pair.token] * logp.exp();
        if pair != gold && mass > best[owner][field] { best[owner][field] = mass; alternatives[owner].endpoints[field] = pair; }
    }
    for owner in 0..alternatives.len() {
        let gold = data.assignment(owner).relation;
        alternatives[owner].relation = (0..3).filter(|&r| r != gold).max_by(|&a, &b| relation[owner * 3 + a].total_cmp(&relation[owner * 3 + b])).unwrap_or(gold);
    }
    (0..data.documents.len() * 3).map(|owner| {
        let document = &data.documents[owner / 3]; let key = u64::from_str_radix(&document.record_sha256[..16], 16).unwrap(); let slot = owner % 3;
        let mut values = data.assignment(owner); let mut shown = [false; 5]; let mut sharpness = [0.0; 5];
        for field in 0..5 {
            shown[field] = indexed_uniform(SEED, key, update, slot, field, 1) < 1.0 - t && (slot != 2 || field == 0);
            sharpness[field] = 0.3 + 0.7 * indexed_uniform(SEED, key, update, slot, field, 2);
            if shown[field] && indexed_uniform(SEED, key, update, slot, field, 3) < 0.1 {
                if field == 0 { values.relation = alternatives[owner].relation; } else { values.endpoints[field - 1] = alternatives[owner].endpoints[field - 1]; }
            }
        }
        Some(FieldCorruption { values, shown, sharpness })
    }).collect()
}

pub(super) fn exact_support() {
    let device = dre_core::gpu_device().autodiff();
    let query = Tensor::zeros([4, 1, 3], &device).require_grad(); let source = Tensor::zeros([1, 3, 3], &device).require_grad();
    let weights = float(vec![f32::NEG_INFINITY,f32::NEG_INFINITY,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0], [4,1,3], &device).require_grad();
    let outside = float(vec![0.0,1.0,1.0, 1.0,0.0,0.0, 0.0,1.0,1.0], [1,3,3], &device);
    let evidence = gpu_byte_evidence::integrate(query.clone(),source.clone(),weights.clone(),outside.clone(),Tensor::zeros([1,3],&device));
    let expected = [f32::NEG_INFINITY,-std::f32::consts::LN_2,f32::NEG_INFINITY, 0.0,0.0,0.0, 0.0,0.0,0.0, 0.0,0.0,0.0];
    close_named("hard byte support",&values(&evidence),&expected,5.0e-5);
    let gradients = evidence.slice([0..1,0..1,1..2]).sum().backward();
    close_named("legal query VJP",&values(&query.grad(&gradients).unwrap()),&[0.0,-0.5,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],5.0e-5);
    close_named("legal source VJP",&values(&source.grad(&gradients).unwrap()),&[0.0,0.0,0.0,0.0,-0.5,0.5,0.0,0.0,0.0],5.0e-5);
    close_named("legal weight VJP",&values(&weights.grad(&gradients).unwrap()),&[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],5.0e-5);
    let malformed=weights.clone().inner().slice_assign([0..1,0..1,2..3],Tensor::full([1,1,1],f32::NAN,&query.clone().inner().device()));
    let bad=gpu_byte_evidence::integrate(query.clone().inner(),source.clone().inner(),malformed,outside.clone().inner(),Tensor::zeros([1,3],&query.clone().inner().device()));
    assert!(values(&bad)[1].is_nan(),"malformed finite-support output must remain visible, not become impossible/zero");
    let mass = float(vec![0.0,1.0,0.0, 1.0/3.0,1.0/3.0,1.0/3.0, 1.0/3.0,1.0/3.0,1.0/3.0, 1.0/3.0,1.0/3.0,1.0/3.0],[4,1,3],&device).inner();
    let bounds=Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,1],[1,2]),(&device,burn::tensor::DType::I64));
    let marginal=crate::byte_contraction::contract(query.inner(),source.inner(),mass,weights.inner(),outside.inner(),bounds).sum_dim(2).reshape([4,3]);
    close_named("zero token mass contraction",&values(&marginal),&[0.0,0.0,1.0, 2.0/3.0,1.0/6.0,1.0/6.0, 2.0/3.0,1.0/6.0,1.0/6.0, 2.0/3.0,1.0/6.0,1.0/6.0],5.0e-5);
    let (head,layout,plan,cache,context,features)=fixture(&device);let domains=RelationDomains::all(&plan,3,2,&device);let reference=FieldReference::new(&plan,&context).unwrap();
    let assignment=FieldAssignment{relation:0,endpoints:[PointerEndpoint{token:0,byte_offset:0},PointerEndpoint{token:0,byte_offset:3},PointerEndpoint{token:1,byte_offset:0},PointerEndpoint{token:1,byte_offset:1}]};
    let empty=FieldCorruption{values:FieldAssignment{relation:2,..assignment.clone()},shown:[true,false,false,false,false],sharpness:[1.0;5]};
    let state=FieldState::from_shown(&plan,&domains,&reference,3,2,&[Some(empty),None]).unwrap();check_state(&state);
    let forced=state.clone().with_supplied(&[Some(FieldConstraint{values:assignment.clone(),known:[true;5]}),None],&reference,&domains).unwrap();check_state(&forced);
    let round=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&forced,&reference,None).unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
    close_named("forced exact event probability",&values(&round.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).neg().exp()),&[1.0],5.0e-5);
    let predicted=round.predicted_state();check_state(&predicted);
    close_named("forced relation",&values(&predicted.relation.clone().slice([0..1,0..1,0..3])),&[1.0,0.0,0.0],5.0e-5);
    close_named("forced subject end byte",&values(&predicted.byte.clone().slice([0..1,0..1,1..2,0..4])),&[0.0,0.0,0.0,1.0],5.0e-5);
    let impossible=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    assert_eq!(values(&round.raw_event_nll(&impossible,&[vec![[0,3,0,1]]]))[0],f32::INFINITY);
    let endpoints=state.with_supplied(&[Some(FieldConstraint{values:assignment,known:[false,true,true,true,true]}),None],&reference,&domains).unwrap();
    let conditional=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&endpoints,&reference,None).unwrap();
    let relation=values(&conditional.predicted_state().relation.clone().slice([0..1,0..1,0..3]));assert!(relation[2]>0.0&&relation[2]<1.0);
    let before=values(&endpoints.absent.clone().float());let mut unchanged=endpoints.clone();unchanged.advance(&predicted,0.0).unwrap();assert_eq!(before,values(&unchanged.absent.float()));
    let illegal=RelationDomains::new(&plan,&[(0,0,vec![0,2])],3,2,&device).unwrap();
    assert!(FieldState::hidden(&plan,&illegal,&reference,3,2).unwrap().with_supplied(&[Some(FieldConstraint{values:FieldAssignment{relation:1,endpoints:[PointerEndpoint{token:0,byte_offset:0};4]},known:[true,false,false,false,false]}),None],&reference,&illegal).is_err());
    let wrong_token=JointGoldEvents::from_host(vec![0],vec![0,0,1,1,1],vec![0],vec![true;5],1,&device);
    assert_eq!(values(&round.raw_event_nll(&wrong_token,&[vec![[0,1,0,1]]]))[0],f32::INFINITY,"disjoint weighted byte support is an impossible event, not NaN");
    let mut no_mass=round.clone();
    no_mass.replace_circuit(round.circuit.weighted(&[Some(Tensor::full([1,2,3],f32::NEG_INFINITY,&device)),None,None,None,None],2));
    assert_eq!(values(&no_mass.raw_event_nll(&gold,&[vec![[0,3,0,1]]]))[0],f32::INFINITY,"zero whole-circuit support is not zero loss");
    let hard_gradients=round.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean().backward();
    assert!(values(&features.grad(&hard_gradients).unwrap()).iter().all(|v|v.is_finite()));
    let control_features=features.clone().detach().require_grad();
    let control_context=SourcePointerContext::new(&plan,control_features.clone(),&[crate::pointer::SourcePointerDocument{
        row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}],head.pointer_head.none.val()).unwrap();
    let control_reference=FieldReference::new(&plan,&control_context).unwrap();
    let hidden=FieldState::hidden(&plan,&domains,&control_reference,3,2).unwrap();
    let control_cache=head.prepare(control_features.clone(),control_features.clone(),&layout);
    let control=head.step(&plan,&plan.tensors(&device),&control_cache,&control_context,&relation_vectors(3,&device),&domains,&hidden,&control_reference,None).unwrap();
    let original=head.round(&plan,&plan.tensors(&device),&control_cache,&control_context,&relation_vectors(3,&device),&domains,&head.initial_state(&plan,2),None).unwrap();
    close_named("all-hidden first-step parity",&values(&control.hidden),&values(&original.hidden),5.0e-5);
    let control_gradients=control.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean().backward();
    assert!(values(&control_features.grad(&control_gradients).unwrap()).iter().all(|v|v.is_finite()));
}

fn graph_boundaries(){
    let device=dre_core::gpu_device();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],4),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2,2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,4,2],&device),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"bβy",token_offsets:&[(0,3),(3,4)]}],Tensor::zeros([2],&device)).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();let slots=reference.slots(&plan.tensors(&device));
    assert_eq!(slots.graph_offsets.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,2,4,6,8]);
    assert_eq!(slots.graph_edges.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,1,0,1,2,3,2,3]);
}

struct FiniteGradients<'a>{gradients:&'a GradientsParams,total:Option<Tensor<1>>,tensors:usize}
impl ModuleVisitor for FiniteGradients<'_>{
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>){
        if let Some(gradient)=self.gradients.get::<D>(parameter.id){
            let value=gradient.abs().sum();self.total=Some(match self.total.take(){Some(total)=>total+value,None=>value});self.tensors+=1;
        }
    }
}

pub(super) fn run() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let output=std::env::var("DRE_SOFT_DIFFUSION_PROBE_OUTPUT").expect("registered fresh output directory");let output=Path::new(&output);
    assert!(!output.exists(),"refuse existing probe outputs");std::fs::create_dir_all(output).unwrap();
    let started=Instant::now();exact_support();graph_boundaries();
    let corpus:Corpus=serde_json::from_str(FIXTURE).unwrap();assert_eq!(corpus.policy,"H016-synthetic-v1");assert_eq!(corpus.relations,vec!["RED_LINK","BLUE_LINK","EMPTY"]);
    let (train_docs,heldout_docs):(Vec<_>,Vec<_>)=corpus.documents.into_iter().partition(|d|d.split=="train");assert_eq!(train_docs.len(),64);assert_eq!(heldout_docs.len(),32);
    assert!(heldout_docs.iter().all(|d|d.split=="heldout"));
    let train_names=entity_names(&train_docs);let heldout_names=entity_names(&heldout_docs);
    assert!(train_names.is_disjoint(&heldout_names));drop(train_names);drop(heldout_names);
    let device=dre_core::gpu_device().autodiff();device.seed(SEED);
    let mut head=TripletDenoiserConfig::new().with_hidden(16).with_heads(2).with_head_dim(8).with_graph_hidden(32).with_circuit_states(2).with_slot_chunk(3).init(&device);
    let train=Data::new(train_docs,&head);let heldout=Data::new(heldout_docs,&head);
    let before=train.documents.iter().chain(&heldout.documents).map(|d|dre_text::source::sha256_hex(&dre_text::source::sha256(d.text.as_bytes()))).collect::<Vec<_>>();
    let feature_before=vec![values(&train.features),values(&heldout.features)];
    let mut optimizer=AdamWConfig::new().with_weight_decay(0.0).init();let mut samples=vec![Vec::new();32];let mut gradient_seen=BTreeMap::<&str,bool>::new();
    let mut losses=Vec::new();
    for update in 0..64 {
        let state={
            let detached=head.valid();let (context,cache,reference,relations)=train.inputs(&detached);
            let hidden=FieldState::hidden(&train.plan,&train.domains,&reference,3,2).unwrap();
            let first=step(&detached,&train,&context,&cache,&reference,&relations,&hidden);let prediction=first.predicted_state();check_state(&prediction);
            let t=if indexed_uniform(SEED,0,update,0,0,10)<0.15{1.0}else{1.0-indexed_uniform(SEED,0,update,0,0,11)};
            let mut state=FieldState::from_shown(&train.plan,&train.domains,&reference,3,2,&corruptions(&train,&first,&prediction,update,t)).unwrap();check_state(&state);
            if indexed_uniform(SEED,0,update,0,0,12)<0.5 {
                let predicted=if t==1.0{prediction}else{step(&detached,&train,&context,&cache,&reference,&relations,&state).predicted_state()};
                state.advance_hidden(&predicted,0.5,&reference).unwrap();check_state(&state);
            }
            state.detached_for(true)
        };
        let (context,cache,reference,relations)=train.inputs(&head);
        let source_before=(update==0||update==63).then(||context_snapshot(&context));
        let final_step=step(&head,&train,&context,&cache,&reference,&relations,&state);
        let requests=(0..64*3).map(|owner| (owner,if owner%3==2{Event::Empty}else{Event::Fact{relation:train.documents[owner/3].gold[owner%3].relation,subject:0,object:owner%3+1}})).collect::<Vec<_>>();
        let (gold,bytes)=events(&train,&requests,&device);let loss=final_step.document_raw_event_nll(&gold,&bytes).mean();let value=values(&loss)[0];assert!(value.is_finite()&&value>=-1.0e-5);losses.push(value);
        let gradients=loss.backward();
        for (name,gradient) in [("visibility_scale",head.soft_fields.scale.val().grad(&gradients)),("visibility_slope",head.soft_fields.slope.val().grad(&gradients)),
            ("visibility_threshold",head.soft_fields.threshold.val().grad(&gradients)),("evidence_strength",head.soft_fields.strength.val().grad(&gradients)),("graph_interaction",head.graph_interaction.val().grad(&gradients))] {
            if let Some(gradient)=gradient{let v=values(&gradient);assert!(v.iter().all(|x|x.is_finite()));let entry=gradient_seen.entry(name).or_default();*entry|=v.iter().any(|x|*x!=0.0);}
        }
        assert!(head.scoring_output.weight.val().grad(&gradients).is_none(),"shared denoising loss must never call the scorer");
        let gradients=GradientsParams::from_grads(gradients,&head);
        let mut finite=FiniteGradients{gradients:&gradients,total:None,tensors:0};head.visit(&mut finite);
        assert!(finite.tensors>0&&values(&finite.total.unwrap())[0].is_finite(),"all present legal-loss gradients must be finite");
        head=optimizer.step(0.003,head,gradients);
        if let Some(snapshot)=source_before{assert_eq!(snapshot,context_snapshot(&context),"shared CUDA training source/context is immutable across attached backward/update");}
        if CHECKPOINTS.contains(&(update+1)) {
            let checkpoint=update+1;let valid=head.valid();valid.save_into(&mut BurnpackStore::from_file(output.join(format!("checkpoint-{checkpoint}.bpk")))).unwrap();
            for (destination,sample) in samples.iter_mut().zip(evaluate(&valid,&heldout,checkpoint)){destination.push(sample);}
        }
        println!("soft_diffusion_synthetic update={} loss={} elapsed_seconds={}",update+1,value,started.elapsed().as_secs_f64());
    }
    for name in ["visibility_scale","visibility_slope","visibility_threshold","evidence_strength","graph_interaction"]{assert_eq!(gradient_seen.get(name),Some(&true),"missing effective finite gradient {name}");}
    let after=train.documents.iter().chain(&heldout.documents).map(|d|dre_text::source::sha256_hex(&dre_text::source::sha256(d.text.as_bytes()))).collect::<Vec<_>>();assert_eq!(before,after);
    let feature_after=vec![values(&train.features),values(&heldout.features)];assert_eq!(feature_before,feature_after,"actual CUDA train/heldout source feature buffers must not change");
    let documents=heldout.documents.iter().zip(samples).map(|(document,samples)|json!({"source":"synthetic","language":"und","id":document.id,"record_sha256":document.record_sha256,"samples":samples})).collect::<Vec<_>>();
    let checks=["state_normalization","source_immutability","detached_state","supplied_constraints","document_graph","finite_backward","last_circuit_output"].map(|name|json!({"name":name,"executed":true,"passed":true}));
    let result=json!({"policy":"H016-synthetic-v1","completed_updates":64,"checkpoints":CHECKPOINTS,"fixture_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(FIXTURE.as_bytes())),
        "checks":checks,"documents":documents,"losses":losses,"gradient_seen":gradient_seen,"seconds":started.elapsed().as_secs_f64(),
        "source_features_before_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&feature_before).unwrap())),
        "source_features_after_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&feature_after).unwrap())),
        "limitations":"Tiny synthetic source features and fixture-known three-entity inventory:18 entity-pair facts plus EMPTY, not actual proposal recall. No encoder/production quality or deployment claim. Exact full-circuit candidate event probabilities, never pool-renormalized."});
    let text=serde_json::to_vec_pretty(&result).unwrap();std::fs::write(output.join("synthetic.json"),text).unwrap();
}
