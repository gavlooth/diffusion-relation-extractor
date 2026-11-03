#![cfg(feature = "cuda")]
//! Tiny numerical oracle for the production scorer replay, not a wiring test.
use super::*;
use burn::module::{ModuleMapper, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::nn::Linear;
use burn::prelude::*;
use burn::tensor::{Bool, Int, activation::{gelu, silu}};
use crate::pointer::{SourcePointerContext, SourcePointerDocument};
use crate::span_prior::{SpanPrior, SpanPriorCache, SpanPriorConfig};
use crate::triplet_head::{TripletDenoiser, TripletDenoiserConfig};
use crate::SlotPlan;
use dre_core::{BatchLayout, DocumentLayout};
use std::collections::BTreeMap;

const H: usize = 4;
const TOKENS: usize = 5;
const OWNERS: usize = 2;
const CANDIDATES: usize = 3;
const BASE_RECORDS: usize = OWNERS * CANDIDATES;
const REPLAY_GROUP: usize = CANDIDATES;
const FULL_BLOCK: usize = MAX_REPLAY_ROWS / REPLAY_GROUP * REPLAY_GROUP;
const RECORDS: usize = FULL_BLOCK + 3 * REPLAY_GROUP;
const MAX_WIDTH: usize = 3;
const WIDTH_EMBEDDING: usize = 3;
const ADDRESSES: [[i32; 8]; BASE_RECORDS] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 3, 1, 4],
    [0, 0, 0, 2, 0, 3, 2, 2],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 3, 1, 4],
    [0, 1, 0, 2, 4, 4, 0, 3],
];
const VALID: [bool; BASE_RECORDS] = [true, true, true, true, true, false];

#[derive(Module, Debug)]
struct OracleModel {
    head: TripletDenoiser,
    span: SpanPrior,
}

struct FreshLeaves;
impl ModuleMapper for FreshLeaves {
    fn map_float<const D: usize>(&mut self, parameter: Param<Tensor<D>>) -> Param<Tensor<D>> {
        parameter.map(|value| value.detach().require_grad())
    }
}

/// Transpose before making the leaf, retaining genuinely noncontiguous storage.
fn matrix(rows: usize, columns: usize, phase: f32, device: &Device) -> Tensor<2> {
    let values = (0..columns * rows).map(|index| {
        ((index as f32 * 0.37 + phase).sin() + (index as f32 * 0.19 - phase).cos()) * 0.17
    }).collect::<Vec<_>>();
    Tensor::<2>::from_data(TensorData::new(values, [columns, rows]), device)
        .swap_dims(0, 1).detach().require_grad()
}

fn set_matrix(parameter: &mut Param<Tensor<2>>, phase: f32, device: &Device) {
    let [rows, columns] = parameter.val().dims();
    *parameter = parameter.clone().map(|_| matrix(rows, columns, phase, device));
}

fn set_bias(layer: &mut Linear, phase: f32, device: &Device) {
    let bias = layer.bias.as_mut().unwrap();
    let [width] = bias.val().dims();
    *bias = bias.clone().map(|_| Tensor::from_data(TensorData::new(
        (0..width).map(|index| (index as f32 * 0.43 + phase).sin() * 0.2).collect::<Vec<_>>(),
        [width]), device).detach().require_grad());
}

fn model(device: &Device) -> OracleModel {
    device.seed(6193);
    let mut head = TripletDenoiserConfig::new().with_hidden(H).with_heads(1).with_head_dim(H)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(device);
    let mut span = SpanPriorConfig::new(MAX_WIDTH).with_source_hidden(H).with_scorer_width(5)
        .with_width_embedding(WIDTH_EMBEDDING).with_heads(1).with_head_dim(H)
        .with_feedforward_hidden(6).with_span_chunk(3).init(device);
    set_matrix(&mut head.span_input.weight, 0.2, device);
    set_matrix(&mut head.tuple_input.weight, 0.7, device);
    set_matrix(&mut head.tuple_hidden.weight, 0.8, device);
    set_matrix(&mut head.pair_context_input.weight, 1.4, device);
    set_bias(&mut head.tuple_input, 0.3, device);
    set_bias(&mut head.tuple_hidden, 0.6, device);
    set_matrix(&mut head.scoring_output.weight, 1.1, device);
    set_matrix(&mut span.width_embedding.weight, 0.5, device);
    set_matrix(&mut span.first.weight, 0.9, device);
    set_matrix(&mut span.second.weight, 1.3, device);
    set_matrix(&mut span.span_to_byte.weight, 1.9, device);
    OracleModel { head, span }
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.inner().to_data().try_to_vec_as::<f32>().unwrap()
}

fn close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "{name}: shape");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_finite() {
            assert!(actual.is_finite(), "{name}[{index}]: nonfinite {actual}");
            assert!((actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
                "{name}[{index}]: replay={actual}, native={expected}");
        } else {
            assert_eq!(actual, expected, "{name}[{index}]");
        }
    }
}

fn metadata(device: &Device) -> (Tensor<2, Int>, Tensor<2>, Tensor<1>, Tensor<1, Bool>) {
    let addresses = (0..8).flat_map(|field| (0..RECORDS)
        .map(move |index| if VALID[index % BASE_RECORDS] { ADDRESSES[index % BASE_RECORDS][field] } else { -7 })).collect::<Vec<_>>();
    let addresses = Tensor::<2, Int>::from_data(TensorData::new(addresses, [8, RECORDS]), device).swap_dims(0, 1);
    let geometry = ADDRESSES.iter().enumerate().map(|(index, address)| {
        if !VALID[index] { [f32::NAN; 8] } else if address[3] == 0 { [0.0; 8] } else {
            // These raw boundaries share canonical source-token spans, but
            // differ inside the two-byte token covers. Cache source terms,
            // never the complete geometry-dependent span representation.
            let bytes = match index {
                2 => [1.0, 1.0, 0.0, 1.0],
                4 => [1.0, 1.0, 1.0, 1.0],
                _ => [0.0, 2.0, 0.0, 2.0],
            };
            [address[4] as f32 / TOKENS as f32, address[5] as f32 / TOKENS as f32,
                address[6] as f32 / TOKENS as f32, address[7] as f32 / TOKENS as f32,
                bytes[0], bytes[1], bytes[2], bytes[3]]
        }
    }).collect::<Vec<_>>();
    let geometry = (0..8).flat_map(|field| geometry.iter().cycle().take(RECORDS)
        .map(move |row| row[field])).collect::<Vec<_>>();
    let geometry = Tensor::<2>::from_data(TensorData::new(geometry, [8, RECORDS]), device)
        .swap_dims(0, 1).detach().require_grad();
    let base_logp = [-0.4f32, -1.8, -2.2, -0.6, -3.0, f32::NEG_INFINITY];
    let logp = Tensor::<1>::from_data(TensorData::new(
        base_logp.into_iter().cycle().take(RECORDS).collect::<Vec<_>>(), [RECORDS]), device).require_grad();
    let valid = Tensor::<1, Bool>::from_data(TensorData::new(
        VALID.into_iter().cycle().take(RECORDS).collect::<Vec<_>>(), [RECORDS]), device);
    (addresses, geometry, logp, valid)
}

/// Ordinary Burn GPU/autodiff SP2 math, independent of the replay primitive.
/// Bounds are inclusive; the imported SP2 mean excludes both endpoint tokens.
fn ordinary_sp2(span: &SpanPrior, source: &Tensor<3>, start: usize, end: usize) -> Tensor<2> {
    let device = source.device();
    let first = source.clone().slice([0..1, start..start + 1]).reshape([1, H]);
    let last = source.clone().slice([0..1, end..end + 1]).reshape([1, H]);
    let interior = if end > start + 1 {
        source.clone().slice([0..1, start + 1..end]).mean_dim(1).reshape([1, H])
    } else { Tensor::zeros([1, H], &device) };
    let width = Tensor::<2, Int>::from_data(TensorData::new(
        vec![(end - start).min(MAX_WIDTH - 1) as i32], [1, 1]), &device);
    let embedded = span.width_embedding.forward(width).reshape([1, WIDTH_EMBEDDING]);
    let first = span.first_norm.forward(gelu(span.first.forward(Tensor::cat(vec![first, last, interior, embedded], 1))));
    span.span_to_byte.forward(span.second_norm.forward(gelu(span.second.forward(first))))
}

/// Independent direct GPU reductions, without prefix sums or grouping.
fn ordinary_pair(source:&Tensor<3>,row:usize,first:usize,last:usize,tokens:[usize;4])->Tensor<2>{
    let device=source.device();let hidden=source.dims()[2];let [ss,se,os,oe]=tokens;
    let left=ss.min(os);let right=se.max(oe)+1;let gap_lo=se.min(oe)+1;let gap_hi=ss.max(os);
    let mean=|lo:usize,hi:usize|if lo<hi{source.clone().slice([row..row+1,lo..hi]).mean_dim(1).reshape([1,hidden])}
        else{Tensor::zeros([1,hidden],&device)};
    let radius=dre_attention::LOCAL_ATTENTION_RADIUS;
    Tensor::cat(vec![mean(left.saturating_sub(radius).max(first),left),mean(gap_lo,gap_hi),
        mean(right,(right+radius).min(last+1))],1)
}
fn ordinary(model: &OracleModel, context: &SourcePointerContext, h2: &Tensor<3>,
    hidden: &Tensor<3>, relations: &Tensor<2>, documents: &Tensor<2>, geometry: &Tensor<2>, logp: &Tensor<1>,
    use_sp2: bool) -> Tensor<1> {
    let device = hidden.device();
    let geometry = geometry.clone().detach();
    let logp = logp.clone().detach();
    let mut scores = Vec::with_capacity(BASE_RECORDS);
    for (index, address) in ADDRESSES.iter().enumerate() {
        if !VALID[index] {
            scores.push(Tensor::full([1], f32::NEG_INFINITY, &device));
            continue;
        }
        let owner = address[1] as usize;
        let relation = address[3] as usize;
        let tuple_geometry = geometry.clone().slice([index..index + 1]);
        let mut spans = Vec::with_capacity(2);
        for role in 0..2 {
            if relation == 0 { spans.push(Tensor::zeros([1, H], &device)); continue; }
            let start = address[4 + role * 2] as usize;
            let end = address[5 + role * 2] as usize;
            let first = context.values.clone().slice([0..1, start..start + 1]).reshape([1, H]);
            let last = context.values.clone().slice([0..1, end..end + 1]).reshape([1, H]);
            let interior = if use_sp2 { ordinary_sp2(&model.span, h2, start, end) } else {
                context.values.clone().slice([0..1, start..end + 1]).mean_dim(1).reshape([1, H])
            };
            let scalar = |field| tuple_geometry.clone().slice([0..1, field..field + 1]);
            let start_position = scalar(role * 2);
            let end_position = scalar(role * 2 + 1);
            let start_byte = scalar(4 + role * 2);
            let end_byte = scalar(5 + role * 2);
            let span_geometry = Tensor::cat(vec![end_position.clone() - start_position.clone(),
                start_byte.clone(), end_byte.clone(), end_byte - start_byte,
                start_position, end_position, Tensor::full([1, 1], if start == end { 1.0 } else { 0.0 }, &device),
                Tensor::ones([1, 1], &device)], 1);
            spans.push(silu(model.head.span_input.forward(Tensor::cat(vec![first, last, interior, span_geometry], 1))));
        }
        let local=if relation==0{Tensor::zeros([1,3*H],&device)}else{
            ordinary_pair(&context.h_final,0,0,TOKENS-1,[address[4] as usize,address[5] as usize,address[6] as usize,address[7] as usize])
        };
        let relation = relations.clone().slice([relation..relation + 1]);
        let slot = hidden.clone().slice([0..1, owner..owner + 1]).reshape([1, H]);
        let document = documents.clone().slice([address[2] as usize..address[2] as usize + 1]);
        let wide = silu(model.head.tuple_input.forward(Tensor::cat(vec![spans.remove(0), relation,
            spans.remove(0), slot, document, tuple_geometry, logp.clone().slice([index..index + 1]).reshape([1, 1])], 1))
            +model.head.pair_context_input.forward(local));
        let feature = silu(model.head.tuple_hidden.forward(wide));
        scores.push(model.head.scoring_output.forward(feature).reshape([1]));
    }
    // Repeating the six ordinary native rows is the same function and VJP as
    // encoding each duplicate independently, without one SP2 graph per record.
    let repeated = Tensor::<1, Int>::from_data(TensorData::new(
        (0..RECORDS).map(|index| (index % BASE_RECORDS) as i32).collect::<Vec<_>>(), [RECORDS]), &device);
    Tensor::cat(scores, 0).select(0, repeated)
}

struct Outcome {
    scores: Vec<f32>,
    gradients: GradientsParams,
    inputs: BTreeMap<&'static str, Option<Vec<f32>>>,
}

fn execute(base: &OracleModel, device: &Device, use_sp2: bool, replay: bool) -> Outcome {
    let model = base.clone().map(&mut FreshLeaves);
    let source = matrix(TOKENS, H, 0.1, device).unsqueeze_dim::<3>(0).detach().require_grad();
    let h2 = matrix(TOKENS, H, 0.6, device).unsqueeze_dim::<3>(0).detach().require_grad();
    let hidden = matrix(OWNERS, H, 0.9, device).unsqueeze_dim::<3>(0).detach().require_grad();
    let documents = matrix(1, H, 1.4, device);
    let relations = matrix(5, H, 1.7, device);
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[TOKENS], TOKENS), device);
    let plan = SlotPlan::queries(&layout.host, &[vec![OWNERS]]).unwrap();
    let offsets = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)];
    let context = SourcePointerContext::new(&plan, source.clone(), &[SourcePointerDocument {
        row: 0, document: 0, first_token: 0, text: "abcdefghij", token_offsets: &offsets,
    }], model.head.pointer_head.none.val()).unwrap();
    let mut cache = model.head.prepare(source.clone(), source.clone(), &layout);
    cache.document_values = documents.clone();
    if use_sp2 { cache.span_prior = Some((model.span.clone(), SpanPriorCache::from_source(h2.clone(), &layout))); }
    let (addresses, geometry, logp, valid) = metadata(device);
    let scores = if replay {
        let scorer = GpuScorerReplay::new(&model.head, &cache, &context, &hidden, &relations, 0);
        let spans = scorer.prepare_spans(&addresses, &valid);
        assert!(spans.unique_count < 2 * BASE_RECORDS, "repeated source spans must share their GPU representation");
        assert_eq!(scorer.retained_record_elements(RECORDS), (RECORDS * 9, RECORDS * 11));
        assert_eq!(spans.pairs.unique_count,3,"EMPTY and two distinct token-span pairs, irrespective of owners/repetitions");
        assert_eq!(spans.pairs.values.dims(),[3,2*H],"projected local contexts are unique-pair-sized, never record-sized");
        assert_eq!(scorer.parameter_elements(), 12 * H * H + 30 * H + 1);
        // One union-wide node crosses the internal recomputation boundary.
        // The independent oracle compares every participating parameter/source
        // adjoint, including rows that share a span across different tiles.
        scorer.evaluate(&spans,0..RECORDS,addresses,geometry.clone(),logp.clone(),valid.clone())
    } else { ordinary(&model, &context, &h2, &hidden, &relations, &documents, &geometry, &logp, use_sp2) };
    let observed_scores = values(scores.clone());
    let clean = scores.mask_fill(valid.bool_not(), 0.0);
    let coefficients = Tensor::<1>::from_data(TensorData::new(
        [0.75f32, -0.6, 0.35, -0.4, 1.2, 0.0].into_iter().cycle().take(RECORDS).collect::<Vec<_>>(), [RECORDS]), device);
    let loss = (clean.clone() * coefficients + clean.clone() * clean * 0.03).sum();
    let gradients = loss.backward();
    let inputs = BTreeMap::from([
        ("raw source", source.grad(&gradients).map(values)),
        ("H2 source", h2.grad(&gradients).map(values)),
        ("hidden", hidden.grad(&gradients).map(values)),
        ("document", documents.grad(&gradients).map(values)),
        ("relations", relations.grad(&gradients).map(values)),
        ("geometry", geometry.grad(&gradients).map(values)),
        ("logP", logp.grad(&gradients).map(values)),
    ]);
    Outcome { scores: observed_scores,
        gradients: GradientsParams::from_grads(gradients, &model), inputs }
}

struct CompareParameters<'a> {
    actual: &'a GradientsParams,
    expected: &'a GradientsParams,
    compared: usize,
}
impl ModuleVisitor for CompareParameters<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        match (self.actual.get::<D>(parameter.id), self.expected.get::<D>(parameter.id)) {
            (Some(actual), Some(expected)) => {
                close(&format!("parameter {:?} {:?}", parameter.id, parameter.val().dims()),
                    &values(actual), &values(expected), 3e-4);
                self.compared += 1;
            }
            (None, None) => {}
            _ => panic!("replay/native gradient presence differs for {:?}", parameter.id),
        }
    }
}

#[test]
#[ignore = "Controlled tiny CUDA gradient oracle; requires DRE_TEST_GPU=1"]
fn gpu_scorer_replay_matches_native_autodiff() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let base = model(&device);
    for use_sp2 in [false, true] {
        let native = execute(&base, &device, use_sp2, false);
        let replay = execute(&base, &device, use_sp2, true);
        close("scores", &replay.scores, &native.scores, 3e-5);
        let mut compare = CompareParameters { actual: &replay.gradients, expected: &native.gradients, compared: 0 };
        base.visit(&mut compare);
        assert!(compare.compared >= if use_sp2 { 19 } else { 8 }, "all scorer parameter families must participate");
        for (name, expected) in &native.inputs {
            match (&replay.inputs[name], expected) {
                (Some(actual), Some(expected)) => close(name, actual, expected, 3e-4),
                (None, None) => {}
                _ => panic!("replay/native input gradient presence differs for {name}"),
            }
        }
        for name in ["raw source", "hidden", "document", "relations"] {
            assert!(replay.inputs[name].as_ref().unwrap().iter().any(|value| value.abs() > 1e-8), "{name} must train");
        }
        let relation_gradients = replay.inputs["relations"].as_ref().unwrap();
        for relation in 0..3 {
            assert!(relation_gradients[relation * H..(relation + 1) * H].iter().any(|value| value.abs() > 1e-8),
                "both EMPTY and fact relation rows must train");
        }
        assert!(relation_gradients[3 * H..].iter().all(|value| *value == 0.0),
            "unused and invalid relation rows must receive no contribution");
        assert_eq!(replay.inputs["geometry"], None);
        assert_eq!(replay.inputs["logP"], None, "exact own logP is a read-only feature, not an upstream candidate-event graph");
        if use_sp2 { assert!(replay.inputs["H2 source"].as_ref().unwrap().iter().any(|value| value.abs() > 1e-8)); }
        for (name, parameter) in [("tuple_input", &base.head.tuple_input.weight), ("tuple_hidden", &base.head.tuple_hidden.weight),
            ("pair_context_input",&base.head.pair_context_input.weight)] {
            let gradient = values(replay.gradients.get::<2>(parameter.id).unwrap());
            assert!(gradient.iter().all(|value| value.is_finite()), "{name} gradients must be finite");
            assert!(gradient.iter().any(|value| value.abs() > 1e-8), "{name} must train");
        }
        let tuple = values(replay.gradients.get::<2>(base.head.tuple_input.weight.id).unwrap());
        assert!(tuple[(5 * H + 8) * 2 * H..(5 * H + 9) * 2 * H].iter().any(|value| value.abs() > 1e-8),
            "the read-only logP input row must still learn");
    }
}

#[test]
#[ignore = "Controlled tiny CUDA zero-init and feature intervention oracle; requires DRE_TEST_GPU=1"]
fn gpu_pair_context_zero_init_preserves_scorer_and_learns_local_text(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let mut head=TripletDenoiserConfig::new().with_hidden(H).with_heads(1).with_head_dim(H)
        .with_graph_hidden(4).with_circuit_states(2).init(&device);
    set_matrix(&mut head.scoring_output.weight,0.4,&device);
    set_matrix(&mut head.evidence_output.weight,0.6,&device);
    assert!(head.pair_context_input.bias.is_none());
    assert_eq!(head.pair_context_input.weight.val().dims(),[3*H,2*H]);
    assert!(values(head.pair_context_input.weight.val()).iter().all(|v|*v==0.0));
    let old=matrix(7,5*H+9,0.1,&device);let local=matrix(7,3*H,1.3,&device);
    let expected=silu(head.tuple_hidden.forward(silu(head.tuple_input.forward(old.clone()))));
    let actual=head.tuple_features(old.clone(),head.pair_context_input.forward(local.clone()));
    close("zero-init exact feature",&values(actual.clone()),&values(expected.clone()),0.0);
    close("zero-init exact score",&values(head.scoring_output.forward(actual.clone())),&values(head.scoring_output.forward(expected.clone())),0.0);
    close("zero-init exact evidence",&values(head.evidence_output.forward(actual.clone())),&values(head.evidence_output.forward(expected)),0.0);
    let grads=head.scoring_output.forward(actual).sum().backward();
    let gradient=values(head.pair_context_input.weight.val().grad(&grads).unwrap());
    assert!(gradient.iter().any(|v|v.abs()>1e-8),"zero initialization still learns the new projection");
    set_matrix(&mut head.pair_context_input.weight,0.8,&device);
    let a=head.scoring_output.forward(head.tuple_features(old.clone(),head.pair_context_input.forward(local.clone())));
    let b=head.scoring_output.forward(head.tuple_features(old,head.pair_context_input.forward(local+0.7)));
    assert!(values(a).iter().zip(values(b)).any(|(a,b)|(a-b).abs()>1e-6),
        "changing only local supporting text changes scores with every old input feature held fixed");
}

