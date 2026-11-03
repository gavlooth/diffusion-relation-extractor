#![cfg(feature = "cuda")]
//! Independent native GPU numerical oracle for exact shared endpoint replay.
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
const CANDIDATES: usize = 4;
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
    [0, 1, 0, 1, 1, 4, 0, 3],
    [0, 1, 0, 2, 0, 3, 1, 4],
];
const VALID: [bool; BASE_RECORDS] = [true, true, true, true, true, false, true, true];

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
            // Distinct raw byte aliases share canonical source-token spans.
            // Exact endpoint caching must distinguish their geometry, but
            // share complete identities across slots, relations and roles.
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
    let base_logp = [-0.4f32, -1.8, -2.2, -0.6, -3.0, f32::NEG_INFINITY, -0.8, -1.1];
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
    // Repeating independent native rows has the same function and VJP as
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
        let wide=model.head.tuple_input.weight.val().dims()[1];
        let spans = scorer.prepare_spans(&addresses, &geometry, &valid);
        assert_eq!(spans.unique_count,4,"EMPTY and three canonical token spans");
        assert_eq!(spans.endpoint_count,6,"EMPTY and five exact byte/position endpoint identities");
        assert_eq!(spans.role_counts,[4,5],"role weights differ, but duplicates share each role projection");
        assert_eq!(spans.features.dims(),[6,H]);
        assert_eq!(spans.values.dims(),[9,wide],"role projections scale with unique endpoints, not records");
        let endpoint_ids=spans.feature_ids.clone().to_data().try_to_vec_as::<i64>().unwrap();
        assert_eq!(endpoint_ids[2],endpoint_ids[13],"same endpoint is shared across subject/object roles");
        assert_ne!(endpoint_ids[2],endpoint_ids[4],"byte aliases sharing token spans remain distinct");
        assert_eq!(endpoint_ids[2],endpoint_ids[14],"identical endpoint is shared across slots/relations");
        assert_eq!(scorer.retained_record_elements(RECORDS), (RECORDS * 9, RECORDS * 11));
        assert_eq!(spans.pairs.unique_count,3,"EMPTY and two distinct token-span pairs, irrespective of owners/repetitions");
        assert_eq!(spans.pairs.values.dims(),[3,wide],"projected local contexts are unique-pair-sized, never record-sized");
        assert_eq!(scorer.parameter_elements(), wide * (H + 10) + 2 * H + 1);
        // One union-wide node crosses the internal recomputation boundary.
        // The independent oracle compares every participating parameter/source
        // adjoint, including rows that share a span across different tiles.
        scorer.evaluate(&spans,0..RECORDS,addresses,geometry.clone(),logp.clone(),valid.clone())
    } else { ordinary(&model, &context, &h2, &hidden, &relations, &documents, &geometry, &logp, use_sp2) };
    let observed_scores = values(scores.clone());
    let clean = scores.mask_fill(valid.bool_not(), 0.0);
    let coefficients = Tensor::<1>::from_data(TensorData::new(
        [0.75f32, -0.6, 0.35, -0.4, 1.2, 0.0, -0.2, 0.8].into_iter().cycle().take(RECORDS).collect::<Vec<_>>(), [RECORDS]), device);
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
#[ignore = "Controlled CUDA exact endpoint-cache gradient oracle; requires DRE_TEST_GPU=1"]
fn gpu_endpoint_cache_replay_matches_independent_native_autodiff() {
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
        let wide=base.head.tuple_input.weight.val().dims()[1];
        assert!(tuple[(5 * H + 8) * wide..(5 * H + 9) * wide].iter().any(|value| value.abs() > 1e-8),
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
    assert_eq!(head.tuple_input.weight.val().dims(),[5*H+9,4*H]);
    assert_eq!(head.tuple_hidden.weight.val().dims(),[4*H,H]);
    assert_eq!(head.pair_context_input.weight.val().dims(),[3*H,4*H]);
    assert!(values(head.tuple_input.weight.val().slice([5*H+8..5*H+9,0..4*H])).iter().all(|v|*v==0.0),
        "fresh selected-width heads retain the zero-logP row convention");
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


#[test]
#[ignore = "Controlled CUDA exact float-bit endpoint identity/VJP oracle; requires DRE_TEST_GPU=1"]
fn gpu_endpoint_cache_preserves_all_geometry_bits_and_role_gradients(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let source=matrix(3,H,0.2,&device);
    let reference_source=source.clone().detach().require_grad();
    let geometry_weight=matrix(8,H,0.8,&device);
    let reference_geometry_weight=geometry_weight.clone().detach().require_grad();
    let role_weights=[matrix(H,2*H,1.2,&device),matrix(H,2*H,1.6,&device)];
    let reference_role_weights=role_weights.clone().map(|w|w.detach().require_grad());
    // All four independent geometry coordinates must participate in exact
    // identity, including one-ULP distinctions that numeric casts would merge.
    // Row 5 is an exact repeat; row 6 differs only in canonical source identity.
    let n=9;let baseline=[0.25f32,0.75,0.125,0.625];
    let mut raw=vec![baseline;n];
    for field in 0..4{raw[field+1][field]=f32::from_bits(baseline[field].to_bits()+1);}
    raw[7]=[f32::NAN;4];raw[8]=[f32::INFINITY;4];
    let ids=int((0..n).flat_map(|row|if row==6{[2,1]}else if row>=7{[0,0]}else{[1,1]}).collect(),[n,2],&device);
    let addresses=int((0..n).flat_map(|_|[0,0,0,1,1,3,1,3]).collect(),[n,8],&device);
    let geometry=float(raw.iter().flat_map(|p|[p[0],p[1],baseline[0],baseline[1],p[2],p[3],baseline[2],baseline[3]]).collect(),[n,8],&device).require_grad();
    let cache=endpoint_cache::project(&source,&ids,&addresses,&geometry,&geometry_weight,&role_weights);
    assert_eq!(cache.features.dims(),[7,H],"zero, five exact geometries, and a second source identity");
    assert_eq!(cache.role_counts,[7,2],"only actually used endpoint/role combinations are projected");
    let feature_ids=cache.feature_ids.clone().to_data().try_to_vec_as::<i64>().unwrap();
    for row in 1..=4{assert_ne!(feature_ids[0],feature_ids[2*row],"geometry field {row}");}
    assert_eq!(feature_ids[0],feature_ids[10],"exact repeats share");
    assert_eq!(feature_ids[0],feature_ids[1],"feature identity is independent of role");
    assert_ne!(feature_ids[0],feature_ids[12],"source/document identity remains part of the key");
    for row in 7..n{assert_eq!(&feature_ids[2*row..2*row+2],&[0,0]);}
    let mut actual=Vec::new();let mut expected=Vec::new();
    for role in 0..2{
        let selected=cache.ids.clone().slice([0..n,role..role+1]).reshape([n]);
        actual.push(cache.values.clone().select(0,selected));
        let rows=(0..n).map(|row|{
            if row>=7{return Tensor::zeros([1,2*H],&device);}
            let p=if role==0{raw[row]}else{baseline};
            let source_id=if role==0&&row==6{2}else{1};
            let g=float(vec![p[1]-p[0],p[2],p[3],p[3]-p[2],p[0],p[1],0.0,1.0],[1,8],&device);
            silu(reference_source.clone().slice([source_id..source_id+1])+g.matmul(reference_geometry_weight.clone()))
                .matmul(reference_role_weights[role].clone())
        }).collect();
        expected.push(Tensor::cat(rows,0));
    }
    let actual=Tensor::cat(actual,0);let expected=Tensor::cat(expected,0);
    close("exact cached role projections",&values(actual.clone()),&values(expected.clone()),3e-5);
    let objective=|x:Tensor<2>|(x.clone()*x.clone()*0.13+x*0.7).sum();
    let a=objective(actual).backward();let b=objective(expected).backward();
    close("shared source VJP",&values(source.grad(&a).unwrap()),&values(reference_source.grad(&b).unwrap()),3e-4);
    close("endpoint geometry weight VJP",&values(geometry_weight.grad(&a).unwrap()),&values(reference_geometry_weight.grad(&b).unwrap()),3e-4);
    for role in 0..2{close("role weight VJP",&values(role_weights[role].grad(&a).unwrap()),&values(reference_role_weights[role].grad(&b).unwrap()),3e-4);}
    assert!(geometry.grad(&a).is_none(),"endpoint identity is detached metadata");
}

#[test]
#[ignore = "Controlled CUDA endpoint source/document bounds oracle; requires DRE_TEST_GPU=1"]
fn gpu_endpoint_cache_masks_empty_invalid_and_packed_document_bounds(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();let tokens=8;let batch=2;
    let source=matrix(batch*tokens,H,0.3,&device).reshape([batch,tokens,H]).detach().require_grad();
    let prefix=SourcePrefix::new(source.clone(),&[vec![(0,2),(3,5)],vec![(0,5)]]);
    let source_weight=matrix(3*H,H,0.7,&device);
    let geometry_weight=matrix(8,H,1.1,&device);
    let roles=[matrix(H,2*H,1.5,&device),matrix(H,2*H,1.9,&device)];
    let config=Config{h:H,wide:2*H,no_relation:0};
    let scorer=GpuScorerReplay{
        source:SourceSpans{values:Tensor::cat(vec![source.clone(),Tensor::zeros([batch,1,H],&device)],1).reshape([batch*(tokens+1),H]),
            source_weight:source_weight.clone(),bias:None,prior:None,prefix,tokens,batch},
        slots:Tensor::zeros([1,2*H],&device),documents:Tensor::zeros([3,2*H],&device),relations:Tensor::zeros([2,2*H],&device),
        weights:Tensor::zeros([Layout::new(config).len()],&device),pair_weight:matrix(3*H,2*H,2.1,&device),
        geometry_weight:geometry_weight.clone(),role_weights:roles.clone(),config,
    };
    let cases=[
        ([0,0,0,1,0,2,0,2],true,true),([0,0,1,1,3,5,3,5],true,true),
        ([1,0,2,1,0,2,0,2],true,true),([0,0,0,0,0,2,0,2],true,false),
        ([0,0,0,1,1,3,2,4],true,false),([0,0,0,1,-1,1,-2,0],true,false),
        ([0,0,0,1,6,7,6,7],true,false),([0,0,0,1,2,1,5,3],true,false),
        ([7,0,0,1,0,2,0,2],true,false),([-7;8],false,false),
    ];
    let n=cases.len();let addresses=int(cases.iter().flat_map(|c|c.0).collect(),[n,8],&device);
    let geometry=float(cases.iter().flat_map(|c|if c.2{[0.25,0.75,0.25,0.75,0.0,1.0,0.0,1.0]}else{[f32::NAN;8]}).collect(),[n,8],&device);
    let valid=boolean(cases.iter().map(|c|c.1).collect(),[n],&device);
    let cache=scorer.prepare_spans(&addresses,&geometry,&valid);
    assert_eq!(cache.unique_count,4,"zero plus spans isolated by row/document");
    assert_eq!(cache.endpoint_count,4);
    assert_eq!(cache.role_counts,[4,4]);
    let ids=cache.feature_ids.clone().to_data().try_to_vec_as::<i64>().unwrap();
    assert_ne!(ids[0],ids[2]);assert_ne!(ids[0],ids[4]);assert_ne!(ids[2],ids[4]);
    assert!(ids[6..].iter().all(|id|*id==0),"EMPTY, cross-document, padding, negative, inverted, invalid-row endpoints are zero");
    let reference_source=source.clone().detach().require_grad();
    let reference_weight=source_weight.clone().detach().require_grad();
    let reference_geometry_weight=geometry_weight.clone().detach().require_grad();
    let reference_roles=roles.clone().map(|x|x.detach().require_grad());
    let mut actual=Vec::new();let mut expected=Vec::new();
    for role in 0..2{
        actual.push(cache.values.clone().select(0,cache.ids.clone().slice([0..n,role..role+1]).reshape([n])));
        expected.push(Tensor::cat(cases.iter().map(|case|{
            if !case.2{return Tensor::zeros([1,2*H],&device);}
            let row=case.0[0] as usize;let start=case.0[4] as usize;let end=case.0[5] as usize;
            let first=reference_source.clone().slice([row..row+1,start..start+1]).reshape([1,H]);
            let last=reference_source.clone().slice([row..row+1,end..end+1]).reshape([1,H]);
            let mean=reference_source.clone().slice([row..row+1,start..end+1]).mean_dim(1).reshape([1,H]);
            let g=float(vec![0.5,0.0,1.0,1.0,0.25,0.75,0.0,1.0],[1,8],&device);
            silu(Tensor::cat(vec![first,last,mean],1).matmul(reference_weight.clone())+g.matmul(reference_geometry_weight.clone()))
                .matmul(reference_roles[role].clone())
        }).collect(),0));
    }
    let actual=Tensor::cat(actual,0);let expected=Tensor::cat(expected,0);
    close("packed endpoint values",&values(actual.clone()),&values(expected.clone()),3e-5);
    let a=actual.sum().backward();let b=expected.sum().backward();
    close("packed endpoint source VJP",&values(source.grad(&a).unwrap()),&values(reference_source.grad(&b).unwrap()),3e-4);
    close("source span weight VJP",&values(source_weight.grad(&a).unwrap()),&values(reference_weight.grad(&b).unwrap()),3e-4);
    close("packed endpoint geometry VJP",&values(geometry_weight.grad(&a).unwrap()),&values(reference_geometry_weight.grad(&b).unwrap()),3e-4);
    for role in 0..2{close("packed endpoint role VJP",&values(roles[role].grad(&a).unwrap()),&values(reference_roles[role].grad(&b).unwrap()),3e-4);}
}

#[test]
#[ignore = "Controlled CUDA parameter-derived scorer width oracle; requires DRE_TEST_GPU=1"]
fn gpu_endpoint_cache_replay_uses_parameter_derived_first_width(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();let mut base=model(&device);let wide=3*H;
    // A test-local rectangular first layer proves replay does not infer H
    // from first-width/2. Production model parameters are not changed.
    base.head.tuple_input.weight=base.head.tuple_input.weight.clone().map(|_|matrix(5*H+9,wide,0.7,&device));
    base.head.tuple_input.bias=base.head.tuple_input.bias.clone().map(|bias|bias.map(|_|matrix(1,wide,0.3,&device).reshape([wide])));
    base.head.tuple_hidden.weight=base.head.tuple_hidden.weight.clone().map(|_|matrix(wide,H,0.8,&device));
    base.head.pair_context_input.weight=base.head.pair_context_input.weight.clone().map(|_|matrix(3*H,wide,1.4,&device));
    let native=execute(&base,&device,false,false);let replay=execute(&base,&device,false,true);
    close("rectangular-width scores",&replay.scores,&native.scores,3e-5);
    let mut compare=CompareParameters{actual:&replay.gradients,expected:&native.gradients,compared:0};
    base.visit(&mut compare);assert!(compare.compared>=8);
    for (name,expected) in &native.inputs{
        match (&replay.inputs[name],expected){
            (Some(actual),Some(expected))=>close(name,actual,expected,3e-4),
            (None,None)=>{},
            _=>panic!("rectangular-width input gradient presence differs for {name}"),
        }
    }
}
