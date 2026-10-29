//! CUDA acceptance tests for mention pooling, document-local sparse reads, annotation diffusion,
//! precision projections and joint refinement training. Comparisons follow PLAN §8.1 with small
//! non-default sizes (`T = 37`, `R = 17`, `h = 24`) and full-size tensor contracts.
//! `large_m` covers all ordered pairs for 9 and 15 entities; `byte_fallback_offsets` covers UTF-8 offsets.
#![cfg(any(feature = "cuda", feature = "cpu-oracle"))]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use burn::module::Param;
use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::plan::distance_bucket;
use dre_relations::read::{exact_read, read_weights};
use dre_relations::state::{EVIDENCE, FIELDS, OBJECT, RELATION, SUBJECT};
use dre_relations::*;
use dre_relations::denoiser::DocumentCache;
use dre_relations::training::query_chain::{QueryForwardInputs, QueryLossDocument, QueryRefinement};
use dre_text::{SentencePieceTokenizer, SourceText, TokenOffsets, normalize_nfc};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const TOKENS: usize = 37;
const HIDDEN: usize = 24;
const HEADS: usize = 4;
const HEAD_DIM: usize = 6;
const LABELS: usize = 17;
const DIAGNOSTIC_STEPS: usize = 8;

fn precision() -> dre_core::Precision {
    if std::env::var_os("DRE_BF16_GATE").is_some() {
        dre_core::Precision::Bf16Mixed
    } else {
        dre_core::Precision::Fp32
    }
}

fn host(tensor: &Tensor<3>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().expect("float data")
}

fn host_any<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().expect("float data")
}

fn host_int<const D: usize>(tensor: &Tensor<D, Int>) -> Vec<i64> {
    tensor.to_data().try_to_vec_as::<i64>().expect("int data")
}

fn random_tensor<const D: usize>(shape: [usize; D], rng: &mut StdRng, device: &Device) -> Tensor<D> {
    let count = shape.iter().product();
    let values: Vec<f32> = (0..count).map(|_| rng.random_range(-1.0f32..1.0)).collect();
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// PLAN §8.1 elementwise check; prints the required error report.
fn assert_close(name: &str, actual: &[f32], reference: &[f64], scale: f64) {
    assert_eq!(actual.len(), reference.len(), "{name}: length");
    let finite = reference.iter().filter(|r| r.is_finite());
    let rms = (finite.clone().map(|r| r * r).sum::<f64>() / finite.count().max(1) as f64).sqrt();
    let mixed = precision() == dre_core::Precision::Bf16Mixed;
    let rtol = if mixed { 1e-2 } else { 1e-4 };
    let atol = if mixed { 1e-2 } else { 1e-5 } * rms.max(scale);
    let mut max_abs = 0.0f64;
    let mut max_rel: Option<f64> = None;
    let mut ratios = Vec::with_capacity(actual.len());
    for (&x, &r) in actual.iter().zip(reference) {
        let error = (f64::from(x) - r).abs();
        if !r.is_finite() || !f64::from(x).is_finite() {
            assert!(f64::from(x) == r, "{name}: non-finite mismatch {x} vs {r}");
            continue;
        }
        max_abs = max_abs.max(error);
        if r.abs() > atol {
            max_rel = Some(max_rel.unwrap_or(0.0).max(error / r.abs()));
        }
        ratios.push(error / (atol + rtol * r.abs()));
    }
    ratios.sort_by(f64::total_cmp);
    let quantile = |q: f64| ratios.get(((ratios.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
    println!(
        "{name}: max abs {max_abs:.3e}, max rel {}, p50 {:.3}, p99 {:.3}",
        max_rel.map_or("none: all |ref| <= atol".to_string(), |v| format!("{v:.3e}")),
        quantile(0.5),
        quantile(0.99)
    );
    assert!(ratios.last().copied().unwrap_or(0.0) <= 1.0, "{name}: tolerance exceeded");
}

fn as_f64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn entity(spans: &[(usize, usize)]) -> Entity {
    Entity::provided(spans.iter().map(|&(start, end)| TokenSpan::new(start, end)).collect())
}

/// Two rows: row 0 packs documents of 20 and 12 tokens (5 padding), row 1 holds one 30-token document.
fn small_batch() -> (DocumentLayout, Vec<Vec<DocumentEntities>>) {
    let layout = DocumentLayout::packed(vec![vec![20, 12], vec![30]], TOKENS);
    let documents = vec![
        vec![
            DocumentEntities { entities: vec![entity(&[(1, 3), (10, 12)]), entity(&[(5, 6)]), entity(&[(14, 18), (2, 3)])] },
            DocumentEntities { entities: vec![entity(&[(0, 2)]), entity(&[(4, 9), (10, 12)])] },
        ],
        vec![DocumentEntities {
            entities: vec![entity(&[(0, 1)]), entity(&[(3, 7), (20, 22), (27, 30)]), entity(&[(12, 13)]), entity(&[(25, 26)])],
        }],
    ];
    (layout, documents)
}

fn small_denoiser_config() -> AnnotationDenoiserConfig {
    AnnotationDenoiserConfig::new()
        .with_hidden(HIDDEN)
        .with_heads(HEADS)
        .with_head_dim(HEAD_DIM)
        .with_graph_hidden(HIDDEN)
        .with_labels(LABELS)
        .with_precision(precision())
}

struct Fixture {
    layout: BatchLayout,
    plan: SlotPlan,
    slots: SlotTensors,
    h_early: Tensor<3>,
    h_final: Tensor<3>,
}

fn fixture(layout: DocumentLayout, documents: &[Vec<DocumentEntities>], seed: u64, device: &Device) -> Fixture {
    let plan = SlotPlan::new(&layout, documents, &Candidates::AllOrderedPairs).expect("valid plan");
    let slots = plan.tensors(device);
    let mut rng = StdRng::seed_from_u64(seed);
    let shape = [layout.batch(), layout.tokens(), HIDDEN];
    let h_early = random_tensor(shape, &mut rng, device);
    let h_final = random_tensor(shape, &mut rng, device);
    Fixture { layout: BatchLayout::new(layout, device), plan, slots, h_early, h_final }
}

/// Host copy of a `Linear`: weight `[d_in, d_out]` row-major, `d_in`, `d_out`, bias (zeros without bias).
type LinearHost = (Vec<f64>, usize, usize, Vec<f64>);

fn linear_host(linear: &burn::nn::Linear) -> LinearHost {
    let [d_in, d_out] = linear.weight.val().dims();
    let weight = as_f64(&host_any(&linear.weight.val()));
    let bias = linear.bias.as_ref().map_or(vec![0.0; d_out], |b| as_f64(&host_any(&b.val())));
    (weight, d_in, d_out, bias)
}

fn apply(linear: &LinearHost, x: &[f64]) -> Vec<f64> {
    let (weight, d_in, d_out, bias) = linear;
    (0..*d_out).map(|o| bias[o] + (0..*d_in).map(|i| x[i] * weight[i * d_out + o]).sum::<f64>()).collect()
}

fn softmax64(scores: &[f64]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f64 = exp.iter().sum();
    exp.iter().map(|e| e / total).collect()
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn mention_pool() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 11, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).with_distance_features(8).with_precision(precision()).init(&device);
    let features = encoder.forward(f.h_final.clone(), &f.slots);

    // f64 oracle of ẽ = W_e[h_start; h_end; AttnPool(span)] and e = MentionPool(ẽ).
    let h = as_f64(&host(&f.h_final));
    let token = |row: usize, position: usize| &h[(row * TOKENS + position) * HIDDEN..(row * TOKENS + position + 1) * HIDDEN];
    let span_score = linear_host(&encoder.span_score);
    let projection = linear_host(&encoder.mention_projection);
    let mention_score = linear_host(&encoder.mention_score);
    let mut oracle = Vec::new();
    for (row, row_documents) in documents.iter().enumerate() {
        for (document, entities) in row_documents.iter().enumerate() {
            let (first, _) = f.plan.document_range(row, document);
            for entity in &entities.entities {
                let mentions: Vec<Vec<f64>> = entity
                    .mentions
                    .iter()
                    .map(|span| {
                        let positions: Vec<usize> = (first + span.start..first + span.end).collect();
                        let weights = softmax64(&positions.iter().map(|&p| apply(&span_score, token(row, p))[0]).collect::<Vec<_>>());
                        let mut input = Vec::with_capacity(3 * HIDDEN);
                        input.extend_from_slice(token(row, positions[0]));
                        input.extend_from_slice(token(row, *positions.last().unwrap()));
                        input.extend((0..HIDDEN).map(|c| positions.iter().zip(&weights).map(|(&p, w)| w * token(row, p)[c]).sum::<f64>()));
                        apply(&projection, &input)
                    })
                    .collect();
                let weights = softmax64(&mentions.iter().map(|m| apply(&mention_score, m)[0]).collect::<Vec<_>>());
                oracle.extend((0..HIDDEN).map(|c| mentions.iter().zip(&weights).map(|(m, w)| w * m[c]).sum::<f64>()));
            }
        }
    }
    assert_eq!(features.entities.dims(), [f.plan.entity_count(), HIDDEN]);
    assert_close("entity vectors", &host_any(&features.entities), &oracle, 1.0);

    // Only mention tokens are read: changing every other position (padding included) changes nothing.
    let mut covered = vec![false; 2 * TOKENS];
    for (row, row_documents) in documents.iter().enumerate() {
        for (document, entities) in row_documents.iter().enumerate() {
            let (first, _) = f.plan.document_range(row, document);
            for span in entities.entities.iter().flat_map(|e| &e.mentions) {
                (first + span.start..first + span.end).for_each(|p| covered[row * TOKENS + p] = true);
            }
        }
    }
    let mut changed = host(&f.h_final);
    for (position, &is_covered) in covered.iter().enumerate() {
        if !is_covered {
            changed[position * HIDDEN..(position + 1) * HIDDEN].iter_mut().for_each(|v| *v += 3.0);
        }
    }
    let changed = Tensor::<3>::from_data(TensorData::new(changed, [2, TOKENS, HIDDEN]), &device);
    let again = encoder.forward(changed, &f.slots);
    assert_eq!(host_any(&again.entities), host_any(&features.entities), "entities read a non-mention position");

    // Directed pairs differ under swap; padded slots are exactly zero.
    let pairs = host(&features.pairs);
    let m = f.plan.slots_per_row();
    for (row, slots) in f.plan.rows().iter().enumerate() {
        for (k, slot) in slots.iter().enumerate() {
            let swapped = slots
                .iter()
                .position(|s| s.document == slot.document && s.subject == slot.object && s.object == slot.subject)
                .expect("swapped pair present");
            let a = &pairs[(row * m + k) * HIDDEN..(row * m + k + 1) * HIDDEN];
            let b = &pairs[(row * m + swapped) * HIDDEN..(row * m + swapped + 1) * HIDDEN];
            let difference = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(difference > 1e-3, "slot {slot:?} equals its swap");
        }
        for k in slots.len()..m {
            assert!(pairs[(row * m + k) * HIDDEN..(row * m + k + 1) * HIDDEN].iter().all(|&v| v == 0.0));
        }
    }
    assert_eq!((0..=20).map(distance_bucket).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7]);
    assert_eq!(distance_bucket(5000), 13);
}

/// Interleaving endpoint indices changes neither the directed values nor the repeated-index adjoints.
/// The fixture has packed documents, multiple mentions, reversed pairs and padded candidate slots.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn packed_gather_equivalence() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    use burn::tensor::activation::softmax;
    let device = gpu_device().autodiff();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 112, &device);
    let mut rng = StdRng::seed_from_u64(113);
    let entities = random_tensor([f.plan.entity_count(), HIDDEN], &mut rng, &device).require_grad();
    let values = host_any(&entities);
    let indices = host_int(&f.slots.pair_entities);
    let (subject, object) = f.slots.gather_pair_entities(entities.clone());
    let n = f.plan.batch() * f.plan.slots_per_row();
    assert_eq!(f.slots.pair_entities.dims(), [n, 2]);
    for row in 0..f.plan.batch() {
        for k in 0..f.plan.slots_per_row() {
            let expected = f.plan.slot(row, k).map_or([0, 0], |slot| [
                f.plan.entity_index(row, slot.document, slot.subject) as i64,
                f.plan.entity_index(row, slot.document, slot.object) as i64,
            ]);
            let flat = row * f.plan.slots_per_row() + k;
            assert_eq!(&indices[flat * 2..flat * 2 + 2], &expected);
        }
    }
    let expected = |field: usize| indices.chunks_exact(2).enumerate()
        .flat_map(|(slot,pair)| {
            let real=f.plan.slot(slot/f.plan.slots_per_row(),slot%f.plan.slots_per_row()).is_some();
            values[pair[field] as usize * HIDDEN..(pair[field] as usize + 1) * HIDDEN]
                .iter().map(move |&x|if real {f64::from(x)}else{0.0})
        }).collect::<Vec<_>>();
    assert_close("packed subject gather", &host_any(&subject), &expected(0), 1.0);
    assert_close("packed object gather", &host_any(&object), &expected(1), 1.0);
    let subject_weight = random_tensor([n, HIDDEN], &mut rng, &device);
    let object_weight = random_tensor([n, HIDDEN], &mut rng, &device);
    let sw = host_any(&subject_weight);
    let ow = host_any(&object_weight);
    let grads = ((subject * subject_weight).sum() + (object * object_weight).sum()).backward();
    let mut reference = vec![0.0f64; values.len()];
    for (slot, pair) in indices.chunks_exact(2).enumerate() {
        if f.plan.slot(slot/f.plan.slots_per_row(),slot%f.plan.slots_per_row()).is_none() {continue;}
        for channel in 0..HIDDEN {
            reference[pair[0] as usize * HIDDEN + channel] += f64::from(sw[slot * HIDDEN + channel]);
            reference[pair[1] as usize * HIDDEN + channel] += f64::from(ow[slot * HIDDEN + channel]);
        }
    }
    assert_close("packed pair gather input gradient", &host_any(&entities.grad(&grads).expect("pair gather gradient")), &reference, 1.0);

    // Independent old two-gather mention implementation, with unchanged pooling/projection arithmetic.
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).with_distance_features(8)
        .with_precision(precision()).init(&device);
    let source = f.h_final.clone().require_grad();
    let actual = encoder.mentions(source.clone(), &f.slots);
    let old_source = Tensor::<3>::from_data(source.to_data(), &device).require_grad();
    let flat = old_source.clone().reshape([f.plan.batch() * TOKENS, HIDDEN]);
    let [mentions, span] = f.slots.mention_token_missing.dims();
    let tokens = flat.clone().select(0, f.slots.mention_tokens.clone()).reshape([mentions, span, HIDDEN]);
    let mixed = precision() == dre_core::Precision::Bf16Mixed;
    let scores = dre_core::project(&encoder.span_score, tokens.clone(), mixed).reshape([mentions, span])
        .mask_fill(f.slots.mention_token_missing.clone(), f32::NEG_INFINITY);
    let pooled = (tokens * softmax(scores, 1).unsqueeze_dim::<3>(2)).sum_dim(1).reshape([mentions, HIDDEN]);
    let boundaries = host_int(&f.slots.mention_boundaries);
    let index = |field: usize| Tensor::<1, Int>::from_data(
        TensorData::new(boundaries.chunks_exact(2).map(|pair| pair[field] as i32).collect::<Vec<_>>(), [mentions]), &device);
    let start = flat.clone().select(0, index(0));
    let end = flat.select(0, index(1));
    let old = dre_core::project(&encoder.mention_projection, Tensor::cat(vec![start, end, pooled], 1), mixed);
    assert_close("packed mention endpoints", &host_any(&actual), &as_f64(&host_any(&old)), 1.0);
    let upstream = random_tensor([mentions, HIDDEN], &mut rng, &device);
    let actual_grad = (actual * upstream.clone()).sum().backward();
    let old_grad = (old * upstream).sum().backward();
    assert_close("packed mention endpoint gradient", &host(&source.grad(&actual_grad).expect("packed source gradient")),
        &as_f64(&host(&old_source.grad(&old_grad).expect("old source gradient"))), 1.0);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn denoiser_contract() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 12, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let config = small_denoiser_config();
    let denoiser = config.init(&device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let (b, m) = (2, f.plan.slots_per_row());

    let banks = |cache: &DocumentCache| {
        [&cache.early_bank.key, &cache.early_bank.value, &cache.final_bank.key, &cache.final_bank.value].map(|bank| bank.clone())
    };
    for bank in banks(&cache) {
        assert_eq!(bank.dims(), [b, HEADS, TOKENS, HEAD_DIM]);
    }
    let state = SoftState::initial(&f.plan, &f.slots, LABELS, None, &device);
    let q = denoiser.queries(&pairs, &cache, &f.slots, &state);
    let s1 = &denoiser.sparse_global_attention_1;
    let s2 = &denoiser.sparse_global_attention_2;
    assert_eq!(s1.query_heads(q.clone()).dims(), [b, HEADS, m, HEAD_DIM]);
    assert_eq!(s2.query_heads(q.clone()).dims(), [b, HEADS, m, HEAD_DIM]);
    let outside = f.slots.outside_document(0..m);
    assert_eq!(s1.weights(q.clone(), &cache.early_bank, outside.clone()).dims(), [b, HEADS, m, TOKENS]);
    assert_eq!(s2.weights(q.clone(), &cache.final_bank, outside.clone()).dims(), [b, HEADS, m, TOKENS]);
    assert_eq!(s1.forward(q.clone(), &cache.early_bank, outside.clone()).dims(), [b, m, HIDDEN]);
    assert_eq!(s2.forward(q, &cache.final_bank, outside).dims(), [b, m, HIDDEN]);
    for (name, first, second) in [
        ("W_Q", &s1.query.weight, &s2.query.weight),
        ("W_K", &s1.key.weight, &s2.key.weight),
        ("W_V", &s1.value.weight, &s2.value.weight),
        ("W_O", &s1.output.weight, &s2.output.weight),
    ] {
        assert_ne!(host_any(&first.val()), host_any(&second.val()), "S1 and S2 share {name}");
        assert_ne!(first.id, second.id, "S1 and S2 share the {name} parameter");
    }

    let banks_before: Vec<Vec<f32>> = banks(&cache).iter().map(host_any).collect();
    let schedule = config.schedule();
    let output = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &schedule, None);
    let banks_after: Vec<Vec<f32>> = banks(&cache).iter().map(host_any).collect();
    assert_eq!(banks_before, banks_after, "banks must stay identical across refinement steps");
    assert_eq!(output.steps, schedule.steps);
    assert_eq!(output.last.relation.dims(), [b, m, LABELS]);
    assert_eq!(output.last.evidence_start.dims(), [b, m, TOKENS]);
    assert_eq!(output.last.evidence_end.dims(), [b, m, TOKENS]);
    assert_eq!(output.state.relation.dims(), [b, m, LABELS]);

    // Each layer contributes: removing its output projection changes the relation logits.
    let reference = host(&denoiser.step(&pairs, &cache, &f.slots, &state, 64).relation);
    for layer in [SparseGlobalAttention1::NAME, SparseGlobalAttention2::NAME] {
        let mut changed = denoiser.clone();
        let output = if layer == SparseGlobalAttention1::NAME {
            &mut changed.sparse_global_attention_1.output
        } else {
            &mut changed.sparse_global_attention_2.output
        };
        output.weight = Param::from_tensor(Tensor::zeros(output.weight.val().dims(), &device));
        let logits = host(&changed.step(&pairs, &cache, &f.slots, &state, 64).relation);
        let difference = logits.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(difference > 1e-4, "{layer} has no effect");
    }

    // No candidate slot (M = 0): neither layer runs, outputs are empty, no step is counted.
    let lonely = DocumentLayout::packed(vec![vec![20, 12], vec![30]], TOKENS);
    let lonely_documents =
        vec![vec![DocumentEntities { entities: vec![entity(&[(1, 3)])] }, DocumentEntities::default()], vec![DocumentEntities::default()]];
    let lonely = fixture(lonely, &lonely_documents, 12, &device);
    assert_eq!(lonely.plan.slots_per_row(), 0);
    let lonely_pairs = PairFeatures { entities: Tensor::zeros([1, HIDDEN], &device), pairs: Tensor::zeros([b, 0, HIDDEN], &device) };
    let lonely_cache = denoiser.prepare(lonely.h_early.clone(), lonely.h_final.clone(), &lonely.layout);
    let lonely_state = SoftState::initial(&lonely.plan, &lonely.slots, LABELS, None, &device);
    let empty = denoiser.step(&lonely_pairs, &lonely_cache, &lonely.slots, &lonely_state, 64);
    assert_eq!(empty.relation.dims(), [b, 0, LABELS]);
    assert_eq!(empty.evidence_start.dims(), [b, 0, TOKENS]);
    assert_eq!(empty.evidence_end.dims(), [b, 0, TOKENS]);
    let empty = denoiser.run(&lonely.plan, &lonely_pairs, &lonely_cache, &lonely.slots, &schedule, None);
    assert_eq!(empty.steps, 0);
    assert_eq!(empty.last.relation.dims(), [b, 0, LABELS]);
    assert_eq!(empty.state.relation.dims(), [b, 0, LABELS]);
    assert_eq!(empty.state.evidence_start.dims(), [b, 0, TOKENS]);
    assert!(decode(&lonely.plan, &empty.state, 0, 1.0).is_empty(), "zero annotations");

    // Spec default sizes: banks [B, 8, T, 64], relation logits [B, M, 64]; no vocabulary axis anywhere.
    let default_config = AnnotationDenoiserConfig::new();
    let full = default_config.init(&device);
    let full_encoder = PairEncoderConfig::new().init(&device);
    let mut rng = StdRng::seed_from_u64(3);
    let h = random_tensor([2, TOKENS, 512], &mut rng, &device);
    let full_pairs = full_encoder.forward(h.clone(), &f.slots);
    let full_cache = full.prepare(h.clone(), h, &f.layout);
    for bank in banks(&full_cache) {
        assert_eq!(bank.dims(), [2, 8, TOKENS, 64]);
    }
    let full_state = SoftState::initial(&f.plan, &f.slots, 64, None, &device);
    let full_q = full.queries(&full_pairs, &full_cache, &f.slots, &full_state);
    let full_outside = f.slots.outside_document(0..m);
    let weights_1 = full.sparse_global_attention_1.weights(full_q.clone(), &full_cache.early_bank, full_outside.clone());
    let weights_2 = full.sparse_global_attention_2.weights(full_q.clone(), &full_cache.final_bank, full_outside.clone());
    assert_eq!((weights_1.dims(), weights_2.dims()), ([2, 8, m, TOKENS], [2, 8, m, TOKENS]));
    let read_1 = full.sparse_global_attention_1.forward(full_q.clone(), &full_cache.early_bank, full_outside.clone());
    let read_2 = full.sparse_global_attention_2.forward(full_q, &full_cache.final_bank, full_outside);
    assert_eq!((read_1.dims(), read_2.dims()), ([2, m, 512], [2, m, 512]));
    let full_output = full.run(&f.plan, &full_pairs, &full_cache, &f.slots, &default_config.schedule(), None);
    assert_eq!(full_output.last.relation.dims(), [2, m, 64]);
    assert_eq!(full_output.last.evidence_start.dims(), [2, m, TOKENS]);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn baseline_head_slots() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let head = BaselineHeadConfig::new().with_hidden(HIDDEN).with_heads(HEADS).with_head_dim(HEAD_DIM).with_labels(LABELS).init(&device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);

    // Slots read in chunks of 3 cover all M; padded slots are exactly zero.
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 13, &device);
    let m = f.plan.slots_per_row();
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let logits = head.forward(&pairs, f.h_final.clone(), &f.layout, &f.slots, 3);
    assert_eq!(logits.dims(), [2, m, LABELS]);
    let values = host(&logits);
    for (row, slots) in f.plan.rows().iter().enumerate() {
        for k in slots.len()..m {
            assert!(values[(row * m + k) * LABELS..(row * m + k + 1) * LABELS].iter().all(|&v| v == 0.0), "padded slot {row}/{k}");
        }
    }

    // No candidate slot (M = 0): empty logits [B, 0, R] instead of a panic.
    let lonely = DocumentLayout::packed(vec![vec![20, 12], vec![30]], TOKENS);
    let lonely_documents =
        vec![vec![DocumentEntities { entities: vec![entity(&[(1, 3)])] }, DocumentEntities::default()], vec![DocumentEntities::default()]];
    let lonely = fixture(lonely, &lonely_documents, 14, &device);
    assert_eq!(lonely.plan.slots_per_row(), 0);
    let lonely_pairs = PairFeatures { entities: Tensor::zeros([1, HIDDEN], &device), pairs: Tensor::zeros([2, 0, HIDDEN], &device) };
    let empty = head.forward(&lonely_pairs, lonely.h_final.clone(), &lonely.layout, &lonely.slots, 3);
    assert_eq!(empty.dims(), [2, 0, LABELS]);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn global_read_addressability() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    const T: usize = 777;
    let device = gpu_device();
    let heads = 2;
    let head_dim = 64;
    // Row 0: one 777-token document. Row 1: documents of 400 and 300 tokens, then 77 padding positions.
    let layout = DocumentLayout::packed(vec![vec![T], vec![400, 300]], T);
    let (starts, ends) = layout.limits_host();
    let mut rng = StdRng::seed_from_u64(5);
    let mut keys = vec![0.0f32; 2 * heads * T * head_dim];
    for row in keys.chunks_mut(head_dim) {
        row.iter_mut().for_each(|v| *v = rng.random_range(-1.0..1.0));
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v /= norm);
    }
    // Each query is the key of its own position, scaled.
    let queries: Vec<f32> = keys.iter().map(|v| v * 400.0).collect();
    // Value channel 0 encodes the position.
    let mut values = vec![0.0f32; 2 * heads * T * head_dim];
    for (index, row) in values.chunks_mut(head_dim).enumerate() {
        row[0] = (index % T) as f32 / T as f32;
        row[1] = 1.0;
    }
    let shape = [2, heads, T, head_dim];
    let tensor = |data: Vec<f32>| Tensor::<4>::from_data(TensorData::new(data, shape), &device);
    // Padded queries are given the whole row so their softmax row is defined; only valid queries are checked.
    let first: Vec<i32> = starts.iter().zip(&ends).map(|(&s, &e)| if e < s { 0 } else { s }).collect();
    let last: Vec<i32> = starts.iter().zip(&ends).map(|(&s, &e)| if e < s { T as i32 - 1 } else { e }).collect();
    let first = Tensor::<2, Int>::from_data(TensorData::new(first, [2, T]), &device);
    let last = Tensor::<2, Int>::from_data(TensorData::new(last, [2, T]), &device);
    let outside = dre_relations::plan::document_key_mask(first, last, T);

    let weights = host_any(&read_weights(tensor(queries.clone()), tensor(keys.clone()), outside.clone()));
    let read = host_any(&exact_read(tensor(queries), tensor(keys), tensor(values), outside));
    let mut checked = 0;
    for row in 0..2 {
        for head in 0..heads {
            for t in 0..T {
                let (start, end) = (starts[row * T + t], ends[row * T + t]);
                if end < start {
                    continue;
                }
                let base = ((row * heads + head) * T + t) * T;
                let w = &weights[base..base + T];
                let argmax = (0..T).fold(0, |best, s| if w[s] > w[best] { s } else { best });
                assert_eq!(argmax, t, "row {row} head {head}: query {t} is not addressed to its key");
                for (s, &weight) in w.iter().enumerate() {
                    if (s as i32) < start || (s as i32) > end {
                        assert_eq!(weight, 0.0, "row {row}: key {s} outside the document of query {t} got weight");
                    }
                }
                let out = ((row * heads + head) * T + t) * head_dim;
                assert!((read[out] - t as f32 / T as f32).abs() < 1e-3, "read of {t} returned {}", read[out]);
                assert!((read[out + 1] - 1.0).abs() < 1e-4);
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 2 * (T + 700));
}

/// Host copy of one sparse global-attention layer with an `f64` forward (spec §4.1.1):
/// `x + W_O · softmax(Q Kᵀ / √head_dim + mask) V`, `Q = RMSNorm(x) W_Q`, `K, V = (H ⊙ valid) W_{K,V}`.
#[derive(Clone)]
struct LayerReference {
    gamma: Vec<f64>,
    epsilon: f64,
    query: LinearHost,
    key: LinearHost,
    value: LinearHost,
    output: LinearHost,
    heads: usize,
    head_dim: usize,
}

/// Shapes of one reference evaluation: `x: [B, C, h]`, `bank: [B, T, h]`, `valid: [B, T]`, `outside: [B, C, T]`.
struct ReferenceInputs<'a> {
    x: &'a [f64],
    valid: &'a [f64],
    outside: &'a [bool],
    batch: usize,
    slots: usize,
    tokens: usize,
}

impl LayerReference {
    fn new(norm: &burn::nn::RmsNorm, linears: [&burn::nn::Linear; 4], heads: usize, head_dim: usize) -> Self {
        let [query, key, value, output] = linears.map(linear_host);
        Self { gamma: as_f64(&host_any(&norm.gamma.val())), epsilon: norm.epsilon, query, key, value, output, heads, head_dim }
    }

    /// Layer output `[B, C, h]`.
    fn forward(&self, inputs: &ReferenceInputs, bank: &[f64]) -> Vec<f64> {
        let ReferenceInputs { x, valid, outside, batch, slots, tokens } = *inputs;
        let h = self.gamma.len();
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut out = Vec::with_capacity(batch * slots * h);
        for row in 0..batch {
            let project = |linear: &LinearHost| -> Vec<Vec<f64>> {
                (0..tokens)
                    .map(|p| {
                        let flat = row * tokens + p;
                        let token: Vec<f64> = bank[flat * h..(flat + 1) * h].iter().map(|v| v * valid[flat]).collect();
                        apply(linear, &token)
                    })
                    .collect()
            };
            let keys = project(&self.key);
            let values = project(&self.value);
            for slot in 0..slots {
                let flat = row * slots + slot;
                let state = &x[flat * h..(flat + 1) * h];
                let rms = (state.iter().map(|v| v * v).sum::<f64>() / h as f64 + self.epsilon).sqrt();
                let normed: Vec<f64> = state.iter().zip(&self.gamma).map(|(v, g)| v / rms * g).collect();
                let q = apply(&self.query, &normed);
                let allowed: Vec<usize> = (0..tokens).filter(|&p| !outside[flat * tokens + p]).collect();
                let mut read = vec![0.0; self.heads * self.head_dim];
                for head in 0..self.heads {
                    let channels = head * self.head_dim..(head + 1) * self.head_dim;
                    let scores: Vec<f64> =
                        allowed.iter().map(|&p| channels.clone().map(|d| q[d] * keys[p][d]).sum::<f64>() * scale).collect();
                    let weights = softmax64(&scores);
                    for d in channels {
                        read[d] = allowed.iter().zip(&weights).map(|(&p, w)| w * values[p][d]).sum();
                    }
                }
                out.extend(state.iter().zip(apply(&self.output, &read)).map(|(s, r)| s + r));
            }
        }
        out
    }

    /// `Σ forward ⊙ g`.
    fn loss(&self, inputs: &ReferenceInputs, bank: &[f64], g: &[f64]) -> f64 {
        self.forward(inputs, bank).iter().zip(g).map(|(o, g)| o * g).sum()
    }
}

/// Central differences of `loss` at `point`, one entry at a time.
fn numeric_gradient(point: &[f64], loss: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    const STEP: f64 = 1e-6;
    let mut moved = point.to_vec();
    (0..point.len())
        .map(|i| {
            moved[i] = point[i] + STEP;
            let up = loss(&moved);
            moved[i] = point[i] - STEP;
            let down = loss(&moved);
            moved[i] = point[i];
            (up - down) / (2.0 * STEP)
        })
        .collect()
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn sparse_global_reference() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 17, &device);
    // Test the standalone candidate explicitly, not the production FP32 fallback.
    let sparse = small_denoiser_config().sparse_global_attention().with_precision(precision());
    let s1 = SparseGlobalAttention1::new(&sparse, &device);
    let s2 = SparseGlobalAttention2::new(&sparse, &device);
    let (b, c) = (2, f.plan.slots_per_row());
    let mut rng = StdRng::seed_from_u64(18);
    let x = random_tensor([b, c, HIDDEN], &mut rng, &device);
    let g_early = random_tensor([b, c, HIDDEN], &mut rng, &device);
    let g_final = random_tensor([b, c, HIDDEN], &mut rng, &device);
    let h_early = f.h_early.clone().require_grad();
    let h_final = f.h_final.clone().require_grad();

    // Both layers on packed documents with padding (row 0: 20 + 12 tokens and 5 padding positions).
    let early_bank = s1.project_bank(h_early.clone() * f.layout.valid.clone());
    let final_bank = s2.project_bank(h_final.clone() * f.layout.valid.clone());
    let outside = f.slots.outside_document(0..c);
    let out_early = s1.forward(x.clone(), &early_bank, outside.clone());
    let out_final = s2.forward(x.clone(), &final_bank, outside.clone());
    let loss = (out_early.clone() * g_early.clone()).sum() + (out_final.clone() * g_final.clone()).sum();
    let grads = loss.backward();

    let x_host = as_f64(&host(&x));
    let valid = as_f64(&host_any(&f.layout.valid));
    let outside_host: Vec<bool> = outside.to_data().iter::<bool>().collect();
    assert!(valid.contains(&0.0) && outside_host.contains(&true), "the example has padding and packed documents");
    let inputs = ReferenceInputs { x: &x_host, valid: &valid, outside: &outside_host, batch: b, slots: c, tokens: TOKENS };
    let layers = [
        (
            SparseGlobalAttention1::NAME,
            LayerReference::new(&s1.norm, [&s1.query, &s1.key, &s1.value, &s1.output], s1.heads(), s1.head_dim()),
            &out_early,
            &g_early,
            &h_early,
            s1.query.weight.val(),
        ),
        (
            SparseGlobalAttention2::NAME,
            LayerReference::new(&s2.norm, [&s2.query, &s2.key, &s2.value, &s2.output], s2.heads(), s2.head_dim()),
            &out_final,
            &g_final,
            &h_final,
            s2.query.weight.val(),
        ),
    ];
    for (name, reference, out, g, bank, query_weight) in layers {
        let bank_host = as_f64(&host(bank));
        let g = as_f64(&host(g));
        assert_close(&format!("{name} forward"), &host(out), &reference.forward(&inputs, &bank_host), 1.0);

        let query_gradient = numeric_gradient(&reference.query.0, |weight| {
            let mut moved = reference.clone();
            moved.query.0 = weight.to_vec();
            moved.loss(&inputs, &bank_host, &g)
        });
        let gpu_query = host_any(&query_weight.grad(&grads).expect("W_Q gradient"));
        assert_close(&format!("{name} dL/dW_Q"), &gpu_query, &query_gradient, 0.0);

        let bank_gradient = numeric_gradient(&bank_host, |moved| reference.loss(&inputs, moved, &g));
        let gpu_bank = host_any(&bank.grad(&grads).expect("bank gradient"));
        assert!(gpu_bank.iter().any(|&v| v != 0.0), "{name}: no gradient reaches its bank");
        assert_close(&format!("{name} dL/dH_bank"), &gpu_bank, &bank_gradient, 0.0);
    }
}

/// `linear.weight = diag(diagonal)` without bias.
fn diagonal_linear(linear: &mut burn::nn::Linear, diagonal: &[f32], device: &Device) {
    let n = diagonal.len();
    let mut weight = vec![0.0f32; n * n];
    for (i, &d) in diagonal.iter().enumerate() {
        weight[i * n + i] = d;
    }
    linear.weight = Param::from_tensor(Tensor::from_data(TensorData::new(weight, [n, n]), device));
    linear.bias = None;
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn distant_needle() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    const T: usize = 2048;
    const RADIUS: usize = 128;
    let device = gpu_device();
    let config = SparseGlobalAttentionConfig::new();
    let h = config.hidden;
    assert_eq!((h, config.heads, config.head_dim), (512, 8, 64));

    // Channel 0 of every source token codes its position; channels 1.. hold content. Three sign patterns are
    // the triggers, placed early, in the middle and at the end of each source, far outside a ±128 window of each
    // other. Row 0: one 2048-token source. Row 1: a 1900-token source, then padding holding stronger copies of
    // the triggers, which must get no weight.
    let lengths = [T, 1900];
    let triggers = [[3usize, 1024, 2044], [7, 950, 1899]];
    for row in triggers {
        assert!(row.windows(2).all(|pair| pair[1] - pair[0] > 2 * RADIUS));
    }
    let mut rng = StdRng::seed_from_u64(31);
    let patterns: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..h).map(|d| if d == 0 { 0.0 } else if rng.random_bool(0.5) { 1.0 } else { -1.0 }).collect())
        .collect();
    let mut bank = vec![0.0f32; 2 * T * h];
    for row in 0..2 {
        for p in 0..T {
            let token = &mut bank[(row * T + p) * h..(row * T + p + 1) * h];
            token[0] = p as f32 / T as f32;
            token[1..].iter_mut().for_each(|v| *v = rng.random_range(-0.1..0.1));
        }
        for (pattern, &p) in patterns.iter().zip(&triggers[row]) {
            bank[(row * T + p) * h + 1..(row * T + p + 1) * h].copy_from_slice(&pattern[1..]);
        }
    }
    for (pattern, p) in patterns.iter().zip([1950usize, 2000, 2047]) {
        let decoy: Vec<f32> = pattern[1..].iter().map(|v| 3.0 * v).collect();
        bank[(T + p) * h + 1..(T + p + 1) * h].copy_from_slice(&decoy);
    }
    let bank = Tensor::<3>::from_data(TensorData::new(bank, [2, T, h]), &device);
    // Slot k of each row queries trigger k.
    let queries: Vec<f32> = (0..2).flat_map(|_| patterns.iter().flatten().copied()).collect();
    let x = Tensor::<3>::from_data(TensorData::new(queries, [2, 3, h]), &device);
    let first = Tensor::<2, Int>::from_data(TensorData::new(vec![0i32; 6], [2, 3]), &device);
    let last: Vec<i32> = lengths.iter().flat_map(|&length| [length as i32 - 1; 3]).collect();
    let last = Tensor::<2, Int>::from_data(TensorData::new(last, [2, 3]), &device);
    let outside = dre_relations::plan::document_key_mask(first, last, T);

    // W_Q = W_V = W_O = I; W_K = 4·I except the position channel, so keys match content only.
    let ones = vec![1.0f32; h];
    let mut keys = vec![4.0f32; h];
    keys[0] = 0.0;
    let mut s1 = SparseGlobalAttention1::new(&config, &device);
    let mut s2 = SparseGlobalAttention2::new(&config, &device);
    for (linear, diagonal) in [(&mut s1.query, &ones), (&mut s1.key, &keys), (&mut s1.value, &ones), (&mut s1.output, &ones)] {
        diagonal_linear(linear, diagonal, &device);
    }
    for (linear, diagonal) in [(&mut s2.query, &ones), (&mut s2.key, &keys), (&mut s2.value, &ones), (&mut s2.output, &ones)] {
        diagonal_linear(linear, diagonal, &device);
    }
    let bank_1 = s1.project_bank(bank.clone());
    let bank_2 = s2.project_bank(bank);
    let runs = [
        (
            SparseGlobalAttention1::NAME,
            s1.weights(x.clone(), &bank_1, outside.clone()),
            s1.forward(x.clone(), &bank_1, outside.clone()),
        ),
        (
            SparseGlobalAttention2::NAME,
            s2.weights(x.clone(), &bank_2, outside.clone()),
            s2.forward(x.clone(), &bank_2, outside),
        ),
    ];
    for (name, weights, out) in runs {
        assert_eq!(weights.dims(), [2, 8, 3, T]);
        let weights = host_any(&weights);
        let read = host(&(out - x.clone()));
        for row in 0..2 {
            for (k, &trigger) in triggers[row].iter().enumerate() {
                for head in 0..8 {
                    let w = &weights[((row * 8 + head) * 3 + k) * T..((row * 8 + head) * 3 + k + 1) * T];
                    let argmax = (0..T).fold(0, |best, p| if w[p] > w[best] { p } else { best });
                    assert_eq!(argmax, trigger, "{name} row {row} slot {k} head {head}: pointer");
                    assert!(w[trigger] > 0.999, "{name} row {row} slot {k} head {head}: weight {} on the trigger", w[trigger]);
                    assert!(w[lengths[row]..].iter().all(|&v| v == 0.0), "{name} row {row}: padding got weight");
                }
                // Head 0 reads the position channel back: the read returns the trigger's index.
                let position = read[(row * 3 + k) * h] * T as f32;
                assert!((position - trigger as f32).abs() < 0.05, "{name} row {row} slot {k}: read position {position}");
            }
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn sparse_global_isolation() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 19, &device);
    let denoiser = small_denoiser_config().init(&device);
    let m = f.plan.slots_per_row();
    let mut rng = StdRng::seed_from_u64(20);
    let x = random_tensor([2, m, HIDDEN], &mut rng, &device);
    let delta = random_tensor([2, TOKENS, HIDDEN], &mut rng, &device);
    let outside = f.slots.outside_document(0..m);
    // The S1 and S2 reads of the same slot states for given banks.
    let reads = |h_early: Tensor<3>, h_final: Tensor<3>| {
        let cache = denoiser.prepare(h_early, h_final, &f.layout);
        let early = denoiser.sparse_global_attention_1.forward(x.clone(), &cache.early_bank, outside.clone());
        let last = denoiser.sparse_global_attention_2.forward(x.clone(), &cache.final_bank, outside.clone());
        (host(&early), host(&last))
    };
    let max_difference = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

    let (s1, s2) = reads(f.h_early.clone(), f.h_final.clone());
    let (s1_early, s2_early) = reads(f.h_early.clone() + delta.clone(), f.h_final.clone());
    let (s1_final, s2_final) = reads(f.h_early.clone(), f.h_final.clone() + delta);
    assert!(max_difference(&s1_early, &s1) > 1e-2, "perturbing H_early does not change S1");
    assert_close("S2 read under an H_early perturbation", &s2_early, &as_f64(&s2), 1.0);
    assert!(max_difference(&s2_final, &s2) > 1e-2, "perturbing H_final does not change S2");
    assert_close("S1 read under an H_final perturbation", &s1_final, &as_f64(&s1), 1.0);
}


fn simplex_check(name: &str, values: &[f32], width: usize) {
    for (index, row) in values.chunks(width).enumerate() {
        assert!(row.iter().all(|&v| v >= 0.0), "{name}: negative entry in row {index}");
        let total: f32 = row.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "{name}: row {index} sums to {total}");
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn diffusion_state() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 13, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let config = small_denoiser_config();
    let denoiser = config.init(&device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let schedule = config.schedule();
    let m = f.plan.slots_per_row();

    let initial = SoftState::initial(&f.plan, &f.slots, LABELS, None, &device);
    let pointers = (host_int(&initial.subject), host_int(&initial.object));
    let mut state = initial.clone();
    let mut previous_rho = host(&state.visibility);
    for step in 0..schedule.steps {
        let output = denoiser.step(&pairs, &cache, &f.slots, &state, schedule.slot_chunk);
        state = state.update(&output, &schedule);
        simplex_check("Z_rel", &host(&state.relation), LABELS);
        for evidence in [&state.evidence_start, &state.evidence_end] {
            let values = host(evidence);
            simplex_check("Z_evidence", &values, TOKENS);
            for (row, slots) in f.plan.rows().iter().enumerate() {
                for (k, slot) in slots.iter().enumerate() {
                    let (first, last) = f.plan.document_range(row, slot.document);
                    let base = (row * m + k) * TOKENS;
                    for p in (0..TOKENS).filter(|p| *p < first || *p > last) {
                        assert_eq!(
                            values[base + p], 0.0,
                            "step {step}: slot {slot:?} has evidence mass at position {p} outside [{first}, {last}]"
                        );
                    }
                }
            }
        }
        assert_eq!((host_int(&state.subject), host_int(&state.object)), pointers, "observed pointers changed");
        let rho = host(&state.visibility);
        for (slot, (now, before)) in rho.chunks(FIELDS).zip(previous_rho.chunks(FIELDS)).enumerate() {
            assert_eq!((now[SUBJECT], now[OBJECT]), (1.0, 1.0), "observed rho at slot {slot}");
            for field in [RELATION, EVIDENCE] {
                assert!(now[field] >= before[field], "rho decreased");
                let expected = (step + 1) as f32 / schedule.steps as f32;
                assert!((now[field] - expected).abs() < 1e-6, "rho {} after step {step}", now[field]);
            }
        }
        previous_rho = rho;
    }
    assert!(previous_rho.chunks(FIELDS).all(|rho| rho.iter().all(|&v| v == 1.0)), "rho must reach 1");
    assert_eq!(host_int(&state.step).into_iter().max(), Some(schedule.steps as i64));

    let run = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &schedule, None);
    assert_eq!(run.steps, schedule.steps);
    assert_close("run = manual steps", &host(&run.state.relation), &as_f64(&host(&state.relation)), 1.0);
    let too_many = DenoiseSchedule { steps: 9, ..schedule };
    assert!(catch_unwind(AssertUnwindSafe(|| denoiser.check_schedule(&too_many))).is_err(), "9 > max steps accepted");

    // A masked field stays revisable after rho > 0: force label 3, then label 11.
    let mut forced = denoiser.clone();
    let bias = |label: usize| {
        let mut values = vec![0.0f32; LABELS];
        values[label] = 60.0;
        Param::from_tensor(Tensor::<1>::from_data(TensorData::new(values, [LABELS]), &device))
    };
    forced.relation_head.bias = Some(bias(3));
    let mut state = initial.clone();
    state = state.update(&forced.step(&pairs, &cache, &f.slots, &state, 64), &schedule);
    let top = |state: &SoftState| -> Vec<usize> {
        host(&state.relation)
            .chunks(LABELS)
            .map(|z| (0..LABELS).fold(0, |best, v| if z[v] > z[best] { v } else { best }))
            .collect()
    };
    let valid: Vec<usize> = (0..2).flat_map(|row| (0..f.plan.rows()[row].len()).map(move |k| row * m + k)).collect();
    assert!(valid.iter().all(|&slot| top(&state)[slot] == 3));
    forced.relation_head.bias = Some(bias(11));
    for _ in 0..2 {
        state = state.update(&forced.step(&pairs, &cache, &f.slots, &state, 64), &schedule);
    }
    assert!(valid.iter().all(|&slot| top(&state)[slot] == 11), "masked label could not be revised");

    // Batch equivalence with variable M: each row alone gives the same outputs as the padded batch.
    let batch_output = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &schedule, None);
    let batch_relation = host(&batch_output.last.relation);
    let batch_start = host(&batch_output.last.evidence_start);
    for row in 0..2 {
        let lengths = f.layout.host.documents_per_row()[row].clone();
        let alone_layout = DocumentLayout::packed(vec![lengths], TOKENS);
        let plan = SlotPlan::new(&alone_layout, &documents[row..=row], &Candidates::AllOrderedPairs).unwrap();
        let slots = plan.tensors(&device);
        let layout = BatchLayout::new(alone_layout, &device);
        let pick = |x: &Tensor<3>| x.clone().slice([row..row + 1]);
        let alone_pairs = encoder.forward(pick(&f.h_final), &slots);
        let alone_cache = denoiser.prepare(pick(&f.h_early), pick(&f.h_final), &layout);
        let alone = denoiser.run(&plan, &alone_pairs, &alone_cache, &slots, &schedule, None);
        let count = plan.slot_count();
        let reference_relation: Vec<f64> = as_f64(&batch_relation[row * m * LABELS..(row * m + count) * LABELS]);
        assert_close("batch vs alone relation", &host(&alone.last.relation)[..count * LABELS], &reference_relation, 1.0);
        let finite = |values: &[f32]| values.iter().map(|&v| if v.is_finite() { v } else { -1e30 }).collect::<Vec<_>>();
        let reference_start = as_f64(&finite(&batch_start[row * m * TOKENS..(row * m + count) * TOKENS]));
        assert_close("batch vs alone evidence", &finite(&host(&alone.last.evidence_start)[..count * TOKENS]), &reference_start, 1.0);
    }
}

fn gold_for_small_batch() -> Vec<GoldRelation> {
    vec![
        GoldRelation { row: 0, document: 0, subject: 0, object: 1, label: 5, evidence: Some(TokenSpan::new(4, 9)) },
        GoldRelation { row: 0, document: 1, subject: 1, object: 0, label: 2, evidence: None },
        GoldRelation { row: 1, document: 0, subject: 2, object: 3, label: 16, evidence: Some(TokenSpan::new(14, 15)) },
    ]
}

/// One byte per token for every document of `small_batch`: `(row, document, first token, text, offsets)`.
fn small_texts() -> Vec<(usize, usize, usize, String, Vec<(usize, usize)>)> {
    [(0, 0, 0, 20), (0, 1, 20, 12), (1, 0, 0, 30)]
        .into_iter()
        .map(|(row, document, first, tokens)| {
            (row, document, first, "a".repeat(tokens), (0..tokens).map(|token| (token, token + 1)).collect())
        })
        .collect()
}

/// The labelled single-layout diagnostic retains its configured eight real calls.
fn chain_config() -> AnnotationDenoiserConfig {
    small_denoiser_config().with_refinement_steps(DIAGNOSTIC_STEPS).with_max_refinement_steps(DIAGNOSTIC_STEPS)
}

/// The joint refinement chain of `small_batch` with the provided entities' boundaries observed (first mention),
/// and one loss document per `(row, document)`.
#[allow(clippy::too_many_arguments)]
fn joint_chain(
    denoiser: &AnnotationDenoiser,
    f: &Fixture,
    documents: &[Vec<DocumentEntities>],
    pairs: &PairFeatures,
    cache: &DocumentCache,
    schedule: &DenoiseSchedule,
    training: &DenoiserTrainingConfig,
) -> (QueryRefinement, Vec<QueryLossDocument>, SourcePointerContext) {
    let texts = small_texts();
    let sources: Vec<SourcePointerDocument<'_>> = texts
        .iter()
        .map(|(row, document, first, text, offsets)| SourcePointerDocument {
            row: *row,
            document: *document,
            first_token: *first,
            text,
            token_offsets: offsets,
        })
        .collect();
    let context = SourcePointerContext::new(&f.plan, f.h_final.clone(), &sources, denoiser.pointer_head.none.val())
        .expect("source pointer context");
    let m = f.plan.slots_per_row();
    let boundary = |row: usize, document: usize, entity: usize| {
        let first = f.plan.document_range(row, document).0;
        let mention = documents[row][document].entities[entity].mentions[0];
        [
            PointerEndpoint { token: first + mention.start, byte_offset: 0 },
            PointerEndpoint { token: first + mention.end - 1, byte_offset: 1 },
        ]
    };
    let mut observed = vec![[None; POINTER_FIELDS]; f.plan.batch() * m];
    let mut loss_documents = Vec::new();
    for (row, slots) in f.plan.rows().iter().enumerate() {
        let mut start = 0;
        while start < slots.len() {
            let document = slots[start].document;
            let end = start + slots[start..].iter().take_while(|slot| slot.document == document).count();
            let mut alternatives = Vec::new();
            for (query, slot) in slots.iter().enumerate().take(end).skip(start) {
                let [subject_start, subject_end] = boundary(row, document, slot.subject);
                let [object_start, object_end] = boundary(row, document, slot.object);
                let fields = [subject_start, subject_end, object_start, object_end];
                observed[row * m + query] = fields.map(Some);
                alternatives.push(fields.map(|endpoint| vec![endpoint]));
            }
            loss_documents.push(QueryLossDocument {
                row,
                queries: start..end,
                pointer_weights: vec![[1.0; POINTER_FIELDS]; end - start],
                pointer_alternatives: alternatives,
                mentions: Vec::new(),
            });
            start = end;
        }
    }
    let device=context.values.device();
    let uniforms=(0..schedule.steps).map(|round|Tensor::full([f.plan.batch(),m,5],
        (round as f32+0.5)/schedule.steps as f32,&device)).collect::<Vec<_>>();
    let action_uniforms=(0..schedule.steps).map(|_|Tensor::zeros([f.plan.batch(),m,2],&device)).collect::<Vec<_>>();
    let relation_domains=dre_relations::joint_circuit::RelationDomains::all(&f.plan,small_denoiser_config().labels,0,&device);
    let inputs = QueryForwardInputs { plan: &f.plan, slots: &f.slots, pairs, cache, context: &context,
        relation_domains:&relation_domains,observed: &observed,proposal_uniforms:&uniforms,action_uniforms:&action_uniforms,state_schedule:None };
    let refinement = denoiser.joint_query_forward(inputs, schedule, training, 0).expect("joint refinement");
    (refinement, loss_documents, context)
}

/// Event alternatives are summed inside each query; documents normalize class weights once.
fn chain_joint_nll(refinement:&QueryRefinement,targets:&RelationTargets,plan:&SlotPlan,
    documents:&[QueryLossDocument],device:&Device)->Tensor<1> {
    let mut owners=Vec::new();let mut values=Vec::new();let mut group=Vec::new();
    let mut known=Vec::new();let mut weights=Vec::new();
    for document in documents {
        let mass=document.queries.clone().map(|query|targets.relation_weight(document.row*plan.slots_per_row()+query)).sum::<f32>();
        for query in document.queries.clone() {
            let owner=document.row*plan.slots_per_row()+query;let weight=targets.relation_weight(owner);
            if weight<=0.0 {continue;}
            let id=weights.len();weights.push(weight/mass);known.extend([true,false,false,false,false]);
            for &label in targets.labels(owner) {
                owners.push(owner as i64);values.extend([label as i64,0,0,0,0]);group.push(id as i64);
            }
        }
    }
    let groups=weights.len();
    let events=dre_relations::joint_circuit::JointGoldEvents::from_host_weighted(owners,values,group,known,groups,weights,device);
    refinement.rounds.iter().fold(Tensor::zeros([1],device),|sum,round|
        sum+round.circuit.joint_nll_from_call(&events,&round.supplied).0/refinement.rounds.len() as f64)
}

/// A joint training step preserves source features and banks, and provided boundaries stay observed.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn joint_training_step_preserves_features_and_observed_boundaries() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 14, &device);
    let targets = RelationTargets::new(&f.plan, &gold_for_small_batch(), LABELS, 0, 0.25).unwrap();
    let schedule = chain_config().schedule();
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let denoiser = chain_config().init(&device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let before = (
        host(&f.h_early),
        host(&f.h_final),
        host_any(&cache.final_bank.key),
        host(&cache.evidence_values),
    );
    let (refinement, loss_documents, context) =
        joint_chain(&denoiser, &f, &documents, &pairs, &cache, &schedule, &DenoiserTrainingConfig::new());
    assert_eq!(refinement.rounds.len(), DIAGNOSTIC_STEPS);
    let m = f.plan.slots_per_row();
    let observed = host(&refinement.initial_pointers.observed);
    for (row, slots) in f.plan.rows().iter().enumerate() {
        for query in 0..slots.len() {
            let flat = row * m + query;
            assert!(observed[flat * POINTER_FIELDS..(flat + 1) * POINTER_FIELDS].iter().all(|&v| v == 1.0));
        }
    }
    for (index, round) in refinement.rounds.iter().enumerate() {
        assert_eq!(host(&round.pointers.observed), observed, "round {index}: observed boundaries stay observed");
    }
    let mut rngs: Vec<StdRng> = (0..loss_documents.len()).map(|index| StdRng::seed_from_u64(21 + index as u64)).collect();
    let joint=chain_joint_nll(&refinement,&targets,&f.plan,&loss_documents,&device);
    let loss = denoiser.joint_query_batch_loss(refinement, &context, &targets, &loss_documents, &schedule, &mut rngs, 4096);
    let value: f32 = (joint + loss.evidence + loss.pointer + loss.mention).into_scalar();
    assert!(value.is_finite());
    assert_eq!(
        before,
        (host(&f.h_early), host(&f.h_final), host_any(&cache.final_bank.key), host(&cache.evidence_values))
    );
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn large_m() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    for n in [9usize, 15] {
        // Row 0: an n-entity document (30 tokens) and a 3-entity document (7 tokens); row 1: an n-entity document;
        // row 2: a one-entity document, so a row without any candidate next to the others.
        let many = |offset: usize| DocumentEntities {
            entities: (0..n)
                .map(|i| {
                    let mut spans = vec![(i * 2 % 29, i * 2 % 29 + 1)];
                    if i % 3 == 0 {
                        spans.push(((i * 7 + offset) % 28, (i * 7 + offset) % 28 + 2));
                    }
                    entity(&spans)
                })
                .collect(),
        };
        let few = DocumentEntities { entities: vec![entity(&[(0, 1)]), entity(&[(2, 4)]), entity(&[(5, 7)])] };
        let layout = DocumentLayout::packed(vec![vec![30, 7], vec![30], vec![25]], TOKENS);
        let documents = vec![vec![many(1), few], vec![many(4)], vec![DocumentEntities { entities: vec![entity(&[(3, 5)])] }]];
        let f = fixture(layout, &documents, 15 + n as u64, &device);

        let total = n * (n - 1);
        assert_eq!(f.plan.rows()[0].len(), total + 6);
        assert_eq!(f.plan.rows()[1].len(), total);
        assert!(f.plan.rows()[2].is_empty());
        assert_eq!(f.plan.slots_per_row(), total + 6);
        for (row, slots) in f.plan.rows().iter().enumerate() {
            let mut seen = std::collections::HashSet::new();
            for slot in slots {
                assert_ne!(slot.subject, slot.object);
                assert!(seen.insert((slot.document, slot.subject, slot.object)), "duplicate slot {slot:?}");
            }
            let expected: usize = documents[row].iter().map(|d| d.entities.len() * (d.entities.len() - 1)).sum();
            assert_eq!(seen.len(), expected, "row {row} misses pairs");
        }
        assert_eq!(f.plan.max_degree(), 4 * n - 7);
        println!("n = {n}: M = {}, max degree {}, edges {}", f.plan.slots_per_row(), f.plan.max_degree(), f.plan.edge_count());

        let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
        let config = small_denoiser_config().with_refinement_steps(2);
        let denoiser = config.init(&device);
        let pairs = encoder.forward(f.h_final.clone(), &f.slots);
        let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
        let m = f.plan.slots_per_row();

        if n == 9 {
            // Gathered neighbor attention equals the dense masked oracle.
            let mut rng = StdRng::seed_from_u64(99);
            let x = random_tensor([3, m, HIDDEN], &mut rng, &device);
            let adjacency = Tensor::<3, Bool>::from_data(TensorData::new(f.plan.dense_adjacency(), [3, m, m]), &device);
            let gathered = denoiser.graph.forward(x.clone(), &f.slots);
            let dense = denoiser.graph.forward_dense(x, adjacency);
            assert_close("graph CSR vs dense", &host(&gathered), &as_f64(&host(&dense)), 1.0);
        }

        let full = DenoiseSchedule { slot_chunk: m, ..config.schedule() };
        let reference = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &full, None);
        let finite = |values: Vec<f32>| values.into_iter().map(|v| if v.is_finite() { v } else { -1e30 }).collect::<Vec<_>>();
        for chunk in [1usize, 7, 64] {
            let schedule = DenoiseSchedule { slot_chunk: chunk, ..full };
            let chunked = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &schedule, None);
            let label = format!("n={n} chunk={chunk}");
            assert_close(&format!("{label} relation"), &host(&chunked.last.relation), &as_f64(&host(&reference.last.relation)), 1.0);
            assert_close(
                &format!("{label} evidence start"),
                &finite(host(&chunked.last.evidence_start)),
                &as_f64(&finite(host(&reference.last.evidence_start))),
                1.0,
            );
            assert_close(
                &format!("{label} evidence end"),
                &finite(host(&chunked.last.evidence_end)),
                &as_f64(&finite(host(&reference.last.evidence_end))),
                1.0,
            );
            assert_close(&format!("{label} Z_rel"), &host(&chunked.state.relation), &as_f64(&host(&reference.state.relation)), 1.0);
        }
        // The zero-candidate row gives exactly zero logits.
        for (name, values, width) in [
            ("relation", host(&reference.last.relation), LABELS),
            ("evidence start", host(&reference.last.evidence_start), TOKENS),
            ("evidence end", host(&reference.last.evidence_end), TOKENS),
        ] {
            assert!(values[2 * m * width..].iter().all(|&v| v == 0.0), "n={n}: zero-candidate row has nonzero {name}");
        }

        let predictions = decode(&f.plan, &reference.state, 0, 1.0);
        assert_eq!(predictions.len(), f.plan.slot_count());
        for prediction in &predictions {
            assert!(prediction.probability > 0.0 && prediction.probability <= 1.0);
            if let Some(span) = prediction.evidence {
                let (first, last) = f.plan.document_range(prediction.row, prediction.document);
                assert!(span.start < span.end && span.end <= last - first + 1);
            }
        }
    }
}

/// Tokens whose raw bytes overlap `[start, end)`; a byte piece with an empty raw span belongs to the character
/// starting at its offset (SentencePiece 0.2.1 byte-fallback convention, `docs/references/tokenizer.md`).
fn covering_tokens(tokens: &[TokenOffsets], start: usize, end: usize) -> TokenSpan {
    let overlaps = |token: &TokenOffsets| {
        let raw = token.raw;
        if raw.is_empty() { start <= raw.start() && raw.start() < end } else { raw.start() < end && raw.end() > start }
    };
    let first = tokens.iter().position(overlaps).expect("a token covers the span");
    let last = tokens.iter().rposition(overlaps).expect("a token covers the span");
    TokenSpan::new(first, last + 1)
}

/// Raw bytes of a document-relative token span; a span ending in a leading byte piece extends to its character.
fn token_bytes(tokens: &[TokenOffsets], span: TokenSpan) -> (usize, usize) {
    let start = tokens[span.start].raw.start();
    let mut end = tokens[span.start..span.end].iter().map(|token| token.raw.end()).max().expect("nonempty span");
    if tokens[span.end - 1].raw.is_empty()
        && let Some(owner) = tokens[span.end..].iter().find(|token| !token.raw.is_empty())
    {
        end = end.max(owner.raw.end());
    }
    (start, end)
}

/// Byte-piece mentions retain their packed positions; chunking preserves predictions.
/// Every possible document token span maps to source bytes on UTF-8 character boundaries.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn byte_fallback_offsets() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = &gpu_device();
    let config_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../dre-text/tests/fixtures/fixture_unigram_4099.json");
    let (tokenizer, _) = SentencePieceTokenizer::load(&config_path).expect("fixture tokenizer");
    let text = "🙂 Ꮳ 𓀀 ᏣᎳᎩ 🙃 𐌰𐌱 ꙮ";
    let surfaces = ["🙂", "Ꮳ", "𓀀", "ᏣᎳᎩ", "🙃", "𐌰𐌱", "ꙮ"];
    let encoding = tokenizer.encode(&normalize_nfc(&SourceText::new(text))).expect("tokenizes");
    let tokens = encoding.tokens();
    assert!(encoding.byte_piece_count() > 0, "the text exercises byte fallback");
    let spans: Vec<TokenSpan> = surfaces
        .iter()
        .map(|surface| {
            let start = text.find(surface).expect("surface in the text");
            let span = covering_tokens(tokens, start, start + surface.len());
            let (first, last) = token_bytes(tokens, span);
            assert!(first <= start && last >= start + surface.len(), "{surface}: tokens {span:?} miss its bytes");
            span
        })
        .collect();
    assert!(spans.iter().any(|span| span.end - span.start > 1), "a mention spans several byte pieces");

    const OFFSET: usize = 4;
    let length = tokens.len();
    let t = OFFSET + length + 3;
    let layout = DocumentLayout::packed(vec![vec![OFFSET, length]], t);
    let mentions = DocumentEntities { entities: spans.iter().map(|span| entity(&[(span.start, span.end)])).collect() };
    let documents = vec![vec![DocumentEntities::default(), mentions]];
    let f = fixture(layout, &documents, 41, device);
    let starts: Vec<i64> = spans.iter().map(|span| (OFFSET + span.start) as i64).collect();
    let ends: Vec<i64> = spans.iter().map(|span| (OFFSET + span.end - 1) as i64).collect();
    let expected: Vec<_> = starts.into_iter().zip(ends).flat_map(|(start, end)| [start, end]).collect();
    assert_eq!(host_int(&f.slots.mention_boundaries), expected, "mention positions");

    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(device);
    let config = small_denoiser_config().with_refinement_steps(2);
    let denoiser = config.init(device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let m = f.plan.slots_per_row();
    assert_eq!(m, surfaces.len() * (surfaces.len() - 1));
    let full = DenoiseSchedule { slot_chunk: m, ..config.schedule() };
    let reference = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &full, None);
    // `no_relation_label = LABELS` matches no label, so every slot decodes an evidence span.
    let evidence = |output: &DenoiseOutput| -> Vec<TokenSpan> {
        decode(&f.plan, &output.state, LABELS, 1.0).iter().map(|p| p.evidence.expect("evidence span")).collect()
    };
    let reference_spans = evidence(&reference);
    for chunk in [1usize, 7] {
        let chunked = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &DenoiseSchedule { slot_chunk: chunk, ..full }, None);
        let label = format!("byte fallback chunk={chunk}");
        assert_close(&format!("{label} relation"), &host(&chunked.last.relation), &as_f64(&host(&reference.last.relation)), 1.0);
        assert_close(&format!("{label} Z_start"), &host(&chunked.state.evidence_start), &as_f64(&host(&reference.state.evidence_start)), 1.0);
        assert_close(&format!("{label} Z_end"), &host(&chunked.state.evidence_end), &as_f64(&host(&reference.state.evidence_end)), 1.0);
        assert_eq!(evidence(&chunked), reference_spans, "{label}: decoded evidence offsets");
    }
    for start_token in 0..length {for end_token in start_token+1..=length {
        let span = TokenSpan::new(start_token, end_token);
        let (start, end) = token_bytes(tokens, span);
        assert!(start < end && text.is_char_boundary(start) && text.is_char_boundary(end), "evidence {span:?}: bytes {start}..{end}");
    }}
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn joint_chain_scores_every_refinement() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 94, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let denoiser = chain_config().init(&device);
    let schedule = chain_config().schedule();
    let targets = RelationTargets::new(&f.plan, &gold_for_small_batch(), LABELS, 0, 0.25).unwrap();
    let m = f.plan.slots_per_row();
    let log_softmax = |values: &[f32]| -> Vec<f64> {
        let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let total: f64 = values.iter().map(|&v| (f64::from(v) - max).exp()).sum();
        values.iter().map(|&v| f64::from(v) - max - total.ln()).collect()
    };
    for detach in [true, false] {
        // Burn consumes the tape on backward; each run needs fresh pair/cache projections.
        let pairs = encoder.forward(f.h_final.clone(), &f.slots);
        let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
        let training = DenoiserTrainingConfig::new().with_detach_between_steps(detach);
        let (refinement, loss_documents, context) =
            joint_chain(&denoiser, &f, &documents, &pairs, &cache, &schedule, &training);
        assert_eq!(refinement.rounds.len(), DIAGNOSTIC_STEPS, "one training round per refinement step");
        // Independent readout reference: union-event R|supplied endpoints plus retained evidence CE.
        let mut expected = 0.0f64;
        for round in &refinement.rounds {
            let output = &round.output;
            let relation = host(&round.circuit.relation_given_spans(&round.supplied));
            let start = host(&output.annotations.evidence_start);
            let end = host(&output.annotations.evidence_end);
            for document in &loss_documents {
                let flats: Vec<usize> = document.queries.clone().map(|query| document.row * m + query).collect();
                let mass: f64 = flats.iter().map(|&flat| f64::from(targets.relation_weight(flat))).sum();
                let evidence_mass =
                    flats.iter().map(|&flat| f64::from(targets.evidence_weight(flat))).sum::<f64>().max(1.0);
                for &flat in &flats {
                    let log_p=&relation[flat*LABELS..(flat+1)*LABELS];
                    let nll=-targets.labels(flat).iter().map(|&label|f64::from(log_p[label]).exp()).sum::<f64>().ln();
                    expected += nll * f64::from(targets.relation_weight(flat)) / mass / DIAGNOSTIC_STEPS as f64;
                    if let Some((gold_start, gold_end)) = targets.evidence(flat) {
                        let start_p = log_softmax(&start[flat * TOKENS..(flat + 1) * TOKENS]);
                        let end_p = log_softmax(&end[flat * TOKENS..(flat + 1) * TOKENS]);
                        expected -= (start_p[gold_start] + end_p[gold_end]) * f64::from(targets.evidence_weight(flat))
                            / evidence_mass
                            / DIAGNOSTIC_STEPS as f64;
                    }
                }
            }
        }
        let mut rngs: Vec<StdRng> =
            (0..loss_documents.len()).map(|index| StdRng::seed_from_u64(95 + index as u64)).collect();
        let joint=chain_joint_nll(&refinement,&targets,&f.plan,&loss_documents,&device);
        let loss =
            denoiser.joint_query_batch_loss(refinement, &context, &targets, &loss_documents, &schedule, &mut rngs, 4096);
        let total = joint + loss.evidence;
        let actual = f64::from(total.clone().into_scalar::<f32>());
        assert!((actual - expected).abs() < 1e-4 * expected.abs().max(1.0), "chain loss {actual} vs reference {expected}");
        let grads = total.backward();
        assert!(denoiser.relation_head.weight.val().grad(&grads).is_some());
        assert!(denoiser.step_embedding.weight.val().grad(&grads).is_some());
    }
    // A final-round-only loss distinguishes recurrent soft evidence gradients from each
    // call's direct supervision. Circuit commitments stay absorbing in both cases.
    for detach in [true, false] {
        let pairs = encoder.forward(f.h_final.clone(), &f.slots);
        let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
        let training = DenoiserTrainingConfig::new().with_detach_between_steps(detach);
        let (refinement, _, _) =
            joint_chain(&denoiser, &f, &documents, &pairs, &cache, &schedule, &training);
        let last = &refinement.rounds.last().unwrap().output.annotations;
        let loss = last.evidence_start.clone().mask_fill(f.slots.outside_document(0..m), 0.0).square().sum();
        let grads = loss.backward();
        let steps = host_any(&denoiser.step_embedding.weight.val().grad(&grads).expect("step embedding gradient"));
        assert!(steps[(DIAGNOSTIC_STEPS - 1) * HIDDEN..DIAGNOSTIC_STEPS * HIDDEN].iter().any(|g| g.abs() > 1e-8),
            "the last round must train its step embedding");
        if detach {
            assert!(steps[..HIDDEN].iter().all(|g| g.abs() < 1e-12), "detaching must cut the round-zero gradient");
        } else {
            assert!(steps[..HIDDEN].iter().any(|g| g.abs() > 1e-8), "the final loss must reach round zero through soft evidence");
        }
    }
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn multilabel_targets_keep_all_labels_and_evidence() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 96, &device);
    let first = GoldRelation {
        row: 0, document: 0, subject: 0, object: 1, label: 3, evidence: Some(TokenSpan::new(2, 4)),
    };
    let second = GoldRelation { label: 7, evidence: Some(TokenSpan::new(8, 10)), ..first.clone() };
    let targets = RelationTargets::new(&f.plan, &[first, second], LABELS, 0, 0.25).unwrap();
    let flat = f.plan.rows()[0].iter().position(|slot| slot.subject == 0 && slot.object == 1).unwrap();
    assert_eq!(targets.labels(flat), &[3, 7]);
    assert_eq!(targets.evidence_spans(flat), &[(2, 3), (8, 9)]);
    let tensors = targets.tensors(&device);
    let distribution = host(&tensors.relation_distribution);
    let target = &distribution[flat * LABELS..(flat + 1) * LABELS];
    assert_eq!(target[3], 0.5);
    assert_eq!(target[7], 0.5);
    assert_eq!(target.iter().sum::<f32>(), 1.0);
    let mut rng = StdRng::seed_from_u64(97);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..64 {
        let tensors = targets.sampled_tensors(&device, &mut rng);
        seen.insert((host_int(&tensors.evidence_start)[flat], host_int(&tensors.evidence_end)[flat]));
    }
    assert_eq!(seen, [(2, 3), (8, 9)].into_iter().collect());
    let logits = Tensor::<3>::zeros([2, f.plan.slots_per_row(), LABELS], &device);
    let loss = relation_loss(logits, &tensors, 1.0).into_scalar::<f32>();
    assert!((loss - (LABELS as f32).ln()).abs() < 1e-5);
}

/// The unquantized FP32 master weights and inputs are the f64 reference, including input/weight gradients.
/// Every distinct relation projection is exercised, not just a convenient stand-in linear layer.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn precision_projection_reference() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let mixed = precision() == dre_core::Precision::Bf16Mixed;
    let denoiser = small_denoiser_config().init(&device);
    let pair = PairEncoderConfig::new().with_hidden(HIDDEN).with_distance_features(8).with_precision(precision()).init(&device);
    let baseline = BaselineHeadConfig::new().with_hidden(HIDDEN).with_labels(LABELS)
        .with_heads(HEADS).with_head_dim(HEAD_DIM).with_precision(precision()).init(&device);
    let mut layers = vec![
        ("pair span score", &pair.span_score), ("pair mention projection", &pair.mention_projection),
        ("pair mention score", &pair.mention_score), ("pair projection", &pair.pair_projection),
        ("evidence source", &denoiser.evidence_source), ("evidence start key", &denoiser.evidence_start_key),
        ("evidence end key", &denoiser.evidence_end_key), ("relation field", &denoiser.relation_field),
        ("subject field", &denoiser.subject_field), ("object field", &denoiser.object_field),
        ("evidence start field", &denoiser.evidence_start_field), ("evidence end field", &denoiser.evidence_end_field),
        ("relation head", &denoiser.relation_head), ("evidence start query", &denoiser.evidence_start_query),
        ("evidence end query", &denoiser.evidence_end_query), ("graph query", &denoiser.graph.query),
        ("graph key", &denoiser.graph.key), ("graph value", &denoiser.graph.value),
        ("graph output", &denoiser.graph.output), ("graph update in", &denoiser.graph.update_in),
        ("graph update out", &denoiser.graph.update_out), ("baseline output", &baseline.output),
    ];
    let s1 = &denoiser.sparse_global_attention_1;
    let s2 = &denoiser.sparse_global_attention_2;
    layers.extend([
        ("S1 query", &s1.query), ("S1 key", &s1.key), ("S1 value", &s1.value), ("S1 output", &s1.output),
        ("S2 query", &s2.query), ("S2 key", &s2.key), ("S2 value", &s2.value), ("S2 output", &s2.output),
    ]);
    let mut rng = StdRng::seed_from_u64(98);
    for (name, layer) in layers {
        let (weight, input, output, _) = linear_host(layer);
        let x = random_tensor([7, input], &mut rng, &device).require_grad();
        let g = random_tensor([7, output], &mut rng, &device);
        let x_host = as_f64(&host_any(&x));
        let g_host = as_f64(&host_any(&g));
        let reference: Vec<f64> = x_host.chunks(input).flat_map(|row| apply(&linear_host(layer), row)).collect();
        let actual = dre_core::project(layer, x.clone(), mixed);
        assert_eq!(actual.dtype(), burn::tensor::DType::F32);
        assert_eq!(layer.weight.val().dtype(), burn::tensor::DType::F32);
        assert_close(&format!("{name} forward"), &host_any(&actual), &reference, 1.0);
        let grads = (actual * g).sum().backward();
        let dx: Vec<f64> = (0..7 * input).map(|flat| {
            let row = flat / input;
            let i = flat % input;
            (0..output).map(|o| g_host[row * output + o] * weight[i * output + o]).sum()
        }).collect();
        let dw: Vec<f64> = (0..input * output).map(|flat| {
            let i = flat / output;
            let o = flat % output;
            (0..7).map(|row| x_host[row * input + i] * g_host[row * output + o]).sum()
        }).collect();
        let actual_dx = x.grad(&grads).expect("input gradient");
        let actual_dw = layer.weight.val().grad(&grads).expect("FP32 master gradient");
        assert_eq!(actual_dx.dtype(), burn::tensor::DType::F32);
        assert_eq!(actual_dw.dtype(), burn::tensor::DType::F32);
        assert_close(&format!("{name} input gradient"), &host_any(&actual_dx), &dx, 0.0);
        assert_close(&format!("{name} weight gradient"), &host_any(&actual_dw), &dw, 0.0);
    }
}

fn rms64(norm: &burn::nn::RmsNorm, input: &[f64]) -> Vec<f64> {
    let gamma = as_f64(&host_any(&norm.gamma.val()));
    let rms = (input.iter().map(|v| v * v).sum::<f64>() / input.len() as f64 + norm.epsilon).sqrt();
    input.iter().zip(gamma).map(|(v, gamma)| v * gamma / rms).collect()
}

fn graph64(graph: &GraphMixer, input: &[f64], slots: &SlotTensors) -> Vec<f64> {
    let n = slots.batch * slots.slots_per_row;
    let offsets = host_int(&slots.graph_offsets);
    let neighbors = host_int(&slots.graph_edges);
    let hidden = graph.norm.gamma.dims()[0];
    let normed: Vec<_> = input.chunks(hidden).map(|row| rms64(&graph.norm, row)).collect();
    let project_rows = |layer: &burn::nn::Linear| {
        let layer = linear_host(layer);
        normed.iter().map(|row| apply(&layer, row)).collect::<Vec<_>>()
    };
    let q = project_rows(&graph.query);
    let k = project_rows(&graph.key);
    let v = project_rows(&graph.value);
    let output = linear_host(&graph.output);
    let update_in = linear_host(&graph.update_in);
    let update_out = linear_host(&graph.update_out);
    let mut result = Vec::with_capacity(input.len());
    for flat in 0..n {
        let allowed: Vec<_> = neighbors[offsets[flat] as usize..offsets[flat + 1] as usize].iter()
            .map(|&j| j as usize).collect();
        let mut message = vec![0.0; HEADS * HEAD_DIM];
        for head in 0..HEADS {
            let channels = head * HEAD_DIM..(head + 1) * HEAD_DIM;
            let scores: Vec<_> = allowed.iter().map(|&j| {
                channels.clone().map(|d| q[flat][d] * k[j][d]).sum::<f64>() / (HEAD_DIM as f64).sqrt()
            }).collect();
            let weights = softmax64(&scores);
            for d in channels {
                message[d] = allowed.iter().zip(&weights).map(|(&j, w)| w * v[j][d]).sum();
            }
        }
        let residual: Vec<_> = input[flat * hidden..(flat + 1) * hidden].iter()
            .zip(apply(&output, &message)).map(|(x, y)| x + y).collect();
        let hidden = apply(&update_in, &rms64(&graph.update_norm, &residual));
        let hidden: Vec<_> = hidden.iter().map(|x| x / (1.0 + (-x).exp())).collect();
        result.extend(residual.iter().zip(apply(&update_out, &hidden)).map(|(x, y)| x + y));
    }
    result
}

/// Complete query -> S1 -> graph -> S2 -> relation/evidence heads against unquantized f64 arithmetic.
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn denoiser_precision_reference() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    denoiser_precision_case(gpu_device());
}

#[cfg(feature="cpu-oracle")]
#[test]
fn denoiser_precision_reference_cpu() {
    denoiser_precision_case(Device::ndarray());
}

fn denoiser_precision_case(device:Device) {
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 99, &device);
    let denoiser = small_denoiser_config().init(&device);
    let pairs = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device).forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    // A partially refined inference state (three updates from the prior) exercises masks and visibilities.
    let schedule = small_denoiser_config().schedule();
    let mut state = SoftState::initial(&f.plan, &f.slots, LABELS, None, &device);
    for _ in 0..3 {
        let output = denoiser.step(&pairs, &cache, &f.slots, &state, schedule.slot_chunk);
        state = state.update(&output, &schedule);
    }
    let actual = denoiser.step(&pairs, &cache, &f.slots, &state, 64);
    let (b, m) = (f.plan.batch(), f.plan.slots_per_row());
    let slot_valid = as_f64(&host_any(&f.slots.slot_valid));
    let h = as_f64(&host(&f.h_final));
    let valid = as_f64(&host_any(&f.layout.valid));
    let h: Vec<_> = h.chunks(HIDDEN).zip(&valid).flat_map(|(row, valid)| row.iter().map(move |x| x * valid)).collect();
    let project_tokens = |layer: &burn::nn::Linear| {
        let layer = linear_host(layer);
        h.chunks(HIDDEN).map(|row| apply(&layer, row)).collect::<Vec<_>>()
    };
    let values = project_tokens(&denoiser.evidence_source);
    let start_keys = project_tokens(&denoiser.evidence_start_key);
    let end_keys = project_tokens(&denoiser.evidence_end_key);
    let pair = as_f64(&host(&pairs.pairs));
    let entities = as_f64(&host_any(&pairs.entities));
    let pair_entities = host_int(&f.slots.pair_entities);
    let subject: Vec<_> = pair_entities.chunks_exact(2).map(|pair| pair[0]).collect();
    let object: Vec<_> = pair_entities.chunks_exact(2).map(|pair| pair[1]).collect();
    let relation = as_f64(&host(&state.relation));
    let start = as_f64(&host(&state.evidence_start));
    let end = as_f64(&host(&state.evidence_end));
    let rho = as_f64(&host(&state.visibility));
    let step = host_int(&state.step);
    let labels = as_f64(&host_any(&denoiser.relation_labels.val()));
    let embedding = as_f64(&host_any(&denoiser.step_embedding.weight.val()));
    let relation_mask = as_f64(&host_any(&denoiser.relation_mask.val()));
    let start_mask = as_f64(&host_any(&denoiser.evidence_start_mask.val()));
    let end_mask = as_f64(&host_any(&denoiser.evidence_end_mask.val()));
    let fields = [&denoiser.relation_field, &denoiser.subject_field, &denoiser.object_field,
        &denoiser.evidence_start_field, &denoiser.evidence_end_field].map(linear_host);
    let mut queries = Vec::with_capacity(b * m * HIDDEN);
    for flat in 0..b * m {
        if slot_valid[flat]==0.0 {
            queries.extend([0.0;HIDDEN]);
            continue;
        }
        let row = flat / m;
        let rel: Vec<_> = (0..HIDDEN).map(|d| {
            let expected: f64 = (0..LABELS).map(|r| relation[flat * LABELS + r] * labels[r * HIDDEN + d]).sum();
            (1.0 - rho[flat * FIELDS + RELATION]) * relation_mask[d] + rho[flat * FIELDS + RELATION] * expected
        }).collect();
        let boundary = |distribution: &[f64], mask: &[f64]| -> Vec<f64> {
            (0..HIDDEN).map(|d| {
                let expected: f64 = (0..TOKENS).map(|t| distribution[flat * TOKENS + t] * values[row * TOKENS + t][d]).sum();
                (1.0 - rho[flat * FIELDS + EVIDENCE]) * mask[d] + rho[flat * FIELDS + EVIDENCE] * expected
            }).collect()
        };
        let subject = &entities[subject[flat] as usize * HIDDEN..(subject[flat] as usize + 1) * HIDDEN];
        let object = &entities[object[flat] as usize * HIDDEN..(object[flat] as usize + 1) * HIDDEN];
        let contributions = [
            apply(&fields[0], &rel), apply(&fields[1], subject), apply(&fields[2], object),
            apply(&fields[3], &boundary(&start, &start_mask)), apply(&fields[4], &boundary(&end, &end_mask)),
        ];
        let query: Vec<_> = (0..HIDDEN).map(|d| pair[flat * HIDDEN + d]
            + embedding[step[flat] as usize * HIDDEN + d] + contributions.iter().map(|x| x[d]).sum::<f64>()).collect();
        queries.extend(rms64(&denoiser.query_norm, &query));
    }
    let actual_queries=host(&denoiser.queries(&pairs,&cache,&f.slots,&state));
    for (flat,row) in actual_queries.chunks(HIDDEN).enumerate() {
        if slot_valid[flat]==0.0 {assert!(row.iter().all(|&value|value==0.0),"padded query {flat} must be exactly zero");}
    }
    assert_close("denoiser queries", &actual_queries, &queries, 1.0);
    let outside = f.slots.outside_document(0..m);
    let outside: Vec<bool> = outside.to_data().iter::<bool>().collect();
    let s1 = &denoiser.sparse_global_attention_1;
    let s2 = &denoiser.sparse_global_attention_2;
    let input = |x| ReferenceInputs { x, valid: &valid, outside: &outside, batch: b, slots: m, tokens: TOKENS };
    let early = LayerReference::new(&s1.norm, [&s1.query, &s1.key, &s1.value, &s1.output], HEADS, HEAD_DIM)
        .forward(&input(&queries), &as_f64(&host(&f.h_early)));
    let graph = graph64(&denoiser.graph, &early, &f.slots);
    let final_ = LayerReference::new(&s2.norm, [&s2.query, &s2.key, &s2.value, &s2.output], HEADS, HEAD_DIM)
        .forward(&input(&graph), &as_f64(&host(&f.h_final)));
    let relation_head = linear_host(&denoiser.relation_head);
    let start_query = linear_host(&denoiser.evidence_start_query);
    let end_query = linear_host(&denoiser.evidence_end_query);
    let mut rel = Vec::new();
    let mut start_logits = Vec::new();
    let mut end_logits = Vec::new();
    for flat in 0..b * m {
        let normed = rms64(&denoiser.head_norm, &final_[flat * HIDDEN..(flat + 1) * HIDDEN]);
        rel.extend(apply(&relation_head, &normed).iter().map(|x| x * slot_valid[flat]));
        for (linear, keys, output) in [(&start_query, &start_keys, &mut start_logits), (&end_query, &end_keys, &mut end_logits)] {
            let q = apply(linear, &normed);
            for t in 0..TOKENS {
                output.push(if outside[flat * TOKENS + t] {
                    f64::NEG_INFINITY
                } else {
                    q.iter().zip(&keys[flat / m * TOKENS + t]).map(|(q, k)| q * k).sum::<f64>()
                        / (HIDDEN as f64).sqrt() * slot_valid[flat]
                });
            }
        }
    }
    assert_close("full denoiser relation", &host(&actual.relation), &rel, 1.0);
    assert_close("full denoiser evidence start", &host(&actual.evidence_start), &start_logits, 1.0);
    assert_close("full denoiser evidence end", &host(&actual.evidence_end), &end_logits, 1.0);
    let updated = state.update(&actual, &small_denoiser_config().schedule());
    for tensor in [&updated.relation, &updated.evidence_start, &updated.evidence_end, &updated.visibility] {
        assert_eq!(tensor.dtype(), burn::tensor::DType::F32);
    }
}
