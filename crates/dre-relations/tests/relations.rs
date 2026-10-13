//! GPU acceptance tests of the relation modules (PLAN §7: `mention_pool`, `denoiser_contract`,
//! `global_read_addressability`, `diffusion_state`, `corruption`, `large_m`, `self_conditioning`).
//! Comparisons follow PLAN §8.1. Small non-default sizes (`T = 37`, `R = 17`, `h = 24`) besides spec defaults.

use std::panic::{AssertUnwindSafe, catch_unwind};

use burn::module::Param;
use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::plan::distance_bucket;
use dre_relations::read::{exact_read, read_weights};
use dre_relations::state::{EVIDENCE, FIELDS, OBJECT, RELATION, SUBJECT};
use dre_relations::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const TOKENS: usize = 37;
const HIDDEN: usize = 24;
const HEADS: usize = 4;
const HEAD_DIM: usize = 6;
const LABELS: usize = 17;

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
    let rms = (reference.iter().map(|r| r * r).sum::<f64>() / reference.len().max(1) as f64).sqrt();
    let rtol = 1e-4;
    let atol = 1e-5 * rms.max(scale);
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

fn linear_host(linear: &burn::nn::Linear) -> (Vec<f64>, usize, usize, Vec<f64>) {
    let [d_in, d_out] = linear.weight.val().dims();
    let weight = as_f64(&host_any(&linear.weight.val()));
    let bias = linear.bias.as_ref().map_or(vec![0.0; d_out], |b| as_f64(&host_any(&b.val())));
    (weight, d_in, d_out, bias)
}

fn apply(linear: &(Vec<f64>, usize, usize, Vec<f64>), x: &[f64]) -> Vec<f64> {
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
fn mention_pool() {
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 11, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).with_distance_features(8).init(&device);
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

#[test]
fn denoiser_contract() {
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 12, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let config = small_denoiser_config();
    let denoiser = config.init(&device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let (b, m) = (2, f.plan.slots_per_row());

    for bank in [&cache.banks.early_key, &cache.banks.early_value, &cache.banks.final_key, &cache.banks.final_value] {
        assert_eq!(bank.dims(), [b, HEADS, TOKENS, HEAD_DIM]);
    }
    let state = SoftState::initial(&f.plan, &f.slots, LABELS, None, &device);
    let q = denoiser.queries(&pairs, &cache, &f.slots, &state);
    assert_eq!(denoiser.read_early.query_heads(q.clone()).dims(), [b, HEADS, m, HEAD_DIM]);
    assert_eq!(denoiser.read_final.query_heads(q).dims(), [b, HEADS, m, HEAD_DIM]);
    assert_ne!(
        host_any(&denoiser.read_early.query.weight.val()),
        host_any(&denoiser.read_final.query.weight.val()),
        "the two reads must have separate parameters"
    );

    let banks_before: Vec<Vec<f32>> =
        [&cache.banks.early_key, &cache.banks.early_value, &cache.banks.final_key, &cache.banks.final_value]
            .iter()
            .map(|bank| host_any(*bank))
            .collect();
    let schedule = config.schedule();
    let output = denoiser.run(&f.plan, &pairs, &cache, &f.slots, &schedule, None);
    let banks_after: Vec<Vec<f32>> =
        [&cache.banks.early_key, &cache.banks.early_value, &cache.banks.final_key, &cache.banks.final_value]
            .iter()
            .map(|bank| host_any(*bank))
            .collect();
    assert_eq!(banks_before, banks_after, "banks must stay identical across refinement steps");
    assert_eq!(output.steps, 4);
    assert_eq!(output.last.relation.dims(), [b, m, LABELS]);
    assert_eq!(output.last.evidence_start.dims(), [b, m, TOKENS]);
    assert_eq!(output.last.evidence_end.dims(), [b, m, TOKENS]);
    assert_eq!(output.state.relation.dims(), [b, m, LABELS]);

    // Each read contributes: removing its output projection changes the relation logits.
    let reference = host(&denoiser.step(&pairs, &cache, &f.slots, &state, 64).relation);
    for read in ["early", "final"] {
        let mut changed = denoiser.clone();
        let target = if read == "early" { &mut changed.read_early } else { &mut changed.read_final };
        let zeros = Tensor::zeros(target.output.weight.val().dims(), &device);
        target.output.weight = Param::from_tensor(zeros);
        let logits = host(&changed.step(&pairs, &cache, &f.slots, &state, 64).relation);
        let difference = logits.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(difference > 1e-4, "read {read} has no effect");
    }

    // Spec default sizes: banks [B, 8, T, 64], relation logits [B, M, 64]; no vocabulary axis anywhere.
    let default_config = AnnotationDenoiserConfig::new();
    assert_eq!(
        (default_config.hidden, default_config.heads, default_config.head_dim, default_config.labels),
        (512, 8, 64, 64)
    );
    assert_eq!((default_config.refinement_steps, default_config.max_refinement_steps, default_config.eta), (4, 8, 0.5));
    let full = default_config.init(&device);
    let full_encoder = PairEncoderConfig::new().init(&device);
    let mut rng = StdRng::seed_from_u64(3);
    let h = random_tensor([2, TOKENS, 512], &mut rng, &device);
    let full_pairs = full_encoder.forward(h.clone(), &f.slots);
    let full_cache = full.prepare(h.clone(), h, &f.layout);
    assert_eq!(full_cache.banks.early_key.dims(), [2, 8, TOKENS, 64]);
    let full_output = full.run(&f.plan, &full_pairs, &full_cache, &f.slots, &default_config.schedule(), None);
    assert_eq!(full_output.last.relation.dims(), [2, m, 64]);
    assert_eq!(full_output.last.evidence_start.dims(), [2, m, TOKENS]);
    for logits in [&full_output.last.relation, &full_output.last.evidence_start, &full_output.last.evidence_end] {
        assert!(!logits.dims().contains(&131072), "vocabulary-sized output");
    }
}

#[test]
fn global_read_addressability() {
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

fn simplex_check(name: &str, values: &[f32], width: usize) {
    for (index, row) in values.chunks(width).enumerate() {
        assert!(row.iter().all(|&v| v >= 0.0), "{name}: negative entry in row {index}");
        let total: f32 = row.iter().sum();
        assert!((total - 1.0).abs() < 1e-5, "{name}: row {index} sums to {total}");
    }
}

#[test]
fn diffusion_state() {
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

#[test]
fn corruption() {
    let device = gpu_device();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 14, &device);
    let targets = RelationTargets::new(&f.plan, &gold_for_small_batch(), LABELS, 0, 0.25).unwrap();
    assert_eq!(targets.candidate_recall(), 1.0);
    let schedule = small_denoiser_config().schedule();
    let m = f.plan.slots_per_row();
    let initial = SoftState::initial(&f.plan, &f.slots, LABELS, None, &device);

    // No noise, no flips: Z_s = w prior + (1 - w) onehot(gold), w = (1 - eta)^s, rho = s / K.
    let exact = CorruptionConfig::new().with_label_flip_probability(0.0).with_max_noise(0.0);
    let mut rng = StdRng::seed_from_u64(21);
    let state = corrupt(&f.plan, &f.slots, &targets, LABELS, None, &schedule, schedule.steps - 1, &exact, &mut rng, &device);
    let relation = host(&state.relation);
    let start = host(&state.evidence_start);
    let rho = host(&state.visibility);
    let steps = host_int(&state.step);
    let initial_relation = host(&initial.relation);
    let initial_start = host(&initial.evidence_start);
    let initial_rho = host(&initial.visibility);
    let mut expected = Vec::new();
    for row in 0..2 {
        for k in 0..m {
            let flat = row * m + k;
            let Some(slot) = f.plan.slot(row, k) else {
                assert_eq!(&relation[flat * LABELS..(flat + 1) * LABELS], &initial_relation[flat * LABELS..(flat + 1) * LABELS]);
                assert_eq!(&rho[flat * FIELDS..(flat + 1) * FIELDS], &initial_rho[flat * FIELDS..(flat + 1) * FIELDS]);
                assert_eq!(steps[flat], 0);
                expected.extend(initial_relation[flat * LABELS..(flat + 1) * LABELS].iter().map(|&v| f64::from(v)));
                continue;
            };
            let s = steps[flat] as usize;
            assert!(s < schedule.steps);
            let keep = 0.5f64.powi(s as i32);
            let gold = targets.label(flat);
            expected.extend((0..LABELS).map(|v| keep / LABELS as f64 + (1.0 - keep) * f64::from(u8::from(v == gold))));
            let visible = s as f32 / schedule.steps as f32;
            assert_eq!(&rho[flat * FIELDS..(flat + 1) * FIELDS], &[1.0, visible, 1.0, visible]);
            let (first, last) = f.plan.document_range(row, slot.document);
            let z = &start[flat * TOKENS..(flat + 1) * TOKENS];
            assert!((0..TOKENS).filter(|p| *p < first || *p > last).all(|p| z[p] == 0.0));
            match targets.evidence(flat) {
                Some((gold_start, _)) => {
                    let width = (last - first + 1) as f64;
                    assert!((f64::from(z[gold_start]) - (keep / width + 1.0 - keep)).abs() < 1e-6);
                }
                None => assert_eq!(z, &initial_start[flat * TOKENS..(flat + 1) * TOKENS]),
            }
        }
    }
    assert_close("corrupted relation state", &relation, &expected, 1.0);
    assert_eq!(host_int(&state.subject), host_int(&initial.subject), "corruption changed an observed pointer");
    assert_eq!(host_int(&state.object), host_int(&initial.object), "corruption changed an observed pointer");

    // Default noise: still on the simplex; flips happen; the step index never exceeds the requested limit.
    let mut rng = StdRng::seed_from_u64(22);
    let mut flipped = 0;
    for _ in 0..20 {
        let noisy = corrupt(&f.plan, &f.slots, &targets, LABELS, None, &schedule, 1, &CorruptionConfig::new(), &mut rng, &device);
        simplex_check("noisy Z_rel", &host(&noisy.relation), LABELS);
        simplex_check("noisy Z_start", &host(&noisy.evidence_start), TOKENS);
        assert!(host_int(&noisy.step).into_iter().all(|s| s <= 1));
        let z = host(&noisy.relation);
        let steps = host_int(&noisy.step);
        flipped += (0..2 * m)
            .filter(|&flat| f.plan.slot(flat / m, flat % m).is_some() && steps[flat] > 0)
            .filter(|&flat| {
                let row = &z[flat * LABELS..(flat + 1) * LABELS];
                let top = (0..LABELS).fold(0, |best, v| if row[v] > row[best] { v } else { best });
                top != targets.label(flat)
            })
            .count();
    }
    assert!(flipped > 0, "corruption never produced a wrong intermediate label");

    // A training step leaves the document features and the banks untouched.
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let denoiser = small_denoiser_config().init(&device);
    let pairs = encoder.forward(f.h_final.clone(), &f.slots);
    let cache = denoiser.prepare(f.h_early.clone(), f.h_final.clone(), &f.layout);
    let before = (host(&f.h_final), host_any(&cache.banks.final_key), host(&cache.evidence_values));
    let inputs = TrainingInputs {
        plan: &f.plan,
        slots: &f.slots,
        pairs: &pairs,
        cache: &cache,
        targets: &targets,
        relation_prior: None,
    };
    let loss = denoiser.training_loss(inputs, &schedule, &DenoiserTrainingConfig::new(CorruptionConfig::new()), false, &mut rng);
    let value: f32 = loss.total.into_scalar();
    assert!(value.is_finite());
    assert_eq!(before, (host(&f.h_final), host_any(&cache.banks.final_key), host(&cache.evidence_values)));
}

#[test]
fn large_m() {
    let device = gpu_device();
    for n in [9usize, 15] {
        // Row 0: an n-entity document (30 tokens) and a 3-entity document (7 tokens); row 1: an n-entity document.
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
        let layout = DocumentLayout::packed(vec![vec![30, 7], vec![30]], TOKENS);
        let documents = vec![vec![many(1), few], vec![many(4)]];
        let f = fixture(layout, &documents, 15 + n as u64, &device);

        let total = n * (n - 1);
        assert_eq!(f.plan.rows()[0].len(), total + 6);
        assert_eq!(f.plan.rows()[1].len(), total);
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
            let x = random_tensor([2, m, HIDDEN], &mut rng, &device);
            let adjacency = Tensor::<3, Bool>::from_data(TensorData::new(f.plan.dense_adjacency(), [2, m, m]), &device);
            let gathered = denoiser.graph.forward(x.clone(), f.slots.neighbors.clone(), f.slots.neighbor_missing.clone());
            let dense = denoiser.graph.forward_dense(x, adjacency);
            assert_close("graph gather vs dense", &host(&gathered), &as_f64(&host(&dense)), 1.0);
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

#[test]
fn self_conditioning() {
    let device = gpu_device().autodiff();
    let (layout, documents) = small_batch();
    let f = fixture(layout, &documents, 16, &device);
    let h_final = f.h_final.clone().require_grad();
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let config = small_denoiser_config();
    let denoiser = config.init(&device);
    let schedule = config.schedule();
    let training = DenoiserTrainingConfig::new(CorruptionConfig::new()).with_self_condition_temperature(1.5);
    let targets = RelationTargets::new(&f.plan, &gold_for_small_batch(), LABELS, 0, 0.25).unwrap();
    let target_tensors = targets.tensors(&device);

    let gradients = |self_conditioned_manual: Option<bool>| {
        let pairs = encoder.forward(h_final.clone(), &f.slots);
        let cache = denoiser.prepare(f.h_early.clone(), h_final.clone(), &f.layout);
        let mut rng = StdRng::seed_from_u64(77);
        let loss = match self_conditioned_manual {
            None => {
                let inputs = TrainingInputs {
                    plan: &f.plan,
                    slots: &f.slots,
                    pairs: &pairs,
                    cache: &cache,
                    targets: &targets,
                    relation_prior: None,
                };
                let loss = denoiser.training_loss(inputs, &schedule, &training, true, &mut rng);
                assert!(loss.self_conditioned);
                loss.total
            }
            Some(cut) => {
                let corrupted = corrupt(
                    &f.plan,
                    &f.slots,
                    &targets,
                    LABELS,
                    None,
                    &schedule,
                    schedule.steps - 2,
                    &training.corruption,
                    &mut rng,
                    &device,
                );
                let first = denoiser.step(&pairs, &cache, &f.slots, &corrupted, schedule.slot_chunk);
                let softened = DenoiseSchedule { temperature: 1.5, ..schedule };
                let mut state = corrupted.update(&first, &softened);
                if cut {
                    // Round trip through host data: the first pass becomes a constant.
                    let constant = |x: &Tensor<3>| Tensor::<3>::from_data(x.to_data(), &device);
                    state.relation = constant(&state.relation);
                    state.evidence_start = constant(&state.evidence_start);
                    state.evidence_end = constant(&state.evidence_end);
                    state.visibility = constant(&state.visibility);
                }
                let output = denoiser.step(&pairs, &cache, &f.slots, &state, schedule.slot_chunk);
                relation_loss(output.relation, &target_tensors, schedule.temperature)
                    + evidence_loss(output.evidence_start, output.evidence_end, &target_tensors)
            }
        };
        let grads = loss.backward();
        let input = h_final.grad(&grads).expect("H_final gradient");
        let head = denoiser.relation_head.weight.val().grad(&grads).expect("head gradient");
        (host_any(&input), host_any(&head))
    };

    let (trained_input, trained_head) = gradients(None);
    let (constant_input, constant_head) = gradients(Some(true));
    let (through_input, _) = gradients(Some(false));
    assert!(trained_input.iter().any(|&g| g != 0.0));
    assert_close("H_final gradient vs constant first pass", &trained_input, &as_f64(&constant_input), 0.0);
    assert_close("head gradient vs constant first pass", &trained_head, &as_f64(&constant_head), 0.0);
    let leak = through_input.iter().zip(&constant_input).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(leak > 1e-5, "control: a first pass with gradient must change H_final's gradient ({leak})");

    // Fraction: 0 by default and before convergence, then a linear ramp to the final fraction.
    let mut default_schedule = SelfConditioningSchedule::new(SelfConditioningConfig::new());
    (0..1000).for_each(|_| default_schedule.record_loss(1.0));
    assert_eq!(default_schedule.fraction(), 0.0);
    let mut ramp = SelfConditioningSchedule::new(
        SelfConditioningConfig::new().with_final_fraction(0.5).with_ramp_steps(4).with_window(3).with_min_relative_improvement(0.05),
    );
    for loss in [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0] {
        ramp.record_loss(loss);
        assert_eq!(ramp.fraction(), 0.0, "self-conditioning before convergence");
    }
    for _ in 0..5 {
        ramp.record_loss(4.0);
    }
    let converged = ramp.converged_at().expect("flat loss converges");
    assert_eq!(converged, 12);
    let mut fractions = Vec::new();
    for _ in 0..5 {
        ramp.record_loss(4.0);
        fractions.push(ramp.fraction());
    }
    assert_eq!(fractions, [0.125, 0.25, 0.375, 0.5, 0.5]);
}
