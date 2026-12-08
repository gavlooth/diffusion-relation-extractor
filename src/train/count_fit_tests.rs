//! H095 tier 1 (CPU): the fit recovers a planted count law that depends on a state scalar and
//! ignores a planted noise scalar, the zero output layer gives the prior exactly, the split is by
//! document and refuses the validation cohort, and the fitted network round-trips into a bundle copy
//! that training resumes from.
use super::*;
use burn::store::burn_pack::Reader;
use dre_relations::triplet_head::COUNT_POOL_HEADS;
use rand::Rng;
use crate::train::checkpoint_bundle::{WEIGHTS_FILE, load_bundle, write_weights_copy};
use crate::train::production_checkpoint::OPTIMIZER_FILE as OPTIMIZER_FILE_NAME_FOR_TESTS;
use crate::train::checkpoint_conversion::tests::{fixture_config, native_bundle};

struct Root(std::path::PathBuf);
impl Root {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("dre-count-fit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Root { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// The informative and the noise scalar of the planted law (`count_scalars` positions: the answer's
/// expected correct facts, and the duplicates).
const INFORMATIVE: usize = 1;
const NOISE: usize = 6;

/// The planted residual: a smooth function of the missing count whose size the informative scalar sets.
fn planted(missing: usize, informative: f32) -> f64 { 2.0 * f64::from(informative) * (1.0 - (missing as f64).ln_1p()) }

fn log_normalized(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = logits.iter().map(|value| (value - top).exp()).sum::<f64>().ln() + top;
    logits.iter().map(|value| value - total).collect()
}

/// States whose targets are drawn from the H070 prior's posterior at level 1/2 (the baseline) plus the
/// planted residual (max 12 slots). Every scalar is drawn at random; only `INFORMATIVE` enters the law.
fn planted_states(count: usize, hidden: usize, seed: u64) -> Vec<(CountState, Vec<f64>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let baseline = dre_relations::slot_born::CountPrior::h070("redocred", "en", 3000).unwrap();
    (0..count).map(|_| {
        let n_hat = rng.random_range(0..8usize);
        let prior = baseline.missing_log_weights(n_hat as f64, 0.5, 12 - n_hat).unwrap();
        let support = prior.len();
        let scalars = (0..COUNT_SCALARS).map(|_| rng.random::<f32>() * 2.0).collect::<Vec<_>>();
        let law = log_normalized(&prior.iter().enumerate().map(|(m, mass)| mass + planted(m, scalars[INFORMATIVE])).collect::<Vec<_>>());
        let (mut draw, mut target) = (rng.random::<f64>(), support - 1);
        for (m, log_q) in law.iter().enumerate() { draw -= log_q.exp(); if draw <= 0.0 { target = m; break; } }
        (CountState { example: 0, key: 0, own: true, call: 0, level: 0.5, slots: n_hat, n_hat, empty_mass: 0.0, max_slots: 12,
            pooled: (0..2 * COUNT_POOL_HEADS * hidden).map(|_| rng.random::<f32>() - 0.5).collect(), prior_log_masses: prior, gold: n_hat + target,
            covered: n_hat, revealed_covered: 0, target: Some(target), beyond_capacity: false,
            measures: StateMeasures::default(), change: StateMeasures::default(), scalars }, law)
    }).collect()
}

/// Mean |Δ log q(target)| over `states` when scalar `index` is redrawn.
fn sensitivity(model: &RelationExtractor, states: &[&CountState], index: usize, device: &Device) -> f64 {
    let mut rng = StdRng::seed_from_u64(99);
    let moved = states.iter().map(|state| { let mut state = (*state).clone(); state.scalars[index] = rng.random::<f32>() * 2.0; state }).collect::<Vec<_>>();
    let (before, after) = (state_laws(model, states, device), state_laws(model, &moved.iter().collect::<Vec<_>>(), device));
    before.iter().zip(&after).zip(states).map(|((a, b), state)| { let t = state.target.unwrap(); (a[t] - b[t]).abs() }).sum::<f64>() / states.len() as f64
}

/// The fit, from 1,500 fit and 300 stopping states with random pooled encodings (pure noise, the
/// memorisation the pooled projections and their dropout must resist), on 500 held-out states:
/// held-out NLL clearly below the prior (by more than 3 paired standard errors), and near the planted
/// law: its excess over the planted law under a tenth of the prior's excess (the fit's estimation
/// error from 1,500 states) plus 2 paired standard errors (the held-out sampling noise of 500 states).
/// The noise scalar moves the law by under a quarter of what the informative scalar does, and its
/// gated first-layer weights are smaller than the informative scalar's.
#[test]
fn count_fit_recovers_a_planted_law_of_a_state_scalar_and_ignores_a_noise_scalar_cpu() {
    let (_, config) = fixture_config();
    let device = Device::cpu().autodiff();
    device.seed(11);
    let model = config.init(&device).unwrap();
    let hidden = config.denoiser.hidden;
    let fitted = planted_states(1500, hidden, 1);
    let stopping = planted_states(300, hidden, 2);
    let held = planted_states(500, hidden, 3);
    fn refs(states: &[(CountState, Vec<f64>)]) -> Vec<&CountState> { states.iter().map(|(state, _)| state).collect() }
    let mut lines = Vec::new();
    let (model, passes) = fit(model, &refs(&fitted), &refs(&stopping), 5, &device, |line| { lines.push(line); Ok(()) }).unwrap();
    let held_states = refs(&held);
    let laws = state_laws(&model, &held_states, &device);
    let per_state = held.iter().zip(&laws).map(|((state, law), fitted)| { let t = state.target.unwrap(); (-fitted[t], -law[t], -prior_law(state)[t]) }).collect::<Vec<_>>();
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let standard_error = |values: &[f64]| { let m = mean(values); (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64 / values.len() as f64).sqrt() };
    let over_planted = per_state.iter().map(|(f, p, _)| f - p).collect::<Vec<_>>();
    let under_prior = per_state.iter().map(|(f, _, z)| z - f).collect::<Vec<_>>();
    let prior_excess = mean(&per_state.iter().map(|(_, p, z)| z - p).collect::<Vec<_>>());
    let (informative, noise) = (sensitivity(&model, &held_states, INFORMATIVE, &device), sensitivity(&model, &held_states, NOISE, &device));
    let chosen = lines.last().unwrap().clone();
    let groups = &chosen["input_groups"];
    let gated_row = |k: usize| groups["scalar_rows"][k].as_f64().unwrap() * groups["scalar_groups"][COUNT_SCALAR_GROUPS[k]]["gate"].as_f64().unwrap();
    eprintln!("{}", json!({"kind": "planted_law", "passes": passes.len() - 1, "fitted_nll": mean(&per_state.iter().map(|s| s.0).collect::<Vec<_>>()),
        "planted_nll": mean(&per_state.iter().map(|s| s.1).collect::<Vec<_>>()), "zero_residual_nll": mean(&per_state.iter().map(|s| s.2).collect::<Vec<_>>()),
        "over_planted": mean(&over_planted), "over_planted_se": standard_error(&over_planted), "under_prior": mean(&under_prior), "under_prior_se": standard_error(&under_prior),
        "informative_sensitivity": informative, "noise_sensitivity": noise, "informative_gated_weight": gated_row(INFORMATIVE), "noise_gated_weight": gated_row(NOISE),
        "input_groups": groups}));
    assert_eq!(chosen["kind"], "fit_chosen");
    assert_eq!(groups["scalar_groups"].as_array().unwrap().len(), COUNT_GROUPS, "gates and norms reported per group");
    assert!(mean(&under_prior) > 3.0 * standard_error(&under_prior), "held-out gain over the prior {} (se {})", mean(&under_prior), standard_error(&under_prior));
    assert!(mean(&over_planted) < 0.1 * prior_excess + 2.0 * standard_error(&over_planted),
        "excess over the planted law {} against 0.1 x {prior_excess} + 2 x {}", mean(&over_planted), standard_error(&over_planted));
    assert!(noise < 0.25 * informative, "the law moves with the noise scalar by {noise} against {informative} for the informative one");
    assert!(gated_row(NOISE) < gated_row(INFORMATIVE), "gated weights: noise {} against informative {}", gated_row(NOISE), gated_row(INFORMATIVE));
}

/// Before any fit the output layer is zero, so the law is the prior exactly, whatever the inputs.
#[test]
fn count_network_at_zero_output_is_the_prior_cpu() {
    let (_, config) = fixture_config();
    let device = Device::cpu();
    device.seed(12);
    let mut model = config.init(&device).unwrap();
    model.denoiser.count_output.weight = model.denoiser.count_output.weight.clone().map(|weight| weight.zeros_like());
    let states = planted_states(40, config.denoiser.hidden, 4);
    let refs = states.iter().map(|(state, _)| state).collect::<Vec<_>>();
    for (law, state) in state_laws(&model, &refs, &device).iter().zip(&refs) {
        for (a, b) in law.iter().zip(prior_law(state)) { assert!((a - b).abs() < 1e-5, "{a} against the prior's {b}"); }
    }
}

#[test]
fn count_fit_reset_preserves_attention_pooler_parameters_cpu() {
    let (_, config) = fixture_config();
    let device = Device::ndarray();
    let mut model = config.init(&device).unwrap();
    let denoiser = &mut model.denoiser;
    let prepare = |layer: &mut burn::nn::Linear, value: f32| {
        layer.weight = layer.weight.clone().map(|weight| weight * 0.0 + value);
        layer.bias = layer.bias.take().map(|bias| bias.map(|bias| bias * 0.0 - value));
    };
    prepare(&mut denoiser.count_doc_pool, 0.25);
    prepare(&mut denoiser.count_slot_pool, 0.5);
    prepare(&mut denoiser.count_output, 1.0);
    let snapshot = |layer: &burn::nn::Linear| {
        let weight = layer.weight.val().into_data().try_to_vec_as::<f32>().unwrap();
        let bias = layer.bias.as_ref().map(|param| {
            (param.id, param.val().into_data().try_to_vec_as::<f32>().unwrap())
        });
        (layer.weight.id, weight, bias)
    };
    let document = snapshot(&denoiser.count_doc_pool);
    let slots = snapshot(&denoiser.count_slot_pool);
    let output_id = denoiser.count_output.weight.id;

    reset_fit_network(denoiser, &device);

    assert_eq!(snapshot(&denoiser.count_doc_pool), document);
    assert_eq!(snapshot(&denoiser.count_slot_pool), slots);
    assert_eq!(denoiser.count_output.weight.id, output_id);
    let (_, weights, bias) = snapshot(&denoiser.count_output);
    assert!(weights.iter().all(|value| value.abs() < 1.0), "replaces the planted unit weights");
    assert!(weights.iter().any(|&value| value != 0.0), "allows gradients into the count projections");
    assert!(bias.unwrap().1.iter().all(|&value| value == 0.0));
}

fn inventory() -> Value {
    let row = |index: usize, split: &str| json!({"record_sha256": format!("{index:064x}"), "text_sha256": format!("{:064x}", index + 1000),
        "source": "redocred", "language": "en", "id": format!("doc-{index}"), "split": split, "facts": []});
    json!({"version": 1, "inputs": {}, "records": (0..40).map(|index| row(index, if index % 4 == 0 { "scoring" } else { "training" })).collect::<Vec<_>>()})
}

#[test]
fn count_fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu() {
    let rows = training_rows(&inventory()).unwrap();
    assert_eq!(rows.len(), 30, "scoring rows are never fit-side documents");
    let selection = select(&rows, "h091", [10, 5, 12], &BTreeSet::new()).unwrap();
    assert_eq!(selection, select(&rows, "h091", [10, 5, 12], &BTreeSet::new()).unwrap(), "the pinned order reproduces");
    let parts = [&selection.fit, &selection.stopping, &selection.reporting];
    assert_eq!(parts.map(Vec::len), [10, 5, 12]);
    let all = parts.iter().flat_map(|part| part.iter()).collect::<BTreeSet<_>>();
    assert_eq!(all.len(), 27, "no document in two parts");
    let scoring = (0..40).step_by(4).map(|index| format!("{index:064x}")).collect::<BTreeSet<_>>();
    assert!(all.iter().all(|hash| !scoring.contains(*hash)));
    assert_ne!(selection.fit, select(&rows, "other", [10, 5, 12], &BTreeSet::new()).unwrap().fit, "the order depends on the seed");
    let refused = [format!("{:064x}", 5)].into_iter().collect::<BTreeSet<_>>();
    assert!(select(&rows, "h091", [10, 5, 12], &refused).is_err(), "a cohort document in the training split is refused");
    assert!(select(&rows, "h091", [20, 5, 12], &BTreeSet::new()).is_err(), "more documents than the split holds");
}

#[test]
fn count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu() {
    let root = Root::new("round-trip");
    let source = native_bundle(&root.0.join("source"), 2);
    let device = Device::cpu().autodiff();
    let mut model = load_bundle(&source, &device).unwrap().model;
    // A fitted state of the three layers: new values, the same parameters.
    let shift = |layer: &mut burn::nn::Linear, by: f64| {
        layer.weight = layer.weight.clone().map(|value| value + by);
        if let Some(bias) = layer.bias.take() { layer.bias = Some(bias.map(|value| value - by)); }
    };
    shift(&mut model.denoiser.count_document, 0.03);
    shift(&mut model.denoiser.count_slot, 0.04);
    shift(&mut model.denoiser.count_first, 0.01);
    shift(&mut model.denoiser.count_second, 0.02);
    shift(&mut model.denoiser.count_output, 0.3);
    model.denoiser.count_gates = model.denoiser.count_gates.clone().map(|gates| gates + 0.4);
    let target = root.0.join("copy");
    write_weights_copy(&source, &target, &model).unwrap();
    assert!(write_weights_copy(&source, &target, &model).is_err(), "a copy needs a fresh directory");
    let copy = load_bundle(&target, &device).unwrap();
    assert!(copy.validated_resume.is_some(), "the copy carries the training state");
    let hidden = copy.config.denoiser.hidden;
    let mut rng = StdRng::seed_from_u64(4);
    let states = (0..6).map(|n_hat| CountState { example: 0, key: 0, own: true, call: 0, level: 0.5, slots: n_hat, n_hat, empty_mass: 0.0,
        max_slots: 12, pooled: (0..2 * COUNT_POOL_HEADS * hidden).map(|_| rng.random::<f32>()).collect(), prior_log_masses: (0..7).map(|m| -(m as f64)).collect(),
        gold: n_hat, covered: n_hat, revealed_covered: 0, target: Some(0), beyond_capacity: false,
        measures: StateMeasures::default(), change: StateMeasures::default(),
        scalars: (0..COUNT_SCALARS).map(|_| rng.random::<f32>()).collect() }).collect::<Vec<_>>();
    let refs = states.iter().collect::<Vec<_>>();
    let (fitted, copied) = (state_laws(&model, &refs, &device), state_laws(&copy.model, &refs, &device));
    assert_eq!(fitted, copied, "the copy computes the fitted law");
    let source_model = load_bundle(&source, &device).unwrap().model;
    assert_ne!(state_laws(&source_model, &refs, &device), copied, "the fitted layers differ from the source's");
    let table = |path: &std::path::Path| Reader::from_file_exact(path).unwrap().into_tensors().unwrap().into_iter()
        .map(|tensor| (tensor.name.clone(), tensor)).collect::<BTreeMap<_, _>>();
    let (old, new) = (table(&source.join(WEIGHTS_FILE)), table(&target.join(WEIGHTS_FILE)));
    assert_eq!(old.keys().collect::<Vec<_>>(), new.keys().collect::<Vec<_>>());
    for (name, tensor) in &old {
        let same = tensor.to_bytes().unwrap()[..] == new[name].to_bytes().unwrap()[..];
        assert_eq!(tensor.param_id, new[name].param_id, "{name}");
        let fitted = ["count_document.", "count_slot.", "count_first.", "count_second.", "count_output."]
            .into_iter().any(|layer| name.strip_prefix("denoiser.").is_some_and(|name| name.starts_with(layer)))
            || name == "denoiser.count_gates";
        assert_eq!(same, !fitted, "{name}: only the fitted layers change");
    }
    for file in [OPTIMIZER_FILE_NAME_FOR_TESTS, "resume.json", "optimizer_inventory.json"] {
        assert_eq!(std::fs::read(source.join(file)).unwrap(), std::fs::read(target.join(file)).unwrap(), "{file} is copied unchanged");
    }
    // One training update from the copy, as the trainer resumes: its optimizer state loads and steps.
    let mut optimizer = crate::train::production_loop::production_optimizer(&copy.config.train.optimizer)
        .load(target.join(OPTIMIZER_FILE_NAME_FOR_TESTS)).unwrap();
    let resumed = copy.model;
    let gradients = burn::optim::GradientsParams::from_grads(resumed.denoiser.step_bias.val().square().sum().backward(), &resumed);
    let stepped = optimizer.step(0.001, resumed, gradients);
    assert!(stepped.denoiser.step_bias.val().into_data().iter::<f32>().all(f32::is_finite));
}

fn state(call: usize, own: bool) -> CountState {
    CountState { example: 0, key: 0, own, call, level: 0.5, slots: 4, n_hat: 3, empty_mass: 1.0, max_slots: 12, pooled: Vec::new(),
        prior_log_masses: vec![-1.0, -2.0], gold: 4, covered: 4, revealed_covered: 2, target: Some(0), beyond_capacity: false,
        measures: StateMeasures { answer_slots: 3.0, answer_expected: 2.4, resolved: 2.0, unresolved: 2.0, slots: 4.0, empty_mass: 1.0, ..StateMeasures::default() },
        change: StateMeasures::default(), scalars: vec![0.0; COUNT_SCALARS] }
}

/// (e) and (g): microbatches follow the call caps (max_calls = cap + 1, never above the draw's), and
/// each microbatch's states reach the sink before the next microbatch is read.
#[test]
fn count_fit_reads_microbatch_by_microbatch_within_call_caps_cpu() {
    let draw = ReadDraw { step: 0, rng_seed: 0, own: true, max_slots: 12, max_calls: 6, documents_per_batch: 2 };
    let caps = [Some(1), Some(3), Some(1), None, Some(9), Some(1)];
    let plan = read_plan(&caps, draw);
    assert_eq!(plan, vec![(vec![3, 4], 6), (vec![1], 4), (vec![0, 2], 2), (vec![5], 2)]);
    let events = std::cell::RefCell::new(Vec::new());
    let total = read_states(caps.len(), &caps, draw,
        |documents, max_calls| { events.borrow_mut().push(format!("read {documents:?} {max_calls}"));
            Ok(documents.iter().map(|&index| CountState { example: index, ..state(0, true) }).collect()) },
        |states, progress| { events.borrow_mut().push(format!("sink {} {}", states.len(), progress["documents_done"])); Ok(()) }).unwrap();
    assert_eq!(total, 6);
    assert_eq!(events.into_inner(), ["read [3, 4] 6", "sink 2 2", "read [1] 4", "sink 1 3", "read [0, 2] 2", "sink 2 5",
        "read [5] 2", "sink 1 6"].map(str::to_string).to_vec());
}

/// (f): part prefixes are prefixes of the pinned parts and never cross parts; the earlier read's
/// rollout lengths are each document's last own call.
#[test]
fn count_fit_part_prefixes_and_rollout_calls_cpu() {
    let entry = |hash: &str| json!({"hash": hash});
    let split = json!({"fit": [entry("f0"), entry("f1"), entry("f2")], "stopping": [entry("s0"), entry("s1")], "reporting": [entry("r0")]});
    let pairs = |first| part_hashes(&split, "fit,stopping", first).unwrap().into_iter().map(|(part, hash)| format!("{part}:{hash}")).collect::<Vec<_>>();
    assert_eq!(pairs(None), ["fit:f0", "fit:f1", "fit:f2", "stopping:s0", "stopping:s1"]);
    assert_eq!(pairs(Some("fit=2,stopping=1")), ["fit:f0", "fit:f1", "stopping:s0"]);
    assert!(part_hashes(&split, "fit", Some("fit=4")).is_err(), "a prefix longer than its part");
    let line = |hash: &str, branch: &str, call: u64| json!({"kind": "count_state", "record_sha256": hash, "branch": branch, "call": call});
    let calls = rollout_calls(&[line("a", "own", 0), line("a", "own", 3), line("a", "own", 1), line("b", "forward", 5), line("c", "own", 2)]);
    assert_eq!(calls.into_iter().collect::<Vec<_>>(), vec![("a".to_string(), 3), ("c".to_string(), 2)]);
}

/// (h): a copy's law on kept states, recomputed from their written inputs (`count_fit law`), is the
/// law computed when they were read.
#[test]
fn count_fit_law_from_written_inputs_equals_the_read_law_cpu() {
    let (_, config) = fixture_config();
    let device = Device::cpu();
    device.seed(13);
    let mut model = config.init(&device).unwrap();
    // A nonzero output layer, so the law reads every input (the pooled states and the scalars).
    model.denoiser.count_output.weight = model.denoiser.count_output.weight.clone().map(|weight| weight.random_like(burn::tensor::Distribution::Normal(0.0, 0.5)));
    let hidden = config.denoiser.hidden;
    let mut rng = StdRng::seed_from_u64(8);
    let states = (0..5).map(|n_hat| CountState { n_hat, slots: n_hat + 2, pooled: (0..2 * COUNT_POOL_HEADS * hidden).map(|_| rng.random::<f32>() - 0.5).collect(),
        prior_log_masses: (0..9).map(|m| -0.3 * m as f64 - 0.1 * n_hat as f64).collect(), target: Some(n_hat % 3),
        scalars: (0..COUNT_SCALARS).map(|_| rng.random::<f32>() * 3.0).collect(), ..state(n_hat, false) }).collect::<Vec<_>>();
    let refs = states.iter().collect::<Vec<_>>();
    let read = state_laws(&model, &refs, &device);
    assert_ne!(read.iter().map(|law| law.to_vec()).collect::<Vec<_>>(), refs.iter().map(|state| prior_law(state)).collect::<Vec<_>>(), "the law is not the prior");
    let lines = states.iter().map(|state| {
        let mut line = json!({"kind": "count_state", "part": "reporting", "branch": "forward", "key": state.key, "call": state.call, "level": state.level,
            "slots": state.slots, "n_hat": state.n_hat, "empty_mass": state.empty_mass, "max_slots": state.max_slots, "gold": state.gold,
            "covered": state.covered, "revealed_covered": state.revealed_covered, "target": state.target, "beyond_capacity": state.beyond_capacity,
            "measures": measures_json(&state.measures), "change": measures_json(&state.change), "scalars": state.scalars});
        line["pooled"] = json!(state.pooled); line["prior_log_masses"] = json!(state.prior_log_masses);
        serde_json::from_str::<Value>(&line.to_string()).unwrap()
    }).collect::<Vec<_>>();
    let back = lines.iter().map(|line| state_of(line).unwrap()).collect::<Vec<_>>();
    assert_eq!(state_laws(&model, &back.iter().collect::<Vec<_>>(), &device), read);
}

/// The state measures and scalars (H095) survive the state line: written and read back unchanged.
#[test]
fn count_fit_state_measures_round_trip_in_state_lines_cpu() {
    let measures = StateMeasures { answer_slots: 5.0, answer_expected: 3.75, opened: 2.0, opened_expected: 0.5, duplicates: 1.0,
        resolved: 3.0, unresolved: 4.0, slots: 7.0, empty_mass: 2.25 };
    let change = StateMeasures { answer_slots: 1.0, answer_expected: -0.25, opened: -3.0, ..StateMeasures::default() };
    let scalars = (0..COUNT_SCALARS).map(|k| k as f32 * 0.37 - 1.1).collect::<Vec<_>>();
    let line = json!({"kind": "count_state", "key": 1, "branch": "own", "call": 2, "slots": 7, "n_hat": 5, "max_slots": 12, "gold": 6,
        "covered": 5, "revealed_covered": 3, "target": 1, "pooled": [0.5], "prior_log_masses": [-1.0],
        "measures": measures_json(&measures), "change": measures_json(&change), "scalars": scalars});
    let back = state_of(&serde_json::from_str::<Value>(&line.to_string()).unwrap()).unwrap();
    assert_eq!((back.measures, back.change, back.scalars), (measures, change, scalars));
}
