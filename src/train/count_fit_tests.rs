//! H091 tier 1 (CPU): the fit recovers a planted count law, the split is by document and refuses
//! the validation cohort, and fitted layers round-trip into a bundle copy that training resumes from.
use super::*;
use burn::store::burn_pack::Reader;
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

/// The planted residual: a smooth function of the missing count alone.
fn planted(missing: usize) -> f64 { 3.0 * (1.0 - (missing as f64).ln_1p()) }

fn log_normalized(logits: &[f64]) -> Vec<f64> {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = logits.iter().map(|value| (value - top).exp()).sum::<f64>().ln() + top;
    logits.iter().map(|value| value - total).collect()
}

/// States whose targets are drawn from the H070 prior plus the planted residual (max 12 slots).
fn planted_states(count: usize, hidden: usize, seed: u64) -> Vec<(CountState, Vec<f64>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let masses = dre_relations::slot_born::h070_total_count_log_masses("redocred", "en", 3000, 12).unwrap();
    (0..count).map(|_| {
        let n_hat = rng.random_range(0..8usize);
        let support = (masses.len() - n_hat).min(12 - n_hat + 1);
        let prior = masses[n_hat..n_hat + support].to_vec();
        let law = log_normalized(&prior.iter().enumerate().map(|(m, mass)| mass + planted(m)).collect::<Vec<_>>());
        let (mut draw, mut target) = (rng.random::<f64>(), support - 1);
        for (m, log_q) in law.iter().enumerate() { draw -= log_q.exp(); if draw <= 0.0 { target = m; break; } }
        (CountState { example: 0, key: 0, own: true, call: 0, level: 0.5, slots: n_hat, n_hat, empty_mass: 0.0, max_slots: 12,
            pooled: (0..2 * hidden).map(|_| rng.random::<f32>() - 0.5).collect(), prior_log_masses: prior, gold: n_hat + target,
            covered: n_hat, revealed_covered: 0, target: Some(target), beyond_capacity: false }, law)
    }).collect()
}

#[test]
fn count_fit_recovers_a_planted_count_law_cpu() {
    let (_, config) = fixture_config();
    let device = Device::cpu().autodiff();
    device.seed(11);
    let model = config.init(&device).unwrap();
    let hidden = config.denoiser.hidden;
    let fitted = planted_states(1500, hidden, 1);
    let stopping = planted_states(300, hidden, 2);
    let held = planted_states(500, hidden, 3);
    fn refs(states: &[(CountState, Vec<f64>)]) -> Vec<&CountState> { states.iter().map(|(state, _)| state).collect() }
    let (model, passes) = fit(model, &refs(&fitted), &refs(&stopping), 5, &device, |_| Ok(())).unwrap();
    let held_states = refs(&held);
    let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
    let planted_nll = mean(held.iter().map(|(state, law)| -law[state.target.unwrap()]).collect());
    let zero_nll = mean(held.iter().map(|(state, _)| -prior_law(state)[state.target.unwrap()]).collect());
    let fitted_nll = mean_nll(&model, &held_states, &device);
    eprintln!("{}", json!({"kind": "planted_law", "passes": passes.len() - 1, "planted_nll": planted_nll, "zero_residual_nll": zero_nll, "fitted_nll": fitted_nll}));
    assert!(fitted_nll - planted_nll < 0.05, "fitted {fitted_nll} against planted {planted_nll}");
    assert!(fitted_nll < zero_nll, "fitted {fitted_nll} against the zero residual {zero_nll}");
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
    shift(&mut model.denoiser.count_first, 0.01);
    shift(&mut model.denoiser.count_second, 0.02);
    shift(&mut model.denoiser.count_output, 0.3);
    let target = root.0.join("copy");
    write_weights_copy(&source, &target, &model).unwrap();
    assert!(write_weights_copy(&source, &target, &model).is_err(), "a copy needs a fresh directory");
    let copy = load_bundle(&target, &device).unwrap();
    assert!(copy.validated_resume.is_some(), "the copy carries the training state");
    let hidden = copy.config.denoiser.hidden;
    let mut rng = StdRng::seed_from_u64(4);
    let states = (0..6).map(|n_hat| CountState { example: 0, key: 0, own: true, call: 0, level: 0.5, slots: n_hat, n_hat, empty_mass: 0.0,
        max_slots: 12, pooled: (0..2 * hidden).map(|_| rng.random::<f32>()).collect(), prior_log_masses: (0..7).map(|m| -(m as f64)).collect(),
        gold: n_hat, covered: n_hat, revealed_covered: 0, target: Some(0), beyond_capacity: false }).collect::<Vec<_>>();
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
        assert_eq!(same, !name.starts_with("denoiser.count_"), "{name}: only the count layers change");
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
