//! H165 (CPU): the keep fit starts from a network that keeps nothing, fits each pass on the states
//! it drew, redraws the fit part under new keys while the stopping part keeps its keys, saves
//! every pass that improves and returns the pass with the lowest redrawn stopping loss.
use super::*;
use dre_relations::triplet_head::KEEP_SCALARS;
use rand::{Rng, SeedableRng, rngs::StdRng};
use crate::train::checkpoint_conversion::tests::fixture_config;

/// Examples whose relation field is right exactly when the first call input (the next noise
/// level's place) is positive; no other field has a label.
fn planted(rows: usize, hidden: usize, seed: u64, device: &Device) -> KeepExamples {
    let mut rng = StdRng::seed_from_u64(seed);
    let width = hidden + KEEP_SCALARS;
    let (mut inputs, mut labels, mut known) = (Vec::with_capacity(rows * width), Vec::new(), Vec::new());
    for _ in 0..rows {
        let row = (0..width).map(|_| rng.random::<f32>() - 0.5).collect::<Vec<_>>();
        labels.extend([if row[hidden] > 0.0 { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0]);
        known.extend([1.0, 0.0, 0.0, 0.0, 0.0]);
        inputs.extend(row);
    }
    KeepExamples::from_rows(Tensor::from_data(TensorData::new(inputs, [rows, width]), device), labels, known)
}

#[test]
fn keep_fit_redraws_every_pass_saves_and_returns_the_best_stopping_pass_cpu() {
    let (_, config) = fixture_config();
    let device = Device::cpu().autodiff();
    let plain = Device::cpu();
    device.seed(13);
    let model = config.init(&device).unwrap();
    let hidden = config.denoiser.hidden;
    let step = 100;
    let draws = std::cell::RefCell::new(Vec::new());
    let saved = std::cell::RefCell::new(Vec::new());
    let mut lines = Vec::new();
    let (network, passes) = fit(model.clone(), &[vec![0], vec![1], vec![3], vec![4]], &[vec![2]], step, 64, 5,
        |_, documents, at| {
            draws.borrow_mut().push((documents[0], at));
            Ok(planted(256, hidden, (at + documents[0]) as u64, &plain))
        },
        |network| { saved.borrow_mut().push(network.clone()); Ok(json!(saved.borrow().len())) },
        |line| { lines.push(line); Ok(()) }).unwrap();
    let stopping = |pass: &Value| pass["stopping"]["loss"].as_f64().unwrap();
    // The fresh output layer is zero: every logit is zero and the loss is ln 2 (summed in f32).
    assert!((stopping(&passes[0]) - std::f64::consts::LN_2).abs() < 1e-5, "{}", passes[0]);
    let chosen = lines.last().unwrap();
    assert_eq!(chosen["kind"], "fit_chosen");
    let best = passes[1..].iter().map(stopping).fold(f64::INFINITY, f64::min);
    assert_eq!(chosen["stopping_loss"].as_f64().unwrap(), best, "the best pass is returned");
    assert!(best < stopping(&passes[0]), "the fit improves on the starting network: stopping loss {best}");
    assert!(passes[1]["kept_states"]["steps"].as_u64().unwrap() > 16, "a pass takes steps over several epochs: {}", passes[1]);
    eprintln!("{}", json!({"kind": "keep_fit_planted", "passes": passes.len() - 1, "best": best}));
    // Every improving pass was saved, and the last saved network is the returned one: it gives
    // the chosen loss on the stopping part's own keys.
    let saved = saved.into_inner();
    assert_eq!(saved.len(), passes[1..].iter().filter(|pass| pass["best"] == true).count());
    let read = planted(256, hidden, (step + 2) as u64, &plain);
    for kept in [saved.last().unwrap(), &network] {
        let mut fitted = model.valid();
        fitted.denoiser.keep_network = kept.valid();
        let loss = scalar(read.loss(&fitted.denoiser).unwrap()) / read.labelled() as f64;
        assert!((loss - best).abs() < 1e-5, "{loss} against {best}");
    }
    // Fit pass p draws at step + KEY_SET_STRIDE p; the stopping part always draws at step.
    let draws = draws.into_inner();
    let later = step + KEY_SET_STRIDE;
    assert_eq!(&draws[..6], &[(2, step), (0, later), (1, later), (3, later), (4, later), (2, step)]);
    assert!(draws.iter().filter(|(document, _)| *document == 2).all(|&(_, at)| at == step));
    assert_eq!(draws[6], (0, step + 2 * KEY_SET_STRIDE), "a new pass redraws the fit documents");
}
