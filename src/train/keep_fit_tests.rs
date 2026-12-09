//! Checks of keep fit pass selection and the opt-in GPU timing.
use super::*;
use dre_relations::chain_circuit::CHAIN_FIELDS;

#[test]
fn keep_fit_keeps_the_starting_network_when_passes_are_worse_or_tied_cpu() {
    let start_loss = std::f64::consts::LN_2;
    let mut best = BestStoppingPass { loss: start_loss, pass: 0 };
    for pass in 1..=PATIENCE {
        assert!(best.has_patience_left(pass - 1));
        let loss = if pass == 1 { start_loss + f64::EPSILON } else { start_loss };
        assert!(!best.record(pass, loss), "pass {pass} must not be saved");
    }
    assert!(!best.has_patience_left(PATIENCE));
    assert_eq!((best.pass, best.loss), (0, start_loss));
}

#[test]
fn keep_fit_pass_patience_restarts_only_at_a_new_lowest_loss_cpu() {
    let start_loss = std::f64::consts::LN_2;
    let mut best = BestStoppingPass { loss: start_loss, pass: 0 };
    for pass in 1..PATIENCE {
        assert!(!best.record(pass, start_loss));
    }
    assert!(best.has_patience_left(PATIENCE - 1));
    let improved = start_loss - f64::EPSILON;
    assert!(best.record(PATIENCE, improved), "the later pass must be saved");
    for pass in PATIENCE + 1..=PATIENCE + PATIENCE {
        assert!(best.has_patience_left(pass - 1));
        assert!(!best.record(pass, improved));
    }
    assert!(!best.has_patience_left(PATIENCE + PATIENCE));
    assert_eq!((best.pass, best.loss), (PATIENCE, improved));
}

/// The CUDA backing peak since the last call, restarted (`None` without CUDA).
fn restart_cuda_peak() -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        let peak = burn::cubecl::cuda::cuda_memory_usage().peak_committed_bytes as u64;
        burn::cubecl::cuda::reset_cuda_memory_peaks();
        Some(peak)
    }
    #[cfg(not(feature = "cuda"))]
    None
}

/// Keep timing on random tensors of production size. Per case of
/// `documents` rows of `slots` slots over `tokens` source tokens, every slot offered and its spans
/// `span_tokens` long at most: the keep call of an extraction step (gathering and mean-pooling the two
/// spans' token states, the digest layers, the GRU cell, the decision layers, and the read of logits and
/// states to the host, plus the set check on every ranked prefix), and the loss with gradient
/// through trajectories of `calls` calls (one trajectory
/// per row, every slot read at every call). One warm-up, then the median of five runs between device
/// synchronizations and the CUDA backing peak of those runs. One line per measurement. H170 adds the
/// scalars' widening by kind (two layers per kind) beside one widening of all scalars (two layers),
/// on the same rows.
#[test]
#[ignore = "CUDA timing; run with DRE_TEST_GPU=1"]
fn keep_memory_cost_gpu() {
    use burn::tensor::Distribution;
    use burn::nn::LinearConfig;
    use rand::Rng;
    use dre_relations::triplet_head::{KEEP_KINDS, KEEP_SCALARS, KEEP_SCALAR_WIDTH, KEEP_WIDTH, KeepNetwork, TripletDenoiserConfig, keep_input_width, pool_spans};
    let plain = dre_core::gpu_device();
    let attached = plain.clone().autodiff();
    let hidden = TripletDenoiserConfig::new().hidden;
    let width = keep_input_width(hidden);
    let measure = |device: &Device, run: &mut dyn FnMut()| {
        device.sync().unwrap(); run(); device.sync().unwrap();
        restart_cuda_peak();
        let mut seconds = (0..5).map(|_| {
            let timer = std::time::Instant::now(); run(); device.sync().unwrap(); timer.elapsed().as_secs_f64()
        }).collect::<Vec<_>>();
        seconds.sort_by(f64::total_cmp);
        (seconds[2], restart_cuda_peak())
    };
    let tokens = 4096;
    // (case, rows, slots per row, longest span in tokens, calls of the gradient case; 0 for none)
    for (case, documents, slots, span_tokens, calls) in [
        ("training-11x256", 11, 256, 6, 21), ("training-11x256", 11, 256, 6, 43),
        ("training-11x256-spans-28", 11, 256, 28, 0),
        ("extraction-188x256", 188, 256, 6, 0)] {
        let total = documents * slots;
        let mut rng = StdRng::seed_from_u64(5);
        let mut spans = |_: usize| (0..total).map(|slot| {
            let length = rng.random_range(1..=span_tokens);
            let first = rng.random_range(0..tokens - length);
            Some((slot / slots, first, first + length))
        }).collect::<Vec<_>>();
        let (subject, object) = (spans(0), spans(1));
        let h_final = Tensor::<3>::random([documents, tokens, hidden], Distribution::Normal(0.0, 1.0), &plain);
        let inputs = Tensor::<2>::random([total, width], Distribution::Normal(0.0, 1.0), &plain);
        let previous = Tensor::<2>::random([total, KEEP_WIDTH], Distribution::Normal(0.0, 1.0), &plain);
        let groups = (0..total).map(|slot| slot / slots).collect::<Vec<_>>();
        let mut network = KeepNetwork::new(hidden, false, &plain);
        // All field logits are positive so every offered field adds a prefix to score.
        network.decision_output.bias = network.decision_output.bias.take().map(|bias| bias.map(|value| value.ones_like()));
        let offered = vec![(1 << CHAIN_FIELDS) - 1; total];
        let (pool_seconds, pool_peak) = measure(&plain, &mut || {
            let (s, o) = (pool_spans(h_final.clone(), &subject), pool_spans(h_final.clone(), &object));
            let _ = Tensor::cat(vec![s, o], 1).into_data();
        });
        let scalars = Tensor::<2>::random([total, KEEP_SCALARS], Distribution::Normal(0.0, 1.0), &plain);
        let layers = |inputs: usize| (LinearConfig::new(inputs, KEEP_SCALAR_WIDTH).init(&plain), LinearConfig::new(KEEP_SCALAR_WIDTH, KEEP_SCALAR_WIDTH).init(&plain));
        let by_kind = KEEP_KINDS.iter().map(|&(_, width)| layers(width)).collect::<Vec<_>>();
        let all = layers(KEEP_SCALARS);
        let widen = |(first, second): &(burn::nn::Linear, burn::nn::Linear), read: Tensor<2>|
            burn::tensor::activation::gelu(second.forward(burn::tensor::activation::gelu(first.forward(read))));
        let (kinds_seconds, kinds_peak) = measure(&plain, &mut || {
            let mut at = 0;
            let blocks = KEEP_KINDS.iter().zip(&by_kind).map(|(&(_, width), kind)| { at += width; widen(kind, scalars.clone().narrow(1, at - width, width)) }).collect::<Vec<_>>();
            let _ = Tensor::cat(blocks, 1).into_data();
        });
        let (one_seconds, one_peak) = measure(&plain, &mut || { let _ = widen(&all, scalars.clone()).into_data(); });
        println!("KEEP_MEMORY_COST {}", json!({"case": case, "part": "scalar_widening", "rows": documents, "slots": total,
            "per_kind_seconds": kinds_seconds, "per_kind_peak_committed_bytes": kinds_peak,
            "one_widening_seconds": one_seconds, "one_widening_peak_committed_bytes": one_peak, "timed_runs": 5}));
        let (step_seconds, step_peak) = measure(&plain, &mut || {
            let read = network.step(inputs.clone(), previous.clone(), &groups);
            let values = Tensor::cat(vec![read.logits.clone(), read.state.clone()], 1).into_data()
                .try_to_vec_as::<f32>().unwrap();
            let logits = values.chunks_exact(CHAIN_FIELDS + KEEP_WIDTH).map(|row| &row[..CHAIN_FIELDS]);
            let _ = network.keep_decisions(&read, &offered, logits).unwrap();
        });
        println!("KEEP_MEMORY_COST {}", json!({"case": case, "part": "keep_call", "rows": documents, "slots": total, "tokens": tokens,
            "span_tokens": span_tokens, "hidden": hidden, "keep_inputs": width,
            "pool_seconds": pool_seconds, "pool_peak_committed_bytes": pool_peak,
            "decision_seconds": step_seconds, "decision_peak_committed_bytes": step_peak,
            "call_seconds": pool_seconds + step_seconds, "timed_runs": 5}));
        if calls == 0 { continue; }
        // One trajectory per row, every slot read at every call; the labels are random bits.
        let trajectory = || (0..calls).map(|_| {
            let labels = Tensor::<2>::random([slots, CHAIN_FIELDS], Distribution::Bernoulli(0.5), &plain).into_data().to_vec::<f32>().unwrap();
            ((0..slots).collect::<Vec<_>>(), Tensor::<2>::random([slots, width], Distribution::Normal(0.0, 1.0), &plain),
                labels, vec![1.0; slots * CHAIN_FIELDS])
        }).collect::<Vec<_>>();
        let examples = KeepExamples::from_trajectories((0..documents).map(|_| trajectory()).collect());
        let trained = KeepNetwork::new(hidden, false, &attached);
        let (gradient_seconds, gradient_peak) = measure(&attached, &mut || {
            let grads = examples.loss(&trained).expect("labelled fields").backward();
            let _ = trained.digest_first.weight.grad(&grads).expect("keep network gradient").into_data();
        });
        println!("KEEP_MEMORY_COST {}", json!({"case": case, "part": "keep_loss_gradient", "rows": documents, "slots": total, "calls": calls,
            "slot_reads": total * calls, "hidden": hidden, "keep_inputs": width,
            "seconds": gradient_seconds, "peak_committed_bytes": gradient_peak, "timed_runs": 5}));
    }
}
