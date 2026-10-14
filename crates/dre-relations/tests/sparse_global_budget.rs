//! `sparse_global_budget` (PLAN §7, spec §4.1.3 test 6, §15.2): over one inference episode the denoiser runs
//! exactly `2·K_diff` sparse global-attention calls per slot chunk, each with query length `C`, key/value length
//! `T` and logical scores `[B, heads, C, T]`, for a total score work of `2·K_diff·B·heads·M·T`; no operation of the
//! episode, nor of a self-conditioned training step's forward and backward, has a tensor with two `T`-sized axes.
//!
//! Observed with the fusion observer (PLAN §8.2), which sees every operation registered on the device. It is
//! process-wide, so this test has its own binary. `T = 777` is a size no other axis of the configuration has.

use std::sync::{Arc, Mutex};

use burn::backend::fusion::observer::{BlockOperations, FusionObservation, FusionObserver};
use burn::backend::ir::{ModuleOperationIr, OperationIr};
use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const T: usize = 777;
const HIDDEN: usize = 24;
const HEADS: usize = 4;
const HEAD_DIM: usize = 6;
const LABELS: usize = 17;
const STEPS: usize = 3;
const CHUNK: usize = 5;

/// Shapes of one attention call.
#[derive(Debug, Clone)]
struct AttentionCall {
    query: Vec<usize>,
    key: Vec<usize>,
    value: Vec<usize>,
    mask: Option<Vec<usize>>,
    out: Vec<usize>,
}

#[derive(Default)]
struct Observed {
    operations: usize,
    attention: Vec<AttentionCall>,
    /// Shapes with two or more `T`-sized axes, with the operation that carried them.
    two_token_axes: Vec<String>,
}

#[derive(Default)]
struct Recorder {
    observed: Mutex<Observed>,
}

impl FusionObserver for Recorder {
    fn registered(&self, operation: &OperationIr) {
        let mut observed = self.observed.lock().expect("observer lock");
        observed.operations += 1;
        if let OperationIr::Module(ModuleOperationIr::Attention(call)) = operation {
            observed.attention.push(AttentionCall {
                query: call.query.shape.to_vec(),
                key: call.key.shape.to_vec(),
                value: call.value.shape.to_vec(),
                mask: call.mask.as_ref().map(|mask| mask.shape.to_vec()),
                out: call.out.shape.to_vec(),
            });
        }
        for node in operation.nodes() {
            if node.shape.iter().filter(|&&size| size == T).count() >= 2 {
                let mut name = format!("{operation:?}");
                name.truncate(160);
                observed.two_token_axes.push(format!("{:?} in {name}", node.shape.as_slice()));
            }
        }
    }

    fn block_starts(&self, _block: BlockOperations<'_>) {}

    fn block_ran(&self) {}
}

/// Runs `work` with a recorder installed; the device is synced before installing and before removing it.
fn observe(device: &Device, work: impl FnOnce()) -> Observed {
    device.sync().expect("sync before observing");
    let recorder = Arc::new(Recorder::default());
    let observation = FusionObservation::new(recorder.clone());
    work();
    device.sync().expect("sync before removing the observer");
    drop(observation);
    std::mem::take(&mut *recorder.observed.lock().expect("observer lock"))
}

fn random_tensor(shape: [usize; 3], rng: &mut StdRng, device: &Device) -> Tensor<3> {
    let values: Vec<f32> = (0..shape.iter().product()).map(|_| rng.random_range(-1.0f32..1.0)).collect();
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn entity(start: usize, end: usize) -> Entity {
    Entity::provided(vec![TokenSpan::new(start, end)])
}

/// Row 0: documents of 500 and 200 tokens and 77 padding positions; row 1: one 777-token document.
/// `M = 14` slots (12 + 2 in row 0, 6 in row 1).
fn batch() -> (DocumentLayout, Vec<Vec<DocumentEntities>>) {
    let layout = DocumentLayout::packed(vec![vec![500, 200], vec![T]], T);
    let documents = vec![
        vec![
            DocumentEntities { entities: vec![entity(3, 5), entity(140, 141), entity(300, 304), entity(480, 482)] },
            DocumentEntities { entities: vec![entity(10, 12), entity(190, 199)] },
        ],
        vec![DocumentEntities { entities: vec![entity(0, 2), entity(390, 393), entity(770, 777)] }],
    ];
    (layout, documents)
}

fn config() -> AnnotationDenoiserConfig {
    AnnotationDenoiserConfig::new()
        .with_hidden(HIDDEN)
        .with_heads(HEADS)
        .with_head_dim(HEAD_DIM)
        .with_graph_hidden(HIDDEN)
        .with_labels(LABELS)
        .with_refinement_steps(STEPS)
}

#[test]
fn sparse_global_budget() {
    let device = gpu_device();
    let (layout, documents) = batch();
    let plan = SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).expect("valid plan");
    let (b, m) = (layout.batch(), plan.slots_per_row());
    assert_eq!(m, 14);
    let chunks = m.div_ceil(CHUNK);
    let layout = BatchLayout::new(layout, &device);
    let mut rng = StdRng::seed_from_u64(7);
    let h_early = random_tensor([b, T, HIDDEN], &mut rng, &device);
    let h_final = random_tensor([b, T, HIDDEN], &mut rng, &device);
    let encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&device);
    let config = config();
    let denoiser = config.init(&device);
    let schedule = DenoiseSchedule { slot_chunk: CHUNK, ..config.schedule() };

    // Inference episode: slot tensors, pair features, banks and every refinement step.
    let observed = observe(&device, || {
        let slots = plan.tensors(&device);
        let pairs = encoder.forward(h_final.clone(), &slots);
        let cache = denoiser.prepare(h_early.clone(), h_final.clone(), &layout);
        let output = denoiser.run(&plan, &pairs, &cache, &slots, &schedule, None);
        assert_eq!(output.steps, STEPS);
    });
    println!(
        "inference: {} operations, {} attention calls, {} shapes with two T axes",
        observed.operations,
        observed.attention.len(),
        observed.two_token_axes.len()
    );
    assert!(observed.two_token_axes.is_empty(), "two T-sized axes: {:#?}", observed.two_token_axes);
    assert_eq!(observed.attention.len(), 2 * STEPS * chunks, "one S1 and one S2 call per chunk and step");
    let mut score_work = 0;
    // Per step: S1 over every chunk, then S2 over every chunk; each layer's chunks cover all M slots.
    for (index, layer_calls) in observed.attention.chunks(chunks).enumerate() {
        let mut queries = 0;
        for call in layer_calls {
            let c = call.query[2];
            assert_eq!(call.query, [b, HEADS, c, HEAD_DIM], "call {index}: query");
            assert_eq!(call.key, [b, HEADS, T, HEAD_DIM], "call {index}: keys cover all T positions");
            assert_eq!(call.value, [b, HEADS, T, HEAD_DIM], "call {index}: values cover all T positions");
            assert_eq!(call.mask.as_deref(), Some(&[b, HEADS, c, T][..]), "call {index}: scores [B, heads, C, T]");
            assert_eq!(call.out, [b, HEADS, c, HEAD_DIM], "call {index}: output");
            assert!(c <= CHUNK && c != T, "call {index}: query length {c}");
            queries += c;
            score_work += b * HEADS * c * T;
        }
        assert_eq!(queries, m, "layer call group {index}: query length sums to M");
    }
    assert_eq!(score_work, 2 * STEPS * b * HEADS * m * T, "score work 2·K_diff·B·heads·M·T");

    // No candidate slot (M = 0): an episode calls neither layer.
    let lonely = vec![
        vec![DocumentEntities { entities: vec![entity(3, 5)] }, DocumentEntities::default()],
        vec![DocumentEntities { entities: vec![entity(0, 2)] }],
    ];
    let lonely = SlotPlan::new(&layout.host, &lonely, &Candidates::AllOrderedPairs).expect("valid plan");
    assert_eq!(lonely.slots_per_row(), 0);
    let lonely_slots = lonely.tensors(&device);
    let lonely_pairs = PairFeatures { entities: Tensor::zeros([2, HIDDEN], &device), pairs: Tensor::zeros([b, 0, HIDDEN], &device) };
    let cache = denoiser.prepare(h_early.clone(), h_final.clone(), &layout);
    let observed = observe(&device, || {
        let output = denoiser.run(&lonely, &lonely_pairs, &cache, &lonely_slots, &schedule, None);
        assert_eq!((output.steps, output.last.relation.dims()), (0, [b, 0, LABELS]));
    });
    assert!(observed.attention.is_empty(), "M = 0 ran {} attention calls", observed.attention.len());

    // Training step with self-conditioning, forward and backward, on the autodiff device.
    let autodiff = device.clone().autodiff();
    let gold = vec![
        GoldRelation { row: 0, document: 0, subject: 0, object: 3, label: 5, evidence: Some(TokenSpan::new(470, 482)) },
        GoldRelation { row: 1, document: 0, subject: 2, object: 0, label: 9, evidence: Some(TokenSpan::new(700, 777)) },
    ];
    let targets = RelationTargets::new(&plan, &gold, LABELS, 0, 0.25).expect("gold slots exist");
    let trained = config.init(&autodiff);
    let trained_encoder = PairEncoderConfig::new().with_hidden(HIDDEN).init(&autodiff);
    let h_early = Tensor::<3>::from_data(h_early.to_data(), &autodiff).require_grad();
    let h_final = Tensor::<3>::from_data(h_final.to_data(), &autodiff).require_grad();
    let training = DenoiserTrainingConfig::new(CorruptionConfig::new());
    let layout = BatchLayout::new(layout.host.clone(), &autodiff);
    let observed = observe(&autodiff, || {
        let slots = plan.tensors(&autodiff);
        let pairs = trained_encoder.forward(h_final.clone(), &slots);
        let cache = trained.prepare(h_early.clone(), h_final.clone(), &layout);
        let inputs = TrainingInputs { plan: &plan, slots: &slots, pairs: &pairs, cache: &cache, targets: &targets, relation_prior: None };
        let loss = trained.training_loss(inputs, &schedule, &training, true, &mut rng);
        assert!(loss.self_conditioned);
        let grads = loss.total.backward();
        assert!(h_early.grad(&grads).is_some() && h_final.grad(&grads).is_some(), "both banks receive gradients");
    });
    println!("training step: {} operations, {} shapes with two T axes", observed.operations, observed.two_token_axes.len());
    assert!(observed.operations > 0);
    assert!(observed.two_token_axes.is_empty(), "two T-sized axes: {:#?}", observed.two_token_axes);
}
