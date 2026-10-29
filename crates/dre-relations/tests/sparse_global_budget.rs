//! `sparse_global_budget` (PLAN §7, spec §4.1.3 test 6, §15.2): over one inference episode the denoiser runs
//! exactly `2·K_diff` sparse global-attention calls per slot chunk, each with query length `C`, key/value length
//! `T` and logical scores `[B, heads, C, T]`, for a total score work of `2·K_diff·B·heads·M·T`; no operation of the
//! episode, nor of a joint refinement training step's forward and backward (conditional joint NLL,
//! evidence and conditional bytes over every call), has a tensor with two `T`-sized axes.
//! The joint training fixture supplies full relation domains and deterministic per-round action
//! uniforms, matching the shared `relations::joint_chain` integration fixture.
//!
//! Observed with the process-wide fusion observer (PLAN §8.2). Both tests hold the same mutex for their
//! entire device lifetime so neither observer receives the other test's operations. `T = 777` is unique here.
#![cfg(feature = "cuda")]

use std::sync::{Arc, Mutex};

use burn::backend::fusion::observer::{BlockOperations, FusionObservation, FusionObserver};
use burn::backend::ir::{FloatOperationIr, OperationIr};
use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::*;
use dre_relations::training::query_chain::{QueryForwardInputs, QueryLossDocument};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

static OBSERVER_TEST_LOCK:Mutex<()>=Mutex::new(());
const T: usize = 777;
const HIDDEN: usize = 24;
const HEADS: usize = 4;
const HEAD_DIM: usize = 6;
const LABELS: usize = 17;
/// `K_diff`: the joint training chain always runs exactly this many rounds, and so does the inference episode here.
const STEPS: usize = 8;
const CHUNK: usize = 5;

/// Shapes of one score or weighted-value matrix product.
#[derive(Debug, Clone)]
struct ReadMatmul {
    lhs: Vec<usize>,
    rhs: Vec<usize>,
    out: Vec<usize>,
}

#[derive(Default)]
struct Observed {
    operations: usize,
    scores: Vec<ReadMatmul>,
    values: Vec<ReadMatmul>,
    /// Shapes with two or more `T`-sized axes, with the operation that carried them.
    two_token_axes: Vec<String>,
    largest_float_elements: usize,
}

#[derive(Default)]
struct Recorder {
    observed: Mutex<Observed>,
}

impl FusionObserver for Recorder {
    fn registered(&self, operation: &OperationIr) {
        let mut observed = self.observed.lock().expect("observer lock");
        observed.operations += 1;
        if let OperationIr::Float(_, FloatOperationIr::Matmul(call)) = operation {
            if call.out.shape.len() == 4 && call.lhs.shape.len() == 4 && call.rhs.shape.len() == 4 {
                let matrix = || ReadMatmul {
                    lhs: call.lhs.shape.to_vec(), rhs: call.rhs.shape.to_vec(), out: call.out.shape.to_vec(),
                };
                if call.out.shape[3] == T {
                    observed.scores.push(matrix());
                } else if call.lhs.shape[3] == T && call.out.shape[3] == HEAD_DIM {
                    observed.values.push(matrix());
                }
            }
        }
        for node in operation.nodes() {
            if matches!(node.dtype, burn::tensor::DType::F32 | burn::tensor::DType::F16 | burn::tensor::DType::BF16) {
                observed.largest_float_elements = observed.largest_float_elements.max(node.shape.iter().product());
            }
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

/// Mention token spans `[row][document][entity]`, document-relative and end-exclusive.
const SPANS: [&[&[(usize, usize)]]; 2] = [
    &[&[(3, 5), (140, 141), (300, 304), (480, 482)], &[(10, 12), (190, 199)]],
    &[&[(0, 2), (390, 393), (770, 777)]],
];
/// Document lengths `[row][document]`.
const LENGTHS: [&[usize]; 2] = [&[500, 200], &[T]];

/// Row 0: documents of 500 and 200 tokens and 77 padding positions; row 1: one 777-token document.
/// `M = 14` slots (12 + 2 in row 0, 6 in row 1).
fn batch() -> (DocumentLayout, Vec<Vec<DocumentEntities>>) {
    let layout = DocumentLayout::packed(LENGTHS.iter().map(|row| row.to_vec()).collect(), T);
    let documents = SPANS
        .iter()
        .map(|row| {
            row.iter()
                .map(|entities| DocumentEntities { entities: entities.iter().map(|&(s, e)| entity(s, e)).collect() })
                .collect()
        })
        .collect();
    (layout, documents)
}

/// One byte per token: document text and document-relative token offsets.
fn source_text(tokens: usize) -> (String, Vec<(usize, usize)>) {
    ("a".repeat(tokens), (0..tokens).map(|token| (token, token + 1)).collect())
}

fn config() -> AnnotationDenoiserConfig {
    AnnotationDenoiserConfig::new()
        .with_hidden(HIDDEN)
        .with_heads(HEADS)
        .with_head_dim(HEAD_DIM)
        .with_graph_hidden(HIDDEN)
        .with_labels(LABELS)
        .with_refinement_steps(STEPS)
        .with_max_refinement_steps(STEPS)
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn sparse_global_budget() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let _observer_test=OBSERVER_TEST_LOCK.lock().unwrap_or_else(|e|e.into_inner());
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
        "inference: {} operations, {} score products, {} shapes with two T axes",
        observed.operations, observed.scores.len(), observed.two_token_axes.len()
    );
    assert!(observed.two_token_axes.is_empty(), "two T-sized axes: {:#?}", observed.two_token_axes);
    assert_eq!(observed.scores.len(), 2 * STEPS * chunks, "one S1 and one S2 score product per chunk and step");
    assert_eq!(observed.values.len(), observed.scores.len(), "each score product must have a weighted-value read");
    let mut score_work = 0;
    for (index, (scores, values)) in observed.scores.chunks(chunks).zip(observed.values.chunks(chunks)).enumerate() {
        let mut queries = 0;
        for (scores, values) in scores.iter().zip(values) {
            let c = scores.lhs[2];
            assert_eq!(scores.lhs, [b, HEADS, c, HEAD_DIM], "call {index}: query");
            assert_eq!(scores.rhs, [b, HEADS, HEAD_DIM, T], "call {index}: keys cover all T positions");
            assert_eq!(scores.out, [b, HEADS, c, T], "call {index}: scores");
            assert_eq!(values.lhs, scores.out, "call {index}: attention weights");
            assert_eq!(values.rhs, [b, HEADS, T, HEAD_DIM], "call {index}: values cover all T positions");
            assert_eq!(values.out, [b, HEADS, c, HEAD_DIM], "call {index}: read output");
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
    assert!(observed.scores.is_empty() && observed.values.is_empty(), "M = 0 ran source reads");

    // The labelled eight-call diagnostic trains R|supplied endpoints and retained auxiliaries
    // on every call; the observer includes the exact circuit likelihood forward and backward.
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
    let training = DenoiserTrainingConfig::new();
    let layout = BatchLayout::new(layout.host.clone(), &autodiff);
    let texts: Vec<Vec<(String, Vec<(usize, usize)>)>> =
        LENGTHS.iter().map(|row| row.iter().map(|&tokens| source_text(tokens)).collect()).collect();
    let sources: Vec<SourcePointerDocument<'_>> = texts
        .iter()
        .enumerate()
        .flat_map(|(row, documents)| {
            documents.iter().enumerate().map(move |(document, (text, offsets))| SourcePointerDocument {
                row,
                document,
                first_token: LENGTHS[row][..document].iter().sum(),
                text,
                token_offsets: offsets,
            })
        })
        .collect();
    // Provided entities: each slot's subject/object boundaries are its first mention's first and last tokens.
    let endpoints = |row: usize, document: usize, entity: usize| {
        let first = LENGTHS[row][..document].iter().sum::<usize>();
        let (start, end) = SPANS[row][document][entity];
        [PointerEndpoint { token: first + start, byte_offset: 0 }, PointerEndpoint { token: first + end - 1, byte_offset: 1 }]
    };
    let mut observed = vec![[None; POINTER_FIELDS]; b * m];
    let mut loss_documents = Vec::new();
    for (row, slots) in plan.rows().iter().enumerate() {
        let mut start = 0;
        while start < slots.len() {
            let document = slots[start].document;
            let end = start + slots[start..].iter().take_while(|slot| slot.document == document).count();
            let mut alternatives = Vec::new();
            for (query, slot) in slots.iter().enumerate().take(end).skip(start) {
                let [subject_start, subject_end] = endpoints(row, document, slot.subject);
                let [object_start, object_end] = endpoints(row, document, slot.object);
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
    let mut rngs: Vec<StdRng> = (0..loss_documents.len()).map(|index| StdRng::seed_from_u64(31 + index as u64)).collect();
    let mut owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();
    let mut known=Vec::new();let mut weights=Vec::new();
    for document in &loss_documents {
        let mass=document.queries.clone().map(|query|targets.relation_weight(document.row*m+query)).sum::<f32>();
        for query in document.queries.clone() {
            let owner=document.row*m+query;let weight=targets.relation_weight(owner);
            if weight<=0.0 {continue;}
            let group=weights.len();weights.push(weight/mass);known.extend([true,false,false,false,false]);
            for &label in targets.labels(owner) {
                owners.push(owner as i64);values.extend([label as i64,0,0,0,0]);groups.push(group as i64);
            }
        }
    }
    let count=weights.len();
    let events=dre_relations::joint_circuit::JointGoldEvents::from_host_weighted(owners,values,groups,known,count,weights,&autodiff);
    let uniforms=(0..STEPS).map(|round|Tensor::full([b,m,5],(round as f32+0.5)/STEPS as f32,&autodiff)).collect::<Vec<_>>();
    let action_uniforms=(0..STEPS).map(|_|Tensor::zeros([b,m,2],&autodiff)).collect::<Vec<_>>();
    let relation_domains=dre_relations::joint_circuit::RelationDomains::all(&plan,LABELS,0,&autodiff);
    let observed_ops = observe(&autodiff, || {
        let slots = plan.tensors(&autodiff);
        let pairs = trained_encoder.forward(h_final.clone(), &slots);
        let cache = trained.prepare(h_early.clone(), h_final.clone(), &layout);
        let context = SourcePointerContext::new(&plan, h_final.clone(), &sources, trained.pointer_head.none.val())
            .expect("source pointer context");
        let inputs = QueryForwardInputs { plan: &plan, slots: &slots, pairs: &pairs, cache: &cache,
            context: &context, relation_domains: &relation_domains, observed: &observed,
            proposal_uniforms: &uniforms, action_uniforms: &action_uniforms };
        let refinement = trained.joint_query_forward(inputs, &schedule, &training, 0).expect("joint refinement");
        assert_eq!(refinement.rounds.len(), STEPS, "every refinement round is trained");
        let joint=refinement.rounds.iter().fold(Tensor::zeros([1],&autodiff),|sum,round|
            sum+round.circuit.joint_nll_from_call(&events,&round.supplied).0/STEPS as f64);
        let loss = trained.joint_query_batch_loss(refinement, &context, &targets, &loss_documents, &schedule, &mut rngs, 65_536);
        let total = joint + loss.evidence + loss.pointer + loss.mention;
        let grads = total.backward();
        assert!(h_early.grad(&grads).is_some() && h_final.grad(&grads).is_some(), "both banks receive gradients");
    });
    println!("training step: {} operations, {} shapes with two T axes", observed_ops.operations, observed_ops.two_token_axes.len());
    assert!(observed_ops.operations > 0);
    assert!(observed_ops.two_token_axes.is_empty(), "two T-sized axes: {:#?}", observed_ops.two_token_axes);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn graph_attention_memory_scales_with_slots_not_edges_times_channels() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let _observer_test=OBSERVER_TEST_LOCK.lock().unwrap_or_else(|e|e.into_inner());
    let device = gpu_device().autodiff();
    let host = DocumentLayout::packed(vec![vec![80]], 80);
    let documents = vec![vec![DocumentEntities { entities: (0..40).map(|i| entity(i, i + 1)).collect() }]];
    let plan = SlotPlan::new(&host, &documents, &Candidates::AllOrderedPairs).unwrap();
    let slots = plan.tensors(&device);
    let n = plan.slots_per_row();
    let edges = plan.edge_count() + n;
    let graph = GraphMixerConfig::new().with_hidden(HIDDEN).with_heads(HEADS).with_head_dim(HEAD_DIM)
        .with_graph_hidden(HIDDEN).init(&device);
    let x = random_tensor([1, n, HIDDEN], &mut StdRng::seed_from_u64(302), &device).require_grad();
    let observed = observe(&device, || {
        let output = graph.forward(x.clone(), &slots);
        let grads = output.square().mean().backward();
        assert!(x.grad(&grads).is_some());
    });
    println!("graph: slots={n}, edges={edges}, largest_float_elements={}, old_gather_elements={}",
        observed.largest_float_elements, edges * HIDDEN);
    assert_eq!(slots.graph_edges.dims(), [edges], "every true edge must remain in CSR");
    assert!(observed.largest_float_elements <= n * HIDDEN,
        "graph forward/backward expanded neighbors across channels: {}", observed.largest_float_elements);
}
