//! Small CPU comparison of refinement state inputs (PLAN §0.7): no state circuit (v9 hard
//! MASK inputs), soft-masking feedback of the previous call's top-3 Codpula marginals with no
//! extra circuit (Hersche et al., ICLR 2026), learned soft evidence from Codpula's own previous
//! draw with no extra circuit (strength from a small MLP), top-k allowed sets around earlier draws (state1), continuous provisional
//! evidence, and continuous evidence with joint tuple samples (state2).
//!
//! A tiny plain transformer encoder (1–4 layers, no OHC) feeds the production denoiser, its
//! coupling circuit and the state circuit unchanged. Documents are generated: each states
//! `--facts` facts, and the trigger word decides both the relation and which entity is the
//! subject, so the five fields must be chosen together. `--task ordered`: query i predicts
//! fact i. `--task union`: every query may predict any fact, so each field's distribution
//! mixes all facts and a draw is right only if its five fields come from one fact; with a
//! coupling circuit of few states (`--coupling-states`) one call cannot keep them together.
//! Every arm trains on the same documents with the same draws, runs all ten calls (commit is
//! held back until the cap), and is scored on held-out documents by exact tuple match.
//!
//! cargo run --release -p dre-relations --features cpu-oracle --example state_evidence_comparison -- \
//!     [--layers 2] [--steps 600] [--seed 1] [--arms off,topk,continuous,tuples]
//!     [--task ordered|union] [--facts 3] [--coupling-states 16] [--state-states 16]
use burn::module::{Module, Param};
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Embedding, EmbeddingConfig};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::denoiser::{AnnotationDenoiser, AnnotationDenoiserConfig};
use dre_relations::diffusion_scheduler::RefinementWindow;
use dre_relations::joint_circuit::{JointGoldEvents, RelationDomains};
use dre_relations::plan::SlotPlan;
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
use dre_relations::state::DenoiseSchedule;
use dre_relations::StateCircuit;

const RELATIONS: usize = 6; // NO_RELATION plus five relations.
const FILLERS: usize = 8;
const ENTITIES: usize = 16;
/// Each relation has a forward trigger (subject before it) and a reverse trigger (subject after it).
const VOCABULARY: usize = FILLERS + ENTITIES + 2 * (RELATIONS - 1);
const CALLS: usize = 10;
const HIDDEN: usize = 64;
const BATCH: usize = 16;

/// SplitMix64: deterministic, dependency-free document and draw generation.
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }
    fn below(&mut self, limit: usize) -> usize { (self.next() % limit as u64) as usize }
    fn uniform(&mut self) -> f32 { ((self.next() >> 40) as f32) * (1.0 / 16_777_216.0) }
}

/// Generated documents and how queries map to facts.
#[derive(Clone, Copy)]
struct Task { facts: usize, union: bool, coupling_states: usize, state_states: usize }
impl Task {
    /// One 10-token region per fact plus two spare tokens.
    fn tokens(self) -> usize { 10 * self.facts + 2 }
}

/// One document: token ids and, per fact in order, `[R, SS, SE, OS, OE]` with inclusive ends.
struct Document { tokens: Vec<usize>, facts: Vec<[usize; 5]> }

fn document(random: &mut Random, task: Task) -> Document {
    let mut tokens = (0..task.tokens()).map(|_| random.below(FILLERS)).collect::<Vec<_>>();
    let mut facts = Vec::with_capacity(task.facts);
    // Non-overlapping 10-token regions; each holds "A trigger B" with one-or-two-token
    // entities, a distractor entity, and filler, at a random offset inside its region.
    for region in 0..task.facts {
        let mut cursor = region * 10 + random.below(2);
        let span = |random: &mut Random, cursor: &mut usize, tokens: &mut Vec<usize>| {
            let length = 1 + random.below(2);
            let start = *cursor;
            for _ in 0..length { tokens[*cursor] = FILLERS + random.below(ENTITIES); *cursor += 1; }
            (start, start + length - 1)
        };
        if random.below(2) == 0 { tokens[cursor] = FILLERS + random.below(ENTITIES); cursor += 2; }
        let first = span(random, &mut cursor, &mut tokens);
        let relation = 1 + random.below(RELATIONS - 1);
        let reverse = random.below(2) == 1;
        tokens[cursor] = FILLERS + ENTITIES + 2 * (relation - 1) + usize::from(reverse);
        cursor += 1;
        let second = span(random, &mut cursor, &mut tokens);
        let (subject, object) = if reverse { (second, first) } else { (first, second) };
        facts.push([relation, subject.0, subject.1, object.0, object.1]);
    }
    Document { tokens, facts }
}

#[derive(Module, Debug)]
struct TinyExtractor {
    tokens: Embedding,
    positions: Embedding,
    encoder: TransformerEncoder,
    denoiser: AnnotationDenoiser,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm { Off, SoftTopK, CodpulaSoft, TopK, Continuous, Tuples }
impl Arm {
    fn name(self) -> &'static str {
        match self { Arm::Off => "off", Arm::SoftTopK => "softtopk", Arm::CodpulaSoft => "codpulasoft", Arm::TopK => "topk", Arm::Continuous => "continuous", Arm::Tuples => "tuples" }
    }
    fn parse(name: &str) -> Self {
        match name { "off" => Arm::Off, "softtopk" => Arm::SoftTopK, "codpulasoft" => Arm::CodpulaSoft, "topk" => Arm::TopK, "continuous" => Arm::Continuous, "tuples" => Arm::Tuples,
            other => panic!("unknown arm {other}") }
    }
}

fn model(arm: Arm, layers: usize, task: Task, device: &Device) -> TinyExtractor {
    let mut denoiser = AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(4).with_head_dim(16).with_graph_hidden(HIDDEN)
        .with_labels(RELATIONS).with_refinement_steps(CALLS).with_max_refinement_steps(CALLS).with_slot_chunk(task.facts)
        .with_circuit_states(task.coupling_states)
        .with_state_circuit_states((!matches!(arm, Arm::Off | Arm::SoftTopK | Arm::CodpulaSoft)).then_some(task.state_states))
        .with_state_circuit_tuples((!matches!(arm, Arm::Off | Arm::SoftTopK | Arm::CodpulaSoft)).then_some(if arm == Arm::Tuples { 3 } else { 0 }))
        .with_codpula_self_evidence_width((arm == Arm::CodpulaSoft).then_some(32))
        .with_soft_top_k_feedback((arm == Arm::SoftTopK).then_some(3))
        .init(device);
    if arm == Arm::TopK {
        let state = denoiser.state_circuit.take().unwrap();
        // Same parameters and initialization, read through top-k allowed sets.
        let config = dre_relations::StateCircuitConfig::new(HIDDEN, RELATIONS).with_states(task.state_states).with_tuples(0).with_top_k_sets(true);
        let mut top_k = config.init(device);
        top_k.circuit = state.circuit; top_k.relation_prior = state.relation_prior; top_k.endpoint_queries = state.endpoint_queries;
        denoiser.state_circuit = Some(top_k);
    }
    // Hold the commit back until the cap so every arm runs all ten calls.
    for head in [&mut denoiser.refinement_actions.span, &mut denoiser.refinement_actions.relation] {
        let rows = head.weight.dims()[0];
        head.weight = Param::from_tensor(Tensor::zeros([rows, 2], device));
        head.bias = Some(Param::from_tensor(Tensor::from_floats([100.0f32, 0.0], device)));
    }
    TinyExtractor {
        tokens: EmbeddingConfig::new(VOCABULARY, HIDDEN).init(device),
        positions: EmbeddingConfig::new(task.tokens(), HIDDEN).init(device),
        encoder: TransformerEncoderConfig::new(HIDDEN, 4 * HIDDEN, 4, layers).init(device),
        denoiser,
    }
}

struct Episode { rounds: Vec<Tensor<3, Int>>, loss: Tensor<1>, final_draw: Tensor<3, Int> }

fn episode(model: &TinyExtractor, documents: &[Document], task: Task, random: &mut Random, device: &Device, train: bool) -> Episode {
    let batch = documents.len();
    let (tokens, facts) = (task.tokens(), task.facts);
    let ids = documents.iter().flat_map(|document| document.tokens.iter().map(|&token| token as i64)).collect::<Vec<_>>();
    let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [batch, tokens]), device);
    let positions = Tensor::<1, Int>::arange(0..tokens as i64, device).reshape([1, tokens]).expand([batch, tokens]);
    let source = model.encoder.forward(TransformerEncoderInput::new(model.tokens.forward(ids) + model.positions.forward(positions)));
    let layout = DocumentLayout::one_document_per_row(&vec![tokens; batch], tokens);
    let plan = SlotPlan::queries(&layout, &vec![vec![facts]; batch]).unwrap();
    let slots = plan.tensors(device);
    let text = "a".repeat(tokens);
    let offsets = (0..tokens).map(|token| (token, token + 1)).collect::<Vec<_>>();
    let sources = (0..batch).map(|row| SourcePointerDocument { row, document: 0, first_token: 0, text: &text, token_offsets: &offsets })
        .collect::<Vec<_>>();
    let denoiser = &model.denoiser;
    let context = SourcePointerContext::new(&plan, source.clone(), &sources, denoiser.pointer_head.none.val()).unwrap();
    let cache = denoiser.prepare(source.clone(), source, &BatchLayout::new(layout, device));
    let pairs = denoiser.source_pairs(&plan);
    let domains = RelationDomains::all(&plan, RELATIONS, 0, device);
    let schedule = DenoiseSchedule { steps: CALLS, eta: 0.5, temperature: 1.0, slot_chunk: facts };
    let draws = |count: usize, random: &mut Random| (0..CALLS).map(|_| Tensor::<3>::from_data(TensorData::new(
        (0..batch * facts * count).map(|_| random.uniform()).collect::<Vec<_>>(), [batch, facts, count]), device)).collect::<Vec<_>>();
    let uniforms = draws(5, random);
    let actions = draws(2, random);
    let rollout = denoiser.run_pointer_window_with_hooks(&plan, &pairs, &cache, &slots, &context, &domains, None, &schedule, 0,
        RefinementWindow::full(CALLS), &uniforms, &actions, None, |_| {});
    let mut loss = Tensor::<1>::zeros([1], device);
    if train {
        let count = batch * facts;
        // Ordered: one alternative per query. Union: every fact of the document is an alternative.
        let alternatives = if task.union { facts } else { 1 };
        let (mut query, mut values, mut group) = (Vec::new(), Vec::new(), Vec::new());
        for (row, document) in documents.iter().enumerate() {
            for slot in 0..facts {
                let index = (row * facts + slot) as i64;
                for alternative in 0..alternatives {
                    let fact = document.facts[if task.union { alternative } else { slot }];
                    query.push(index); group.push(index); values.extend(fact.map(|value| value as i64));
                }
            }
        }
        let gold = JointGoldEvents::from_host(query, values, group, vec![true; 5 * count], count, device);
        for round in &rollout.rounds {
            let prepared = round.circuit.prepare_events(&gold, &round.supplied);
            loss = loss + round.joint_event_nll(&prepared).sum() / (CALLS * batch) as f64;
            if let (Some(potentials), Some(evidence)) = (&rollout.state_potentials, &round.state_evidence) {
                // Gold outside a top-k set has zero mass, so that arm keeps state1's unweighted state likelihood.
                let evidence = (!evidence.top_k_sets).then_some(evidence);
                loss = loss + StateCircuit::gold_event_nll(potentials, evidence, &gold, &round.supplied).sum() / (CALLS * batch) as f64;
            }
        }
    }
    Episode { rounds: rollout.rounds.iter().map(|round| round.proposals.clone()).collect(), loss, final_draw: rollout.commit.values }
}

/// Queries whose draw is a whole gold fact: its own fact (ordered) or any fact (union).
fn exact(draw: &Tensor<3, Int>, documents: &[Document], task: Task) -> (usize, usize) {
    let values = draw.to_data().try_to_vec_as::<i64>().unwrap();
    let mut correct = 0;
    for (row, document) in documents.iter().enumerate() {
        for query in 0..task.facts {
            let start = (row * task.facts + query) * 5;
            let matches = |fact: &[usize; 5]| (0..5).all(|field| values[start + field] == fact[field] as i64);
            correct += usize::from(if task.union { document.facts.iter().any(matches) } else { matches(&document.facts[query]) });
        }
    }
    (correct, documents.len() * task.facts)
}

fn main() {
    let arguments = std::env::args().collect::<Vec<_>>();
    let option = |name: &str, default: &str| arguments.iter().position(|argument| argument == name)
        .map(|index| arguments[index + 1].clone()).unwrap_or_else(|| default.to_string());
    let layers: usize = option("--layers", "2").parse().unwrap();
    let steps: usize = option("--steps", "600").parse().unwrap();
    let seed: u64 = option("--seed", "1").parse().unwrap();
    assert!((1..=4).contains(&layers), "1 to 4 encoder layers");
    let arms = option("--arms", "off,topk,continuous,tuples").split(',').map(Arm::parse).collect::<Vec<_>>();
    let task = Task { facts: option("--facts", "3").parse().unwrap(),
        union: match option("--task", "ordered").as_str() { "ordered" => false, "union" => true, other => panic!("unknown task {other}") },
        coupling_states: option("--coupling-states", "16").parse().unwrap(),
        state_states: option("--state-states", "16").parse().unwrap() };
    let mut corpus = Random(seed ^ 0xC0FFEE);
    let train = (0..steps * BATCH).map(|_| document(&mut corpus, task)).collect::<Vec<_>>();
    let heldout = (0..256).map(|_| document(&mut corpus, task)).collect::<Vec<_>>();
    for arm in arms {
        let device = Device::ndarray().autodiff();
        device.seed(seed);
        let mut extractor = model(arm, layers, task, &device);
        let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(0.0).init();
        let parameters = extractor.num_params();
        let mut draws = Random(seed ^ 0xD1CE);
        let start = std::time::Instant::now();
        let mut recent = Vec::new();
        for step in 0..steps {
            let documents = &train[step * BATCH..(step + 1) * BATCH];
            let episode = episode(&extractor, documents, task, &mut draws, &device, true);
            let value = episode.loss.clone().into_data().try_to_vec_as::<f32>().unwrap()[0];
            assert!(value.is_finite(), "{} step {step}: non-finite loss", arm.name());
            recent.push(value);
            let gradients = GradientsParams::from_grads(episode.loss.backward(), &extractor);
            let rate = 1e-3 * ((step + 1) as f64 / 50.0).min(1.0);
            extractor = optimizer.step(rate, extractor, gradients);
            if (step + 1) % 100 == 0 {
                eprintln!("{} step {}: loss {:.4} ({:.1} s)", arm.name(), step + 1,
                    recent.iter().sum::<f32>() / recent.len() as f32, start.elapsed().as_secs_f64());
                recent.clear();
            }
        }
        let train_seconds = start.elapsed().as_secs_f64();
        let evaluation = extractor.valid();
        let plain = Device::ndarray();
        let mut held = Random(seed ^ 0xE7A1);
        let (mut final_correct, mut total) = (0, 0);
        let mut by_call = vec![0usize; CALLS];
        let start = std::time::Instant::now();
        for documents in heldout.chunks(BATCH) {
            let episode = episode(&evaluation, documents, task, &mut held, &plain, false);
            let (correct, count) = exact(&episode.final_draw, documents, task);
            final_correct += correct; total += count;
            for (call, draw) in episode.rounds.iter().enumerate() { by_call[call] += exact(draw, documents, task).0; }
        }
        let gates = evaluation.denoiser.state_circuit.as_ref().map(|state| (
            state.input_gate.val().into_data().try_to_vec_as::<f32>().unwrap(),
            state.tuple_attention.gate.val().into_data().try_to_vec_as::<f32>().unwrap()));
        println!("{}", serde_json::json!({
            "arm": arm.name(), "layers": layers, "steps": steps, "seed": seed, "parameters": parameters,
            "task": if task.union { "union" } else { "ordered" }, "facts": task.facts, "coupling_states": task.coupling_states, "state_states": task.state_states,
            "heldout_queries": total, "final_exact_tuple_accuracy": final_correct as f64 / total as f64,
            "exact_tuple_accuracy_by_call": by_call.iter().map(|&correct| correct as f64 / total as f64).collect::<Vec<_>>(),
            "soft_top_k_gate": evaluation.denoiser.soft_top_k_gate.as_ref().map(|gate| gate.val().into_data().try_to_vec_as::<f32>().unwrap()),
            "train_seconds": train_seconds, "train_seconds_per_step": train_seconds / steps as f64,
            "heldout_seconds": start.elapsed().as_secs_f64(), "gates": gates,
        }));
    }
}
