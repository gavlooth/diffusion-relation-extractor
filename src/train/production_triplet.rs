//! Ten-round full-domain triplet supervision under detached continuous own-draw evidence.
//!
//! Assignment is computed once from complete raw-event likelihoods. Partial-source negatives
//! exclude only their exact raw tuple; exhaustive spare slots alone receive EMPTY supervision.
use super::*;
use burn::tensor::Bool;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::joint_circuit::JointGoldEvents;
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
use dre_relations::triplet::match_triplet_costs;

const ROUNDS: usize = 10;
const ROUND_WEIGHT: f64 = 1.0 / ROUNDS as f64;

#[derive(Clone, Copy)]
enum GradientLifecycle {
    Streaming,
    #[cfg(test)]
    Retained,
}

impl GradientLifecycle {
    fn streaming(self) -> bool {
        match self {
            Self::Streaming => true,
            #[cfg(test)]
            Self::Retained => false,
        }
    }
}

fn log_union(values: Tensor<1>) -> Tensor<1> {
    let maximum = values.clone().max().detach();
    (values - maximum.clone()).exp().sum().log() + maximum
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RawAlternative {
    tokens: [usize; 5],
    bytes: [usize; 4],
}

#[derive(Clone, Debug)]
struct GoldTriplet {
    label: usize,
    alternatives: Vec<RawAlternative>,
    evidence: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct Document {
    example: usize,
    row: usize,
    document: usize,
    first_token: usize,
    queries: std::ops::Range<usize>,
}

/// Canonical token events, each carrying a coherent union of conditional byte events.
/// Different byte aliases inside one token are not lost by JointGoldEvents' token deduplication.
#[derive(Default, Clone)]
struct RawEvents {
    owners: Vec<i64>,
    values: Vec<i64>,
    groups: Vec<i64>,
    known: Vec<bool>,
    bytes: Vec<Vec<[usize; 4]>>,
    group_count: usize,
    byte_alias_count: usize,
}

#[derive(Clone)]
struct CanonicalRawAlternative {
    tokens: [usize; 5],
    bytes: Vec<[usize; 4]>,
}

impl RawEvents {
    fn canonical_alternatives(alternatives: &[RawAlternative], empty: bool) -> impl Iterator<Item=CanonicalRawAlternative> {
        assert!(!alternatives.is_empty());
        let mut tokens = BTreeMap::<[usize; 5], BTreeSet<[usize; 4]>>::new();
        for alternative in alternatives {
            let key = if empty { [alternative.tokens[0], 0, 0, 0, 0] } else { alternative.tokens };
            tokens.entry(key).or_default().insert(if empty { [0; 4] } else { alternative.bytes });
        }
        tokens.into_iter().map(move |(tokens, bytes)| CanonicalRawAlternative {
            tokens, bytes: if empty { Vec::new() } else { bytes.into_iter().collect() },
        })
    }

    fn push_canonical(&mut self, owner: usize, alternatives: impl IntoIterator<Item=CanonicalRawAlternative>, empty: bool) {
        for alternative in alternatives {
            self.owners.push(owner as i64);
            self.values.extend(alternative.tokens.map(|value| value as i64));
            self.groups.push(self.group_count as i64);
            self.byte_alias_count += alternative.bytes.len();
            self.bytes.push(alternative.bytes);
        }
        self.known.extend(if empty { [true, false, false, false, false] } else { [true; 5] });
        self.group_count += 1;
    }

    fn push(&mut self, owner: usize, alternatives: &[RawAlternative], empty: bool) {
        self.push_canonical(owner, Self::canonical_alternatives(alternatives, empty), empty);
    }

    fn tensors(&self, device: &Device) -> JointGoldEvents {
        JointGoldEvents::from_host(self.owners.clone(), self.values.clone(), self.groups.clone(),
            self.known.clone(), self.group_count, device)
    }
}

fn gold_triplets(example: &ProductionExample, config: &RelationExtractorConfig,
    context: &SourcePointerContext, document: &Document) -> Result<Vec<GoldTriplet>, String> {
    let mut identities = BTreeSet::new();
    let mut gold = Vec::new();
    for relation in &example.record.relations {
        let label = config.ontology.labels.iter().position(|label| label == &relation.label)
            .ok_or_else(|| format!("unknown gold relation {} in {}", relation.label, example.record.id))?;
        if label == config.no_relation_label() || !identities.insert((relation.subject, relation.object, label)) { continue; }
        let mut spans = [BTreeSet::new(), BTreeSet::new()];
        for (role, entity) in [relation.subject, relation.object].into_iter().enumerate() {
            let entity = example.record.entities.get(entity)
                .ok_or_else(|| format!("gold endpoint outside entity inventory in {}", example.record.id))?;
            for mention in &entity.mentions {
                spans[role].extend(context.span_endpoints(document.row, document.document, mention.start, mention.end));
            }
        }
        let mut alternatives = BTreeSet::new();
        for subject in &spans[0] { for object in &spans[1] {
            let endpoints = [subject[0], subject[1], object[0], object[1]];
            alternatives.insert(RawAlternative {
                tokens: [label, endpoints[0].token, endpoints[1].token, endpoints[2].token, endpoints[3].token],
                bytes: endpoints.map(|endpoint| endpoint.byte_offset),
            });
        }}
        if alternatives.is_empty() {
            return Err(format!("gold triplet ({},{},{}) has no exact source representation in {}; refusing to drop a positive",
                relation.subject, relation.object, label, example.record.id));
        }
        let evidence = example.gold.iter().filter(|gold| gold.subject == relation.subject
            && gold.object == relation.object && gold.label == label).filter_map(|gold| gold.evidence)
            .map(|span| (document.first_token + span.start, document.first_token + span.end - 1))
            .collect::<BTreeSet<_>>().into_iter().collect();
        gold.push(GoldTriplet { label,
            alternatives: alternatives.into_iter().collect(), evidence });
    }
    if gold.len() > document.queries.len() {
        return Err(format!("gold triplet capacity overflow in {}: {} positives exceed {} slots",
            example.record.id, gold.len(), document.queries.len()));
    }
    Ok(gold)
}

fn match_complete_costs(costs: &[Vec<f64>]) -> Result<Vec<usize>, String> {
    let slots = costs.first().map_or(0, Vec::len);
    let matching = match_triplet_costs(costs, slots)?;
    if !matching.unmatched_gold.is_empty() { return Err("gold triplet capacity overflow during matching".into()); }
    let mut assignments = vec![0; costs.len()];
    for (slot, gold) in matching.matches { assignments[gold] = slot; }
    Ok(assignments)
}

/// Only exhaustive inventories establish that every spare latent slot is EMPTY.
/// A rated pair in a partial source is not an exhaustive negative document inventory.
fn unmatched_empty_known(source: &str) -> bool { source == "redocred" }

struct AssignedEvents {
    positive: RawEvents,
    with_empty: Option<RawEvents>,
    positive_normalizers: Vec<usize>,
    empty_counts: Vec<usize>,
}

impl AssignedEvents {
    fn constrained_slots(&self) -> usize {
        self.with_empty.as_ref().unwrap_or(&self.positive).group_count
    }
}

fn assigned_events(documents: &[Document], gold: &[Vec<GoldTriplet>], assignments: &[Vec<usize>],
    examples: &[ProductionExample], slots: usize, no_relation: usize) -> AssignedEvents {
    let mut positive = RawEvents::default();
    let mut empty_owners = Vec::new();
    let mut positive_normalizers = Vec::with_capacity(documents.len());
    let mut empty_counts = Vec::with_capacity(documents.len());
    for ((document, gold), assignment) in documents.iter().zip(gold).zip(assignments) {
        let matched = assignment.iter().copied().collect::<BTreeSet<_>>();
        for (target, &query) in gold.iter().zip(assignment) {
            positive.push(document.row * slots + document.queries.start + query, &target.alternatives, false);
        }
        let first_empty = empty_owners.len();
        if unmatched_empty_known(&examples[document.example].record.source) {
            for query in 0..document.queries.len() {
                if !matched.contains(&query) {
                    empty_owners.push(document.row * slots + document.queries.start + query);
                }
            }
        }
        positive_normalizers.push(gold.len().max(1));
        empty_counts.push(empty_owners.len() - first_empty);
    }
    let with_empty = if empty_owners.is_empty() { None } else {
        let mut full = positive.clone();
        for owner in empty_owners {
            full.push(owner, &[RawAlternative { tokens: [no_relation, 0, 0, 0, 0], bytes: [0; 4] }], true);
        }
        Some(full)
    };
    AssignedEvents { positive, with_empty, positive_normalizers, empty_counts }
}

fn document_weights(documents: &[Document], known: &[usize], batch: usize, capacity: usize,
    logical_known_documents: usize, device: &Device) -> Tensor<2> {
    let mut weights = vec![0.0f32; batch * capacity];
    for (document, &known) in documents.iter().zip(known) {
        if known > 0 {
            weights[document.row * capacity + document.document] =
                (ROUND_WEIGHT / (known * logical_known_documents.max(1)) as f64) as f32;
        }
    }
    Tensor::from_data(TensorData::new(weights, [batch, capacity]), device)
}

fn feedback_metric_means(round: &dre_relations::triplet_head::TripletRound,
    valid: Tensor<3>, slot_count: usize) -> Vec<f32> {
    let mut means = Vec::with_capacity(3);
    for tensor in [round.feedback_strengths.clone(),round.field_gates.clone(), round.chosen_gate.clone()] {
        let fields = tensor.dims()[2];
        means.push((tensor.inner() * valid.clone()).sum_dim(0).sum_dim(1).reshape([fields])
            / slot_count.max(1) as f64);
    }
    host(Tensor::cat(means, 0))
}

fn weighted_document_nll(round: &dre_relations::triplet_head::TripletRound, events: &RawEvents,
    pointer_weight: f64) -> Tensor<2> {
    if events.group_count == 0 {
        return Tensor::zeros([round.hidden.dims()[0], round.circuit.documents()], &round.hidden.device());
    }
    let tensors = events.tensors(&round.hidden.device());
    let raw = round.document_raw_event_nll(&tensors, &events.bytes);
    if pointer_weight == 1.0 { return raw; }
    let token = round.prepared().joint_event_nll(&tensors);
    token.clone() + (raw - token) * pointer_weight
}

fn document_event_loss(round: &dre_relations::triplet_head::TripletRound, targets: &AssignedEvents,
    documents: &[Document], logical_documents: usize, pointer_weight: f64, empty_weight: f64) -> Tensor<1> {
    let positive = weighted_document_nll(round, &targets.positive, pointer_weight);
    let [batch, capacity] = positive.dims();
    let device = round.hidden.device();
    let mut weighted = positive.clone() * document_weights(documents, &targets.positive_normalizers,
        batch, capacity, logical_documents, &device);
    if empty_weight != 0.0 {
        if let Some(full) = &targets.with_empty {
            // Keep the shared-root posterior conditioned on all assigned positives:
            // NLL(P ∩ E) - NLL(P) = -log Pr(E | P), not a sum of slot marginals.
            // ReDocRED alone supervises E; average it by its own spare-slot count,
            // so slot capacity does not multiply EMPTY's weight relative to facts.
            let conditional = weighted_document_nll(round, full, pointer_weight) - positive;
            weighted = weighted + conditional * document_weights(documents, &targets.empty_counts,
                batch, capacity, logical_documents, &device) * empty_weight;
        }
    }
    weighted.sum()
}

fn training_relation_labels(documents: &[Document], gold: &[Vec<GoldTriplet>],
    assignments: &[Vec<usize>], batch: usize, slots: usize, step: usize, occurrence_offset: usize)
    -> Vec<Option<usize>> {
    let mut labels = vec![None; batch * slots];
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignments) {
        if (step + occurrence_offset + document.example) % 2 != 0 { continue; }
        for (target, &query) in targets.iter().zip(queries) {
            labels[document.row * slots + document.queries.start + query] = Some(target.label);
        }
    }
    labels
}

fn matching_events(documents: &[Document], gold: &[Vec<GoldTriplet>], slots: usize) -> RawEvents {
    let mut events = RawEvents::default();
    for (document, targets) in documents.iter().zip(gold) {
        if document.queries.is_empty() { continue; }
        for target in targets {
            // Every candidate slot receives the same canonical token/byte
            // union. Sorting and deduplicating that union is target work, not
            // target × query work; only the owner and group number vary.
            let alternatives = RawEvents::canonical_alternatives(&target.alternatives, false).collect::<Vec<_>>();
            for query in document.queries.clone() {
                events.push_canonical(document.row * slots + query, alternatives.iter().cloned(), false);
            }
        }
    }
    events
}

fn matching(round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], slots: usize) -> Result<Vec<Vec<usize>>, String> {
    let round = round.without_autodiff();
    let matching_device = round.hidden.device();
    // Candidate groups are independent even when they share an owner. Evaluate
    // every document cost matrix against one detached prepared circuit and
    // transfer the packed result once, outside all target/query/document loops.
    let events = matching_events(documents, gold, slots);
    let targets=documents.iter().zip(gold).filter(|(document,_)|!document.queries.is_empty())
        .map(|(_,targets)|targets.len()).sum::<usize>();
    dre_core::profile::phase_counts("round.matching_workload",&[
        ("documents",documents.len() as u64),("targets",targets as u64),
        ("groups",events.group_count as u64),("alternatives",events.owners.len() as u64),
        ("byte_aliases",events.byte_alias_count as u64),
        ("canonicalizations_before",events.group_count as u64),("canonicalizations_after",targets as u64),
    ]);
    let values = if events.group_count == 0 { Vec::new() } else {
        host(round.raw_event_nll(&events.tensors(&matching_device), &events.bytes))
    };
    let mut first = 0;
    documents.iter().zip(gold).map(|(document, targets)| {
        let end = first + targets.len() * document.queries.len();
        let costs = if targets.is_empty() { Vec::new() } else {
            values[first..end].chunks_exact(document.queries.len())
                .map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect()
        };
        first = end;
        match_complete_costs(&costs)
    }).collect()
}

fn source_has_known_targets(example: &ProductionExample) -> bool {
    unmatched_empty_known(&example.record.source) || !example.record.relations.is_empty()
        || !example.record.entities.is_empty()
}

fn source_key(example: &ProductionExample, step: usize, occurrence: usize, seed: u64) -> u64 {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for part in [example.output_schema.as_bytes(), example.record.source.as_bytes(),
        example.record.id.as_bytes(), example.record.text.as_bytes()] {
        hash.update((part.len() as u64).to_le_bytes()); hash.update(part);
    }
    for value in [step as u64, occurrence as u64, seed] { hash.update(value.to_le_bytes()); }
    u64::from_le_bytes(hash.finalize()[..8].try_into().expect("SHA-256 prefix"))
}

fn coverage_loss(round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], assignment: &[Vec<usize>], known_documents: usize) -> Tensor<1> {
    use burn::tensor::activation::log_softmax;
    let device = round.hidden.device();
    let [batch, slots, classes] = round.token_logits[0].dims();
    let mut owners = Vec::new();
    let mut targets = Vec::new();
    let mut ranges = Vec::new();
    for ((document, document_targets), queries) in documents.iter().zip(gold).zip(assignment) {
        if document_targets.is_empty() { continue; }
        let first = targets.len();
        for (target, &query) in document_targets.iter().zip(queries) {
            owners.push((document.row * slots + document.queries.start + query) as i32);
            targets.push(target);
        }
        ranges.push((first..targets.len(), document_targets.len()));
    }
    let mut loss = Tensor::zeros([1], &device);
    if targets.is_empty() { return loss; }
    let count = targets.len();
    let indices = Tensor::<1, Int>::from_data(TensorData::new(owners, [count]), &device);
    let mut fields = Vec::with_capacity(4);
    for field in 0..4 {
        let mut excluded = vec![true; count * classes];
        for (index, target) in targets.iter().enumerate() {
            for alternative in &target.alternatives {
                excluded[index * classes + alternative.tokens[field + 1]] = false;
            }
        }
        // Gathering once avoids one full source-shaped slice adjoint per gold
        // tuple. Repeated boundary aliases still count only once, as before.
        let logits = round.token_logits[field].clone()
            .reshape([batch * slots, classes]).select(0, indices.clone());
        let values = log_softmax(logits, 1).mask_fill(Tensor::<2, Bool>::from_data(
            TensorData::new(excluded, [count, classes]), &device), f32::NEG_INFINITY);
        let maximum = values.clone().detach().max_dim(1);
        fields.push((values - maximum.clone()).exp().sum_dim(1).log() + maximum);
    }
    let values = Tensor::cat(fields, 1);
    for (range, targets) in ranges {
        // FP32 regrouping is limited to independent target/field scalar sums;
        // softmax and each boundary-alias union retain the same mathematical loss.
        loss = loss - values.clone().slice([range]).sum()
            * (ROUND_WEIGHT / (4 * targets * known_documents.max(1)) as f64);
    }
    loss
}

fn tuple_ranking_loss(round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], assignment: &[Vec<usize>], slots: usize, no_relation: usize,
    known_documents: usize) -> Tensor<1> {
    use burn::tensor::activation::softplus;
    let device = round.hidden.device();
    let mut positive = RawEvents::default();
    let mut empty = RawEvents::default();
    let mut ranges = Vec::new();
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignment) {
        if targets.is_empty() { continue; }
        let first = positive.group_count;
        for (target, &query) in targets.iter().zip(queries) {
            let owner = document.row * slots + document.queries.start + query;
            positive.push(owner, &target.alternatives, false);
            empty.push(owner, &[RawAlternative { tokens: [no_relation, 0, 0, 0, 0], bytes: [0; 4] }], true);
        }
        ranges.push((first..positive.group_count, targets.len()));
    }
    let mut loss = Tensor::zeros([1], &device);
    if ranges.is_empty() { return loss; }
    // Keep canonical EMPTY separate so its cached-message shortcut remains
    // available. Independent documents share the two event passes, while their
    // sums and normalization retain the original document order.
    let positive_nll = round.raw_event_nll(&positive.tensors(&device), &positive.bytes);
    let empty_nll = round.raw_event_nll(&empty.tensors(&device), &empty.bytes);
    let values = softplus(positive_nll - empty_nll, 1.0);
    for (range, targets) in ranges {
        loss = loss + values.clone().slice([range]).sum()
            * (ROUND_WEIGHT / (targets * known_documents.max(1)) as f64);
    }
    loss
}

/// Each head graph is consumed immediately; encoder output adjoints are accumulated detached.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32,
    device: &Device) -> Result<JointObjective, String> {
    let objective_phase=profile::phase("objective",||device.clone());
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids,
        [physical.placement.len(), physical.tokens]), device);
    let encoded={let _phase=profile::phase("encoder",||device.clone());model.encode(&input,&layout)};
    let counts = physical.placement.iter().map(|row| row.iter().map(|&index|
        triplet_slot_count(&examples[index])).collect::<Vec<_>>()).collect::<Vec<_>>();
    let plan = SlotPlan::queries(&layout.host, &counts).map_err(|error| error.to_string())?
        .with_slot_padding(physical.slots_per_row);
    let mut result=rollout(model, config, examples, physical, step, rng_seed, occurrence_offset,
        layout, plan, encoded, tokens, GradientLifecycle::Streaming)?;
    if let Some(timer)=objective_phase {result.timing=timer.finish();}
    Ok(result)
}

/// The production rollout; the test oracle changes only graph lifetime, never any loss or transition.
#[allow(clippy::too_many_arguments)]
fn rollout(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample],
    physical: &PlannedMicrobatch, step: usize, rng_seed: u64, occurrence_offset: usize,
    layout: BatchLayout, plan: SlotPlan, encoded: dre_encoder::EncoderOutput, tokens: usize,
    lifecycle: GradientLifecycle) -> Result<JointObjective, String> {
    let device = &encoded.h_final.device();
    let streaming = lifecycle.streaming();
    let mut result = JointObjective::zero(device, tokens);
    let mut documents = Vec::new();
    for (row, indices) in physical.placement.iter().enumerate() {
        let mut query_counts = vec![0; indices.len()];
        for slot in &plan.rows()[row] { query_counts[slot.document] += 1; }
        let (mut first_token, mut first_query) = (0, 0);
        for (document, &example) in indices.iter().enumerate() {
            let end_query = first_query + query_counts[document];
            documents.push(Document { example, row, document, first_token, queries: first_query..end_query });
            first_query = end_query;
            first_token += examples[example].tokenized.len();
        }
    }
    let slots = plan.tensors(device);
    let offsets = documents.iter().map(|document| examples[document.example].tokenized.tokens().iter()
        .map(|token| (token.raw.start(), token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let sources = documents.iter().zip(&offsets).map(|(document, offsets)| SourcePointerDocument {
        row: document.row, document: document.document, first_token: document.first_token,
        text: &examples[document.example].record.text, token_offsets: offsets,
    }).collect::<Vec<_>>();
    let byte_classes = dre_relations::source_byte_bucket(offsets.iter().flatten()
        .map(|&(start, end)| end - start + 1).max().unwrap_or(1));
    result.byte_classes=byte_classes;
    let schemas = documents.iter().map(|document| (document.row, document.document,
        examples[document.example].output_schema.as_str())).collect::<Vec<_>>();
    let domains = crate::schema_domain::relation_domains(config, &plan, &schemas, device)?;
    let mut state = model.denoiser.initial_state(&plan, config.no_relation_label());
    for document in &documents {
        state.document_keys[document.row][document.document] = source_key(&examples[document.example],
            step, occurrence_offset + document.example, rng_seed);
    }
    let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
    let train_source = device.is_autodiff() && !config.train.freeze_encoder;
    let mut early_adjoint = (train_source && streaming).then(|| Tensor::zeros(encoded.h_early.dims(), device));
    let mut final_adjoint = (train_source && streaming).then(|| Tensor::zeros(encoded.h_final.dims(), device));
    // H2 source transforms and all-source interval priors are computed exactly once.
    // Their attached graph survives only for one final output-adjoint surrogate backward.
    let prior_source = if streaming { encoded.h_final.clone().detach() } else { encoded.h_final.clone() };
    let prior_source = if train_source && streaming { prior_source.require_grad() } else { prior_source };
    let (source_prior,token_priors)={
        let _phase=profile::phase("source_prior",||device.clone());
        let source_prior=model.prepare_source_prior(prior_source.clone(),&layout);
        let token_priors=model.source_token_priors(&source_prior,&layout);
        (source_prior,token_priors)
    };
    let mut token_prior_adjoint: [Option<Tensor<2>>; 4] = std::array::from_fn(|_| None);
    let mut h2_source_adjoint: Option<Tensor<3>> = None;
    let mut assignments = None;
    let mut gold = None;
    let mut target_events = None;
    let normalization_documents = examples.len().max(1);
    let supervised = documents.iter().any(|document| source_has_known_targets(&examples[document.example]));
    let mut relation_gold_labels: Option<Vec<Option<usize>>> = None;
    let mut retained_loss: Option<Tensor<1>> = None;
    let mut metric_values = vec![0.0f32; JOINT_METRIC_VALUES];
    for round_index in 0..ROUNDS {
        let _round_context=profile::phase_scope(None,Some(round_index+1));
        let round_phase=profile::phase("round",||device.clone());
        let prepare_phase=profile::phase("round.prepare",||device.clone());
        if let Some(labels) = &relation_gold_labels { state.set_relation_gold(labels, rng_seed)?; }
        let early = if streaming { encoded.h_early.clone().detach() } else { encoded.h_early.clone() };
        let final_ = if streaming { encoded.h_final.clone().detach() } else { encoded.h_final.clone() };
        let early = if train_source && streaming { early.require_grad() } else { early };
        let final_ = if train_source && streaming { final_.require_grad() } else { final_ };
        let mut cache = model.denoiser.prepare(early.clone(), final_.clone(), &layout);
        let prior_leaves = token_priors.each_ref().map(|value| {
            let value = if streaming { value.clone().detach() } else { value.clone() };
            if device.is_autodiff() && streaming { value.require_grad() } else { value }
        });
        let h2_source = if streaming { source_prior.cache.source.clone().detach() } else { source_prior.cache.source.clone() };
        let h2_source = if device.is_autodiff() && streaming { h2_source.require_grad() } else { h2_source };
        cache.token_priors = Some(prior_leaves.clone());
        cache.span_prior = Some((model.mention_head.clone(),
            dre_relations::span_prior::SpanPriorCache::from_source(h2_source.clone(), &layout)));
        let context = SourcePointerContext::new_padded(&plan, final_.clone(), &sources,
            model.denoiser.pointer_head.none.val(), byte_classes)?;
        drop(prepare_phase);
        let round={let _phase=profile::phase("round.denoiser",||device.clone());
            model.denoiser.round(&plan,&slots,&cache,&context,&domains,&state,None)?};
        if round_index == 0 {
            let _phase=profile::phase("round.matching",||device.clone());
            let targets = documents.iter().map(|document|
                gold_triplets(&examples[document.example], config, &context, document)).collect::<Result<Vec<_>, _>>()?;
            let matched = matching(&round, &documents, &targets, plan.slots_per_row())?;
            let events = assigned_events(&documents, &targets, &matched,
                examples, plan.slots_per_row(), config.no_relation_label());
            relation_gold_labels = Some(training_relation_labels(&documents, &targets, &matched,
                plan.batch(), plan.slots_per_row(), step, occurrence_offset));
            target_events = Some(events);
            assignments = Some(matched);
            gold = Some(targets);
        }
        let events = target_events.as_ref().expect("initial round targets");
        let gold = gold.as_ref().expect("initial gold");
        let assignment = assignments.as_ref().expect("initial matching");
        // Gold relation evidence is an explicit training mode; draws and neural records remain model-only.
        let draws={let _phase=profile::phase("round.advance",||device.clone());
            model.denoiser.advance(&round,&context,&mut state,rng_seed,round_index)?};
        let nll={let _phase=profile::phase("round.document_loss",||device.clone());
            document_event_loss(&round,events,&documents,normalization_documents,
                config.train.pointer_loss_weight,config.train.empty_loss_weight)};
        let negative={let _phase=profile::phase("round.negative_loss",||device.clone());
            partial_negative_tuple_loss(&round,&state,&context,&documents,assignment,
                &events.positive_normalizers,examples,config,plan.slots_per_row(),normalization_documents)};
        let coverage={let _phase=profile::phase("round.coverage_loss",||device.clone());
            coverage_loss(&round,&documents,gold,assignment,normalization_documents)}
            *config.train.span_coverage_loss_weight;
        let ranking={let _phase=profile::phase("round.tuple_ranking_loss",||device.clone());
            tuple_ranking_loss(&round,&documents,gold,assignment,plan.slots_per_row(),
                config.no_relation_label(),normalization_documents)}*config.train.tuple_ranking_loss_weight;
        let evidence={let _phase=profile::phase("round.evidence_loss",||device.clone());
            evidence_loss(model,config,&cache,&context,&round,&documents,gold,
                assignment,normalization_documents)}*config.train.evidence_loss_weight;
        let (entity,duplicate,_,_)={let _phase=profile::phase("round.terminal_losses",||device.clone());
            terminal_auxiliaries(model,config,examples,&documents,&context,&round,&state,normalization_documents)?};
        let entity = entity * config.train.alias_loss_weight;
        let duplicate = duplicate * config.train.duplicate_loss_weight;
        let loss = nll.clone() + negative.clone() + coverage.clone() + ranking.clone() + entity.clone()
            + duplicate.clone() + evidence.clone();
        let metrics_phase=profile::phase("round.metrics_readback",||device.clone());
        let values = host(Tensor::cat(vec![loss.clone().inner(), nll.clone().inner(), coverage.clone().inner(),
            ranking.clone().inner(), negative.clone().inner(), entity.clone().inner(), duplicate.clone().inner(), evidence.clone().inner()], 0));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("non-finite triplet objective at round {}: {values:?}", round_index + 1));
        }
        result.total = result.total + loss.clone().detach();
        let metric = &mut metric_values[round_index * JOINT_METRIC_WIDTH..(round_index + 1) * JOINT_METRIC_WIDTH];
        metric[..11].copy_from_slice(&[values[1], events.constrained_slots() as f32, draws.invalid_draws as f32,
            draws.total_draws as f32, values[2], values[3], values[4], values[5], values[6], values[7], plan.slot_count() as f32]);
        let valid = slots.slot_valid.clone().inner().unsqueeze_dim::<3>(2);
        let means=feedback_metric_means(&round,valid,plan.slot_count());
        let mut first=0;
        for (offset,fields) in [(11,9),(21,9),(30,1)] {
            metric[offset..offset+fields].copy_from_slice(&means[first..first+fields]);first+=fields;
        }
        metric[20] = draws.probability_clamps as f32;
        drop(metrics_phase);
        if device.is_autodiff() && supervised && loss.is_tracked() && !streaming {
            retained_loss = Some(match retained_loss.take() { Some(previous) => previous + loss, None => loss });
        } else if device.is_autodiff() && supervised && loss.is_tracked() {
            let _phase=profile::phase("round.backward",||device.clone());
            let gradients = loss.backward();
            for field in 0..4 {
                if let Some(gradient) = prior_leaves[field].grad(&gradients) {
                    let gradient = gradient.detach();
                    token_prior_adjoint[field] = Some(match token_prior_adjoint[field].take() {
                        Some(previous) => previous + gradient, None => gradient,
                    });
                }
            }
            if let Some(gradient) = h2_source.grad(&gradients) {
                let gradient = gradient.detach();
                h2_source_adjoint = Some(match h2_source_adjoint.take() {
                    Some(previous) => previous + gradient, None => gradient,
                });
            }
            if train_source {
                if let Some(gradient) = early.grad(&gradients) {
                    let adjoint = early_adjoint.as_mut().expect("trainable early source");
                    *adjoint = adjoint.clone() + gradient.detach();
                }
                if let Some(gradient) = final_.grad(&gradients) {
                    let adjoint = final_adjoint.as_mut().expect("trainable final source");
                    *adjoint = adjoint.clone() + gradient.detach();
                }
            }
            accumulator.accumulate(model, GradientsParams::from_grads(gradients, model));
        }
        if let Some(timer)=round_phase {result.round_wall_seconds[round_index]=timer.finish().wall_seconds;}
        profile::phase_values("round_metrics",metric);
        // round/cache/context and all attached head activations die at this boundary.
    }
    if device.is_autodiff() && supervised && streaming {
        let prior_phase=profile::phase("prior.backward",||device.clone());
        let mut prior_surrogate: Option<Tensor<1>> = None;
        for (prior, adjoint) in token_priors.iter().zip(token_prior_adjoint) {
            if let Some(adjoint) = adjoint {
                let term = (prior.clone() * adjoint).sum();
                prior_surrogate = Some(match prior_surrogate.take() {
                    Some(previous) => previous + term, None => term,
                });
            }
        }
        if let Some(adjoint) = h2_source_adjoint {
            let term = (source_prior.cache.source.clone() * adjoint).sum();
            prior_surrogate = Some(match prior_surrogate.take() {
                Some(previous) => previous + term, None => term,
            });
        }
        if let Some(surrogate) = prior_surrogate.filter(|value| value.is_tracked()) {
            let gradients = surrogate.backward();
            if train_source {
                if let Some(gradient) = prior_source.grad(&gradients) {
                    let adjoint = final_adjoint.as_mut().expect("trainable prior source");
                    *adjoint = adjoint.clone() + gradient.detach();
                }
            }
            accumulator.accumulate(model, GradientsParams::from_grads(gradients, model));
        }
        drop(prior_phase);
        if let (Some(early_adjoint), Some(final_adjoint)) = (early_adjoint, final_adjoint) {
            let _phase=profile::phase("encoder.backward",||device.clone());
            #[cfg(test)]
            { result.source_adjoints = Some([early_adjoint.clone(), final_adjoint.clone()]); }
            let surrogate = (encoded.h_early.clone() * early_adjoint).sum()
                + (encoded.h_final.clone() * final_adjoint).sum();
            if surrogate.is_tracked() {
                accumulator.accumulate(model, GradientsParams::from_grads(surrogate.backward(), model));
            }
        }
        result.gradients = Some(accumulator.grads());
    }
    #[cfg(test)]
    if !streaming {
        if let Some(loss) = retained_loss {
            let _phase=profile::phase("retained_oracle.backward",||device.clone());
            let gradients = loss.backward();
            if train_source {
                result.source_adjoints = match (encoded.h_early.grad(&gradients), encoded.h_final.grad(&gradients)) {
                    (Some(early), Some(final_)) => Some([early.detach(), final_.detach()]),
                    _ => None,
                };
            }
            result.gradients = Some(GradientsParams::from_grads(gradients, model));
        }
    }
    result.joint_round_metrics = Tensor::from_data(TensorData::new(metric_values,
        [JOINT_METRIC_ROUNDS, JOINT_METRIC_WIDTH]), device);
    result.slots = plan.slot_count();
    Ok(result)
}


type AuxiliaryLosses = (Tensor<1>, Tensor<1>, [usize; 2], [usize; 2]);
fn terminal_link_mentions(record:&crate::data::Record,document:&Document,context:&SourcePointerContext,
    mentions:BTreeSet<(usize,usize)>)
    ->Result<(Vec<dre_relations::same_entity::LinkMention>,Vec<Option<usize>>),String>{
    use dre_relations::same_entity::LinkMention;
    let mut linked=Vec::with_capacity(mentions.len());let mut entity_ids=Vec::with_capacity(mentions.len());
    if mentions.is_empty(){return Ok((linked,entity_ids));}
    let identities=super::head_targets::linker_identities(record);
    for span in mentions{
        let Some(entity)=super::head_targets::entity_identity(record,std::iter::once(span)).known() else{continue;};
        let covers=context.token_offsets[document.row].iter().flatten()
            .filter(|token|token.document==document.document).map(|token|(token.start,token.end));
        let mention=LinkMention::from_raw_span(document.row,document.document,document.first_token,&record.text,covers,span)
            .ok_or_else(||format!("terminal mention {}..{} has no overlapping source token or valid raw span",span.0,span.1))?;
        linked.push(mention);entity_ids.push(Some(identities[entity]));
    }
    Ok((linked,entity_ids))
}


/// Aliases and duplicate representatives are supervised after complete tuple prediction only.
fn terminal_auxiliaries(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], documents: &[Document], context: &SourcePointerContext,
    round: &dre_relations::triplet_head::TripletRound,
    state: &dre_relations::triplet_head::TripletEpisode, known_documents: usize) -> Result<AuxiliaryLosses, String> {
    use dre_relations::same_entity::{LinkBatch, link_targets};
    use dre_relations::duplicate_fact::{FactLocation, GoldTriple, duplicate_geometry, duplicate_targets, within_document_fact_pairs};
    use dre_relations::triplet::TripletValue;
    let device = context.h_final.device();
    let mut entity_loss = Tensor::zeros([1], &device);
    let mut duplicate_loss = Tensor::zeros([1], &device);
    let (mut counts, mut positive) = ([0; 2], [0; 2]);
    let slots = round.hidden.dims()[1];
    let relation_probabilities = duplicate_relation_probabilities(round);
    for document in documents {
        let example = &examples[document.example];
        let mut mentions = BTreeSet::new();
        let mut locations = Vec::new();
        let mut identities = Vec::new();
        let mut rows = Vec::new();
        for query in document.queries.clone() {
            let Some(candidate) = &state.chosen[document.row * slots + query] else { continue; };
            let TripletValue::Fact { subject, relation, object } = candidate.value else { continue; };
            for span in [subject, object] {
                mentions.insert((span.start, span.end));
            }
            let target = super::head_targets::fact_target(&example.record, config, &example.output_schema,
                relation, Some((subject.start, subject.end)), Some((object.start, object.end)), None);
            let Some(gold) = target.gold else { continue; };
            identities.push(Some(GoldTriple { document: 0, subject: gold.subject,
                object: gold.object, relation: gold.label }));
            locations.push(FactLocation { document: 0, subject: (subject.start, subject.end), object: (object.start, object.end),
                relation, document_bytes: example.record.text.len(), source_index: query });
            rows.push((document.row, query, candidate.tokens));
        }
        let (mentions,entity_ids)=terminal_link_mentions(&example.record,document,context,mentions)?;
        let links = LinkBatch::within_documents(mentions).map_err(|error| error.to_string())?;
        let targets = link_targets(&links, &entity_ids);
        let entity={let _phase=profile::phase("round.same_entity",||device.clone());
            model.same_entity_linker.training_loss(context.h_final.clone(),&links,None,&targets)};
        counts[1] += entity.known_pairs; positive[1] += entity.positive_pairs;
        entity_loss = entity_loss + entity.loss * (ROUND_WEIGHT / known_documents.max(1) as f64);
        if rows.is_empty() { continue; }
        let pairs = within_document_fact_pairs(&locations);
        let targets = duplicate_targets(&identities, &pairs);
        counts[0] += targets.weights.iter().filter(|&&weight| weight > 0.0).count();
        positive[0] += targets.labels.iter().zip(&targets.weights).filter(|&(&label, &weight)| label > 0.0 && weight > 0.0).count();
        if !targets.weights.iter().any(|&weight| weight > 0.0) { continue; }
        let base = detached_duplicate_base(context.h_final.clone(), round.hidden.clone(),
            &rows, duplicate_relation_rows(&relation_probabilities, &rows));
        // The detector streams hidden features in its existing bounded pair tiles.
        let indices = |side: bool| Tensor::<1, Int>::from_data(TensorData::new(pairs.iter()
            .map(|&(left, right)| if side { right as i32 } else { left as i32 }).collect::<Vec<_>>(), [pairs.len()]), &device);
        let duplicate={let _phase=profile::phase("round.duplicate_detector",||device.clone());
            model.duplicate_fact_detector.loss(base,indices(false),indices(true),
                duplicate_geometry(&locations,&pairs,&device),&targets)};
        duplicate_loss=duplicate_loss+duplicate*(ROUND_WEIGHT/known_documents.max(1) as f64);
    }
    Ok((entity_loss, duplicate_loss, counts, positive))
}

fn duplicate_relation_probabilities(round: &dre_relations::triplet_head::TripletRound) -> Tensor<3> {
    round.prepared_decisions()
        .conditional_log_marginals(false).0.exp().detach()
}

fn duplicate_relation_rows(probabilities: &Tensor<3>, rows: &[(usize, usize, [usize; 4])]) -> Tensor<2> {
    let [batch, slots, labels] = probabilities.dims();
    let indices = Tensor::<1, Int>::from_data(TensorData::new(
        rows.iter().map(|&(row, query, _)| (row * slots + query) as i32).collect::<Vec<_>>(),
        [rows.len()]), &probabilities.device());
    probabilities.clone().reshape([batch * slots, labels]).select(0, indices)
}

fn detached_duplicate_base(source: Tensor<3>, hidden: Tensor<3>,
    rows: &[(usize, usize, [usize; 4])], probabilities: Tensor<2>) -> Tensor<2> {
    let training = hidden.device().is_autodiff();
    // Duplicate supervision deliberately has no source/head adjoint. Construct
    // its features on the inner backend rather than recording then discarding
    // the entire per-candidate pooling graph at the completed-base boundary.
    let base = crate::extract::terminal_duplicate_base(source.inner(), hidden.inner(),
        rows, probabilities.inner());
    if training { base.autodiff().detach() } else { base }
}


#[allow(clippy::too_many_arguments)]
fn evidence_loss(model: &RelationExtractor, config: &RelationExtractorConfig,
    cache: &dre_relations::triplet_head::TripletSourceCache, context: &SourcePointerContext,
    round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], assignment: &[Vec<usize>], known_documents: usize) -> Tensor<1> {
    use dre_relations::triplet::{TripletCandidate, TripletValue, RawSpan};
    use dre_relations::pointer::PointerEndpoint;
    use burn::tensor::activation::log_softmax;
    let [batch, slots, _] = round.hidden.dims();
    let device = round.hidden.device();
    let mut candidates = vec![None; batch * slots];
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignment) {
        for (target, &query) in targets.iter().zip(queries) {
            if target.evidence.is_empty() { continue; }
            let alternative = &target.alternatives[0];
            let endpoints: [PointerEndpoint; 4] = std::array::from_fn(|field| PointerEndpoint {
                token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field] });
            let raw = endpoints.map(|endpoint| context.raw_offset(document.row, endpoint).expect("grounded gold"));
            candidates[document.row * slots + document.queries.start + query] = Some(TripletCandidate {
                value: TripletValue::Fact { subject: RawSpan { start: raw[0], end: raw[1] },
                    relation: target.label, object: RawSpan { start: raw[2], end: raw[3] } },
                tokens: endpoints.map(|endpoint| endpoint.token), byte_offsets: alternative.bytes, probability: 1.0,
            });
        }
    }
    if candidates.iter().all(Option::is_none) { return Tensor::zeros([1], &device); }
    let (start, end) = model.denoiser.evidence_for_candidates(cache, context, round, &candidates, config.no_relation_label());
    let (start, end) = (log_softmax(start, 2), log_softmax(end, 2));
    let mut loss = Tensor::zeros([1], &device);
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignment) {
        let count = targets.iter().filter(|target| !target.evidence.is_empty()).count();
        if count == 0 { continue; }
        for (target, &query) in targets.iter().zip(queries) {
            if target.evidence.is_empty() { continue; }
            let query = document.queries.start + query;
            let alternatives = target.evidence.iter().map(|&(a,b)| {
                start.clone().slice([document.row..document.row + 1, query..query + 1, a..a + 1]).reshape([1])
                    + end.clone().slice([document.row..document.row + 1, query..query + 1, b..b + 1]).reshape([1])
            }).collect::<Vec<_>>();
            loss = loss - log_union(Tensor::cat(alternatives, 0))
                * (ROUND_WEIGHT / (count * known_documents.max(1)) as f64);
        }
    }
    loss
}

#[cfg(test)]
#[path = "production_triplet_tests.rs"]
mod tests;

/// Source-known partial annotations supervise the complement of a sampled wrong raw tuple.
/// This never invents an EMPTY target or excludes a different/unrated positive tuple.
#[allow(clippy::too_many_arguments)]
fn partial_negative_tuple_loss(round: &dre_relations::triplet_head::TripletRound,
    state: &dre_relations::triplet_head::TripletEpisode, context: &SourcePointerContext,
    documents: &[Document], assignments: &[Vec<usize>], normalizers: &[usize],
    examples: &[ProductionExample], config: &RelationExtractorConfig, slots: usize,
    logical_documents: usize) -> Tensor<1> {
    use dre_relations::triplet::TripletValue;
    let device = round.hidden.device();
    let mut loss = Tensor::zeros([1], &device);
    for ((document, assignment), &normalizer) in documents.iter().zip(assignments).zip(normalizers) {
        let example = &examples[document.example];
        if unmatched_empty_known(&example.record.source) { continue; }
        let matched = assignment.iter().copied().collect::<BTreeSet<_>>();
        let mut events = RawEvents::default();
        for (local, query) in document.queries.clone().enumerate() {
            if matched.contains(&local) { continue; }
            let owner = document.row * slots + query;
            let Some(candidate) = &state.chosen[owner] else { continue; };
            let TripletValue::Fact { subject, relation, object } = candidate.value else { continue; };
            if super::head_targets::fact_target(&example.record, config, &example.output_schema, relation,
                Some((subject.start, subject.end)), Some((object.start, object.end)), None).value != Some(false) {
                continue;
            }
            let subjects = context.span_endpoints(document.row, document.document, subject.start, subject.end);
            let objects = context.span_endpoints(document.row, document.document, object.start, object.end);
            let mut alternatives = BTreeSet::new();
            for subject in &subjects { for object in &objects {
                let endpoints = [subject[0], subject[1], object[0], object[1]];
                alternatives.insert(RawAlternative { tokens: [relation, endpoints[0].token,
                    endpoints[1].token, endpoints[2].token, endpoints[3].token],
                    bytes: endpoints.map(|endpoint| endpoint.byte_offset) });
            }}
            if !alternatives.is_empty() {
                events.push(owner, &alternatives.into_iter().collect::<Vec<_>>(), false);
            }
        }
        if events.group_count > 0 {
            let nll = round.raw_event_nll(&events.tensors(&device), &events.bytes);
            loss = loss + tuple_complement_nll(nll).sum()
                * (ROUND_WEIGHT / (normalizer * logical_documents.max(1)) as f64);
        }
    }
    loss
}

fn tuple_complement_nll(tuple_nll: Tensor<1>) -> Tensor<1> {
    // Burn lacks expm1. For small x, 1-exp(-x)=2*tanh(x/2)/(1+tanh(x/2))
    // evaluates log1mexp without subtracting two nearly equal floating-point numbers.
    let small = tuple_nll.clone().lower_equal_elem(std::f64::consts::LN_2);
    let half = tuple_nll.clone().mask_fill(small.clone().bool_not(), std::f64::consts::LN_2) * 0.5;
    let tangent = half.tanh();
    let near = tangent.clone().log().neg() + tangent.log1p() - std::f64::consts::LN_2;
    let far = tuple_nll.mask_fill(small.clone(), std::f64::consts::LN_2).neg().exp().neg().log1p().neg();
    far.mask_where(small, near)
}
