//! Ten-round full-domain triplet supervision with detached recurrence.
//!
//! Assignment is computed once from complete raw-event likelihoods. Unknown source
//! annotations never become EMPTY labels, and retained feedback never defines a target domain.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::joint_circuit::JointGoldEvents;
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
use dre_relations::triplet::match_triplet_costs;

const ROUNDS: usize = 10;
const ROUND_WEIGHT: f64 = 1.0 / ROUNDS as f64;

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
}

impl RawEvents {
    fn push(&mut self, owner: usize, alternatives: &[RawAlternative], empty: bool) {
        assert!(!alternatives.is_empty());
        let mut tokens = BTreeMap::<[usize; 5], BTreeSet<[usize; 4]>>::new();
        for alternative in alternatives {
            let key = if empty { [alternative.tokens[0], 0, 0, 0, 0] } else { alternative.tokens };
            tokens.entry(key).or_default().insert(if empty { [0; 4] } else { alternative.bytes });
        }
        for (values, bytes) in tokens {
            self.owners.push(owner as i64);
            self.values.extend(values.map(|value| value as i64));
            self.groups.push(self.group_count as i64);
            self.bytes.push(if empty { Vec::new() } else { bytes.into_iter().collect() });
        }
        self.known.extend(if empty { [true, false, false, false, false] } else { [true; 5] });
        self.group_count += 1;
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

fn assigned_events(documents: &[Document], gold: &[Vec<GoldTriplet>], assignments: &[Vec<usize>],
    examples: &[ProductionExample], slots: usize, no_relation: usize) -> (RawEvents, Vec<usize>) {
    let mut events = RawEvents::default();
    let mut known = Vec::with_capacity(documents.len());
    for ((document, gold), assignment) in documents.iter().zip(gold).zip(assignments) {
        let matched = assignment.iter().copied().collect::<BTreeSet<_>>();
        for (target, &query) in gold.iter().zip(assignment) {
            events.push(document.row * slots + document.queries.start + query, &target.alternatives, false);
        }
        let exhaustive = unmatched_empty_known(&examples[document.example].record.source);
        if exhaustive {
            for query in 0..document.queries.len() {
                if !matched.contains(&query) {
                    events.push(document.row * slots + document.queries.start + query,
                        &[RawAlternative { tokens: [no_relation, 0, 0, 0, 0], bytes: [0; 4] }], true);
                }
            }
        }
        known.push(if exhaustive { document.queries.len() } else {
            gold.len().max(usize::from(!examples[document.example].record.relations.is_empty()))
        });
    }
    (events, known)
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

fn matching(round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], slots: usize, device: &Device) -> Result<Vec<Vec<usize>>, String> {
    let mut result = Vec::with_capacity(documents.len());
    for (document, targets) in documents.iter().zip(gold) {
        let mut costs = vec![vec![0.0; document.queries.len()]; targets.len()];
        // Indexed circuit messages reuse transitions for all candidate events.
        for (target_index, target) in targets.iter().enumerate() {
            for first in (0..document.queries.len()).step_by(64) {
                let end = (first + 64).min(document.queries.len());
                let mut events = RawEvents::default();
                for query in first..end {
                    events.push(document.row * slots + document.queries.start + query, &target.alternatives, false);
                }
                let values = host(round.raw_event_nll(&events.tensors(device), &events.bytes).inner());
                for (query, value) in (first..end).zip(values) { costs[target_index][query] = f64::from(value); }
            }
        }
        result.push(match_complete_costs(&costs)?);
    }
    Ok(result)
}

fn logical_known_documents(examples: &[ProductionExample], _config: &RelationExtractorConfig) -> usize {
    examples.iter().filter(|example| source_has_known_targets(example)).count()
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
    let mut loss = Tensor::zeros([1], &device);
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignment) {
        if targets.is_empty() { continue; }
        let mut value = Tensor::zeros([1], &device);
        for (target, &query) in targets.iter().zip(queries) {
            for field in 0..4 {
                let values = target.alternatives.iter().map(|event| event.tokens[field + 1] as i32)
                    .collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
                let count = values.len();
                let indices = Tensor::<1, Int>::from_data(TensorData::new(values, [count]), &device);
                let logits = round.token_logits[field].clone()
                    .slice([document.row..document.row + 1, document.queries.start + query..document.queries.start + query + 1]);
                value = value - log_union(log_softmax(logits, 2).select(2, indices).flatten::<1>(0, 2));
            }
        }
        loss = loss + value * (ROUND_WEIGHT / (4 * targets.len() * known_documents.max(1)) as f64);
    }
    loss
}

fn tuple_ranking_loss(round: &dre_relations::triplet_head::TripletRound, documents: &[Document],
    gold: &[Vec<GoldTriplet>], assignment: &[Vec<usize>], slots: usize, no_relation: usize,
    known_documents: usize) -> Tensor<1> {
    use burn::tensor::activation::softplus;
    let device = round.hidden.device();
    let mut loss = Tensor::zeros([1], &device);
    for ((document, targets), queries) in documents.iter().zip(gold).zip(assignment) {
        if targets.is_empty() { continue; }
        let mut positive = RawEvents::default();
        let mut empty = RawEvents::default();
        for (target, &query) in targets.iter().zip(queries) {
            let owner = document.row * slots + document.queries.start + query;
            positive.push(owner, &target.alternatives, false);
            empty.push(owner, &[RawAlternative { tokens: [no_relation, 0, 0, 0, 0], bytes: [0; 4] }], true);
        }
        let positive_nll = round.raw_event_nll(&positive.tensors(&device), &positive.bytes);
        let empty_nll = round.raw_event_nll(&empty.tensors(&device), &empty.bytes);
        loss = loss + softplus(positive_nll - empty_nll, 1.0).sum()
            * (ROUND_WEIGHT / (targets.len() * known_documents.max(1)) as f64);
    }
    loss
}

/// Each head graph is consumed immediately; encoder output adjoints are accumulated detached.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, step: usize, rng_seed: u64,
    _consumed_tokens: u64, occurrence_offset: usize, pad: u32, _logical_documents: usize,
    device: &Device) -> Result<JointObjective, String> {
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids,
        [physical.placement.len(), physical.tokens]), device);
    let encoded = model.encode(&input, &layout);
    let mut result = JointObjective::zero(device, tokens);
    let mut documents = Vec::new();
    let mut counts = Vec::new();
    for (row, indices) in physical.placement.iter().enumerate() {
        let (mut first_token, mut first_query) = (0, 0);
        let mut row_counts = Vec::new();
        for (document, &example) in indices.iter().enumerate() {
            let count = phase2_slot_count(&examples[example], config, step, rng_seed);
            documents.push(Document { example, row, document, first_token, queries: first_query..first_query + count });
            row_counts.push(count);
            first_token += examples[example].tokenized.len();
            first_query += count;
        }
        counts.push(row_counts);
    }
    let plan = SlotPlan::queries(&layout.host, &counts).map_err(|error| error.to_string())?
        .with_slot_padding(physical.slots_per_row);
    let slots = plan.tensors(device);
    let offsets = documents.iter().map(|document| examples[document.example].tokenized.tokens().iter()
        .map(|token| (token.raw.start(), token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let sources = documents.iter().zip(&offsets).map(|(document, offsets)| SourcePointerDocument {
        row: document.row, document: document.document, first_token: document.first_token,
        text: &examples[document.example].record.text, token_offsets: offsets,
    }).collect::<Vec<_>>();
    let byte_classes = dre_relations::source_byte_bucket(offsets.iter().flatten()
        .map(|&(start, end)| end - start + 1).max().unwrap_or(1));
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
    let mut early_adjoint = train_source.then(|| Tensor::zeros(encoded.h_early.dims(), device));
    let mut final_adjoint = train_source.then(|| Tensor::zeros(encoded.h_final.dims(), device));
    // H2 source transforms and all-source interval priors are computed exactly once.
    // Their attached graph survives only for one final output-adjoint surrogate backward.
    let prior_source = encoded.h_final.clone().detach();
    let prior_source = if train_source { prior_source.require_grad() } else { prior_source };
    let source_prior = model.prepare_source_prior(prior_source.clone(), &layout);
    let token_priors = model.source_token_priors(&source_prior, &layout);
    let mut token_prior_adjoint: [Option<Tensor<2>>; 2] = std::array::from_fn(|_| None);
    let mut h2_source_adjoint: Option<Tensor<3>> = None;
    let mut assignments = None;
    let mut gold = None;
    let mut target_events = None;
    let mut known = Vec::new();
    let known_documents = logical_known_documents(examples, config);
    let mut metric_values = vec![0.0f32; JOINT_METRIC_VALUES];
    for round_index in 0..ROUNDS {
        let early = encoded.h_early.clone().detach();
        let final_ = encoded.h_final.clone().detach();
        let early = if train_source { early.require_grad() } else { early };
        let final_ = if train_source { final_.require_grad() } else { final_ };
        let mut cache = model.denoiser.prepare(early.clone(), final_.clone(), &layout);
        let prior_leaves = token_priors.each_ref().map(|value| {
            let value = value.clone().detach();
            if device.is_autodiff() { value.require_grad() } else { value }
        });
        let h2_source = source_prior.cache.source.clone().detach();
        let h2_source = if device.is_autodiff() { h2_source.require_grad() } else { h2_source };
        cache.token_priors = Some(prior_leaves.clone());
        cache.span_prior = Some((model.mention_head.clone(),
            dre_relations::span_prior::SpanPriorCache::from_source(h2_source.clone(), &layout)));
        let context = SourcePointerContext::new_padded(&plan, final_.clone(), &sources,
            model.denoiser.pointer_head.none.val(), byte_classes)?;
        let round = model.denoiser.round(&plan, &slots, &cache, &context, &domains, &state, None)?;
        if round_index == 0 {
            let targets = documents.iter().map(|document|
                gold_triplets(&examples[document.example], config, &context, document)).collect::<Result<Vec<_>, _>>()?;
            let matched = matching(&round, &documents, &targets, plan.slots_per_row(), device)?;
            let (events, counts) = assigned_events(&documents, &targets, &matched,
                examples, plan.slots_per_row(), config.no_relation_label());
            known = counts;
            result.matched = targets.iter().map(Vec::len).sum();
            result.joint_known_queries = events.group_count;
            result.supervised = documents.iter().filter(|document|
                source_has_known_targets(&examples[document.example])).count();
            target_events = Some(events);
            assignments = Some(matched);
            gold = Some(targets);
        }
        let base_events = target_events.as_ref().expect("initial round targets");
        let gold = gold.as_ref().expect("initial gold");
        let assignment = assignments.as_ref().expect("initial matching");
        // Sampling has no access to targets. Source-known masks are loss-only readouts of its draws.
        let draws = model.denoiser.advance(&round, &context, &mut state, rng_seed, round_index)?;
        let negative_events = add_known_negative_empty(base_events, &state, &documents, assignment,
            examples, config, plan.slots_per_row());
        let events = negative_events.as_ref().unwrap_or(base_events);
        let nll = if events.group_count > 0 {
            let tensors = events.tensors(device);
            let raw = round.document_raw_event_nll(&tensors, &events.bytes);
            let weighted = if config.train.pointer_loss_weight == 1.0 { raw } else {
                let token = round.circuit.joint_event_nll(&tensors, &round.supplied);
                token.clone() + (raw - token) * config.train.pointer_loss_weight
            };
            let [batch, capacity] = weighted.dims();
            (weighted * document_weights(&documents, &known, batch, capacity, known_documents, device)).sum()
        } else { Tensor::zeros([1], device) };
        let coverage = coverage_loss(&round, &documents, gold, assignment, known_documents)
            * config.train.span_coverage_loss_weight;
        let ranking = tuple_ranking_loss(&round, &documents, gold, assignment, plan.slots_per_row(),
            config.no_relation_label(), known_documents) * config.train.tuple_ranking_loss_weight;
        let evidence = evidence_loss(model, config, &cache, &context, &round, &documents, gold,
            assignment, known_documents) * config.train.evidence_loss_weight;
        if step < config.train.uniform_remask_steps && round_index + 1 < ROUNDS {
            uniform_remask(&mut state, &documents, plan.slots_per_row(), rng_seed);
        }
        let remask = if round_index + 1 < ROUNDS && events.group_count > 0 {
            remask_ranking(model, &round, &plan, &slots, &layout, &cache, &domains, &context, &state,
                &early, &final_, &documents, events, &known, known_documents)? * config.train.remask_rank_weight
        } else { Tensor::zeros([1], device) };
        let (entity, duplicate, counts, positives) = terminal_auxiliaries(model, config, examples,
            &documents, &context, &round, &state, known_documents)?;
        let entity = entity * config.train.alias_loss_weight;
        let duplicate = duplicate * config.train.duplicate_loss_weight;
        let loss = nll.clone() + coverage.clone() + ranking.clone() + remask.clone() + entity.clone()
            + duplicate.clone() + evidence.clone();
        let values = host(Tensor::cat(vec![loss.clone().inner(), nll.clone().inner(), coverage.clone().inner(),
            ranking.clone().inner(), remask.clone().inner(), entity.clone().inner(), duplicate.clone().inner(), evidence.clone().inner()], 0));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("non-finite triplet objective at round {}: {values:?}", round_index + 1));
        }
        result.total = result.total + loss.clone().detach();
        result.joint_nll = result.joint_nll + nll.detach();
        result.pointer = result.pointer + coverage.detach();
        result.fact_output = result.fact_output + ranking.detach();
        result.energy = result.energy + remask.detach();
        result.same_entity = result.same_entity + entity.detach();
        result.duplicate_fact = result.duplicate_fact + duplicate.detach();
        result.evidence = result.evidence + evidence.detach();
        for index in 0..2 { result.head_known[index + 2] += counts[index]; result.head_positive[index + 2] += positives[index]; }
        let metric = &mut metric_values[round_index * JOINT_METRIC_WIDTH..(round_index + 1) * JOINT_METRIC_WIDTH];
        metric.copy_from_slice(&[values[1], events.group_count as f32, draws.invalid_draws as f32,
            draws.total_draws as f32, values[2], values[3], values[4], values[5], values[6], values[7], plan.slot_count() as f32]);
        if device.is_autodiff() && result.supervised > 0 && loss.is_tracked() {
            let gradients = loss.backward();
            for field in 0..2 {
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
        // round/cache/context and all attached head activations die at this boundary.
    }
    if device.is_autodiff() && result.supervised > 0 {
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
        if let (Some(early_adjoint), Some(final_adjoint)) = (early_adjoint, final_adjoint) {
            let surrogate = (encoded.h_early.clone() * early_adjoint).sum()
                + (encoded.h_final.clone() * final_adjoint).sum();
            if surrogate.is_tracked() {
                accumulator.accumulate(model, GradientsParams::from_grads(surrogate.backward(), model));
            }
        }
        result.gradients = Some(accumulator.grads());
    }
    result.joint_round_metrics = Tensor::from_data(TensorData::new(metric_values,
        [JOINT_METRIC_ROUNDS, JOINT_METRIC_WIDTH]), device);
    result.slots = plan.slot_count();
    result.proposed_documents = documents.len();
    Ok(result)
}

/// Equal-work one-call forks differ only in the next whole-slot remask set.
/// Neither fork supplies gradients or gold feedback: only observed source-known outcomes label energy.
#[allow(clippy::too_many_arguments)]
fn remask_ranking(model: &RelationExtractor, current: &dre_relations::triplet_head::TripletRound,
    plan: &SlotPlan, slots: &dre_relations::SlotTensors, layout: &BatchLayout,
    current_cache: &dre_relations::triplet_head::TripletSourceCache,
    domains: &dre_relations::joint_circuit::RelationDomains, context: &SourcePointerContext,
    state: &dre_relations::triplet_head::TripletEpisode, early: &Tensor<3>, final_: &Tensor<3>,
    documents: &[Document], events: &RawEvents, known: &[usize], known_documents: usize) -> Result<Tensor<1>, String> {
    use burn::tensor::activation::softplus;
    let device = current.hidden.device();
    let mut alternative = state.clone();
    let mut changed = vec![false; documents.len()];
    for (index, document) in documents.iter().enumerate() {
        let mut ordered = document.queries.clone().collect::<Vec<_>>();
        ordered.sort_by_key(|&query| state.logical_ids[document.row * plan.slots_per_row() + query]);
        let mask = ordered.iter().map(|&query| state.hard_visible[document.row * plan.slots_per_row() + query])
            .collect::<Vec<_>>();
        // Rotate complete logical records, never mutable physical rank.
        for (local, &query) in ordered.iter().enumerate() {
            let visible = mask[(local + 1) % mask.len()];
            alternative.hard_visible[document.row * plan.slots_per_row() + query] = visible;
            changed[index] |= visible != mask[local];
        }
    }
    if !changed.iter().zip(known).any(|(&changed, &known)| changed && known > 0) {
        return Ok(Tensor::zeros([1], &device));
    }
    let inference = model.denoiser.valid();
    let context = context.without_autodiff();
    let plain_device = context.h_final.device();
    let plain_layout = layout.without_autodiff();
    let plain_slots = slots.without_autodiff();
    let document_domains = documents.iter().map(|document| (document.row, document.document,
        domains.labels(document.row, document.queries.start).to_vec())).collect::<Vec<_>>();
    let plain_domains = dre_relations::joint_circuit::RelationDomains::new(plan, &document_domains,
        inference.labels(), state.no_relation, &plain_device)?;
    let mut cache = inference.prepare(early.clone().inner(), final_.clone().inner(), &plain_layout);
    cache.token_priors = current_cache.token_priors.as_ref()
        .map(|values| values.each_ref().map(|value| value.clone().inner()));
    cache.span_prior = current_cache.span_prior.as_ref().map(|(prior, source)| (
        prior.valid(), dre_relations::span_prior::SpanPriorCache::from_source(
            source.source.clone().inner(), &plain_layout)));
    let first = inference.round(plan, &plain_slots, &cache, &context, &plain_domains, state, None)?;
    let first_nll = host(first.document_raw_event_nll(&events.tensors(&plain_device), &events.bytes).flatten::<1>(0, 1));
    let capacity = first.circuit.log_evidence.dims()[1];
    drop(first);
    let second = inference.round(plan, &plain_slots, &cache, &context, &plain_domains, &alternative, None)?;
    let second_nll = host(second.document_raw_event_nll(&events.tensors(&plain_device), &events.bytes).flatten::<1>(0, 1));
    drop(second);
    let mut loss = Tensor::zeros([1], &device);
    for (index, document) in documents.iter().enumerate() {
        if !changed[index] || known[index] == 0 { continue; }
        let position = document.row * capacity + document.document;
        let (a, b) = (f64::from(first_nll[position]), f64::from(second_nll[position]));
        if !a.is_finite() || !b.is_finite() || (a - b).abs() <= 1e-6 { continue; }
        let mut difference = vec![0.0f32; plan.batch() * plan.slots_per_row()];
        for query in document.queries.clone() {
            let owner = document.row * plan.slots_per_row() + query;
            difference[owner] = f32::from(!state.hard_visible[owner]) - f32::from(!alternative.hard_visible[owner]);
        }
        let weights = Tensor::<2>::from_data(TensorData::new(difference,
            [plan.batch(), plan.slots_per_row()]), &device);
        let energy_difference = (current.remask_energy.clone() * weights).sum();
        let signed = energy_difference * if a < b { 1.0 } else { -1.0 };
        loss = loss + softplus(signed, 1.0) * (ROUND_WEIGHT / known_documents.max(1) as f64);
    }
    Ok(loss)
}

type AuxiliaryLosses = (Tensor<1>, Tensor<1>, [usize; 2], [usize; 2]);

/// Aliases and duplicate representatives are supervised after complete tuple prediction only.
fn terminal_auxiliaries(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], documents: &[Document], context: &SourcePointerContext,
    round: &dre_relations::triplet_head::TripletRound,
    state: &dre_relations::triplet_head::TripletEpisode, known_documents: usize) -> Result<AuxiliaryLosses, String> {
    use dre_relations::same_entity::{LinkBatch, LinkMention, link_targets};
    use dre_relations::duplicate_fact::{FactLocation, GoldTriple, duplicate_geometry, duplicate_targets, within_document_fact_pairs};
    use dre_relations::triplet::TripletValue;
    let device = context.h_final.device();
    let mut entity_loss = Tensor::zeros([1], &device);
    let mut duplicate_loss = Tensor::zeros([1], &device);
    let (mut counts, mut positive) = ([0; 2], [0; 2]);
    let slots = round.hidden.dims()[1];
    for document in documents {
        let example = &examples[document.example];
        let mut mentions = BTreeMap::new();
        let mut locations = Vec::new();
        let mut identities = Vec::new();
        let mut rows = Vec::new();
        let mut probabilities = Vec::new();
        for query in document.queries.clone() {
            let Some(candidate) = &state.chosen[document.row * slots + query] else { continue; };
            let TripletValue::Fact { subject, relation, object } = candidate.value else { continue; };
            for (role, span) in [subject, object].into_iter().enumerate() {
                mentions.entry((span.start, span.end)).or_insert_with(|| LinkMention {
                    row: document.row, document: document.document,
                    token_start: candidate.tokens[2 * role], token_end: candidate.tokens[2 * role + 1] + 1,
                    byte_start: span.start, byte_end: span.end,
                    text: example.record.text[span.start..span.end].to_owned(),
                });
            }
            let target = super::head_targets::fact_target(&example.record, config, &example.output_schema,
                relation, Some((subject.start, subject.end)), Some((object.start, object.end)), None);
            identities.push(target.gold.map(|gold| GoldTriple { document: 0, subject: gold.subject,
                object: gold.object, relation: gold.label }));
            locations.push(FactLocation { document: 0, subject: (subject.start, subject.end), object: (object.start, object.end),
                relation, document_bytes: example.record.text.len(), source_index: query });
            rows.push((document.row, query, candidate.tokens));
            probabilities.push(burn::tensor::activation::softmax(round.relation_logits.clone()
                .slice([document.row..document.row + 1, query..query + 1]), 2).reshape([1, config.ontology.labels.len()]));
        }
        let mentions = mentions.into_values().collect::<Vec<_>>();
        let entity_ids = mentions.iter().map(|mention| super::head_targets::entity_identity(&example.record,
            std::iter::once((mention.byte_start, mention.byte_end))).known()).collect::<Vec<_>>();
        let links = LinkBatch::within_documents(mentions).map_err(|error| error.to_string())?;
        let targets = link_targets(&links, &entity_ids);
        let entity = model.same_entity_linker.training_loss(context.h_final.clone(), &links, None, &targets);
        counts[1] += entity.known_pairs; positive[1] += entity.positive_pairs;
        entity_loss = entity_loss + entity.loss * (ROUND_WEIGHT / known_documents.max(1) as f64);
        if rows.is_empty() { continue; }
        let pairs = within_document_fact_pairs(&locations);
        let targets = duplicate_targets(&identities, &pairs);
        counts[0] += targets.weights.iter().filter(|&&weight| weight > 0.0).count();
        positive[0] += targets.labels.iter().zip(&targets.weights).filter(|&(&label, &weight)| label > 0.0 && weight > 0.0).count();
        if !targets.weights.iter().any(|&weight| weight > 0.0) { continue; }
        let base = crate::extract::terminal_duplicate_base(context.h_final.clone(), round.hidden.clone(),
            &rows, Tensor::cat(probabilities, 0));
        // The detector streams hidden features in its existing bounded pair tiles.
        let indices = |side: bool| Tensor::<1, Int>::from_data(TensorData::new(pairs.iter()
            .map(|&(left, right)| if side { right as i32 } else { left as i32 }).collect::<Vec<_>>(), [pairs.len()]), &device);
        duplicate_loss = duplicate_loss + model.duplicate_fact_detector.loss(base, indices(false), indices(true),
            duplicate_geometry(&locations, &pairs, &device), &targets) * (ROUND_WEIGHT / known_documents.max(1) as f64);
    }
    Ok((entity_loss, duplicate_loss, counts, positive))
}

fn uniform_remask(state: &mut dre_relations::triplet_head::TripletEpisode, documents: &[Document],
    slots: usize, seed: u64) {
    for document in documents {
        let count = dre_relations::triplet::remask_count(document.queries.len(), state.round, ROUNDS)
            .expect("episode round is within the ten-round horizon");
        let mut order = document.queries.clone().map(|query| {
            let logical = state.logical_ids[document.row * slots + query];
            (dre_relations::triplet::indexed_uniform(seed, state.document_keys[document.row][document.document],
                state.round, logical, 0, 21), logical, query)
        }).collect::<Vec<_>>();
        order.sort_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (rank, &(_, _, query)) in order.iter().enumerate() {
            state.hard_visible[document.row * slots + query] = rank >= count;
        }
    }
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

/// Only explicitly rated ordered pairs establish spare-slot negatives in a partial source.
fn add_known_negative_empty(base: &RawEvents, state: &dre_relations::triplet_head::TripletEpisode,
    documents: &[Document], assignments: &[Vec<usize>], examples: &[ProductionExample],
    config: &RelationExtractorConfig, slots: usize) -> Option<RawEvents> {
    use dre_relations::triplet::TripletValue;
    let mut negatives = Vec::new();
    for (document, assignment) in documents.iter().zip(assignments) {
        let example = &examples[document.example];
        if unmatched_empty_known(&example.record.source) { continue; }
        let matched = assignment.iter().copied().collect::<BTreeSet<_>>();
        for (local, query) in document.queries.clone().enumerate() {
            if matched.contains(&local) { continue; }
            let owner = document.row * slots + query;
            let Some(candidate) = &state.chosen[owner] else { continue; };
            let TripletValue::Fact { subject, relation, object } = candidate.value else { continue; };
            if super::head_targets::fact_target(&example.record, config, &example.output_schema, relation,
                Some((subject.start, subject.end)), Some((object.start, object.end)), None).value == Some(false) {
                negatives.push(owner);
            }
        }
    }
    if negatives.is_empty() { return None; }
    let mut result = base.clone();
    for owner in negatives {
        result.push(owner, &[RawAlternative { tokens: [config.no_relation_label(), 0, 0, 0, 0], bytes: [0; 4] }], true);
    }
    Some(result)
}
