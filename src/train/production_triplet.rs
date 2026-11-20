//! The training objective of the faithful head (`docs/faithful_head_plan.md` §A1.7, §A3):
//! S2 Eq.(7) over every hidden target variable with the weight n_d·w(t), t continuous, inside S1's
//! two passes, on one chain per document over all its slots.
//!
//! Per document: the labelled facts are placed at slots, and each fact's alternative chosen, by
//! one exact draw from the all-hidden circuit's posterior of the labelled-subsequence event with
//! the known negatives absent (plan §A1.7; exhaustive documents keep slots 0..L−1, where C = L is
//! observed). The target variables x₀ are those facts' five fields plus END at L (exhaustive) or
//! the variable c "every gap avoids the next labelled fact and every slot avoids the negatives"
//! (partial). Each is hidden with probability t. A detached first pass at x_t gives the top-3 soft
//! mask with probability p_sm (S1 Algorithm 1) and one joint draw; the query of the attached pass
//! shows each hidden target field's own draw with probability 1 − t, while the circuit keeps the
//! field hidden and scores its gold value (decision 19). The loss is
//! Σ_d n_d w(t_d)(−log p(x₀^{M_t} | x_t)) / Σ_d n_d with revealed potentials gradient-masked by the
//! chain; its Eq.(9) flows go to the intrinsic weights. Two more terms, on parameters of their
//! own: the span prior's Bernoulli likelihood of every scored interval with the gold mentions as
//! positives (S0 §8.1 L_span), and the same-entity linker.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::chain_circuit::{ChainEvidence,ChainUniforms,FieldEvidence,GapConstraint,TupleSet,CHAIN_FIELDS};
use dre_relations::field_state::{FieldAssignment,FieldReference,MaskedState};

#[cfg(test)]
thread_local! {
    /// Test-only: the attached pass reads E_MASK at hidden fields while the soft evidence keeps
    /// its strength λ (decision 3's sign measurement).
    pub(super) static CLOSED_SOFT_INPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::span_prior::SpanInterval;
use dre_relations::triplet::indexed_uniform;
use dre_relations::triplet_head::SoftMask;
use dre_relations::{SlotPlan,SlotTensors};

/// Indexed streams (`indexed_uniform` channels).
const TIME_PURPOSE: usize = 40;
const SOFT_MASK_PURPOSE: usize = 41;
const ALIGNMENT_PURPOSE: usize = 42;
const REVEAL_PURPOSE: usize = 44;
const OWN_DRAW_PURPOSE: usize = 45;
const SHOW_PURPOSE: usize = 46;
/// S2 Table 5 "Inv.-mask weighting 10⁻²": w(t) = 1/max(t, 10⁻²).
const INVERSE_MASK_FLOOR: f64 = 1e-2;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RawAlternative {
    tokens: [usize; 5],
    bytes: [usize; 4],
}

#[derive(Clone, Debug)]
struct GoldTriplet {
    label: usize,
    alternatives: Vec<RawAlternative>,
}
impl GoldTriplet {
    /// The fact as a chain tuple set: its relation × every subject token pair × every object
    /// token pair (mention alternatives factorise at the s₁ → o₀ edge).
    fn tuple_set(&self) -> TupleSet {
        let subjects = self.alternatives.iter().map(|value| [value.tokens[1], value.tokens[2]]).collect::<BTreeSet<_>>();
        let objects = self.alternatives.iter().map(|value| [value.tokens[3], value.tokens[4]]).collect::<BTreeSet<_>>();
        TupleSet { relations: vec![self.label], subjects: subjects.into_iter().collect(), objects: objects.into_iter().collect() }
    }
    /// The raw alternative at a drawn token tuple (the first in source order); the drawn event
    /// (tokens and these bytes) is a sub-event of the fact, so its likelihood bounds the fact's.
    fn at(&self, tokens: [usize; CHAIN_FIELDS]) -> Option<&RawAlternative> {
        self.alternatives.iter().find(|value| value.tokens == tokens)
    }
}

#[derive(Clone, Debug)]
struct Document {
    example: usize,
    row: usize,
    document: usize,
    first_token: usize,
}

/// Distinct positive gold identities `[subject entity, object entity, label]` in the fixed source
/// order of the gold facts (`true_soft_diffusion_design.md` §24.1): first subject mention, first
/// object mention (byte start, then end), the native predicate ID, then the complete sorted
/// mention lists and the entity indices. The order reads only the record.
fn gold_identities(example: &ProductionExample, config: &RelationExtractorConfig) -> Result<Vec<[usize; 3]>, String> {
    let record = &example.record;
    let mentions = |entity: usize| record.entities.get(entity).map(|entity| {
        let mut spans = entity.mentions.iter().map(|mention| (mention.start, mention.end)).collect::<Vec<_>>();
        spans.sort_unstable(); spans
    }).filter(|spans| !spans.is_empty())
        .ok_or_else(|| format!("gold endpoint outside entity inventory or without a mention in {}", record.id));
    let mut identities = BTreeSet::new();
    let mut ordered = Vec::new();
    for relation in &record.relations {
        let label = crate::schema_domain::native_label_index(config,&example.output_schema,&relation.label)
            .map_err(|error|format!("{} in {}",error,record.id))?;
        if label == config.no_relation_label() || !identities.insert((relation.subject, relation.object, label)) { continue; }
        let (subject, object) = (mentions(relation.subject)?, mentions(relation.object)?);
        ordered.push(((subject[0], object[0], relation.label.as_str(), subject, object, relation.subject, relation.object),
            [relation.subject, relation.object, label]));
    }
    ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(ordered.into_iter().map(|(_, identity)| identity).collect())
}

/// Token pairs of every legal source representation of one entity's mentions.
fn entity_pairs(context: &SourcePointerContext, document: &Document, entity: &crate::data::Entity) -> BTreeSet<[PointerEndpoint; 2]> {
    entity.mentions.iter().flat_map(|mention| context.span_endpoints(document.row, document.document, mention.start, mention.end)).collect()
}

fn gold_triplets(example: &ProductionExample, config: &RelationExtractorConfig,
    context: &SourcePointerContext, document: &Document, slots: usize) -> Result<Vec<GoldTriplet>, String> {
    let mut gold = Vec::new();
    for [subject_entity, object_entity, label] in gold_identities(example, config)? {
        let entity = |index: usize| example.record.entities.get(index)
            .ok_or_else(|| format!("gold endpoint outside entity inventory in {}", example.record.id));
        let (subjects, objects) = (entity_pairs(context, document, entity(subject_entity)?), entity_pairs(context, document, entity(object_entity)?));
        let mut alternatives = BTreeSet::new();
        for subject in &subjects { for object in &objects {
            let endpoints = [subject[0], subject[1], object[0], object[1]];
            alternatives.insert(RawAlternative {
                tokens: [label, endpoints[0].token, endpoints[1].token, endpoints[2].token, endpoints[3].token],
                bytes: endpoints.map(|endpoint| endpoint.byte_offset),
            });
        }}
        if alternatives.is_empty() {
            return Err(format!("gold triplet ({},{},{}) has no exact source representation in {}; refusing to drop a positive",
                subject_entity, object_entity, label, example.record.id));
        }
        gold.push(GoldTriplet { label, alternatives: alternatives.into_iter().collect() });
    }
    if gold.len() > slots {
        return Err(format!("gold triplet capacity overflow in {}: {} positives exceed {} slots", example.record.id, gold.len(), slots));
    }
    Ok(gold)
}

/// Only exhaustive inventories fix the document's whole fact set (C = L).
pub(crate) fn exhaustive_source(source: &str) -> bool { source == "redocred" }

/// Whether a partial document has known false tuples: source judgements of annotated pairs or
/// checked negatives (plan §A1.7 𝒩, decision 14).
fn has_negatives(example: &ProductionExample, config: &RelationExtractorConfig) -> Result<bool, String> {
    if exhaustive_source(&example.record.source) { return Ok(false); }
    if example.checked_negatives.as_ref().is_some_and(|tuples| !tuples.is_empty()) { return Ok(true); }
    let record = &example.record;
    for relation in &record.relations {
        for label in 0..config.ontology.labels.len() {
            if label == config.no_relation_label() || !crate::schema_domain::relation_target(config, &example.output_schema, label)? { continue; }
            let native = crate::schema_domain::native_label(config, &example.output_schema, label)?;
            if record.relation_judgement(relation.subject, relation.object, native) == Some(false) { return Ok(true); }
        }
    }
    Ok(false)
}

/// n_d of S2 App. E for one document: the labelled facts' fields, plus END at L on an exhaustive
/// document with free capacity, plus c on a partial document with labelled facts or negatives.
fn target_variables(example: &ProductionExample, config: &RelationExtractorConfig) -> Result<usize, String> {
    let facts = gold_identities(example, config)?.len();
    let extra = if exhaustive_source(&example.record.source) { usize::from(facts < triplet_slot_count(example)) }
        else { usize::from(facts > 0 || has_negatives(example, config)?) };
    Ok(5 * facts + extra)
}

/// Scored intervals of one document of `tokens` tokens under the span prior's width limit.
fn scored_intervals(tokens: usize, max_width: usize) -> usize {
    (0..tokens).map(|start| max_width.min(tokens - start)).sum()
}

/// Convert products to a disjoint union, removing exactly the tuples in the gold products.
/// Singleton (label, subject) axes partition sets from one another; object alternatives are
/// unioned within that partition, so overlapping source judgements never subtract twice.
fn disjoint_absence(sets: Vec<TupleSet>, gold: &[GoldTriplet]) -> Vec<TupleSet> {
    let mut objects = BTreeMap::<(usize, [usize; 2]), BTreeSet<[usize; 2]>>::new();
    for set in sets {
        for &relation in &set.relations {
            for &subject in &set.subjects {
                objects.entry((relation, subject)).or_default().extend(set.objects.iter().copied());
            }
        }
    }
    for fact in gold {
        let set = fact.tuple_set();
        let removed = set.objects.into_iter().collect::<BTreeSet<_>>();
        for subject in set.subjects {
            if let Some(values) = objects.get_mut(&(fact.label, subject)) {
                values.retain(|object| !removed.contains(object));
            }
        }
    }
    objects.into_iter().filter_map(|((relation, subject), objects)| (!objects.is_empty()).then_some(TupleSet {
        relations: vec![relation], subjects: vec![subject], objects: objects.into_iter().collect(),
    })).collect()
}

/// Known false tuples of a partial document as chain tuple sets, never overlapping a labelled
/// fact: source judgements of annotated entity pairs (unambiguous mentions only) as
/// relation × subject pairs × object pairs, and checked negatives by raw span.
fn absent_sets(example: &ProductionExample, config: &RelationExtractorConfig, context: &SourcePointerContext,
    document: &Document, gold: &[GoldTriplet]) -> Result<Vec<TupleSet>, String> {
    if exhaustive_source(&example.record.source) { return Ok(Vec::new()); }
    let record = &example.record;
    let mut owners = BTreeMap::<(usize, usize), BTreeSet<usize>>::new();
    for (entity, value) in record.entities.iter().enumerate() {
        for mention in &value.mentions { owners.entry((mention.start, mention.end)).or_default().insert(entity); }
    }
    let token_pairs = |start: usize, end: usize| context.span_endpoints(document.row, document.document, start, end)
        .into_iter().map(|pair| [pair[0].token, pair[1].token]).collect::<BTreeSet<_>>();
    let unambiguous = |entity: usize| record.entities[entity].mentions.iter()
        .filter(|mention| owners[&(mention.start, mention.end)].len() == 1)
        .flat_map(|mention| token_pairs(mention.start, mention.end)).collect::<BTreeSet<_>>();
    let mut sets = Vec::new();
    let pairs = record.relations.iter().map(|relation| (relation.subject, relation.object)).collect::<BTreeSet<_>>();
    for (subject, object) in pairs {
        for label in 0..config.ontology.labels.len() {
            if label == config.no_relation_label() || !crate::schema_domain::relation_target(config, &example.output_schema, label)? { continue; }
            let native = crate::schema_domain::native_label(config, &example.output_schema, label)?;
            if record.relation_judgement(subject, object, native) != Some(false) { continue; }
            sets.push(TupleSet { relations: vec![label], subjects: unambiguous(subject).into_iter().collect(),
                objects: unambiguous(object).into_iter().collect() });
        }
    }
    if let Some(tuples) = &example.checked_negatives {
        let mut grouped = BTreeMap::<(usize, (usize, usize)), BTreeSet<[usize; 2]>>::new();
        for &[subject_start, subject_end, object_start, object_end, label] in tuples.iter() {
            grouped.entry((label, (subject_start, subject_end))).or_default().extend(token_pairs(object_start, object_end));
        }
        for ((label, (start, end)), objects) in grouped {
            sets.push(TupleSet { relations: vec![label], subjects: token_pairs(start, end).into_iter().collect(), objects: objects.into_iter().collect() });
        }
    }
    Ok(disjoint_absence(sets, gold))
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

fn uniforms(seed: u64, keys: &[u64], slots: &[usize], purpose: usize) -> ChainUniforms {
    ChainUniforms { documents: keys.iter().zip(slots).map(|(&key, &slots)| (0..ChainUniforms::per_document(slots))
        .map(|index| f64::from(indexed_uniform(seed, key, 0, index, 0, purpose))).collect()).collect() }
}

/// The canonical boundary a drawn token shows in the query: the token's first legal offset for a
/// start field, its last for an end field, NONE as itself.
fn drawn_endpoint(context: &SourcePointerContext, row: usize, field: usize, token: usize) -> PointerEndpoint {
    if token == context.none { return PointerEndpoint { token, byte_offset: 0 }; }
    let offsets = &context.token_offsets[row][token].as_ref().expect("drawn token is a source token").valid_offsets;
    let byte_offset = if field % 2 == 1 { offsets[0] } else { *offsets.last().expect("a token has a legal offset") };
    PointerEndpoint { token, byte_offset }
}

/// One document's training state.
struct DocumentDraw {
    /// Chain positions of the labelled facts and each fact's gold tuple at its drawn alternative.
    positions: Vec<usize>,
    alternatives: Vec<RawAlternative>,
    /// Hidden flags of the 5L fields, then of the extra variable (END or c) if present.
    hidden: Vec<bool>,
    extra: bool,
    time: f64,
    soft_mask: bool,
}

/// The full slot set of every document: logical slots 0..Q_d, one chain each.
struct TrainingSlots { plan: SlotPlan, slots: SlotTensors, context: SourcePointerContext, domains: RelationDomains, reference: FieldReference }

pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, relation_inventory: &crate::model::PreparedRelationInventory,
    device: &Device) -> Result<JointObjective, String> {
    let objective_phase = profile::phase("objective", || device.clone());
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [physical.placement.len(), physical.tokens]), device);
    let encoded = { let _phase = profile::phase("encoder", || device.clone()); model.encode(&input, &layout) };
    let relations = { let _phase = profile::phase("relation_encoder", || device.clone());
        model.encode_prepared_relations(relation_inventory) };
    let mut result = rollout(model, config, examples, physical, step, rng_seed, occurrence_offset, layout, encoded, relations, tokens)?;
    if let Some(timer) = objective_phase { result.timing = timer.finish(); }
    Ok(result)
}

/// The chain events of a rollout, per document in chain order.
struct RolloutEvents {
    /// What x_t shows the first pass (soft mask and own draw): revealed values and stop bounds,
    /// the evidence extraction builds for the same state (contract D6). Label knowledge (gap
    /// constraint, known negatives) is not part of the state.
    first: Vec<ChainEvidence>,
    /// The loss's condition: `first`, plus a partial document's revealed variable c (its gap
    /// constraint and absent sets).
    condition: Vec<ChainEvidence>,
    /// The loss's target: `condition` with the hidden fields at their gold values and the hidden
    /// END (exhaustive) or c (partial).
    target: Vec<ChainEvidence>,
}

/// `state` is the extraction-form evidence of x_t (`MaskedState::to_chain_evidence`); `facts` the
/// labelled facts' tuple sets, `absent` the known negatives, both in chain order.
fn rollout_events(state: Vec<ChainEvidence>, draws: &[DocumentDraw], exhaustive: &[bool], facts: &[Vec<TupleSet>],
    absent: &[Vec<TupleSet>]) -> RolloutEvents {
    let mut condition = state.clone();
    let mut target = state.clone();
    for (position, draw) in draws.iter().enumerate() {
        let gap = GapConstraint { facts: facts[position].clone(), positions: draw.positions.clone() };
        let (condition, target) = (&mut condition[position], &mut target[position]);
        for (fact, (&slot, alternative)) in draw.positions.iter().zip(&draw.alternatives).enumerate() {
            for field in 0..5 { if draw.hidden[5 * fact + field] {
                target.fields[slot][field] = FieldEvidence::Values(vec![alternative.tokens[field]]);
                target.continues_through = Some(target.continues_through.map_or(slot, |last| last.max(slot)));
            }}
        }
        if !draw.extra { continue; }
        let extra_hidden = draw.hidden[5 * draw.positions.len()];
        if exhaustive[position] {
            if extra_hidden { target.stopped_by = Some(draw.positions.len()); }
        } else {
            let outcome = |evidence: &mut ChainEvidence| { evidence.gap_constraint = Some(gap.clone()); evidence.absent = absent[position].clone(); };
            if extra_hidden { outcome(target); } else { outcome(condition); outcome(target); }
        }
    }
    RolloutEvents { first: state, condition, target }
}

#[allow(clippy::too_many_arguments)]
fn rollout(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample],
    physical: &PlannedMicrobatch, step: usize, rng_seed: u64, occurrence_offset: usize,
    layout: BatchLayout, encoded: dre_encoder::EncoderOutput, relations: Tensor<2>, tokens: usize) -> Result<JointObjective, String> {
    use DenoisingMetric as M;
    let device = &encoded.h_final.device();
    let mut result = JointObjective::zero(device, tokens);
    let mut metric = vec![0.0f32; JOINT_METRIC_WIDTH];
    let train_source = device.is_autodiff() && !config.train.freeze_encoder;
    let (h_early, h_final, relations) = if train_source {(encoded.h_early.clone(), encoded.h_final.clone(), relations)}
        else {(encoded.h_early.clone().detach(), encoded.h_final.clone().detach(), relations.detach())};
    // Normalisers over the whole update (every microbatch's documents), so microbatches add.
    let total_targets = examples.iter().map(|example| target_variables(example, config)).sum::<Result<usize, _>>()?.max(1) as f64;
    let max_width = config.span_prior.max_width;
    let total_intervals = examples.iter().map(|example| scored_intervals(example.tokenized.len(), max_width)).sum::<usize>().max(1) as f64;

    let mut documents = Vec::new();
    for (row, indices) in physical.placement.iter().enumerate() {
        let mut first_token = 0;
        for (document, &example) in indices.iter().enumerate() {
            documents.push(Document { example, row, document, first_token });
            first_token += examples[example].tokenized.len();
        }
    }
    let offsets = documents.iter().map(|document| examples[document.example].tokenized.tokens().iter()
        .map(|token| (token.raw.start(), token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let sources = documents.iter().zip(&offsets).map(|(document, offsets)| SourcePointerDocument {
        row: document.row, document: document.document, first_token: document.first_token,
        text: &examples[document.example].record.text, token_offsets: offsets,
    }).collect::<Vec<_>>();
    let byte_classes = dre_relations::source_byte_bucket(offsets.iter().flatten().map(|&(start, end)| end - start + 1).max().unwrap_or(1));
    result.byte_classes = byte_classes;
    let allowed = documents.iter().map(|document| Ok((document.row, document.document,
        crate::schema_domain::schema_domain(config, Some(examples[document.example].output_schema.as_str()))?.labels().to_vec())))
        .collect::<Result<Vec<_>, String>>()?;
    let keys = documents.iter().map(|document| source_key(&examples[document.example], step, occurrence_offset + document.example, rng_seed))
        .collect::<Vec<_>>();
    let labels = relations.dims()[0]; let no_relation = config.no_relation_label();

    // Every document gets its full chain: logical slots 0..Q_d.
    let training = {
        let _phase = profile::phase("training_slots", || device.clone());
        let ids = physical.placement.iter().map(|row| row.iter().map(|&example| (0..triplet_slot_count(&examples[example])).collect()).collect())
            .collect::<Vec<Vec<Vec<usize>>>>();
        let plan = SlotPlan::logical(&layout.host, &ids).map_err(|error| format!("{error:?}"))?;
        let none = model.denoiser.pointer_head.none.val();
        let context = SourcePointerContext::new_padded(&plan, h_final.clone(), &sources, none, byte_classes)?;
        let domains = RelationDomains::new(&plan, &allowed, labels, no_relation, device)?;
        let reference = FieldReference::new(&plan, &context)?;
        TrainingSlots { slots: plan.tensors(device), plan, context, domains, reference }
    };
    let queries = training.plan.slots_per_row();
    let first_owner = |document: &Document| -> usize {
        (0..queries).find(|&slot| training.context.slot_documents[document.row][slot] == Some(document.document))
            .map(|slot| document.row * queries + slot).expect("every document has slots")
    };
    let gold = documents.iter().map(|document| gold_triplets(&examples[document.example], config, &training.context, document,
        triplet_slot_count(&examples[document.example]))).collect::<Result<Vec<_>, _>>()?;
    let exhaustive = documents.iter().map(|document| exhaustive_source(&examples[document.example].record.source)).collect::<Vec<_>>();
    let absent = documents.iter().zip(&gold).map(|(document, gold)| absent_sets(&examples[document.example], config,
        &training.context, document, gold)).collect::<Result<Vec<_>, _>>()?;

    // The span prior (S0 §8.1 L_span): its interval logits enter the endpoint potentials as token
    // priors (the Eq.(10) channel) and get their own likelihood on every gold mention.
    let source_prior = { let _phase = profile::phase("source_prior", || device.clone()); model.prepare_source_prior(h_final.clone(), &layout) };
    let token_priors = model.source_token_priors(&source_prior, &layout);
    let (span_loss, span_positives, unscored) = span_likelihood(&source_prior, &documents, examples, max_width);
    let span_loss = span_loss / total_intervals;

    // Detached all-hidden call: alignment and alternatives from the exact posterior (plan §A1.7):
    // exhaustive documents of their exhaustive event (facts at 0..L−1, END at L), the others of the
    // labelled subsequence with the known negatives absent.
    let detached = model.valid();
    let relations_detached = relations.clone().inner();
    let detached_context = training.context.without_autodiff();
    let mut detached_cache = detached.denoiser.prepare(h_early.clone().inner(), h_final.clone().inner(), &layout);
    detached_cache.token_priors = Some(token_priors.each_ref().map(|prior| prior.clone().inner()));
    let detached_step = |state: &MaskedState| detached.denoiser.step(&training.plan, &training.slots, &detached_cache, &detached_context,
        &relations_detached, &training.domains, state, &training.reference, 1.0);
    let hidden = MaskedState::hidden(&training.plan, &training.domains, &training.reference, labels, no_relation)?;
    let all_hidden = { let _phase = profile::phase("detached_hidden_step", || device.clone()); detached_step(&hidden)? };
    let chain_documents = all_hidden.call.documents().to_vec();
    // Chain document order → our document index.
    let order = chain_documents.iter().map(|chain| documents.iter().position(|document| document.row == chain.row
        && training.context.slot_documents[chain.row][chain.slots[0]] == Some(document.document)).ok_or("chain document without a source document"))
        .collect::<Result<Vec<_>, _>>()?;
    let chain_keys = order.iter().map(|&index| keys[index]).collect::<Vec<_>>();
    let chain_slots = chain_documents.iter().map(|chain| chain.slots.len()).collect::<Vec<_>>();
    let facts = order.iter().map(|&index| gold[index].iter().map(GoldTriplet::tuple_set).collect()).collect::<Vec<Vec<_>>>();
    let negatives = order.iter().map(|&index| absent[index].clone()).collect::<Vec<_>>();
    let chain_exhaustive = order.iter().map(|&index| exhaustive[index]).collect::<Vec<_>>();
    let alignment = { let _phase = profile::phase("alignment_draw", || device.clone());
        all_hidden.call.subsequence(&facts, &negatives, &chain_exhaustive, &uniforms(rng_seed, &chain_keys, &chain_slots, ALIGNMENT_PURPOSE)) };
    drop(all_hidden);
    let mut detached_passes = 1;

    // The forward process at continuous t (S2 A.1): every target variable hidden with probability t.
    let mut draws = Vec::with_capacity(chain_documents.len());
    for (position, &index) in order.iter().enumerate() {
        let key = keys[index]; let facts = gold[index].len();
        let positions = if exhaustive[index] { (0..facts).collect() } else { alignment.positions[position].clone() };
        let alternatives = alignment.alternatives[position].iter().zip(&gold[index]).map(|(tokens, fact)| fact.at(*tokens).cloned()
            .ok_or("the drawn alternative is not one of the fact's alternatives")).collect::<Result<Vec<_>, _>>()?;
        let extra = if exhaustive[index] { facts < chain_slots[position] } else { facts > 0 || !absent[index].is_empty() || has_negatives(&examples[documents[index].example], config)? };
        let time = f64::from(indexed_uniform(rng_seed, key, 0, 0, 0, TIME_PURPOSE));
        let variables = 5 * facts + usize::from(extra);
        let hidden = (0..variables).map(|variable| f64::from(indexed_uniform(rng_seed, key, 0, variable, 0, REVEAL_PURPOSE)) < time).collect();
        let soft_mask = f64::from(indexed_uniform(rng_seed, key, 0, 0, 0, SOFT_MASK_PURPOSE)) < config.train.soft_mask_probability;
        draws.push(DocumentDraw { positions, alternatives, hidden, extra, time, soft_mask });
    }
    // x_t: revealed target fields at their gold values, a revealed END as EMPTY at slot L.
    let owners = training.plan.batch() * queries;
    let mut assignments = vec![None; owners]; let mut reveal = vec![[false; 5]; owners];
    let empty = FieldAssignment { relation: no_relation, endpoints: [PointerEndpoint { token: 0, byte_offset: 0 }; 4] };
    for (position, draw) in draws.iter().enumerate() {
        let chain = &chain_documents[position];
        for (fact, (&slot, alternative)) in draw.positions.iter().zip(&draw.alternatives).enumerate() {
            let owner = chain.row * queries + chain.slots[slot];
            assignments[owner] = Some(FieldAssignment { relation: alternative.tokens[0], endpoints: std::array::from_fn(|field|
                PointerEndpoint { token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field] }) });
            for field in 0..5 { reveal[owner][field] = !draw.hidden[5 * fact + field]; }
        }
        if draw.extra && exhaustive[order[position]] && !draw.hidden[5 * draw.positions.len()] {
            let owner = chain.row * queries + chain.slots[draw.positions.len()];
            assignments[owner] = Some(empty.clone()); reveal[owner][0] = true;
        }
    }
    let state = MaskedState::revealed(&training.plan, &training.domains, &training.reference, labels, no_relation, &assignments, &reveal)?;
    let events = rollout_events(state.to_chain_evidence(&chain_documents), &draws, &chain_exhaustive, &facts, &negatives);
    let RolloutEvents { first: first_condition, condition, target } = events;

    // S1 Algorithm 1: a detached first pass at x_t gives the soft mask (coin p_sm) and the joint
    // draw whose values the query shows at hidden target fields (decision 19).
    let soft_documents = draws.iter().map(|draw| draw.soft_mask).collect::<Vec<_>>();
    let mut query_state = state.clone();
    let mut soft_entropy = None;
    if soft_documents.contains(&true) {
        let _phase = profile::phase("training_first_pass", || device.clone());
        let first = detached_step(&state)?; detached_passes += 1;
        let marginals = first.call.marginals(&first_condition);
        let sample = first.call.sample(&first_condition, &uniforms(rng_seed, &chain_keys, &chain_slots, OWN_DRAW_PURPOSE));
        let mut keep = vec![false; owners];
        for (position, chain) in chain_documents.iter().enumerate() {
            if !draws[position].soft_mask { continue; }
            for &slot in &chain.slots { keep[chain.row * queries + slot] = true; }
        }
        let mask = first.soft_mask(&marginals).kept(&keep);
        // The soft-evidence sign test (decision 3): the input mixture closed, λ kept as strength.
        #[cfg(test)]
        let mask = if CLOSED_SOFT_INPUT.with(std::cell::Cell::get) { mask.with_input_closed() } else { mask };
        soft_entropy = Some(host(mask.entropy.clone().inner()));
        for (position, draw) in draws.iter().enumerate() {
            if !draw.soft_mask { continue; }
            let chain = &chain_documents[position]; let drawn = &sample.documents[position]; let key = chain_keys[position];
            for (fact, (&slot, alternative)) in draw.positions.iter().zip(&draw.alternatives).enumerate() {
                let owner = chain.row * queries + chain.slots[slot];
                for field in 0..5 {
                    let variable = 5 * fact + field;
                    if !draw.hidden[variable] || f64::from(indexed_uniform(rng_seed, key, 0, variable, 0, SHOW_PURPOSE)) >= 1.0 - draw.time { continue; }
                    let value = if slot >= drawn.count {
                        if field == 0 { no_relation } else { training.reference.inactive_index(owner) }
                    } else if field == 0 { drawn.facts[slot][0] } else {
                        let endpoint = drawn_endpoint(&training.context, chain.row, field, drawn.facts[slot][field]);
                        let Some(value) = training.reference.canonical_index(owner, endpoint) else { continue; };
                        value
                    };
                    if query_state.reveal(owner, field, value).is_ok() {
                        metric[M::OwnDrawFields as usize] += 1.0;
                        let wrong = slot >= drawn.count || drawn.facts[slot][field] != alternative.tokens[field];
                        metric[M::OwnDrawWrong as usize] += f32::from(u8::from(wrong));
                    }
                }
            }
        }
        query_state = query_state.with_soft_mask(mask);
    }

    // The attached pass.
    let _pass = profile::phase_scope(None, Some(1));
    let denoising_phase = profile::phase("denoising_pass", || device.clone());
    let mut cache = model.denoiser.prepare(h_early.clone(), h_final.clone(), &layout);
    cache.token_priors = Some(token_priors.clone());
    let query_state = query_state.detached_for(device.is_autodiff());
    let reference = training.reference.detached_for(device.is_autodiff());
    let attached = { let _phase = profile::phase("denoising_pass.head", || device.clone());
        model.denoiser.step(&training.plan, &training.slots, &cache, &training.context, &relations, &training.domains, &query_state, &reference, 1.0)? };
    if attached.call.documents() != chain_documents.as_slice() { return Err("the attached call reads other chain documents".into()); }
    let (nll, event_flow_leaves) = if device.is_autodiff() {
        let (nll, leaves) = attached.call.event_nll_with_flows(&target, &condition);
        (nll, Some(leaves))
    } else { (attached.call.event_nll(&target, &condition), None) };
    // Byte factors of the hidden target endpoint fields: ψ(t, b) = ψ(t)·P(b | t).
    let mut points = Vec::new(); let mut point_documents = Vec::new();
    for (position, draw) in draws.iter().enumerate() {
        let chain = &chain_documents[position];
        for (fact, (&slot, alternative)) in draw.positions.iter().zip(&draw.alternatives).enumerate() {
            let owner = chain.row * queries + chain.slots[slot];
            for field in 1..5 {
                if !draw.hidden[5 * fact + field] || alternative.tokens[field] == training.context.none { continue; }
                points.push([field - 1, owner, alternative.tokens[field], alternative.bytes[field - 1]]);
                point_documents.push(position as i32);
            }
        }
    }
    let byte_nll = if points.is_empty() { Tensor::zeros([chain_documents.len()], device) } else {
        let count = points.len();
        Tensor::zeros([chain_documents.len()], device).select_assign(0, Tensor::<1, Int>::from_data(TensorData::new(point_documents, [count]), device),
            attached.byte_log_probs(&points).neg(), burn::tensor::IndexingUpdateOp::Add)
    };
    let variables = draws.iter().map(|draw| draw.hidden.len() as f64).collect::<Vec<_>>();
    let weights = draws.iter().zip(&variables).map(|(draw, &n)| n / draw.time.max(INVERSE_MASK_FLOOR)).collect::<Vec<_>>();
    let weight_tensor = Tensor::<1>::from_floats(weights.iter().map(|&w| w as f32).collect::<Vec<_>>().as_slice(), device);
    let document_nll = nll + byte_nll.clone();
    let eq7 = (document_nll.clone() * weight_tensor).sum() / total_targets;
    let linker = linker_loss(model, &training.context, examples, &documents)? / examples.len().max(1) as f64;
    let loss = eq7.clone() + span_loss.clone() + linker.clone();
    let values = host(Tensor::cat(vec![loss.clone().inner(), eq7.inner(), span_loss.inner(), linker.inner()], 0));
    let per_document = host(document_nll.inner()); let per_byte = host(byte_nll.inner());
    if values.iter().chain(&per_document).any(|value| !value.is_finite()) {
        return Err(format!("non-finite triplet objective at the attached pass: {values:?}"));
    }
    result.total = loss.clone().detach();

    // Metrics.
    let set = |metric: &mut Vec<f32>, field: M, value: f32| metric[field as usize] += value;
    set(&mut metric, M::Objective, values[1]); set(&mut metric, M::SpanLoss, values[2]); set(&mut metric, M::LinkerLoss, values[3]);
    set(&mut metric, M::SpanPositives, span_positives as f32); set(&mut metric, M::SpanUnscoredMentions, unscored as f32);
    set(&mut metric, M::SpanIntervals, source_prior.spans.len() as f32);
    set(&mut metric, M::DetachedPasses, detached_passes as f32); set(&mut metric, M::QueryRows, training.plan.slot_count() as f32);
    set(&mut metric, M::Microbatches, 1.0);
    for (position, draw) in draws.iter().enumerate() {
        let index = order[position];
        let n = variables[position] as f32; let weighted = (weights[position] * f64::from(per_document[position])) as f32;
        let hidden = draw.hidden.iter().filter(|&&hidden| hidden).count() as f32;
        for (field, value) in [(M::TargetVariables, n), (M::TargetNll, per_document[position]), (M::WeightedNll, weighted),
            (M::ByteNll, per_byte[position]), (M::LabelledLogProbability, alignment.log_probability[position] as f32), (M::Documents, 1.0),
            (M::ExhaustiveDocuments, f32::from(u8::from(exhaustive[index]))), (M::LabelledFacts, gold[index].len() as f32),
            (M::AbsentSets, absent[index].len() as f32), (M::NoiseTime, draw.time as f32), (M::SoftMaskedDocuments, f32::from(u8::from(draw.soft_mask))),
            (M::RevealedFields, n - hidden), (M::TargetFields, hidden)] { set(&mut metric, field, value); }
        if exhaustive[index] {
            for (field, value) in [(M::ExhaustiveTargetVariables, n), (M::ExhaustiveTargetNll, per_document[position]),
                (M::ExhaustiveWeightedNll, weighted), (M::ExhaustiveByteNll, per_byte[position])] { set(&mut metric, field, value); }
        }
        for (field, value) in [1.0, f32::from(u8::from(draw.soft_mask)), n, per_document[position], weighted].into_iter().enumerate() {
            metric[noise_metric_index(draw.time, field)] += value;
        }
    }
    let revealed = host(attached.revealed.clone().inner());
    let strength = attached.soft_mask_strength.as_ref().map(|value| host(value.clone().inner()));
    for owner in 0..owners {
        if training.context.slot_documents[owner / queries][owner % queries].is_none() { continue; }
        for field in 0..5 {
            if revealed[owner * 5 + field] > 0.5 { metric[field_metric_index(0, field)] += 1.0; continue; }
            let (Some(strength), Some(entropy)) = (&strength, &soft_entropy) else { continue; };
            if strength[owner * 5 + field] <= 0.0 { continue; }
            metric[field_metric_index(1, field)] += 1.0;
            metric[field_metric_index(2, field)] += strength[owner * 5 + field];
            metric[field_metric_index(3, field)] += entropy[owner * 5 + field];
            metric[entropy_bin_metric_index(usize::from(field > 0), entropy[owner * 5 + field])] += 1.0;
        }
    }
    let gates = host(attached.heads.stop_log_gates.clone().inner()); let groups = attached.heads.stop_log_gates.dims()[2];
    let mut maximum = 0.0f32;
    for document in &documents {
        let first = first_owner(document);
        for owner in first + 1..first + triplet_slot_count(&examples[document.example]) {
            for gate in &gates[owner * groups..(owner + 1) * groups] {
                set(&mut metric, M::StopGateSlots, 1.0); set(&mut metric, M::StopGateSum, *gate);
                set(&mut metric, M::StopGateSquares, gate * gate); maximum = maximum.max(gate.abs());
            }
        }
    }
    set(&mut metric, M::StopGateMaximum, maximum);
    set(&mut metric, M::TransitionGateSquares, host(attached.heads.transition_log_gates.clone().inner().powi_scalar(2).sum())[0]);
    use dre_relations::triplet_head::soft_mask_scalars;
    let [relation_scale, relation_steepness, relation_centre] = soft_mask_scalars(&model.denoiser.soft_mask_relation).map(|value| host(value.inner())[0]);
    let [endpoint_scale, endpoint_steepness, endpoint_centre] = soft_mask_scalars(&model.denoiser.soft_mask_endpoint).map(|value| host(value.inner())[0]);
    let kappa = host(model.denoiser.soft_evidence.val().inner());
    for (field, value) in [(M::SoftMaskScaleRelation, relation_scale), (M::SoftMaskSteepnessRelation, relation_steepness),
        (M::SoftMaskCentreRelation, relation_centre), (M::SoftMaskScaleEndpoint, endpoint_scale), (M::SoftMaskSteepnessEndpoint, endpoint_steepness),
        (M::SoftMaskCentreEndpoint, endpoint_centre), (M::SoftEvidenceRelation, kappa[0]), (M::SoftEvidenceEndpoint, kappa[1])] {
        set(&mut metric, field, value);
    }
    if device.is_autodiff() && loss.is_tracked() {
        let _phase = profile::phase("step.backward", || device.clone());
        let grads = loss.backward();
        if let Some(leaves) = event_flow_leaves { result.circuit_flows = Some(leaves.extract(&grads)); }
        result.gradients = Some(GradientsParams::from_grads(grads, model));
    }
    if let Some(timer) = denoising_phase { result.denoising_wall_seconds = timer.finish().wall_seconds; }
    profile::phase_values("denoising_metrics", &metric);
    result.denoising_metrics = Tensor::from_data(TensorData::new(metric, [JOINT_METRIC_WIDTH]), device);
    result.slots = training.plan.slot_count();
    Ok(result)
}

/// L_span (S0 §8.1) as the exact Bernoulli log-likelihood of the observed mention set: every
/// interval the span prior scores is a mention (every entity mention of the record, aliases
/// included, on every document whatever its fact labels) or not. Returns the summed NLL, the
/// positive count and the mentions wider than the prior's width limit, which it does not score.
fn span_likelihood(output: &dre_relations::span_prior::SpanPriorOutput, documents: &[Document],
    examples: &[ProductionExample], max_width: usize) -> (Tensor<1>, usize, usize) {
    let mut mentions = BTreeSet::new(); let mut unscored = 0;
    for document in documents {
        for entity in &examples[document.example].entities {
            for span in entity {
                if span.len() > max_width || span.is_empty() { unscored += 1; continue; }
                mentions.insert(SpanInterval { row: document.row, document: document.document,
                    token_start: document.first_token + span.start, token_end: document.first_token + span.end });
            }
        }
    }
    let device = output.logits.device();
    let labels = output.spans.iter().map(|span| f32::from(u8::from(mentions.contains(span)))).collect::<Vec<_>>();
    let positives = labels.iter().filter(|&&label| label > 0.0).count();
    let count = labels.len();
    if count == 0 { return (Tensor::zeros([1], &device), 0, unscored); }
    let labels = Tensor::<1>::from_floats(labels.as_slice(), &device);
    // −[y log σ(x) + (1 − y) log σ(−x)] = softplus(x) − y·x.
    let logits = output.logits.clone();
    let loss = (burn::tensor::activation::softplus(logits.clone(), 1.0) - logits * labels).sum().reshape([1]);
    (loss, positives, unscored)
}

fn terminal_link_mentions(record: &crate::data::Record, document: &Document, context: &SourcePointerContext,
    mentions: BTreeSet<(usize, usize)>) -> Result<(Vec<dre_relations::same_entity::LinkMention>, Vec<Option<usize>>), String> {
    use dre_relations::same_entity::LinkMention;
    let mut linked = Vec::with_capacity(mentions.len()); let mut entity_ids = Vec::with_capacity(mentions.len());
    if mentions.is_empty() { return Ok((linked, entity_ids)); }
    let identities = super::head_targets::linker_identities(record);
    for span in mentions {
        let Some(entity) = super::head_targets::entity_identity(record, std::iter::once(span)).known() else { continue; };
        let covers = context.token_offsets[document.row].iter().flatten()
            .filter(|token| token.document == document.document).map(|token| (token.start, token.end));
        let mention = LinkMention::from_raw_span(document.row, document.document, document.first_token, &record.text, covers, span)
            .ok_or_else(|| format!("terminal mention {}..{} has no overlapping source token or valid raw span", span.0, span.1))?;
        linked.push(mention); entity_ids.push(Some(identities[entity]));
    }
    Ok((linked, entity_ids))
}

/// The same-entity linker on its own parameters over the frozen encoder output (S0 §9 entity
/// IDs): every annotated mention, including safe different-entity pairs.
fn linker_loss(model: &RelationExtractor, context: &SourcePointerContext, examples: &[ProductionExample],
    documents: &[Document]) -> Result<Tensor<1>, String> {
    use dre_relations::same_entity::{LinkBatch, link_targets};
    let mut loss = Tensor::zeros([1], &context.h_final.device());
    for document in documents {
        let record = &examples[document.example].record;
        let mentions = record.entities.iter().flat_map(|entity| entity.mentions.iter().map(|mention| (mention.start, mention.end))).collect();
        let (mentions, identities) = terminal_link_mentions(record, document, context, mentions)?;
        let links = LinkBatch::within_documents(mentions).map_err(|error| error.to_string())?;
        let targets = link_targets(&links, &identities);
        loss = loss + model.same_entity_linker.training_loss(context.h_final.clone().detach(), &links, None, &targets).loss;
    }
    Ok(loss)
}

/// Extraction's report of the gold facts as an ordered subsequence (WP3 reads it).
pub(crate) fn chain_gold(example: &ProductionExample, config: &RelationExtractorConfig, context: &SourcePointerContext,
    row: usize, document: usize, first_token: usize) -> Result<(Vec<TupleSet>, Vec<TupleSet>), String> {
    let document = Document { example: 0, row, document, first_token };
    let gold = gold_triplets(example, config, context, &document, triplet_slot_count(example))?;
    let absent = absent_sets(example, config, context, &document, &gold)?;
    Ok((gold.iter().map(GoldTriplet::tuple_set).collect(), absent))
}

#[path = "production_gold_likelihood.rs"]
pub(crate) mod gold_likelihood;

#[cfg(test)]
#[path = "production_triplet_tests.rs"]
mod tests;
