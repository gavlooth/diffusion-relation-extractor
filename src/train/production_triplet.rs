//! Frozen canonical completion with direct and own-exposure objectives: the direct branch scores the
//! diffusion-bound term on exhaustive documents and the observed-event surrogate on partial ones
//! (H051). Source-specific unknown labels are integrated, never asserted as EMPTY.
use super::*;
use burn::tensor::Bool;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::joint_circuit::{JointGoldEvents,LogCircuitFlows};
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
use dre_relations::triplet::match_triplet_costs;
use dre_relations::triplet::{RawSpan, TripletCandidate, TripletValue};
use dre_relations::field_state::{FieldAssignment,FieldReference,FieldState};
use crate::extract::DuplicateRow;
use crate::train::count_network::{CountNetwork,pooled_document_features};
use crate::counted::{COUNT_COMPLETION_PURPOSE,COUNT_CORRUPTION_PURPOSE,DocumentCount,SetSize,SetSource,SlotSets,
    count_draws,count_inputs,extended_sizes,reverse_call};
use dre_relations::count_field::CountRandom;
use dre_relations::count_node::{CountEvent,CountInputs};
#[path = "production_count.rs"]
mod count;
use count::CountTerm;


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
impl GoldTriplet {
    /// The first alternative in source order (subject start, subject end, object start, object end
    /// token, then byte offsets): the clean value a partial document's labelled slot is corrupted
    /// from (design §24.2) and the clean gold value of the count score.
    fn representative(&self) -> FieldAssignment {
        let alternative = &self.alternatives[0];
        FieldAssignment { relation: self.label, endpoints: std::array::from_fn(|field| dre_relations::PointerEndpoint {
            token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field] }) }
    }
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
#[derive(Default, Clone, Serialize)]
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

/// Field masks in circuit order R, SS, SE, OS, OE.
const COMPLETE_EVENT: [bool; 5] = [true; 5];
const RELATION_ONLY_EVENT: [bool; 5] = [true, false, false, false, false];

impl RawEvents {
    /// Project alternatives onto the known fields; unknown token and byte coordinates become zero.
    /// Byte alternatives sharing one projected token tuple form one union. An event without a
    /// known endpoint carries no byte alternative.
    fn projected_alternatives(alternatives: &[RawAlternative], known: [bool; 5]) -> impl Iterator<Item=CanonicalRawAlternative> {
        assert!(!alternatives.is_empty());
        let endpoint_known = known[1..].iter().any(|&value| value);
        let mut tokens = BTreeMap::<[usize; 5], BTreeSet<[usize; 4]>>::new();
        for alternative in alternatives {
            let key = std::array::from_fn(|field| if known[field] { alternative.tokens[field] } else { 0 });
            let bytes = std::array::from_fn(|field| if known[field + 1] { alternative.bytes[field] } else { 0 });
            tokens.entry(key).or_default().insert(bytes);
        }
        tokens.into_iter().map(move |(tokens, bytes)| CanonicalRawAlternative {
            tokens, bytes: if endpoint_known { bytes.into_iter().collect() } else { Vec::new() },
        })
    }

    fn push_canonical(&mut self, owner: usize, alternatives: impl IntoIterator<Item=CanonicalRawAlternative>, known: [bool; 5]) {
        for alternative in alternatives {
            self.owners.push(owner as i64);
            self.values.extend(alternative.tokens.map(|value| value as i64));
            self.groups.push(self.group_count as i64);
            self.byte_alias_count += alternative.bytes.len();
            self.bytes.push(alternative.bytes);
        }
        self.known.extend(known);
        self.group_count += 1;
    }

    fn push(&mut self, owner: usize, alternatives: &[RawAlternative], empty: bool) {
        let known = if empty { RELATION_ONLY_EVENT } else { COMPLETE_EVENT };
        self.push_canonical(owner, Self::projected_alternatives(alternatives, known), known);
    }

    fn tensors(&self, device: &Device) -> JointGoldEvents {
        JointGoldEvents::from_host(self.owners.clone(), self.values.clone(), self.groups.clone(),
            self.known.clone(), self.group_count, device)
    }
}

/// Distinct positive gold identities `[subject entity, object entity, label]` in the fixed source
/// order of the gold facts (review finding 6): first subject mention, first object mention (byte
/// start, then end), the native predicate ID, then the complete sorted mention lists and the entity
/// indices as the final tie-break. The order reads only the record, never model weights or packing.
/// Gold fact i takes prefix slot i. On a partial document the labelled facts are one ordered
/// subsequence of the complete sorted set with unknown gaps, not its prefix.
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

fn gold_triplets(example: &ProductionExample, config: &RelationExtractorConfig,
    context: &SourcePointerContext, document: &Document) -> Result<Vec<GoldTriplet>, String> {
    let mut gold = Vec::new();
    for [subject_entity, object_entity, label] in gold_identities(example, config)? {
        let mut spans = [BTreeSet::new(), BTreeSet::new()];
        for (role, entity) in [subject_entity, object_entity].into_iter().enumerate() {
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
                subject_entity, object_entity, label, example.record.id));
        }
        let evidence = example.gold.iter().filter(|gold| gold.subject == subject_entity
            && gold.object == object_entity && gold.label == label).filter_map(|gold| gold.evidence)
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

/// H049 (design §23): gold facts on the prefix in source order; event i is gold fact i on prefix
/// slot i, at `owner(i)`.
fn push_prefix_events(events: &mut RawEvents, gold: &[GoldTriplet], owner: impl Fn(usize) -> usize) {
    for (slot, target) in gold.iter().enumerate() { events.push(owner(slot), &target.alternatives, false); }
}

/// One document's observed count events: `partial` = {C >= L, slot i in gold event i for i < L};
/// `exact` also fixes C = L on an exhaustive inventory (equal to `partial` otherwise).
struct ObservedCount { partial: CountEvent, exact: CountEvent }
impl ObservedCount {
    fn new(capacity: usize, prefix: Vec<Vec<f64>>, exhaustive: bool) -> Self {
        let facts = prefix.len();
        let partial = CountEvent { min: facts, max: capacity, prefix };
        let exact = if exhaustive { CountEvent { max: facts, ..partial.clone() } } else { partial.clone() };
        Self { partial, exact }
    }
}

/// Host f32 values `[rows * width]` as f64 rows.
fn host_rows(values: Vec<f32>, width: usize) -> Vec<Vec<f64>> {
    values.chunks_exact(width).map(|row| row.iter().map(|&value| f64::from(value)).collect()).collect()
}



fn feedback_metric_means(step: &dre_relations::triplet_head::TripletStep,
    valid: Tensor<3>, slot_count: usize) -> Vec<f32> {
    let mut means = Vec::with_capacity(2);
    for tensor in [step.evidence_strengths.clone(),step.visibility.clone()] {
        let fields = tensor.dims()[2];
        means.push((tensor.inner() * valid.clone()).sum_dim(0).sum_dim(1).reshape([fields])
            / slot_count.max(1) as f64);
    }
    host(Tensor::cat(means, 0))
}


/// Deterministic sparse local improvement of the coupled primary assignment objective.
/// Every target retains its current slot and tries four best other unary slots,
/// including swaps with their occupants. This is local search, not global optimality.
/// Scores and latent-root event terms are cached once; trials perform no device work.
fn improve_assignment(costs: &[Vec<f64>], mut assignment: Vec<usize>,
    objective: impl Fn(&[usize]) -> f64) -> Vec<usize> {
    let feasible = costs.iter().map(|row| {
        let mut slots = (0..row.len()).collect::<Vec<_>>();
        slots.sort_by(|&a, &b| row[a].total_cmp(&row[b]).then(a.cmp(&b)));
        slots.truncate(5);
        slots
    }).collect::<Vec<_>>();
    let mut value = objective(&assignment);
    let mut trial = assignment.clone();
    loop {
        let mut best = None;
        let mut best_value = value;
        for target in 0..assignment.len() {
            for &slot in feasible[target].iter().filter(|&&slot| slot != assignment[target]).take(4) {
                trial.clone_from(&assignment);
                if let Some(other) = assignment.iter().position(|&used| used == slot) {
                    trial[other] = assignment[target];
                }
                trial[target] = slot;
                let candidate = objective(&trial);
                if candidate.is_finite() && candidate < best_value - 1e-10 * (1.0 + best_value.abs()) {
                    best_value = candidate;
                    best = Some(trial.clone());
                }
            }
        }
        let Some(improved) = best else { return assignment; };
        assignment = improved;
        value = best_value;
    }
}

fn host_log_union(values: impl Iterator<Item=f64> + Clone) -> f64 {
    let maximum = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if !maximum.is_finite() { return maximum; }
    maximum + values.map(|value| (value - maximum).exp()).sum::<f64>().ln()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrainingDraw {
    direct: bool,
    target: usize,
    seed: usize,
}

impl TrainingDraw {
    fn prefix(self) -> usize { self.seed - self.target }
    fn origin(self) -> usize { usize::from(self.seed != dre_relations::triplet_head::TRIPLET_STEPS) }
}

/// Separate indexed streams make branch/time/prefix choices independent of packing and padding.
fn training_draws(documents: &[Document], keys: &[Vec<u64>], seed: u64, update: usize) -> Vec<TrainingDraw> {
    use dre_relations::triplet::indexed_uniform;
    let steps = dre_relations::triplet_head::TRIPLET_STEPS;
    documents.iter().map(|document| {
        let key = keys[document.row][document.document];
        let uniform_index = |width: usize, purpose: usize| {
            let range=1usize<<24;
            let limit=range-range%width;
            let mut sample=0;
            loop {
                let value=(indexed_uniform(seed,key,update,0,sample,purpose)*range as f32) as usize;
                if value<limit {break value%width;}
                sample+=1;
            }
        };
        let target = 1 + uniform_index(steps, 40);
        let direct = indexed_uniform(seed, key, update, 0, 0, 41) < 0.5;
        let seed = if direct || target == steps { target } else {
            target + 1 + uniform_index(steps - target, 42)
        };
        TrainingDraw { direct, target, seed }
    }).collect()
}

fn canonical_clean_targets(state: &FieldState, reference: &FieldReference,
    assignments: &[Option<FieldAssignment>], no_relation: usize) -> Result<(Tensor<2,Int>,Tensor<2,Bool>),String> {
    let owners=assignments.len();
    let mut values=vec![0i64;owners*5];
    let mut valid=vec![false;owners*5];
    for (owner,assignment) in assignments.iter().enumerate() {
        let Some(assignment)=assignment else {continue};
        values[owner*5]=assignment.relation as i64;
        for field in 0..4 {
            values[owner*5+field+1]=if assignment.relation==no_relation {
                reference.inactive_index(owner)
            } else {
                reference.canonical_index(owner,assignment.endpoints[field])
                    .ok_or("sampled completion endpoint has no canonical source value")?
            } as i64;
        }
        valid[owner*5..owner*5+5].fill(true);
    }
    let device=state.time_features.device();
    Ok((Tensor::from_data(TensorData::new(values,[owners,5]),&device),
        Tensor::from_data(TensorData::new(valid,[owners,5]),&device)))
}

/// Diagnostics compare the same latent completion at the seed and destination, not invented gold.
fn state_error_flags(state: &FieldState, targets: &Tensor<2,Int>, valid: &Tensor<2,Bool>)
    -> (Tensor<2,Bool>,Tensor<2,Bool>) {
    let owners=targets.dims()[0];
    let predicted=Tensor::cat(vec![state.relation_log_z().argmax(2).reshape([owners,1]),
        state.endpoint_log_z().argmax(3).reshape([owners,4])],1);
    let correct=predicted.equal(targets.clone()).bool_and(valid.clone());
    let confident_wrong=correct.clone().bool_not().bool_and(valid.clone())
        .bool_and(state.confidence().reshape([owners,5]).greater_elem(0.9));
    (confident_wrong,correct)
}

fn coverage_loss(step: &dre_relations::triplet_head::TripletStep, documents: &[Document],
    gold: &[Vec<GoldTriplet>], known_documents: usize) -> Tensor<1> {
    use burn::tensor::activation::log_softmax;
    let device = step.hidden.device();
    let [batch, slots, classes] = step.token_logits[0].dims();
    let mut owners = Vec::new();
    let mut targets = Vec::new();
    let mut ranges = Vec::new();
    for (document, document_targets) in documents.iter().zip(gold) {
        if document_targets.is_empty() { continue; }
        let first = targets.len();
        for (query, target) in document_targets.iter().enumerate() {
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
        let logits = step.token_logits[field].clone()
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
            / (4 * targets * known_documents.max(1)) as f64;
    }
    loss
}

/// Complete raw annotations used only for initial circuit matching.
/// Alternative tokenizations of the same bytes must not multiply event mass.
fn gold_candidates(context: &SourcePointerContext, document: &Document,
    target: &GoldTriplet) -> Vec<TripletCandidate> {
    use dre_relations::pointer::PointerEndpoint;
    let mut values = BTreeMap::new();
    for alternative in &target.alternatives {
        let endpoints = std::array::from_fn::<_, 4, _>(|field| PointerEndpoint {
            token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field],
        });
        let raw = endpoints.map(|endpoint| context.raw_offset(document.row, endpoint).expect("grounded gold"));
        let value = TripletValue::Fact {
            subject: RawSpan { start: raw[0], end: raw[1] }, relation: target.label,
            object: RawSpan { start: raw[2], end: raw[3] },
        };
        values.entry(value).or_insert(TripletCandidate {
            value, tokens: endpoints.map(|endpoint| endpoint.token),
            byte_offsets: alternative.bytes, probability: None,
        });
    }
    values.into_values().collect()
}

struct MatchingInventoryDocument {
    // [target][local slot] -> aliases in the packed score tensor.
    positive: Vec<Vec<Vec<usize>>>,
    empty: Vec<usize>,
    // Gold-only records never contain runtime proposals or source-false tuples.
}

struct MatchingInventory {
    records: Vec<(usize, TripletCandidate)>,
    documents: Vec<MatchingInventoryDocument>,
}

/// All-owner raw annotation aliases used only for detached circuit assignment.
/// These records never enter the sampled candidate pool or soft trajectory.
fn matching_inventory(context: &SourcePointerContext, documents: &[Document],
    gold: &[Vec<GoldTriplet>],
    slots: usize) -> MatchingInventory {
    let mut result = MatchingInventory { records: Vec::new(), documents: Vec::new() };
    for (document, targets) in documents.iter().zip(gold) {
        let mut supervised = MatchingInventoryDocument {
            positive: vec![vec![Vec::new(); document.queries.len()]; targets.len()],
            empty: Vec::new(),
        };
        let aliases = targets.iter().map(|target| gold_candidates(context, document, target)).collect::<Vec<_>>();
        for (local, query) in document.queries.clone().enumerate() {
            let owner = document.row * slots + query;
            let mut records = BTreeMap::<TripletValue, usize>::new();
            let mut insert = |candidate: TripletCandidate| {
                *records.entry(candidate.value).or_insert_with(|| {
                    let index = result.records.len();
                    result.records.push((owner, candidate));
                    index
                })
            };
            supervised.empty.push(insert(TripletCandidate {
                value: TripletValue::Empty, tokens: [0; 4], byte_offsets: [0; 4], probability: None,
            }));
            for (target, candidates) in aliases.iter().enumerate() {
                supervised.positive[target][local] = candidates.iter().copied().map(&mut insert).collect();
            }
        }
        result.documents.push(supervised);
    }
    result
}

/// Complete raw alternatives are disjoint source events, never an alias mean.
fn matching_raw_roots(examples:&MatchingInventory,packed:&[f32],branches:usize)
    ->(Vec<Vec<f64>>,Vec<Vec<f64>>) {
    assert_eq!(packed.len(),examples.records.len()*branches);
    let mut positive=Vec::new();let mut empty=Vec::new();
    for document in &examples.documents {
        for target in &document.positive {for indices in target {
            positive.push((0..branches).map(|branch|
                host_log_union(indices.iter().map(|&index|f64::from(packed[index*branches+branch])))).collect());
        }}
        for &index in &document.empty {
            empty.push((0..branches).map(|branch|f64::from(packed[index*branches+branch])).collect());
        }
    }
    (positive,empty)
}


/// Immutable source annotation tables, uploaded once. Partial sources only reject
/// rated tuples or wrong mention edges; exhaustive ReDocRED keeps ambiguous aliases unknown.
struct SourceTruth {
    first_owner: usize,
    owners: usize,
    positive: Tensor<2, Int>,
    negative: Tensor<2, Int>,
    ambiguous: Tensor<2, Int>,
    aliases: Tensor<2, Int>,
    relation_mentions: Tensor<2, Int>,
    allowed: Tensor<1, Bool>,
    exhaustive: bool,
    negative_values: Vec<[usize; 5]>,
}

fn tuple_table(values: &[[usize; 5]], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(values.iter().flatten().map(|&value| value as i64)
        .collect::<Vec<_>>(), [values.len(), 5]), (device, burn::tensor::DType::I64))
}

fn span_table(values: impl Iterator<Item = (usize, usize)>, device: &Device) -> Tensor<2, Int> {
    let values = values.flat_map(|(start, end)| [start as i64, end as i64]).collect::<Vec<_>>();
    let rows = values.len() / 2;
    Tensor::from_data(TensorData::new(values, [rows, 2]), (device, burn::tensor::DType::I64))
}

fn source_truth(documents: &[Document], examples: &[ProductionExample],
    config: &RelationExtractorConfig, slots: usize, device: &Device) -> Result<Vec<SourceTruth>, String> {
    documents.iter().map(|document| {
        let example = &examples[document.example];
        let record = &example.record;
        let mut aliases = BTreeMap::<(usize, usize), BTreeSet<usize>>::new();
        for (entity, value) in record.entities.iter().enumerate() {
            for mention in &value.mentions {
                aliases.entry((mention.start, mention.end)).or_default().insert(entity);
            }
        }
        let ambiguous = aliases.iter().filter(|(_, entities)| entities.len() != 1)
            .flat_map(|(&(start, end), _)| [start as i64, end as i64]).collect::<Vec<_>>();
        let mut positive = BTreeSet::new();
        let mut negative = BTreeSet::new();
        let mut allowed = Vec::with_capacity(config.ontology.labels.len());
        for label in 0..config.ontology.labels.len() {
            allowed.push(label != config.no_relation_label()
                && crate::schema_domain::relation_target(config, &example.output_schema, label)?);
        }
        // Only annotated directed pairs are expanded, never the source tuple domain.
        let pairs = record.relations.iter().map(|relation| (relation.subject, relation.object))
            .collect::<BTreeSet<_>>();
        for (subject, object) in pairs {
            for (label, &legal) in allowed.iter().enumerate() {
                if !legal { continue; }
                let native = crate::schema_domain::native_label(config,&example.output_schema,label)?;
                let Some(value) = record.relation_judgement(subject, object, native) else { continue; };
                // Exhaustive false values use the default mask rather than an E²R table.
                if !value && unmatched_empty_known(&record.source) { continue; }
                for (&subject_span, subject_ids) in &aliases {
                    if subject_ids.len() != 1 || !subject_ids.contains(&subject) { continue; }
                    for (&object_span, object_ids) in &aliases {
                        if object_ids.len() != 1 || !object_ids.contains(&object) { continue; }
                        let tuple = [subject_span.0, subject_span.1, object_span.0, object_span.1, label];
                        if value { positive.insert(tuple); } else { negative.insert(tuple); }
                    }
                }
            }
        }
        if let Some(tuples)=&example.checked_negatives {negative.extend(tuples.iter().copied());}
        let positive = positive.into_iter().collect::<Vec<_>>();
        let negative_values = negative.into_iter().collect::<Vec<_>>();
        Ok(SourceTruth {
            first_owner: document.row * slots + document.queries.start,
            owners: document.queries.len(), positive: tuple_table(&positive, device),
            negative: tuple_table(&negative_values, device),
            ambiguous: Tensor::from_data(TensorData::new(ambiguous.clone(), [ambiguous.len() / 2, 2]), (device, burn::tensor::DType::I64)),
            aliases: span_table(aliases.keys().copied(), device),
            relation_mentions: span_table(super::head_targets::boundary_error_mentions(record), device),
            allowed: Tensor::from_data(TensorData::new(allowed, [config.ontology.labels.len()]), device),
            exhaustive: unmatched_empty_known(&record.source), negative_values,
        })
    }).collect()
}

/// Equality is tiled over uploaded source records; no proposal coordinates leave the GPU.
fn table_membership<const F: usize>(values: Tensor<2, Int>, table: &Tensor<2, Int>) -> Tensor<1, Bool> {
    let rows = values.dims()[0];
    let count = table.dims()[0];
    if rows == 0 || count == 0 {
        return Tensor::<1, Int>::zeros([rows], &values.device()).equal_elem(1);
    }
    let mut output = Vec::new();
    for start in (0..rows).step_by(4096) {
        let stop = (start + 4096).min(rows);
        let size = stop - start;
        let values = values.clone().slice([start..stop]).reshape([size, 1, F]);
        let mut matches = Tensor::<1, Int>::zeros([size], &values.device()).equal_elem(1);
        for first in (0..count).step_by(32) {
            let end = (first + 32).min(count);
            let tile = table.clone().slice([first..end]).reshape([1, end - first, F]);
            let equal = values.clone().equal(tile.expand([size, end - first, F]))
                .int().sum_dim(2).equal_elem(F as i64).int().sum_dim(1).greater_elem(0).reshape([size]);
            matches = matches.bool_or(equal);
        }
        output.push(matches);
    }
    Tensor::cat(output, 0)
}

/// Compare raw spans with positive-relation mentions in device tiles, excluding every exact alias.
fn boundary_error_mask(values: Tensor<2, Int>, exact_alias: Tensor<1, Bool>, truth: &SourceTruth) -> Tensor<1, Bool> {
    let rows = values.dims()[0];
    let count = truth.relation_mentions.dims()[0];
    if rows == 0 || count == 0 {
        return Tensor::<1, Int>::zeros([rows], &values.device()).equal_elem(1);
    }
    let mut output = Vec::new();
    for first in (0..rows).step_by(4096) {
        let stop = (first + 4096).min(rows);
        let size = stop - first;
        let start = values.clone().slice([first..stop, 0..1]);
        let end = values.clone().slice([first..stop, 1..2]);
        let mut matches = Tensor::<1, Int>::zeros([size], &values.device()).equal_elem(1);
        for offset in (0..count).step_by(32) {
            let last = (offset + 32).min(count);
            let width = last - offset;
            let mention_start = truth.relation_mentions.clone().slice([offset..last, 0..1]).reshape([1, width]);
            let mention_end = truth.relation_mentions.clone().slice([offset..last, 1..2]).reshape([1, width]);
            let overlaps = start.clone().lower(mention_end.clone().expand([size, width]))
                .bool_and(end.clone().greater(mention_start.clone().expand([size, width])))
                .bool_and(start.clone().lower(mention_start.expand([size, width]))
                    .bool_or(end.clone().greater(mention_end.expand([size, width]))))
                .int().sum_dim(1).greater_elem(0).reshape([size]);
            matches = matches.bool_or(overlaps);
        }
        output.push(matches.bool_and(start.lower(end).reshape([size])));
    }
    Tensor::cat(output, 0).bool_and(exact_alias.bool_not())
}

fn pool_values(pool: &dre_relations::triplet_head::GpuCandidatePool, truth: &SourceTruth) -> Tensor<2, Int> {
    let end = truth.first_owner + truth.owners;
    let width = pool.valid.dims()[1];
    Tensor::cat(vec![
        pool.raw_spans.clone().slice([truth.first_owner..end]).reshape([truth.owners * width, 4]),
        pool.coordinate(0).cast(burn::tensor::IntDType::I64).slice([truth.first_owner..end]).reshape([truth.owners * width, 1]),
    ], 1)
}

/// Return known-false rows and their exact, unambiguous real-entity subset.
fn source_false_masks(pool: &dre_relations::triplet_head::GpuCandidatePool, truth: &SourceTruth)
    -> (Tensor<2, Bool>, Tensor<2, Bool>) {
    let width = pool.valid.dims()[1];
    let rows = truth.owners * width;
    let values = pool_values(pool, truth);
    let positive = table_membership::<5>(values.clone(), &truth.positive);
    let ambiguous = table_membership::<2>(values.clone().slice([0..rows, 0..2]), &truth.ambiguous)
        .bool_or(table_membership::<2>(values.clone().slice([0..rows, 2..4]), &truth.ambiguous));
    let subject_alias = table_membership::<2>(values.clone().slice([0..rows, 0..2]), &truth.aliases);
    let object_alias = table_membership::<2>(values.clone().slice([0..rows, 2..4]), &truth.aliases);
    let real_entities = subject_alias.clone().bool_and(object_alias.clone())
        .bool_and(ambiguous.clone().bool_not()).reshape([truth.owners, width]);
    let negative = if truth.exhaustive {
        ambiguous.bool_not()
    } else {
        table_membership::<5>(values.clone(), &truth.negative)
            .bool_or(boundary_error_mask(values.clone().slice([0..rows, 0..2]), subject_alias, truth))
            .bool_or(boundary_error_mask(values.clone().slice([0..rows, 2..4]), object_alias, truth))
    };
    let relation = values.slice([0..rows, 4..5]).reshape([rows]).mask_fill(
        pool.valid.clone().slice([truth.first_owner..truth.first_owner + truth.owners])
            .reshape([rows]).bool_not(), 0);
    let legal = truth.allowed.clone().select(0, relation);
    let known_false = negative.bool_and(positive.bool_not()).bool_and(legal)
        .reshape([truth.owners, width])
        .bool_and(pool.valid.clone().slice([truth.first_owner..truth.first_owner + truth.owners]));
    let real_entity_false = known_false.clone().bool_and(real_entities);
    (known_false, real_entity_false)
}


struct MatchingDocument {
    posterior: Vec<f64>,
    raw: Vec<Vec<Vec<f64>>>,
    raw_empty: Vec<Vec<f64>>,
    exhaustive: bool,
}

impl MatchingDocument {
    /// Complete gold-event log-probability of `target` at `query`, mixed over root branches.
    fn event_log_p(&self, target: usize, query: usize) -> f64 {
        host_log_union(self.posterior.iter().zip(&self.raw[target][query]).map(|(&a, &b)| a + b))
    }

    fn objective(&self, assignment: &[usize]) -> f64 {
        let mut matched = vec![false; self.raw_empty.len()];
        for &query in assignment { matched[query] = true; }
        -host_log_union(self.posterior.iter().enumerate().map(|(branch, &posterior)| {
            let positive = assignment.iter().enumerate()
                .map(|(target, &query)| self.raw[target][query][branch]).sum::<f64>();
            let empty = if self.exhaustive {
                self.raw_empty.iter().enumerate().filter(|(query, _)| !matched[*query])
                    .map(|(_, event)| event[branch]).sum::<f64>()
            } else { 0.0 };
            posterior + positive + empty
        }))
    }

    /// One-to-one gold-to-slot assignment for the coupled primary objective.
    fn assign(&self) -> Result<Vec<usize>, String> {
        let costs = (0..self.raw.len()).map(|target| (0..self.raw_empty.len())
            .map(|query| -self.event_log_p(target, query)).collect::<Vec<_>>()).collect::<Vec<_>>();
        let initial = match_complete_costs(&costs)?;
        if !self.objective(&initial).is_finite() { return Err("non-finite coupled primary matching objective".into()); }
        Ok(improve_assignment(&costs, initial, |assignment| self.objective(assignment)))
    }
}

#[allow(clippy::too_many_arguments)]
fn matching(step: &dre_relations::triplet_head::TripletStep,
    documents: &[Document], gold: &[Vec<GoldTriplet>], examples: &[ProductionExample],
    supervision: &MatchingInventory, roots: &Tensor<2>)
    -> Result<Vec<Vec<usize>>, String> {
    if gold.iter().all(Vec::is_empty) { return Ok(vec![Vec::new(); documents.len()]); }
    let step = step.without_autodiff();
    let root_posterior = step.prepared().root_log_posterior();
    let branches = root_posterior.dims()[2];
    assert_eq!(roots.dims(), [supervision.records.len(), branches]);
    let (raw, raw_empty) = matching_raw_roots(supervision, &host(roots.clone().inner()), branches);
    let posterior = host(root_posterior);
    let capacity = step.circuit.documents();
    let (mut first, mut first_empty) = (0, 0);
    documents.iter().zip(gold).map(|(document, targets)| {
        let count = document.queries.len();
        if targets.is_empty() { first_empty += count; return Ok(Vec::new()); }
        let end = first + targets.len() * count;
        let end_empty = first_empty + count;
        let root = (document.row * capacity + document.document) * branches;
        let data = MatchingDocument {
            posterior: posterior[root..root + branches].iter().map(|&value| f64::from(value)).collect(),
            raw: raw[first..end].chunks_exact(count).map(<[_]>::to_vec).collect(),
            raw_empty: raw_empty[first_empty..end_empty].to_vec(),
            exhaustive: unmatched_empty_known(&examples[document.example].record.source),
        };
        first = end;
        first_empty = end_empty;
        data.assign()
    }).collect()
}

/// CUDA attribution replays (tests only) keep one named loss term's gradient and detach the
/// rest with unchanged values; everywhere else this is the identity.
#[cfg(all(test,feature="cuda"))]
fn attribution(term:&str,value:Tensor<1>)->Tensor<1> {
    if crate::train::production_loop::production_update_replay_tests::attribution_keeps(term) {value} else {value.detach()}
}
#[cfg(not(all(test,feature="cuda")))]
fn attribution(_term:&str,value:Tensor<1>)->Tensor<1> {value}

/// Each head graph is consumed immediately; encoder output adjoints are accumulated detached.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, relation_inventory:&crate::model::PreparedRelationInventory,
    network: &CountNetwork, device: &Device) -> Result<JointObjective, String> {
    let objective_phase=profile::phase("objective",||device.clone());
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids,
        [physical.placement.len(), physical.tokens]), device);
    let encoded={let _phase=profile::phase("encoder",||device.clone());model.encode(&input,&layout)};
    let relations={let _phase=profile::phase("relation_encoder",||device.clone());
        model.encode_prepared_relations(relation_inventory)};
    let mut result=rollout(model, config, examples, physical, step, rng_seed, rng_seed, occurrence_offset,
        layout, encoded, relations, tokens, network, GradientLifecycle::Streaming)?;
    if let Some(timer)=objective_phase {result.timing=timer.finish();}
    Ok(result)
}

/// Documents with their queries on `sets` (physical rows of each document's slot set).
fn set_documents(documents: &[Document], sets: &SlotSets) -> Vec<Document> {
    let queries = sets.plan.slots_per_row();
    documents.iter().map(|document| {
        let owners = sets.document_owners(document.row, document.document);
        Document { queries: owners.start - document.row * queries..owners.end - document.row * queries, ..document.clone() }
    }).collect()
}

/// Confident errors of `state` against the clean document X (EMPTY at and above C on an exhaustive
/// document; a partial document's slots above its labelled prefix have no target), keyed by
/// (row, document, slot): five (confident wrong, correct) field flags.
fn confident_errors(state: &FieldState, sets: &SlotSets, documents: &[Document], clean: &[Vec<FieldAssignment>],
    exhaustive: &[bool], no_relation: usize) -> Result<BTreeMap<(usize, usize, usize), [(bool, bool); 5]>, String> {
    let empty = FieldAssignment { relation: no_relation, endpoints: [dre_relations::PointerEndpoint { token: 0, byte_offset: 0 }; 4] };
    let mut assignments = vec![None; sets.owners()];
    for (index, document) in documents.iter().enumerate() {
        for (slot, owner) in sets.document_owners(document.row, document.document).enumerate() {
            assignments[owner] = clean[index].get(slot).cloned().or_else(|| exhaustive[index].then(|| empty.clone()));
        }
    }
    let (targets, valid) = canonical_clean_targets(state, &sets.reference, &assignments, no_relation)?;
    let (wrong, correct) = state_error_flags(state, &targets, &valid);
    // Bool storage differs by backend (u8 on CUDA), so read the flags back as floats.
    let flags = |value: Tensor<2, Bool>| host(value.float().inner()).into_iter().map(|flag| flag > 0.5).collect::<Vec<bool>>();
    let (wrong, correct) = (flags(wrong), flags(correct));
    let mut result = BTreeMap::new();
    for document in documents {
        for (slot, owner) in sets.document_owners(document.row, document.document).enumerate() {
            result.insert((document.row, document.document, slot), std::array::from_fn(|field| (wrong[owner * 5 + field], correct[owner * 5 + field])));
        }
    }
    Ok(result)
}

/// The production rollout; the test oracle changes only graph lifetime, never any loss or transition.
/// `completion_seed` keys the exhaustive documents' completion draws (production: `rng_seed`).
#[allow(clippy::too_many_arguments)]
fn rollout(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample],
    physical: &PlannedMicrobatch, step: usize, rng_seed: u64, completion_seed: u64, occurrence_offset: usize,
    layout: BatchLayout, encoded: dre_encoder::EncoderOutput, encoded_relations:Tensor<2>, tokens: usize,
    network: &CountNetwork, lifecycle: GradientLifecycle) -> Result<JointObjective, String> {
    let device = &encoded.h_final.device();
    let streaming = lifecycle.streaming();
    let mut result = JointObjective::zero(device, tokens);
    let count_started = std::time::Instant::now();
    let mut documents = Vec::new();
    for (row, indices) in physical.placement.iter().enumerate() {
        let mut first_token = 0;
        for (document, &example) in indices.iter().enumerate() {
            documents.push(Document { example, row, document, first_token, queries: 0..0 });
            first_token += examples[example].tokenized.len();
        }
    }
    let offsets = documents.iter().map(|document| examples[document.example].tokenized.tokens().iter()
        .map(|token| (token.raw.start(), token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let sources = documents.iter().zip(&offsets).map(|(document, offsets)| SourcePointerDocument {
        row: document.row, document: document.document, first_token: document.first_token,
        text: &examples[document.example].record.text, token_offsets: offsets,
    }).collect::<Vec<_>>();
    let byte_classes = dre_relations::source_byte_bucket(offsets.iter().flatten()
        .map(|&(start, end)| end - start + 1).max().unwrap_or(1));
    result.byte_classes=byte_classes;
    let allowed = documents.iter().map(|document| Ok((document.row, document.document,
        crate::schema_domain::schema_domain(config, Some(examples[document.example].output_schema.as_str()))?.labels().to_vec())))
        .collect::<Result<Vec<_>, String>>()?;
    let mut document_keys=physical.placement.iter().map(|row|vec![0;row.len()]).collect::<Vec<_>>();
    for document in &documents {
        document_keys[document.row][document.document]=source_key(&examples[document.example],step,occurrence_offset+document.example,rng_seed);
    }
    let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
    let train_source = device.is_autodiff() && !config.train.freeze_encoder;
    let mut early_adjoint:Option<Tensor<3>>=None;
    let mut final_adjoint:Option<Tensor<3>>=None;
    let encoded_relations=if train_source {encoded_relations}else{encoded_relations.detach()};
    // The retained oracle reads this leaf's adjoint without detaching the encoder graph.
    #[cfg(test)]
    let relation_probe=(!streaming&&train_source).then(||Tensor::zeros(encoded_relations.dims(),device).require_grad());
    #[cfg(test)]
    let encoded_relations=match &relation_probe{Some(probe)=>encoded_relations+probe.clone(),None=>encoded_relations};
    let mut relation_adjoint:Option<Tensor<2>>=None;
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
    let normalization_documents=examples.len().max(1);
    let supervised=!documents.is_empty();
    let mut retained_loss:Option<Tensor<1>>=None;
    let collect_circuit_flows=device.is_autodiff()&&supervised;
    let mut circuit_flows:Option<LogCircuitFlows>=None;
    let mut metric_values=vec![0.0f32;JOINT_METRIC_VALUES];
    let detached=model.valid();
    let labels=encoded_relations.dims()[0];let no_relation=config.no_relation_label();
    let source_plan=SlotPlan::queries(&layout.host,&physical.placement.iter().map(|row|vec![1;row.len()]).collect::<Vec<_>>())
        .map_err(|error|error.to_string())?;
    let detached_context={
        let _phase=profile::phase("pointer_support",||device.clone());
        SourcePointerContext::new_padded(&source_plan,encoded.h_final.clone().inner(),&sources,
            detached.denoiser.pointer_head.none.val(),byte_classes)?
    };
    let set_source=SetSource{layout:&layout.host,source:&detached_context,allowed,labels,no_relation,device:device.clone()};
    let mut detached_cache=detached.denoiser.prepare(encoded.h_early.clone().inner(),encoded.h_final.clone().inner(),&layout);
    detached_cache.token_priors=Some(token_priors.each_ref().map(|t|t.clone().inner()));
    detached_cache.span_prior=Some((detached.mention_head.clone(),
        dre_relations::span_prior::SpanPriorCache::from_source(source_prior.cache.source.clone().inner(),&layout)));
    let relations_detached=encoded_relations.clone().inner();
    let detached_step=|sets:&SlotSets,state:&FieldState,cache:&dre_relations::TripletSourceCache|detached.denoiser.step(&sets.plan,&sets.slots,cache,
        &sets.context,&relations_detached,&sets.domains,state,&sets.reference,None);
    // H049 count fields (design §23): one per document, all at H.
    let mut feature_rows=vec![Vec::new();physical.placement.len()];
    for document in &documents {feature_rows[document.row].push((document.first_token,examples[document.example].tokenized.len()));}
    let features=pooled_document_features(&encoded.h_final.clone().inner(),&feature_rows)?;
    let mut counts=physical.placement.iter().map(|row|Vec::with_capacity(row.len())).collect::<Vec<Vec<DocumentCount>>>();
    for (document,features) in documents.iter().zip(features) {
        let example=&examples[document.example];
        counts[document.row].push(DocumentCount::hidden(triplet_slot_count(example),features,example.tokenized.len(),
            document_keys[document.row][document.document])?);
    }
    let gold=documents.iter().map(|document|{let example=&examples[document.example];
        gold_triplets(example,config,&detached_context,&Document{queries:0..triplet_slot_count(example),..document.clone()})})
        .collect::<Result<Vec<_>,_>>()?;
    let exhaustive=documents.iter().map(|document|unmatched_empty_known(&examples[document.example].record.source)).collect::<Vec<_>>();
    // Call one at H holds the materialised prefix and the gold prefix.
    let mut sizes=counts.iter().map(|row|row.iter().map(|count|SetSize::of(&count.state)).collect::<Vec<_>>()).collect::<Vec<_>>();
    for (document,gold) in documents.iter().zip(&gold) {
        let size=&mut sizes[document.row][document.document];size.size=size.size.max(gold.len());
    }
    let mut sets=set_source.sets(sizes)?;
    let mut state=sets.hidden_state(&set_source)?;
    let mut first={
        let _phase=profile::phase("detached_hidden_step",||device.clone());
        detached_step(&sets,&state,&detached_cache)?
    };
    // The source-false and explicit partial-negative auxiliaries score these retained proposals;
    // gold-to-slot assignment no longer reads them (gold facts take the prefix in source order).
    let mut pool=dre_relations::triplet_head::GpuCandidatePool::new(&sets.plan,no_relation,&encoded.h_final.clone().inner().device());
    let draws={
        let _phase=profile::phase("auxiliary_proposals",||device.clone());
        detached.denoiser.propose_with_draws(&first,&sets.context,&mut pool,&document_keys,&sets.logical_ids,rng_seed,0,false,40)?
    };
    let prefix_events=|sets:&SlotSets|{
        let mut events=RawEvents::default();
        for (document,gold) in documents.iter().zip(&gold) {
            push_prefix_events(&mut events,gold,|slot|sets.owner(document.row,document.document,slot).expect("prefix slots are present"));
        }
        events
    };
    let mut detached_passes=1;
    // Exhaustive documents only (design §24.2): the canonical completion over the gold alternatives
    // through the count node at H, (z, C = L) from π κ Π p_i(B_i | z, H, pos), then the slots given z;
    // log r uses the same law. A partial document draws nothing: its labelled slots are corrupted
    // from their representative alternatives and its other slots and count carry no observation.
    let completion_phase=profile::phase("training_completion",||device.clone());
    let roots=first.prepared().root_states();
    // The count-node inputs and the observed event B (gold prefix factors) of each document on one frame.
    let observe=|frame:&dre_relations::triplet_head::TripletStep,sets:&SlotSets|
        ->Result<(Vec<Vec<_>>,Vec<ObservedCount>),String>{
        let inputs=count_inputs(frame,sets,&counts,network)?;
        let events=prefix_events(sets);
        let factors=if events.group_count==0 {Vec::new()} else {
            host_rows(host(frame.count_raw_event_factors(&events.tensors(device),&events.bytes).inner()),roots)};
        let mut group=0;
        let observed=documents.iter().enumerate().map(|(index,document)|{
            let prefix=factors[group..group+gold[index].len()].to_vec();group+=gold[index].len();
            ObservedCount::new(inputs[document.row][document.document].capacity(),prefix,exhaustive[index])
        }).collect();
        Ok((inputs,observed))
    };
    let (inputs,observed)=observe(&first,&sets)?;
    let mut choices=physical.placement.iter().map(|row|vec![(0,0);row.len()]).collect::<Vec<_>>();
    for (index,document) in documents.iter().enumerate() {
        if !exhaustive[index] {continue;}
        let posterior=inputs[document.row][document.document].posterior(&observed[index].exact);
        let count=&counts[document.row][document.document];
        let uniform=CountRandom::new(count.key,completion_seed,COUNT_COMPLETION_PURPOSE,count.state.time()).uniform();
        choices[document.row][document.document]=posterior.draw(uniform).ok_or("the observed count event has no mass at H")?;
    }
    let minimum=choices.iter().map(|row|row.iter().map(|&(_,count)|count).collect::<Vec<_>>()).collect::<Vec<_>>();
    // Phase-2 rows join hidden and leave the existing readouts unchanged in exact arithmetic, but the
    // extended batch shape changes float rounding: B is measured again on the frame that completes X,
    // so log r compares both on one frame.
    let (inputs,observed)=if let Some(sizes)=extended_sizes(&sets,&minimum) {
        (sets,state,pool)=sets.moved(&set_source,sizes,&state,&pool)?;
        detached_cache.reset_slot_metadata();first=detached_step(&sets,&state,&detached_cache)?;detached_passes+=1;
        observe(&first,&sets)?
    } else {(inputs,observed)};
    let mut events=RawEvents::default();
    for ((document,gold),&exhaustive) in documents.iter().zip(&gold).zip(&exhaustive) {if exhaustive {
        push_prefix_events(&mut events,gold,|slot|sets.owner(document.row,document.document,slot).expect("prefix slots are present"));
    }}
    let completed=if exhaustive.contains(&true) {
        first.complete_counted(&events.tensors(device),&events.bytes,&sets.reference,&choices,&document_keys,&sets.logical_ids,completion_seed,43)?
    } else {vec![None;sets.owners()]};
    let (complete,complete_bytes)=first.positive_raw_events(&completed,&sets.reference)?;
    let complete_factors=if complete.groups==0 {Vec::new()} else {
        host_rows(host(first.count_raw_event_factors(&complete,&complete_bytes).inner()),roots)};
    let mut complete_group=vec![None;sets.owners()];
    for (group,&owner) in complete.group_owners().iter().enumerate() {complete_group[owner as usize]=Some(group);}
    let mut clean=Vec::with_capacity(documents.len());let mut log_r=Vec::with_capacity(documents.len());
    for (index,document) in documents.iter().enumerate() {
        if !exhaustive[index] {
            log_r.push(0.0);clean.push(gold[index].iter().map(GoldTriplet::representative).collect());continue;
        }
        let (_,count)=choices[document.row][document.document];
        let owners=(0..count).map(|slot|sets.owner(document.row,document.document,slot).expect("completed slots are present")).collect::<Vec<_>>();
        let prefix=owners.iter().map(|&owner|complete_group[owner].map(|group|complete_factors[group].clone())
            .ok_or("completed slot below C is not positive")).collect::<Result<Vec<_>,_>>()?;
        let inputs=&inputs[document.row][document.document];
        let law=inputs.posterior(&CountEvent{min:count,max:count,prefix});
        let observed_mass=inputs.posterior(&observed[index].exact).log_mass;
        let value=law.log_mass-observed_mass;
        if !value.is_finite()||value>dre_relations::joint_circuit::EVENT_NLL_ROUNDOFF_TOLERANCE {
            return Err(format!("non-finite triplet objective: canonical completion probability is nonfinite or exceeds one \
                (log P(X|H)-log P(B|H)={value:e}, log P(X|H)={}, log P(B|H)={observed_mass}, L={}, C={count}, M={}, slots={})",
                law.log_mass,gold[index].len(),counts[document.row][document.document].state.materialised(),
                sets.sizes[document.row][document.document].size));
        }
        log_r.push(value);result.count.completion_count+=count as f64;
        clean.push(owners.iter().map(|&owner|completed[owner].clone().ok_or("completed slot has no clean value")).collect::<Result<Vec<_>,_>>()?);
    }
    drop(completion_phase);
    // Product-form corruption at each document's seed time: the count field, then slots below M(c_s).
    // A partial document always takes the direct term at its drawn time (no own branch: that branch
    // shows the model its own reverse draws for unlabelled slots).
    let training_draws=training_draws(&documents,&document_keys,rng_seed,step).into_iter().zip(&exhaustive)
        .map(|(draw,&exhaustive)|if exhaustive {draw} else {TrainingDraw{direct:true,seed:draw.target,..draw}}).collect::<Vec<_>>();
    // The direct branch scores the complete document X only where the count is observed
    // (exhaustive sources); on partial documents it scores the observed event B (design §24.2).
    let complete_target=training_draws.iter().zip(&exhaustive).map(|(draw,&exhaustive)|draw.direct&&exhaustive).collect::<Vec<_>>();
    let mut seed_sizes=sets.sizes.clone();
    for (index,(document,draw)) in documents.iter().zip(&training_draws).enumerate() {
        let count=&mut counts[document.row][document.document];
        let clean_count=clean[index].len();
        seed_sizes[document.row][document.document]=if exhaustive[index] {
            count.state=count.state.corrupt(clean_count,draw.seed,&mut CountRandom::new(count.key,rng_seed,COUNT_CORRUPTION_PURPOSE,draw.seed))?;
            let size=SetSize::of(&count.state);
            if complete_target[index] {SetSize{size:size.size.max(clean_count),..size}} else {size}
        } else {
            // The count stays at H; exactly the L labelled slots are materialised. Rows up to M(H)
            // stay present without a state for the auxiliaries.
            SetSize{size:SetSize::of(&count.state).size.max(clean_count),materialised:clean_count}
        };
    }
    let seed_sets=set_source.sets(seed_sizes)?;
    let empty_value=FieldAssignment{relation:no_relation,endpoints:[dre_relations::PointerEndpoint{token:0,byte_offset:0};4]};
    let mut seed_assignments=vec![None;seed_sets.owners()];let mut seed_times=vec![TRAINING_TIMES;seed_sets.owners()];
    for ((document,draw),clean) in documents.iter().zip(&training_draws).zip(&clean) {
        for slot in 0..seed_sets.sizes[document.row][document.document].materialised {
            let owner=seed_sets.owner(document.row,document.document,slot).expect("materialised slot is present");
            seed_assignments[owner]=Some(clean.get(slot).cloned().unwrap_or_else(||empty_value.clone()));seed_times[owner]=draw.seed;
        }
    }
    state=FieldState::corrupt(&seed_sets.plan,&seed_sets.domains,&seed_sets.reference,labels,no_relation,
        &seed_assignments,&seed_times,&document_keys,rng_seed,44)?;
    pool=pool.carried(&seed_sets.plan,&seed_sets.pool_rows(&sets));sets=seed_sets;detached_cache.reset_slot_metadata();
    drop(first);
    let seed_errors=confident_errors(&state,&sets,&documents,&clean,&exhaustive,no_relation)?;
    // Own branch: detached reverse calls with the same births and removals as extraction (D6).
    let mut executed_prefix=vec![0usize;documents.len()];
    loop {
        let moving=documents.iter().zip(&training_draws).map(|(document,draw)|
            !draw.direct&&counts[document.row][document.document].state.time()>draw.target).collect::<Vec<_>>();
        if !moving.contains(&true) {break;}
        let _phase=profile::phase("training_prefix_step",||device.clone());
        let mut frame=detached_step(&sets,&state,&detached_cache)?;
        let inputs=count_inputs(&frame,&sets,&counts,network)?;
        let (_,draws)=count_draws(&inputs,&counts,rng_seed)?;
        let mut choices=physical.placement.iter().map(|row|vec![None;row.len()]).collect::<Vec<_>>();
        let mut minimum=physical.placement.iter().map(|row|vec![0;row.len()]).collect::<Vec<_>>();
        for (document,&moving) in documents.iter().zip(&moving) {if moving {
            let draw=draws[document.row][document.document];
            choices[document.row][document.document]=Some(draw);minimum[document.row][document.document]=draw.1;
        }}
        if let Some(sizes)=extended_sizes(&sets,&minimum) {
            (sets,state,pool)=sets.moved(&set_source,sizes,&state,&pool)?;
            detached_cache.reset_slot_metadata();frame=detached_step(&sets,&state,&detached_cache)?;detached_passes+=1;
        }
        result.count.slot_calls+=sets.plan.slot_count();
        let (next,next_state,next_pool,moves)=reverse_call(&frame,&sets,&state,&pool,&mut counts,&choices,&document_keys,rng_seed,45,&set_source)?;
        for (index,(document,&moving)) in documents.iter().zip(&moving).enumerate() {if moving {
            let moves=moves[document.row][document.document];
            result.count.reverse_calls+=1;result.count.births+=moves.births;result.count.removals+=moves.removals;executed_prefix[index]+=1;
        }}
        (sets,state,pool)=(next,next_state,next_pool);detached_cache.reset_slot_metadata();detached_passes+=1;
    }
    // The attached set holds every slot its loss reads: 0..max(M, C) where the complete document is
    // scored, 0..max(M, L) where the observed event is.
    let minimum=documents.iter().zip(&complete_target).zip(&clean).zip(&gold).fold(
        physical.placement.iter().map(|row|vec![0;row.len()]).collect::<Vec<_>>(),|mut minimum,(((document,&complete),clean),gold)|{
            minimum[document.row][document.document]=if complete {clean.len()} else {gold.len()};minimum});
    if let Some(sizes)=extended_sizes(&sets,&minimum) {(sets,state,pool)=sets.moved(&set_source,sizes,&state,&pool)?;}
    let attached_documents=set_documents(&documents,&sets);
    let attached_errors=confident_errors(&state,&sets,&documents,&clean,&exhaustive,no_relation)?;
    let mut error_metrics=[0.0f32;4];
    for (key,seed) in &seed_errors {for (field,&(wrong,_)) in seed.iter().enumerate() {
        if !wrong {continue;}
        error_metrics[0]+=1.0;
        if attached_errors.get(key).is_some_and(|flags|flags[field].1) {error_metrics[2]+=1.0;} else {error_metrics[3]+=1.0;}
    }}
    error_metrics[1]=attached_errors.values().flatten().filter(|(wrong,_)|*wrong).count() as f32;
    let time_inputs=host(state.time_features.clone().inner());
    let queries=sets.plan.slots_per_row();
    for (index,(document,draw)) in attached_documents.iter().zip(&training_draws).enumerate() {
        let key=document_keys[document.row][document.document];
        let mut identity=vec![(key & 0xffff) as f32,((key>>16)&0xffff) as f32,
            ((key>>32)&0xffff) as f32,((key>>48)&0xffff) as f32,
            draw.direct as u8 as f32,draw.target as f32,draw.seed as f32,
            draw.prefix() as f32,executed_prefix[index] as f32];
        for query in document.queries.clone() {
            let owner=document.row*queries+query;
            identity.push(sets.logical_ids[owner] as f32);
            identity.extend_from_slice(&time_inputs[owner*15..owner*15+15]);
        }
        profile::phase_values("training_document_draw",&identity);
    }
    let truth = source_truth(&attached_documents, examples, config, queries, device)?;
    let negative_events=partial_negative_events(&sets.context,&attached_documents,&truth,&gold,queries,normalization_documents);
    let auxiliary_inventory=source_auxiliary_inventory(examples,config,&attached_documents,&sets.context,&gold)?;
    let terms=documents.iter().zip(&training_draws).enumerate().map(|(index,(document,draw))|CountTerm{
        row:document.row,document:document.document,direct:draw.direct,
        complete:complete_target[index].then_some((clean[index].len(),log_r[index])),
        facts:gold[index].len(),exhaustive:exhaustive[index]}).collect::<Vec<_>>();
    let mut direct_clean=vec![None;sets.owners()];
    for ((document,&complete),clean) in documents.iter().zip(&complete_target).zip(&clean) {if complete {
        for (slot,value) in clean.iter().enumerate() {direct_clean[sets.owner(document.row,document.document,slot).expect("clean slots are present")]=Some(value.clone());}
    }}
    let gold_events=prefix_events(&sets);
    let query_rows=sets.plan.slot_count();
    let state=state.detached_for(device.is_autodiff());let reference=sets.reference.detached_for(device.is_autodiff());
    result.count.seconds+=count_started.elapsed().as_secs_f64();
    drop(set_source);drop(detached_cache);drop(detached);
    {
        let pass_index=0;
        let _pass_context=profile::phase_scope(None,Some(1));
        let denoising_phase=profile::phase("denoising_pass",||device.clone());
        let prepare_phase=profile::phase("denoising_pass.prepare",||device.clone());
        let early = if streaming { encoded.h_early.clone().detach() } else { encoded.h_early.clone() };
        let final_ = if streaming { encoded.h_final.clone().detach() } else { encoded.h_final.clone() };
        let early = if train_source && streaming { early.require_grad() } else { early };
        let final_ = if train_source && streaming { final_.require_grad() } else { final_ };
        let relations=if streaming {encoded_relations.clone().detach()}else{encoded_relations.clone()};
        let relations=if train_source&&streaming {relations.require_grad()}else{relations};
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
        let context=sets.context.with_source_values(final_.clone(),model.denoiser.pointer_head.none.val())?;
        drop(detached_context);
        drop(prepare_phase);
        let step={let _phase=profile::phase("denoising_pass.head",||device.clone());
            model.denoiser.step(&sets.plan,&sets.slots,&cache,&context,&relations,&sets.domains,&state,&reference,None)?};
        let objective={
            let _phase=profile::phase("denoising_pass.count_objective",||device.clone());
            let (complete,complete_bytes)=step.positive_raw_events(&direct_clean,&reference)?;
            let started=std::time::Instant::now();
            let objective=count::count_objective(&step,&sets,&terms,&counts,network,(&complete,&complete_bytes),
                (&gold_events.tensors(device),&gold_events.bytes),normalization_documents,collect_circuit_flows,&mut result.count)?;
            result.count.seconds+=started.elapsed().as_secs_f64();
            objective
        };
        circuit_flows=objective.flows.clone();
        let nll=objective.loss.clone();
        let auxiliary_scorer=count::TupleScorer::new(&step,&context,objective.inputs,
            &sets.reference,&sets.logical_ids);
        let posteriors=auxiliary_scorer.inputs.iter().map(|row|row.iter().map(|input|
            input.posterior(&CountEvent::unconstrained(input.capacity()))).collect()).collect::<Vec<_>>();
        let auxiliary_view=step.count_view(&posteriors,&sets.reference,&sets.logical_ids)?;
        let partial_negative={
            let _phase=profile::phase("denoising_pass.partial_negative",||device.clone());
            attribution("partial_negative",partial_negative_tuple_loss(&auxiliary_scorer,&pool,&negative_events,circuit_flows.as_mut())?)
        };
        let source_negative={
            let _phase=profile::phase("denoising_pass.source_false",||device.clone());
            attribution("source_negative",source_false_tuple_loss(&auxiliary_scorer,&pool,&truth,&negative_events,normalization_documents,circuit_flows.as_mut())?)
        };
        let negative=partial_negative.clone()+source_negative.clone();
        let coverage={
            let _phase=profile::phase("denoising_pass.coverage",||device.clone());
            attribution("coverage",coverage_loss(&step,&attached_documents,&gold,normalization_documents)*config.train.span_coverage_loss_weight)
        };
        let evidence=attribution("evidence",{let _phase=profile::phase("step.evidence_loss",||device.clone());
            evidence_loss(model,config,&cache,&context,&auxiliary_view,&attached_documents,&gold,
                normalization_documents)}*config.train.evidence_loss_weight);
        let (entity,duplicate,_,_)={let _phase=profile::phase("step.terminal_losses",||device.clone());
            terminal_auxiliaries(model, &context, &auxiliary_view,
                &auxiliary_inventory, normalization_documents)};
        let entity = attribution("entity", entity * config.train.alias_loss_weight);
        let duplicate = attribution("duplicate", duplicate * config.train.duplicate_loss_weight);
        // Coverage uses pre-circuit pointer logits. Entity uses source features;
        // duplicate bases and evidence's circuit-logP feature are already detached.
        // Their original neural losses remain attached, but add no intrinsic flow.
        let loss=nll.clone()+negative.clone()+coverage.clone()+entity.clone()+duplicate.clone()+evidence.clone();
        let metrics_phase=profile::phase("step.metrics_readback",||device.clone());
        let values=host(Tensor::cat(vec![loss.clone().inner(),nll.clone().inner(),coverage.clone().inner(),
            negative.clone().inner(),entity.clone().inner(),duplicate.clone().inner(),evidence.clone().inner(),
            draws.invalid_draws.float().inner(),partial_negative.inner(),source_negative.inner()],0));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("non-finite triplet objective at noise-conditioned attached pass: {values:?}"));
        }
        result.total = result.total + loss.clone().detach();
        let metric = &mut metric_values[pass_index * JOINT_METRIC_WIDTH..(pass_index + 1) * JOINT_METRIC_WIDTH];
        use DenoisingMetric as M;
        let known_targets=gold.iter().map(Vec::len).sum::<usize>();
        for (field,value) in [(M::Objective,values[1]),(M::KnownTargets,known_targets as f32),
            (M::InvalidDraws,values[7]),(M::TotalDraws,draws.total_draws as f32),
            (M::CoverageLoss,values[2]),(M::NegativeLoss,values[3]),(M::SameEntityLoss,values[4]),
            (M::DuplicateLoss,values[5]),(M::EvidenceLoss,values[6]),(M::QueryRows,query_rows as f32),
            (M::DetachedPasses,detached_passes as f32),(M::ProbabilityClamps,draws.probability_clamps as f32),
            (M::PartialNegativeLoss,values[8]),(M::SourceFalseLoss,values[9]),
            (M::OwnObservedLoss,objective.own_loss as f32)] {
            metric[field as usize]=value;
        }
        let valid=sets.slots.slot_valid.clone().inner().unsqueeze_dim::<3>(2);
        let means=feedback_metric_means(&step,valid.clone(),query_rows);
        for (index,value) in means.into_iter().enumerate() {
            metric[METRIC_FIELD_START+index]=value*query_rows as f32;
        }
        metric[METRIC_FIELD_START+10..METRIC_FIELD_START+15].copy_from_slice(
            &host((state.entropy().inner()*valid.clone()).sum_dim(0).sum_dim(1).reshape([5])));
        for (field,value) in [M::SeedConfidentWrongFields,M::AttachedStateConfidentWrongFields,
            M::PrefixConfidentErrorRecoveries,M::PrefixConfidentErrorsRemaining].into_iter().zip(&error_metrics) {
            metric[field as usize]=*value;
        }
        for document in &attached_documents {for query in document.queries.clone() {
            let owner=document.row*queries+query;
            for field in 0..15 {metric[METRIC_TIME_START+field]+=time_inputs[owner*15+field];}
        }}
        for (index,(document,draw)) in attached_documents.iter().zip(&training_draws).enumerate() {
            let values=objective.values[index];
            let complete_document=complete_target[index];
            let (complete,observed,positive)=(if complete_document {values.complete as f32} else {0.0},values.observed as f32,
                values.positive as f32);
            // The completion entropy is logged for every direct exhaustive document; log r enters the
            // loss only with J. Partial documents draw no completion (design §24.2).
            let log_r=if draw.direct&&exhaustive[index] {log_r[index] as f32} else {0.0};
            let weight=1.0/normalization_documents as f32;
            let steps=TRAINING_TIMES as f32;
            // 1/P(branch): 2 on exhaustive documents, 1 on partial documents (always direct).
            let branch=if exhaustive[index] {2.0} else {1.0};
            let direct_ce=if complete_document {branch*steps*complete*weight}else{0.0};
            let direct_entropy=if complete_document {branch*log_r*weight}else{0.0};
            let direct_observed=if draw.direct&&!complete_document {branch*steps*observed*weight}else{0.0};
            let own=if draw.direct {0.0}else{branch*observed*weight};
            let slots=document.queries.len();let facts=gold[index].len();
            let (empty_targets,unknown)=if exhaustive[index] {(slots-facts,0)} else {(0,slots-facts)};
            for (field,value) in [(M::DirectDocuments,draw.direct as u8 as f32),
                (M::OwnDocuments,(!draw.direct) as u8 as f32),(M::CompletionEntropy,-log_r*weight),
                (M::CompleteCe,complete*weight),(M::ObservedCe,observed*weight),
                (M::DirectCompleteLoss,direct_ce+direct_entropy),(M::DirectObservedLoss,direct_observed),
                (M::PositiveObservedCe,positive*weight),(M::EmptyObservedCe,(observed-positive)*weight),
                (M::CompleteMinusObservedCe,if complete_document {(complete-observed)*weight} else {0.0}),
                (M::PositiveTargets,facts as f32),(M::EmptyTargets,empty_targets as f32),(M::UnknownSlots,unknown as f32),
                (M::RequestedPrefixCalls,draw.prefix() as f32),(M::ExecutedPrefixCalls,executed_prefix[index] as f32)] {
                metric[field as usize]+=value;
            }
            metric[trajectory_metric_index(draw.direct,draw.origin(),draw.seed,draw.target)]+=1.0;
            for (field,value) in [1.0,complete*weight,observed*weight,direct_ce,direct_entropy,
                direct_observed,own].into_iter().enumerate() {
                metric[time_loss_metric_index(draw.direct,draw.target,field)]+=value;
            }
        }
        drop(metrics_phase);
        if device.is_autodiff() && supervised && loss.is_tracked() && !streaming {
            retained_loss=Some(loss);
        } else if device.is_autodiff() && supervised && loss.is_tracked() {
            let _phase=profile::phase("step.backward",||device.clone());
            let gradients = loss.backward();
            for field in 0..4{
                token_prior_adjoint[field]=prior_leaves[field].grad(&gradients).map(|gradient|gradient.detach());
            }
            h2_source_adjoint=h2_source.grad(&gradients).map(|gradient|gradient.detach());
            if train_source{
                relation_adjoint=relations.grad(&gradients).map(|gradient|gradient.detach());
                early_adjoint=early.grad(&gradients).map(|gradient|gradient.detach());
                final_adjoint=final_.grad(&gradients).map(|gradient|gradient.detach());
            }
            accumulator.accumulate(model, GradientsParams::from_grads(gradients, model));
        }
        if let Some(timer)=denoising_phase {result.denoising_wall_seconds[pass_index]=timer.finish().wall_seconds;}
        profile::phase_values("denoising_metrics",metric);
        // step/cache/context and all attached head activations die at this boundary.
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
                    final_adjoint=Some(match final_adjoint.take(){
                        Some(previous)=>previous+gradient.detach(),None=>gradient.detach(),
                    });
                }
            }
            accumulator.accumulate(model, GradientsParams::from_grads(gradients, model));
        }
        drop(prior_phase);
        let mut encoder_surrogate:Option<Tensor<1>>=None;
        #[cfg(test)]
        if train_source{
            result.source_adjoints=Some([
                early_adjoint.clone().unwrap_or_else(||Tensor::zeros(encoded.h_early.dims(),device)),
                final_adjoint.clone().unwrap_or_else(||Tensor::zeros(encoded.h_final.dims(),device)),
            ]);
        }
        for (source,adjoint) in [(encoded.h_early.clone(),early_adjoint),(encoded.h_final.clone(),final_adjoint)]{
            if let Some(adjoint)=adjoint{
                let term=(source*adjoint).sum();
                encoder_surrogate=Some(match encoder_surrogate.take(){Some(previous)=>previous+term,None=>term});
            }
        }
        if let Some(adjoint)=relation_adjoint{
            #[cfg(test)]
            {result.relation_adjoint=Some(adjoint.clone());}
            let term=(encoded_relations.clone()*adjoint).sum();
            encoder_surrogate=Some(match encoder_surrogate.take(){
                Some(previous)=>previous+term,None=>term,
            });
        }
        if let Some(surrogate)=encoder_surrogate.filter(|value|value.is_tracked()){
            let _phase=profile::phase("encoder.backward",||device.clone());
            accumulator.accumulate(model,GradientsParams::from_grads(surrogate.backward(),model));
        }
        result.gradients = Some(accumulator.grads());
    }
    #[cfg(test)]
    if !streaming {
        if let Some(loss) = retained_loss {
            let _phase=profile::phase("retained_oracle.backward",||device.clone());
            let gradients = loss.backward();
            if train_source {
                result.relation_adjoint=relation_probe.as_ref().and_then(|probe|probe.grad(&gradients)).map(|value|value.detach());
                result.source_adjoints = match (encoded.h_early.grad(&gradients), encoded.h_final.grad(&gradients)) {
                    (Some(early), Some(final_)) => Some([early.detach(), final_.detach()]),
                    _ => None,
                };
            }
            result.gradients = Some(GradientsParams::from_grads(gradients, model));
        }
    }
    result.circuit_flows=circuit_flows;
    result.denoising_metrics = Tensor::from_data(TensorData::new(metric_values,
        [JOINT_METRIC_PASSES, JOINT_METRIC_WIDTH]), device);
    result.slots = query_rows;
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


/// This supervised inventory is disjoint from the sampled pool and recurrence.
/// All annotated aliases train the linker, including safe different-entity pairs.
/// A linear alias cover per source fact avoids an entity⁴ duplicate inventory.
struct AuxiliaryDocument {
    links: dre_relations::same_entity::LinkBatch,
    link_targets: Vec<dre_relations::same_entity::LinkTarget>,
    rows: Vec<DuplicateRow>,
    left: Tensor<1, Int>,
    right: Tensor<1, Int>,
    geometry: Tensor<2>,
    duplicate_targets: dre_relations::learned_output::KnownBinaryTargets,
}

fn source_auxiliary_inventory(examples: &[ProductionExample], config: &RelationExtractorConfig,
    documents: &[Document], context: &SourcePointerContext, gold: &[Vec<GoldTriplet>]) -> Result<Vec<AuxiliaryDocument>, String> {
    use dre_relations::same_entity::{LinkBatch, link_targets};
    use dre_relations::duplicate_fact::{FactLocation, GoldTriple, duplicate_geometry, duplicate_targets};
    let device = context.h_final.device();
    documents.iter().zip(gold).map(|(document, targets)| {
        let example = &examples[document.example];
        let mentions = example.record.entities.iter().flat_map(|entity| entity.mentions.iter()
            .map(|mention| (mention.start, mention.end))).collect();
        let (mentions, identities) = terminal_link_mentions(&example.record, document, context, mentions)?;
        let links = LinkBatch::within_documents(mentions).map_err(|error| error.to_string())?;
        let link_targets = link_targets(&links, &identities);
        let (mut rows, mut locations, mut identities) = (Vec::new(), Vec::new(), Vec::new());
        for (local, target) in targets.iter().enumerate() {
            let aliases = gold_candidates(context, document, target);
            let Some(first) = aliases.first() else { continue; };
            let TripletValue::Fact { subject: anchor_subject, object: anchor_object, .. } = first.value else { unreachable!() };
            for candidate in aliases {
                let TripletValue::Fact { subject, relation, object } = candidate.value else { unreachable!() };
                if subject != anchor_subject && object != anchor_object { continue; }
                let known = super::head_targets::fact_target(&example.record, config, &example.output_schema,
                    relation, Some((subject.start, subject.end)), Some((object.start, object.end)), None).gold;
                identities.push(known.map(|gold| GoldTriple { document: 0, subject: gold.subject,
                    object: gold.object, relation: gold.label }));
                let query = document.queries.start + local;
                locations.push(FactLocation { document: 0, subject: (subject.start, subject.end),
                    object: (object.start, object.end), relation, document_bytes: example.record.text.len(), source_index: query });
                let covers=context.token_offsets[document.row].iter().flatten()
                    .filter(|token|token.document==document.document).map(|token|(token.start,token.end));
                rows.push(DuplicateRow::from_raw_spans(document.row,document.document,document.first_token,query,
                    &example.record.text,covers,[(subject.start,subject.end),(object.start,object.end)])
                    .ok_or_else(||format!("duplicate endpoint has no overlapping source token or valid raw span in {}",example.record.id))?);
            }
        }
        // A sparse source-supervised pair cover: every alias is compared with
        // its fact anchor; adjacent distinct fact anchors give safe negatives.
        let mut groups = BTreeMap::<GoldTriple, Vec<usize>>::new();
        for (row, identity) in identities.iter().enumerate() {
            if let Some(identity) = identity { groups.entry(*identity).or_default().push(row); }
        }
        let mut pairs = Vec::new();
        let mut previous = None;
        for group in groups.values() {
            let anchor = group[0];
            pairs.extend(group[1..].iter().map(|&alias| (anchor, alias)));
            if let Some(other) = previous { pairs.push((other, anchor)); }
            previous = Some(anchor);
        }
        let duplicate_targets = duplicate_targets(&identities, &pairs);
        let indices = |right: bool| Tensor::from_data(TensorData::new(pairs.iter()
            .map(|&(a, b)| if right { b as i32 } else { a as i32 }).collect::<Vec<_>>(), [pairs.len()]), &device);
        Ok(AuxiliaryDocument { links, link_targets, rows, left: indices(false), right: indices(true),
            geometry: duplicate_geometry(&locations, &pairs, &device), duplicate_targets })
    }).collect()
}

fn terminal_auxiliaries(model: &RelationExtractor, context: &SourcePointerContext,
    step: &dre_relations::triplet_head::TripletStep, inventory: &[AuxiliaryDocument],
    known_documents: usize) -> AuxiliaryLosses {
    let device = context.h_final.device();
    let mut entity_loss = Tensor::zeros([1], &device);
    let mut duplicate_loss = Tensor::zeros([1], &device);
    let (mut counts, mut positive) = ([0; 2], [0; 2]);
    let relation_probabilities=inventory.iter()
        .any(|document|document.duplicate_targets.weights.iter().any(|&weight|weight>0.0))
        .then(||duplicate_relation_probabilities(step));
    for document in inventory {
        let entity = model.same_entity_linker.training_loss(context.h_final.clone(), &document.links,
            None, &document.link_targets);
        counts[1] += entity.known_pairs; positive[1] += entity.positive_pairs;
        entity_loss = entity_loss + entity.loss / known_documents.max(1) as f64;
        let targets = &document.duplicate_targets;
        counts[0] += targets.weights.iter().filter(|&&weight| weight > 0.0).count();
        positive[0] += targets.labels.iter().zip(&targets.weights)
            .filter(|&(&label, &weight)| label > 0.0 && weight > 0.0).count();
        if !targets.weights.iter().any(|&weight| weight > 0.0) { continue; }
        let base = detached_duplicate_base(context.h_final.clone(), step.hidden.clone(),
            &document.rows, duplicate_relation_rows(relation_probabilities.as_ref().expect("positive duplicate weight"), &document.rows),step.relations.clone());
        let duplicate = model.duplicate_fact_detector.loss(base, document.left.clone(), document.right.clone(),
            document.geometry.clone(), targets);
        duplicate_loss = duplicate_loss + duplicate / known_documents.max(1) as f64;
    }
    (entity_loss, duplicate_loss, counts, positive)
}

fn duplicate_relation_probabilities(step: &dre_relations::triplet_head::TripletStep) -> Tensor<3> {
    step.prepared_decisions()
        .conditional_relation_log_marginal().exp().detach()
}

fn duplicate_relation_rows(probabilities: &Tensor<3>, rows: &[DuplicateRow]) -> Tensor<2> {
    let [batch, slots, labels] = probabilities.dims();
    let indices = Tensor::<1, Int>::from_data(TensorData::new(
        rows.iter().map(|entry| (entry.row * slots + entry.query) as i32).collect::<Vec<_>>(),
        [rows.len()]), &probabilities.device());
    probabilities.clone().reshape([batch * slots, labels]).select(0, indices)
}

fn detached_duplicate_base(source: Tensor<3>, hidden: Tensor<3>,
    rows: &[DuplicateRow], probabilities: Tensor<2>, relations:Tensor<2>) -> Tensor<2> {
    let training = hidden.device().is_autodiff();
    // Duplicate supervision deliberately has no source/head adjoint. Construct
    // its features on the inner backend rather than recording then discarding
    // the entire per-candidate pooling graph at the completed-base boundary.
    let base = crate::extract::terminal_duplicate_base(source.inner(), hidden.inner(),
        rows, probabilities.inner(),relations.inner());
    if training { base.autodiff().detach() } else { base }
}


#[allow(clippy::too_many_arguments)]
fn evidence_loss(model: &RelationExtractor, config: &RelationExtractorConfig,
    cache: &dre_relations::triplet_head::TripletSourceCache, context: &SourcePointerContext,
    step: &dre_relations::triplet_head::TripletStep, documents: &[Document],
    gold: &[Vec<GoldTriplet>], known_documents: usize) -> Tensor<1> {
    use dre_relations::triplet::{TripletCandidate, TripletValue, RawSpan};
    use dre_relations::pointer::PointerEndpoint;
    use burn::tensor::activation::log_softmax;
    let [batch, slots, _] = step.hidden.dims();
    let device = step.hidden.device();
    let mut candidates = vec![None; batch * slots];
    for (document, targets) in documents.iter().zip(gold) {
        for (query, target) in targets.iter().enumerate() {
            if target.evidence.is_empty() { continue; }
            let alternative = &target.alternatives[0];
            let endpoints: [PointerEndpoint; 4] = std::array::from_fn(|field| PointerEndpoint {
                token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field] });
            let raw = endpoints.map(|endpoint| context.raw_offset(document.row, endpoint).expect("grounded gold"));
            candidates[document.row * slots + document.queries.start + query] = Some(TripletCandidate {
                value: TripletValue::Fact { subject: RawSpan { start: raw[0], end: raw[1] },
                    relation: target.label, object: RawSpan { start: raw[2], end: raw[3] } },
                tokens: endpoints.map(|endpoint| endpoint.token), byte_offsets: alternative.bytes, probability: None,
            });
        }
    }
    if candidates.iter().all(Option::is_none) { return Tensor::zeros([1], &device); }
    let (start, end) = model.denoiser.evidence_for_candidates(cache, context, step, &candidates, config.no_relation_label());
    let (start, end) = (log_softmax(start, 2), log_softmax(end, 2));
    let mut loss = Tensor::zeros([1], &device);
    for (document, targets) in documents.iter().zip(gold) {
        let count = targets.iter().filter(|target| !target.evidence.is_empty()).count();
        if count == 0 { continue; }
        for (query, target) in targets.iter().enumerate() {
            if target.evidence.is_empty() { continue; }
            let query = document.queries.start + query;
            let alternatives = target.evidence.iter().map(|&(a,b)| {
                start.clone().slice([document.row..document.row + 1, query..query + 1, a..a + 1]).reshape([1])
                    + end.clone().slice([document.row..document.row + 1, query..query + 1, b..b + 1]).reshape([1])
            }).collect::<Vec<_>>();
            loss = loss - log_union(Tensor::cat(alternatives, 0))
                / (count * known_documents.max(1)) as f64;
        }
    }
    loss
}

#[path = "production_gold_likelihood.rs"]
pub(crate) mod gold_likelihood;

#[cfg(test)]
#[path = "production_triplet_tests.rs"]
mod tests;

/// Source-rated wrong tuples are contracted from immutable source events. Only
/// tuples actually retained on an unmatched owner contribute; unknowns never do.
struct PartialNegativeEvents {
    group_count: usize,
    owners: Tensor<1, Int>,
    values: Tensor<2, Int>,
    weights: Tensor<1>,
    /// Contiguous explicit-event rows for each source document, in `truth` order.
    document_groups:Vec<std::ops::Range<usize>>,
}

/// Explicit partial-source negatives on every slot above the gold prefix 0..L.
fn partial_negative_events(context: &SourcePointerContext, documents: &[Document], truth: &[SourceTruth],
    gold: &[Vec<GoldTriplet>], slots: usize, logical_documents: usize) -> PartialNegativeEvents {
    let device = context.h_final.device();
    let (mut owners, mut values, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    let mut document_groups=Vec::with_capacity(documents.len());
    for ((document, truth), gold) in documents.iter().zip(truth).zip(gold) {
        let first=owners.len();
        if truth.exhaustive {document_groups.push(first..first);continue;}
        let normalizer = gold.len().max(1);
        for tuple in &truth.negative_values {
            let subjects = context.span_endpoints(document.row, document.document, tuple[0], tuple[1]);
            let objects = context.span_endpoints(document.row, document.document, tuple[2], tuple[3]);
            if subjects.is_empty() || objects.is_empty() { continue; }
            for (local, query) in document.queries.clone().enumerate() {
                if local < gold.len() { continue; }
                let owner = document.row * slots + query;
                owners.push(owner as i64); values.push(*tuple);
                weights.push((1.0 / (normalizer * logical_documents.max(1)) as f64) as f32);
            }
        }
        document_groups.push(first..owners.len());
    }
    let count = owners.len();
    PartialNegativeEvents { group_count: count,document_groups,
        owners: Tensor::<1,Int>::from_data(TensorData::new(owners, [count]), &device).cast(burn::tensor::IntDType::I32),
        values: tuple_table(&values, &device), weights: Tensor::from_data(TensorData::new(weights, [count]), &device) }
}

fn partial_negative_tuple_loss(scorer: &count::TupleScorer<'_>,
    pool: &dre_relations::triplet_head::GpuCandidatePool, supervision: &PartialNegativeEvents,
    flows:Option<&mut LogCircuitFlows>) -> Result<Tensor<1>,String> {
    let step=scorer.step;
    let count = supervision.group_count;
    if count == 0 { return Ok(Tensor::zeros([1], &step.hidden.device())); }
    let width = pool.valid.dims()[1];
    let values = Tensor::cat(vec![pool.raw_spans.clone(),
        pool.coordinate(0).cast(burn::tensor::IntDType::I64).unsqueeze_dim::<3>(2)], 2).select(0, supervision.owners.clone());
    let retained = values.equal(supervision.values.clone().reshape([count, 1, 5]).expand([count, width, 5]))
        .int().sum_dim(2).equal_elem(5).reshape([count, width])
        .bool_and(pool.valid.clone().select(0, supervision.owners.clone()))
        .int().sum_dim(1).greater_elem(0).reshape([count]);
    // Select complete raw event groups before building byte/circuit work. The
    // immutable source index resolves every exact token/byte alias on device.
    let selected=dre_relations::triplet_head::CompactIndices::from_mask(retained.reshape([1,count]));
    dre_core::profile::phase_values("partial_negative_event_groups",&[count as f32,selected.count as f32]);
    if selected.count==0 {return Ok(Tensor::zeros([1],&step.hidden.device()));}
    let indices=selected.indices;
    let values=supervision.values.clone().select(0,indices.clone());
    let raw_spans=values.clone().slice([0..selected.count,0..4]);
    let relations=values.slice([0..selected.count,4..5]).reshape([selected.count]).cast(burn::tensor::IntDType::I32);
    let owners=supervision.owners.clone().select(0,indices.clone());
    let query=scorer.query(&owners,&relations,&raw_spans)?;
    let weights=supervision.weights.clone().select(0,indices);
    let nll=query.nll.clone();
    if let Some(flows)=flows {
        let log_penalty=tuple_complement_log_kappa(nll.clone().inner())+weights.clone().inner().log();
        *flows=flows.clone().add(query.circuit_flows(&log_penalty)?);
    }
    Ok((tuple_complement_nll(nll)*weights).sum())
}

/// Preserve source-false masks formerly consumed only by the tuple scorer.
/// Targets are now exact circuit complements; partial unknowns stay unscored.
/// Pool raw facts are unique per owner. Exclude explicit partial-negative
/// groups here so their likelihood is not charged twice.
fn source_false_tuple_loss(scorer:&count::TupleScorer<'_>,pool:&dre_relations::triplet_head::GpuCandidatePool,
    truth:&[SourceTruth],partial:&PartialNegativeEvents,logical_documents:usize,
    flows:Option<&mut LogCircuitFlows>)->Result<Tensor<1>,String>{
    let step=scorer.step;
    let device=step.hidden.device();let width=pool.capacity();
    if truth.is_empty(){return Ok(Tensor::zeros([1],&device));}
    let explicit=Tensor::cat(vec![partial.owners.clone().cast(burn::tensor::IntDType::I64).reshape([partial.group_count,1]),
        partial.values.clone()],1);
    let mut masks=Vec::with_capacity(truth.len());let mut values=Vec::with_capacity(truth.len());
    let mut owners=Vec::with_capacity(truth.len());let mut groups=Vec::with_capacity(truth.len());
    for (document_id,document) in truth.iter().enumerate(){
        let (known,real,rows)={
            let _phase=profile::phase("source_false.membership",||device.clone());
            let (known,real)=source_false_masks(pool,document);
            (known,real,pool_values(pool,document))
        };
        let count=document.owners*width;
        let row_owners=Tensor::<1,Int>::arange(document.first_owner as i64..(document.first_owner+document.owners) as i64,&device)
            .reshape([document.owners,1]).expand([document.owners,width]).reshape([count]);
        let retained={
            let _phase=profile::phase("source_false.exclude_explicit",||device.clone());
            // Owner keys are globally unique. Other documents' explicit events
            // cannot match; keep the original exact comparison within this range.
            let range=partial.document_groups[document_id].clone();
            if range.is_empty(){known.reshape([count])}else{
                let duplicate=table_membership::<6>(Tensor::cat(vec![
                    row_owners.clone().cast(burn::tensor::IntDType::I64).reshape([count,1]),rows.clone()],1),
                    &explicit.clone().slice([range,0..6]));
                known.reshape([count]).bool_and(duplicate.bool_not())
            }
        };
        masks.push(retained);values.push(rows);owners.push(row_owners);
        groups.push(real.reshape([count]).bool_not().int().cast(burn::tensor::IntDType::I32)+(2*document_id) as i64);
    }
    let selected={
        let _phase=profile::phase("source_false.compact",||device.clone());
        let mask=Tensor::cat(masks,0);let count=mask.dims()[0];
        dre_relations::triplet_head::CompactIndices::from_mask(mask.reshape([1,count]))
    };
    if selected.count==0{return Ok(Tensor::zeros([1],&device));}
    let n=selected.count;let indices=selected.indices;
    let rows=Tensor::cat(values,0).select(0,indices.clone());
    let owners=Tensor::cat(owners,0).select(0,indices.clone());
    let groups=Tensor::cat(groups,0).select(0,indices);
    let relations=rows.clone().slice([0..n,4..5]).reshape([n]).cast(burn::tensor::IntDType::I32);
    let raw_spans=rows.slice([0..n,0..4]);
    // Two independent per-document groups: real entity tuples and all other
    // source-false tuples. The same counts weight the scalar loss and log flows.
    let shape=[2*truth.len()];
    let counts=Tensor::zeros(shape,&device).scatter(0,groups.clone(),Tensor::ones([n],&device),burn::tensor::IndexingUpdateOp::Add).reshape([truth.len(),2]);
    let present=counts.clone().greater_elem(0.0).float().sum_dim(1).clamp_min(1.0);
    let nll={
        let _phase=profile::phase("source_false.event_evaluation",||device.clone());
        let query=scorer.query(&owners,&relations,&raw_spans)?;
        let nll=query.nll.clone();
        if let Some(flows)=flows {
            let log_penalty=tuple_complement_log_kappa(nll.clone().inner())
                +source_false_log_weights(&counts,&present,&groups,logical_documents);
            *flows=flows.clone().add(query.circuit_flows(&log_penalty)?);
        }
        nll
    };
    let losses=tuple_complement_nll(nll);
    let _phase=profile::phase("source_false.document_reduction",||device.clone());
    let sums=Tensor::zeros(shape,&device).scatter(0,groups.clone(),losses,burn::tensor::IndexingUpdateOp::Add).reshape([truth.len(),2]);
    Ok(((sums/counts.clamp_min(1.0)).sum_dim(1)/present).sum()/logical_documents.max(1) as f64)
}

/// Each present source-false group receives an equal document share, then an
/// equal share per retained event. Empty groups never contribute selected rows.
fn source_false_log_weights(counts:&Tensor<2>,present:&Tensor<2>,groups:&Tensor<1,Int>,
    logical_documents:usize)->Tensor<1> {
    let cells=counts.dims()[0]*2;
    (counts.clone().inner().clamp_min(1.0).log()+present.clone().inner().log()
        +(logical_documents.max(1) as f64).ln()).neg().reshape([cells]).select(0,groups.clone().inner())
}

/// Log(-d complement_nll / d tuple_nll), including the existing degree-eight
/// rare-event polynomial. Keeping the leading -NLL avoids exp underflow in
/// nonnegative circuit flow seeds; the attached scalar helper below is unchanged.
fn tuple_complement_log_kappa(tuple_nll:Tensor<1>)->Tensor<1> {
    let small=tuple_nll.clone().lower_equal_elem(std::f64::consts::LN_2);
    let tangent=(tuple_nll.clone().mask_fill(small.clone().bool_not(),std::f64::consts::LN_2)*0.5).tanh();
    let near=tangent.clone().neg().log1p()-tangent.log()-std::f64::consts::LN_2;
    let log_probability=tuple_nll.mask_fill(small.clone(),std::f64::consts::LN_2).neg();
    let probability=log_probability.clone().exp();
    let mut tail=probability.clone();
    for _ in 0..6 {tail=probability.clone()*(tail+1.0);}
    let series=log_probability.clone()+tail.log1p();
    let far=(log_probability-probability.clone().neg().log1p())
        .mask_where(probability.lower_equal_elem(1.0/16.0),series);
    far.mask_where(small,near)
}

fn tuple_complement_nll(tuple_nll: Tensor<1>) -> Tensor<1> {
    // Burn lacks expm1. For small x, 1-exp(-x)=2*tanh(x/2)/(1+tanh(x/2))
    // evaluates log1mexp without subtracting two nearly equal floating-point numbers.
    let small = tuple_nll.clone().lower_equal_elem(std::f64::consts::LN_2);
    let half = tuple_nll.clone().mask_fill(small.clone().bool_not(), std::f64::consts::LN_2) * 0.5;
    let tangent = half.tanh();
    let near = tangent.clone().log().neg() + tangent.log1p() - std::f64::consts::LN_2;
    let probability=tuple_nll.mask_fill(small.clone(),std::f64::consts::LN_2).neg().exp();
    // Some GPU log1p kernels evaluate log(1-p), losing representable rare
    // event losses when 1-p steps to one. The eight-term positive series
    // has relative truncation error below 3e-11 for p<=1/16 and keeps P=0 exact.
    let mut series=probability.clone()/8.0+1.0/7.0;
    for denominator in (1..7).rev(){series=probability.clone()*series+1.0/denominator as f64;}
    let far=probability.clone().neg().log1p().neg()
        .mask_where(probability.clone().lower_equal_elem(1.0/16.0),probability*series);
    far.mask_where(small,near)
}
