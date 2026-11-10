//! All-round circuit likelihood and final-round whole-triplet scorer supervision.
//!
//! The initial circuit assignment stays fixed; only final scorer supervision rematches.
//! Gold candidates never enter own-draw history or recurrence.
use super::*;
use burn::tensor::Bool;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::joint_circuit::JointGoldEvents;
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};
use dre_relations::triplet::match_triplet_costs;
use dre_relations::triplet::{RawSpan, TripletCandidate, TripletValue};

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

/// Distinct positive gold identities `[subject entity, object entity, label]` in annotation order.
fn gold_identities(example: &ProductionExample, config: &RelationExtractorConfig) -> Result<Vec<[usize; 3]>, String> {
    let mut identities = BTreeSet::new();
    let mut ordered = Vec::new();
    for relation in &example.record.relations {
        let label = crate::schema_domain::native_label_index(config,&example.output_schema,&relation.label)
            .map_err(|error|format!("{} in {}",error,example.record.id))?;
        if label == config.no_relation_label() || !identities.insert((relation.subject, relation.object, label)) { continue; }
        ordered.push([relation.subject, relation.object, label]);
    }
    Ok(ordered)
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
    let mut means = Vec::with_capacity(2);
    for tensor in [round.feedback_strengths.clone(),round.field_gates.clone()] {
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



/// The pointer mixture's token-only term has a distinct event identity. Dedup
/// token encodings once per target; never build raw byte-alias expansions here.
fn matching_token_events(documents:&[Document],gold:&[Vec<GoldTriplet>],slots:usize,
    no_relation:usize,device:&Device)->(JointGoldEvents,JointGoldEvents,usize){
    let mut owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();let mut count=0;
    let mut empty_owners=Vec::new();let mut empty_values=Vec::new();
    for (document,targets) in documents.iter().zip(gold){
        for target in targets{
            let alternatives=target.alternatives.iter().map(|alternative|alternative.tokens).collect::<BTreeSet<_>>();
            for query in document.queries.clone(){
                for tokens in &alternatives{
                    owners.push((document.row*slots+query) as i64);
                    values.extend(tokens.map(|value|value as i64));groups.push(count as i64);
                }
                count+=1;
            }
        }
        for query in document.queries.clone(){
            empty_owners.push((document.row*slots+query) as i64);
            empty_values.extend([no_relation as i64,0,0,0,0]);
        }
    }
    let empty_count=empty_owners.len();
    let empty_known=(0..empty_count).flat_map(|_|[true,false,false,false,false]).collect();
    (JointGoldEvents::from_host(owners,values,groups,vec![true;count*5],count,device),
        JointGoldEvents::from_host(empty_owners,empty_values,(0..empty_count as i64).collect(),
            empty_known,empty_count,device),count)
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

fn host_softplus(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

fn source_has_known_targets(example: &ProductionExample) -> bool {
    unmatched_empty_known(&example.record.source) || !example.record.relations.is_empty()
        || !example.record.entities.is_empty()
        || example.checked_negatives.as_ref().is_some_and(|tuples|!tuples.is_empty())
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

/// Complete raw annotations shared by initial matching and final scorer loss.
/// Alternative tokenizations of the same bytes must not multiply event mass.
fn scorer_gold(context: &SourcePointerContext, document: &Document,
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

struct ScorerDocument {
    // [target][local slot] -> aliases in the packed score tensor.
    positive: Vec<Vec<Vec<usize>>>,
    empty: Vec<usize>,
    // Gold-only records never contain runtime proposals or source-false tuples.
    // Circuit matching alone uses exhaustive spare-EMPTY supervision.
    exhaustive: bool,
}

struct ScorerExamples {
    records: Vec<(usize, TripletCandidate)>,
    documents: Vec<ScorerDocument>,
}

/// All-owner complete raw aliases for both assignments and final attached loss.
/// No annotation record is ever written into persistent episode state.
fn scorer_examples(context: &SourcePointerContext, documents: &[Document],
    gold: &[Vec<GoldTriplet>],
    examples: &[ProductionExample], slots: usize) -> ScorerExamples {
    let mut result = ScorerExamples { records: Vec::new(), documents: Vec::new() };
    for (document, targets) in documents.iter().zip(gold) {
        let example = &examples[document.example];
        let mut supervised = ScorerDocument {
            positive: vec![vec![Vec::new(); document.queries.len()]; targets.len()],
            empty: Vec::new(),
            exhaustive: unmatched_empty_known(&example.record.source),
        };
        let aliases = targets.iter().map(|target| scorer_gold(context, document, target)).collect::<Vec<_>>();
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
/// `stride` describes roots followed by an optional final MLP score column.
fn matching_raw_roots(examples:&ScorerExamples,packed:&[f32],branches:usize,stride:usize)
    ->(Vec<Vec<f64>>,Vec<Vec<f64>>) {
    assert!(stride>=branches);
    assert_eq!(packed.len(),examples.records.len()*stride);
    let mut positive=Vec::new();let mut empty=Vec::new();
    for document in &examples.documents {
        for target in &document.positive {for indices in target {
            positive.push((0..branches).map(|branch|
                host_log_union(indices.iter().map(|&index|f64::from(packed[index*stride+branch])))).collect());
        }}
        for &index in &document.empty {
            empty.push((0..branches).map(|branch|f64::from(packed[index*stride+branch])).collect());
        }
    }
    (positive,empty)
}

fn pooled_score(scores: &Tensor<1>, indices: &[usize]) -> Tensor<1> {
    let device = scores.device();
    let select = Tensor::<1, Int>::from_data(TensorData::new(
        indices.iter().map(|&index| index as i32).collect::<Vec<_>>(), [indices.len()]), &device);
    log_union(scores.clone().select(0, select)) - (indices.len() as f64).ln()
}

/// Compare supervised gold aliases with their owner's EMPTY, separately from
/// runtime pool negatives. Log-mean-exp prevents alias multiplicity reweighting.
fn candidate_score_loss(scores: Tensor<1>, examples: &ScorerExamples, assignments: &[Vec<usize>],
    logical_documents: usize) -> Tensor<1> {
    use burn::tensor::activation::softplus;
    if assignments.iter().all(Vec::is_empty) { return scores.sum() * 0.0; }
    let mut loss = Tensor::zeros([1], &scores.device());
    for (document, assignment) in examples.documents.iter().zip(assignments) {
        let facts = assignment.len().max(1) as f64;
        for (target, &query) in assignment.iter().enumerate() {
            let empty = document.empty[query];
            let margin = scores.clone().slice([empty..empty + 1])
                - pooled_score(&scores, &document.positive[target][query]);
            loss = loss + softplus(margin, 1.0) / facts;
        }
    }
    loss / logical_documents.max(1) as f64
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

/// Every retained source-false proposal competes with its own owner's EMPTY.
/// Average real-entity false rows and other false rows separately per document,
/// then average the nonempty groups. A lone group keeps the full document weight;
/// a document without known-false rows contributes an attached zero.
fn false_score_loss(scores: Tensor<2>, known_false: Tensor<2, Bool>,
    real_entity_false: Tensor<2, Bool>) -> Tensor<1> {
    let [owners, width] = scores.dims();
    let other_false = known_false.clone().bool_and(real_entity_false.clone().bool_not());
    let real_count = real_entity_false.clone().int().float().sum();
    let other_count = other_false.clone().int().float().sum();
    let groups = real_count.clone().greater_elem(0.0).int().float()
        + other_count.clone().greater_elem(0.0).int().float();
    let unknown = known_false.bool_not();
    let margin = scores.clone().mask_fill(unknown.clone(), 0.0)
        - scores.slice([0..owners, 0..1]).expand([owners, width]).mask_fill(unknown, 0.0);
    let losses = burn::tensor::activation::softplus(margin, 1.0);
    let real_mean = losses.clone().mask_fill(real_entity_false.bool_not(), 0.0).sum()
        / real_count.clamp_min(1.0);
    let other_mean = losses.mask_fill(other_false.bool_not(), 0.0).sum()
        / other_count.clamp_min(1.0);
    (real_mean + other_mean) / groups.clamp_min(1.0)
}

fn pool_score_loss(scores: Tensor<2>, score_valid: Tensor<2, Bool>,
    pool: &dre_relations::triplet_head::GpuCandidatePool,
    truth: &[SourceTruth], logical_documents: usize) -> Tensor<1> {
    let mut loss = Tensor::zeros([1], &scores.device());
    for document in truth {
        let owners = document.first_owner..document.first_owner + document.owners;
        let (known_false, real_entity_false) = source_false_masks(pool, document);
        let valid = score_valid.clone().slice([owners.clone()]);
        loss = loss + false_score_loss(scores.clone().slice([owners]),
            known_false.bool_and(valid.clone()), real_entity_false.bool_and(valid));
    }
    loss / logical_documents.max(1) as f64
}

struct MatchingDocument {
    posterior: Vec<f64>,
    raw: Vec<Vec<Vec<f64>>>,
    token: Vec<Vec<Vec<f64>>>,
    raw_empty: Vec<Vec<f64>>,
    token_empty: Vec<Vec<f64>>,
    positive: Vec<Vec<f64>>,
    empty: Vec<f64>,
    exhaustive: bool,
}

impl MatchingDocument {
    fn nll(&self, assignment: &[usize], matched: &[bool], empty: bool, raw: bool) -> f64 {
        let events = if raw { &self.raw } else { &self.token };
        let empty_events = if raw { &self.raw_empty } else { &self.token_empty };
        -host_log_union(self.posterior.iter().enumerate().map(|(branch, &posterior)| {
            let positive = assignment.iter().enumerate().map(|(target, &query)| events[target][query][branch]).sum::<f64>();
            let empty = if empty { empty_events.iter().enumerate().filter(|(query, _)| !matched[*query])
                .map(|(_, event)| event[branch]).sum::<f64>() } else { 0.0 };
            posterior + positive + empty
        }))
    }

    fn objective(&self, assignment: &[usize], pointer_weight: f64, empty_weight: f64,
        scorer_weight: f64) -> f64 {
        let mut matched = vec![false; self.raw_empty.len()];
        for &query in assignment { matched[query] = true; }
        let weighted = |empty| {
            let raw = self.nll(assignment, &matched, empty, true);
            if pointer_weight == 1.0 { raw } else {
                let token = self.nll(assignment, &matched, empty, false);
                token + (raw - token) * pointer_weight
            }
        };
        let positive = weighted(false);
        let facts = assignment.len().max(1) as f64;
        let spare = self.raw_empty.len() - assignment.len();
        let mut value = positive / facts;
        let mut scorer = 0.0;
        if scorer_weight != 0.0 {
            for (target, &query) in assignment.iter().enumerate() {
                scorer += host_softplus(self.empty[query] - self.positive[target][query]) / facts;
            }
        }
        if self.exhaustive && spare > 0 {
            value += (weighted(true) - positive) * empty_weight / spare as f64;
        }
        // Known-false history terms are assignment-independent and cancel from every trial.
        value + scorer * scorer_weight
    }
}

#[allow(clippy::too_many_arguments)]
fn matching(config: &RelationExtractorConfig,
    round: &dre_relations::triplet_head::TripletRound,
    documents: &[Document], gold: &[Vec<GoldTriplet>], examples: &[ProductionExample],
    slots:usize,supervision:&ScorerExamples,roots:&Tensor<2>,scores:Option<&Tensor<1>>)
    ->Result<Vec<Vec<usize>>,String>{
    if gold.iter().all(Vec::is_empty){return Ok(vec![Vec::new();documents.len()]);}
    let round=round.without_autodiff();let device=round.hidden.device();
    let score_final=scores.is_some();
    let scorer_weight=if score_final{config.train.candidate_score_loss_weight/ROUND_WEIGHT}else{0.0};
    let mixed_pointer=config.train.pointer_loss_weight!=1.0;
    let root_posterior=round.prepared().root_log_posterior();
    let branches=root_posterior.dims()[2];let records=supervision.records.len();
    assert_eq!(roots.dims(),[records,branches]);
    let stride=branches+usize::from(score_final);
    // Initial matching reads only roots; final matching packs the attached MLP
    // energies into the same detached readout. Neither expands raw token aliases.
    let readout=host(if let Some(scores)=scores{
        assert_eq!(scores.dims(),[records]);
        Tensor::cat(vec![roots.clone().inner(),scores.clone().inner().reshape([records,1])],1)
    }else{roots.clone().inner()});
    let (raw,raw_empty)=matching_raw_roots(supervision,&readout,branches,stride);
    let posterior=host(root_posterior);let capacity=round.circuit.documents();
    // Token-only alternatives are genuinely distinct when pointer weighting is
    // nonunit. They never carry byte aliases or rebuild the raw root evaluation.
    let (token_rows,token_count)=if mixed_pointer{
        let (positive,empty,count)=matching_token_events(documents,gold,slots,config.no_relation_label(),&device);
        let tables=vec![round.token_event_root_log_ratios(&positive),round.token_event_root_log_ratios(&empty)];
        let rows=host(Tensor::cat(tables,0)).chunks_exact(branches).map(|row|
            row.iter().map(|&value|f64::from(value)).collect::<Vec<_>>()).collect::<Vec<_>>();
        (rows,count)
    }else{(Vec::new(),0)};
    let (token,token_empty)=token_rows.split_at(token_count);
    let (mut first, mut first_empty) = (0, 0);
    documents.iter().zip(gold).enumerate().map(|(index, (document, targets))| {
        let count = document.queries.len();
        if targets.is_empty() { first_empty += count; return Ok(Vec::new()); }
        let end = first + targets.len() * count;
        let end_empty = first_empty + count;
        let root = (document.row * capacity + document.document) * branches;
        let data = MatchingDocument {
            posterior: posterior[root..root + branches].iter().map(|&value| value as f64).collect(),
            raw: raw[first..end].chunks_exact(count).map(<[_]>::to_vec).collect(),
            token: if mixed_pointer { token[first..end].chunks_exact(count).map(<[_]>::to_vec).collect() } else { Vec::new() },
            raw_empty: raw_empty[first_empty..end_empty].to_vec(),
            token_empty: if mixed_pointer { token_empty[first_empty..end_empty].to_vec() } else { Vec::new() },
            positive:if score_final{supervision.documents[index].positive.iter().map(|target|target.iter().map(|indices|
                host_log_union(indices.iter().map(|&index|f64::from(readout[index*stride+branches])))
                    -(indices.len() as f64).ln()).collect()).collect()}else{Vec::new()},
            empty:if score_final{supervision.documents[index].empty.iter()
                .map(|&index|f64::from(readout[index*stride+branches])).collect()}else{Vec::new()},
            exhaustive: unmatched_empty_known(&examples[document.example].record.source),
        };
        first = end;
        first_empty = end_empty;
        let facts = targets.len() as f64;
        let costs = (0..targets.len()).map(|target| (0..count).map(|query| {
            let raw = -host_log_union(data.posterior.iter().zip(&data.raw[target][query]).map(|(&a, &b)| a + b));
            let event = if mixed_pointer {
                let token = -host_log_union(data.posterior.iter().zip(&data.token[target][query]).map(|(&a, &b)| a + b));
                token + (raw - token) * config.train.pointer_loss_weight
            } else { raw };
            let score = if score_final {
                host_softplus(data.empty[query] - data.positive[target][query]) / facts
            } else { 0.0 };
            event / facts + score * scorer_weight
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        let initial = match_complete_costs(&costs)?;
        let objective = |assignment: &[usize]| data.objective(assignment,
            config.train.pointer_loss_weight, config.train.empty_loss_weight, scorer_weight);
        if !objective(&initial).is_finite() { return Err("non-finite coupled primary matching objective".into()); }
        Ok(improve_assignment(&costs, initial, objective))
    }).collect()
}

/// Each head graph is consumed immediately; encoder output adjoints are accumulated detached.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, tokenizer:&dre_text::SentencePieceTokenizer,
    device: &Device) -> Result<JointObjective, String> {
    let objective_phase=profile::phase("objective",||device.clone());
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids,
        [physical.placement.len(), physical.tokens]), device);
    let encoded={let _phase=profile::phase("encoder",||device.clone());model.encode(&input,&layout)};
    let relations={let _phase=profile::phase("relation_encoder",||device.clone());
        model.encode_relations(tokenizer,&config.ontology.relations,device)?};
    let counts = physical.placement.iter().map(|row| row.iter().map(|&index|
        triplet_slot_count(&examples[index])).collect::<Vec<_>>()).collect::<Vec<_>>();
    let plan = SlotPlan::queries(&layout.host, &counts).map_err(|error| error.to_string())?
        .with_slot_padding(physical.slots_per_row);
    let mut result=rollout(model, config, examples, physical, step, rng_seed, occurrence_offset,
        layout, plan, encoded, relations, tokens, GradientLifecycle::Streaming)?;
    if let Some(timer)=objective_phase {result.timing=timer.finish();}
    Ok(result)
}

/// The production rollout; the test oracle changes only graph lifetime, never any loss or transition.
#[allow(clippy::too_many_arguments)]
fn rollout(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample],
    physical: &PlannedMicrobatch, step: usize, rng_seed: u64, occurrence_offset: usize,
    layout: BatchLayout, plan: SlotPlan, encoded: dre_encoder::EncoderOutput, encoded_relations:Tensor<2>, tokens: usize,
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
    let truth = source_truth(&documents, examples, config, plan.slots_per_row(), device)?;
    for document in &documents {
        state.document_keys[document.row][document.document] = source_key(&examples[document.example],
            step, occurrence_offset + document.example, rng_seed);
    }
    let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
    let train_source = device.is_autodiff() && !config.train.freeze_encoder;
    let mut early_adjoint = (train_source && streaming).then(|| Tensor::zeros(encoded.h_early.dims(), device));
    let mut final_adjoint = (train_source && streaming).then(|| Tensor::zeros(encoded.h_final.dims(), device));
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
    let mut assignments = None;
    let mut gold = None;
    let mut annotation_inventory=None;
    let mut target_events = None;
    let mut negative_events = None;
    let mut auxiliary_inventory = None;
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
        let context = SourcePointerContext::new_padded(&plan, final_.clone(), &sources,
            model.denoiser.pointer_head.none.val(), byte_classes)?;
        drop(prepare_phase);
        let round={let _phase=profile::phase("round.denoiser",||device.clone());
            model.denoiser.round(&plan,&slots,&cache,&context,&relations,&domains,&state,None)?};
        // Proposals and persistent history are inference-only, before any first-round gold work.
        let (draws, final_inventory)={let _phase=profile::phase("round.advance",||device.clone());
            if round_index + 1 == ROUNDS {
                (model.denoiser.finish_inventory(&round,&context,&mut state,rng_seed)?, true)
            } else {
                (model.denoiser.advance(&round,&context,&mut state,rng_seed,round_index)?, false)
            }};
        if round_index == 0 {
            let _phase=profile::phase("round.matching",||device.clone());
            let targets = documents.iter().map(|document|
                gold_triplets(&examples[document.example], config, &context, document)).collect::<Result<Vec<_>, _>>()?;
            let inventory=scorer_examples(&context,&documents,&targets,examples,plan.slots_per_row());
            let matched=if targets.iter().all(Vec::is_empty){targets.iter().map(|_|Vec::new()).collect()}else{
                let roots=round.candidate_root_log_ratios(&state.pool,&inventory.records);
                matching(config,&round,&documents,&targets,examples,plan.slots_per_row(),&inventory,&roots,None)?
            };
            annotation_inventory=Some(inventory);
            let events = assigned_events(&documents, &targets, &matched,
                examples, plan.slots_per_row(), config.no_relation_label());
            relation_gold_labels = Some(training_relation_labels(&documents, &targets, &matched,
                plan.batch(), plan.slots_per_row(), step, occurrence_offset));
            negative_events = Some(partial_negative_events(&context, &documents, &truth, &matched,
                &events.positive_normalizers, plan.slots_per_row(), normalization_documents));
            auxiliary_inventory = Some(source_auxiliary_inventory(examples, config, &documents,
                &context, &targets, &matched)?);
            target_events = Some(events);
            assignments = Some(matched);
            gold = Some(targets);
        }
        let events = target_events.as_ref().expect("initial round targets");
        let gold = gold.as_ref().expect("initial gold");
        let assignment = assignments.as_ref().expect("initial matching");
        let nll={let _phase=profile::phase("round.document_loss",||device.clone());
            document_event_loss(&round,events,&documents,normalization_documents,
                config.train.pointer_loss_weight,config.train.empty_loss_weight)};
        let negative={let _phase=profile::phase("round.negative_loss",||device.clone());
            partial_negative_tuple_loss(&round, &state.pool, negative_events.as_ref().expect("source negative events"))};
        let coverage={let _phase=profile::phase("round.coverage_loss",||device.clone());
            coverage_loss(&round,&documents,gold,assignment,normalization_documents)}
            *config.train.span_coverage_loss_weight;
        let scoring=if final_inventory {
            let _phase=profile::phase("round.candidate_score_loss",||device.clone());
            // Reuse immutable loss-only annotations from initial matching. This
            // inventory never enters own proposal history or recurrence.
            let supervised=annotation_inventory.as_ref().expect("initial raw annotation inventory");
            let scores = model.denoiser.score_record_union(&cache,&context,&round,
                Some(&state.pool),&supervised.records);
            let scorer_assignment = matching(config,&round,&documents,gold,examples,
                plan.slots_per_row(),supervised,
                scores.supervised_root_log_ratios.as_ref().expect("shared final raw roots"),Some(&scores.supervised))?;
            let pool_scores = scores.pool.expect("final retained pool scores");
            // Source truth uses dense owner/history coordinates. Reconstruct only
            // at this loss boundary, after expensive work consumed live rows.
            let shape = [state.pool.owners(), state.pool.capacity()];
            let dense_scores = Tensor::zeros([shape[0]*shape[1]], device)
                .select_assign(0,pool_scores.records.stable_ids.clone(),pool_scores.scores,
                    burn::tensor::IndexingUpdateOp::Assign).reshape(shape);
            let dense_valid = Tensor::<1,Int>::zeros([shape[0]*shape[1]],device)
                .select_assign(0,pool_scores.records.stable_ids,pool_scores.valid.int(),
                    burn::tensor::IndexingUpdateOp::Assign).not_equal_elem(0).reshape(shape);
            (candidate_score_loss(scores.supervised,supervised,&scorer_assignment,normalization_documents)
                + pool_score_loss(dense_scores,dense_valid, &state.pool, &truth, normalization_documents))
                *config.train.candidate_score_loss_weight
        } else { Tensor::zeros([1],device) };
        let evidence={let _phase=profile::phase("round.evidence_loss",||device.clone());
            evidence_loss(model,config,&cache,&context,&round,&documents,gold,
                assignment,normalization_documents)}*config.train.evidence_loss_weight;
        let (entity,duplicate,_,_)={let _phase=profile::phase("round.terminal_losses",||device.clone());
            terminal_auxiliaries(model, &context, &round,
                auxiliary_inventory.as_ref().expect("source auxiliary inventory"), normalization_documents)};
        let entity = entity * config.train.alias_loss_weight;
        let duplicate = duplicate * config.train.duplicate_loss_weight;
        let loss = nll.clone() + negative.clone() + coverage.clone() + scoring.clone() + entity.clone()
            + duplicate.clone() + evidence.clone();
        let metrics_phase=profile::phase("round.metrics_readback",||device.clone());
        let values = host(Tensor::cat(vec![loss.clone().inner(), nll.clone().inner(), coverage.clone().inner(),
            scoring.clone().inner(), negative.clone().inner(), entity.clone().inner(), duplicate.clone().inner(), evidence.clone().inner(),
            draws.invalid_draws.float().inner()], 0));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("non-finite triplet objective at round {}: {values:?}", round_index + 1));
        }
        result.total = result.total + loss.clone().detach();
        let metric = &mut metric_values[round_index * JOINT_METRIC_WIDTH..(round_index + 1) * JOINT_METRIC_WIDTH];
        metric[..11].copy_from_slice(&[values[1], events.constrained_slots() as f32, values[8],
            draws.total_draws as f32, values[2], values[3], values[4], values[5], values[6], values[7], plan.slot_count() as f32]);
        let valid = slots.slot_valid.clone().inner().unsqueeze_dim::<3>(2);
        let means=feedback_metric_means(&round,valid,plan.slot_count());
        let mut first=0;
        for (offset,fields) in [(11,9),(21,9)] {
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
                if let Some(gradient)=relations.grad(&gradients){
                    let gradient=gradient.detach();
                    relation_adjoint=Some(match relation_adjoint.take(){
                        Some(previous)=>previous+gradient,None=>gradient,
                    });
                }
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
        let mut encoder_surrogate:Option<Tensor<1>>=None;
        if let (Some(early_adjoint), Some(final_adjoint)) = (early_adjoint, final_adjoint) {
            let _phase=profile::phase("encoder.surrogate",||device.clone());
            #[cfg(test)]
            { result.source_adjoints = Some([early_adjoint.clone(), final_adjoint.clone()]); }
            encoder_surrogate=Some((encoded.h_early.clone()*early_adjoint).sum()
                +(encoded.h_final.clone()*final_adjoint).sum());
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


/// This supervised inventory is disjoint from the sampled pool and recurrence.
/// All annotated aliases train the linker, including safe different-entity pairs.
/// A linear alias cover per source fact avoids an entity⁴ duplicate inventory.
struct AuxiliaryDocument {
    links: dre_relations::same_entity::LinkBatch,
    link_targets: Vec<dre_relations::same_entity::LinkTarget>,
    rows: Vec<(usize, usize, [usize; 4])>,
    left: Tensor<1, Int>,
    right: Tensor<1, Int>,
    geometry: Tensor<2>,
    duplicate_targets: dre_relations::learned_output::KnownBinaryTargets,
}

fn source_auxiliary_inventory(examples: &[ProductionExample], config: &RelationExtractorConfig,
    documents: &[Document], context: &SourcePointerContext, gold: &[Vec<GoldTriplet>],
    assignments: &[Vec<usize>]) -> Result<Vec<AuxiliaryDocument>, String> {
    use dre_relations::same_entity::{LinkBatch, link_targets};
    use dre_relations::duplicate_fact::{FactLocation, GoldTriple, duplicate_geometry, duplicate_targets};
    let device = context.h_final.device();
    documents.iter().zip(gold).zip(assignments).map(|((document, targets), assignment)| {
        let example = &examples[document.example];
        let mentions = example.record.entities.iter().flat_map(|entity| entity.mentions.iter()
            .map(|mention| (mention.start, mention.end))).collect();
        let (mentions, identities) = terminal_link_mentions(&example.record, document, context, mentions)?;
        let links = LinkBatch::within_documents(mentions).map_err(|error| error.to_string())?;
        let link_targets = link_targets(&links, &identities);
        let (mut rows, mut locations, mut identities) = (Vec::new(), Vec::new(), Vec::new());
        for (target, &local) in targets.iter().zip(assignment) {
            let aliases = scorer_gold(context, document, target);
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
                rows.push((document.row, query, candidate.tokens));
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
    round: &dre_relations::triplet_head::TripletRound, inventory: &[AuxiliaryDocument],
    known_documents: usize) -> AuxiliaryLosses {
    let device = context.h_final.device();
    let mut entity_loss = Tensor::zeros([1], &device);
    let mut duplicate_loss = Tensor::zeros([1], &device);
    let (mut counts, mut positive) = ([0; 2], [0; 2]);
    let relation_probabilities = duplicate_relation_probabilities(round);
    for document in inventory {
        let entity = model.same_entity_linker.training_loss(context.h_final.clone(), &document.links,
            None, &document.link_targets);
        counts[1] += entity.known_pairs; positive[1] += entity.positive_pairs;
        entity_loss = entity_loss + entity.loss * (ROUND_WEIGHT / known_documents.max(1) as f64);
        let targets = &document.duplicate_targets;
        counts[0] += targets.weights.iter().filter(|&&weight| weight > 0.0).count();
        positive[0] += targets.labels.iter().zip(&targets.weights)
            .filter(|&(&label, &weight)| label > 0.0 && weight > 0.0).count();
        if !targets.weights.iter().any(|&weight| weight > 0.0) { continue; }
        let base = detached_duplicate_base(context.h_final.clone(), round.hidden.clone(),
            &document.rows, duplicate_relation_rows(&relation_probabilities, &document.rows),round.relations.clone());
        let duplicate = model.duplicate_fact_detector.loss(base, document.left.clone(), document.right.clone(),
            document.geometry.clone(), targets);
        duplicate_loss = duplicate_loss + duplicate * (ROUND_WEIGHT / known_documents.max(1) as f64);
    }
    (entity_loss, duplicate_loss, counts, positive)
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
    rows: &[(usize, usize, [usize; 4])], probabilities: Tensor<2>, relations:Tensor<2>) -> Tensor<2> {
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
                tokens: endpoints.map(|endpoint| endpoint.token), byte_offsets: alternative.bytes, probability: None,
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
}

fn partial_negative_events(context: &SourcePointerContext, documents: &[Document], truth: &[SourceTruth],
    assignments: &[Vec<usize>], normalizers: &[usize], slots: usize, logical_documents: usize) -> PartialNegativeEvents {
    let device = context.h_final.device();
    let (mut owners, mut values, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for (((document, truth), assignment), &normalizer) in documents.iter().zip(truth).zip(assignments).zip(normalizers) {
        if truth.exhaustive { continue; }
        let matched = assignment.iter().copied().collect::<BTreeSet<_>>();
        for tuple in &truth.negative_values {
            let subjects = context.span_endpoints(document.row, document.document, tuple[0], tuple[1]);
            let objects = context.span_endpoints(document.row, document.document, tuple[2], tuple[3]);
            if subjects.is_empty() || objects.is_empty() { continue; }
            for (local, query) in document.queries.clone().enumerate() {
                if matched.contains(&local) { continue; }
                let owner = document.row * slots + query;
                owners.push(owner as i64); values.push(*tuple);
                weights.push((ROUND_WEIGHT / (normalizer * logical_documents.max(1)) as f64) as f32);
            }
        }
    }
    let count = owners.len();
    PartialNegativeEvents { group_count: count,
        owners: Tensor::<1,Int>::from_data(TensorData::new(owners, [count]), &device).cast(burn::tensor::IntDType::I32),
        values: tuple_table(&values, &device), weights: Tensor::from_data(TensorData::new(weights, [count]), &device) }
}

fn partial_negative_tuple_loss(round: &dre_relations::triplet_head::TripletRound,
    pool: &dre_relations::triplet_head::GpuCandidatePool, supervision: &PartialNegativeEvents) -> Tensor<1> {
    let count = supervision.group_count;
    if count == 0 { return Tensor::zeros([1], &round.hidden.device()); }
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
    if selected.count==0 {return Tensor::zeros([1],&round.hidden.device());}
    let indices=selected.indices;
    let values=supervision.values.clone().select(0,indices.clone());
    let raw_spans=values.clone().slice([0..selected.count,0..4]);
    let relations=values.slice([0..selected.count,4..5]).reshape([selected.count]).cast(burn::tensor::IntDType::I32);
    let owners=supervision.owners.clone().select(0,indices.clone());
    let sampling=pool.sampling_source_for_round(round);
    let nll=round.selected_raw_tuple_nll(sampling,&owners,&relations,&raw_spans);
    (tuple_complement_nll(nll)*supervision.weights.clone().select(0,indices)).sum()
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
