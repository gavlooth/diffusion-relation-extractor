//! H070: delete whole facts before masking their fields. The pre-birth circuit decides how
//! many hidden slots to append. Only a separately designated complete reference inventory
//! supervises that decision or labels slots without a fact EMPTY. Partial records score placed
//! positives and checked negatives, marginalizing the rest of the materialized joint.
use super::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::{log_softmax, softplus}};
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::chain_circuit::{ChainDocument,ChainEvidence,FieldEvidence,HeadOutputs,TupleSet,CHAIN_FIELDS};
use dre_relations::field_state::{FieldAssignment,FieldReference,MaskedState};
use dre_relations::slot_born::{augment,pre_opening_missing_target,SlotTargetState,TargetSlot};
use dre_relations::count_features::StateMeasures;
use crate::train::production_circuit_optimizer::{UpdateFlows,sum_microbatch_flows};

#[cfg(test)]
thread_local! {
    /// Test-only: the attached pass reads E_MASK at hidden fields while the soft evidence keeps
    /// its strength λ (decision 3's sign measurement).
    pub(super) static CLOSED_SOFT_INPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FULL_EXPOSURE_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXPOSURE_SHAPES: std::cell::RefCell<Option<Vec<(bool, Vec<usize>, usize)>>> = const { std::cell::RefCell::new(None) };
    static EXPOSURE_RESULT: std::cell::RefCell<Option<(MaskedState, dre_relations::chain_circuit::HeldRows)>> = const { std::cell::RefCell::new(None) };
}
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::triplet::indexed_uniform;
use dre_relations::triplet_head::{CountPriorInput,TripletSourceCache};
use dre_relations::{SlotPlan,SlotTensors};

/// Indexed streams (`indexed_uniform` channels).
const TIME_PURPOSE: usize = 40;
const SOFT_MASK_PURPOSE: usize = 41;
const LIFETIME_PURPOSE: usize = 42;
const ALIAS_PURPOSE: usize = 43;
const REVEAL_PURPOSE: usize = 44;
const EXPOSURE_PURPOSE: usize = 45;
/// S2 Table 5 inverse-mask weighting, restricted to forward-hidden survivor fields.
const INVERSE_MASK_FLOOR: f64 = 1e-2;

#[derive(Clone, Debug, PartialEq, Eq)]
struct GoldTriplet {
    entity_triple: [usize; 3],
    label: usize,
    subject_aliases: Vec<EndpointPair>,
    object_aliases: Vec<EndpointPair>,
}

fn token_pair(pair: &EndpointPair) -> [usize; 2] { pair.map(|point| point.token) }

impl GoldTriplet {
    fn new(entity_triple: [usize; 3], mut subject_aliases: Vec<EndpointPair>, mut object_aliases: Vec<EndpointPair>) -> Self {
        for aliases in [&mut subject_aliases, &mut object_aliases] {
            aliases.sort_unstable_by_key(|pair| (token_pair(pair), pair.map(|point| point.byte_offset)));
            aliases.dedup();
        }
        Self { entity_triple, label: entity_triple[2], subject_aliases, object_aliases }
    }

    fn roles(&self) -> [&[EndpointPair]; 2] { [&self.subject_aliases, &self.object_aliases] }

    fn alias_count(&self) -> usize { self.subject_aliases.len() * self.object_aliases.len() }

    /// Old keyed ranks compare all four tokens before any byte offset. Walk the two
    /// token-pair groups, then index their byte-pair product directly.
    fn alias_indices(&self, rank: usize, subjects: &[usize], objects: &[usize]) -> [usize; 2] {
        let subject_groups = subjects.chunk_by(|&a, &b| token_pair(&self.subject_aliases[a]) == token_pair(&self.subject_aliases[b]));
        let mut rank = rank;
        for subjects in subject_groups {
            let count = subjects.len() * objects.len();
            if rank >= count { rank -= count; continue; }
            for objects in objects.chunk_by(|&a, &b| token_pair(&self.object_aliases[a]) == token_pair(&self.object_aliases[b])) {
                let count = subjects.len() * objects.len();
                if rank >= count { rank -= count; continue; }
                return [subjects[rank / objects.len()], objects[rank % objects.len()]];
            }
        }
        panic!("gold alias rank outside the role product")
    }

    fn alias_rank(&self, [subject, object]: [usize; 2]) -> usize {
        let group = |aliases: &[EndpointPair], index: usize| {
            let key = token_pair(&aliases[index]);
            aliases.partition_point(|pair| token_pair(pair) < key)..aliases.partition_point(|pair| token_pair(pair) <= key)
        };
        let subjects = group(&self.subject_aliases, subject);
        let objects = group(&self.object_aliases, object);
        subjects.start * self.object_aliases.len() + subjects.len() * objects.start
            + (subject - subjects.start) * objects.len() + object - objects.start
    }

    fn assignment(&self, mut alias: usize) -> FieldAssignment {
        for subjects in self.subject_aliases.chunk_by(|a,b| token_pair(a) == token_pair(b)) {
            let count = subjects.len() * self.object_aliases.len();
            if alias >= count { alias -= count; continue; }
            for objects in self.object_aliases.chunk_by(|a,b| token_pair(a) == token_pair(b)) {
                let count = subjects.len() * objects.len();
                if alias >= count { alias -= count; continue; }
                let [ss,se] = subjects[alias / objects.len()];
                let [os,oe] = objects[alias % objects.len()];
                return FieldAssignment { relation: self.label, endpoints: [ss,se,os,oe] };
            }
        }
        panic!("gold alias rank outside the role product")
    }
    /// Canonical source span sort key (H123): minimum legal alias coordinates
    /// `(subj_start_tok, subj_start_byte, subj_end_tok, subj_end_byte, obj_start_tok, obj_start_byte,
    /// obj_end_tok, obj_end_byte, label, subject_entity, object_entity)`.
    fn source_order_key(&self) -> (usize, usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) {
        let [ss,se] = self.subject_aliases.iter().min().expect("gold subject has a source span");
        let [os,oe] = self.object_aliases.iter().min().expect("gold object has a source span");
        (ss.token, ss.byte_offset, se.token, se.byte_offset, os.token, os.byte_offset, oe.token, oe.byte_offset,
            self.label, self.entity_triple[0], self.entity_triple[1])
    }
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RawAlternative { tokens: [usize; 5], bytes: [usize; 4] }

#[cfg(test)]
impl RawAlternative {
    fn assignment(&self) -> FieldAssignment {
        FieldAssignment{relation:self.tokens[0],endpoints:std::array::from_fn(|i|
            PointerEndpoint{token:self.tokens[i+1],byte_offset:self.bytes[i]})}
    }
}

#[cfg(test)]
fn test_gold(entity_triple:[usize;3],alternatives:Vec<RawAlternative>)->GoldTriplet {
    let pairs=|start:usize|alternatives.iter().map(|alias| {
        assert_eq!(alias.tokens[0],entity_triple[2]);
        let endpoints=alias.assignment().endpoints;
        [endpoints[start],endpoints[start+1]]
    }).collect();
    GoldTriplet::new(entity_triple,pairs(0),pairs(2))
}

#[derive(Clone, Debug)]
struct Document {
    example: usize,
    row: usize,
    document: usize,
    first_token: usize,
}

/// One index per distinct entity-level reference, irrespective of mention multiplicity.
fn gold_identities(example:&ProductionExample,config:&RelationExtractorConfig)->Result<Vec<[usize;3]>,String>{
    // Simplification T01 (task adaptation): mention variants collapse to one entity-pair/relation identity; mention multiplicity is not a separate fact target.
    let mut identities=BTreeSet::new();
    if let Some(trusted)=&example.trusted_facts {
        identities.extend(trusted.iter().copied());
    } else {
        for fact in &example.record.relations {
            let label=crate::schema_domain::native_label_index(config,&example.output_schema,&fact.label)?;
            if label!=config.no_relation_label(){identities.insert([fact.subject,fact.object,label]);}
        }
    }
    Ok(identities.into_iter().collect())
}

/// Token pairs of every legal source representation of one entity's mentions.
fn entity_pairs(context: &SourcePointerContext, document: &Document, entity: &crate::data::Entity) -> BTreeSet<[PointerEndpoint; 2]> {
    entity.mentions.iter().flat_map(|mention| context.span_endpoints(document.row, document.document, mention.start, mention.end)).collect()
}

fn gold_triplets(example: &ProductionExample, config: &RelationExtractorConfig,
    context: &SourcePointerContext, document: &Document) -> Result<Vec<GoldTriplet>, String> {
    let mut gold = Vec::new();
    for [subject_entity, object_entity, label] in gold_identities(example, config)? {
        let entity = |index: usize| example.record.entities.get(index)
            .ok_or_else(|| format!("gold endpoint outside entity inventory in {}", example.record.id));
        let (subjects, objects) = (entity_pairs(context, document, entity(subject_entity)?), entity_pairs(context, document, entity(object_entity)?));
        if subjects.is_empty() || objects.is_empty() {
            return Err(format!("gold triplet ({},{},{}) has no exact source representation in {}; refusing to drop a positive",
                subject_entity, object_entity, label, example.record.id));
        }
        gold.push(GoldTriplet::new([subject_entity, object_entity, label], subjects.into_iter().collect(), objects.into_iter().collect()));
    }
    // H123: sort gold facts deterministically in canonical source span order so slot i owns
    // the i-th fact in source order (breaking symmetry without model-cost lock-in).
    gold.sort_unstable_by_key(GoldTriplet::source_order_key);
    Ok(gold)
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn roster_reference_counts(example: &ProductionExample, config: &RelationExtractorConfig)
    -> Result<(usize, usize), String> {
    let tokens = example.tokenized.len();
    let device = Device::ndarray();
    let layout = DocumentLayout::one_document_per_row(&[tokens], tokens);
    let plan = SlotPlan::queries(&layout, &[vec![0]]).map_err(|error| error.to_string())?;
    let offsets = example.tokenized.tokens().iter()
        .map(|token| (token.raw.start(), token.raw.end())).collect::<Vec<_>>();
    // The source geometry depends on token covers, independent of encoder values.
    let source = SourcePointerContext::new(&plan, Tensor::zeros([1, tokens, 4], &device),
        &[SourcePointerDocument { row: 0, document: 0, first_token: 0,
            text: &example.record.text, token_offsets: &offsets }], Tensor::zeros([4], &device))?;
    let document = Document { example: 0, row: 0, document: 0, first_token: 0 };
    let gold = gold_triplets(example, config, &source, &document)?;
    for label in gold.iter().map(|fact| fact.label).chain(
        example.checked_negatives.iter().flat_map(|tuples| tuples.iter().map(|tuple| tuple[4])),
    ) {
        if label == config.no_relation_label()
            || !crate::schema_domain::relation_target(config, &example.output_schema, label)? {
            return Err(format!("target label {label} is outside schema {}", example.output_schema));
        }
    }
    let absent = absent_sets(example, config, &source, &document, &gold)?;
    Ok((gold.len(), absent.len()))
}


/// Convert products to a disjoint union, removing exactly the tuples in the gold products.
/// Singleton (label, subject) axes partition sets from one another; object alternatives are
/// unioned within that partition, so overlapping source judgements never subtract twice.
fn disjoint_absence(sets: Vec<TupleSet>, gold: &[GoldTriplet]) -> Vec<TupleSet> {
    let mut objects = BTreeMap::<(usize, [PointerEndpoint; 2]), BTreeSet<[PointerEndpoint; 2]>>::new();
    for set in sets {
        for &relation in &set.relations {
            for &subject in &set.subjects {
                objects.entry((relation, subject)).or_default().extend(set.objects.iter().copied());
            }
        }
    }
    for fact in gold {
        for &subject in &fact.subject_aliases {
            if let Some(values)=objects.get_mut(&(fact.label,subject)) {
                for object in &fact.object_aliases { values.remove(object); }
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
    if example.checked_negatives.is_none() && !matches!(example.record.source.as_str(),"klue"|"webred"){return Ok(Vec::new());}
    let record = &example.record;
    let mut owners = BTreeMap::<(usize, usize), BTreeSet<usize>>::new();
    for (entity, value) in record.entities.iter().enumerate() {
        for mention in &value.mentions { owners.entry((mention.start, mention.end)).or_default().insert(entity); }
    }
    let raw_pairs = |start: usize, end: usize| context.span_endpoints(document.row, document.document, start, end);
    let unambiguous = |entity: usize| record.entities[entity].mentions.iter()
        .filter(|mention| owners[&(mention.start, mention.end)].len() == 1)
        .flat_map(|mention| raw_pairs(mention.start, mention.end)).collect::<BTreeSet<_>>();
    let mut sets = Vec::new();
    // Only these sources judge other predicates on a labelled pair. A partial Re-DocRED
    // record has no blanket-negative privilege from its source name.
    let pairs = record.relations.iter().filter(|_|matches!(record.source.as_str(),"klue"|"webred"))
        .map(|relation| (relation.subject, relation.object)).collect::<BTreeSet<_>>();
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
        let mut grouped = BTreeMap::<(usize, (usize, usize)), BTreeSet<[PointerEndpoint; 2]>>::new();
        for &[subject_start, subject_end, object_start, object_end, label] in tuples.iter() {
            let objects=raw_pairs(object_start,object_end);
            if objects.is_empty(){return Err(format!("checked negative object {object_start}..{object_end} has no exact source representation in {}",record.id));}
            grouped.entry((label, (subject_start, subject_end))).or_default().extend(objects);
        }
        for ((label, (start, end)), objects) in grouped {
            let subjects=raw_pairs(start,end);
            if subjects.is_empty(){return Err(format!("checked negative subject {start}..{end} has no exact source representation in {}",record.id));}
            sets.push(TupleSet { relations: vec![label], subjects, objects: objects.into_iter().collect() });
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

/// The forward latent identity is retained even when all five fields of a surviving fact
/// are hidden. It is supervision metadata, not an input to the count law. `levels` are the
/// fields' forward reveal levels tau u_f (H113), read by the attached decision's stop.
struct Survivor {
    fact:usize,
    alias:usize,
    reveal:[bool;CHAIN_FIELDS],
    levels:[f64;CHAIN_FIELDS],
}

/// Order-statistic lifetimes paired with source-ordered facts (H123): draw `facts` i.i.d. keyed
/// uniforms, sort them descending τ_(0) ≥ τ_(1) ≥ … ≥ τ_(F-1), and assign τ_(i) to source-ordered
/// fact `i`. Surviving facts at level t are always the source-ordered prefix of size K_t ~ Bin(F, 1 - t),
/// preserving the exact H108/H112 negative-binomial missing-count posterior while anchoring each
/// slot index to source order.
fn creation_order(facts:usize,seed:u64,key:u64)->Vec<(usize,f64)>{
    let mut lifetimes=(0..facts).map(|fact|f64::from(indexed_uniform(seed,key,0,fact,0,LIFETIME_PURPOSE))).collect::<Vec<_>>();
    lifetimes.sort_unstable_by(|a,b|b.total_cmp(a));
    lifetimes.into_iter().enumerate().collect()
}

/// The keyed choice among `aliases` aliases of a fact.
fn drawn_alias(seed:u64,key:u64,fact:usize,aliases:usize)->usize {
    (f64::from(indexed_uniform(seed,key,0,fact,0,ALIAS_PURPOSE))*aliases as f64) as usize
}

/// A forward row's survivors at `level`: the facts of `order` (`creation_order`) whose lifetime
/// reaches the level, in that order, so slot i holds the fact with the i-th highest lifetime.
fn forward_slots(gold:&[GoldTriplet],order:&[(usize,f64)],level:f64,seed:u64,key:u64)->Vec<Survivor>{
    order.iter().map_while(|&(fact,tau)|(tau>=level).then(||{
        // Simplification T02 (task adaptation): corruption draws one concrete legal mention alias.
        let alias=drawn_alias(seed,key,fact,gold[fact].alias_count());
        let uniforms:[f64;CHAIN_FIELDS]=std::array::from_fn(|field|f64::from(indexed_uniform(seed,key,0,fact,field,REVEAL_PURPOSE)));
        let reveal=uniforms.map(|uniform|uniform>=level/tau);
        // The keyed uniform's midpoint, as for the sampled level, keeps every reveal level positive.
        let levels=uniforms.map(|uniform|tau*(uniform+0.5/16_777_216.0));
        Survivor{fact,alias,reveal,levels}
    })).collect()
}

/// Reveal range of the forward survivors' hidden fields for the shared opening decision.
fn forward_hidden_reveal_levels(survivors:&[Survivor])->Option<(f64,f64)>{
    crate::reverse::reveal_level_range(survivors.iter().flat_map(|survivor|
        (0..CHAIN_FIELDS).filter(move |&field|!survivor.reveal[field]).map(move |field|survivor.levels[field])))
}

struct TrainingSlots { plan: SlotPlan, slots: SlotTensors, context: SourcePointerContext, domains: RelationDomains, reference: FieldReference }

impl TrainingSlots {
    fn new(layout: &DocumentLayout, source: &SourcePointerContext, allowed: &[(usize, usize, Vec<usize>)],
        counts: &[usize], labels: usize, no_relation: usize) -> Result<Self, String> {
        let device = &source.h_final.device();
        let plan = SlotPlan::queries(layout, &counts.iter().map(|&count| vec![count]).collect::<Vec<_>>())
            .map_err(|error| error.to_string())?;
        let context = source.with_plan(&plan)?;
        let domains = RelationDomains::new(&plan, allowed, labels, no_relation, device)?;
        let reference = FieldReference::new(&plan, &context)?;
        Ok(Self { slots: plan.tensors(device), plan, context, domains, reference })
    }

    fn forward_state(&self, docs: &[Occurrence], labels: usize, no_relation: usize) -> Result<MaskedState, String> {
        let queries = self.plan.slots_per_row();
        let owners = self.plan.batch() * queries;
        let (mut assignments, mut reveal) = (vec![None; owners], vec![[false; CHAIN_FIELDS]; owners]);
        for (row, doc) in docs.iter().enumerate() {
            for (slot, survivor) in doc.survivors.iter().enumerate() {
                assignments[row * queries + slot] = Some(doc.gold[survivor.fact].assignment(survivor.alias));
                reveal[row * queries + slot] = survivor.reveal;
            }
        }
        MaskedState::revealed(&self.plan, &self.domains, &self.reference, labels, no_relation, &assignments, &reveal)
    }

    fn take_states(&self, labels: usize, no_relation: usize, inputs: &[(&MaskedState, &[(usize, usize)])]) -> Result<MaskedState, String> {
        MaskedState::from_document_rows(&self.plan, &self.domains, &self.reference, labels, no_relation, inputs)
    }
}

/// One document per row during detached exposure. Only padding and NONE move when the
/// longest source retires. Byte classes and raw source boundaries keep their coordinates.
struct ExposureRows {
    originals: Vec<usize>,
    layout: DocumentLayout,
    source: SourcePointerContext,
    allowed: Vec<(usize, usize, Vec<usize>)>,
}

impl ExposureRows {
    fn new(originals: Vec<usize>, layout: &DocumentLayout, source: &SourcePointerContext,
        allowed: &[(usize, usize, Vec<usize>)], documents: &[SourcePointerDocument<'_>]) -> Result<Self, String> {
        let full = originals.iter().copied().eq(0..layout.batch());
        let lengths=originals.iter().map(|&row| layout.documents_per_row()[row][0]).collect::<Vec<_>>();
        let tokens=if full {source.none}else{lengths.iter().copied().max().expect("an exposure scope has at least one document")};
        let layout=DocumentLayout::one_document_per_row(&lengths,tokens);
        let plan = SlotPlan::queries(&layout, &vec![vec![0]; originals.len()]).map_err(|error| error.to_string())?;
        let source = if full { source.clone() }
        else if tokens==source.none {source.select_source_rows(&originals,&plan)?}
        else {
            let device=source.h_final.device();
            let hidden=source.h_final.dims()[2];
            let rows=Tensor::<1,Int>::from_data(
                TensorData::new(originals.iter().map(|&row|row as i32).collect::<Vec<_>>(),[originals.len()]),&device);
            let features=source.h_final.clone().narrow(1,0,tokens).select(0,rows);
            let none=source.values.clone().slice([0..1,source.none..source.none+1]).reshape([hidden]);
            let selected=originals.iter().enumerate().map(|(row,&original)|SourcePointerDocument{
                row,document:0,first_token:0,text:documents[original].text,token_offsets:documents[original].token_offsets,
            }).collect::<Vec<_>>();
            SourcePointerContext::new_padded(&plan,features,&selected,none,source.byte_classes)?
        };
        let allowed = originals.iter().enumerate().map(|(row, &original)| (row, 0, allowed[original].2.clone())).collect();
        Ok(Self { originals, layout, source, allowed })
    }

    fn slots(&self, counts: &[usize], labels: usize, no_relation: usize) -> Result<TrainingSlots, String> {
        let counts = self.originals.iter().map(|&row| counts[row]).collect::<Vec<_>>();
        TrainingSlots::new(&self.layout, &self.source, &self.allowed, &counts, labels, no_relation)
    }
}

fn compact_exposure(scope:&ExposureRows,active:&[usize],counts:&[usize],documents:&[SourcePointerDocument<'_>])->bool {
    let rows=&scope.originals;
    active.len()<rows.len() && ((rows.len()-active.len())*4>=rows.len()
        || active.iter().map(|&row|counts[row]).max()<rows.iter().map(|&row|counts[row]).max()
        || active.iter().map(|&row|documents[row].token_offsets.len()).max()<Some(scope.layout.tokens()))
}

fn exposure_cache(cache: &TripletSourceCache, scope:&ExposureRows) -> TripletSourceCache {
    let mut selected=cache.select_rows(&scope.originals);
    let tokens=scope.layout.tokens();
    let full_tokens=cache.early_bank.key.dims()[2];
    if tokens<full_tokens {
        let trim=|tensor:&mut Tensor<4>|{
            let text=tensor.clone().narrow(2,0,tokens);
            let relays=tensor.dims()[2]-full_tokens;
            *tensor=if relays==0 {text} else {Tensor::cat(vec![text,tensor.clone().narrow(2,full_tokens,relays)],2)};
        };
        for bank in [&mut selected.early_bank,&mut selected.final_bank] {
            trim(&mut bank.key);
            trim(&mut bank.value);
        }
        selected.token_priors=selected.token_priors.map(|fields|fields.map(|tensor|
            Tensor::cat(vec![tensor.clone().narrow(1,0,tokens),tensor.narrow(1,full_tokens,1)],1)));
        selected.span_band=selected.span_band.map(|tensor|tensor.narrow(1,0,tokens));
    }
    selected
}

/// `relations`: the encoded relation definitions (`UpdateRelations::leaf` in training). With
/// `read_counts`: return every pre-opening state's count-law inputs and target (`CountState`, H091)
/// and stop at the decision pass, with no objective.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, max_slots:usize, max_calls:usize, own_probability:f64, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, relations: &Tensor<2>,
    device: &Device, read_counts: bool) -> Result<JointObjective, String> {
    let objective_phase = profile::phase("objective", || device.clone());
    let (encoded, tokens) = encode_objective(model, config, examples, physical, pad, device)?;
    let mut result = rollout(model, config, examples, physical, max_slots, max_calls, own_probability, step, rng_seed, occurrence_offset, encoded, relations.clone(), tokens, read_counts, #[cfg(test)] None)?;
    if let Some(timer) = objective_phase { result.timing = timer.finish(); }
    Ok(result)
}

fn encode_objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, pad: u32, device: &Device)
    -> Result<(dre_encoder::EncoderOutput, usize), String> {
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [physical.placement.len(), physical.tokens]), device);
    let encoded = { let _phase = profile::phase("encoder", || device.clone()); model.encode(&input, &layout) };
    Ok((encoded, tokens))
}

#[cfg(test)]
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct RosterObservation {
    pub(crate) documents: Vec<RosterDocument>,
    pub(crate) byte_classes: usize,
    pub(crate) detached_passes: usize,
}

#[cfg(test)]
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct RosterDocument {
    pub(crate) before: usize,
    pub(crate) slots: usize,
    pub(crate) document_absent_sets: usize,
    pub(crate) slot_exclusion_counts: Vec<usize>,
    pub(crate) alias_fanout: usize,
    pub(crate) own: bool,
    pub(crate) assigned_facts: usize,
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn observe_roster(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, max_slots: usize, max_calls: usize,
    own_probability: f64, step: usize, rng_seed: u64, pad: u32, relations: &Tensor<2>, device: &Device)
    -> Result<RosterObservation, String> {
    let (encoded, tokens) = encode_objective(model, config, examples, physical, pad, device)?;
    let mut observation = RosterObservation::default();
    rollout(model, config, examples, physical, max_slots, max_calls, own_probability, step, rng_seed,
        0, encoded, relations.clone(), tokens, false, Some(&mut observation))?;
    Ok(observation)
}

/// The role alias and its canonical boundaries if the slot can hold the pair.
fn canonical_role_aliases<'a>(state:&'a MaskedState,owner:usize,pairs:&'a [EndpointPair])
    ->impl Iterator<Item=(usize,[usize;2])>+'a {
    let mentions=state.reference().owner_document(owner).and_then(|(row,document)|state.reference().document_index(row,document))
        .and_then(|index|state.supplied_endpoint_mentions(index));
    pairs.iter().enumerate().filter_map(move |(index,pair)| {
        if mentions.is_some_and(|mentions|!mentions.contains(pair)) {return None;}
        let canonical=|point|state.reference().canonical_index(owner,point);
        Some((index,[canonical(pair[0])?,canonical(pair[1])?]))
    })
}

fn agreeing_role_aliases<'a>(state:&'a MaskedState,owner:usize,pairs:&'a [EndpointPair],shown:[Option<usize>;2])
    ->impl Iterator<Item=usize>+'a {
    canonical_role_aliases(state,owner,pairs)
        .filter(move |(_,canonical)|canonical.iter().zip(shown).all(|(value,field)|field.is_none_or(|field|field==*value)))
        .map(|(index,_)|index)
}

fn agrees_with_fact(state:&MaskedState,owner:usize,fact:&GoldTriplet,shown:&[Option<usize>;CHAIN_FIELDS])->bool {
    state.allows_relation(owner,fact.label)
        && shown[0].is_none_or(|label|label==fact.label)
        && fact.roles().into_iter().zip(ROLE_FIELDS).all(|(pairs,fields)|
            agreeing_role_aliases(state,owner,pairs,fields.map(|field|shown[field])).next().is_some())
}

/// A complete document's predicted reveals are scored against the assigned fact's canonical
/// aliases, or against EMPTY when the content assignment leaves the slot free.
fn remask_targets(state:&MaskedState,owner:usize,fact:Option<&GoldTriplet>)
    ->Result<[Option<bool>;CHAIN_FIELDS],String>{
    let predicted=&state.revealed_indices()[owner];
    if predicted.iter().all(Option::is_none) {return Ok([None;CHAIN_FIELDS]);}
    let supplied=&state.supplied_indices()[owner];
    let Some(fact)=fact else {
        return Ok(std::array::from_fn(|field|{
            let empty=if field==0 {state.no_relation}else{state.reference().inactive_index(owner)};
            (supplied[field].is_none()).then_some(predicted[field]).flatten().map(|value|value!=empty)
        }));
    };
    if !agrees_with_fact(state,owner,fact,supplied) {return Err("assigned revision fact has no legal alias".into());}
    Ok(std::array::from_fn(|field|{
        let value=predicted[field].filter(|_|supplied[field].is_none())?;
        let mut shown=state.owner_conditioning(owner);
        shown[field]=None;
        if !agrees_with_fact(state,owner,fact,&shown) {shown=*supplied;}
        shown[field]=Some(value);
        Some(!agrees_with_fact(state,owner,fact,&shown))
    }))
}

/// H154: score compatible final placements and known mistakes on partial rows.
/// The content matcher can assign a free slot using only its supplied values. A revision label
/// needs the final selected alias to agree with the slot's predictions too.
fn partial_remask_targets(
    state: &MaskedState,
    owners: std::ops::Range<usize>,
    placed: &[Option<(usize, usize)>],
    gold: &[GoldTriplet],
    absent: &[TupleSet],
    targets: &mut [[Option<bool>; CHAIN_FIELDS]],
) -> Result<(), String> {
    let shown = owners
        .clone()
        .map(|owner| state.owner_conditioning(owner))
        .collect::<Vec<_>>();
    let complete = |fields: &[Option<usize>; CHAIN_FIELDS]| {
        fields[0] != Some(state.no_relation) && fields.iter().all(Option::is_some)
    };
    let mut compatible = vec![false; shown.len()];
    let mut witnesses = vec![None; gold.len()];
    for (slot, (owner, &placement)) in owners.clone().zip(placed).enumerate() {
        let fields = &shown[slot];
        if fields[0] == Some(state.no_relation) || fields.iter().all(Option::is_none) {
            continue;
        }
        let Some((fact, alias)) = placement else {
            continue;
        };
        let assignment = gold[fact].assignment(alias);
        let canonical = state.canonical_assignment(owner, &assignment)?;
        if fields
            .iter()
            .zip(canonical)
            .all(|(shown, value)| shown.is_none_or(|shown| shown == value))
        {
            compatible[slot] = true;
            if complete(fields) {
                witnesses[fact] = Some(slot);
            }
        }
    }
    // Prefer a complete assigned witness. If none exists, protect the first complete occurrence
    // in creation order, including when a partial slot received the content assignment.
    let mut repeats = vec![false; shown.len()];
    for (slot, owner) in owners.clone().enumerate() {
        let fields = &shown[slot];
        if !complete(fields) {
            continue;
        }
        for (fact, witness) in gold.iter().zip(&mut witnesses) {
            if agrees_with_fact(state, owner, fact, fields) {
                repeats[slot] = true;
                witness.get_or_insert(slot);
            }
        }
    }
    for slot in witnesses.into_iter().flatten() {
        repeats[slot] = false;
    }
    for (slot, (owner, target)) in owners.zip(targets).enumerate() {
        let fields=&shown[slot];
        let bad=known_partial_errors(state,owner,fields,gold,absent);
        *target = std::array::from_fn(|field| {
            if state.revealed_indices()[owner][field].is_some()
                && state.supplied_indices()[owner][field].is_none()
            {
                if repeats[slot] || bad[field] {Some(true)}
                else if compatible[slot] {Some(false)}
                else {None}
            } else {
                None
            }
        });
    }
    Ok(())
}

/// A checked false tuple or impossible span needs revision. A boundary error requires a
/// gold label, the opposite span, and the unchanged endpoint to identify its correction.
fn known_partial_errors(state:&MaskedState,owner:usize,fields:&[Option<usize>;CHAIN_FIELDS],gold:&[GoldTriplet],
    absent:&[TupleSet])->[bool;CHAIN_FIELDS] {
    let mut errors=[false;CHAIN_FIELDS];
    let Some(label)=fields[0].filter(|&label|label!=state.no_relation) else {return errors;};
    let role=|role:usize|ROLE_FIELDS[role].map(|field|fields[field]);
    let matches=|pairs:&[EndpointPair],shown:[Option<usize>;2]|shown.iter().all(Option::is_some)
        && agreeing_role_aliases(state,owner,pairs,shown).next().is_some();
    if absent.iter().any(|set|set.relations.contains(&label)&&matches(&set.subjects,role(0))&&matches(&set.objects,role(1))) {
        return [true;CHAIN_FIELDS];
    }
    let reference=state.reference();
    let boundaries=reference.boundaries(owner);
    for (role_index, role_fields) in ROLE_FIELDS.into_iter().enumerate() {
        let shown=role(role_index);
        for (side,field) in role_fields.into_iter().enumerate() {
            errors[field]=shown[side].is_some_and(|index|index>=reference.none_index(owner));
        }
        if let [Some(start),Some(end)]=shown
            && let (Some(start),Some(end))=(boundaries.get(start),boundaries.get(end))
            && start>=end {
            for field in role_fields {errors[field]=true;}
        }
        for (side,field) in role_fields.into_iter().enumerate() {
            if shown.iter().any(Option::is_none) || errors[field] {continue;}
            let mut matching_boundary=shown;
            matching_boundary[side]=None;
            let mut anchored=false;
            let mut correct=false;
            for fact in gold.iter().filter(|fact|fact.label==label) {
                let aliases=fact.roles();
                if matches(aliases[1-role_index],role(1-role_index))
                    && agreeing_role_aliases(state,owner,aliases[role_index],matching_boundary).next().is_some() {
                    anchored=true;
                    correct|=matches(aliases[role_index],shown);
                }
            }
            errors[field]=anchored&&!correct;
        }
    }
    errors
}

/// One-to-one pre-opening placement by maximum agreement with already revealed values.
/// A slot may repair an imperfect fact while preserving its agreeing fields.
fn complete_remask_targets(
    state: &MaskedState,
    owners: std::ops::Range<usize>,
    gold: &[GoldTriplet],
    targets: &mut [[Option<bool>; CHAIN_FIELDS]],
) -> Result<(), String> {
    let impossible = ((owners.len().min(gold.len())+1)*CHAIN_FIELDS) as f64;
    let cost=gold.iter().map(|fact|owners.clone().map(|owner| {
        let supplied=&state.supplied_indices()[owner];
        if !agrees_with_fact(state,owner,fact,supplied) {return impossible;}
        let predicted=&state.revealed_indices()[owner];
        let relation=usize::from(predicted[0]==Some(fact.label));
        let endpoints=fact.roles().into_iter().zip(ROLE_FIELDS).map(|(pairs,fields)|{
            canonical_role_aliases(state,owner,pairs).filter(|(_,pair)|fields.into_iter().zip(pair)
                .all(|(field,&value)|supplied[field].is_none_or(|supplied|supplied==value)))
                .map(|(_,pair)|fields.into_iter().zip(pair)
                    .filter(|&(field,value)|predicted[field]==Some(value)).count())
                .max().expect("a supplied-compatible role alias")
        }).sum::<usize>();
        (CHAIN_FIELDS-relation-endpoints) as f64
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    let mut placed=vec![None;owners.len()];
    for (slot,fact) in dre_relations::triplet::match_triplet_costs(&cost,owners.len())?.matches {
        if cost[fact][slot]<impossible {placed[slot]=Some(&gold[fact]);}
    }
    for ((owner,target),fact) in owners.zip(targets).zip(placed) {
        *target=remask_targets(state,owner,fact)?;
    }
    Ok(())
}

/// Per-document BCE, averaged over labelled reveals, with no derivative on other fields.
fn remask_loss(logits:Tensor<3>,targets:&[[Option<bool>;CHAIN_FIELDS]])->Tensor<1>{
    let dims @ [rows,slots,_]=logits.dims();
    let device=logits.device();
    let layout=|encode:fn(Option<bool>)->f32|Tensor::<3>::from_data(
        TensorData::new(targets.iter().flatten().copied().map(encode).collect::<Vec<_>>(),dims),&device);
    let sign=layout(|target|if target==Some(true) {-1.0}else{1.0});
    let scored=layout(|target|u8::from(target.is_some()) as f32);
    let scored=scored.reshape([rows,slots*CHAIN_FIELDS]);
    let by_field=softplus(logits*sign,1.0).reshape([rows,slots*CHAIN_FIELDS]);
    let count=scored.clone().sum_dim(1).clamp_min(1.0);
    ((by_field*scored).sum_dim(1)/count).reshape([rows])
}

/// The own-state count target's coverage, the forward branch's definition (H089): a slot covers a
/// gold identity when its revealed fields are consistent with one of the identity's aliases (a
/// hidden field is consistent with any value), as a forward survivor covers its fact whatever its
/// hidden fields; one slot covers at most one identity (maximum matching in
/// `pre_opening_missing_target`). A revealed EMPTY slot covers nothing, and an alias the slot
/// cannot hold is not consistent with it.
fn consistent_slot(state:&MaskedState,slot:usize,gold:&[GoldTriplet])->TargetSlot<usize>{
    let fields=state.owner_conditioning(slot);
    if fields[0]==Some(state.no_relation){
        return TargetSlot{born_before_decision:true,state:SlotTargetState::Empty,possible_identities:Vec::new()};
    }
    let possible_identities=gold.iter().enumerate().filter(|(_,fact)|agrees_with_fact(state,slot,fact,&fields))
        .map(|(index,_)|index).collect();
    TargetSlot{born_before_decision:true,state:SlotTargetState::Fact,possible_identities}
}

/// `consistent_slot` for one row's real slots `owners`.
fn consistent_slots(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet])->Vec<TargetSlot<usize>>{
    owners.map(|slot|consistent_slot(state,slot,gold)).collect()
}

/// An own row's coverage at a pre-opening state, `[covered, fully revealed, duplicates]`: the
/// identities its slots cover (`consistent_slots`, one-to-one), those covered by fully revealed
/// slots alone (the H089 R1 count), and the fully revealed slots that repeat a covered identity.
fn own_coverage(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet])->[usize;3]{
    let slots_of=consistent_slots(state,owners.clone(),gold);
    // Simplification T04 (task adaptation): coverage uses one deterministic maximum matching of slot-compatible identities, not a posterior over ambiguous placements; the content target keeps facts on showing slots by the same matching (`placed_facts`).
    let ids=(0..gold.len()).collect::<Vec<_>>();
    let covered=pre_opening_missing_target(&ids,&slots_of).covered_identities.len();
    let revealed=owners.zip(&slots_of).filter(|(slot,_)|state.owner_conditioning(*slot).iter().all(Option::is_some))
        .map(|(_,slot)|slot.clone()).collect::<Vec<_>>();
    let revealed_covered=pre_opening_missing_target(&ids,&revealed).covered_identities.len();
    [covered,revealed_covered,revealed.iter().filter(|slot|!slot.possible_identities.is_empty()).count().saturating_sub(revealed_covered)]
}

/// Which labelled fact, under which of its aliases, each slot of one row is taught (`owners`: the
/// row's real slots; `order`: `creation_order`; `survivors`: a forward row's, `None` on an
/// own-trajectory row). The forward draw decides, never the model's probabilities (H120).
/// Forward row: slot i holds survivor i, and the newborn slots after them take the deleted facts
/// in the same descending lifetime order, so each slot is taught the fact the forward process
/// holds there at a lower level.
/// Own-trajectory row: a slot that shows a value and agrees with a fact keeps one by the count
/// target's rule (`consistent_slots`, one-to-one in `pre_opening_missing_target`; ties by the
/// matching's slot order, each slot trying its facts from the highest lifetime). The fully hidden
/// slots, newborns included, then take the uncovered facts in descending lifetime order: a keyed
/// uniform draw without replacement. A slot that shows values and keeps no fact comes after them,
/// on every record, and takes the next uncovered fact if one is left: the count target counts that
/// fact as missing and the newborn slots are opened for it, so they come first.
/// A slot the caller supplied values for can hold only the facts that agree with them, so the
/// uncovered facts are placed one-to-one: in lifetime order, a fact takes the first empty slot, in
/// the slot order above, that can hold it. When no empty slot can, facts placed before it move to
/// other slots that can hold them (a keeping slot only exchanges its fact for another it agrees
/// with) if that gives it a slot. A fact that has a slot never loses one: as many facts are
/// placed as the slots can hold, and a later fact never puts out an earlier one. Without supplied
/// values no fact moves (the comment at the loop).
/// A slot takes its fact under the keyed alias draw over the aliases it can hold.
/// The D9 report places gold facts on a decoding frame by the own-trajectory rule (`gold_likelihood`).
// Simplification T03 (task adaptation): facts have no fixed positions. The lifetime draw picks which fact each slot learns.
fn placed_facts(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet],order:&[(usize,f64)],
    survivors:Option<&[Survivor]>,seed:u64,key:u64)->Vec<Option<(usize,usize)>>{
    let first=owners.start;
    let mut placed=vec![None;owners.len()];
    let mut covered=vec![false;gold.len()];
    // The slots a fact can be placed on, in the order it tries them, each with the values its fact
    // must agree with; beside them, the fact each holds. The free slots come first, holding nothing.
    let mut ranked:Vec<(usize,[Option<usize>;5])>=Vec::with_capacity(owners.len());
    let mut holders:Vec<Option<usize>>=Vec::with_capacity(owners.len());
    // A free slot's fact must agree with the values the caller supplied there.
    let free=|owner:usize|(owner,state.supplied_indices()[owner]);
    if let Some(survivors)=survivors {
        for (slot,survivor) in survivors.iter().enumerate(){
            placed[slot]=Some((survivor.fact,survivor.alias));covered[survivor.fact]=true;
        }
        ranked.extend(owners.clone().skip(survivors.len()).map(&free));
        holders.resize(ranked.len(),None);
    } else {
        let hidden=|owner:usize|state.owner_conditioning(owner).iter().all(Option::is_none);
        // Facts are named by their place in the lifetime order, so each slot tries its facts from the highest lifetime.
        let mut place=vec![0;gold.len()];
        for (position,&(fact,_)) in order.iter().enumerate(){place[fact]=position;}
        let (showing,consistent):(Vec<usize>,Vec<TargetSlot<usize>>)=owners.clone().filter(|&owner|!hidden(owner)).map(|owner|{
            let mut slot=consistent_slot(state,owner,gold);
            slot.possible_identities.iter_mut().for_each(|fact|*fact=place[*fact]);
            (owner,slot)
        }).unzip();
        let kept=pre_opening_missing_target(&(0..gold.len()).collect::<Vec<_>>(),&consistent);
        let mut keeps:Vec<Option<usize>>=vec![None;owners.len()];
        for (&position,&slot) in kept.covered_identities.iter().zip(&kept.covering_slots){
            let fact=order[position].0;
            keeps[showing[slot]-first]=Some(fact);covered[fact]=true;
        }
        ranked.extend(owners.clone().filter(|&owner|hidden(owner)).map(&free));
        ranked.extend(owners.clone().filter(|&owner|!hidden(owner)&&keeps[owner-first].is_none()).map(&free));
        holders.resize(ranked.len(),None);
        // A keeping slot's fact must agree with everything the slot shows.
        for owner in owners.clone() {
            if keeps[owner-first].is_some() {ranked.push((owner,state.owner_conditioning(owner)));holders.push(keeps[owner-first]);}
        }
    }
    let accepts=|fact:usize,slot:usize|agrees_with_fact(state,ranked[slot].0,&gold[fact],&ranked[slot].1);
    let mut empty=holders.iter().filter(|holder|holder.is_none()).count();
    // What each fact can be placed on, built only when a fact finds no empty slot that can hold it.
    let mut wanted:Option<Vec<Vec<usize>>>=None;
    // Without supplied values every free slot can hold every fact a slot of the row can hold: the
    // legal relations, the source positions and any mention pairs are the document's, the same for
    // each slot. A waiting fact then takes the first empty slot directly, unless no slot can hold it
    // at all, and once no slot is empty the loop ends. No fact moves: the k-th free slot holds the
    // k-th waiting fact that some slot can hold, the placement as it was before facts could move
    // (`rows_without_supplied_values_give_the_k_th_free_slot_the_k_th_waiting_fact_cpu`).
    // `augment` is reached when no empty slot can hold the waiting fact: when the empty slots
    // differ in what they can hold, or when the fact has no legal alias on any slot of the row, in
    // which case its list in `wanted` is empty and `augment` returns false at once.
    for &(fact,_) in order {
        if empty==0 {break;}
        if covered[fact] {continue;}
        let direct=(0..holders.len()).find(|&slot|holders[slot].is_none()&&accepts(fact,slot));
        if let Some(slot)=direct {
            holders[slot]=Some(fact);
        } else {
            let wanted=wanted.get_or_insert_with(||(0..gold.len()).map(|fact|(0..ranked.len()).filter(|&slot|accepts(fact,slot)).collect()).collect());
            if !augment(fact,wanted,&mut holders,&mut vec![false;ranked.len()]) {continue;}
        }
        empty-=1;
    }
    for ((owner,values),holder) in ranked.iter().zip(&holders){
        let Some(fact)=*holder else {continue;};
        let triplet=&gold[fact];
        let [subjects,objects]=[0,1].map(|role|
            agreeing_role_aliases(state,*owner,triplet.roles()[role],ROLE_FIELDS[role].map(|field|values[field])).collect::<Vec<_>>());
        let rank=drawn_alias(seed,key,fact,subjects.len()*objects.len());
        placed[owner-first]=Some((fact,triplet.alias_rank(triplet.alias_indices(rank,&subjects,&objects))));
    }
    placed
}

/// One pre-opening state read for the count fit (H091, `rollout` with `read_counts`): what the
/// count law reads, on the host, and the trainer's count target at that state.
#[derive(Debug,Clone)]
pub(crate) struct CountState {
    /// Index of the document in the objective's examples.
    pub example:usize,
    pub key:u64,
    pub own:bool,
    /// The row's exposure call at the pass (the final pass of a row that advanced counts as its next call).
    pub call:usize,
    pub level:f64,
    pub slots:usize,
    pub n_hat:usize,
    pub empty_mass:f64,
    pub max_slots:usize,
    pub pooled:Vec<f32>,
    pub prior_log_masses:Vec<f64>,
    /// Trusted facts; covered identities (own: `consistent_slots`; forward: survivors); covered by fully revealed slots.
    pub gold:usize,
    pub covered:usize,
    pub revealed_covered:usize,
    /// The count target: `None` without trusted completeness or beyond the legal support.
    pub target:Option<usize>,
    pub beyond_capacity:bool,
    /// The count network's state inputs at the pass (`count_features`, the shared function), their
    /// change since the previous pass, and the scalars the network read.
    pub measures:StateMeasures,
    pub change:StateMeasures,
    pub scalars:Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn count_state(input:&dre_relations::triplet_head::CountLawInput,example:usize,doc:&Occurrence,call:usize,level:f64,
    covered:usize,revealed_covered:usize)->Result<CountState,String>{
    let width=input.pooled.dims()[1];
    let missing=doc.gold.len().checked_sub(covered).ok_or("more distinct covered identities than references")?;
    let beyond_capacity=(doc.complete&&missing>=input.prior_log_masses.len())||doc.overflow;
    Ok(CountState{example,key:doc.key,own:doc.own,call,level,slots:input.slots,n_hat:input.n_hat,empty_mass:input.empty_mass,
        max_slots:input.max_slots,pooled:host(input.pooled.clone().reshape([width]).inner()),prior_log_masses:input.prior_log_masses.clone(),
        gold:doc.gold.len(),covered,revealed_covered,target:(doc.complete&&!beyond_capacity).then_some(missing),beyond_capacity,
        measures:input.measures,change:input.change,scalars:input.scalars.clone()})
}

/// The trusted pre-birth count term. A target beyond the remaining slots has no legal value in
/// the law; it is counted and its count term skipped, never clipped and never a failed run.
enum CountTarget { Unknown, BeyondCapacity, Scored { missing: usize, nll: Tensor<1> } }

// Simplification T05 (design choice): only trusted complete inventories get a missing-count target; partial-label records leave unplaced facts and unmatched slots unknown rather than learning their count.
fn supervised_count(complete:bool,facts:usize,covered:usize,log_q:&Tensor<1>)->Result<CountTarget,String>{
    if !complete{return Ok(CountTarget::Unknown);}
    let remaining_capacity=log_q.dims()[0]-1;
    let missing=facts.checked_sub(covered).ok_or("more distinct covered identities than references")?;
    if missing>remaining_capacity{return Ok(CountTarget::BeyondCapacity);}
    Ok(CountTarget::Scored{missing,nll:log_q.clone().slice([missing..missing+1]).neg()})
}

/// Project the canonical evidence onto supplied fields. The neural state still sees
/// generated predictions. Even a correct generated value remains a clean target.
fn supplied_condition(mut evidence: ChainEvidence, state: &MaskedState, document: &ChainDocument, queries: usize) -> ChainEvidence {
    for (fields, &query) in evidence.fields.iter_mut().zip(&document.slots) {
        let owner = document.row * queries + query;
        for (field, supplied) in fields.iter_mut().zip(&state.supplied_indices()[owner]) {
            if supplied.is_none() {
                *field = FieldEvidence::Hidden;
            }
        }
    }
    evidence
}

struct ContentTarget {
    joint:ChainEvidence,
    positive_fields:usize,
    empties:usize,
    /// Unmatched slots of a partly labelled record whose event excludes the placed facts.
    excluded_slots:usize,
}

impl ContentTarget {
    fn variables(&self) -> usize {
        // With no slots, checked absence is a certain event and contributes zero NLL.
        self.positive_fields+self.empties+self.excluded_slots
            +usize::from(!self.joint.fields.is_empty()&&!self.joint.absent.is_empty())
    }
}

const ROLE_FIELDS: [[usize; 2]; 2] = [[1, 2], [3, 4]];
type EndpointPair = [PointerEndpoint; 2];

struct RolePointerTarget {
    row: usize,
    owner: usize,
    role: usize,
    aliases: BTreeSet<[Option<PointerEndpoint>;2]>,
}

/// Keep every compatible mention of a placed positive's role. Project away supplied sides
/// before removing duplicates, so several supplied aliases cannot multiply the remaining mass.
fn add_role_pointer_targets(targets:&mut Vec<RolePointerTarget>,state:&MaskedState,row:usize,
    owner:usize,fact:&GoldTriplet)->Result<(),String> {
    if fact.label==state.no_relation {return Ok(());}
    for (role,pairs) in fact.roles().into_iter().enumerate() {
        let supplied=ROLE_FIELDS[role].map(|field|state.supplied_indices()[owner][field]);
        if supplied.iter().all(Option::is_some) {continue;}
        let aliases=agreeing_role_aliases(state,owner,pairs,supplied).map(|alias|
            std::array::from_fn(|side|supplied[side].is_none().then_some(pairs[alias][side])))
            .collect::<BTreeSet<_>>();
        if aliases.is_empty() {return Err(format!("placed fact {:?} has no legal pointer mention at owner {owner}",fact.entity_triple));}
        targets.push(RolePointerTarget{row,owner,role,aliases});
    }
    Ok(())
}

fn pointer_indices(values:impl IntoIterator<Item=usize>,device:&Device)->Tensor<1,Int>{
    let values=values.into_iter().map(|value|i32::try_from(value).expect("pointer index fits i32")).collect::<Vec<_>>();
    let count=values.len();
    Tensor::from_data(TensorData::new(values,[count]),device)
}

/// The neural token law and the matching byte law conditional on that token, before either
/// value enters the circuit. Gather only scored slot rows and the byte rows of scored tokens.
fn pointer_alias_log_probabilities(heads:&HeadOutputs,outside:&Tensor<3,Bool>,field:usize,
    aliases:&[(usize,usize,PointerEndpoint)])->Tensor<1>{
    let token_scores=&heads.endpoint_log_potential[field];
    let [rows,queries,tokens]=token_scores.dims();
    let classes=outside.dims()[2];
    let device=token_scores.device();
    let owners=aliases.iter().map(|&(_,owner,_)|owner).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    let token_prob=log_softmax(token_scores.clone().reshape([rows*queries,tokens])
        .select(0,pointer_indices(owners.iter().copied(),&device)).cast(DType::F32),1);
    let token_values=token_prob.reshape([owners.len()*tokens]).select(0,pointer_indices(aliases.iter()
        .map(|&(_,owner,point)|owners.binary_search(&owner).expect("scored token owner")*tokens+point.token),&device));
    let pairs=aliases.iter().map(|&(_,owner,point)|(owner,point.token)).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    let byte_queries=heads.byte_conditionals.queries.clone().narrow(0,field,1).reshape([rows*queries,classes])
        .select(0,pointer_indices(pairs.iter().map(|&(owner,_)|owner),&device)).cast(DType::F32);
    let source_indices=pointer_indices(pairs.iter().map(|&(owner,token)|owner/queries*tokens+token),&device);
    let source=heads.byte_conditionals.source.clone().reshape([rows*tokens,classes]).select(0,source_indices.clone()).cast(DType::F32);
    let outside=outside.clone().reshape([rows*tokens,classes]).select(0,source_indices);
    let byte_prob=log_softmax((byte_queries+source).mask_fill(outside.clone(),f32::NEG_INFINITY),1)
        .mask_fill(outside,f32::NEG_INFINITY);
    let byte_values=byte_prob.reshape([pairs.len()*classes]).select(0,pointer_indices(aliases.iter().map(|&(_,owner,point)|
        pairs.binary_search(&(owner,point.token)).expect("scored byte row")*classes+point.byte_offset),&device));
    token_values+byte_values
}

/// Direct argument supervision on the existing pointer head. Paired starts and ends stay
/// together through the role logsumexp. The document objective still scores the full circuit.
fn role_pointer_losses(heads:&HeadOutputs,outside:&Tensor<3,Bool>,targets:&[RolePointerTarget],rows:usize)->Tensor<1>{
    let device=heads.relation_log_potential.device();
    if targets.is_empty(){return Tensor::zeros([rows],&device);}
    let mut fields:[Vec<(usize,usize,PointerEndpoint)>;4]=std::array::from_fn(|_|Vec::new());
    let mut role_indices=Vec::new();
    for (role_index,target) in targets.iter().enumerate() {
        for alias in &target.aliases {
            let term=role_indices.len();
            role_indices.push(role_index);
            for (side,point) in alias.iter().enumerate() {
                if let Some(point)=point {fields[2*target.role+side].push((term,target.owner,*point));}
            }
        }
    }
    let mut terms=Tensor::<1>::zeros([role_indices.len()],&device);
    for (field,aliases) in fields.iter().enumerate().filter(|(_,aliases)|!aliases.is_empty()) {
        let values=pointer_alias_log_probabilities(heads,outside,field,aliases);
        let at=pointer_indices(aliases.iter().map(|&(term,_,_)|term),&device);
        terms=terms.select_assign(0,at,values,IndexingUpdateOp::Add);
    }
    let indices=pointer_indices(role_indices,&device);
    let maximum=Tensor::<1>::full([targets.len()],f32::NEG_INFINITY,&device)
        .select_assign(0,indices.clone(),terms.clone().detach(),IndexingUpdateOp::Max);
    let shift=maximum.clone().mask_fill(maximum.clone().equal_elem(f32::NEG_INFINITY),0.0);
    let totals=Tensor::<1>::zeros([targets.len()],&device).select_assign(0,indices.clone(),
        (terms-shift.clone().select(0,indices)).exp(),IndexingUpdateOp::Add);
    let losses=(totals.log()+shift).clamp_max(0.0).neg();
    let documents=pointer_indices(targets.iter().map(|target|target.row),&device);
    Tensor::<1>::zeros([rows],&device).select_assign(0,documents,losses,IndexingUpdateOp::Add)
}

/// A placed fact as one tuple set: its relation × every alias's subject pair × every alias's object
/// pair (all of them name the same entity pair, so the product holds only that fact).
fn placed_tuples(fact: &GoldTriplet) -> TupleSet {
    let [mut subjects,mut objects]=fact.roles().map(<[EndpointPair]>::to_vec);
    subjects.sort_unstable();
    objects.sort_unstable();
    TupleSet { relations: vec![fact.label], subjects, objects }
}

fn endpoint_in(evidence: &FieldEvidence, point: PointerEndpoint) -> bool {
    match evidence {
        FieldEvidence::Hidden => true,
        FieldEvidence::Values(tokens) => tokens.contains(&point.token),
        FieldEvidence::EndpointValues(points) => points.contains(&point),
    }
}

/// A role with every start/end combination can use the two separate field laws.
fn cartesian_endpoints(pairs:&[EndpointPair])->Option<[FieldEvidence;2]> {
    let [starts,ends]=[0,1].map(|side|pairs.iter().map(|pair|pair[side]).collect::<BTreeSet<_>>());
    (starts.len()*ends.len()==pairs.len()).then(||
        [starts,ends].map(|points|FieldEvidence::EndpointValues(points.into_iter().collect())))
}

fn role_hidden(condition: &ChainEvidence, slot: usize, role: usize) -> [bool; 2] {
    ROLE_FIELDS[role].map(|field| matches!(condition.fields[slot][field], FieldEvidence::Hidden))
}

/// The clean event of one row. A placed slot takes its fact. An unmatched slot is EMPTY on a
/// complete record; on a partly labelled one it stays unknown (it may be an unlabelled true fact
/// or EMPTY) but may not repeat a fact already placed in another slot (H102): the placed facts
/// are excluded at that slot only.
// Simplification T06 (design choice): partial records supervise placed known facts and exclusions only; gold facts that never receive a slot have no direct content-field loss (count supervision is trusted-only).
fn content_target(condition:&ChainEvidence,placed:&[Option<(usize,usize)>],gold:&[GoldTriplet],
    absent:Vec<TupleSet>,complete:bool,no_relation:usize,none:usize)->Result<ContentTarget,String>{
    let mut joint=condition.clone();
    let (mut positive_fields,mut empties,mut excluded_slots)=(0,0,0);
    joint.absent=absent;
    let repeats = if complete { Vec::new() } else {
        placed.iter().flatten().map(|&(fact, _)| fact).collect::<BTreeSet<_>>().into_iter()
            .map(|fact| placed_tuples(&gold[fact])).collect::<Vec<_>>()
    };
    let supplied = condition.supplied_endpoint_mentions.as_ref().map(|pairs| pairs.iter().copied().collect::<BTreeSet<_>>());
    for (slot,&placement) in placed.iter().enumerate() {
        if let Some((fact,_))=placement {
            let label = gold[fact].label;
            match &condition.fields[slot][0] {
                FieldEvidence::Hidden => positive_fields += 1,
                FieldEvidence::Values(labels) if labels.contains(&label) => (),
                _ => return Err(format!("gold fact {:?} has no compatible relation at slot {slot}", gold[fact].entity_triple)),
            }
            joint.fields[slot][0]=FieldEvidence::Values(vec![label]);
            for (role, candidates) in gold[fact].roles().into_iter().enumerate() {
                let fields = ROLE_FIELDS[role];
                let retained = condition.endpoint_pairs(slot, role).map(|pairs| pairs.iter().copied().collect::<BTreeSet<_>>());
                let pairs = candidates.iter().copied().filter(|pair| {
                    supplied.as_ref().is_none_or(|domain| domain.contains(pair))
                        && retained.as_ref().is_none_or(|domain| domain.contains(pair))
                        && fields.iter().zip(pair).all(|(&field, &point)| point.token != none
                            && endpoint_in(&condition.fields[slot][field], point))
                }).collect::<Vec<_>>();
                if pairs.is_empty() {
                    let name = if role == 0 { "subject" } else { "object" };
                    return Err(format!("gold fact {:?} has no compatible {name} span at slot {slot}", gold[fact].entity_triple));
                }
                positive_fields += role_hidden(condition, slot, role).into_iter().filter(|&hidden| hidden).count();
                if let Some(evidence)=cartesian_endpoints(&pairs) {
                    for (field,evidence) in fields.into_iter().zip(evidence) {
                        joint.fields[slot][field]=evidence;
                    }
                } else {
                    joint.set_slot_endpoint_pairs(slot, role, pairs);
                }
            }
        } else if complete {
            joint.fields[slot][0]=FieldEvidence::Values(vec![no_relation]);empties+=1;
        } else if !repeats.is_empty() && matches!(condition.fields[slot][0],FieldEvidence::Hidden) {
            if joint.slot_absent.is_empty() {joint.slot_absent=vec![Vec::new();placed.len()];}
            joint.slot_absent[slot]=repeats.clone();excluded_slots+=1;
        }
    }
    Ok(ContentTarget{joint,positive_fields,empties,excluded_slots})
}

fn added_role_pairs<'a>(condition: &ChainEvidence, target: &'a ChainEvidence, slot: usize, role: usize) -> Option<&'a [EndpointPair]> {
    target.endpoint_pairs(slot, role).filter(|pairs| Some(*pairs) != condition.endpoint_pairs(slot, role))
}

/// B contains only the original forward survivors' hidden clean fields. The full event T
/// retains newborn content, EMPTY, checked negatives and duplicate exclusions. Both partitions
/// must use the original condition C: making B the API's condition would also change soft
/// evidence selection and the prescribed gradients of revealed fields.
fn forward_hidden_target(condition:&ChainEvidence,target:&ChainEvidence,survivors:usize)->(ChainEvidence,usize){
    let mut projected=condition.clone();
    let mut fields=0;
    for slot in 0..survivors {
        for field in 0..CHAIN_FIELDS {
            if matches!(condition.fields[slot][field],FieldEvidence::Hidden)
                && !matches!(target.fields[slot][field],FieldEvidence::Hidden) {
                projected.fields[slot][field]=target.fields[slot][field].clone();
                fields+=1;
            }
        }
        for (role, role_fields) in ROLE_FIELDS.into_iter().enumerate() {
            let Some(pairs) = added_role_pairs(condition, target, slot, role) else { continue; };
            let hidden = role_hidden(condition, slot, role);
            if hidden == [true, true] {
                projected.set_slot_endpoint_pairs(slot, role, pairs.to_vec());
            } else if let Some(side) = hidden.iter().position(|&hidden| hidden) {
                let points = pairs.iter().map(|pair| pair[side]).collect::<BTreeSet<_>>();
                projected.fields[slot][role_fields[side]] = FieldEvidence::EndpointValues(points.into_iter().collect());
            }
            fields += hidden.into_iter().filter(|&hidden| hidden).count();
        }
    }
    (projected,fields)
}

/// The byte diagnostic replaces newly scored bytes with their token classes. Held
/// endpoints stay exact and a coupled role still contains only its gold token pairs.
fn token_content_target(condition: &ChainEvidence, target: &ChainEvidence, reference: &FieldReference, first_owner: usize)
    -> Option<ChainEvidence> {
    let mut coarse = None;
    let mut by_token = None;
    let supplied = condition.supplied_endpoint_mentions.as_ref().map(|pairs| pairs.iter().copied().collect::<BTreeSet<_>>());
    for (slot, target_fields) in target.fields.iter().enumerate() {
        for (role, fields) in ROLE_FIELDS.into_iter().enumerate() {
            let hidden = role_hidden(condition, slot, role);
            if hidden == [false, false] { continue; }
            if let Some(pairs) = added_role_pairs(condition, target, slot, role) {
                let aliases = by_token.get_or_insert_with(|| {
                    let mut aliases = BTreeMap::<usize, Vec<PointerEndpoint>>::new();
                    for &point in reference.legal_pairs(first_owner) {
                        aliases.entry(point.token).or_default().push(point);
                    }
                    aliases
                });
                let signatures = pairs.iter().map(|pair| std::array::from_fn(|side| {
                    let mut point = pair[side];
                    if hidden[side] { point.byte_offset = 0; }
                    point
                })).collect::<BTreeSet<EndpointPair>>();
                let retained = condition.endpoint_pairs(slot, role).map(|pairs| pairs.iter().copied().collect::<BTreeSet<_>>());
                let mut expanded = Vec::new();
                for signature in signatures {
                    let points = |side: usize| if hidden[side] {
                        aliases.get(&signature[side].token).map(Vec::as_slice).unwrap_or_default()
                    } else { std::slice::from_ref(&signature[side]) };
                    for &start in points(0) {
                        for &end in points(1) {
                            let pair = [start, end];
                            if retained.as_ref().is_none_or(|pairs| pairs.contains(&pair))
                                && supplied.as_ref().is_none_or(|pairs| pairs.contains(&pair)) {
                                expanded.push(pair);
                            }
                        }
                    }
                }
                coarse.get_or_insert_with(|| target.clone()).set_slot_endpoint_pairs(slot, role, expanded);
            } else {
                for (field, hidden) in fields.into_iter().zip(hidden) {
                    if hidden && let FieldEvidence::EndpointValues(points) = &target_fields[field] {
                        let tokens = points.iter().map(|point| point.token).collect::<BTreeSet<_>>();
                        coarse.get_or_insert_with(|| target.clone()).fields[slot][field] = FieldEvidence::Values(tokens.into_iter().collect());
                    }
                }
            }
        }
    }
    coarse
}

/// NLL(T|C) + (w−1) NLL(B|C) = w NLL(B|C) + NLL(T|B,C), under ONE fixed joint.
/// Own rows have no forward bound; all their targets and every count target keep unit weight.
fn forward_hidden_extra_weight(own:bool,level:f64)->f64{
    if own { return 0.0; }
    // A lifetime τ survives when τ ≥ t and then hides with probability t/τ.
    // Integrating over τ gives the uncapped exposure −t ln(t), extended by continuity at zero.
    let exposure = if level > 0.0 { -level * level.ln() } else { 0.0 };
    1.0 / level.max(exposure).max(INVERSE_MASK_FLOOR) - 1.0
}

/// One document of a microbatch: its example, packed encoder row and token range there.
struct BatchDocument { index:usize, packed:usize, range:std::ops::Range<usize> }

/// One document's draws for this occurrence. `order`: its facts by descending forward lifetime
/// (`creation_order`); a forward row's `survivors` are the first of them, at most `max_slots`.
/// `overflow`: more facts survived than `max_slots`; the rest are missing beyond the remaining slots.
struct Occurrence { key:u64, sampled_level:f64, soft:bool, own:bool, gold:Vec<GoldTriplet>, complete:bool, order:Vec<(usize,f64)>,
    survivors:Vec<Survivor>, overflow:bool }

/// One occurrence's own/forward choice: the registered draw against this update's own-trajectory
/// probability (0 during a warm-up). At probability 0.5 it is exactly the draw `< 0.5` of the mix.
pub(super) fn own_trajectory(own_probability:f64,rng_seed:u64,key:u64)->bool {
    f64::from(indexed_uniform(rng_seed,key,0,0,0,EXPOSURE_PURPOSE))<own_probability
}

/// The branch of one opening decision: `open_scale` opens n̂ + 1 (expected missing above n̂ + 1),
/// `open_tail` opens the cut.
fn opening_branch(decision:&dre_relations::slot_born::OpeningDecision,n_hat:usize)->&'static str {
    use dre_relations::slot_born::OpeningKind;
    match decision.kind {
        OpeningKind::Open if decision.expected_missing>n_hat as f64+1.0=>"open_scale",
        OpeningKind::Open=>"open_tail",OpeningKind::Continue=>"continue",OpeningKind::NaturalStop=>"natural_stop",
    }
}

/// One exposure call's opening decision for one row, printed under `DRE_COMPONENT_PROFILE`, beside
/// the counterfactual decision of the same count law, keys and opening code at n̂ = the slots with a
/// fact target (`cf_*`, H078 T1-A).
#[allow(clippy::too_many_arguments)]
pub(super) fn opening_trace_record(step:usize,row:usize,key:u64,call:usize,slots:usize,law:&dre_relations::triplet_head::MissingCountDistribution,
    decision:&dre_relations::slot_born::OpeningDecision,content_change:f64,plan:&dre_relations::slot_born::SlotBirthPlan,
    level:f64,fact_target_slots:usize,gold_facts:usize,counterfactual:&dre_relations::slot_born::OpeningDecision,
    counterfactual_plan:&dre_relations::slot_born::SlotBirthPlan)->serde_json::Value {
    serde_json::json!({"kind":"opening_trace","step":step,"row":row,"key":key,"call":call,"slots":slots,"n_hat":law.n_hat,
        "empty_mass":law.empty_mass,"mu":decision.expected_missing,"tail_cut":decision.tail_cut,"expected_f1":decision.expected_f1,
        "content_change":content_change,"branch":opening_branch(decision,law.n_hat),"newborns":plan.newborn_count,"level":level,
        "next_level":plan.next_level,"terminal":plan.terminal||plan.cap_terminal,"fact_target_slots":fact_target_slots,"gold_facts":gold_facts,
        "cf_n_hat":fact_target_slots,"cf_mu":counterfactual.expected_missing,"cf_tail_cut":counterfactual.tail_cut,
        "cf_branch":opening_branch(counterfactual,fact_target_slots),"cf_newborns":counterfactual_plan.newborn_count,
        "cf_next_level":counterfactual_plan.next_level,"cf_terminal":counterfactual_plan.terminal||counterfactual_plan.cap_terminal})
}

fn soft_parameter_metrics(model:&RelationExtractor)->Tensor<1> {
    use dre_relations::triplet_head::{soft_evidence_strength,soft_mask_scalars};
    let denoiser=&model.denoiser;
    let mut values=Vec::with_capacity(7);
    values.extend(soft_mask_scalars(&denoiser.soft_mask_relation).map(Tensor::inner));
    values.extend(soft_mask_scalars(&denoiser.soft_mask_endpoint).map(Tensor::inner));
    values.push(soft_evidence_strength(denoiser.soft_evidence.val()).inner());
    Tensor::cat(values,0)
}

/// Every document of the microbatch is one row of each head, chain and circuit call (padded to
/// the longest document): the launches of an update do not grow with its documents. Each row
/// keeps its own exposure trajectory, slot count, decisions and stop; a row that stopped its
/// exposure stays unchanged while the others continue.
#[allow(clippy::too_many_arguments)]
fn rollout(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,max_slots:usize,max_calls:usize,own_probability:f64,step:usize,rng_seed:u64,occurrence_offset:usize,
    encoded:dre_encoder::EncoderOutput,relations:Tensor<2>,tokens:usize,read_counts:bool,
    #[cfg(test)] mut roster:Option<&mut RosterObservation>)->Result<JointObjective,String>{
    use DenoisingMetric as M;
    use rand::{SeedableRng,rngs::StdRng};
    use dre_relations::slot_born::{slot_birth_plan,SlotBirthPlan};
    use crate::extract::{ExtractionExit,OpeningRow,PrepassRow,RowCall,apply_prepass_revisions,pre_openings,
        pre_openings_with_laws,refinement_calls,trajectory_exit};
    let device=&encoded.h_final.device();
    let denoising_phase=profile::phase("denoising_pass",||device.clone());
    let mut result=JointObjective::zero(device,tokens);
    let mut metric=[0.0f32;JOINT_METRIC_WIDTH];
    let mut role_diagnostics=[0.0f32;3];
    let mut flow_leaves=Vec::new();
    let mut loss=Tensor::zeros([1],device);
    let mut count_states:Vec<CountState>=Vec::new();
    // Simplification T07 (paper rule): each row contributes one document-level joint event; no division by target-field count, so rows with more scored variables can carry larger NLLs.
    let normalizer=examples.len().max(1) as f64;
    // H145: normalize auxiliary H139 revision BCE over the logical batch's own-trajectory rows so
    // forward rows do not dilute revision gradients and microbatch packing never alters the scale.
    let revision_normalizer=examples.iter().enumerate()
        .filter(|(index,example)|{
            let key=source_key(example,step,occurrence_offset+index,rng_seed);
            own_trajectory(own_probability,rng_seed,key)
        })
        .count().max(1) as f64;
    let labels=relations.dims()[0];
    let no_relation=config.no_relation_label();
    // Keep `relations` as provided by the caller (`UpdateRelations::leaf` stays tracked so
    // head-side `relation_definition_pool`/`norm`/`projection` train even when `freeze_encoder` is true).
    let relations=relations.clone();
    let mut batch=Vec::new();
    for (packed,indices) in physical.placement.iter().enumerate(){
        let mut first_token=0;
        for &index in indices{
            let t=examples[index].tokenized.len();
            batch.push(BatchDocument{index,packed,range:first_token..first_token+t});first_token+=t;
        }
    }
    let rows=batch.len();
    if rows>0 {
        let setup_profile=dre_core::profile::component("rollout_setup",||device.clone());
        // The packed encoder output and its graph, one document per row.
        let width=batch.iter().map(|document|document.range.len()).max().unwrap_or(0);
        let bank=|v:&Tensor<3>|{
            let hidden=v.dims()[2];
            let bank=Tensor::cat(batch.iter().map(|document|{
                let sliced=v.clone().slice([document.packed..document.packed+1,document.range.clone(),0..hidden]);
                let t=document.range.len();
                if t==width {sliced} else {Tensor::cat(vec![sliced,Tensor::zeros([1,width-t,hidden],device)],1)}
            }).collect(),0);
            if config.train.freeze_encoder{bank.detach()}else{bank}
        };
        let (early,final_bank)=(bank(&encoded.h_early),bank(&encoded.h_final));
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&batch.iter().map(|document|document.range.len()).collect::<Vec<_>>(),width),device);
        let offsets=batch.iter().map(|document|examples[document.index].tokenized.tokens().iter()
            .map(|tok|(tok.raw.start(),tok.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
        let source_plan=SlotPlan::queries(&layout.host,&vec![vec![0];rows]).map_err(|e|e.to_string())?;
        let pointer_documents=batch.iter().zip(&offsets).enumerate().map(|(row,(document,offsets))|SourcePointerDocument{
            row,document:0,first_token:0,text:&examples[document.index].record.text,token_offsets:offsets}).collect::<Vec<_>>();
        let source=SourcePointerContext::new(&source_plan,final_bank.clone(),&pointer_documents,model.denoiser.pointer_head.none.val())?;
        result.byte_classes=result.byte_classes.max(source.byte_classes);
        let documents=batch.iter().enumerate().map(|(row,document)|Document{example:document.index,row,document:0,first_token:0}).collect::<Vec<_>>();
        // Each pass sets the rows' level and call; a row's previous pass's measures carry over (H095).
        let mut priors=batch.iter().enumerate().map(|(row,document)|{
            let example=&examples[document.index];
            CountPriorInput::h070_document(row,0,&example.record.source,&example.record.language,example.record.text.len(),max_slots)
        }).collect::<Result<Vec<_>,_>>()?;
        let allowed=batch.iter().enumerate().map(|(row,document)|Ok::<_,String>((row,0,
            crate::schema_domain::schema_domain(config,Some(&examples[document.index].output_schema))?.labels().to_vec())))
            .collect::<Result<Vec<_>,_>>()?;
        let source_prior=model.prepare_source_prior(final_bank.clone(),&layout);
        let token_priors=model.source_token_priors(&source_prior,&layout);
        let span_band=model.source_span_band(&source_prior,&layout);
        let relays=if config.train.freeze_encoder{encoded.relays_final.detach()}else{encoded.relays_final};
        let mut cache=model.denoiser.prepare(early,final_bank,Some(relays),&layout);
        cache.token_priors=Some(token_priors);
        cache.span_band=Some(span_band);
        let mut docs=Vec::with_capacity(rows);
        for (row,document) in batch.iter().enumerate(){
            let example=&examples[document.index];
            let key=source_key(example,step,occurrence_offset+document.index,rng_seed);
            // Midpoints preserve uniform strata but exclude both singular endpoints.
            let sampled_level=f64::from(indexed_uniform(rng_seed,key,0,0,0,TIME_PURPOSE))+0.5/16_777_216.0;
            let soft=f64::from(indexed_uniform(rng_seed,key,0,0,0,SOFT_MASK_PURPOSE))<config.train.soft_mask_probability;
            let own=own_trajectory(own_probability,rng_seed,key);
            let gold=gold_triplets(example,config,&source,&documents[row])?;
            let order=creation_order(gold.len(),rng_seed,key);
            let mut survivors=if own{Vec::new()}else{forward_slots(&gold,&order,sampled_level,rng_seed,key)};
            // A row holds at most `max_slots` facts. The first survivors in lifetime order take the
            // slots; the others are missing facts beyond the remaining slots, as on a full own row:
            // no count term, counted under `missing_beyond_capacity` whether trusted or partial.
            let overflow=survivors.len()>max_slots;
            survivors.truncate(max_slots);
            docs.push(Occurrence{key,sampled_level,soft,own,gold,complete:example.trusted_facts.is_some(),order,survivors,overflow});
        }
        let (own_rows, forward_rows): (Vec<_>, Vec<_>) = (0..rows).partition(|&row| docs[row].own);
        let mut counts = docs.iter().map(|doc| doc.survivors.len()).collect::<Vec<_>>();
        let mut finished = Vec::new();
        // The unfiltered reference exists only to compare against the original exposure workload.
        #[cfg(test)]
        let compact = !FULL_EXPOSURE_REFERENCE.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let compact = true;
        let mut levels=docs.iter().map(|doc|if doc.own{1.0}else{doc.sampled_level}).collect::<Vec<_>>();
        let mut calls=vec![0usize;rows];
        drop(setup_profile);
        let exposure_profile=dre_core::profile::component("exposure_total",||device.clone());
        // Own rows' trajectory states (empty for rows that do not run exposure); the attached
        // decision reads their stored reveal levels (H113).
        // Simplification T08 (design choice): own-trajectory exposure uses one sampled trajectory per occurrence, not an expectation over multiple paths.
        let mut trajectories=(0..rows).map(|_|crate::reverse::TrajectoryState::new(BTreeMap::new(),&mut StdRng::seed_from_u64(0)))
            .collect::<Result<Vec<_>,_>>()?;
        if !own_rows.is_empty() && max_calls > 1 {
            let mut exposed = docs.iter().map(|doc| doc.own).collect::<Vec<_>>();
            let plain = source.without_autodiff();
            // Visit real detached trajectories from the empty state, each until its adaptive
            // clock crosses its occurrence's sampled level. Never force births to fit gold.
            let detached=model.denoiser.valid();
            let mut rngs=docs.iter().map(|doc|StdRng::seed_from_u64(doc.key)).collect::<Vec<_>>();
            let full_cache = cache.without_autodiff();
            let plain_relations=relations.clone().inner();
            let create = |originals| ExposureRows::new(originals,&layout.host,&plain,&allowed,&pointer_documents);
            let initial_rows = if compact { own_rows } else { (0..rows).collect() };
            let mut scope = create(initial_rows)?;
            let mut current = scope.slots(&counts, labels, no_relation)?;
            let mut state = if compact {
                MaskedState::hidden(&current.plan, &current.domains, &current.reference, labels, no_relation)?
            } else {
                current.forward_state(&docs, labels, no_relation)?
            };
            let mut plain_cache = exposure_cache(&full_cache,&scope);
            let transfer = |wanted: Vec<usize>, scope: &ExposureRows, state: &MaskedState, counts: &[usize]| {
                let pairs = wanted.iter().enumerate().map(|(to, row)|
                    (scope.originals.binary_search(row).expect("row in exposure scope"), to)).collect::<Vec<_>>();
                let next_scope = create(wanted)?;
                let slots = next_scope.slots(counts, labels, no_relation)?;
                let next = slots.take_states(labels, no_relation, &[(state, &pairs)])?;
                Ok::<_, String>((next_scope, slots, next))
            };
            let park = |scope: &ExposureRows, state: &MaskedState, keep: &[usize], counts: &[usize],
                finished: &mut Vec<(Vec<usize>, MaskedState)>| {
                let stopped = scope.originals.iter().copied().filter(|row| keep.binary_search(row).is_err()).collect();
                let (scope, _, state) = transfer(stopped, scope, state, counts)?;
                finished.push((scope.originals, state));
                Ok::<_, String>(())
            };
            loop {
                for &row in &scope.originals {
                    exposed[row] &= calls[row] + 1 < max_calls && levels[row] > docs[row].sampled_level;
                }
                let active = scope.originals.iter().copied().filter(|&row| exposed[row]).collect::<Vec<_>>();
                if active.is_empty() { break; }
                if compact && compact_exposure(&scope,&active,&counts,&pointer_documents) {
                    park(&scope, &state, &active, &counts, &mut finished)?;
                    (scope, current, state) = transfer(active.clone(), &scope, &state, &counts)?;
                    plain_cache = exposure_cache(&full_cache,&scope);
                }
                let local = |row: usize| scope.originals.binary_search(&row).expect("row in exposure scope");
                // With the component profile on: this call's synchronized start (seconds, operations).
                let call_start=dre_core::profile::component_profile_enabled().then(||{
                    device.sync().expect("exposure call synchronization");(std::time::Instant::now(),dre_core::profile::fusion_counts())});
                let selected_priors = scope.originals.iter().enumerate().map(|(local, &row)| {
                    priors[row].context.level = levels[row];
                    priors[row].context.call = calls[row];
                    let mut prior = priors[row].clone();
                    prior.row = local;
                    prior
                }).collect::<Vec<_>>();
                let (pre, pass) = detached.step_with_count_inputs(&current.plan, &current.slots, &plain_cache,
                    &current.context, &plain_relations, &current.domains, &state, &current.reference, 1.0, &selected_priors, false)?;
                #[cfg(test)]
                EXPOSURE_SHAPES.with(|shapes| { if let Some(shapes) = &mut *shapes.borrow_mut() {
                    shapes.push((true, scope.originals.clone(), current.plan.slots_per_row()));
                } });
                metric[M::DetachedPasses as usize]+=active.len() as f32;
                let decisions={let _component=dre_core::profile::component("exposure_pre_openings",||device.clone());
                    pre_openings(&pre,&active.iter().map(|&row|OpeningRow{row:local(row),level:levels[row],key:docs[row].key,call:calls[row],
                        hidden_reveal_levels:trajectories[row].hidden_reveal_levels()}).collect::<Vec<_>>(),rng_seed)?};
                if read_counts {
                    let inputs=detached.count_law_inputs(&current.plan,&current.context,&pre,&state,&selected_priors)?;
                    let queries=current.plan.slots_per_row();
                    for &row in &active {
                        let owner=local(row)*queries;
                        let [covered,revealed,_]=own_coverage(&state,owner..owner+counts[row],&docs[row].gold);
                        count_states.push(count_state(&inputs[local(row)],batch[row].index,&docs[row],calls[row],levels[row],covered,revealed)?);
                    }
                }
                if call_start.is_some() {
                    // Opening trace (component profile only): n̂, the EMPTY mass over the row's slots, the law's
                    // mean, cut and content change, the branch and births, the slots with a fact target, and the
                    // counterfactual decision of the same law, keys and opening code at n̂ = those slots.
                    let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
                    let changes=pre.content_changes(&state)?;
                    let queries=current.plan.slots_per_row();
                    let mut fact_targets=laws.iter().map(|law|law.n_hat).collect::<Vec<_>>();
                    // Exposure rows are own-trajectory rows.
                    for &row in &active {
                        let owner=local(row)*queries;
                        fact_targets[local(row)]=placed_facts(&state,owner..owner+counts[row],&docs[row].gold,&docs[row].order,None,
                            rng_seed,docs[row].key).iter().flatten().count();
                    }
                    let counter_laws=detached.counterfactual_count_laws(&current.plan,&current.context,&pre,&state,&selected_priors,
                        &fact_targets)?;
                    let counter=pre_openings_with_laws(&pre,&active.iter().map(|&row|OpeningRow{row:local(row),level:levels[row],key:docs[row].key,call:calls[row],
                        hidden_reveal_levels:trajectories[row].hidden_reveal_levels()}).collect::<Vec<_>>(),rng_seed,&counter_laws)?;
                    for ((&row,decision),counterfactual) in active.iter().zip(&decisions).zip(&counter){
                        let law=laws.get(local(row)).ok_or("trace addresses no count law")?;
                        let plan=slot_birth_plan(counts[row],levels[row],decision)?;
                        let counterfactual_plan=slot_birth_plan(counts[row],levels[row],counterfactual)?;
                        let change=*changes.get(local(row)).ok_or("trace addresses no content change")?;
                        eprintln!("{}",opening_trace_record(step,row,docs[row].key,calls[row],counts[row],law,decision,change,&plan,
                            levels[row],fact_targets[local(row)],docs[row].gold.len(),counterfactual,&counterfactual_plan));
                    }
                }
                let mut births:Vec<Option<SlotBirthPlan>>=vec![None;rows];
                for (&row,decision) in active.iter().zip(&decisions){
                    let plan=slot_birth_plan(counts[row],levels[row],decision)?;
                    if plan.cap_terminal||counts[row]+plan.newborn_count==0{exposed[row]=false;continue;}
                    births[row]=Some(plan);
                }
                let mut revisions=vec![crate::reverse::CallReport::default();rows];
                {
                    let chain=pre.call.documents();
                    let mut pre_rows=trajectories.iter_mut().enumerate().filter_map(|(row,host)|{
                        let births=births[row].as_ref()?;
                        Some(chain.iter().position(|document|document.row==local(row))
                            .ok_or("an exposure row has no pre-opening document")
                            .map(|document|PrepassRow{document,host,births}))
                    }).collect::<Result<Vec<_>,_>>()?;
                    let reports=apply_prepass_revisions(&detached,&pre,&mut state,&current.reference,&mut pre_rows,None,pass.as_ref())?;
                    for (row,report) in pre_rows.iter().zip(reports) {
                        revisions[scope.originals[chain[row.document].row]]=report;
                    }
                }
                for &row in &active {
                    if let Some(plan)=&mut births[row] {
                        crate::reverse::continue_after_revisions(plan,&revisions[row],false);
                        if plan.terminal {births[row]=None;exposed[row]=false;}
                    }
                }
                let advancing=active.iter().copied().filter(|&row|births[row].is_some()).collect::<Vec<_>>();
                if advancing.is_empty() {break;}
                // A stopped row keeps its last count context.
                let laws=pre.missing_count_laws.as_ref().ok_or("exposure pass lacks count law")?;
                for &row in &advancing {priors[row].context.carry(laws[local(row)].measures);}
                drop(pre);
                drop(pass);
                if compact && compact_exposure(&scope,&advancing,&counts,&pointer_documents) {
                    park(&scope, &state, &advancing, &counts, &mut finished)?;
                    (scope, current, state) = transfer(advancing.clone(), &scope, &state, &counts)?;
                    plain_cache = exposure_cache(&full_cache,&scope);
                }
                let grew = advancing.iter().any(|&row| births[row].as_ref().is_some_and(|birth| birth.newborn_count != 0));
                for &row in &advancing {
                    let birth = births[row].as_ref().expect("advancing row has births");
                    trajectories[row].append_births(birth, &mut rngs[row])?;
                    counts[row] += birth.newborn_count;
                }
                if grew {
                    let _component=dre_core::profile::component("exposure_frame",||device.clone());
                    current = scope.slots(&counts, labels, no_relation)?;
                    state = state.expanded(&current.plan, &current.domains, &current.reference)?;
                }
                let post=detached.step(&current.plan,&current.slots,&plain_cache,
                    &current.context,&plain_relations,&current.domains,&state,&current.reference,
                    config.guidance.decoding_temperature as f32)?;
                #[cfg(test)]
                EXPOSURE_SHAPES.with(|shapes| { if let Some(shapes) = &mut *shapes.borrow_mut() {
                    shapes.push((false, scope.originals.clone(), current.plan.slots_per_row()));
                } });
                let chain=post.call.documents();
                let mut row_calls=Vec::with_capacity(advancing.len());
                for ((row,host),rng) in trajectories.iter_mut().enumerate().zip(rngs.iter_mut()){
                    let Some(births)=births[row].as_ref() else {continue;};
                    let local = scope.originals.binary_search(&row).expect("advancing row in exposure scope");
                    let document=chain.iter().position(|document|document.row==local).ok_or("an exposure row has no chain document")?;
                    row_calls.push(RowCall{document,trajectory:0,host,births,rng,revisions:std::mem::take(&mut revisions[row])});
                }
                let shape=call_start.map(|_|{
                    let evidence=state.to_chain_evidence(chain);
                    let program=(0..current.plan.slots_per_row()).filter(|&slot|evidence.iter().any(|evidence|slot<evidence.fields.len()
                        &&(evidence.supplied_endpoint_mentions.is_some()||evidence.absent_at(slot).next().is_some()))).count();
                    let aliases=evidence.iter().flat_map(|evidence|evidence.fields.iter().flatten())
                        .filter(|field|matches!(field,FieldEvidence::EndpointValues(_))).count();
                    (program,aliases)
                });
                refinement_calls(&post,&mut state,&current.reference,&mut row_calls,config.guidance.dependence_threshold)?;
                if let (Some((started,operations)),Some((program,aliases)))=(call_start,shape) {
                    device.sync().expect("exposure call synchronization");
                    eprintln!("{}",serde_json::json!({"kind":"exposure_call","call":calls[advancing[0]],"rows":scope.originals.len(),"rows_advancing":advancing.len(),
                        "widest_slots":current.plan.slots_per_row(),"total_slots":scope.originals.iter().map(|&row|counts[row]).sum::<usize>(),"program_slots":program,
                        "alias_entries":aliases,"operations":dre_core::profile::fusion_counts().since(operations).operations,
                        "seconds":started.elapsed().as_secs_f64()}));
                }
                for &row in &advancing{
                    levels[row]=births[row].as_ref().expect("an advancing row has births").next_level;
                    calls[row]+=1;
                    metric[M::DetachedPasses as usize]+=1.0;
                }
            }
            finished.push((scope.originals, state));
        }
        let mut slots = TrainingSlots::new(&layout.host, &source, &allowed, &counts, labels, no_relation)?;
        let state = if finished.is_empty() {
            slots.forward_state(&docs, labels, no_relation)?
        } else if finished.len() == 1 && finished[0].0.iter().copied().eq(0..rows) {
            // A whole unchanged row layout can cross the autodiff boundary without a state copy.
            finished.pop().expect("full-batch exposure state").1.detached_for(device.is_autodiff())
        } else {
            let forward = slots.forward_state(&docs, labels, no_relation)?;
            let maps = finished.iter().map(|(rows, _)| rows.iter().copied().enumerate().collect::<Vec<_>>()).collect::<Vec<_>>();
            let forward_rows = forward_rows.into_iter().map(|row| (row, row)).collect::<Vec<_>>();
            let mut inputs = finished.iter().zip(&maps).map(|((_, state), map)| (state, map.as_slice())).collect::<Vec<_>>();
            inputs.push((&forward, &forward_rows));
            slots.take_states(labels, no_relation, &inputs)?
        };
        drop(finished);
        drop(exposure_profile);
        // Exactly one pre-birth prediction per document for the decision and count loss.
        // Feedback and discrete decisions are detached; only the selected count NLL
        // differentiates this law, and no post-birth input can change its target.
        let pre_profile=dre_core::profile::component("attached_pre_opening",||device.clone());
        let before=counts.clone();
        for row in 0..rows {priors[row].context.level=levels[row];priors[row].context.call=calls[row];}
        let pre_queries=slots.plan.slots_per_row();
        let mut revision_rows = vec![false; rows];
        let mut revision_owners = Vec::new();
        if !read_counts {
            for (row, _) in docs.iter().enumerate().filter(|(_, doc)| doc.own) {
                let first = revision_owners.len();
                revision_owners.extend((row*pre_queries..row*pre_queries+before[row]).filter(|&owner| {
                    state.revealed_indices()[owner].iter().zip(&state.supplied_indices()[owner])
                        .any(|(revealed, supplied)| revealed.is_some() && supplied.is_none())
                }));
                revision_rows[row] = revision_owners.len() > first;
            }
        }
        let train_remasking = !revision_owners.is_empty();
        // Trusted count NLL also trains the source and slot features through both poolers.
        // Keep that graph on rows with count supervision, and keep H139's own parameter graph.
        let plain_pre=device.is_autodiff() && (read_counts||docs.iter().all(|doc|!doc.complete));
        let plain_denoiser=plain_pre.then(||model.denoiser.valid());
        let mut state=if plain_pre {state.detached_for(false)} else {state};
        let (mut pre,pass)=if let Some(denoiser)=&plain_denoiser {
            denoiser.step_with_count_inputs(&slots.plan,&slots.slots.without_autodiff(),&cache.without_autodiff(),
                &slots.context.without_autodiff(),&relations.clone().inner(),&slots.domains.without_autodiff(),&state,state.reference(),1.0,&priors,false)?
        }else{
            model.denoiser.step_with_count_inputs_for_remask_owners(&slots.plan,&slots.slots,&cache,&slots.context,&relations,
                &slots.domains,&state,&slots.reference,1.0,&priors,&revision_owners)?
        };
        let revision_logits=if plain_pre && train_remasking {
            let held=state.held_rows(&pre);
            let pass=pass.as_ref().ok_or("remask owners have no pre-opening pass")?;
            let logits=model.denoiser.remask_logits_for_owners(&pre,&state,pass,&held,&revision_owners)?;
            pre.remask_logits=Some(logits.clone().inner());
            Some(logits)
        } else {pre.remask_logits.clone()};
        #[cfg(test)]
        if EXPOSURE_SHAPES.with(|shapes| shapes.borrow().is_some()) {
            EXPOSURE_RESULT.with(|capture| *capture.borrow_mut() = Some((state.clone(), state.held_rows(&pre))));
        }
        // Own rows read the stored levels their exposure reached (a terminal decision before the
        // crossing kept the preterminal state); forward rows reconstruct theirs (H113).
        let decisions=pre_openings(&pre,&(0..rows).map(|row|OpeningRow{row,level:levels[row],key:docs[row].key,call:calls[row],
            hidden_reveal_levels:if docs[row].own {trajectories[row].hidden_reveal_levels()} else {forward_hidden_reveal_levels(&docs[row].survivors)}})
            .collect::<Vec<_>>(),rng_seed)?;
        let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
        let mut duplicate_slots=Vec::with_capacity(rows);
        let mut covered=Vec::with_capacity(rows);
        let mut count_terms=Vec::with_capacity(rows);
        let mut missing=Vec::with_capacity(rows);
        let mut beyond_capacity=Vec::with_capacity(rows);
        let mut revisions=revision_logits.as_ref().map(|_|vec![[None;CHAIN_FIELDS];rows*pre_queries]);
        let mut absent=if read_counts {Vec::new()} else {
            let _profile=dre_core::profile::component("attached_absent_sets",||device.clone());
            docs.iter().enumerate().map(|(row,doc)|absent_sets(&examples[batch[row].index],config,&source,&documents[row],&doc.gold))
                .collect::<Result<Vec<_>,_>>()?
        };
        let final_inputs=if read_counts {
            let denoiser=plain_denoiser.as_ref().unwrap_or(&model.denoiser);
            Some(denoiser.count_law_inputs(&slots.plan,&pre.context,&pre,&state,&priors)?)
        } else {None};
        for (row,doc) in docs.iter().enumerate(){
            let owners=row*pre_queries..row*pre_queries+before[row];
            let [count,revealed_covered,duplicates]=if doc.own{own_coverage(&state,owners.clone(),&doc.gold)}else{[doc.survivors.len(),0,0]};
            if let Some(revisions)=&mut revisions && revision_rows[row] {
                if doc.complete {
                    complete_remask_targets(&state,owners.clone(),&doc.gold,&mut revisions[owners])?;
                }else{
                    let placed=placed_facts(&state,owners.clone(),&doc.gold,&doc.order,None,rng_seed,doc.key);
                    partial_remask_targets(&state,owners.clone(),&placed,&doc.gold,&absent[row],&mut revisions[owners])?;
                }
            }
            let law=laws.get(row).ok_or("pre-opening pass lacks a document's count law")?;
            let (target,term,beyond)=match supervised_count(doc.complete,doc.gold.len(),count,&law.log_probabilities)
                .map_err(|e|format!("{}: {e}",examples[batch[row].index].record.id))? {
                CountTarget::Unknown=>(None,Tensor::zeros([1],device),doc.overflow),
                CountTarget::BeyondCapacity=>(None,Tensor::zeros([1],device),true),
                CountTarget::Scored{missing,nll}=>(Some(missing),nll,false),
            };
            // Fully revealed slots: the represented duplicates metric, and under the profile the
            // target the earlier fully-revealed definition would have given (H089 R1).
            duplicate_slots.push(duplicates);
            if let Some(inputs)=&final_inputs
                &&!(doc.own&&count_states.iter().any(|state:&CountState|state.example==batch[row].index&&state.call==calls[row])) {
                let revealed=if doc.own{revealed_covered}else{doc.survivors.iter().filter(|survivor|survivor.reveal.iter().all(|&shown|shown)).count()};
                count_states.push(count_state(&inputs[row],batch[row].index,doc,calls[row],levels[row],count,revealed)?);
            }
            if dre_core::profile::component_profile_enabled()&&target.is_some() {
                eprintln!("{}",serde_json::json!({"kind":"count_target","step":step,"row":row,"own":doc.own,"gold":doc.gold.len(),
                    "slots":before[row],"n_hat":law.n_hat,"target":target,"target_fully_revealed":doc.own.then(||doc.gold.len()-revealed_covered),
                    "q0":f64::from(host(law.log_probabilities.clone().inner())[0]).exp()}));
            }
            covered.push(count);count_terms.push(term);missing.push(target);beyond_capacity.push(beyond);
        }
        drop(pre_profile);
        if read_counts {
            // A read ends at the decision pass: nothing after it (births, the content call, the
            // linker) changes a recorded state, and it costs most of a read (H091 run 1: ~5 s per
            // document for one forward state). No objective or metric is returned.
            result.count_states=count_states;
            return Ok(result);
        }
        let mask_profile=dre_core::profile::component("attached_soft_mask_frame",||device.clone());
        let mut birth_plans=(0..rows).map(|row|{
            let births=slot_birth_plan(before[row],levels[row],&decisions[row])?;
            Ok::<_,String>(if calls[row]+1==max_calls {births.at_call_cap(&decisions[row])}else{births})
        }).collect::<Result<Vec<_>,_>>()?;
        let mut soft_rows=(0..rows).map(|row|docs[row].soft&&before[row]>0).collect::<Vec<_>>();
        let reference=state.reference().clone();
        let marginals=if train_remasking || soft_rows.contains(&true) {
            Some(pre.own_canonical_marginals(&state,&reference)?)
        } else {None};
        if let Some(marginals)=&marginals {
            state.set_soft_mask_rows(pre.soft_mask(marginals,&reference),&(0..rows).filter(|&row|soft_rows[row]).collect::<Vec<_>>());
        }
        if train_remasking {
            let denoiser=plain_denoiser.as_ref().unwrap_or(&model.denoiser);
            let mut selected=trajectories.iter_mut().enumerate().zip(&birth_plans)
                .filter_map(|((row,host),births)|revision_rows[row].then_some(PrepassRow{document:row,host,births}))
                .collect::<Vec<_>>();
            let reports=apply_prepass_revisions(denoiser,&pre,&mut state,&reference,&mut selected,marginals.as_ref(),pass.as_ref())?;
            drop(selected);
            for ((row,births),report) in birth_plans.iter_mut().enumerate().filter(|(row,_)|revision_rows[*row]).zip(&reports) {
                crate::reverse::continue_after_revisions(births,report,calls[row]+1==max_calls);
                soft_rows[row]|=!report.remasked.is_empty();
            }
        }
        if let Some(mask)=state.soft_mask() {
            let mask=mask.kept(&(0..rows*pre_queries).map(|owner|soft_rows[owner/pre_queries]).collect::<Vec<_>>());
            #[cfg(test)]
            let mask=if CLOSED_SOFT_INPUT.with(std::cell::Cell::get){mask.with_input_closed()}else{mask};
            state=state.with_soft_mask(mask);
        }
        let mut after=before.clone();
        let mut openings=vec![0;rows];
        for row in 0..rows{
            let births=&birth_plans[row];
            let at_capacity=before[row]==max_slots&&priors[row].prior.missing_mass_beyond(laws[row].filled,levels[row],0)?>0.0;
            match trajectory_exit(births,at_capacity) {
                Some(ExtractionExit::Capacity)=>metric[M::CapacityExits as usize]+=1.0,
                Some(ExtractionExit::NaturalStop)=>metric[M::NaturalStops as usize]+=1.0,
                Some(ExtractionExit::CallCap)=>metric[M::CallCapExits as usize]+=1.0,
                _=>{}
            }
            openings[row]=births.newborn_count;
            after[row]=before[row]+births.newborn_count;
        }
        drop(pre);
        drop(pass);
        drop(plain_denoiser);
        if plain_pre {state=state.detached_for(true);}
        if after!=before {
            slots=TrainingSlots::new(&layout.host,&source,&allowed,&after,labels,no_relation)?;state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
        }
        drop(mask_profile);
        let absent_count=absent.iter().map(Vec::len).collect::<Vec<_>>();
        role_diagnostics[2]=docs.iter().zip(&after).zip(&absent_count)
            .filter(|&((doc,&slots),&sets)|doc.gold.is_empty()&&slots==0&&sets>0).count() as f32;
        let (mut matched,mut positive_fields,mut empty_labels,mut variables)=(vec![0;rows],vec![0;rows],vec![0;rows],vec![0;rows]);
        let mut repeat_excluded=vec![0;rows];
        let mut forward_fields=vec![0;rows];
        let extra_weights=docs.iter().zip(&levels).map(|(doc,&level)|forward_hidden_extra_weight(doc.own,level)).collect::<Vec<_>>();
        let mut forward_nll=Tensor::<1>::zeros([rows],device);
        let mut forward_extra=Tensor::<1>::zeros([rows],device);
        let mut content=Tensor::<1>::zeros([rows],device);
        let mut byte=Tensor::<1>::zeros([rows],device);
        let mut role_argument=Tensor::<1>::zeros([rows],device);
        let mut gate_squares=None;
        let mut soft_metrics=None;
        let (target_documents,conditions,targets,forward_targets,byte_targets,byte_rows,role_targets)={
            let targets_profile=dre_core::profile::component("attached_targets",||device.clone());
            // The slot axis after births.
            let queries=slots.plan.slots_per_row();
            let target_documents=after.iter().enumerate().map(|(row,&slots)|ChainDocument{
                row,source_document:0,slots:(0..slots).collect(),
            }).collect::<Vec<_>>();
            // A generated reveal is a prediction to revise, not supplied truth. Keep it
            // in the neural state but don't pin even a wrong prediction in the clean event.
            let conditions=state.to_chain_evidence(&target_documents).into_iter().zip(&target_documents).zip(&docs)
                .map(|((evidence,document),doc)|if doc.own {supplied_condition(evidence,&state,document,queries)} else {evidence})
                .collect::<Vec<_>>();
            let mut targets=conditions.iter().map(|condition|ChainEvidence::hidden(condition.fields.len())).collect::<Vec<_>>();
            let mut forward_targets=docs.iter().any(|doc|!doc.own&&!doc.survivors.is_empty()).then(||conditions.clone());
            let mut byte_targets=targets.clone();
            let mut byte_rows=vec![false;rows];
            let mut role_targets=Vec::new();
            let byte_diagnostic=cfg!(test) || dre_core::profile::component_profile_enabled();
            // Which fact a slot is taught comes from the forward draw and the shown values alone.
            for row in 0..rows {
                let doc=&docs[row];
                let first_owner=row*queries;
                let placed=placed_facts(&state,first_owner..first_owner+after[row],&doc.gold,&doc.order,
                    (!doc.own).then_some(doc.survivors.as_slice()),rng_seed,doc.key);
                matched[row]=placed.iter().flatten().count();
                let target=content_target(&conditions[row],&placed,&doc.gold,std::mem::take(&mut absent[row]),doc.complete,no_relation,source.none)
                    .map_err(|error|format!("{error} in {}",examples[batch[row].index].record.id))?;
                #[cfg(test)]
                if let Some(roster) = roster.as_deref_mut() {
                    let mut aliases = BTreeMap::<usize, usize>::new();
                    for meta in source.token_offsets[row].iter().flatten() {
                        for &offset in &meta.valid_offsets {
                            *aliases.entry(meta.start + offset).or_default() += 1;
                        }
                    }
                    roster.documents.push(RosterDocument {
                        before: before[row],
                        slots: after[row],
                        document_absent_sets: target.joint.absent.len(),
                        slot_exclusion_counts: (0..after[row]).map(|q|target.joint.slot_absent(q).len()).collect(),
                        alias_fanout: aliases.values().copied().max().unwrap_or(1),
                        own: doc.own,
                        assigned_facts: matched[row],
                    });
                    continue;
                }
                positive_fields[row]=target.positive_fields;empty_labels[row]=target.empties;repeat_excluded[row]=target.excluded_slots;
                variables[row]=target.variables();
                for (slot,placement) in placed.iter().enumerate() {
                    if let Some((fact,_))=placement {
                        add_role_pointer_targets(&mut role_targets,&state,row,first_owner+slot,&doc.gold[*fact])?;
                    }
                }
                if byte_diagnostic && let Some(tokens)=token_content_target(&conditions[row],&target.joint,&slots.reference,first_owner) {
                    byte_targets[row]=tokens;byte_rows[row]=true;
                }
                if !doc.own && !doc.survivors.is_empty() {
                    let (forward,fields)=forward_hidden_target(&conditions[row],&target.joint,doc.survivors.len());
                    forward_targets.as_mut().expect("forward survivors have targets")[row]=forward;
                    forward_fields[row]=fields;
                }
                targets[row]=target.joint;
            }
            drop(targets_profile);
            (target_documents,conditions,targets,forward_targets,byte_targets,byte_rows,role_targets)
        };
        #[cfg(test)]
        if let Some(roster) = roster {
            roster.byte_classes = source.byte_classes;
            roster.detached_passes = metric[M::DetachedPasses as usize] as usize;
            return Ok(result);
        }
        if after.iter().any(|&count|count>0) {
            let attached={let _component=dre_core::profile::component("attached_content_pass",||device.clone());
                model.denoiser.step(&slots.plan,&slots.slots,&cache,&slots.context,&relations,&slots.domains,
                &state,&slots.reference,1.0)?};
            if attached.call.documents()!=target_documents.as_slice() {
                return Err("the content call does not match the prepared gold events".into());
            }
            let queries=slots.plan.slots_per_row();
            if !role_targets.is_empty() {
                let _component=dre_core::profile::component("attached_pointer_arguments",||device.clone());
                role_diagnostics[1]=role_targets.len() as f32;
                role_argument=role_pointer_losses(&attached.heads,&slots.context.byte_outside,&role_targets,rows);
            }
            let scored=(0..rows).map(|row|variables[row]>0).collect::<Vec<_>>();
            if scored.contains(&true) {
                let _component=dre_core::profile::component("attached_event_likelihood",||device.clone());
                let mask=|flags:&[bool]|Tensor::<1>::from_floats(flags.iter().map(|&flag|if flag {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),device);
                let forward_rows = (0..rows).filter(|&row| forward_fields[row] > 0).collect::<Vec<_>>();
                let forward_targets = (!forward_rows.is_empty()).then(|| (
                    forward_targets.as_deref().expect("scored forward fields have targets"),
                    forward_rows.as_slice(),
                ));
                let (nll, forward, leaves) = attached.call.training_event_nll(&targets, &conditions, forward_targets);
                if let Some(forward)=forward {
                    forward_nll=forward;
                    forward_extra=forward_nll.clone()*Tensor::<1>::from_floats(
                        extra_weights.iter().map(|&weight|weight as f32).collect::<Vec<_>>().as_slice(),device);
                }
                if let Some(leaves)=leaves {
                    let reach=attached.call.reach(&(0..rows).map(|row|ChainEvidence::hidden(after[row])).collect::<Vec<_>>(),
                        &scored.iter().map(|&scored|if scored {1.0} else {0.0}).collect::<Vec<_>>());
                    // Two event partitions, but one document reach and one original target count.
                    flow_leaves.push((leaves,reach,scored.iter().filter(|&&scored|scored).count(),variables.iter().sum::<usize>()));
                }
                // Documents without a target variable have no content term.
                content=nll*mask(&scored);
                if byte_rows.contains(&true) {
                    // A diagnostic outside the loss: its value on the plain call, with no derivatives on the tape.
                    byte=(content.clone().inner()-attached.call.without_autodiff().event_nll(&byte_targets,&conditions))*mask(&byte_rows).inner();
                }
            }
            let metrics_profile=dre_core::profile::component("attached_metrics",||device.clone());
            if let (Some(strength),Some(mask))=(attached.soft_mask_strength.as_ref(),state.soft_mask()) {
                let cells=rows*queries*CHAIN_FIELDS;
                soft_metrics=Some((strength.clone().inner().reshape([cells]),mask.entropy.clone().inner().reshape([cells])));
            }
            // Real slots only: padded slots of shorter rows are not a document's gates.
            let gates=attached.heads.transition_log_gates.clone().inner();
            let real=Tensor::<1>::from_floats((0..rows*queries).map(|owner|if owner%queries<after[owner/queries] {1.0f32} else {0.0})
                .collect::<Vec<_>>().as_slice(),&gates.device()).reshape([rows,queries,1,1]);
            gate_squares=Some((gates.powi_scalar(2)*real).sum());
            drop(metrics_profile);
        }
        let loss_profile=dre_core::profile::component("attached_loss_linker",||device.clone());
        let (revision_loss,has_revision_loss)=if let (Some(logits),Some(targets))=(revision_logits,revisions.as_ref()) {
            let scored_count=targets.iter().flatten().filter(|target|target.is_some()).count();
            metric[M::RemaskTargets as usize]+=scored_count as f32;
            metric[M::WrongRevealedFields as usize]+=targets.iter().flatten().filter(|&&target|target==Some(true)).count() as f32;
            if scored_count>0 {(remask_loss(logits,targets),true)}
            else {(Tensor::zeros([rows],device),false)}
        }else{(Tensor::zeros([rows],device),false)};
        let count=Tensor::cat(count_terms,0);
        let nll=content+count.clone();
        // Simplification T09 (paper rule / task adaptation): survival exposure weighting applies only
        // to forward-hidden survivor fields B. Chain rule preserves the full original event T:
        // NLL(T|C)+(w−1)NLL(B|C)=w NLL(B|C)+NLL(T|B,C). Own rows and count keep unit weight.
        let weighted_nll=nll.clone()+forward_extra.clone();
        // Simplification T10 (design choice): the entity linker is an auxiliary loss, separate from the diffusion joint and not multiplied by inverse-level weight.
        let linker=linker_losses_batched(model,&source,examples,&documents)?;
        let mut readback=vec![nll.inner(),byte.inner(),count.inner(),linker.clone().inner(),
            weighted_nll.clone().inner(),forward_nll.inner(),forward_extra.inner(),revision_loss.clone().inner(),
            role_argument.clone().inner(),soft_parameter_metrics(model)];
        let has_gates=gate_squares.is_some();
        readback.extend(gate_squares);
        let has_soft_metrics=soft_metrics.is_some();
        if let Some((strength,entropy))=soft_metrics {readback.extend([strength,entropy]);}
        let values=host(Tensor::cat(readback,0));
        let scalar_start=9*rows;
        metric[M::SoftMaskScaleRelation as usize..=M::SoftEvidenceEndpoint as usize]
            .copy_from_slice(&values[scalar_start..scalar_start+8]);
        if has_gates {
            metric[M::TransitionGateSquares as usize]+=values[scalar_start+8];
            let queries=slots.plan.slots_per_row();
            let cells=rows*queries*CHAIN_FIELDS;
            let soft=&values[scalar_start+9..];
            for (row,&live) in after.iter().enumerate() {
                for slot in 0..live {
                    let owner=row*queries+slot;
                    for (field,observed) in state.owner_conditioning(owner).iter().enumerate() {
                        let offset=owner*CHAIN_FIELDS+field;
                        if observed.is_some() {
                            metric[field_metric_index(0,field)]+=1.0;
                            metric[M::RevealedFields as usize]+=1.0;
                        } else if has_soft_metrics && soft[offset]>0.0 {
                            let entropy=soft[cells+offset];
                            metric[field_metric_index(1,field)]+=1.0;
                            metric[field_metric_index(2,field)]+=soft[offset];
                            metric[field_metric_index(3,field)]+=entropy;
                            metric[entropy_bin_metric_index(usize::from(field>0),entropy)]+=1.0;
                        }
                    }
                }
            }
        }
        loss=loss+(weighted_nll+linker+role_argument).sum()/normalizer;
        if has_revision_loss {loss=loss+revision_loss.sum()/revision_normalizer;}
        drop(loss_profile);
        for row in 0..rows {
            let doc=&docs[row];
            let values=[values[row],values[rows+row],values[2*rows+row],values[3*rows+row],
                values[4*rows+row],values[5*rows+row],values[6*rows+row],values[7*rows+row],values[8*rows+row]];
            if values.iter().any(|v|!v.is_finite()){return Err(format!("non-finite slot-born objective in {}: {values:?}",examples[batch[row].index].record.id));}
            role_diagnostics[0]+=values[8];
            let weighted=values[4];
            let level=levels[row];
            let soft=doc.soft&&before[row]>0;
            let variables=variables[row]+usize::from(missing[row].is_some());
            let duplicates=duplicate_slots[row];
            for (field,value) in [(M::Objective,weighted/normalizer as f32),(M::LinkerLoss,values[3]/normalizer as f32),
                (M::RemaskLoss,values[7]/revision_normalizer as f32),
                (M::TargetVariables,variables as f32),(M::TargetNll,values[0]),(M::WeightedNll,weighted),(M::ByteNll,values[1]),
                (M::ForwardHiddenFields,forward_fields[row] as f32),(M::ForwardHiddenNll,values[5]),
                (M::ForwardHiddenExtraNll,values[6]),(M::UnitRemainderNll,values[0]-values[5]),
                (M::CountNll,values[2]),(M::CountTargets,u8::from(missing[row].is_some()) as f32),(M::MissingTargets,missing[row].unwrap_or(0) as f32),
                (M::CountOverflows,u8::from(beyond_capacity[row]) as f32),
                (M::Documents,1.0),(M::ExhaustiveDocuments,u8::from(doc.complete) as f32),(M::LabelledFacts,doc.gold.len() as f32),
                (M::AssignedFacts,matched[row] as f32),(M::PreBirthSlots,before[row] as f32),(M::Openings,openings[row] as f32),
                (M::OwnDocuments,u8::from(doc.own) as f32),(M::DuplicateSlots,duplicates as f32),(M::SpareSlots,(after[row]-matched[row]) as f32),
                (M::EmptyTargets,empty_labels[row] as f32),(M::RepeatExcludedSlots,repeat_excluded[row] as f32),(M::AbsentSets,absent_count[row] as f32),(M::NoiseTime,level as f32),
                (M::SoftMaskedDocuments,u8::from(soft) as f32),
                (M::TargetFields,positive_fields[row] as f32),(M::QueryRows,after[row] as f32)]{metric[field as usize]+=value;}
            if doc.complete{
                for (field,value) in [(M::ExhaustiveTargetVariables,variables as f32),(M::ExhaustiveTargetNll,values[0]),
                    (M::ExhaustiveWeightedNll,weighted),(M::ExhaustiveByteNll,values[1]),(M::ExhaustiveLabelledFacts,doc.gold.len() as f32)]{
                    metric[field as usize]+=value;
                }
            }
            for (field,value) in [1.0,u8::from(soft) as f32,variables as f32,values[0],weighted,positive_fields[row] as f32,level as f32].into_iter().enumerate(){
                metric[noise_metric_index(level,field)]+=value;
            }
            result.slots+=after[row];
        }
    }else{
        metric[M::SoftMaskScaleRelation as usize..=M::SoftEvidenceEndpoint as usize]
            .copy_from_slice(&host(soft_parameter_metrics(model)));
    }
    metric[M::Microbatches as usize]=1.0;
    result.total=loss.clone().detach();
    if device.is_autodiff() && loss.is_tracked(){
        let _phase=profile::phase("step.backward",||device.clone());
        let grads={let _component=dre_core::profile::component("step_backward",||device.clone());loss.backward()};
        let flows_profile=dre_core::profile::component("flow_extract",||device.clone());
        let flows=flow_leaves.into_iter().map(|(leaves,reach,documents,targets)| {
            UpdateFlows::new(leaves.extract(&grads),normalizer,reach,documents,targets)
        });
        result.circuit_flows=sum_microbatch_flows(flows,model.denoiser.chain_circuit.states())?;
        drop(flows_profile);
        // The relation definitions' encoder runs its backward once per update on the summed
        // gradient of this leaf (`UpdateRelations`); a detached input has none.
        result.relation_gradient=relations.grad(&grads);
        result.gradients=Some(GradientsParams::from_grads(grads,model));
    }
    if let Some(timer)=denoising_phase{result.denoising_wall_seconds=timer.finish().wall_seconds;}
    profile::phase_values("denoising_metrics",&metric);
    profile::phase_values("role_argument_metrics",&role_diagnostics);
    result.denoising_metrics=metric;
    result.count_states=count_states;
    Ok(result)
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
/// IDs): every annotated mention, batched in one `LinkBatch::within_documents` call across the
/// microbatch while preserving exact per-document mean BCE.
fn linker_losses_batched(model: &RelationExtractor, context: &SourcePointerContext, examples: &[ProductionExample],
    documents: &[Document]) -> Result<Tensor<1>, String> {
    use dre_relations::same_entity::{LinkBatch, link_targets};
    // Simplification T11 (design choice): linker supervision is a separate loss on detached encoder output, with no diffusion-time weighting.
    if documents.is_empty() {
        return Ok(Tensor::zeros([0], &context.h_final.device()));
    }
    let mut all_mentions = Vec::new();
    let mut all_identities = Vec::new();
    let mut doc_lookup = std::collections::BTreeMap::new();
    for (doc_idx, document) in documents.iter().enumerate() {
        doc_lookup.insert((document.row, document.document), doc_idx);
        let record = &examples[document.example].record;
        let mentions = record.entities.iter().flat_map(|entity| entity.mentions.iter().map(|mention| (mention.start, mention.end))).collect();
        let (mentions, identities) = terminal_link_mentions(record, document, context, mentions)?;
        all_mentions.extend(mentions);
        all_identities.extend(identities);
    }
    let links = LinkBatch::within_documents(all_mentions).map_err(|error| error.to_string())?;
    let targets = link_targets(&links, &all_identities);
    let pair_document: Vec<usize> = links.pairs().iter().map(|&(left, _)| {
        let m = &links.mentions()[left];
        doc_lookup[&(m.row, m.document)]
    }).collect();
    Ok(model.same_entity_linker.training_losses_per_document(
        context.h_final.clone().detach(),
        &links,
        None,
        &targets,
        &pair_document,
        documents.len(),
    ))
}

#[path = "production_gold_likelihood.rs"]
pub(crate) mod gold_likelihood;

#[cfg(test)]
#[path = "production_triplet_tests.rs"]
mod tests;
