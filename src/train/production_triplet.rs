//! H070: delete whole facts before masking their fields. The pre-birth circuit decides how
//! many hidden slots to append. Only a separately designated complete reference inventory
//! supervises that decision or labels slots without a fact EMPTY. Partial records score placed
//! positives and checked negatives, marginalizing the rest of the materialized joint.
use super::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::log_softmax};
use std::collections::{BTreeMap, BTreeSet};
use crate::extract::coupled::{self,KeepCall};
use dre_relations::chain_circuit::{ChainDocument,ChainEvidence,FieldEvidence,HeadOutputs,TupleSet,CHAIN_FIELDS};
use dre_relations::field_state::{FieldAssignment,FieldReference,MaskedState};
use dre_relations::slot_born::{augment,pre_opening_missing_target,SlotTargetState,TargetSlot};
use crate::train::production_circuit_optimizer::{UpdateFlows,sum_microbatch_flows};

#[cfg(test)]
thread_local! {
    /// Test-only: the attached pass reads E_MASK at hidden fields while the soft evidence keeps
    /// its strength λ (decision 3's sign measurement).
    pub(super) static CLOSED_SOFT_INPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FULL_EXPOSURE_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXPOSURE_SHAPES: std::cell::RefCell<Option<Vec<(bool, Vec<usize>, usize)>>> = const { std::cell::RefCell::new(None) };
    static EXPOSURE_RESULT: std::cell::RefCell<Option<MaskedState>> = const { std::cell::RefCell::new(None) };
    static TERMINAL_REPLAY: std::cell::RefCell<Option<Vec<(bool, TerminalSnapshot)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
#[derive(Debug,PartialEq)]
struct TerminalSnapshot {
    row: usize,
    call: usize,
    level: f64,
    host: crate::reverse::Condition,
    revealed: Vec<[Option<usize>;CHAIN_FIELDS]>,
    next_random_word: u64,
}
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::triplet::indexed_uniform;
use dre_relations::triplet_head::{CountPriorInput,KEEP_WIDTH,KeepNetwork,KeepStep,TripletSourceCache,keep_loss,keep_loss_term,offered_field_mask};
use dre_relations::{SlotPlan,SlotTensors};

/// Indexed streams (`indexed_uniform` channels).
const TIME_PURPOSE: usize = 40;
const SOFT_MASK_PURPOSE: usize = 41;
const LIFETIME_PURPOSE: usize = 42;
const ALIAS_PURPOSE: usize = 43;
const REVEAL_PURPOSE: usize = 44;
const EXPOSURE_PURPOSE: usize = 45;
/// S2 Table 5's inverse-mask floor. Here the weight applies to hidden fields of surviving facts.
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
/// are hidden. It is supervision metadata, not an input to the count law.
struct Survivor {
    fact:usize,
    alias:usize,
    reveal:[bool;CHAIN_FIELDS],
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
        let reveal:[bool;CHAIN_FIELDS]=std::array::from_fn(|field|
            f64::from(indexed_uniform(seed,key,0,fact,field,REVEAL_PURPOSE))>=level/tau);
        Survivor{fact,alias,reveal}
    })).collect()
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

/// What one objective call computes.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum ObjectivePart {
    /// The whole training objective.
    All,
    /// The keep network's examples on own-trajectory exposure calls (`KeepExamples`, `keep_fit`):
    /// each trajectory runs to its last ordinary call and the call stops there with no objective.
    KeepExamples,
}

/// `relations`: the encoded relation definitions (`UpdateRelations::leaf` in training).
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, max_slots:usize, max_calls:usize, own_probability:f64, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, relations: &Tensor<2>,
    device: &Device, part: ObjectivePart) -> Result<JointObjective, String> {
    let objective_phase = profile::phase("objective", || device.clone());
    let (encoded, tokens) = encode_objective(model, config, examples, physical, pad, device)?;
    let mut result = rollout(model, config, examples, physical, max_slots, max_calls, own_probability, step, rng_seed, occurrence_offset, encoded, relations.clone(), tokens, part)?;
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

/// Per slot of `owners`, whether it can close: whether every distinct labelled fact still fits,
/// one to one, on the other open slots; and whether every fact fits on the open slots (so a slot
/// already closed may stay closed, H172). An edge needs agreement with every field the slot holds
/// and with its legal relations, under any legal alias (`agrees_with_fact`). Slots holding the
/// same fact cover it once, and a closed slot holds none. A slot left out of a maximum matching
/// that places every fact can close, and so can every slot whose fact such a slot can take in its
/// place, step after step.
fn slots_that_can_close(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet])->(Vec<bool>,bool) {
    let open=owners.clone().enumerate().filter_map(|(slot,owner)|{
        let held=state.owner_conditioning(owner);
        (held[0]!=Some(state.no_relation)).then_some((slot,owner,held))
    }).collect::<Vec<_>>();
    let mut can_close=vec![false;owners.len()];
    let compatible=open.iter().map(|&(_,owner,held)|{
        gold.iter().enumerate().filter_map(|(fact,gold)|agrees_with_fact(state,owner,gold,&held).then_some(fact)).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let mut slot_for_fact=vec![None;gold.len()];
    let mut unused=Vec::new();
    let mut matched=0;
    let mut seen=vec![false;gold.len()];
    for slot in 0..open.len() {
        if matched==gold.len() {unused.push(slot); continue;}
        seen.fill(false);
        if augment(slot,&compatible,&mut slot_for_fact,&mut seen) {matched+=1;} else {unused.push(slot);}
    }
    if matched!=gold.len() {return (can_close,false);}
    for &slot in &unused {can_close[open[slot].0]=true;}
    while let Some(slot)=unused.pop() {
        for &fact in &compatible[slot] {
            let other=slot_for_fact[fact].expect("every labelled fact has a slot");
            if !can_close[open[other].0] {
                can_close[open[other].0]=true;
                unused.push(other);
            }
        }
    }
    (can_close,true)
}

/// The reopen target of a read slot (H172): a mask of its held unsupplied fields `reopenable`, or
/// `None` when no reopening lets its held values agree with a labelled fact. Held values that
/// agree together with a labelled fact give the empty mask. Otherwise the smallest set of held
/// unsupplied fields whose removal leaves held values that agree with one; among sets of that
/// size the call's held-alone log probabilities would decide, but a held field is conditioned on
/// its own value in the call's pass, so they are all zero and the smaller mask decides. A slot
/// closed EMPTY is right when every labelled fact fits on the open slots (`facts_fit`); otherwise
/// all its held unsupplied fields are to be reopened.
fn reopen_target(state:&MaskedState,owner:usize,gold:&[GoldTriplet],reopenable:usize,facts_fit:bool)->Option<usize> {
    let held=state.owner_conditioning(owner);
    if held[0]==Some(state.no_relation) {return Some(if facts_fit {0} else {reopenable});}
    let mut removals=(0..1usize<<CHAIN_FIELDS).filter(|&mask|mask&!reopenable==0).collect::<Vec<_>>();
    removals.sort_by_key(|&mask|(mask.count_ones(),mask));
    removals.into_iter().find(|&mask|{
        let shown=std::array::from_fn(|field|if mask>>field&1!=0 {None} else {held[field]});
        gold.iter().any(|fact|agrees_with_fact(state,owner,fact,&shown))
    })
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

/// Field counts over the exposure calls an objective read: offered fields, those the keep network
/// kept, and of the kept ones with a known label how many agree, with the slot's held values and the
/// other fields kept in the slot on the call, together with one labelled fact (the truth about the
/// decisions taken, comparable with every fit since H165). Beside them, per field, the fields with
/// a known label and how many of those labels say right, and the slots labelled by their target
/// set with how many of them tie in size (H169).
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub(crate) struct KeepCounts {
    pub marked:usize,pub kept:usize,pub kept_labelled:usize,pub kept_right:usize,
    pub labelled:[usize;CHAIN_FIELDS],pub right:[usize;CHAIN_FIELDS],
    pub target_slots:usize,pub tied_slots:usize,
    /// H172: held unsupplied fields read, of them reopened; those with a known reopen label, of
    /// them labelled reopen, and reopened with that label.
    pub reopenable:usize,pub reopened:usize,pub reopen_labelled:usize,pub reopen_right:usize,pub reopened_right:usize,
}

impl KeepCounts {
    fn add(&mut self,other:&KeepCounts) {
        self.marked+=other.marked;
        self.kept+=other.kept;
        self.kept_labelled+=other.kept_labelled;
        self.kept_right+=other.kept_right;
        for field in 0..CHAIN_FIELDS {
            self.labelled[field]+=other.labelled[field];
            self.right[field]+=other.right[field];
        }
        self.target_slots+=other.target_slots;
        self.tied_slots+=other.tied_slots;
        self.reopenable+=other.reopenable;
        self.reopened+=other.reopened;
        self.reopen_labelled+=other.reopen_labelled;
        self.reopen_right+=other.reopen_right;
        self.reopened_right+=other.reopened_right;
    }
}

/// The sets of a slot's fields that are right together: bit `mask` of the result is set when the
/// drawn `values` of the fields in `mask` (bit `f` for field `f`), shown beside the slot's held
/// values, agree with one fact of `gold` by the rule of `agrees_with_fact` (relation domain and
/// equality, and per role one alias agreeing with the shown fields of that role). One pass over
/// each fact's aliases finds, per role, whether some alias agrees with the held values alone, and
/// of those whether one also agrees with the drawn start, the drawn end, or both. Masks are
/// meaningful over the hidden fields; once the whole set `offered` is right every subset of it is,
/// and the pass stops.
fn right_together(state:&MaskedState,owner:usize,gold:&[GoldTriplet],values:&[usize;CHAIN_FIELDS],offered:usize)->u32 {
    let held=state.owner_conditioning(owner);
    let mut right=0u32;
    for fact in gold {
        if !state.allows_relation(owner,fact.label)||held[0].is_some_and(|label|label!=fact.label) {continue;}
        // Per role, indexed by (start shown) | (end shown) << 1: some alias agrees.
        let mut roles=[[false;4];2];
        for (agree,(pairs,fields)) in roles.iter_mut().zip(fact.roles().into_iter().zip(ROLE_FIELDS)) {
            for (_,canonical) in canonical_role_aliases(state,owner,pairs) {
                if !canonical.iter().zip(fields).all(|(value,field)|held[field].is_none_or(|held|held==*value)) {continue;}
                let [start,end]=[0,1].map(|at|canonical[at]==values[fields[at]]);
                agree[0]=true;
                agree[1]|=start;
                agree[2]|=end;
                agree[3]|=start&&end;
            }
        }
        let relation=values[0]==fact.label;
        for mask in 0..1usize<<CHAIN_FIELDS {
            let role=|role:usize|roles[role][mask>>ROLE_FIELDS[role][0]&1|(mask>>ROLE_FIELDS[role][1]&1)<<1];
            if (mask&1==0||relation)&&role(0)&&role(1) {right|=1<<mask;}
        }
        if right>>offered&1==1 {break;}
    }
    right
}

/// The target set of the keep label (H169) over the offered fields, given their read log
/// probabilities `alone` and the right-together sets `right` (`right_together`): the right-together
/// subset of the offered fields with the most fields; among subsets of that size the one whose
/// drawn values have the larger sum of `alone`, then the smaller field mask. Returns the set's
/// mask and whether another right-together subset has its size. Held values that agree with no
/// fact make no set right and give the empty set.
fn keep_target(right:u32,alone:&[Option<f32>;CHAIN_FIELDS])->(usize,bool) {
    let offered=offered_field_mask(alone);
    let sets=||(0..1usize<<CHAIN_FIELDS).filter(move |&mask|mask&!offered==0&&right>>mask&1==1);
    let Some(most)=sets().map(usize::count_ones).max() else {return (0,false)};
    let sum=|mask:usize|(0..CHAIN_FIELDS).filter(|field|mask>>field&1==1).filter_map(|field|alone[field]).map(f64::from).sum::<f64>();
    // In increasing mask order, so an equal sum keeps the smaller mask.
    let mut largest=sets().filter(|mask|mask.count_ones()==most);
    let first=largest.next().expect("a set of the largest size");
    let (target,count)=largest.fold((first,1),|(target,count),mask|(if sum(mask)>sum(target) {mask} else {target},count+1));
    (target,count>1)
}

/// One slot's set labels: bit `mask` of `right` says whether the subset `mask` of `offered` is right
/// together, and bit `mask` of `checked` marks the set examples: the prefixes of the slot's offered
/// fields ranked by field logit on the call (`KeepDecision::chain`), at most five, which include
/// every prefix the decision checked. H171 test 0 found the loss over all 31 subsets per slot too
/// slow, and the entry's rule replaced it by the ranked prefixes.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct KeepSetLabels {
    pub offered:usize,
    right:u32,
    checked:u32,
}

impl KeepSetLabels {
    pub(crate) fn is_right(self,mask:usize)->bool { self.right>>mask&1!=0 }

    /// The set examples, by increasing mask, with their labels. A slot with one offered field has
    /// none: it is decided by its field logit alone.
    pub(crate) fn examples(self)->impl Iterator<Item=(usize,bool)> {
        (1..1usize<<CHAIN_FIELDS).filter(move |&mask|self.checked>>mask&1!=0).map(move |mask|(mask,self.is_right(mask)))
    }

    fn count(self)->usize { self.checked.count_ones() as usize }

    /// The fields a kept mask credits as right: all of them when the kept set is right together,
    /// none when it is not or nothing was kept.
    pub(crate) fn right_kept_fields(self,kept:usize)->usize {
        if kept!=0&&self.is_right(kept) {kept.count_ones() as usize} else {0}
    }
}

/// Fit diagnostics. Each slot has equal weight in the subset label rate.
#[derive(Default)]
pub(crate) struct KeepSetCounts {
    pub slots:usize,
    /// The offered fields of the slots with set examples: the total weight of their set losses.
    pub offered:usize,
    pub subsets:usize,
    pub right_share_sum:f64,
    pub prefixes:usize,
    pub right_prefixes:usize,
    pub prefix_loss_sum:f64,
    pub kept_by_size:[usize;CHAIN_FIELDS],
    pub right_kept_by_size:[usize;CHAIN_FIELDS],
}

impl KeepSetCounts {
    fn record(&mut self,labels:KeepSetLabels,kept:usize,prefixes:&[(usize,f32)]) {
        let subsets=labels.count();
        if subsets!=0 {
            self.slots+=1;
            self.offered+=labels.offered.count_ones() as usize;
            self.subsets+=subsets;
            self.right_share_sum+=labels.examples().filter(|&(_,right)|right).count() as f64/subsets as f64;
        }
        for &(mask,logit) in prefixes {
            let right=labels.is_right(mask);
            self.prefixes+=1;
            self.right_prefixes+=usize::from(right);
            self.prefix_loss_sum+=keep_loss_term(f64::from(logit),right);
        }
        if kept!=0 {
            let size=kept.count_ones() as usize-1;
            self.kept_by_size[size]+=1;
            self.right_kept_by_size[size]+=usize::from(labels.is_right(kept));
        }
    }

    fn add(&mut self,other:Self) {
        self.slots+=other.slots;
        self.offered+=other.offered;
        self.subsets+=other.subsets;
        self.right_share_sum+=other.right_share_sum;
        self.prefixes+=other.prefixes;
        self.right_prefixes+=other.right_prefixes;
        self.prefix_loss_sum+=other.prefix_loss_sum;
        for size in 0..CHAIN_FIELDS {
            self.kept_by_size[size]+=other.kept_by_size[size];
            self.right_kept_by_size[size]+=other.right_kept_by_size[size];
        }
    }
}

/// One call of one trajectory as the keep network read it: the slots it read (creation indices,
/// increasing), their inputs off the graph, and per field the label and whether it is known.
pub(crate) struct KeepRecord {
    pub(crate) slots:Vec<usize>,
    /// `[N, keep_input_width]`, one row per slot.
    pub(crate) inputs:Tensor<2>,
    /// Row-major `[N,5]`: 1 where the field's label says right (`KeepExamples::record`); 1 where the label is known.
    pub(crate) labels:Vec<f32>,
    pub(crate) known:Vec<f32>,
    pub(crate) sets:Vec<KeepSetLabels>,
    /// Row-major `[N,5]`: 1 where a held unsupplied field is labelled reopen (`reopen_target`); 1 where that label is known (H172).
    pub(crate) reopen_labels:Vec<f32>,
    pub(crate) reopen_known:Vec<f32>,
}

pub(crate) struct KeepLoss {
    pub fields:Tensor<1>,
    pub sets:Tensor<1>,
    /// H172: the reopen output's loss over held unsupplied fields with a known label.
    pub reopen:Tensor<1>,
}

impl KeepLoss {
    pub(crate) fn total(self)->Tensor<1> { self.fields+self.sets+self.reopen }
}

fn keep_set_loss(network:&KeepNetwork,read:&KeepStep,sets:&[KeepSetLabels])->Tensor<1> {
    let device=read.logits.device();
    let count=sets.iter().map(|sets|sets.count()).sum();
    if count==0 {return Tensor::zeros([1],&device);}
    let (mut candidates,mut labels,mut weights)=(Vec::with_capacity(count),Vec::with_capacity(count),Vec::with_capacity(count));
    for (row,&sets) in sets.iter().enumerate() {
        let subsets=sets.count();
        if subsets==0 {continue;}
        // Per slot the mean over its examples times its number of offered fields, so the set
        // output weighs as much per slot as the field output.
        let weight=sets.offered.count_ones() as f32/subsets as f32;
        for (mask,right) in sets.examples() {
            candidates.push((row,mask));
            labels.push(if right {1.0} else {0.0});
            weights.push(weight);
        }
    }
    let shape=[count,1];
    let tensor=|values:Vec<f32>|Tensor::<2>::from_data(TensorData::new(values,shape),&device);
    keep_loss(network.check_sets(read,&candidates),tensor(labels),tensor(weights))
}

/// The state rows of a replay of recorded trajectories (`KeepExamples::replay_layout`).
pub(crate) struct ReplayLayout {
    which:Vec<usize>,
    first:Vec<usize>,
    total:usize,
    /// The calls of the longest listed trajectory.
    pub(crate) rounds:usize,
}

impl ReplayLayout {
    /// Every slot's state at the network's learned initial vector.
    pub(crate) fn initial_states(&self,network:&KeepNetwork)->Tensor<2> {
        let initial=network.initial.val();
        Tensor::<2>::zeros([self.total,KEEP_WIDTH],&initial.device())+initial.reshape([1,KEEP_WIDTH])
    }
    /// The state rows of the listed trajectory at `position`.
    pub(crate) fn rows(&self,position:usize)->std::ops::Range<usize> {
        self.first[position]..self.first.get(position+1).copied().unwrap_or(self.total)
    }
    pub(crate) fn total(&self)->usize {self.total}
}

/// One recorded call of a replay (`KeepExamples::replay_call`): the listed trajectories that have
/// it as (position in the list, trajectory), the state rows of their slots, each row's group and
/// each trajectory's number of rows.
pub(crate) struct ReplayCall {
    pub(crate) present:Vec<(usize,usize)>,
    pub(crate) at:Tensor<1,Int>,
    pub(crate) groups:Vec<usize>,
    pub(crate) sizes:Vec<usize>,
}

/// The keep network's examples of one objective call (H165): the ordered calls of each
/// own-trajectory exposure trajectory of a fully labelled document, with their inputs, and per
/// field the label and whether it is known. A trajectory is one document occurrence's own rollout
/// (H168): its slots' states run through its calls from the learned initial vector, so the loss
/// replays it whole, and the trajectories of one document, of one occurrence under another pass or
/// of other documents never share a state. A partly labelled document gives no example. There a
/// right draw could be labelled and a wrong one could not, and only judgements where both labels
/// are possible keep a positive logit meaning more likely right than wrong.
#[derive(Default)]
pub(crate) struct KeepExamples {
    trajectories:Vec<Vec<KeepRecord>>,
    /// Per trajectory where it came from: the exposure row of the objective call that recorded it,
    /// until a caller names it otherwise (`name_origins`).
    origins:Vec<usize>,
    /// The trajectory of each exposure row of the objective call being recorded.
    by_row:BTreeMap<usize,usize>,
    rows:usize,
    pub counts:KeepCounts,
    pub sets:KeepSetCounts,
    /// A hash of what was recorded, call by call: per labelled slot read its exposure row, slot,
    /// drawn values, offered and kept fields and labels. Two builds that drew the same trajectories
    /// with the same decisions and labels give the same hash, whatever their keep inputs.
    hash:sha2::Sha256,
}

impl KeepExamples {
    /// Labels one exposure call. `state` is the state the call drew from, `rows[i]` the document
    /// of the call's row `i` with its real slots' owners there and the exposure row whose
    /// trajectory it extends, and `drawn[i]` its drawn values.
    ///
    /// The label is part of the keep network's extra adaptation (H165, H168; this rule H169). It
    /// is a function of the slot's held values, the drawn values, their read log probabilities and
    /// the labelled facts alone, never of the keep decisions taken on the call: for a slot whose
    /// drawn relation is not EMPTY, a field is right when it belongs to the slot's target set
    /// (`keep_target`), the right-together subset of the offered fields with the most fields.
    /// Every set of fields labelled right is right together, and held values that agree with no
    /// labelled fact make every offered field wrong. An offered relation drawn EMPTY is right when
    /// its slot can close while the other open slots still fit every labelled fact
    /// (`slots_that_can_close`), a function of the call's state and the labelled facts alone.
    fn record(&mut self,state:&MaskedState,call:KeepCall,rows:&[(&Occurrence,std::ops::Range<usize>,usize)],
        drawn:&[&[[usize;CHAIN_FIELDS]]]) {
        let mut can_close:Vec<Option<(Vec<bool>,bool)>>=vec![None;rows.len()];
        let mut taken=Vec::new();
        // Per call row with a labelled slot: the row, its slots, their keep labels and sets, and their reopen labels.
        let mut records:Vec<(usize,Vec<usize>,Vec<f32>,Vec<f32>,Vec<KeepSetLabels>,Vec<f32>,Vec<f32>)>=Vec::new();
        for (index,slot) in call.slots.iter().enumerate() {
            let (doc,owners,_)=&rows[slot.row];
            let offered=offered_field_mask(&slot.alone);
            let kept=slot.decision.kept;
            self.counts.marked+=offered.count_ones() as usize;
            self.counts.kept+=kept.count_ones() as usize;
            self.counts.reopenable+=slot.reopenable.count_ones() as usize;
            self.counts.reopened+=slot.reopened.count_ones() as usize;
            if !doc.complete {continue;}
            let values=drawn[slot.row][slot.slot];
            let closing=&*can_close[slot.row].get_or_insert_with(||slots_that_can_close(state,owners.clone(),&doc.gold));
            let (labels,right)=if offered==0 {([None;CHAIN_FIELDS],0)} else if values[0]==state.no_relation {
                let empty=closing.0[slot.owner-owners.start];
                // Every set of the offered fields takes the slot's one EMPTY label.
                let right=if empty {u32::MAX} else {0};
                (slot.alone.map(|log|log.map(|_|empty)),right)
            } else {
                let right=right_together(state,slot.owner,&doc.gold,&values,offered);
                let (target,tied)=keep_target(right,&slot.alone);
                self.counts.target_slots+=1;
                self.counts.tied_slots+=usize::from(tied);
                (std::array::from_fn(|field|slot.alone[field].map(|_|target>>field&1==1)),right)
            };
            let reopen:[Option<bool>;CHAIN_FIELDS]=match (slot.reopenable!=0).then(||reopen_target(state,slot.owner,&doc.gold,slot.reopenable,closing.1)).flatten() {
                Some(target)=>std::array::from_fn(|field|(slot.reopenable>>field&1!=0).then_some(target>>field&1!=0)),
                None=>[None;CHAIN_FIELDS],
            };
            let checked=slot.decision.chain;
            let sets=KeepSetLabels{offered,right,checked};
            self.sets.record(sets,kept,&slot.decision.prefixes);
            taken.push(index as i32);
            {
                use sha2::Digest;
                for value in [rows[slot.row].2,slot.slot].into_iter().chain(values).chain([offered,kept]) {
                    self.hash.update((value as u64).to_le_bytes());
                }
                self.hash.update(labels.map(|label|match label {None=>0u8,Some(false)=>1,Some(true)=>2}));
                self.hash.update(reopen.map(|label|match label {None=>0u8,Some(false)=>1,Some(true)=>2}));
                self.hash.update(right.to_le_bytes());
            }
            if records.last().is_none_or(|record|record.0!=slot.row) {
                records.push((slot.row,Vec::new(),Vec::new(),Vec::new(),Vec::new(),Vec::new(),Vec::new()));
            }
            let (_,slots,record_labels,known,record_sets,reopen_labels,reopen_known)=records.last_mut().expect("a record was just opened");
            slots.push(slot.slot);
            record_sets.push(sets);
            for (field,label) in reopen.into_iter().enumerate() {
                reopen_labels.push(if label==Some(true) {1.0} else {0.0});
                reopen_known.push(if label.is_some() {1.0} else {0.0});
                if let Some(label)=label {
                    self.counts.reopen_labelled+=1;
                    self.counts.reopen_right+=usize::from(label);
                    self.counts.reopened_right+=usize::from(label&&slot.reopened>>field&1!=0);
                }
            }
            for (field,label) in labels.into_iter().enumerate() {
                record_labels.push(if label==Some(true) {1.0} else {0.0});
                known.push(if label.is_some() {1.0} else {0.0});
                if let Some(label)=label {
                    self.counts.labelled[field]+=1;
                    self.counts.right[field]+=usize::from(label);
                }
            }
            self.counts.kept_labelled+=kept.count_ones() as usize;
            self.counts.kept_right+=sets.right_kept_fields(kept);
        }
        {
            use sha2::Digest;
            // One mark per call, so calls of different lengths do not run together.
            self.hash.update([0xffu8]);
        }
        if taken.is_empty() {return;}
        let kept=taken.len();
        let inputs=if kept==call.slots.len() {call.inputs} else {
            let device=call.inputs.device();
            call.inputs.select(0,Tensor::<1,Int>::from_data(TensorData::new(taken,[kept]),&device))
        };
        let mut start=0;
        for (row,slots,labels,known,sets,reopen_labels,reopen_known) in records {
            let count=slots.len();
            self.rows+=count;
            let trajectory=match self.by_row.get(&rows[row].2) {
                Some(&trajectory)=>trajectory,
                None=>{
                    self.trajectories.push(Vec::new());
                    self.origins.push(rows[row].2);
                    self.by_row.insert(rows[row].2,self.trajectories.len()-1);
                    self.trajectories.len()-1
                }
            };
            self.trajectories[trajectory].push(KeepRecord{slots,inputs:inputs.clone().narrow(0,start,count),labels,known,sets,reopen_labels,reopen_known});
            start+=count;
        }
    }

    /// The number of keep and reopen labels that are known.
    pub(crate) fn labelled(&self)->usize {self.counts.labelled.iter().sum::<usize>()+self.counts.reopen_labelled}

    /// The number of slot reads.
    pub(crate) fn rows(&self)->usize {self.rows}

    /// The number of trajectories with a labelled read.
    pub(crate) fn trajectories(&self)->usize {self.trajectories.len()}

    /// The ordered calls of one trajectory.
    pub(crate) fn calls(&self,trajectory:usize)->&[KeepRecord] {&self.trajectories[trajectory]}

    /// The slot reads of one trajectory.
    pub(crate) fn trajectory_rows(&self,trajectory:usize)->usize {
        self.trajectories[trajectory].iter().map(|call|call.slots.len()).sum()
    }

    /// Where trajectory `trajectory` came from (`origins`).
    pub(crate) fn origin(&self,trajectory:usize)->usize {self.origins[trajectory]}

    /// Renames every trajectory's origin through `name` (an exposure row to a document, say).
    pub(crate) fn name_origins(&mut self,name:impl Fn(usize)->usize) {
        for origin in &mut self.origins {*origin=name(*origin);}
    }

    /// The hash of what was recorded (see the field), in hexadecimal.
    pub(crate) fn hash(&self)->String {
        use sha2::Digest;
        self.hash.clone().finalize().iter().map(|byte|format!("{byte:02x}")).collect()
    }

    /// Input column `at` of every slot read, in trajectory and call order.
    pub(crate) fn column(&self,at:usize)->Vec<f32> {
        self.trajectories.iter().flatten().flat_map(|call|call.inputs.clone().narrow(1,at,1).into_data()
            .try_to_vec_as::<f32>().expect("keep input readback")).collect()
    }

    /// Appends `other`'s trajectories and counts; each stays a trajectory of its own.
    pub(crate) fn extend(&mut self,other:KeepExamples) {
        use sha2::Digest;
        self.hash.update(other.hash.finalize());
        self.trajectories.extend(other.trajectories);
        self.origins.extend(other.origins);
        self.rows+=other.rows;
        self.counts.add(&other.counts);
        self.sets.add(other.sets);
    }

    /// The field loss plus the subset losses of every trajectory; `None` without labels.
    pub(crate) fn loss(&self,network:&KeepNetwork)->Option<Tensor<1>> {
        self.loss_of(network,&(0..self.trajectories.len()).collect::<Vec<_>>()).map(|(loss,_)|loss.total())
    }

    /// The field and subset losses of the listed trajectories with their labelled field count.
    /// Fields are summed; a slot with two or more offered fields adds its mean over subsets times
    /// its number of offered fields (`keep_set_loss`). Each trajectory is
    /// replayed call by call, all of them together by call: a slot's state starts at the network's
    /// learned initial vector, a call's slots read the states from before it and update them, and
    /// the others' mean is taken within their trajectory, so the gradient runs through the states
    /// and the same-call summaries. The inputs and labels come from the recorded draws.
    pub(crate) fn loss_of(&self,network:&KeepNetwork,which:&[usize])->Option<(KeepLoss,usize)> {
        let labelled=which.iter().flat_map(|&at|&self.trajectories[at])
            .map(|call|call.known.iter().chain(&call.reopen_known).filter(|&&known|known>0.0).count()).sum::<usize>();
        if labelled==0 {return None;}
        let device=network.initial.val().device();
        let layout=self.replay_layout(which);
        let mut states=layout.initial_states(network);
        let mut loss=KeepLoss{fields:Tensor::zeros([1],&device),sets:Tensor::zeros([1],&device),reopen:Tensor::zeros([1],&device)};
        for call in 0..layout.rounds {
            let recorded=self.replay_call(&layout,call,&device);
            let (mut inputs,mut labels,mut known)=(Vec::new(),Vec::new(),Vec::new());
            let (mut sets,mut reopen_labels,mut reopen_known)=(Vec::new(),Vec::new(),Vec::new());
            for &(_,trajectory) in &recorded.present {
                let record=&self.trajectories[trajectory][call];
                inputs.push(record.inputs.clone());
                labels.extend_from_slice(&record.labels);
                known.extend_from_slice(&record.known);
                sets.extend_from_slice(&record.sets);
                reopen_labels.extend_from_slice(&record.reopen_labels);
                reopen_known.extend_from_slice(&record.reopen_known);
            }
            let rows=recorded.groups.len();
            let at=recorded.at;
            let previous=states.clone().select(0,at.clone());
            let read=network.step(Tensor::cat(inputs,0),previous,&recorded.groups);
            let fields=|values:Vec<f32>|Tensor::<2>::from_data(TensorData::new(values,[rows,CHAIN_FIELDS]),&device);
            loss.fields=loss.fields+keep_loss(read.logits.clone(),fields(labels),fields(known));
            loss.sets=loss.sets+keep_set_loss(network,&read,&sets);
            loss.reopen=loss.reopen+keep_loss(read.reopen.clone(),fields(reopen_labels),fields(reopen_known));
            states=read.store_states(states,at);
        }
        Some((loss,labelled))
    }

    /// The state rows of a replay of the listed trajectories (`loss_of`, keep attribution): one row
    /// per slot of each, the trajectories one after another.
    pub(crate) fn replay_layout(&self,which:&[usize])->ReplayLayout {
        let mut first=Vec::with_capacity(which.len());
        let mut total=0;
        for &at in which {
            first.push(total);
            total+=self.trajectories[at].iter().flat_map(|call|&call.slots).max().map_or(0,|slot|slot+1);
        }
        let rounds=which.iter().map(|&at|self.trajectories[at].len()).max().unwrap_or(0);
        ReplayLayout{which:which.to_vec(),first,total,rounds}
    }

    /// Recorded call `call` of a replay: the listed trajectories that have it, the state rows of
    /// their slots in order, and each row's group (its trajectory's place among them, so the
    /// others' mean stays within a trajectory).
    pub(crate) fn replay_call(&self,layout:&ReplayLayout,call:usize,device:&Device)->ReplayCall {
        let (mut present,mut at,mut groups,mut sizes)=(Vec::new(),Vec::new(),Vec::new(),Vec::new());
        for (position,&trajectory) in layout.which.iter().enumerate() {
            let Some(record)=self.trajectories[trajectory].get(call) else {continue;};
            at.extend(record.slots.iter().map(|&slot|(layout.first[position]+slot) as i32));
            groups.extend(std::iter::repeat_n(present.len(),record.slots.len()));
            sizes.push(record.slots.len());
            present.push((position,trajectory));
        }
        let rows=at.len();
        ReplayCall{present,at:Tensor::<1,Int>::from_data(TensorData::new(at,[rows]),device),groups,sizes}
    }

    /// Test fixture: the ranked prefixes are the known fields in field order (two or more), and a
    /// set is right when all its fields have a known right label.
    #[cfg(test)]
    pub(crate) fn from_trajectories(trajectories:Vec<Vec<(Vec<usize>,Tensor<2>,Vec<f32>,Vec<f32>)>>)->Self {
        let mut examples=Self::default();
        for calls in trajectories {
            let records=calls.into_iter().map(|(slots,inputs,labels,known)|{
                examples.rows+=slots.len();
                let sets=known.chunks_exact(CHAIN_FIELDS).zip(labels.chunks_exact(CHAIN_FIELDS)).map(|(known,labels)|{
                    let offered=(0..CHAIN_FIELDS).filter(|&field|known[field]>0.0).fold(0usize,|mask,field|mask|1<<field);
                    let right_fields=(0..CHAIN_FIELDS).filter(|&field|labels[field]>0.0).fold(0usize,|mask,field|mask|1<<field);
                    let right=(1..1u32<<CHAIN_FIELDS).filter(|&mask|mask as usize&!right_fields==0).fold(0,|bits,mask|bits|1<<mask);
                    let checked=if offered.count_ones()<2 {0} else {(0..CHAIN_FIELDS).filter(|&field|offered>>field&1!=0)
                        .scan(0usize,|mask,field|{*mask|=1<<field;Some(*mask)}).fold(0u32,|bits,mask|bits|1<<mask)};
                    let sets=KeepSetLabels{offered,right,checked};
                    examples.sets.record(sets,0,&[]);
                    sets
                }).collect();
                for (at,&label) in labels.iter().enumerate().filter(|&(at,_)|known[at]>0.0) {
                    examples.counts.labelled[at%CHAIN_FIELDS]+=1;
                    examples.counts.right[at%CHAIN_FIELDS]+=usize::from(label>0.5);
                }
                let unread=vec![0.0;labels.len()];
                KeepRecord{slots,inputs,labels,known,sets,reopen_labels:unread.clone(),reopen_known:unread}
            }).collect();
            examples.origins.push(examples.trajectories.len());
            examples.trajectories.push(records);
        }
        examples
    }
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
}

impl ContentTarget {
    fn variables(&self) -> usize {
        // With no slots, checked absence is a certain event and contributes zero NLL.
        self.positive_fields+self.empties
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
#[cfg(test)]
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
/// complete record; on a partly labelled one it stays unknown and is marginalised over its legal
/// values (it may be an unlabelled true fact or EMPTY). Since H173 every labelled fact of a partly
/// labelled row has a slot (`scoring_slots`), so no slot is told it may not repeat one.
// Simplification T06 (design choice): partial records supervise placed known facts and the document's checked negatives only; unmatched slots are marginalised (count supervision is trusted-only).
fn content_target(condition:&ChainEvidence,placed:&[Option<(usize,usize)>],gold:&[GoldTriplet],
    absent:Vec<TupleSet>,complete:bool,no_relation:usize,none:usize)->Result<ContentTarget,String>{
    let mut joint=condition.clone();
    let (mut positive_fields,mut empties)=(0,0);
    joint.absent=absent;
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
        }
    }
    Ok(ContentTarget{joint,positive_fields,empties})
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

/// H173: the real slots of a row's scoring frame after the call's births (`after`). A partly
/// labelled row gets at least one slot per labelled fact, so `placed_facts` places every fact; the
/// deficit is appended as all-hidden slots. A partly labelled row with more labelled facts than
/// `max_slots` gets `max_slots` slots and is placed as far as they reach, by the keyed order; the
/// second value is its number of facts beyond them. A fully labelled row keeps `after`.
fn scoring_slots(complete:bool,facts:usize,after:usize,max_slots:usize)->(usize,usize) {
    if complete {(after,0)} else {(after.max(facts.min(max_slots)),facts.saturating_sub(max_slots))}
}

/// The branch of one opening decision: `open_scale` opens n̂ + 1 (expected missing above n̂ + 1),
/// `open_tail` opens the cut, `continue` opens nothing.
fn opening_branch(decision:&dre_relations::slot_born::OpeningDecision,n_hat:usize)->&'static str {
    match decision.openings {
        0=>"continue",
        _ if decision.expected_missing>n_hat as f64+1.0=>"open_scale",
        _=>"open_tail",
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
        "next_level":plan.next_level,"last":plan.last,"fact_target_slots":fact_target_slots,"gold_facts":gold_facts,
        "cf_n_hat":fact_target_slots,"cf_mu":counterfactual.expected_missing,"cf_tail_cut":counterfactual.tail_cut,
        "cf_branch":opening_branch(counterfactual,fact_target_slots),"cf_newborns":counterfactual_plan.newborn_count,
        "cf_next_level":counterfactual_plan.next_level,"cf_last":counterfactual_plan.last})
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
    encoded:dre_encoder::EncoderOutput,relations:Tensor<2>,tokens:usize,part:ObjectivePart)->Result<JointObjective,String>{
    use DenoisingMetric as M;
    use rand::{SeedableRng,rngs::StdRng};
    use dre_relations::slot_born::SlotBirthPlan;
    use crate::extract::{ExtractionExit,OpeningRow,PrepassRow,RowCall,pre_openings,
        pre_openings_with_laws,trajectory_exit};
    let device=&encoded.h_final.device();
    let denoising_phase=profile::phase("denoising_pass",||device.clone());
    let mut result=JointObjective::zero(device,tokens);
    let mut metric=[0.0f32;JOINT_METRIC_WIDTH];
    let mut role_diagnostics=[0.0f32;3];
    let mut flow_leaves=Vec::new();
    let mut loss=Tensor::zeros([1],device);
    let mut keep_examples=KeepExamples::default();
    // Simplification T07 (paper rule): each row contributes one document-level joint event; no division by target-field count, so rows with more scored variables can carry larger NLLs.
    let normalizer=examples.len().max(1) as f64;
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
            CountPriorInput::new(row,0,&example.record.source,&example.record.language,example.record.text.len(),max_slots)
        }).collect::<Vec<_>>();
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
        // Own rows whose previous detached call added nothing: their next call is the last.
        let mut last_next=vec![false;rows];
        drop(setup_profile);
        let exposure_profile=dre_core::profile::component("exposure_total",||device.clone());
        // Own rows' trajectory states (empty for rows that do not run exposure).
        // Simplification T08 (design choice): own-trajectory exposure uses one sampled trajectory per occurrence, not an expectation over multiple paths.
        let mut trajectories=(0..rows).map(|_|crate::reverse::TrajectoryState::new(BTreeMap::new()))
            .collect::<Result<Vec<_>,_>>()?;
        let mut rngs=docs.iter().map(|doc|StdRng::seed_from_u64(doc.key)).collect::<Vec<_>>();
        if !own_rows.is_empty() && max_calls > 1 {
            let mut exposed = docs.iter().map(|doc| doc.own).collect::<Vec<_>>();
            let plain = source.without_autodiff();
            // Visit real detached trajectories from the empty state, each until its adaptive
            // clock crosses its occurrence's sampled level. Never force births to fit gold.
            let detached=model.denoiser.valid();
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
                    // The keep fit follows a trajectory past its occurrence's sampled level.
                    exposed[row] &= calls[row] + 1 < max_calls
                        && (part==ObjectivePart::KeepExamples || levels[row] > docs[row].sampled_level);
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
                let (pre, _) = detached.step_with_count_inputs(&current.plan, &current.slots, &plain_cache,
                    &current.context, &plain_relations, &current.domains, &state, &current.reference, &selected_priors)?;
                #[cfg(test)]
                EXPOSURE_SHAPES.with(|shapes| { if let Some(shapes) = &mut *shapes.borrow_mut() {
                    shapes.push((true, scope.originals.clone(), current.plan.slots_per_row()));
                } });
                metric[M::DetachedPasses as usize]+=active.len() as f32;
                let opening_rows=active.iter().map(|&row|OpeningRow{row:local(row),level:levels[row],key:docs[row].key,call:calls[row],
                    after_nothing_added:last_next[row],has_hidden:trajectories[row].has_hidden(),at_call_cap:false}).collect::<Vec<_>>();
                let openings={let _component=dre_core::profile::component("exposure_pre_openings",||device.clone());
                    pre_openings(&pre,&opening_rows,rng_seed)?};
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
                    let counter=pre_openings_with_laws(&pre,&opening_rows,rng_seed,&counter_laws)?;
                    for ((&row,opening),counterfactual) in active.iter().zip(&openings).zip(&counter){
                        let law=laws.get(local(row)).ok_or("trace addresses no count law")?;
                        let change=*changes.get(local(row)).ok_or("trace addresses no content change")?;
                        eprintln!("{}",opening_trace_record(step,row,docs[row].key,calls[row],counts[row],law,&opening.decision,change,&opening.plan,
                            levels[row],fact_targets[local(row)],docs[row].gold.len(),&counterfactual.decision,&counterfactual.plan));
                    }
                }
                let mut births:Vec<Option<SlotBirthPlan>>=vec![None;rows];
                for (&row,opening) in active.iter().zip(&openings){
                    let plan=opening.plan;
                    #[cfg(test)]
                    if plan.last && counts[row]>0 {
                        TERMINAL_REPLAY.with(|trace| if let Some(trace)=trace.borrow_mut().as_mut() {
                            use rand::Rng;
                            let first=local(row)*current.plan.slots_per_row();
                            trace.push((false,TerminalSnapshot {
                                row,call:calls[row],level:levels[row],host:trajectories[row].condition(),
                                revealed:state.revealed_indices()[first..first+counts[row]].to_vec(),
                                next_random_word:rngs[row].clone().random(),
                            }));
                        });
                    }
                    if plan.last {exposed[row]=false;continue;}
                    births[row]=Some(plan);
                }
                let advancing=active.iter().copied().filter(|&row|births[row].is_some()).collect::<Vec<_>>();
                if advancing.is_empty() {break;}
                let chain=pre.call.documents();
                let mut pre_rows=trajectories.iter_mut().enumerate().filter_map(|(row,host)|{
                    let births=births[row].as_ref()?;
                    Some(chain.iter().position(|document|document.row==local(row))
                        .ok_or("an exposure row has no pre-opening document")
                        .map(|document|PrepassRow{document,host,births,revision_key:coupled::revision_seed(docs[row].key,calls[row])}))
                }).collect::<Result<Vec<_>,_>>()?;
                let soft_rows=advancing.iter().copied().filter(|&row|counts[row]>0)
                    .map(local).collect::<Vec<_>>();
                let opening=coupled::open(&pre,&mut state,&current.reference,&mut pre_rows,
                    None,&soft_rows)?;
                drop(pre_rows);
                let mut revisions=vec![crate::reverse::CallReport::default();rows];
                for (document,report) in chain.iter().zip(opening.reports) {
                    let row=scope.originals[document.row];
                    revisions[row]=report;
                }
                // A stopped row keeps the preterminal state and the previous count context.
                let laws=pre.missing_count_laws.as_ref().ok_or("exposure pass lacks count law")?;
                for &row in &advancing {priors[row].context.carry(laws[local(row)].measures);}
                drop(pre);
                if compact && compact_exposure(&scope,&advancing,&counts,&pointer_documents) {
                    park(&scope, &state, &advancing, &counts, &mut finished)?;
                    (scope, current, state) = transfer(advancing.clone(), &scope, &state, &counts)?;
                    plain_cache = exposure_cache(&full_cache,&scope);
                }
                let grew = advancing.iter().any(|&row| births[row].as_ref().is_some_and(|birth| birth.newborn_count != 0));
                for &row in &advancing {
                    let birth = births[row].as_ref().expect("advancing row has births");
                    trajectories[row].append_births(birth)?;
                    counts[row] += birth.newborn_count;
                }
                if grew {
                    let _component=dre_core::profile::component("exposure_frame",||device.clone());
                    current = scope.slots(&counts, labels, no_relation)?;
                    state = state.expanded(&current.plan, &current.domains, &current.reference)?;
                }
                let post=detached.step(&current.plan,&current.slots,&plain_cache,
                    &current.context,&plain_relations,&current.domains,&state,&current.reference)?;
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
                // The state the call draws from, for the keep network's labels.
                let drawn_from=advancing.iter().any(|&row|docs[row].complete).then(||state.clone());
                let draws=coupled::refine(&post,&mut state,&current.reference,&mut row_calls,
                    &detached.keep_network,&plain_relations,&BTreeSet::new())?;
                if let Some(call)=draws.keep {
                    let queries=current.plan.slots_per_row();
                    let call_rows=advancing.iter().map(|&row|{
                        let first=scope.originals.binary_search(&row).expect("advancing row in exposure scope")*queries;
                        (&docs[row],first..first+counts[row],row)
                    }).collect::<Vec<_>>();
                    let drawn=draws.outcomes.iter().map(|outcome|outcome.1.as_slice()).collect::<Vec<_>>();
                    keep_examples.record(drawn_from.as_ref().unwrap_or(&state),call,&call_rows,&drawn);
                }
                if let (Some((started,operations)),Some((program,aliases)))=(call_start,shape) {
                    device.sync().expect("exposure call synchronization");
                    eprintln!("{}",serde_json::json!({"kind":"exposure_call","call":calls[advancing[0]],"rows":scope.originals.len(),"rows_advancing":advancing.len(),
                        "widest_slots":current.plan.slots_per_row(),"total_slots":scope.originals.iter().map(|&row|counts[row]).sum::<usize>(),"program_slots":program,
                        "alias_entries":aliases,"operations":dre_core::profile::fusion_counts().since(operations).operations,
                        "seconds":started.elapsed().as_secs_f64()}));
                }
                for (&row,outcome) in advancing.iter().zip(&draws.outcomes){
                    let birth=births[row].as_ref().expect("an advancing row has births");
                    levels[row]=birth.next_level;
                    last_next[row]=outcome.0.added_nothing(birth);
                    calls[row]+=1;
                    metric[M::DetachedPasses as usize]+=1.0;
                }
            }
            finished.push((scope.originals, state));
        }
        if part==ObjectivePart::KeepExamples {
            // A keep fit reads the exposure calls alone: no attached pass follows.
            result.keep_examples=keep_examples;
            result.denoising_metrics=metric;
            return Ok(result);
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
        // Trusted count NLL also trains the source and slot features through both poolers.
        let plain_pre=device.is_autodiff() && docs.iter().all(|doc|!doc.complete);
        let plain_denoiser=plain_pre.then(||model.denoiser.valid());
        let mut state=if plain_pre {state.detached_for(false)} else {state};
        let (pre,_)=if let Some(denoiser)=&plain_denoiser {
            denoiser.step_with_count_inputs(&slots.plan,&slots.slots.without_autodiff(),&cache.without_autodiff(),
                &slots.context.without_autodiff(),&relations.clone().inner(),&slots.domains.without_autodiff(),
                &state,state.reference(),&priors)?
        }else{
            model.denoiser.step_with_count_inputs(&slots.plan,&slots.slots,&cache,&slots.context,&relations,
                &slots.domains,&state,&slots.reference,&priors)?
        };
        #[cfg(test)]
        if EXPOSURE_SHAPES.with(|shapes| shapes.borrow().is_some()) {
            EXPOSURE_RESULT.with(|capture| *capture.borrow_mut() = Some(state.clone()));
        }
        // Own rows follow the stop their exposure reached (a stopped row kept the preterminal
        // state); a forward row has no previous call and stops only with no field left hidden.
        let birth_plans=pre_openings(&pre,&(0..rows).map(|row|OpeningRow{row,level:levels[row],key:docs[row].key,call:calls[row],
            after_nothing_added:last_next[row],
            has_hidden:if docs[row].own {trajectories[row].has_hidden()} else {docs[row].survivors.iter().any(|survivor|survivor.reveal.contains(&false))},
            at_call_cap:calls[row]+1==max_calls}).collect::<Vec<_>>(),rng_seed)?
            .into_iter().map(|opening|opening.plan).collect::<Vec<_>>();
        let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
        let mut duplicate_slots=Vec::with_capacity(rows);
        let mut covered=Vec::with_capacity(rows);
        let mut count_terms=Vec::with_capacity(rows);
        let mut missing=Vec::with_capacity(rows);
        let mut beyond_capacity=Vec::with_capacity(rows);
        let mut absent={
            let _profile=dre_core::profile::component("attached_absent_sets",||device.clone());
            docs.iter().enumerate().map(|(row,doc)|absent_sets(&examples[batch[row].index],config,&source,&documents[row],&doc.gold))
                .collect::<Result<Vec<_>,_>>()?
        };
        for (row,doc) in docs.iter().enumerate(){
            let owners=row*pre_queries..row*pre_queries+before[row];
            let [count,revealed_covered,duplicates]=if doc.own{own_coverage(&state,owners.clone(),&doc.gold)}else{[doc.survivors.len(),0,0]};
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
            if dre_core::profile::component_profile_enabled()&&target.is_some() {
                eprintln!("{}",serde_json::json!({"kind":"count_target","step":step,"row":row,"own":doc.own,"gold":doc.gold.len(),
                    "slots":before[row],"n_hat":law.n_hat,"target":target,"target_fully_revealed":doc.own.then(||doc.gold.len()-revealed_covered),
                    "q0":f64::from(host(law.log_probabilities.clone().inner())[0]).exp()}));
            }
            covered.push(count);count_terms.push(term);missing.push(target);beyond_capacity.push(beyond);
        }
        drop(pre_profile);
        let mask_profile=dre_core::profile::component("attached_soft_mask_frame",||device.clone());
        #[cfg(test)]
        let attached_terminal=TERMINAL_REPLAY.with(|trace| if trace.borrow().is_none() {Vec::new()} else {
            use rand::Rng;
            (0..rows).filter(|&row|docs[row].own&&birth_plans[row].last&&!birth_plans[row].cap_terminal&&before[row]>0)
                .map(|row| {
                    let first=row*pre_queries;
                    TerminalSnapshot {
                        row,call:calls[row],level:levels[row],host:trajectories[row].condition(),
                        revealed:state.revealed_indices()[first..first+before[row]].to_vec(),
                        next_random_word:rngs[row].clone().random(),
                    }
                }).collect()
        });
        let chain=pre.call.documents();
        let soft_rows=(0..rows).filter(|&row|docs[row].soft&&before[row]>0).collect::<Vec<_>>();
        let reference=state.reference().clone();
        let ordinary_mask=if soft_rows.is_empty() {None} else {
            let marginals=pre.own_canonical_marginals(&state,&reference)?;
            Some(pre.soft_mask(&marginals,&reference))
        };
        if let Some(mask)=state.soft_mask() {
            let mask=mask.kept(&(0..rows*pre_queries).map(|owner|soft_rows.contains(&(owner/pre_queries))).collect::<Vec<_>>());
            state=state.with_soft_mask(mask);
        }
        let mut pre_rows=trajectories.iter_mut().enumerate().filter(|(row,_)|docs[*row].own)
            .map(|(row,host)| {
                let document=chain.iter().position(|doc|doc.row==row).ok_or("an attached row has no chain document")?;
                Ok(PrepassRow{document,host,births:&birth_plans[row],revision_key:coupled::revision_seed(docs[row].key,calls[row])})
            }).collect::<Result<Vec<_>,String>>()?;
        let opening=coupled::open(&pre,&mut state,&reference,&mut pre_rows,ordinary_mask.as_ref(),&soft_rows)?;
        #[cfg(test)]
        if CLOSED_SOFT_INPUT.with(std::cell::Cell::get) && let Some(mask)=state.soft_mask() {
            state.set_soft_mask(mask.clone().with_input_closed());
        }
        drop(pre_rows);
        let mut after=before.clone();
        let mut openings=vec![0;rows];
        for row in 0..rows{
            let births=&birth_plans[row];
            let at_capacity=before[row]==max_slots&&{
                let prior=laws[row].prior_parameters.clone().into_data().try_to_vec_as::<f64>().map_err(|error|error.to_string())?;
                dre_relations::slot_born::CountPrior{mean:prior[0],dispersion:prior[1]}.missing_mass_beyond(laws[row].filled,levels[row],0)?>0.0
            };
            match trajectory_exit(births,at_capacity) {
                Some(ExtractionExit::Capacity)=>metric[M::CapacityExits as usize]+=1.0,
                Some(ExtractionExit::NaturalStop)=>metric[M::NaturalStops as usize]+=1.0,
                Some(ExtractionExit::CallCap)=>metric[M::CallCapExits as usize]+=1.0,
                _=>{}
            }
            openings[row]=births.newborn_count;
            after[row]=before[row]+births.newborn_count;
            if docs[row].own {trajectories[row].append_births(births)?;}
        }
        drop(pre);
        drop(plain_denoiser);
        if plain_pre {state=state.detached_for(true);}
        // H173: the attached scoring frame; the pre-opening state and the count law saw `after`.
        let (scoring,beyond):(Vec<usize>,Vec<usize>)=docs.iter().zip(&after)
            .map(|(doc,&slots)|scoring_slots(doc.complete,doc.gold.len(),slots,max_slots)).unzip();
        for row in (0..rows).filter(|&row|beyond[row]>0) {
            eprintln!("{}",serde_json::json!({"kind":"partial_row_over_capacity","step":step,"document":examples[batch[row].index].record.id,
                "labelled_facts":docs[row].gold.len(),"max_slots":max_slots,"facts_beyond_capacity":beyond[row]}));
        }
        for row in 0..rows {
            if docs[row].complete {continue;}
            metric[M::PartialLabelledFacts as usize]+=docs[row].gold.len() as f32;
            metric[M::PartialAppendedSlots as usize]+=(scoring[row]-after[row]) as f32;
            metric[M::PartialRowsOverCapacity as usize]+=f32::from(u8::from(beyond[row]>0));
            metric[M::PartialFactsBeyondCapacity as usize]+=beyond[row] as f32;
        }
        let after=scoring;
        if after!=before {
            slots=TrainingSlots::new(&layout.host,&source,&allowed,&after,labels,no_relation)?;state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
        }
        drop(mask_profile);
        let absent_count=absent.iter().map(Vec::len).collect::<Vec<_>>();
        let queries=slots.plan.slots_per_row();
        let placements=docs.iter().enumerate().map(|(row,doc)|
            placed_facts(&state,row*queries..row*queries+after[row],&doc.gold,&doc.order,
                (!doc.own).then_some(doc.survivors.as_slice()),rng_seed,doc.key))
            .collect::<Vec<_>>();
        role_diagnostics[2]=docs.iter().zip(&after).zip(&absent_count)
            .filter(|&((doc,&slots),&sets)|doc.gold.is_empty()&&slots==0&&sets>0).count() as f32;
        let (mut matched,mut positive_fields,mut empty_labels,mut variables)=(vec![0;rows],vec![0;rows],vec![0;rows],vec![0;rows]);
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
                let placed=&placements[row];
                matched[row]=placed.iter().flatten().count();
                if !doc.complete {metric[M::PartialPlacedFacts as usize]+=matched[row] as f32;}
                let target=content_target(&conditions[row],placed,&doc.gold,std::mem::take(&mut absent[row]),doc.complete,no_relation,source.none)
                    .map_err(|error|format!("{error} in {}",examples[batch[row].index].record.id))?;
                positive_fields[row]=target.positive_fields;empty_labels[row]=target.empties;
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
        if after.iter().any(|&count|count>0) {
            let attached={let _component=dre_core::profile::component("attached_content_pass",||device.clone());
                model.denoiser.step(&slots.plan,&slots.slots,&cache,&slots.context,&relations,&slots.domains,
                &state,&slots.reference)?};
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
            // Complete each attached terminal draw exactly once. An attached nonterminal
            // frame is the final training input for this update, so no next state is needed.
            let mut attached_calls=trajectories.iter_mut().zip(&mut rngs).enumerate()
                .filter(|(row,_)|docs[*row].own&&after[*row]>0&&birth_plans[*row].last)
                .map(|(row,(host,rng))|RowCall{document:row,trajectory:0,host,births:&birth_plans[row],rng,
                    revisions:opening.reports[row].clone()})
                .collect::<Vec<_>>();
            if !attached_calls.is_empty() {
                let mut next=state.clone();
                coupled::refine(&attached,&mut next,&slots.reference,&mut attached_calls,
                    &model.denoiser.keep_network,&relations,&BTreeSet::new())?;
                #[cfg(test)]
                TERMINAL_REPLAY.with(|trace| if let Some(trace)=trace.borrow_mut().as_mut() {
                    trace.extend(attached_terminal.into_iter().map(|snapshot|(true,snapshot)));
                });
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
        let count=Tensor::cat(count_terms,0);
        let nll=content+count.clone();
        // Simplification T09 (paper rule / task adaptation): survival exposure weighting applies only
        // to forward-hidden survivor fields B. Chain rule preserves the full original event T:
        // NLL(T|C)+(w−1)NLL(B|C)=w NLL(B|C)+NLL(T|B,C). Own rows and count keep unit weight.
        let weighted_nll=nll.clone()+forward_extra.clone();
        // Simplification T10 (design choice): the entity linker is an auxiliary loss, separate from the diffusion joint and not multiplied by inverse-level weight.
        let linker=linker_losses_batched(model,&source,examples,&documents)?;
        let mut readback=vec![nll.inner(),byte.inner(),count.inner(),linker.clone().inner(),
            weighted_nll.clone().inner(),forward_nll.inner(),forward_extra.inner(),
            role_argument.clone().inner(),soft_parameter_metrics(model)];
        let has_gates=gate_squares.is_some();
        readback.extend(gate_squares);
        let has_soft_metrics=soft_metrics.is_some();
        if let Some((strength,entropy))=soft_metrics {readback.extend([strength,entropy]);}
        let values=host(Tensor::cat(readback,0));
        let scalar_start=8*rows;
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
        drop(loss_profile);
        for row in 0..rows {
            let doc=&docs[row];
            let values=[values[row],values[rows+row],values[2*rows+row],values[3*rows+row],
                values[4*rows+row],values[5*rows+row],values[6*rows+row],values[7*rows+row]];
            if values.iter().any(|v|!v.is_finite()){return Err(format!("non-finite slot-born objective in {}: {values:?}",examples[batch[row].index].record.id));}
            role_diagnostics[0]+=values[7];
            let weighted=values[4];
            let level=levels[row];
            let soft=doc.soft&&before[row]>0;
            let variables=variables[row]+usize::from(missing[row].is_some());
            let duplicates=duplicate_slots[row];
            for (field,value) in [(M::Objective,weighted/normalizer as f32),(M::LinkerLoss,values[3]/normalizer as f32),
                (M::TargetVariables,variables as f32),(M::TargetNll,values[0]),(M::WeightedNll,weighted),(M::ByteNll,values[1]),
                (M::ForwardHiddenFields,forward_fields[row] as f32),(M::ForwardHiddenNll,values[5]),
                (M::ForwardHiddenExtraNll,values[6]),(M::UnitRemainderNll,values[0]-values[5]),
                (M::CountNll,values[2]),(M::CountTargets,u8::from(missing[row].is_some()) as f32),(M::MissingTargets,missing[row].unwrap_or(0) as f32),
                (M::CountOverflows,u8::from(beyond_capacity[row]) as f32),
                (M::Documents,1.0),(M::ExhaustiveDocuments,u8::from(doc.complete) as f32),(M::LabelledFacts,doc.gold.len() as f32),
                (M::AssignedFacts,matched[row] as f32),(M::PreBirthSlots,before[row] as f32),(M::Openings,openings[row] as f32),
                (M::OwnDocuments,u8::from(doc.own) as f32),(M::DuplicateSlots,duplicates as f32),(M::SpareSlots,(after[row]-matched[row]) as f32),
                (M::EmptyTargets,empty_labels[row] as f32),(M::AbsentSets,absent_count[row] as f32),(M::NoiseTime,level as f32),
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
    // Both keep losses use detached inputs and reach only the keep network.
    let keep=keep_examples.counts;
    let labelled=keep_examples.labelled();
    for (field,count) in [(M::KeepMarkedFields,keep.marked),(M::KeepKeptFields,keep.kept),(M::KeepKeptLabelledFields,keep.kept_labelled),
        (M::KeepKeptRightFields,keep.kept_right),(M::KeepLabelledFields,labelled)] {
        metric[field as usize]=count as f32;
    }
    if let Some(keep)=keep_examples.loss(&model.denoiser.keep_network) {
        metric[M::KeepLoss as usize]=host(keep.clone().inner())[0];
        loss=loss+keep/labelled as f64;
    }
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
