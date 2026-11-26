//! H070: delete whole facts before masking their fields. The pre-birth circuit decides how
//! many hidden slots to append. Only a separately designated complete reference inventory
//! supervises that decision or labels unmatched slots EMPTY. Partial records score matched
//! positives and checked negatives, marginalizing the rest of the materialized joint.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::chain_circuit::{ChainEvidence,FieldEvidence,TupleSet,CHAIN_FIELDS};
use dre_relations::field_state::{FieldAssignment,FieldReference,MaskedState};
use dre_relations::slot_born::{pre_opening_missing_target,SlotTargetState,TargetSlot};
use dre_relations::count_features::StateMeasures;
use dre_relations::triplet::match_triplet_costs;
use crate::train::production_circuit_optimizer::UpdateFlows;

#[cfg(test)]
thread_local! {
    /// Test-only: the attached pass reads E_MASK at hidden fields while the soft evidence keeps
    /// its strength λ (decision 3's sign measurement).
    pub(super) static CLOSED_SOFT_INPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::triplet::indexed_uniform;
use dre_relations::triplet_head::CountPriorInput;
use dre_relations::{SlotPlan,SlotTensors};

/// Indexed streams (`indexed_uniform` channels).
const TIME_PURPOSE: usize = 40;
const SOFT_MASK_PURPOSE: usize = 41;
const LIFETIME_PURPOSE: usize = 42;
const ALIAS_PURPOSE: usize = 43;
const REVEAL_PURPOSE: usize = 44;
const EXPOSURE_PURPOSE: usize = 45;
/// S2 Table 5 inverse-mask weighting.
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
    fn assignment(value:&RawAlternative)->FieldAssignment {
        FieldAssignment { relation:value.tokens[0], endpoints:std::array::from_fn(|i|
            PointerEndpoint{token:value.tokens[i+1],byte_offset:value.bytes[i]}) }
    }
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
        for alias in &fact.alternatives {
            let [ss,se,os,oe]=GoldTriplet::assignment(alias).endpoints;
            if let Some(values)=objects.get_mut(&(fact.label,[ss,se])) {
                values.remove(&[os,oe]);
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
    lifetime:f64,
    fact:usize,
    alias:usize,
    reveal:[bool;CHAIN_FIELDS],
}

fn forward_slots(gold:&[GoldTriplet],level:f64,seed:u64,key:u64)->Vec<Survivor>{
    let mut kept=Vec::new();
    for (fact,entry) in gold.iter().enumerate() {
        let tau=f64::from(indexed_uniform(seed,key,0,fact,0,LIFETIME_PURPOSE));
        if tau<level { continue; }
        let alias=(f64::from(indexed_uniform(seed,key,0,fact,0,ALIAS_PURPOSE))*entry.alternatives.len() as f64) as usize;
        let reveal=std::array::from_fn(|field|
            f64::from(indexed_uniform(seed,key,0,fact,field,REVEAL_PURPOSE))>=level/tau);
        kept.push(Survivor{lifetime:tau,fact,alias,reveal});
    }
    // Descending lifetime = creation order when reversing from t=1.
    kept.sort_unstable_by(|a,b|b.lifetime.total_cmp(&a.lifetime).then(a.fact.cmp(&b.fact)));
    kept
}

struct TrainingSlots { plan: SlotPlan, slots: SlotTensors, context: SourcePointerContext, domains: RelationDomains, reference: FieldReference }

/// `read_counts`: return every pre-opening state's count-law inputs and target (`CountState`, H091)
/// and stop at the decision pass, with no objective. `exposed`: the update's exposures
/// (`update_exposures` over all its microbatches); without it this microbatch's own rows are
/// exposed alone.
#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, max_slots:usize, max_calls:usize, own_probability:f64, step: usize, rng_seed: u64,
    occurrence_offset: usize, pad: u32, relation_inventory: &crate::model::PreparedRelationInventory,
    device: &Device, read_counts: bool, exposed: Option<&Exposures>) -> Result<JointObjective, String> {
    let alone=match exposed {Some(_)=>None,None=>Some(update_exposures(model,config,examples,std::slice::from_ref(physical),max_slots,max_calls,
        own_probability,step,rng_seed,occurrence_offset,pad,relation_inventory,device,read_counts)?)};
    let exposed=exposed.or(alone.as_ref()).expect("exposures are given or computed");
    let objective_phase = profile::phase("objective", || device.clone());
    for &index in physical.placement.iter().flatten() {
        crate::schema_domain::example_domain(config, &examples[index])?;
    }
    let (ids, layout, tokens) = physical_input_data(examples, physical, pad, true, device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [physical.placement.len(), physical.tokens]), device);
    let encoded = { let _phase = profile::phase("encoder", || device.clone()); model.encode(&input, &layout) };
    let relations = { let _phase = profile::phase("relation_encoder", || device.clone());
        model.encode_prepared_relations(relation_inventory) };
    let mut result = rollout(model, config, examples, physical, max_slots, max_calls, own_probability, step, rng_seed, occurrence_offset, encoded, relations, tokens, read_counts, exposed)?;
    if let Some(timer) = objective_phase { result.timing = timer.finish(); }
    Ok(result)
}

/// One-to-one content placement after opening. Retain the actual forward survivors; on
/// the remaining slots use the Hungarian assignment of detached marginal-product costs.
/// The surrogate ranks assignments only; training scores ONE exact joint event afterwards.
/// `evidence`: one per chain document of the call; `document`: the one placed.
fn matched_aliases(step:&dre_relations::triplet_head::TripletStep, evidence:&[ChainEvidence], document:usize,
    gold:&[GoldTriplet], survivors:&[Survivor])->Result<Vec<Option<(usize,usize)>>,String>{
    let condition=evidence.get(document).ok_or("placement addresses no chain document")?;
    let slots=condition.fields.len();
    let mut placed=vec![None;slots];
    let mut covered=vec![false;gold.len()];
    for (slot,survivor) in survivors.iter().enumerate() {
        placed[slot]=Some((survivor.fact,survivor.alias));
        covered[survivor.fact]=true;
    }
    let available=slots-survivors.len();
    let remaining=(0..gold.len()).filter(|&fact|!covered[fact]).collect::<Vec<_>>();
    if available==0 || remaining.is_empty(){return Ok(placed);}
    let marginals=step.call.marginals(evidence);
    let read=|tensor:Tensor<3>|(tensor.dims()[2],host(tensor.inner()));
    let fields=[marginals.relation].into_iter().chain(marginals.endpoints).map(read).collect::<Vec<_>>();
    let chain=&step.call.documents()[document];let queries=step.hidden.dims()[1];
    let owner=|slot:usize|chain.row*queries+chain.slots[slot];
    let mut best=Vec::with_capacity(remaining.len());
    let mut costs=Vec::with_capacity(remaining.len());
    // One impossible edge costs more than an entire feasible matching, including
    // f64 underflow-floor costs. Omit those edges from the returned assignment.
    let impossible=(1+available.min(remaining.len())) as f64*CHAIN_FIELDS as f64*(-f64::MIN_POSITIVE.ln());
    for &fact in &remaining {
        let mut aliases=Vec::with_capacity(available);
        let mut row=Vec::with_capacity(available);
        for slot in survivors.len()..slots {
            let candidate=gold[fact].alternatives.iter().enumerate().filter(|(_,alias)|{
                let ends=GoldTriplet::assignment(alias).endpoints;
                condition.fields[slot].iter().zip(alias.tokens).enumerate().all(|(field,(e,v))|match e{
                    FieldEvidence::Hidden=>true,FieldEvidence::Values(legal)=>legal.contains(&v),
                    FieldEvidence::EndpointValues(legal)=>field>0 && legal.contains(&ends[field-1]),
                }) && condition.supplied_endpoint_mentions.as_ref().is_none_or(|m|
                    m.contains(&[ends[0],ends[1]]) && m.contains(&[ends[2],ends[3]]))
            }).map(|(i,value)|{
                let cost=fields.iter().zip(value.tokens).map(|((width,p),v)|
                    -f64::from(p[owner(slot)*width+v]).max(f64::MIN_POSITIVE).ln()).sum::<f64>();
                (i,cost)
            }).min_by(|a,b|a.1.total_cmp(&b.1));
            aliases.push(candidate.map(|(alias,_)|alias));row.push(candidate.map_or(impossible,|(_,cost)|cost));
        }
        best.push(aliases);costs.push(row);
    }
    for (slot,row) in match_triplet_costs(&costs,available)?.matches {
        placed[survivors.len()+slot]=best[row][slot].map(|alias|(remaining[row],alias));
    }
    Ok(placed)
}

/// The own-state count target's coverage, the forward branch's definition (H089): a slot covers a
/// gold identity when its revealed fields are consistent with one of the identity's aliases (a
/// hidden field is consistent with any value), as a forward survivor covers its fact whatever its
/// hidden fields; one slot covers at most one identity (maximum matching in
/// `pre_opening_missing_target`). A revealed EMPTY slot covers nothing, and an alias the slot
/// cannot hold is not consistent with it. `owners`: one row's real slots.
fn consistent_slots(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet])->Vec<TargetSlot<usize>>{
    owners.map(|slot|{
        let fields=state.owner_conditioning(slot);
        if fields[0]==Some(state.no_relation){
            return TargetSlot{born_before_decision:true,state:SlotTargetState::Empty,possible_identities:Vec::new()};
        }
        let possible_identities=gold.iter().enumerate().filter(|(_,fact)|fact.alternatives.iter().any(|alias|
            state.canonical_assignment(slot,&GoldTriplet::assignment(alias)).is_ok_and(|canonical|
                canonical.iter().zip(&fields).all(|(value,field)|field.is_none_or(|field|field==*value)))))
            .map(|(index,_)|index).collect();
        TargetSlot{born_before_decision:true,state:SlotTargetState::Fact,possible_identities}
    }).collect()
}

/// An own row's coverage at a pre-opening state, `[covered, fully revealed, duplicates]`: the
/// identities its slots cover (`consistent_slots`, one-to-one), those covered by fully revealed
/// slots alone (the H089 R1 count), and the fully revealed slots that repeat a covered identity.
fn own_coverage(state:&MaskedState,owners:std::ops::Range<usize>,gold:&[GoldTriplet])->[usize;3]{
    let slots_of=consistent_slots(state,owners.clone(),gold);
    let ids=(0..gold.len()).collect::<Vec<_>>();
    let covered=pre_opening_missing_target(&ids,&slots_of).covered_identities.len();
    let revealed=owners.zip(&slots_of).filter(|(slot,_)|state.owner_conditioning(*slot).iter().all(Option::is_some))
        .map(|(_,slot)|slot.clone()).collect::<Vec<_>>();
    let revealed_covered=pre_opening_missing_target(&ids,&revealed).covered_identities.len();
    [covered,revealed_covered,revealed.iter().filter(|slot|!slot.possible_identities.is_empty()).count().saturating_sub(revealed_covered)]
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
    let beyond_capacity=doc.complete&&missing>=input.prior_log_masses.len();
    Ok(CountState{example,key:doc.key,own:doc.own,call,level,slots:input.slots,n_hat:input.n_hat,empty_mass:input.empty_mass,
        max_slots:input.max_slots,pooled:host(input.pooled.clone().reshape([width]).inner()),prior_log_masses:input.prior_log_masses.clone(),
        gold:doc.gold.len(),covered,revealed_covered,target:(doc.complete&&!beyond_capacity).then_some(missing),beyond_capacity,
        measures:input.measures,change:input.change,scalars:input.scalars.clone()})
}

/// The trusted pre-birth count term. A target beyond the remaining slots has no legal value in
/// the law; it is counted and its count term skipped, never clipped and never a failed run.
enum CountTarget { Unknown, BeyondCapacity, Scored { missing: usize, nll: Tensor<1> } }

fn supervised_count(complete:bool,facts:usize,covered:usize,log_q:&Tensor<1>)->Result<CountTarget,String>{
    if !complete{return Ok(CountTarget::Unknown);}
    let remaining_capacity=log_q.dims()[0]-1;
    let missing=facts.checked_sub(covered).ok_or("more distinct covered identities than references")?;
    if missing>remaining_capacity{return Ok(CountTarget::BeyondCapacity);}
    Ok(CountTarget::Scored{missing,nll:log_q.clone().slice([missing..missing+1]).neg()})
}

/// The network still sees its proposed values in own exposure; only caller-supplied
/// observations may make a different clean target impossible. Keep paired-mention evidence.
/// `document`: a chain document of the step.
fn supplied_condition(step:&dre_relations::triplet_head::TripletStep,state:&MaskedState,document:usize)->Result<ChainEvidence,String>{
    let chain=step.call.documents().get(document).ok_or("supplied condition addresses no chain document")?;
    let queries=step.hidden.dims()[1];
    let mut e=ChainEvidence::hidden(chain.slots.len());
    e.supplied_endpoint_mentions=state.reference().document_index(chain.row,chain.source_document)
        .and_then(|index|state.supplied_endpoint_mentions(index)).map(<[_]>::to_vec);
    for (slot,&query) in chain.slots.iter().enumerate(){
        let owner=chain.row*queries+query;
        for (field,&value) in state.supplied_indices()[owner].iter().enumerate(){
            let Some(value)=value else{continue};
            if field==0{e.fields[slot][0]=FieldEvidence::Values(vec![value]);}
            else if value==state.reference().inactive_index(owner){
                e.fields[slot][field]=FieldEvidence::Values(vec![step.context.none+1]);
            }else{
                e.fields[slot][field]=FieldEvidence::EndpointValues(state.reference().aliases(owner,value).to_vec());
            }
        }
    }
    Ok(e)
}

struct ContentTarget {
    joint:ChainEvidence,
    /// Coordinates for the byte-NLL diagnostic only. The objective's event already includes them.
    byte_points:Vec<[usize;4]>,
    positive_fields:usize,
    empties:usize,
    /// Unmatched slots of a partly labelled record whose event excludes the placed facts.
    excluded_slots:usize,
}

/// A placed fact as one tuple set: its relation × every alias's subject pair × every alias's object
/// pair (all of them name the same entity pair, so the product holds only that fact).
fn placed_tuples(fact:&GoldTriplet)->TupleSet{
    let mut set=TupleSet{relations:Vec::new(),subjects:Vec::new(),objects:Vec::new()};
    for alias in &fact.alternatives {
        let ends=GoldTriplet::assignment(alias).endpoints;
        if !set.relations.contains(&alias.tokens[0]){set.relations.push(alias.tokens[0]);}
        if !set.subjects.contains(&[ends[0],ends[1]]){set.subjects.push([ends[0],ends[1]]);}
        if !set.objects.contains(&[ends[2],ends[3]]){set.objects.push([ends[2],ends[3]]);}
    }
    set
}

/// The clean event of one row. A placed slot takes its fact. An unmatched slot is EMPTY on a
/// complete record; on a partly labelled one it stays unknown (it may be an unlabelled true fact
/// or EMPTY) but may not repeat a fact already placed in another slot (H102): the placed facts
/// are excluded at that slot only.
fn content_target(condition:&ChainEvidence,placed:&[Option<(usize,usize)>],gold:&[GoldTriplet],
    absent:Vec<TupleSet>,complete:bool,no_relation:usize,none:usize)->ContentTarget{
    let mut joint=condition.clone();
    let mut byte_points=Vec::new();
    let (mut positive_fields,mut empties,mut excluded_slots)=(0,0,0);
    joint.absent=absent;
    let repeats=if complete {Vec::new()} else {
        placed.iter().flatten().map(|&(fact,_)|fact).collect::<BTreeSet<_>>().into_iter().map(|fact|placed_tuples(&gold[fact])).collect::<Vec<_>>()
    };
    for (slot,&placement) in placed.iter().enumerate() {
        if let Some((fact,index))=placement {
            let alias=&gold[fact].alternatives[index];
            for (field, &value) in alias.tokens.iter().enumerate() {
                if !matches!(condition.fields[slot][field],FieldEvidence::Hidden){continue;}
                joint.fields[slot][field]=if field==0{FieldEvidence::Values(vec![value])}else{
                    FieldEvidence::EndpointValues(vec![PointerEndpoint{token:value,byte_offset:alias.bytes[field-1]}])
                };
                positive_fields+=1;
                if field>0 && value!=none {byte_points.push([field-1,slot,value,alias.bytes[field-1]]);}
            }
        } else if complete {
            joint.fields[slot][0]=FieldEvidence::Values(vec![no_relation]);empties+=1;
        } else if !repeats.is_empty() && matches!(condition.fields[slot][0],FieldEvidence::Hidden) {
            if joint.slot_absent.is_empty() {joint.slot_absent=vec![Vec::new();placed.len()];}
            joint.slot_absent[slot]=repeats.clone();excluded_slots+=1;
        }
    }
    ContentTarget{joint,byte_points,positive_fields,empties,excluded_slots}
}

/// One document of a microbatch: its example, packed encoder row and token range there.
struct BatchDocument { index:usize, packed:usize, range:std::ops::Range<usize> }

/// One document's draws for this occurrence.
struct Occurrence { key:u64, sampled_level:f64, soft:bool, own:bool, gold:Vec<GoldTriplet>, complete:bool, survivors:Vec<Survivor> }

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

/// The documents of a microbatch in row order.
fn batch_documents(examples:&[ProductionExample],physical:&PlannedMicrobatch)->Vec<BatchDocument>{
    let mut batch=Vec::new();
    for (packed,indices) in physical.placement.iter().enumerate(){
        let mut first_token=0;
        for &index in indices{
            let t=examples[index].tokenized.len();
            batch.push(BatchDocument{index,packed,range:first_token..first_token+t});first_token+=t;
        }
    }
    batch
}

/// One occurrence's draws: its key, sampled level, soft-mask coin and own/forward choice.
struct Draws { key:u64, sampled_level:f64, soft:bool, own:bool }

fn draws(config:&RelationExtractorConfig,example:&ProductionExample,index:usize,step:usize,occurrence_offset:usize,rng_seed:u64,
    own_probability:f64)->Draws {
    let key=source_key(example,step,occurrence_offset+index,rng_seed);
    // Midpoints preserve uniform strata but exclude both singular endpoints.
    let sampled_level=f64::from(indexed_uniform(rng_seed,key,0,0,0,TIME_PURPOSE))+0.5/16_777_216.0;
    let soft=f64::from(indexed_uniform(rng_seed,key,0,0,0,SOFT_MASK_PURPOSE))<config.train.soft_mask_probability;
    Draws{key,sampled_level,soft,own:own_trajectory(own_probability,rng_seed,key)}
}

/// Rows `[1,width,hidden]` of one document of a packed encoder output, zero-padded to `width`.
fn document_bank(v:&Tensor<3>,document:&BatchDocument,width:usize)->Tensor<3>{
    let hidden=v.dims()[2];
    let sliced=v.clone().slice([document.packed..document.packed+1,document.range.clone(),0..hidden]);
    let t=document.range.len();
    if t==width {sliced} else {Tensor::cat(vec![sliced,Tensor::zeros([1,width-t,hidden],&v.device())],1)}
}

/// One update's own rows after their exposure, every microbatch's own rows run together as one
/// batch (`exposures`), and what each row carries into its microbatch's attached pass.
pub(crate) struct Exposures {
    /// The update's padded token width and byte classes: every microbatch's source takes them, so a
    /// row's tensors keep their widths when it moves into its microbatch.
    width:usize, byte_classes:usize,
    /// Each exposed example's row.
    rows:BTreeMap<usize,usize>,
    counts:Vec<usize>, levels:Vec<f64>, calls:Vec<usize>,
    contexts:Vec<dre_relations::count_features::CountContext>,
    /// Each row's detached passes, and whether it had a call (so its state holds held rows and a soft mask).
    passes:Vec<usize>, observed:Vec<bool>,
    state:Option<MaskedState>,
    count_states:Vec<CountState>,
}

impl Exposures {
    /// The own rows exposed together.
    pub(crate) fn rows(&self)->usize {self.counts.len()}
}

/// Encode every microbatch of an update that holds an own document (detached), then run the
/// exposure of all its own rows as one batch (`exposures`).
#[allow(clippy::too_many_arguments)]
pub(super) fn update_exposures(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    plans:&[PlannedMicrobatch],max_slots:usize,max_calls:usize,own_probability:f64,step:usize,rng_seed:u64,occurrence_offset:usize,
    pad:u32,relation_inventory:&crate::model::PreparedRelationInventory,device:&Device,read_counts:bool)->Result<Exposures,String>{
    let owned=|physical:&PlannedMicrobatch|max_calls>1&&physical.placement.iter().flatten().any(|&index|
        draws(config,&examples[index],index,step,occurrence_offset,rng_seed,own_probability).own);
    let encoded=plans.iter().map(|physical|owned(physical).then(||{
        let _phase=profile::phase("exposure_encoder",||device.clone());
        let (ids,layout,_)=physical_input_data(examples,physical,pad,true,device);
        let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[physical.placement.len(),physical.tokens]),device);
        let encoded=model.encode(&input,&layout);
        dre_encoder::EncoderOutput{h_early:encoded.h_early.inner(),h_final:encoded.h_final.inner(),relays_final:encoded.relays_final.inner()}
    })).collect::<Vec<_>>();
    let relations=encoded.iter().any(Option::is_some).then(||{
        let _phase=profile::phase("exposure_relation_encoder",||device.clone());model.encode_prepared_relations(relation_inventory).inner()});
    exposures(model,config,examples,plans,&encoded,relations,max_slots,max_calls,own_probability,step,rng_seed,occurrence_offset,read_counts)
}

/// The exposure of every own row of `plans` (microbatch m's encoder output `encoded[m]`, needed
/// where it holds an own row) as one detached batch: real trajectories from the empty state,
/// each until its adaptive clock crosses its occurrence's sampled level, never forcing births to
/// fit gold. Each row keeps its own keys, sampled level, count context, decisions and stop; a row
/// that stops stays unchanged while the others continue. A row's result never depends on the
/// other rows of the batch.
#[allow(clippy::too_many_arguments)]
pub(super) fn exposures(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    plans:&[PlannedMicrobatch],encoded:&[Option<dre_encoder::EncoderOutput>],relations:Option<Tensor<2>>,max_slots:usize,max_calls:usize,
    own_probability:f64,step:usize,rng_seed:u64,occurrence_offset:usize,read_counts:bool)->Result<Exposures,String>{
    use rand::{SeedableRng,rngs::StdRng};
    use dre_relations::slot_born::{slot_birth_plan,SlotBirthPlan};
    use crate::extract::{OpeningRow,RowCall,pre_openings,pre_openings_with_laws,refinement_calls};
    let documents=plans.iter().enumerate().flat_map(|(micro,physical)|batch_documents(examples,physical).into_iter().map(move |document|(micro,document)))
        .collect::<Vec<_>>();
    let width=documents.iter().map(|(_,document)|document.range.len()).max().unwrap_or(0);
    let byte_classes=documents.iter().flat_map(|(_,document)|examples[document.index].tokenized.tokens().iter()
        .map(|tok|tok.raw.end()-tok.raw.start()+1)).max().unwrap_or(1).max(1);
    let own=documents.into_iter().filter(|(_,document)|max_calls>1
        &&draws(config,&examples[document.index],document.index,step,occurrence_offset,rng_seed,own_probability).own).collect::<Vec<_>>();
    let rows=own.len();
    let mut result=Exposures{width,byte_classes,rows:own.iter().enumerate().map(|(row,(_,document))|(document.index,row)).collect(),
        counts:vec![0;rows],levels:vec![1.0;rows],calls:vec![0;rows],contexts:Vec::new(),passes:vec![0;rows],observed:vec![false;rows],
        state:None,count_states:Vec::new()};
    if rows==0 {return Ok(result);}
    let relations=relations.ok_or("an exposure with own rows needs the relation encoding")?;
    let device=&relations.device();
    let _component=dre_core::profile::component("exposure_total",||device.clone());
    let labels=relations.dims()[0];
    let no_relation=config.no_relation_label();
    let bank=|pick:fn(&dre_encoder::EncoderOutput)->Tensor<3>|own.iter().map(|(micro,document)|{
        let encoded=encoded[*micro].as_ref().ok_or("an own row's microbatch was not encoded")?;
        Ok::<_,String>(document_bank(&pick(encoded),document,width))
    }).collect::<Result<Vec<_>,_>>().map(|parts|Tensor::cat(parts,0));
    let (early,final_bank)=(bank(|encoded|encoded.h_early.clone())?,bank(|encoded|encoded.h_final.clone())?);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&own.iter().map(|(_,document)|document.range.len()).collect::<Vec<_>>(),width),device);
    let offsets=own.iter().map(|(_,document)|examples[document.index].tokenized.tokens().iter()
        .map(|tok|(tok.raw.start(),tok.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let source_plan=SlotPlan::queries(&layout.host,&vec![vec![0];rows]).map_err(|e|e.to_string())?;
    let pointer_documents=own.iter().zip(&offsets).enumerate().map(|(row,((_,document),offsets))|SourcePointerDocument{
        row,document:0,first_token:0,text:&examples[document.index].record.text,token_offsets:offsets}).collect::<Vec<_>>();
    let plain=SourcePointerContext::new_padded(&source_plan,final_bank.clone(),&pointer_documents,
        model.denoiser.pointer_head.none.val().inner(),byte_classes)?.without_autodiff();
    let mut priors=own.iter().enumerate().map(|(row,(_,document))|{
        let example=&examples[document.index];
        CountPriorInput::h070_document(row,0,&example.record.source,&example.record.language,example.record.text.len(),max_slots)
    }).collect::<Result<Vec<_>,_>>()?;
    let allowed=own.iter().enumerate().map(|(row,(_,document))|Ok::<_,String>((row,0,
        crate::schema_domain::schema_domain(config,Some(&examples[document.index].output_schema))?.labels().to_vec())))
        .collect::<Result<Vec<_>,_>>()?;
    let frame=|counts:&[usize]|{
        let device=&plain.h_final.device();
        let plan=SlotPlan::queries(&layout.host,&counts.iter().map(|&count|vec![count]).collect::<Vec<_>>()).map_err(|e|e.to_string())?;
        let context=plain.with_plan(&plan)?;
        let domains=RelationDomains::new(&plan,&allowed,labels,no_relation,device)?;
        let reference=FieldReference::new(&plan,&context)?;
        Ok::<_,String>(TrainingSlots{slots:plan.tensors(device),plan,context,domains,reference})
    };
    let valid=model.valid();
    let detached=valid.denoiser.clone();
    let mut plain_cache=detached.prepare(early,final_bank.clone(),&layout);
    plain_cache.token_priors=Some(valid.source_token_priors(&valid.prepare_source_prior(final_bank,&layout),&layout));
    let plain_relations=relations.inner();
    let mut docs=Vec::with_capacity(rows);
    for (row,(_,document)) in own.iter().enumerate(){
        let example=&examples[document.index];
        let Draws{key,sampled_level,soft,own}=draws(config,example,document.index,step,occurrence_offset,rng_seed,own_probability);
        let gold=gold_triplets(example,config,&plain,&Document{example:document.index,row,document:0,first_token:0})?;
        docs.push(Occurrence{key,sampled_level,soft,own,gold,complete:example.trusted_facts.is_some(),survivors:Vec::new()});
    }
    let Exposures{counts,levels,calls,passes,observed,count_states,..}=&mut result;
    let mut slots=frame(counts)?;
    let mut state=MaskedState::hidden(&slots.plan,&slots.domains,&slots.reference,labels,no_relation)?;
    let mut trajectories=(0..rows).map(|_|crate::reverse::TrajectoryState::new(BTreeMap::new())).collect::<Result<Vec<_>,_>>()?;
    let mut rngs=docs.iter().map(|doc|StdRng::seed_from_u64(doc.key)).collect::<Vec<_>>();
    let mut exposed=vec![true;rows];
    loop {
        for row in 0..rows {exposed[row]&=calls[row]+1<max_calls&&levels[row]>docs[row].sampled_level;}
        let active=(0..rows).filter(|&row|exposed[row]).collect::<Vec<_>>();
        if active.is_empty(){break;}
        // With the component profile on: this call's synchronized start (seconds, operations).
        let call_start=dre_core::profile::component_profile_enabled().then(||{
            device.sync().expect("exposure call synchronization");(std::time::Instant::now(),dre_core::profile::fusion_counts())});
        for row in 0..rows {priors[row].context.level=levels[row];priors[row].context.call=calls[row];}
        let pre=detached.step_with_count_inputs(&slots.plan,&slots.slots,&plain_cache,
            &slots.context,&plain_relations,&slots.domains,&state,&slots.reference,1.0,&priors)?;
        for &row in &active {passes[row]+=1;}
        let decisions={let _component=dre_core::profile::component("exposure_pre_openings",||device.clone());
            pre_openings(&pre,&state,&active.iter().map(|&row|OpeningRow{row,level:levels[row],key:docs[row].key,call:calls[row]})
            .collect::<Vec<_>>(),rng_seed)?};
        if read_counts {
            let inputs=detached.count_law_inputs(&slots.plan,&slots.context,&pre,&state,&priors)?;
            let queries=slots.plan.slots_per_row();
            for &row in &active {
                let [covered,revealed,_]=own_coverage(&state,row*queries..row*queries+counts[row],&docs[row].gold);
                count_states.push(count_state(&inputs[row],own[row].1.index,&docs[row],calls[row],levels[row],covered,revealed)?);
            }
        }
        if call_start.is_some() {
            // Opening trace (component profile only): n̂, the EMPTY mass over the row's slots, the law's
            // mean, cut and content change, the branch and births, the slots with a fact target, and the
            // counterfactual decision of the same law, keys and opening code at n̂ = those slots.
            let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
            let changes=pre.content_changes(&state)?;
            let chain=pre.call.documents();
            let evidence=state.to_chain_evidence(chain);
            let mut fact_targets=laws.iter().map(|law|law.n_hat).collect::<Vec<_>>();
            for &row in &active {
                let document=chain.iter().position(|document|document.row==row).ok_or("trace addresses no chain document")?;
                fact_targets[row]=matched_aliases(&pre,&evidence,document,&docs[row].gold,&[])?.iter().flatten().count();
            }
            let counter_laws=detached.counterfactual_count_laws(&slots.plan,&slots.context,&pre,&state,&priors,
                &priors.iter().map(|prior|fact_targets[prior.row]).collect::<Vec<_>>())?;
            let counter=pre_openings_with_laws(&pre,&state,&active.iter().map(|&row|OpeningRow{row,level:levels[row],key:docs[row].key,call:calls[row]})
                .collect::<Vec<_>>(),rng_seed,&counter_laws)?;
            for ((&row,decision),counterfactual) in active.iter().zip(&decisions).zip(&counter){
                let law=laws.get(row).ok_or("trace addresses no count law")?;
                let plan=slot_birth_plan(counts[row],levels[row],decision)?;
                let counterfactual_plan=slot_birth_plan(counts[row],levels[row],counterfactual)?;
                let change=*changes.get(row).ok_or("trace addresses no content change")?;
                eprintln!("{}",opening_trace_record(step,row,docs[row].key,calls[row],counts[row],law,decision,change,&plan,
                    levels[row],fact_targets[row],docs[row].gold.len(),counterfactual,&counterfactual_plan));
            }
        }
        let mut births:Vec<Option<SlotBirthPlan>>=vec![None;rows];
        for (&row,decision) in active.iter().zip(&decisions){
            let plan=slot_birth_plan(counts[row],levels[row],decision)?;
            if plan.terminal||plan.cap_terminal||counts[row]+plan.newborn_count==0{exposed[row]=false;continue;}
            births[row]=Some(plan);
        }
        let advancing=(0..rows).filter(|&row|births[row].is_some()).collect::<Vec<_>>();
        if advancing.is_empty(){break;}
        // A row that advances carries this pass's measures to its next pass; a row that stops
        // keeps its state, so its final pass reads the same inputs as this one (H095).
        let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
        for &row in &advancing {priors[row].context.carry(laws[row].measures);observed[row]=true;}
        let soft=advancing.iter().copied().filter(|&row|counts[row]>0).collect::<Vec<_>>();
        if !soft.is_empty(){
            let _component=dre_core::profile::component("exposure_soft_mask_set",||device.clone());
            let marginals=pre.own_canonical_marginals(&state,&slots.reference)?;
            state.set_soft_mask_rows(pre.soft_mask(&marginals,&slots.reference),&soft);
        }
        let next=(0..rows).map(|row|counts[row]+births[row].as_ref().map_or(0,|plan|plan.newborn_count)).collect::<Vec<_>>();
        if &next!=counts{
            let _component=dre_core::profile::component("exposure_frame",||device.clone());
            *counts=next;
            slots=frame(counts)?;
            state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
        }
        for &row in &advancing{trajectories[row].append_births(births[row].as_ref().expect("an advancing row has births"))?;}
        let post=detached.step(&slots.plan,&slots.slots,&plain_cache,&slots.context,
            &plain_relations,&slots.domains,&state,&slots.reference,
            config.guidance.decoding_temperature as f32)?;
        let chain=post.call.documents();
        let mut row_calls=Vec::with_capacity(advancing.len());
        for ((row,host),rng) in trajectories.iter_mut().enumerate().zip(rngs.iter_mut()){
            let Some(births)=births[row].as_ref() else {continue;};
            let document=chain.iter().position(|document|document.row==row).ok_or("an exposure row has no chain document")?;
            row_calls.push(RowCall{document,host,births,rng});
        }
        let shape=call_start.map(|_|{
            let evidence=state.to_chain_evidence(chain);
            let program=(0..slots.plan.slots_per_row()).filter(|&slot|evidence.iter().any(|evidence|slot<evidence.fields.len()
                &&(evidence.supplied_endpoint_mentions.is_some()||!evidence.absent.is_empty()
                    ||evidence.fields[slot].iter().any(|field|matches!(field,FieldEvidence::EndpointValues(_)))))).count();
            let aliases=evidence.iter().flat_map(|evidence|evidence.fields.iter().flatten())
                .filter(|field|matches!(field,FieldEvidence::EndpointValues(_))).count();
            (program,aliases)
        });
        refinement_calls(&post,&mut state,&slots.reference,&mut row_calls,config.guidance.dependence_threshold)?;
        if let (Some((started,operations)),Some((program,aliases)))=(call_start,shape) {
            device.sync().expect("exposure call synchronization");
            eprintln!("{}",serde_json::json!({"kind":"exposure_call","call":calls[advancing[0]],"rows":rows,"rows_advancing":advancing.len(),
                "widest_slots":slots.plan.slots_per_row(),"total_slots":counts.iter().sum::<usize>(),"program_slots":program,
                "alias_entries":aliases,"operations":dre_core::profile::fusion_counts().since(operations).operations,
                "seconds":started.elapsed().as_secs_f64()}));
        }
        for &row in &advancing{
            levels[row]=births[row].as_ref().expect("an advancing row has births").next_level;
            calls[row]+=1;
            passes[row]+=1;
        }
    }
    result.contexts=priors.iter().map(|prior|prior.context).collect();
    result.state=Some(state);
    Ok(result)
}

/// Every document of the microbatch is one row of each head, chain and circuit call (padded to
/// the longest document): the launches of an update do not grow with its documents. Each row
/// keeps its own exposure trajectory, slot count, decisions and stop; a row that stopped its
/// exposure stays unchanged while the others continue.
#[allow(clippy::too_many_arguments)]
fn rollout(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,max_slots:usize,max_calls:usize,own_probability:f64,step:usize,rng_seed:u64,occurrence_offset:usize,
    encoded:dre_encoder::EncoderOutput,relations:Tensor<2>,tokens:usize,read_counts:bool,exposed:&Exposures)->Result<JointObjective,String>{
    use DenoisingMetric as M;
    use dre_relations::slot_born::slot_birth_plan;
    use crate::extract::{ExtractionExit,OpeningRow,pre_openings,trajectory_exit};
    let device=&encoded.h_final.device();
    let denoising_phase=profile::phase("denoising_pass",||device.clone());
    let mut result=JointObjective::zero(device,tokens);
    let mut metric=vec![0.0f32;JOINT_METRIC_WIDTH];
    let mut flow_leaves=Vec::new();
    let mut loss=Tensor::zeros([1],device);
    let mut count_states:Vec<CountState>=Vec::new();
    let normalizer=examples.len().max(1) as f64;
    let labels=relations.dims()[0];
    let no_relation=config.no_relation_label();
    let relations=if config.train.freeze_encoder{relations.detach()}else{relations};
    let batch=batch_documents(examples,physical);
    let rows=batch.len();
    if rows>0 {
        let setup_profile=dre_core::profile::component("rollout_setup",||device.clone());
        // The packed encoder output and its graph, one document per row.
        // The update's width and byte classes (`Exposures`), so an exposed row keeps its tensors' widths.
        let width=exposed.width;
        if batch.iter().any(|document|document.range.len()>width) {return Err("a document is wider than its update's exposure".into());}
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
        let source=SourcePointerContext::new_padded(&source_plan,final_bank.clone(),&pointer_documents,model.denoiser.pointer_head.none.val(),exposed.byte_classes)?;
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
        let frame=|counts:&[usize],source:&SourcePointerContext|{
            let device=&source.h_final.device();
            let plan=SlotPlan::queries(&layout.host,&counts.iter().map(|&count|vec![count]).collect::<Vec<_>>()).map_err(|e|e.to_string())?;
            let context=source.with_plan(&plan)?;
            let domains=RelationDomains::new(&plan,&allowed,labels,no_relation,device)?;
            let reference=FieldReference::new(&plan,&context)?;
            Ok::<_,String>(TrainingSlots{slots:plan.tensors(device),plan,context,domains,reference})
        };
        let token_priors=model.source_token_priors(&model.prepare_source_prior(final_bank.clone(),&layout),&layout);
        let mut cache=model.denoiser.prepare(early,final_bank,&layout);
        cache.token_priors=Some(token_priors);
        let mut docs=Vec::with_capacity(rows);
        for (row,document) in batch.iter().enumerate(){
            let example=&examples[document.index];
            let Draws{key,sampled_level,soft,own}=draws(config,example,document.index,step,occurrence_offset,rng_seed,own_probability);
            let gold=gold_triplets(example,config,&source,&documents[row])?;
            let survivors=if own{Vec::new()}else{forward_slots(&gold,sampled_level,rng_seed,key)};
            if survivors.len()>max_slots{return Err(format!("forward surviving slots overflow for {}: {} > {max_slots}",example.record.id,survivors.len()));}
            docs.push(Occurrence{key,sampled_level,soft,own,gold,complete:example.trusted_facts.is_some(),survivors});
        }
        let mut counts=docs.iter().map(|doc|doc.survivors.len()).collect::<Vec<_>>();
        let mut levels=docs.iter().map(|doc|if doc.own{1.0}else{doc.sampled_level}).collect::<Vec<_>>();
        let mut calls=vec![0usize;rows];
        // The own rows ran their exposure with the update's other microbatches (`exposures`); each
        // takes its final slots, level, call, count context and state from there.
        let mut pairs=Vec::new();
        for (row,(document,doc)) in batch.iter().zip(&docs).enumerate() {
            if !(doc.own&&max_calls>1) {continue;}
            let &from=exposed.rows.get(&document.index).ok_or("an own row of the microbatch was not exposed")?;
            counts[row]=exposed.counts[from];levels[row]=exposed.levels[from];calls[row]=exposed.calls[from];
            priors[row].context=exposed.contexts[from];
            metric[M::DetachedPasses as usize]+=exposed.passes[from] as f32;
            pairs.push((row,from));
        }
        if read_counts {
            count_states.extend(exposed.count_states.iter().filter(|state|batch.iter().any(|document|document.index==state.example)).cloned());
        }
        let mut slots=frame(&counts,&source)?;
        let mut state={
            let queries=slots.plan.slots_per_row();
            let (mut assignments,mut reveal)=(vec![None;rows*queries],vec![[false;CHAIN_FIELDS];rows*queries]);
            for (row,doc) in docs.iter().enumerate(){
                for (slot,survivor) in doc.survivors.iter().enumerate(){
                    assignments[row*queries+slot]=Some(GoldTriplet::assignment(&doc.gold[survivor.fact].alternatives[survivor.alias]));
                    reveal[row*queries+slot]=survivor.reveal;
                }
            }
            MaskedState::revealed(&slots.plan,&slots.domains,&slots.reference,labels,no_relation,&assignments,&reveal)?
        };
        if let Some(exposed_state)=&exposed.state && !pairs.is_empty() {
            let observed=pairs.iter().any(|&(_,from)|exposed.observed[from]);
            state=state.with_rows_from(&exposed_state.detached_for(device.is_autodiff()),&pairs,observed)?;
        }
        drop(setup_profile);
        // Exactly one pre-birth prediction per document for the decision and count loss.
        // Feedback, discrete decisions and matching are detached; only the selected count NLL
        // differentiates this law, and no post-birth input can change its target.
        let pre_profile=dre_core::profile::component("attached_pre_opening",||device.clone());
        let before=counts.clone();
        for row in 0..rows {priors[row].context.level=levels[row];priors[row].context.call=calls[row];}
        let pre=model.denoiser.step_with_count_inputs(&slots.plan,&slots.slots,&cache,&slots.context,&relations,
            &slots.domains,&state,&slots.reference,1.0,&priors)?;
        let decisions=pre_openings(&pre,&state,&(0..rows).map(|row|OpeningRow{row,level:levels[row],key:docs[row].key,call:calls[row]})
            .collect::<Vec<_>>(),rng_seed)?;
        let laws=pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?;
        let queries=slots.plan.slots_per_row();
        let mut duplicate_slots=Vec::with_capacity(rows);
        let mut covered=Vec::with_capacity(rows);
        let mut count_terms=Vec::with_capacity(rows);
        let mut missing=Vec::with_capacity(rows);
        let mut beyond_capacity=Vec::with_capacity(rows);
        let final_inputs=if read_counts{Some(model.denoiser.count_law_inputs(&slots.plan,&slots.context,&pre,&state,&priors)?)}else{None};
        for (row,doc) in docs.iter().enumerate(){
            let owners=row*queries..row*queries+before[row];
            let [count,revealed_covered,duplicates]=if doc.own{own_coverage(&state,owners,&doc.gold)}else{[doc.survivors.len(),0,0]};
            let law=laws.get(row).ok_or("pre-opening pass lacks a document's count law")?;
            let (target,term,beyond)=match supervised_count(doc.complete,doc.gold.len(),count,&law.log_probabilities)
                .map_err(|e|format!("{}: {e}",examples[batch[row].index].record.id))? {
                CountTarget::Unknown=>(None,Tensor::zeros([1],device),false),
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
        let soft_rows=(0..rows).filter(|&row|docs[row].soft&&before[row]>0).collect::<Vec<_>>();
        if !soft_rows.is_empty() {
            let marginals=pre.own_canonical_marginals(&state,&slots.reference)?;
            // Documents without the coin keep no soft mask.
            let mask=pre.soft_mask(&marginals,&slots.reference)
                .kept(&(0..rows*queries).map(|owner|soft_rows.contains(&(owner/queries))).collect::<Vec<_>>());
            #[cfg(test)]
            let mask=if CLOSED_SOFT_INPUT.with(std::cell::Cell::get){mask.with_input_closed()}else{mask};
            state=state.with_soft_mask(mask);
        } else if let Some(previous)=state.soft_mask(){
            let no_feedback=previous.kept(&vec![false;rows*queries]);
            state=state.with_soft_mask(no_feedback);
        }
        let mut after=before.clone();
        let mut openings=vec![0;rows];
        for row in 0..rows{
            let births=slot_birth_plan(before[row],levels[row],&decisions[row])?;
            let births=if calls[row]+1==max_calls{births.at_call_cap(&decisions[row])}else{births};
            let at_capacity=before[row]==max_slots&&dre_relations::slot_born::prior_mass_beyond_capacity(
                &priors[row].total_count_log_masses,laws[row].n_hat,0)?>0.0;
            match trajectory_exit(&births,at_capacity) {
                Some(ExtractionExit::Capacity)=>metric[M::CapacityExits as usize]+=1.0,
                // The training metric counts both natural stops; extraction reports them apart.
                Some(ExtractionExit::NaturalStop|ExtractionExit::FutilityStop)=>metric[M::NaturalStops as usize]+=1.0,
                Some(ExtractionExit::CallCap)=>metric[M::CallCapExits as usize]+=1.0,
                _=>{}
            }
            openings[row]=births.newborn_count;
            after[row]=before[row]+births.newborn_count;
        }
        if after!=before {
            slots=frame(&after,&source)?;state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
        }
        drop(mask_profile);
        let absent_profile=dre_core::profile::component("attached_absent_sets",||device.clone());
        let mut absent=docs.iter().enumerate().map(|(row,doc)|absent_sets(&examples[batch[row].index],config,&source,&documents[row],&doc.gold))
            .collect::<Result<Vec<_>,_>>()?;
        let absent_count=absent.iter().map(Vec::len).collect::<Vec<_>>();
        drop(absent_profile);
        let known_negative=(0..rows).map(|row|absent_count[row]>0&&after[row]>0).collect::<Vec<_>>();
        let (mut matched,mut positive_fields,mut empty_labels,mut variables)=(vec![0;rows],vec![0;rows],vec![0;rows],vec![0;rows]);
        let mut repeat_excluded=vec![0;rows];
        let mut content=Tensor::<1>::zeros([rows],device);
        let mut byte=Tensor::<1>::zeros([rows],device);
        if after.iter().any(|&count|count>0) {
            let attached={let _component=dre_core::profile::component("attached_content_pass",||device.clone());
                model.denoiser.step(&slots.plan,&slots.slots,&cache,&slots.context,&relations,&slots.domains,
                &state,&slots.reference,1.0)?};
            let targets_profile=dre_core::profile::component("attached_targets",||device.clone());
            let chain=attached.call.documents();
            // The slot axis after births.
            let queries=slots.plan.slots_per_row();
            if chain.len()!=rows||chain.iter().enumerate().any(|(index,document)|document.row!=index) {
                return Err("the content call holds one document per row".into());
            }
            // A generated reveal is a prediction to revise, not supplied truth. Keep it
            // in the neural state but don't pin even a wrong prediction in the clean event.
            let evidence=state.to_chain_evidence(chain);
            let conditions=(0..rows).map(|row|if docs[row].own{supplied_condition(&attached,&state,row)}else{Ok(evidence[row].clone())})
                .collect::<Result<Vec<_>,String>>()?;
            let mut targets=conditions.iter().map(|condition|ChainEvidence::hidden(condition.fields.len())).collect::<Vec<_>>();
            let mut byte_targets=targets.clone();
            let mut byte_rows=vec![false;rows];
            for row in 0..rows {
                if after[row]==0 {continue;}
                let doc=&docs[row];
                let placed=matched_aliases(&attached,&conditions,row,&doc.gold,&doc.survivors)?;
                matched[row]=placed.iter().flatten().count();
                let target=content_target(&conditions[row],&placed,&doc.gold,std::mem::take(&mut absent[row]),doc.complete,no_relation,source.none);
                positive_fields[row]=target.positive_fields;empty_labels[row]=target.empties;repeat_excluded[row]=target.excluded_slots;
                variables[row]=target.positive_fields+target.empties+target.excluded_slots+usize::from(known_negative[row]);
                if !target.byte_points.is_empty(){
                    // Compare nested events under this call's byte evidence, including
                    // supplied pairs, checked negatives and the current soft mask.
                    let mut tokens=target.joint.clone();
                    for &[field,slot,token,_] in &target.byte_points {
                        tokens.fields[slot][field+1]=FieldEvidence::Values(vec![token]);
                    }
                    byte_targets[row]=tokens;byte_rows[row]=true;
                }
                targets[row]=target.joint;
            }
            drop(targets_profile);
            let scored=(0..rows).map(|row|variables[row]>0).collect::<Vec<_>>();
            if scored.contains(&true) {
                let _component=dre_core::profile::component("attached_event_likelihood",||device.clone());
                let mask=|flags:&[bool]|Tensor::<1>::from_floats(flags.iter().map(|&flag|if flag {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),device);
                let nll=if device.is_autodiff(){
                    let (nll,leaves)=attached.call.event_nll_with_flows(&targets,&conditions);
                    let reach=attached.call.reach(&(0..rows).map(|row|ChainEvidence::hidden(after[row])).collect::<Vec<_>>(),
                        &scored.iter().map(|&scored|if scored {1.0} else {0.0}).collect::<Vec<_>>());
                    flow_leaves.push((leaves,reach,scored.iter().filter(|&&scored|scored).count(),variables.iter().sum::<usize>()));
                    nll
                }else{attached.call.event_nll(&targets,&conditions)};
                // Documents without a target variable have no content term.
                content=nll*mask(&scored);
                if byte_rows.contains(&true) {
                    byte=(content.clone()-attached.call.event_nll(&byte_targets,&conditions))*mask(&byte_rows);
                }
            }
            let metrics_profile=dre_core::profile::component("attached_metrics",||device.clone());
            let revealed=host(attached.revealed.clone().inner());
            let strength=attached.soft_mask_strength.as_ref().map(|x|host(x.clone().inner()));
            let entropy=state.soft_mask().map(|x|host(x.entropy.clone().inner()));
            for row in 0..rows {for slot in 0..after[row]{for field in 0..CHAIN_FIELDS{
                let offset=(row*queries+slot)*CHAIN_FIELDS+field;
                if revealed[offset]>0.5{metric[field_metric_index(0,field)]+=1.0;metric[M::RevealedFields as usize]+=1.0;}
                else if let (Some(strength),Some(entropy))=(&strength,&entropy) && strength[offset]>0.0{
                    metric[field_metric_index(1,field)]+=1.0;metric[field_metric_index(2,field)]+=strength[offset];
                    metric[field_metric_index(3,field)]+=entropy[offset];
                    metric[entropy_bin_metric_index(usize::from(field>0),entropy[offset])]+=1.0;
                }
            }}}
            // Real slots only: padded slots of shorter rows are not a document's gates.
            let gates=attached.heads.transition_log_gates.clone().inner();
            let real=Tensor::<1>::from_floats((0..rows*queries).map(|owner|if owner%queries<after[owner/queries] {1.0f32} else {0.0})
                .collect::<Vec<_>>().as_slice(),&gates.device()).reshape([rows,queries,1,1]);
            metric[M::TransitionGateSquares as usize]+=host((gates.powi_scalar(2)*real).sum())[0];
            drop(metrics_profile);
        }
        let loss_profile=dre_core::profile::component("attached_loss_linker",||device.clone());
        let count=Tensor::cat(count_terms,0);
        let nll=content+count.clone();
        let weights=levels.iter().map(|&level|1.0/level.max(INVERSE_MASK_FLOOR)).collect::<Vec<_>>();
        let linker=Tensor::cat(documents.iter().map(|document|linker_loss(model,&source,examples,std::slice::from_ref(document)))
            .collect::<Result<Vec<_>,_>>()?,0);
        let values=host(Tensor::cat(vec![nll.clone().inner(),byte.inner(),count.inner(),linker.clone().inner()],0));
        loss=loss+(nll*Tensor::<1>::from_floats(weights.iter().map(|&weight|weight as f32).collect::<Vec<_>>().as_slice(),device)+linker)
            .sum()/normalizer;
        drop(loss_profile);
        for row in 0..rows {
            let doc=&docs[row];
            let values=[values[row],values[rows+row],values[2*rows+row],values[3*rows+row]];
            if values.iter().any(|v|!v.is_finite()){return Err(format!("non-finite slot-born objective in {}: {values:?}",examples[batch[row].index].record.id));}
            let weighted=values[0]*weights[row] as f32;
            let level=levels[row];
            let soft=doc.soft&&before[row]>0;
            let variables=variables[row]+usize::from(missing[row].is_some());
            let duplicates=duplicate_slots[row];
            for (field,value) in [(M::Objective,weighted/normalizer as f32),(M::LinkerLoss,values[3]/normalizer as f32),
                (M::TargetVariables,variables as f32),(M::TargetNll,values[0]),(M::WeightedNll,weighted),(M::ByteNll,values[1]),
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
    }
    metric[M::Microbatches as usize]=1.0;
    use dre_relations::triplet_head::soft_mask_scalars;
    let scalar=|p|soft_mask_scalars(p).map(|v|host(v.inner())[0]);
    let [rs,ra,rb]=scalar(&model.denoiser.soft_mask_relation);
    let [es,ea,eb]=scalar(&model.denoiser.soft_mask_endpoint);
    let k=host(model.denoiser.soft_evidence.val().inner());
    for (m,v) in [(M::SoftMaskScaleRelation,rs),(M::SoftMaskSteepnessRelation,ra),(M::SoftMaskCentreRelation,rb),
        (M::SoftMaskScaleEndpoint,es),(M::SoftMaskSteepnessEndpoint,ea),(M::SoftMaskCentreEndpoint,eb),
        (M::SoftEvidenceRelation,k[0]),(M::SoftEvidenceEndpoint,k[1])]{metric[m as usize]=v;}
    result.total=loss.clone().detach();
    if device.is_autodiff() && loss.is_tracked(){
        let _phase=profile::phase("step.backward",||device.clone());
        let grads={let _component=dre_core::profile::component("step_backward",||device.clone());loss.backward()};
        let flows_profile=dre_core::profile::component("flow_extract",||device.clone());
        for (leaves,reach,documents,targets) in flow_leaves{
            accumulate_flows(&mut result.circuit_flows,UpdateFlows::new(leaves.extract(&grads),normalizer,reach,documents,targets),
                model.denoiser.chain_circuit.states())?;
        }
        drop(flows_profile);
        result.gradients=Some(GradientsParams::from_grads(grads,model));
    }
    if let Some(timer)=denoising_phase{result.denoising_wall_seconds=timer.finish().wall_seconds;}
    profile::phase_values("denoising_metrics",&metric);
    result.denoising_metrics=Tensor::from_data(TensorData::new(metric,[JOINT_METRIC_WIDTH]),device);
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

#[path = "production_gold_likelihood.rs"]
pub(crate) mod gold_likelihood;

#[cfg(test)]
#[path = "production_triplet_tests.rs"]
mod tests;
