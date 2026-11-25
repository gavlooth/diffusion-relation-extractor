//! H070: delete whole facts before masking their fields. The pre-birth circuit decides how
//! many hidden slots to append. Only a separately designated complete reference inventory
//! supervises that decision or labels unmatched slots EMPTY. Partial records score matched
//! positives and checked negatives, marginalizing the rest of the materialized joint.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use dre_relations::chain_circuit::{ChainEvidence,FieldEvidence,TupleSet,CHAIN_FIELDS};
use dre_relations::field_state::{FieldAssignment,FieldReference,MaskedState};
use dre_relations::slot_born::{pre_opening_missing_target,SlotTargetState,TargetSlot};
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

pub(super) fn objective(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], physical: &PlannedMicrobatch, max_slots:usize, max_calls:usize, step: usize, rng_seed: u64,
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
    let mut result = rollout(model, config, examples, physical, max_slots, max_calls, step, rng_seed, occurrence_offset, encoded, relations, tokens)?;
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

/// The own-state count target uses complete, actually represented canonical fields, never a
/// proposal for a hidden field. Compare *raw boundary aliases*, not just token coordinates.
fn represented_slots(state:&MaskedState,gold:&[GoldTriplet])->Result<Vec<TargetSlot<usize>>,String>{
    (0..state.owners()).map(|slot|{
        let fields=state.owner_conditioning(slot);
        let kind=if fields[0]==Some(state.no_relation){SlotTargetState::Empty}
            else if fields.iter().all(Option::is_some){SlotTargetState::Fact}else{SlotTargetState::Hidden};
        let mut possible_identities=Vec::new();
        if kind==SlotTargetState::Fact {
            for (index,fact) in gold.iter().enumerate().filter(|(_,fact)|Some(fact.label)==fields[0]) {
                for alias in &fact.alternatives {
                    if state.canonical_assignment(slot,&GoldTriplet::assignment(alias))?.map(Some)==fields{
                        possible_identities.push(index);break;
                    }
                }
            }
        }
        Ok(TargetSlot{born_before_decision:true,state:kind,possible_identities})
    }).collect()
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
}

fn content_target(condition:&ChainEvidence,placed:&[Option<(usize,usize)>],gold:&[GoldTriplet],
    absent:Vec<TupleSet>,complete:bool,no_relation:usize,none:usize)->ContentTarget{
    let mut joint=condition.clone();
    let mut byte_points=Vec::new();
    let (mut positive_fields,mut empties)=(0,0);
    joint.absent=absent;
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
        }
    }
    ContentTarget{joint,byte_points,positive_fields,empties}
}

#[allow(clippy::too_many_arguments)]
fn rollout(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,max_slots:usize,max_calls:usize,step:usize,rng_seed:u64,occurrence_offset:usize,
    encoded:dre_encoder::EncoderOutput,relations:Tensor<2>,tokens:usize)->Result<JointObjective,String>{
    use DenoisingMetric as M;
    use rand::{SeedableRng,rngs::StdRng};
    use dre_relations::slot_born::slot_birth_plan;
    use crate::extract::{ExtractionExit,pre_opening,refinement_call,trajectory_exit};
    let device=&encoded.h_final.device();
    let denoising_phase=profile::phase("denoising_pass",||device.clone());
    let mut result=JointObjective::zero(device,tokens);
    let mut metric=vec![0.0f32;JOINT_METRIC_WIDTH];
    let mut flow_leaves=Vec::new();
    let mut loss=Tensor::zeros([1],device);
    let normalizer=examples.len().max(1) as f64;
    let labels=relations.dims()[0];
    let no_relation=config.no_relation_label();
    let relations=if config.train.freeze_encoder{relations.detach()}else{relations};
    let detached=model.denoiser.valid();
    for (row,indices) in physical.placement.iter().enumerate(){
        let mut first_token=0;
        for &index in indices{
            let example=&examples[index];
            let t=example.tokenized.len();
            let range=first_token..first_token+t;first_token+=t;
            // Keep the packed encoder and its graph. Ragged head calls read just one
            // document: no ghost rows or cross-document exposure state when it has zero slots.
            let bank=|v:&Tensor<3>|{
                let sliced=v.clone().slice([row..row+1,range.clone(),0..v.dims()[2]]);
                if config.train.freeze_encoder{sliced.detach()}else{sliced}
            };
            let (early,final_bank)=(bank(&encoded.h_early),bank(&encoded.h_final));
            let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),device);
            let offsets=example.tokenized.tokens().iter().map(|tok|(tok.raw.start(),tok.raw.end())).collect::<Vec<_>>();
            let source_plan=SlotPlan::queries(&layout.host,&[vec![0]]).map_err(|e|e.to_string())?;
            let source=SourcePointerContext::new(&source_plan,final_bank.clone(),&[SourcePointerDocument{
                row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets
            }],model.denoiser.pointer_head.none.val())?;
            result.byte_classes=result.byte_classes.max(source.byte_classes);
            let document=Document{example:index,row:0,document:0,first_token:0};
            let prior=CountPriorInput::h070_document(0,0,&example.record.source,&example.record.language,example.record.text.len(),max_slots)?;
            let allowed=[(0,0,crate::schema_domain::schema_domain(config,Some(&example.output_schema))?.labels().to_vec())];
            let frame=|count,source:&SourcePointerContext|{
                let device=&source.h_final.device();
                let plan=SlotPlan::queries(&layout.host,&[vec![count]]).map_err(|e|e.to_string())?;
                let context=source.with_plan(&plan)?;
                let domains=RelationDomains::new(&plan,&allowed,labels,no_relation,device)?;
                let reference=FieldReference::new(&plan,&context)?;
                Ok::<_,String>(TrainingSlots{slots:plan.tensors(device),plan,context,domains,reference})
            };
            let token_priors=model.source_token_priors(&model.prepare_source_prior(final_bank.clone(),&layout),&layout);
            let mut cache=model.denoiser.prepare(early,final_bank,&layout);
            cache.token_priors=Some(token_priors);
            let key=source_key(example,step,occurrence_offset+index,rng_seed);
            // Midpoints preserve uniform strata but exclude both singular endpoints.
            let sampled_level=f64::from(indexed_uniform(rng_seed,key,0,0,0,TIME_PURPOSE))+0.5/16_777_216.0;
            let soft=f64::from(indexed_uniform(rng_seed,key,0,0,0,SOFT_MASK_PURPOSE))<config.train.soft_mask_probability;
            let own=indexed_uniform(rng_seed,key,0,0,0,EXPOSURE_PURPOSE)<0.5;
            let gold=gold_triplets(example,config,&source,&document)?;
            let complete=example.trusted_facts.is_some();
            let survivors=if own{Vec::new()}else{forward_slots(&gold,sampled_level,rng_seed,key)};
            if survivors.len()>max_slots{return Err(format!("forward surviving slots overflow for {}: {} > {max_slots}",example.record.id,survivors.len()));}
            let exposure_source=(own && max_calls>1).then(||source.without_autodiff());
            let mut slots=frame(survivors.len(),exposure_source.as_ref().unwrap_or(&source))?;
            let mut state=MaskedState::revealed(&slots.plan,&slots.domains,&slots.reference,labels,no_relation,
                &survivors.iter().map(|s|Some(GoldTriplet::assignment(&gold[s.fact].alternatives[s.alias]))).collect::<Vec<_>>(),
                &survivors.iter().map(|s|s.reveal).collect::<Vec<_>>())?;
            let mut level=if own{1.0}else{sampled_level};
            let mut call=0;
            if let Some(plain)=exposure_source.as_ref(){
                // Visit a real detached trajectory from the empty state, until its adaptive
                // clock crosses this occurrence's sampled level. Never force births to fit gold.
                let mut trajectory=crate::reverse::TrajectoryState::new(BTreeMap::new())?;
                let mut rng=StdRng::seed_from_u64(key);
                let plain_cache=dre_relations::triplet_head::TripletSourceCache{
                    early_bank:cache.early_bank.without_autodiff(),final_bank:cache.final_bank.without_autodiff(),
                    token_priors:cache.token_priors.clone().map(|p|p.map(|t|t.inner())),
                };
                let plain_relations=relations.clone().inner();
                while call+1<max_calls && level>sampled_level{
                    let pre=detached.step_with_count_inputs(&slots.plan,&slots.slots,&plain_cache,
                        &slots.context,&plain_relations,&slots.domains,&state,&slots.reference,1.0,std::slice::from_ref(&prior))?;
                    metric[M::DetachedPasses as usize]+=1.0;
                    let decision=pre_opening(&pre,&state,level,rng_seed,key,call)?;
                    let births=slot_birth_plan(slots.plan.slot_count(),level,&decision)?;
                    if births.terminal || births.cap_terminal{break;}
                    let next=slots.plan.slot_count()+births.newborn_count;
                    if next==0{break;}
                    if slots.plan.slot_count()>0{
                        let marginals=pre.own_canonical_marginals(&state,&slots.reference)?;
                        state.set_soft_mask(pre.soft_mask(&marginals,&slots.reference));
                    }
                    if births.newborn_count>0{
                        slots=frame(next,plain)?;
                        state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
                    }
                    trajectory.append_births(&births)?;
                    let post=detached.step(&slots.plan,&slots.slots,&plain_cache,&slots.context,
                        &plain_relations,&slots.domains,&state,&slots.reference,
                        config.guidance.decoding_temperature as f32)?;
                    refinement_call(&post,&mut state,&slots.reference,&mut trajectory,&births,
                        config.guidance.dependence_threshold,&mut rng)?;
                    level=births.next_level;call+=1;
                    metric[M::DetachedPasses as usize]+=1.0;
                }
                slots=frame(slots.plan.slot_count(),&source)?;
                state=state.detached_for(device.is_autodiff());
            }
            // Exactly one pre-birth prediction for the decision and count loss. Feedback,
            // discrete decisions and matching are detached; only the selected count NLL
            // differentiates this law, and no post-birth input can change its target.
            let before=slots.plan.slot_count();
            let pre=model.denoiser.step_with_count_inputs(&slots.plan,&slots.slots,&cache,&slots.context,&relations,
                &slots.domains,&state,&slots.reference,1.0,std::slice::from_ref(&prior))?;
            let decision=pre_opening(&pre,&state,level,rng_seed,key,call)?;
            let represented=if own{represented_slots(&state,&gold)?}else{Vec::new()};
            let covered=if own{
                let ids=(0..gold.len()).collect::<Vec<_>>();
                pre_opening_missing_target(&ids,&represented).covered_identities.len()
            }else{survivors.len()};
            let law=&pre.missing_count_laws.as_ref().ok_or("pre-opening pass lacks count law")?[0];
            let (missing,count,beyond_capacity)=match supervised_count(complete,gold.len(),covered,&law.log_probabilities)
                .map_err(|e|format!("{}: {e}",example.record.id))? {
                CountTarget::Unknown=>(None,None,false),
                CountTarget::BeyondCapacity=>(None,None,true),
                CountTarget::Scored{missing,nll}=>(Some(missing),Some(nll),false),
            };
            if soft && before>0 {
                let marginals=pre.own_canonical_marginals(&state,&slots.reference)?;
                let mask=pre.soft_mask(&marginals,&slots.reference);
                #[cfg(test)]
                let mask=if CLOSED_SOFT_INPUT.with(std::cell::Cell::get){mask.with_input_closed()}else{mask};
                state=state.with_soft_mask(mask);
            } else if let Some(previous)=state.soft_mask(){
                let no_feedback=previous.kept(&vec![false;before]);
                state=state.with_soft_mask(no_feedback);
            }
            let births=slot_birth_plan(before,level,&decision)?;
            let births=if call+1==max_calls{births.at_call_cap(&decision)}else{births};
            let at_capacity=before==max_slots&&dre_relations::slot_born::prior_mass_beyond_capacity(
                &prior.total_count_log_masses,law.n_hat,0)?>0.0;
            match trajectory_exit(&births,at_capacity) {
                Some(ExtractionExit::Capacity)=>metric[M::CapacityExits as usize]+=1.0,
                Some(ExtractionExit::NaturalStop)=>metric[M::NaturalStops as usize]+=1.0,
                Some(ExtractionExit::CallCap)=>metric[M::CallCapExits as usize]+=1.0,
                _=>{}
            }
            let after=before+births.newborn_count;
            if births.newborn_count>0 {
                slots=frame(after,&source)?;state=state.expanded(&slots.plan,&slots.domains,&slots.reference)?;
            }
            let absent=absent_sets(example,config,&source,&document,&gold)?;
            let known_negative=!absent.is_empty() && after>0;
            let mut content=Tensor::zeros([1],device);
            let mut byte=Tensor::zeros([1],device);
            let mut matched=0;
            let mut positive_fields=0;
            let mut empty_labels=0;
            let absent_count=absent.len();
            if after>0 {
                let attached=model.denoiser.step(&slots.plan,&slots.slots,&cache,&slots.context,&relations,&slots.domains,
                    &state,&slots.reference,1.0)?;
                // A generated reveal is a prediction to revise, not supplied truth. Keep it
                // in the neural state but don't pin even a wrong prediction in the clean event.
                let condition=if own{supplied_condition(&attached,&state,0)?}else{
                    state.to_chain_evidence(attached.call.documents()).pop().ok_or("missing materialized content chain")?};
                let placed=matched_aliases(&attached,std::slice::from_ref(&condition),0,&gold,&survivors)?;
                matched=placed.iter().flatten().count();
                let target=content_target(&condition,&placed,&gold,absent,complete,no_relation,source.none);
                positive_fields=target.positive_fields;empty_labels=target.empties;
                let variables=positive_fields+empty_labels+usize::from(known_negative);
                if variables>0{
                    let target=std::slice::from_ref(&target.joint);
                    let condition=std::slice::from_ref(&condition);
                    content=if device.is_autodiff(){
                        let (nll,leaves)=attached.call.event_nll_with_flows(target,condition);
                        let reach=attached.call.reach(&[ChainEvidence::hidden(after)],&[1.0]);
                        flow_leaves.push((leaves,reach,variables));nll
                    }else{attached.call.event_nll(target,condition)};
                }
                if !target.byte_points.is_empty(){
                    // Compare nested events under this call's byte evidence, including
                    // supplied pairs, checked negatives and the current soft mask.
                    let mut tokens=target.joint;
                    for &[field,slot,token,_] in &target.byte_points {
                        tokens.fields[slot][field+1]=FieldEvidence::Values(vec![token]);
                    }
                    byte=content.clone()-attached.call.event_nll(&[tokens],std::slice::from_ref(&condition));
                }
                let revealed=host(attached.revealed.clone().inner());
                let strength=attached.soft_mask_strength.as_ref().map(|x|host(x.clone().inner()));
                let entropy=state.soft_mask().map(|x|host(x.entropy.clone().inner()));
                for slot in 0..after{for field in 0..CHAIN_FIELDS{
                    let offset=slot*CHAIN_FIELDS+field;
                    if revealed[offset]>0.5{metric[field_metric_index(0,field)]+=1.0;metric[M::RevealedFields as usize]+=1.0;}
                    else if let (Some(strength),Some(entropy))=(&strength,&entropy) && strength[offset]>0.0{
                        metric[field_metric_index(1,field)]+=1.0;metric[field_metric_index(2,field)]+=strength[offset];
                        metric[field_metric_index(3,field)]+=entropy[offset];
                        metric[entropy_bin_metric_index(usize::from(field>0),entropy[offset])]+=1.0;
                    }
                }}
                metric[M::TransitionGateSquares as usize]+=host(attached.heads.transition_log_gates.inner().powi_scalar(2).sum())[0];
            }
            let count=count.unwrap_or_else(||Tensor::zeros([1],device));
            let nll=content+count.clone();
            let weight=1.0/level.max(INVERSE_MASK_FLOOR);
            let linker=linker_loss(model,&source,examples,std::slice::from_ref(&document))?;
            let values=host(Tensor::cat(vec![nll.clone().inner(),byte.inner(),count.inner(),linker.clone().inner()],0));
            if values.iter().any(|v|!v.is_finite()){return Err(format!("non-finite slot-born objective in {}: {values:?}",example.record.id));}
            loss=loss+(nll*weight+linker)/normalizer;
            let weighted=values[0]*weight as f32;
            let variables=positive_fields+empty_labels+usize::from(known_negative)+usize::from(missing.is_some());
            let duplicates=represented.iter().filter(|s|!s.possible_identities.is_empty()).count().saturating_sub(covered);
            for (field,value) in [(M::Objective,weighted/normalizer as f32),(M::LinkerLoss,values[3]/normalizer as f32),
                (M::TargetVariables,variables as f32),(M::TargetNll,values[0]),(M::WeightedNll,weighted),(M::ByteNll,values[1]),
                (M::CountNll,values[2]),(M::CountTargets,u8::from(missing.is_some()) as f32),(M::MissingTargets,missing.unwrap_or(0) as f32),
                (M::CountOverflows,u8::from(beyond_capacity) as f32),
                (M::Documents,1.0),(M::ExhaustiveDocuments,u8::from(complete) as f32),(M::LabelledFacts,gold.len() as f32),
                (M::AssignedFacts,matched as f32),(M::PreBirthSlots,before as f32),(M::Openings,births.newborn_count as f32),
                (M::OwnDocuments,u8::from(own) as f32),(M::DuplicateSlots,duplicates as f32),(M::SpareSlots,(after-matched) as f32),
                (M::EmptyTargets,empty_labels as f32),(M::AbsentSets,absent_count as f32),(M::NoiseTime,level as f32),
                (M::SoftMaskedDocuments,u8::from(soft && before>0) as f32),
                (M::TargetFields,positive_fields as f32),(M::QueryRows,after as f32)]{metric[field as usize]+=value;}
            if complete{
                for (field,value) in [(M::ExhaustiveTargetVariables,variables as f32),(M::ExhaustiveTargetNll,values[0]),
                    (M::ExhaustiveWeightedNll,weighted),(M::ExhaustiveByteNll,values[1]),(M::ExhaustiveLabelledFacts,gold.len() as f32)]{
                    metric[field as usize]+=value;
                }
            }
            for (field,value) in [1.0,u8::from(soft && before>0) as f32,variables as f32,values[0],weighted,positive_fields as f32,level as f32].into_iter().enumerate(){
                metric[noise_metric_index(level,field)]+=value;
            }
            result.slots+=after;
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
        let grads=loss.backward();
        for (leaves,reach,variables) in flow_leaves{
            accumulate_flows(&mut result.circuit_flows,UpdateFlows::new(leaves.extract(&grads),normalizer,reach,1,variables),
                model.denoiser.chain_circuit.states())?;
        }
        result.gradients=Some(GradientsParams::from_grads(grads,model));
    }
    if let Some(timer)=denoising_phase{result.denoising_wall_seconds=timer.finish().wall_seconds;}
    profile::phase_values("denoising_metrics",&metric);
    result.denoising_metrics=Tensor::from_data(TensorData::new(metric,[JOINT_METRIC_WIDTH]),device);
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
