//! D9 read-only queries on the actual post-birth circuit. Gold facts are placed on a call's
//! slots by training's own-trajectory placement (`placed_facts`: a slot whose shown values agree
//! with a fact keeps one, the others take the uncovered facts in the document's keyed lifetime
//! order); the first frame's slots are held for the fixed-target number and every call's frame
//! is placed again for the re-matched one. The detached cost matching that was training's
//! placement before H120 (`matched_aliases`) is scored beside them. The scored event is the
//! disjoint union of the fact's exact raw-boundary aliases at one real slot, never a law over
//! final lists.
use super::*;
use dre_relations::chain_circuit::SlotQuery;
use dre_relations::field_state::MaskedState;
use dre_relations::pointer::SourcePointerContext;
use dre_relations::triplet::match_triplet_costs;
use dre_relations::triplet_head::TripletStep;

#[derive(Debug,Clone,Serialize)]
pub(crate) struct TargetScore {
    pub slot:usize,
    /// Zero probability serializes as null with `zero_mass=true`; an unborn
    /// slot has no TargetScore at all.
    pub log_p:f64,
    pub zero_mass:bool,
}
#[derive(Debug,Clone,Serialize)]
pub(crate) struct GoldTarget {
    pub entity_triple:[usize;3],
    /// At the slot training's placement gave the fact on the run's first frame, held fixed.
    pub fixed:Option<TargetScore>,
    /// At the slot training's placement gives the fact on this call's frame.
    pub rematched:Option<TargetScore>,
    /// At the slot the detached cost matching gives the fact on this call's frame: the re-matched
    /// number as reports defined it while cost matching was training's placement.
    pub cost_matched:Option<TargetScore>,
    pub decoding_fixed:Option<TargetScore>,
    pub fixed_slot_empty_probability:Option<f64>,
    pub fixed_slot_empty_log_p:Option<f64>,
    /// Fixed held-out relation; reveal only previously unsupplied endpoints,
    /// using the same first-frame token+byte alias at both roles.
    pub relation_reveal:Option<[Reveal;5]>,
    pub input_soft_relation_argmax:Option<usize>,
}
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub(crate) struct Reveal {
    pub gold_probability:f64,
    pub normalized_mass:f64,
    pub gold_is_unique_maximum:bool,
}
#[derive(Debug,Clone,Default,Serialize)]
pub(crate) struct GoldCall {
    pub call:usize,
    pub slots:usize,
    pub revealed_fields:usize,
    pub decoding_temperature:f32,
    pub targets:Vec<GoldTarget>,
    pub fixed_assigned:usize,
    pub fixed_log_p_sum:f64,
    pub rematched_assigned:usize,
    pub rematched_log_p_sum:f64,
    pub rematched_moved_targets:usize,
    pub cost_matched_assigned:usize,
    pub cost_matched_log_p_sum:f64,
    /// The first slot's whole untempered relation law on this call's frame under the supplied
    /// values only, `[label]` with the EMPTY entry at `no_relation_label`; `relation_reveal[0]`
    /// of the fact on that slot is one entry of it. Empty when the call was not measured
    /// (no slot or no labelled fact). H120 reads its distance to the document's label mix.
    pub first_slot_relation_law:Vec<f32>,
    pub no_relation_label:usize,
}
#[derive(Debug,Clone,Default,Serialize)]
pub(crate) struct DocumentGoldLikelihood {
    pub labelled_facts:usize,
    pub exhaustive:bool,
    pub elapsed_ms:f64,
    pub calls:Vec<GoldCall>,
    /// Gold facts placed at the growth-free call (`Extraction::settled_readout`), scored there
    /// and at the terminal call; empty without that call.
    pub settled_calls:Vec<GoldCall>,
}
/// The report's placement draws are keyed by the document alone: `source_key` at step 0 and
/// occurrence 0 under this seed, a stream label and not a tuned value. Every report of a document
/// therefore places its facts by the same lifetime order and alias draws, whatever the checkpoint.
const PLACEMENT_SEED:u64=0;
pub(crate) struct GoldLikelihoodRun {
    gold:Vec<GoldTriplet>,
    /// The document's facts by descending keyed lifetime (`creation_order`) and its placement key.
    order:Vec<(usize,f64)>,
    key:u64,
    identities:Vec<[usize;3]>,
    fixed:Option<Vec<Option<(usize,usize)>>>,
    result:DocumentGoldLikelihood,
    /// Circuit queries this run made (H099 part B cost profile).
    pub queries:GoldQueries,
}
/// Circuit queries of a gold measurement: per call the conditioning (the untempered relation
/// marginal of the condition and the condition's untempered and decoding sweeps), one slot log
/// evidence per alias of every scored slot, and five relation laws per relation reveal curve (the
/// first the conditioning marginal's, each later one a slot law). `slot_queries`: the slot log
/// evidences and slot laws (`ChainCall::slot_queries`).
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub(crate) struct GoldQueries {pub calls:usize,pub conditioning:usize,pub score_evaluations:usize,pub reveal_queries:usize,pub slot_queries:usize}

/// The disjoint union of a fact's aliases at `slot`: their joint log masses summed, less the
/// condition's.
fn union(joints:&[f64],log_condition:f64,slot:usize)->Result<TargetScore,String>{
    let mut sum=f64::NEG_INFINITY;
    for &joint in joints {
        if joint==f64::NEG_INFINITY {continue;}
        if !joint.is_finite(){return Err("invalid canonical assignment log mass".into());}
        let high=sum.max(joint);
        sum=high+(sum.min(joint)-high).exp().ln_1p();
    }
    let log_p=sum-log_condition;
    Ok(TargetScore{slot,log_p,zero_mass:log_p==f64::NEG_INFINITY})
}

/// The relation law at the fixed slot with its alias's endpoints revealed one by one: `first` the
/// condition's law there, `laws` the later points'.
fn reveal_curve(first:&[f32],laws:&[Vec<f64>],label:usize)->Result<[Reveal;5],String>{
    let mut curve=[Reveal::default();5];
    for (k,point) in curve.iter_mut().enumerate() {
        let values=if k==0 {first.iter().map(|&p|f64::from(p)).collect::<Vec<_>>()} else {laws[k-1].clone()};
        // H070's relation marginal includes local EMPTY in the ordinary label axis.
        point.normalized_mass=values.iter().sum::<f64>();
        point.gold_probability=values[label];
        point.gold_is_unique_maximum=values.iter().enumerate().all(|(i,p)|i==label||*p<values[label]);
        if !point.normalized_mass.is_finite() || !point.gold_probability.is_finite() {return Err("nonfinite fixed-hidden-target reveal query".into());}
    }
    Ok(curve)
}

/// The slot queries of one fact on one call: ranges into the untempered log evidence queries
/// (`fixed`; `rematched` when its slot differs; `cost_matched` when its slot differs from both),
/// into the decoding ones (`decoding`) and into the untempered law queries (`reveal`).
struct FactQueries {fixed:Option<std::ops::Range<usize>>,rematched:Option<std::ops::Range<usize>>,
    cost_matched:Option<std::ops::Range<usize>>,decoding:Option<std::ops::Range<usize>>,reveal:Option<std::ops::Range<usize>>}

/// Per fact its slot and alias, from a placement per slot.
fn fact_positions(placed:Vec<Option<(usize,usize)>>,facts:usize)->Vec<Option<(usize,usize)>>{
    let mut positions=vec![None;facts];
    for (slot,target) in placed.into_iter().enumerate(){if let Some((fact,alias))=target {positions[fact]=Some((slot,alias));}}
    positions
}

/// The one-to-one placement of gold facts on a call's slots that training used before H120: the
/// Hungarian assignment of detached marginal-product costs under `evidence`, each fact-slot pair
/// at its cheapest legal alias. The report scores it beside training's current placement so
/// reports saved under it stay comparable (`cost_matched`). The surrogate ranks assignments only;
/// the report scores exact joint events afterwards.
/// `evidence`: one per chain document of the call; `document`: the one placed.
fn matched_aliases(step:&TripletStep,evidence:&[ChainEvidence],document:usize,gold:&[GoldTriplet])->Result<Vec<Option<(usize,usize)>>,String>{
    let condition=evidence.get(document).ok_or("placement addresses no chain document")?;
    let slots=condition.fields.len();
    let mut placed=vec![None;slots];
    if slots==0 || gold.is_empty(){return Ok(placed);}
    let marginals=step.call.marginals(evidence);
    let read=|tensor:Tensor<3>|(tensor.dims()[2],host(tensor.inner()));
    // Width and host values per field.
    let fields=[marginals.relation].into_iter().chain(marginals.endpoints).map(read).collect::<Vec<_>>();
    let chain=&step.call.documents()[document];let queries=step.hidden.dims()[1];
    let owner=|slot:usize|chain.row*queries+chain.slots[slot];
    let mut best=Vec::with_capacity(gold.len());
    let mut costs=Vec::with_capacity(gold.len());
    // One impossible edge costs more than an entire feasible matching, including
    // f64 underflow-floor costs. Omit those edges from the returned assignment.
    let impossible=(1+slots.min(gold.len())) as f64*CHAIN_FIELDS as f64*(-f64::MIN_POSITIVE.ln());
    for fact in gold {
        let mut aliases=Vec::with_capacity(slots);
        let mut row=Vec::with_capacity(slots);
        for slot in 0..slots {
            let candidate=fact.alternatives.iter().enumerate().filter(|(_,alias)|{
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
    for (slot,row) in match_triplet_costs(&costs,slots)?.matches {
        placed[slot]=best[row][slot].map(|alias|(row,alias));
    }
    Ok(placed)
}

impl GoldLikelihoodRun {
    /// The document in physical `row` of `context` (one document per row).
    pub(crate) fn new(config:&RelationExtractorConfig,example:&ProductionExample,context:&SourcePointerContext,row:usize)->Result<Self,String>{
        let doc=Document{example:0,row,document:0,first_token:0};
        let identities=gold_identities(example,config)?;
        let gold=gold_triplets(example,config,context,&doc)?;
        let result=DocumentGoldLikelihood{labelled_facts:gold.len(),exhaustive:example.trusted_facts.is_some(),..Default::default()};
        let key=source_key(example,0,0,PLACEMENT_SEED);
        let order=creation_order(gold.len(),PLACEMENT_SEED,key);
        Ok(Self{gold,order,key,identities,fixed:None,result,queries:GoldQueries::default()})
    }
    /// Measure the document of physical `row` on `step` (a call over any number of rows). Every
    /// fact's queries are slot queries of one condition: one sweep of it per circuit, then all of
    /// them together (`ChainCall::slot_queries`).
    pub(crate) fn measure(&mut self,call:usize,step:&TripletStep,state:&MaskedState,row:usize,supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
        #[cfg(test)]
        if tests::ONE_AT_A_TIME.with(std::cell::Cell::get) {return tests::one_at_a_time(self,call,step,state,row,supplied_mentions);}
        let documents=step.call.documents();
        let document=documents.iter().position(|document|document.row==row&&document.source_document==0)
            .ok_or("D9 circuit holds no document in the measured row")?;
        let queries=step.hidden.dims()[1];
        let slot_owners=documents[document].slots.iter().map(|&slot|row*queries+slot).collect::<Vec<_>>();
        let slots=slot_owners.len();
        // Hold out predicted hard observations for this read-only probe. The
        // actual state already conditions the frame; supplied restrictions stay.
        let condition=supplied_condition(step,state,document)?;
        if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
            return Err("D9 supplied mention inventory differs from the extraction law".into());
        }
        let mut evidence=documents.iter().map(|document|ChainEvidence::hidden(document.slots.len())).collect::<Vec<_>>();
        evidence[document]=condition;
        // Training's own-trajectory placement on this frame: the state's shown values and the
        // document's keyed draws decide, not the model's probabilities.
        let owners=row*queries..row*queries+slots;
        if !slot_owners.iter().copied().eq(owners.clone()) {return Err("D9 placement expects the row's slots in creation order".into());}
        let positions=fact_positions(placed_facts(state,owners,&self.gold,&self.order,None,PLACEMENT_SEED,self.key),self.gold.len());
        let cost_positions=fact_positions(matched_aliases(step,&evidence,document,&self.gold)?,self.gold.len());
        let fixed=self.fixed.get_or_insert_with(||positions.clone());
        let mut row_call=GoldCall{call,slots,decoding_temperature:step.call.temperature(),revealed_fields:slot_owners.iter()
            .map(|&owner|state.revealed_indices()[owner].iter().chain(&state.supplied_indices()[owner]).filter(|x|x.is_some()).count()).sum(),
            no_relation_label:state.no_relation,..Default::default()};
        let unit=step.call.untempered();
        let own=&evidence[document];
        // The untempered relation marginal of the condition `[owner·labels + label]`.
        let (mut marginal,mut labels)=(Vec::new(),0);
        self.queries.calls+=1;
        let measured=slots>0 && !self.gold.is_empty();
        if measured {
            self.queries.conditioning+=3;
            let relation=unit.marginals(&evidence).relation;
            labels=relation.dims()[2];
            marginal=relation.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
            row_call.first_slot_relation_law=marginal[slot_owners[0]*labels..(slot_owners[0]+1)*labels].to_vec();
        }
        let (mut unit_queries,mut decoding_queries,mut reveal_queries)=(Vec::<SlotQuery>::new(),Vec::<SlotQuery>::new(),Vec::<SlotQuery>::new());
        let aliases=|queries:&mut Vec<SlotQuery>,fact:&GoldTriplet,slot:usize|->Result<std::ops::Range<usize>,String>{
            let start=queries.len();
            for alias in &fact.alternatives {queries.push(step.assignment_query(own,slot,GoldTriplet::assignment(alias))?);}
            Ok(start..queries.len())
        };
        let mut plans=Vec::with_capacity(self.gold.len());
        for (index,fact) in self.gold.iter().enumerate(){
            let (fixed_slot,rematched_slot)=(fixed[index].map(|(slot,_)|slot),positions[index].map(|(slot,_)|slot));
            let cost_slot=cost_positions[index].map(|(slot,_)|slot);
            let cost_apart=cost_slot!=fixed_slot&&cost_slot!=rematched_slot;
            let reveal=fixed[index].filter(|(slot,_)|matches!(own.fields[*slot][0],FieldEvidence::Hidden));
            let plan=FactQueries{
                fixed:fixed_slot.map(|slot|aliases(&mut unit_queries,fact,slot)).transpose()?,
                rematched:if rematched_slot==fixed_slot {None} else {rematched_slot.map(|slot|aliases(&mut unit_queries,fact,slot)).transpose()?},
                cost_matched:if cost_apart {cost_slot.map(|slot|aliases(&mut unit_queries,fact,slot)).transpose()?} else {None},
                decoding:fixed_slot.map(|slot|aliases(&mut decoding_queries,fact,slot)).transpose()?,
                // Fixed held-out relation: reveal only previously unsupplied endpoints, one by one.
                reveal:reveal.map(|(slot,alias)|{
                    let start=reveal_queries.len();
                    let endpoints=GoldTriplet::assignment(&fact.alternatives[alias]).endpoints;
                    let mut fields=own.fields[slot].clone();
                    for k in 1..5 {
                        if matches!(own.fields[slot][k],FieldEvidence::Hidden) {fields[k]=FieldEvidence::EndpointValues(vec![endpoints[k-1]]);}
                        reveal_queries.push(SlotQuery{slot,evidence:fields.clone(),condition:fields.clone()});
                    }
                    start..reveal_queries.len()
                }),
            };
            let scored=usize::from(fixed_slot.is_some())*2+usize::from(rematched_slot.is_some()&&rematched_slot!=fixed_slot)
                +usize::from(cost_slot.is_some()&&cost_apart);
            self.queries.score_evaluations+=scored*fact.alternatives.len();
            self.queries.reveal_queries+=if reveal.is_some(){5}else{0};
            plans.push((plan,fixed_slot,rematched_slot,cost_slot,reveal));
        }
        let mut denominators=[0.;2];
        let (mut unit_masses,mut decoding_masses,mut reveal_laws)=(Vec::new(),Vec::new(),Vec::new());
        if measured {
            self.queries.slot_queries+=unit_queries.len()+decoding_queries.len()+reveal_queries.len();
            let untempered=unit.slot_queries(&evidence,document,&unit_queries,&reveal_queries);
            let decoding=step.call.slot_queries(&evidence,document,&decoding_queries,&[]);
            denominators=[untempered.log_condition[document],decoding.log_condition[document]];
            (unit_masses,decoding_masses,reveal_laws)=(untempered.log_evidence,decoding.log_evidence,untempered.relation);
            if denominators.iter().any(|x|!x.is_finite()){return Err("zero or invalid diagnostic conditioning probability".into());}
        }
        let soft=state.soft_mask().filter(|mask|!mask.input_closed&&slot_owners.iter().any(|&owner|mask.present[owner]));
        let soft_rows=soft.filter(|_|fixed.iter().any(Option::is_some)).map(|mask|mask.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())).transpose()?;
        for (index,(fact,(plan,fixed_slot,rematched_slot,cost_slot,reveal))) in self.gold.iter().zip(plans).enumerate(){
            let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
                let mask=soft?;let owner=slot_owners[slot];
                if !mask.present[owner] || state.revealed_indices()[owner][0].is_some(){return None;}
                let width=mask.relation.dims()[2];let values=&soft_rows.as_ref()?[owner*width..(owner+1)*width];
                let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
                values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
            });
            let fixed=plan.fixed.zip(fixed_slot).map(|(range,slot)|union(&unit_masses[range],denominators[0],slot)).transpose()?;
            let rematched=if rematched_slot==fixed_slot {fixed.clone()} else {
                plan.rematched.zip(rematched_slot).map(|(range,slot)|union(&unit_masses[range],denominators[0],slot)).transpose()?
            };
            let cost_matched=if cost_slot==fixed_slot {fixed.clone()} else if cost_slot==rematched_slot {rematched.clone()} else {
                plan.cost_matched.zip(cost_slot).map(|(range,slot)|union(&unit_masses[range],denominators[0],slot)).transpose()?
            };
            let decoding_fixed=plan.decoding.zip(fixed_slot).map(|(range,slot)|union(&decoding_masses[range],denominators[1],slot)).transpose()?;
            if let Some(target)=&fixed {row_call.fixed_assigned+=1;row_call.fixed_log_p_sum+=target.log_p;}
            if let Some(target)=&rematched {row_call.rematched_assigned+=1;row_call.rematched_log_p_sum+=target.log_p;}
            if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row_call.rematched_moved_targets+=1;}
            if let Some(target)=&cost_matched {row_call.cost_matched_assigned+=1;row_call.cost_matched_log_p_sum+=target.log_p;}
            let empty=fixed_slot.map(|slot|f64::from(marginal[slot_owners[slot]*labels+state.no_relation]));
            let relation_reveal=plan.reveal.zip(reveal).map(|(range,(slot,_))|{
                let owner=slot_owners[slot];
                reveal_curve(&marginal[owner*labels..(owner+1)*labels],&reveal_laws[range],fact.label)
            }).transpose()?;
            row_call.targets.push(GoldTarget{entity_triple:self.identities[index],fixed,rematched,cost_matched,decoding_fixed,
                fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
                input_soft_relation_argmax,relation_reveal});
        }
        self.result.calls.push(row_call);
        Ok(())
    }
    pub(crate) fn finish(self)->DocumentGoldLikelihood{self.result}
}

#[cfg(test)]
#[path = "production_gold_likelihood_tests.rs"]
pub(crate) mod tests;
