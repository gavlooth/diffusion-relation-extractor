//! D9 read-only queries on the actual post-birth circuit. Gold facts are placed on a call's
//! slots by training's own-trajectory placement (`placed_facts`: a slot whose shown values agree
//! with a fact keeps one, the others take the uncovered facts in the document's keyed lifetime
//! order); the first frame's slots are held for the fixed-target number and every call's frame
//! is placed again for the re-matched one. The detached cost matching that was training's
//! placement before H120 (`matched_aliases`) is scored beside them. The scored event is the
//! disjoint union of the fact's exact raw-boundary aliases at one real slot, never a law over
//! final lists.
use super::*;
use dre_relations::chain_circuit::{ChainCall, ConditionPass, FieldMarginals, SlotAnswers, SlotQuery, SlotRoleQuery};
use dre_relations::coupled_revision::{RepeatPenalty, WeightedPass};
use dre_relations::field_state::MaskedState;
use dre_relations::pointer::SourcePointerContext;
use dre_relations::triplet::match_triplet_costs;
use dre_relations::triplet_head::TripletStep;

enum DiagnosticLaw {
    Plain(ConditionPass),
    Weighted(WeightedPass),
}

impl DiagnosticLaw {
    fn new(call:&ChainCall,evidence:&[ChainEvidence],repeats:Option<&[RepeatPenalty]>)->Self {
        match repeats.filter(|repeats|repeats.iter().any(|repeat|repeat.strength!=0.0)) {
            Some(repeats)=>Self::Weighted(WeightedPass::new(call,evidence,&[repeats.to_vec()])),
            None=>Self::Plain(call.condition_pass(evidence)),
        }
    }

    fn relation(&self)->Tensor<3> {
        match self {Self::Plain(pass)=>pass.relation_marginals(),Self::Weighted(pass)=>pass.relation_marginals()}
    }

    fn tokens(&self)->FieldMarginals {
        match self {Self::Plain(pass)=>pass.token_marginals(),Self::Weighted(pass)=>pass.token_marginals()}
    }

    fn answers(&self,call:&ChainCall,targets:&[SlotRoleQuery],reveals:&[SlotQuery])->SlotAnswers {
        match self {
            Self::Plain(pass)=>call.role_slot_queries(pass,0,targets,reveals),
            Self::Weighted(pass)=>pass.role_slot_queries(0,targets,reveals),
        }
    }
}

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
    pub decoding_law:&'static str,
    pub decoding_condition:&'static str,
    pub targets:Vec<GoldTarget>,
    pub fixed_assigned:usize,
    /// Share of labelled facts with a live first-frame assignment in this call.
    pub fixed_assignment_coverage:Option<f64>,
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
    /// Source-ordered facts paired with descending order-statistic lifetimes (`creation_order`) and placement key.
    order:Vec<(usize,f64)>,
    key:u64,
    fixed:Option<Vec<Option<(usize,usize)>>>,
    result:DocumentGoldLikelihood,
    /// Circuit queries this run made (H099 part B cost profile).
    pub queries:GoldQueries,
}
/// Circuit queries of a gold measurement: conditioned sweeps, slot evidence of every scored
/// slot, and five laws per relation reveal curve (the
/// first the conditioning marginal's, each later one a slot law). `slot_queries`: the slot log
/// evidences and slot laws (`ChainCall::slot_queries`).
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub(crate) struct GoldQueries {pub calls:usize,pub conditioning:usize,pub score_evaluations:usize,pub reveal_queries:usize,pub slot_queries:usize}

/// Conditional mass of the role-union event at its fixed or matched slot.
fn target_score(joint:f64,log_condition:f64,slot:usize)->Result<TargetScore,String>{
    if joint!=f64::NEG_INFINITY&&!joint.is_finite() {return Err("invalid canonical assignment log mass".into());}
    let log_p=joint-log_condition;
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

/// The slot queries of one fact on one call: indices into the untempered log evidence queries
/// (`fixed`; `rematched` when its slot differs; `cost_matched` when its slot differs from both),
/// into the decoding ones (`decoding`) and into the untempered law queries (`reveal`).
struct FactQueries {fixed:Option<usize>,rematched:Option<usize>,cost_matched:Option<usize>,decoding:Option<usize>,
    reveal:Option<std::ops::Range<usize>>}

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
fn matched_aliases(call:&dre_relations::chain_circuit::ChainCall,queries:usize,evidence:&[ChainEvidence],document:usize,
    gold:&[GoldTriplet],marginals:dre_relations::chain_circuit::FieldMarginals)->Result<Vec<Option<(usize,usize)>>,String>{
    let condition=evidence.get(document).ok_or("placement addresses no chain document")?;
    let slots=condition.fields.len();
    let mut placed=vec![None;slots];
    if slots==0 || gold.is_empty(){return Ok(placed);}
    let row=call.documents()[document].row;
    let read=|tensor:Tensor<3>|{
        let width=tensor.dims()[2];
        (width,host(tensor.slice([row..row+1,0..queries,0..width]).inner()))
    };
    // Width and host values per field.
    let fields=[marginals.relation].into_iter().chain(marginals.endpoints).map(read).collect::<Vec<_>>();
    let chain=&call.documents()[document];
    let query=|slot:usize|chain.slots[slot];
    let mut best=Vec::with_capacity(gold.len());
    let mut costs=Vec::with_capacity(gold.len());
    // One impossible edge costs more than an entire feasible matching, including
    // f64 underflow-floor costs. Omit those edges from the returned assignment.
    let impossible=(1+slots.min(gold.len())) as f64*CHAIN_FIELDS as f64*(-f64::MIN_POSITIVE.ln());
    for fact in gold {
        let mut aliases=Vec::with_capacity(slots);
        let mut row=Vec::with_capacity(slots);
        for slot in 0..slots {
            let cost=|field:usize,value:usize|{
                let (width,p)=&fields[field];
                -f64::from(p[query(slot)*width+value]).max(f64::MIN_POSITIVE).ln()
            };
            let best_role=|role:usize|fact.roles()[role].iter().enumerate()
                .filter(|(_,pair)|allowed_role_pair(condition,slot,role,pair)).map(|(index,pair)|{
                    let [start,end]=ROLE_FIELDS[role];
                    (index,cost(start,pair[0].token)+cost(end,pair[1].token))
                }).min_by(|a,b|a.1.total_cmp(&b.1));
            let candidate=if allows_label(&condition.fields[slot][0],fact.label) {
                best_role(0).zip(best_role(1)).map(|((s,subject),(o,object))|
                    (fact.alias_rank([s,o]),cost(0,fact.label)+subject+object))
            }else{None};
            aliases.push(candidate.map(|(alias,_)|alias));row.push(candidate.map_or(impossible,|(_,cost)|cost));
        }
        best.push(aliases);costs.push(row);
    }
    for (slot,row) in match_triplet_costs(&costs,slots)?.matches {
        placed[slot]=best[row][slot].map(|alias|(row,alias));
    }
    Ok(placed)
}

fn allows_label(evidence:&FieldEvidence,label:usize)->bool {
    match evidence {
        FieldEvidence::Hidden=>true,
        FieldEvidence::Values(values)=>values.contains(&label),
        FieldEvidence::EndpointValues(_)=>false,
    }
}

fn allowed_role_pair(condition:&ChainEvidence,slot:usize,role:usize,pair:&EndpointPair)->bool {
    condition.supplied_endpoint_mentions.as_ref().is_none_or(|mentions|mentions.contains(pair))
        && condition.endpoint_pairs(slot,role).is_none_or(|pairs|pairs.contains(pair))
        && ROLE_FIELDS[role].into_iter().zip(pair).all(|(field,&point)|endpoint_in(&condition.fields[slot][field],point))
}

fn fact_slot_query(slot:usize,fact:&GoldTriplet)->SlotRoleQuery {
    SlotRoleQuery{slot,relation:fact.label,pairs:fact.roles().map(|role|role.to_vec())}
}

impl GoldLikelihoodRun {
    /// The document in physical `row` of `context` (one document per row).
    pub(crate) fn new(config:&RelationExtractorConfig,example:&ProductionExample,context:&SourcePointerContext,row:usize)->Result<Self,String>{
        let doc=Document{example:0,row,document:0,first_token:0};
        let gold=gold_triplets(example,config,context,&doc)?;
        let result=DocumentGoldLikelihood{labelled_facts:gold.len(),exhaustive:example.trusted_facts.is_some(),..Default::default()};
        let key=source_key(example,0,0,PLACEMENT_SEED);
        let order=creation_order(gold.len(),PLACEMENT_SEED,key);
        Ok(Self{gold,order,key,fixed:None,result,queries:GoldQueries::default()})
    }
    /// Measure the document of physical `row` on `step` (a call over any number of rows). Every
    /// fact's queries are slot queries of one condition: one sweep of it per circuit, then all of
    /// them together (`ChainCall::slot_queries`).
    pub(crate) fn measure(&mut self,call:usize,step:&TripletStep,state:&MaskedState,row:usize,supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
        self.measure_paired(None,call,step,state,row,supplied_mentions)
    }

    /// Score one physical frame under both fixed placements with a common conditioned sweep.
    /// The second run carries the same gold inventory with its own first-frame placement.
    pub(crate) fn measure_paired(&mut self,settled:Option<&mut Self>,call:usize,step:&TripletStep,state:&MaskedState,
        row:usize,supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
        self.measure_paired_with_repeats(settled,call,step,state,row,supplied_mentions,None)
    }

    pub(crate) fn measure_paired_with_repeats(&mut self,settled:Option<&mut Self>,call:usize,step:&TripletStep,state:&MaskedState,
        row:usize,supplied_mentions:Option<&[[PointerEndpoint;2]]>,repeats:Option<&[RepeatPenalty]>)->Result<(),String>{
        if settled.as_ref().is_some_and(|run|run.key!=self.key || run.gold!=self.gold) {
            return Err("D9 paired measurements have different labelled facts".into());
        }
        #[cfg(test)]
        if tests::ONE_AT_A_TIME.with(std::cell::Cell::get) {
            tests::one_at_a_time(self,call,step,state,row,supplied_mentions,repeats)?;
            if let Some(run)=settled {tests::one_at_a_time(run,call,step,state,row,supplied_mentions,repeats)?;}
            return Ok(());
        }
        let document=step.call.documents().iter().position(|document|document.row==row&&document.source_document==0)
            .ok_or("D9 circuit holds no document in the measured row")?;
        let chain=step.call.documents_subset(&[document]);
        let queries=step.hidden.dims()[1];
        let slot_owners=chain.documents()[0].slots.iter().map(|&slot|row*queries+slot).collect::<Vec<_>>();
        let slots=slot_owners.len();
        // Leave predictions in the state and apply only supplied observations as hard evidence
        // in these read-only probes.
        let raw=state.to_chain_evidence(chain.documents()).pop()
            .ok_or("D9 circuit holds no document in the measured row")?;
        let condition=supplied_condition(raw.clone(),state,&chain.documents()[0],queries);
        if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
            return Err("D9 supplied mention inventory differs from the extraction law".into());
        }
        let evidence=[condition];
        let own=&evidence[0];
        let owners=row*queries..row*queries+slots;
        if !slot_owners.iter().copied().eq(owners.clone()) {return Err("D9 placement expects the row's slots in creation order".into());}
        let positions=fact_positions(placed_facts(state,owners,&self.gold,&self.order,None,PLACEMENT_SEED,self.key),self.gold.len());
        let measured=slots>0 && !self.gold.is_empty();
        let same_temperature = chain.temperature() == 1.0;
        let unit = if same_temperature { chain.clone() } else { chain.untempered() };
        let weighted = repeats.is_some_and(|repeats| repeats.iter().any(|repeat| repeat.strength != 0.0));
        let actual = if repeats.is_some() { [raw] } else { evidence.clone() };
        let same_law = same_temperature && !weighted && actual == evidence;
        let unit_pass = measured.then(|| DiagnosticLaw::new(&unit, &evidence, None));
        let decoding_pass = (measured && !same_law).then(|| DiagnosticLaw::new(&chain, &actual, repeats));
        let cost_positions=match unit_pass.as_ref() {
            Some(pass)=>{
                // Cost matching remains a supplied-only comparison on the frame.
                let (cost_call, cost_pass) = if same_temperature { (&unit, pass) }
                    else { (&chain, decoding_pass.as_ref().expect("a separate temperature law")) };
                fact_positions(matched_aliases(cost_call,queries,&evidence,0,&self.gold,
                    cost_pass.tokens())?,self.gold.len())
            },
            None=>vec![None;self.gold.len()],
        };
        let mut common=GoldCall{call,slots,decoding_temperature:chain.temperature(),
            decoding_law:if weighted {"coupled_repeat_penalties"} else {"plain"},
            decoding_condition:if repeats.is_some() {"surviving_observations"} else {"supplied_only"},
            revealed_fields:slot_owners.iter()
            .map(|&owner|state.revealed_indices()[owner].iter().chain(&state.supplied_indices()[owner]).filter(|x|x.is_some()).count()).sum(),
            no_relation_label:state.no_relation,..Default::default()};
        let (mut marginal,mut labels)=(Vec::new(),0);
        self.queries.calls+=1;
        if let Some(pass)=&unit_pass {
            self.queries.conditioning+=if same_law {1}else{2};
            let relation=pass.relation();
            labels=relation.dims()[2];
            marginal=relation.slice([row..row+1,0..slots,0..labels]).into_data().convert::<f32>()
                .try_to_vec::<f32>().map_err(|e|e.to_string())?;
            common.first_slot_relation_law=marginal[..labels].to_vec();
        }
        let (mut unit_queries,mut decoding_queries,mut reveal_queries)=(Vec::new(),Vec::new(),Vec::new());
        let (mut unit_groups,mut decoding_groups,mut reveal_groups)=(BTreeMap::new(),BTreeMap::new(),BTreeMap::new());
        let aliases=|queries:&mut Vec<SlotRoleQuery>,groups:&mut BTreeMap<(usize,usize),usize>,fact_index:usize,fact:&GoldTriplet,slot:usize|{
            *groups.entry((fact_index,slot)).or_insert_with(||{
                let query=queries.len();
                queries.push(fact_slot_query(slot,fact));
                query
            })
        };
        let mut plans=Vec::new();
        let mut runs=std::iter::once(self).chain(settled).collect::<Vec<_>>();
        for run in &mut runs {
            let fixed=run.fixed.get_or_insert_with(||positions.clone());
            let mut placements=Vec::with_capacity(run.gold.len());
            for (index,fact) in run.gold.iter().enumerate(){
                let fixed_position=fixed[index].filter(|&(slot,_)|slot<slots);
                let (fixed_slot,rematched_slot)=(fixed_position.map(|(slot,_)|slot),positions[index].map(|(slot,_)|slot));
                let cost_slot=cost_positions[index].map(|(slot,_)|slot);
                let cost_apart=cost_slot!=fixed_slot&&cost_slot!=rematched_slot;
                let reveal=fixed_position.filter(|(slot,_)|matches!(own.fields[*slot][0],FieldEvidence::Hidden));
                let plan=FactQueries{
                    fixed:fixed_slot.map(|slot|aliases(&mut unit_queries,&mut unit_groups,index,fact,slot)),
                    rematched:if rematched_slot==fixed_slot {None} else {
                        rematched_slot.map(|slot|aliases(&mut unit_queries,&mut unit_groups,index,fact,slot))},
                    cost_matched:if cost_apart {cost_slot.map(|slot|aliases(&mut unit_queries,&mut unit_groups,index,fact,slot))} else {None},
                    decoding:if same_law {None}else{
                        fixed_slot.map(|slot|aliases(&mut decoding_queries,&mut decoding_groups,index,fact,slot))
                    },
                    reveal:reveal.map(|(slot,alias)|{
                        std::ops::Range::clone(reveal_groups.entry((index,slot,alias)).or_insert_with(||{
                            let start=reveal_queries.len();
                            let endpoints=fact.assignment(alias).endpoints;
                            let mut fields=own.fields[slot].clone();
                            for k in 1..5 {
                                if matches!(own.fields[slot][k],FieldEvidence::Hidden) {fields[k]=FieldEvidence::EndpointValues(vec![endpoints[k-1]]);}
                                reveal_queries.push(SlotQuery{slot,evidence:fields.clone(),condition:fields.clone()});
                            }
                            start..reveal_queries.len()
                        }))
                    }),
                };
                placements.push((plan,fixed_slot,rematched_slot,cost_slot,reveal));
            }
            plans.push(placements);
        }
        let mut denominators=[0.;2];
        let (mut unit_masses,mut decoding_masses,mut reveal_laws)=(Vec::new(),Vec::new(),Vec::new());
        if let Some(pass)=&unit_pass {
            let counts=&mut runs[0].queries;
            counts.score_evaluations+=unit_queries.len()+decoding_queries.len();
            counts.reveal_queries+=5*reveal_groups.len();
            counts.slot_queries+=unit_queries.len()+decoding_queries.len()+reveal_queries.len();
            let untempered=pass.answers(&unit,&unit_queries,&reveal_queries);
            denominators[0]=untempered.log_condition[0];
            (unit_masses,reveal_laws)=(untempered.log_evidence,untempered.relation);
            if let Some(pass)=&decoding_pass {
                let decoding=pass.answers(&chain,&decoding_queries,&[]);
                denominators[1]=decoding.log_condition[0];
                decoding_masses=decoding.log_evidence;
            }
            if denominators.iter().any(|x|!x.is_finite()){return Err("zero or invalid diagnostic conditioning probability".into());}
        }
        let soft=state.soft_mask().filter(|mask|!mask.input_closed&&slot_owners.iter().any(|&owner|mask.present[owner][0]));
        let has_fixed=plans.iter().flatten().any(|(_,fixed,_,_,_)|fixed.is_some());
        let soft_rows=soft.filter(|_|has_fixed).map(|mask|{
            let [_,slots,labels]=mask.relation.dims();
            mask.relation.clone().slice([row..row+1,0..slots,0..labels]).to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())
        }).transpose()?;
        for (run,placements) in runs.into_iter().zip(plans) {
            let mut row_call=common.clone();
            for (fact,(plan,fixed_slot,rematched_slot,cost_slot,reveal)) in run.gold.iter().zip(placements){
                let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
                    let mask=soft?;let owner=slot_owners[slot];
                    if !mask.present[owner][0] || state.revealed_indices()[owner][0].is_some(){return None;}
                    let width=mask.relation.dims()[2];let column=owner-row*queries;
                    let values=&soft_rows.as_ref()?[column*width..(column+1)*width];
                    let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
                    values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
                });
                let fixed=plan.fixed.zip(fixed_slot).map(|(query,slot)|target_score(unit_masses[query],denominators[0],slot)).transpose()?;
                let rematched=if rematched_slot==fixed_slot {fixed.clone()} else {
                    plan.rematched.zip(rematched_slot).map(|(query,slot)|target_score(unit_masses[query],denominators[0],slot)).transpose()?
                };
                let cost_matched=if cost_slot==fixed_slot {fixed.clone()} else if cost_slot==rematched_slot {rematched.clone()} else {
                    plan.cost_matched.zip(cost_slot).map(|(query,slot)|target_score(unit_masses[query],denominators[0],slot)).transpose()?
                };
                let decoding_fixed=if same_law {fixed.clone()}else{
                    plan.decoding.zip(fixed_slot).map(|(query,slot)|target_score(decoding_masses[query],denominators[1],slot)).transpose()?
                };
                if let Some(target)=&fixed {row_call.fixed_assigned+=1;row_call.fixed_log_p_sum+=target.log_p;}
                if let Some(target)=&rematched {row_call.rematched_assigned+=1;row_call.rematched_log_p_sum+=target.log_p;}
                if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row_call.rematched_moved_targets+=1;}
                if let Some(target)=&cost_matched {row_call.cost_matched_assigned+=1;row_call.cost_matched_log_p_sum+=target.log_p;}
                let empty=fixed_slot.map(|slot|f64::from(marginal[slot*labels+state.no_relation]));
                let relation_reveal=plan.reveal.zip(reveal).map(|(range,(slot,_))|{
                    reveal_curve(&marginal[slot*labels..(slot+1)*labels],&reveal_laws[range],fact.label)
                }).transpose()?;
                row_call.targets.push(GoldTarget{entity_triple:fact.entity_triple,fixed,rematched,cost_matched,decoding_fixed,
                    fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
                    input_soft_relation_argmax,relation_reveal});
            }
            row_call.fixed_assignment_coverage=(!run.gold.is_empty()).then(||row_call.fixed_assigned as f64/run.gold.len() as f64);
            run.result.calls.push(row_call);
        }
        Ok(())
    }
    pub(crate) fn finish(self)->DocumentGoldLikelihood{self.result}
}

#[cfg(test)]
#[path = "production_gold_likelihood_tests.rs"]
pub(crate) mod tests;
