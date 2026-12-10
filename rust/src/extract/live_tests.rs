//! CPU consumers of the production pressure, byte completion and refinement path.
use super::*;
use dre_relations::chain_circuit::{ByteConditionals,ChainCircuitConfig,HeadOutputs};
use dre_relations::pointer::SourcePointerDocument;
use dre_relations::triplet_head::{MissingCountDistribution};
use dre_relations::slot_born::CountPrior;

fn frame(slots:usize)->(SlotFrame,Device){
    frame_on(slots,Device::cpu())
}

fn frame_on(slots:usize,device:Device)->(SlotFrame,Device){
    let layout=DocumentLayout::one_document_per_row(&[1],1);
    let source_plan=SlotPlan::queries(&layout,&[vec![1]]).unwrap();
    let source=SourcePointerContext::new(&source_plan,Tensor::zeros([1,1,1],&device),&[
        SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2)]}
    ],Tensor::zeros([1],&device)).unwrap();
    let plan=SlotPlan::logical(&layout,&[vec![(0..slots).collect()]]).unwrap();
    let context=source.with_plan(&plan).unwrap();
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],2,0,&device).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    (SlotFrame{slots:plan.tensors(&device),plan,context,domains,reference},device)
}

fn step(frame:&SlotFrame,device:&Device,empty:bool,missing:usize,max_slots:usize)->TripletStep{
    let slots=frame.plan.slots_per_row();
    let classes=frame.context.byte_classes;
    let width=frame.context.none+1;
    let relation=if empty {[0.0,-30.0]}else{[-30.0,0.0]};
    let heads=HeadOutputs{
        relations:Tensor::zeros([2,1],device),
        no_relation:0,
        relation_log_potential:Tensor::from_data(TensorData::new((0..slots).flat_map(|_|relation).collect::<Vec<_>>(),[1,slots,2]),device),
        endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([1,slots,width],device)),
        byte_conditionals:ByteConditionals{queries:Tensor::zeros([4,slots,classes],device),source:Tensor::zeros([1,width,classes],device)},
        initial_log_gates:Tensor::zeros([1,slots,1],device),
        transition_log_gates:Tensor::zeros([1,slots,1,1],device),virtual_evidence:None,
    };
    let circuit=ChainCircuitConfig::new(1).with_states(1).with_gate_groups(1).init(device);
    let call=circuit.call(&frame.context,&heads);
    let mut log_probabilities=vec![f32::NEG_INFINITY;max_slots-slots+1];
    log_probabilities[missing]=0.0;
    TripletStep{heads,call,hidden:Tensor::zeros([1,slots,1],device),revealed:Tensor::zeros([1,slots,CHAIN_FIELDS],device),
        soft_mask_strength:None,missing_count_laws:Some(vec![MissingCountDistribution{row:0,document:0,n_hat:if empty {0}else{slots},
            empty_mass:if empty {slots as f64}else{0.0},filled:if empty {0.0}else{slots as f64},
            max_slots,measures:Default::default(),prior_parameters:Tensor::ones([2],device),
            log_probabilities:Tensor::from_data(TensorData::new(log_probabilities,[max_slots-slots+1]),device)}]),
        own_posterior:None,doc_relays:None,doc_offsets:vec![0],context:frame.context.clone(),no_relation:0,
        document_legal_labels:vec![vec![2]]}
}

/// The pre-opening decision and plan of the only row, an ordinary call of `host`'s state.
fn one_opening(step:&TripletStep,level:f64,seed:u64,key:u64,call:usize,host:&TrajectoryState)->Result<Opening,String>{
    Ok(pre_openings(step,&[OpeningRow{row:0,level,key,call,after_nothing_added:false,has_hidden:host.has_hidden(),at_call_cap:false}],seed)?.remove(0))
}

fn one_prepass(step:&TripletStep,state:&mut MaskedState,reference:&FieldReference,
    host:&mut TrajectoryState,births:&SlotBirthPlan)->Result<coupled::Opening,String>{
    let soft_rows: &[usize] = if host.slots > 0 { &[0] } else { &[] };
    coupled::open(step,state,reference,&mut [PrepassRow {document:0,host,births,revision_key:coupled::revision_seed(701,1)}],None,soft_rows)
}

#[test]
fn wave4b_zero_width_normal_piece_does_not_extend_into_the_next_token() {
    use dre_text::{PieceKind,TokenOffsets};
    use dre_relations::TokenSpan;
    let token=|kind,start,end|TokenOffsets{id:0,kind,normalized:ByteSpan::new(start,end).unwrap(),
        raw:ByteSpan::new(start,end).unwrap(),raw_widened:false};
    let empty=token(PieceKind::Normal,0,0);
    let next=token(PieceKind::Normal,0,1);
    let raw=crate::text::tokens_to_raw(&[empty,next],TokenSpan::new(0,1));
    assert_eq!((raw.start(),raw.end()),(0,0));
    let byte=token(PieceKind::Byte,0,0);
    let owner=token(PieceKind::Byte,0,2);
    let raw=crate::text::tokens_to_raw(&[byte,owner],TokenSpan::new(0,1));
    assert_eq!((raw.start(),raw.end()),(0,2));
}

#[test]
fn circuit_revision_rejects_a_lower_score_and_keeps_the_natural_stop_cpu() {
    let (frame,device)=frame(1);
    let mut state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
    let mut rng=StdRng::seed_from_u64(163);
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    host.append_births(&SlotBirthPlan{first_newborn_id:0,newborn_count:1,next_level:0.5,last:false,cap_terminal:false}).unwrap();
    let relation=FieldRef{slot:0,field:RELATION};
    host.reveal(relation,FieldValue::Empty).unwrap();
    state.reveal(0,RELATION,0).unwrap();
    let pre=step(&frame,&device,true,0,1);
    let births=one_opening(&pre,0.5,3,7,1,&host).unwrap().plan;
    let mut opening=one_prepass(&pre,&mut state,&frame.reference,&mut host,&births).unwrap();
    assert!(opening.reports[0].remasked.is_empty());
    assert_eq!(state.revealed_indices()[0][RELATION],Some(0));
    let keep=dre_relations::triplet_head::KeepNetwork::new(1,false,&device);
    let relations=Tensor::<2>::zeros([2,1],&device);
    let outcome=coupled::refine(&pre,&mut state,&frame.reference,
        &mut [RowCall{document:0,trajectory:0,host:&mut host,births:&births,rng:&mut rng,
            revisions:opening.reports.remove(0)}],&keep,&relations,&BTreeSet::from([0])).unwrap();
    assert_eq!(outcome.outcomes[0].1[0][RELATION],0);
    assert_eq!(trajectory_exit(&births,false),Some(ExtractionExit::NaturalStop));
}

#[test]
fn revision_of_empty_discards_inactive_endpoints_without_filling_unscored_fields_cpu() {
    let (frame,device)=frame(1);
    let mut state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    host.append_births(&SlotBirthPlan{first_newborn_id:0,newborn_count:1,next_level:0.5,last:false,cap_terminal:false}).unwrap();
    for field in 0..CHAIN_FIELDS {
        host.reveal(FieldRef{slot:0,field},FieldValue::Empty).unwrap();
        state.reveal(0,field,if field==RELATION {0} else {frame.reference.inactive_index(0)}).unwrap();
    }
    let pre=step(&frame,&device,false,0,1);
    let births=SlotBirthPlan{first_newborn_id:1,newborn_count:0,next_level:0.25,last:false,cap_terminal:false};
    let opening=one_prepass(&pre,&mut state,&frame.reference,&mut host,&births).unwrap();
    assert_eq!(opening.reports[0].remasked.len(),CHAIN_FIELDS);
    assert_eq!(opening.reports[0].returned_changed,1);
    assert_eq!(state.revealed_indices()[0],[Some(1),None,None,None,None]);
    assert!(host.condition().empty_slots.is_empty());
    assert!(host.condition().inactive_endpoints.is_empty());
    assert_eq!(host.condition().values,BTreeMap::from([(FieldRef{slot:0,field:RELATION},1)]));
}

/// One content call under a fresh keep network, which keeps nothing on an ordinary call.
fn one_call(step:&TripletStep,state:&mut MaskedState,reference:&FieldReference,host:&mut TrajectoryState,births:&SlotBirthPlan,
    rng:&mut StdRng,mut opening:coupled::Opening)->Result<(CallReport,Vec<[usize;CHAIN_FIELDS]>),String>{
    let [_,_,hidden]=step.hidden.dims();
    let keep=dre_relations::triplet_head::KeepNetwork::new(hidden,false,&step.hidden.device());
    let relations=Tensor::<2>::zeros([2,hidden],&step.hidden.device());
    let (report, draw, _) = coupled::refine(step,state,reference,
        &mut [RowCall{document:0,trajectory:0,host,births,rng,revisions:opening.reports.remove(0)}],
        &keep,&relations,&BTreeSet::new())?.outcomes.remove(0);
    Ok((report, draw))
}

#[test]
fn live_extraction_openings_and_later_batch_keep_logical_ids_cpu(){
    let (zero,device)=frame(0);
    let mut state=MaskedState::hidden(&zero.plan,&zero.domains,&zero.reference,2,0).unwrap();
    let mut rng=StdRng::seed_from_u64(700);
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    let initial=step(&zero,&device,false,2,4);
    let opening=one_opening(&initial,1.0,3,7,0,&host).unwrap();
    assert_eq!(opening.decision.openings,1);
    let birth=opening.plan;
    let revisions=one_prepass(&initial,&mut state,&zero.reference,&mut host,&birth).unwrap();
    host.append_births(&birth).unwrap();
    let (one,_)=frame(1);
    state=state.expanded(&one.plan,&one.domains,&one.reference).unwrap();
    let content=step(&one,&device,false,2,4);
    let (report,draw)=one_call(&content,&mut state,&one.reference,&mut host,&birth,&mut rng,revisions).unwrap();
    assert_eq!(draw.len(),1);
    assert!(report.offered>0&&report.committed.is_empty(),"a fresh network sees offers and keeps nothing");
    assert_eq!(one.reference.logical_slot(0),Some(0));
    let opening=one_opening(&content,birth.next_level,3,7,1,&host).unwrap();
    assert_eq!(opening.decision.openings,2,"the second call opens a registered multi-slot batch");
    let birth=opening.plan;
    let revisions=one_prepass(&content,&mut state,&one.reference,&mut host,&birth).unwrap();
    host.append_births(&birth).unwrap();
    let (three,_)=frame(3);
    let old=state.revealed_indices()[0];
    state=state.expanded(&three.plan,&three.domains,&three.reference).unwrap();
    assert_eq!(state.revealed_indices()[0],old);
    assert_eq!(state.revealed_indices()[1..],[[None;CHAIN_FIELDS];2]);
    assert_eq!((0..3).map(|slot|three.reference.logical_slot(slot)).collect::<Vec<_>>(),vec![Some(0),Some(1),Some(2)]);
    let content=step(&three,&device,false,0,4);
    let (_,draw)=one_call(&content,&mut state,&three.reference,&mut host,&birth,&mut rng,revisions).unwrap();
    assert_eq!(draw.len(),3);
}

#[test]
fn live_extraction_local_empty_is_revisable_without_erasing_later_slot_cpu(){
    let (frame,device)=frame(2);
    let mut state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
    // A wrong, previously predicted local EMPTY is an ordinary reachable exposure state.
    let relation=FieldRef{slot:0,field:RELATION};
    let supplied=FieldRef{slot:1,field:1};
    let endpoint=PointerEndpoint{token:0,byte_offset:0};
    let value=frame.reference.canonical_index(1,endpoint).unwrap();
    let mut rng=StdRng::seed_from_u64(701);
    let mut host=TrajectoryState::new(BTreeMap::from([(supplied,FieldValue::Value(value))])).unwrap();
    state=state.with_supplied(&[None,Some(dre_relations::field_state::FieldConstraint{
        values:dre_relations::field_state::FieldAssignment{relation:1,endpoints:[endpoint;4]},
        known:[false,true,false,false,false]})],&frame.reference,&frame.domains).unwrap();
    let content=step(&frame,&device,false,0,4);
    let evidence=state.to_chain_evidence(content.call.documents());
    state.record_call(&content,&content.call.canonical_field_marginals(&evidence,&frame.reference).unwrap(),&[0]);
    host.reveal(relation,FieldValue::Empty).unwrap();
    state.reveal(0,RELATION,0).unwrap();
    let decision=dre_relations::slot_born::OpeningDecision{expected_missing:0.0,expected_f1:1.0,tail_cut:0,
        openings:0,next_level:0.25};
    let birth=slot_birth_plan(2,0.5,&decision,false).unwrap();
    let revisions=one_prepass(&content,&mut state,&frame.reference,&mut host,&birth).unwrap();
    assert_eq!(revisions.reports[0].remasked,[relation]);
    assert_eq!(state.revealed_indices()[0][RELATION],Some(1));
    assert!(host.condition().empty_slots.is_empty());
    assert!(state.soft_mask().is_some());
    let (report,draw)=one_call(&content,&mut state,&frame.reference,&mut host,&birth,&mut rng,revisions).unwrap();
    assert_eq!(report.remasked,[relation]);
    assert_eq!(draw.len(),2,"local EMPTY never removes a later slot");
    assert_eq!(draw[0][RELATION],1,"the current content draw can reopen the same logical slot");
    assert_eq!(state.supplied_indices()[1][1],Some(value));
    assert_eq!(host.condition().values.get(&supplied),Some(&value));
}

#[test]
fn live_extraction_natural_empty_is_a_readout_but_timeout_has_no_prediction_cpu(){
    let (zero,device)=frame(0);
    let mut state=MaskedState::hidden(&zero.plan,&zero.domains,&zero.reference,2,0).unwrap();
    let step=step(&zero,&device,true,0,4);
    let mut rng=StdRng::seed_from_u64(702);
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    let opening=one_opening(&step,1.0,3,7,0,&host).unwrap();
    assert!(opening.plan.last&&opening.decision.openings==0,"no slot and no hidden field: the last call");
    let birth=opening.plan;
    let revisions=one_prepass(&step,&mut state,&zero.reference,&mut host,&birth).unwrap();
    host.append_births(&birth).unwrap();
    let (_,draw)=one_call(&step,&mut state,&zero.reference,&mut host,&birth,&mut rng,revisions).unwrap();
    assert!(draw.is_empty());
    let source=SourceText::new("ab");
    let inventory=terminal::inventory(Vec::new(),OutputDiagnostics::default());
    let (output,reports)=terminal::output("empty",&source,&["EMPTY".into(),"R".into()],&inventory,&[],&[],None).unwrap();
    assert!(output.relations.is_empty()&&reports.is_empty());
    assert_eq!(output.relations.len(),0,"a completed empty legal readout predicts zero facts");
    let expired=ExtractionLimits{max_slots:4,max_calls:320,deadline:Some(Instant::now())};
    match expired.before_readout() {
        Err(ExtractError::NoReadout{reason,refinement,elapsed_ms})=>{
            assert_eq!(reason,ExtractionExit::Deadline);
            assert_eq!(refinement.documents,1);
            assert!(refinement.steps.is_empty());
            assert_eq!(elapsed_ms,0.0);
        },
        result=>panic!("timeout before the first legal readout must have no prediction: {result:?}"),
    }
}

/// The traced decision of a one-row step, as extraction takes it for that row (no hidden field).
#[allow(clippy::too_many_arguments)]
fn row_opening(step:&TripletStep,state:&MaskedState,level:f64,seed:u64,key:u64,call:usize,total_prior:Option<&CountPrior>,at_call_cap:bool)
    ->Result<(Opening,Option<steps::OpeningTrace>),String>{
    let laws=step.missing_count_laws.as_ref().ok_or("pre-opening call has no normalized missing-count law")?;
    let [law]=laws.as_slice() else {return Err("one row's pressure measures exactly one document".into());};
    let [content_change]=step.content_changes(state)?[..] else {return Err("one row's pressure measures exactly one document".into());};
    let row=OpeningRow{row:0,level,key,call,after_nothing_added:false,has_hidden:false,at_call_cap};
    opening_pressure(law,&count_logs(laws)?[0],state.owners(),&row,seed,total_prior.map(|prior|(prior,content_change)),Instant::now())
}

/// On identical rows the decision and plan training reads (detached exposure and the attached
/// pass, both through `pre_openings`) are extraction's (`opening_pressure` with its trace), and the
/// call is the last exactly when the previous ordinary call added nothing, or when the count law
/// opens no slot and no eligible field is hidden.
#[test]
fn detached_attached_and_extraction_decisions_agree_on_identical_rows_and_the_stop_follows_the_rule_cpu(){
    let (two,device)=frame(2);
    let state=MaskedState::hidden(&two.plan,&two.domains,&two.reference,2,0).unwrap();
    let prior=CountPrior{mean:24.5,dispersion:3.9};
    // One slot is left: a law that opens it, and a law that opens nothing.
    let (opening_step,quiet_step)=(step(&two,&device,false,1,3),step(&two,&device,false,0,3));
    for (settled,opens) in [(&opening_step,true),(&quiet_step,false)] {
        let laws=settled.missing_count_laws.as_ref().unwrap();
        let [content_change]=settled.content_changes(&state).unwrap()[..] else {panic!("one row")};
        for (after_nothing_added,has_hidden) in [(false,false),(false,true),(true,false),(true,true)] {
            let row=OpeningRow{row:0,level:0.5,key:7,call:1,after_nothing_added,has_hidden,at_call_cap:false};
            let training=pre_openings(settled,&[row],3).unwrap().remove(0);
            let row=OpeningRow{row:0,level:0.5,key:7,call:1,after_nothing_added,has_hidden,at_call_cap:false};
            let (extraction,_)=opening_pressure(&laws[0],&count_logs(laws).unwrap()[0],2,&row,3,Some((&prior,content_change)),Instant::now()).unwrap();
            assert_eq!((training.decision,training.plan),(extraction.decision,extraction.plan),"one decision on identical rows");
            assert_eq!(training.decision.openings>0,opens);
            let last=after_nothing_added||!opens&&!has_hidden;
            assert_eq!(training.plan.last,last,"after_nothing_added {after_nothing_added}, has_hidden {has_hidden}, opens {opens}");
            assert_eq!(training.plan.newborn_count,if last {0} else {training.decision.openings},"a last call opens no slot");
            assert!(!training.plan.cap_terminal);
        }
    }
}

#[test]
fn live_extraction_cap_records_executed_batches_not_natural_stop_cpu(){
    let (zero,device)=frame(0);
    let state=MaskedState::hidden(&zero.plan,&zero.domains,&zero.reference,2,0).unwrap();
    let learned=step(&zero,&device,false,3,4);
    let prior=CountPrior{mean:24.5,dispersion:3.9};
    let (opening,trace)=row_opening(&learned,&state,1.0,3,7,0,Some(&prior),true).unwrap();
    let trace=trace.unwrap();
    assert_eq!(opening.decision.openings,1,"ordinary pressure would double from zero");
    assert!(trace.at_call_cap&&trace.last&&opening.plan.cap_terminal);
    assert_eq!(trace.tail_cut,3);
    assert_eq!(trace.executed_openings,3,"the registered cap call opens the whole optimal cut");
    assert_eq!(trace.prior_executed_openings,trace.prior_tail_cut,"the baseline's counterfactual at the cap opens its whole cut too");
    assert_eq!(trace.executed_next_level,trace.next_level,"the cap leaves the level clock as it is");
    assert_eq!(trajectory_exit(&opening.plan,false),Some(ExtractionExit::CallCap));
    assert!((trace.probabilities.iter().sum::<f64>()-1.0).abs()<1e-12);
}

/// Full slots leave the count law only zero missing. The trace says so, and a trajectory that
/// met the ceiling while the prior still held mass beyond it ends for capacity, not the call cap.
#[test]
fn live_extraction_full_slots_with_prior_mass_beyond_end_for_capacity_cpu(){
    let (two,device)=frame(2);
    let state=MaskedState::hidden(&two.plan,&two.domains,&two.reference,2,0).unwrap();
    let full=step(&two,&device,true,0,2);
    let prior=CountPrior{mean:24.5,dispersion:3.9};
    let (opening,trace)=row_opening(&full,&state,0.5,3,7,4,Some(&prior),true).unwrap();
    let (decision,trace)=(opening.decision,trace.unwrap());
    assert_eq!((decision.openings,trace.probabilities.len()),(0,1));
    assert!(trace.capacity_reached);
    let beyond=1.0-(1.0-0.5*prior.ratio()).powf(prior.dispersion);
    assert!((trace.prior_mass_beyond_capacity-beyond).abs()<1e-12,"P(m > 0 | n = 0, t = 1/2) of the posterior");
    let births=opening.plan;
    assert_eq!(trajectory_exit(&births,true),Some(ExtractionExit::Capacity));
    assert_ne!(trajectory_exit(&births,false),Some(ExtractionExit::Capacity));
    let ordinary=slot_birth_plan(2,0.5,&decision,false).unwrap();
    assert_eq!(trajectory_exit(&ordinary,true),None,"an ordinary call ends nothing, even at capacity");
    let exits=[Some(ExtractionExit::CallCap),Some(ExtractionExit::Capacity),Some(ExtractionExit::NaturalStop)];
    assert_eq!(document_termination(exits.iter().copied()),ExtractionExit::Capacity);
    assert_eq!(document_termination([exits[0],exits[2]].into_iter()),ExtractionExit::CallCap);
    assert_eq!(document_termination([exits[2]].into_iter()),ExtractionExit::NaturalStop);
    let (_,certain)=row_opening(&full,&state,0.5,3,7,4,Some(&CountPrior{mean:0.0,dispersion:1.0}),false).unwrap();
    assert_eq!(certain.unwrap().prior_mass_beyond_capacity,0.0,"no prior mass beyond the ceiling, no capacity exit");
}

/// Trajectory zero opens at calls 1-2, rests at 3-4, opens again at 5, rests from 6 and then
/// stops: the anchor is call 6, not call 3, and survives the calls after trajectory zero stopped.
#[test]
fn growth_free_anchor_is_the_first_call_of_the_last_run_without_births_cpu(){
    let mut anchor=None;
    for (call,zero_growth) in [Some(false),Some(false),Some(true),Some(true),Some(false),Some(true),Some(true),None,None].into_iter().enumerate(){
        growth_free(&mut anchor,zero_growth,||call+1);
        if call==3 {assert_eq!(anchor,Some(3));}
    }
    assert_eq!(anchor,Some(6));
    let mut growing=None;
    for zero_growth in [Some(true),Some(false),None] {growth_free(&mut growing,zero_growth,||1);}
    assert_eq!(growing,None,"a last call that still opened slots leaves no growth-free call");
}

#[test]
fn count_inputs_use_fact_probabilities_on_both_sides_of_half_cpu() {
    use dre_relations::count_features::{CountContext,count_scalars,state_measures};
    let (frame,_)=frame(3);
    let state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
    let measures=state_measures(&state,&[0,1,2],&[0.75,0.5,0.25],None);
    assert_eq!((measures.answer_expected,measures.occupancy_variance),(1.5,0.625));
    let previous=state_measures(&state,&[0,1,2],&[0.75,0.625,0.25],None);
    let change=measures.minus(previous);
    let scalars=count_scalars(&measures,&change,&CountContext::default());
    assert_eq!(scalars[0],7.0/12.0);
    assert_eq!(scalars[2],0.5);
    assert_eq!(scalars[13],0.125_f64.ln_1p() as f32);
}

/// H095: the host cost of the count network's state inputs (`count_features::state_measures` and
/// `count_scalars`) at a 256-slot row (the operational ceiling) with half the slots fully revealed;
/// printed as one JSON line, and far below a pass.
#[test]
fn count_state_features_cost_at_256_slots_cpu(){
    use dre_relations::count_features::{CountContext,count_scalars,state_measures};
    let (frame,_)=frame(256);
    let mut state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
    for owner in (0..256).step_by(2) {
        state.reveal(owner,0,0).unwrap();
        for field in 1..CHAIN_FIELDS {state.reveal(owner,field,frame.reference.inactive_index(owner)).unwrap();}
    }
    let owners=(0..256).collect::<Vec<_>>();
    let mut rng=StdRng::seed_from_u64(3);
    let empty=(0..256).map(|_|rng.random::<f32>()).collect::<Vec<_>>();
    let previous=state_measures(&state,&owners[..200],&empty[..200],None);
    let repeats=2000;
    let started=Instant::now();
    let mut total=0.0f32;
    for call in 0..repeats {
        let measures=state_measures(&state,&owners,&empty,Some(&previous));
        let context=CountContext{level:0.5,call,previous:Some(previous),..CountContext::default()};
        total+=count_scalars(&measures,&measures.minus(previous),&context).iter().sum::<f32>();
    }
    let seconds=started.elapsed().as_secs_f64()/f64::from(repeats as u32);
    let measures=state_measures(&state,&owners,&empty,Some(&previous));
    assert_eq!((measures.resolved,measures.unresolved,measures.opened),(128.0,128.0,56.0));
    eprintln!("{}",serde_json::json!({"kind":"count_feature_cost","slots":256,"resolved":128,"seconds_per_state":seconds,"checksum":total}));
    assert!(seconds<1e-3,"{seconds} s per state");
}

/// The last call by the stop is reported as NaturalStop for the trajectory and the document;
/// capacity and the call cap come first; there is no other exit label.
#[test]
fn the_stop_is_the_natural_stop_and_capacity_and_cap_come_first_cpu(){
    let none=MissingCountLaw::from_log_masses(&[0.0,f64::NEG_INFINITY],0,1,None).unwrap();
    let decision=opening_decision(&none,0,0,1,0.5).unwrap();
    let last=slot_birth_plan(0,0.5,&decision,true).unwrap();
    let go_on=slot_birth_plan(0,0.5,&decision,false).unwrap();
    assert!(last.last&&!go_on.last);
    assert_eq!(trajectory_exit(&last,false),Some(ExtractionExit::NaturalStop));
    assert_eq!(trajectory_exit(&last,true),Some(ExtractionExit::Capacity));
    assert_eq!(trajectory_exit(&go_on,false),None);
    let one=MissingCountLaw::from_log_masses(&[f64::NEG_INFINITY,0.0],0,1,None).unwrap();
    let open=opening_decision(&one,0,0,1,0.5).unwrap();
    let capped=slot_birth_plan(0,0.5,&open,false).unwrap().at_call_cap(&open);
    assert!(capped.cap_terminal&&capped.newborn_count==1,"a cap call with newborns opens its cut and ends");
    assert_eq!(trajectory_exit(&capped,false),Some(ExtractionExit::CallCap));
    let exits=[Some(ExtractionExit::NaturalStop),Some(ExtractionExit::CallCap)];
    assert_eq!(document_termination(exits.iter().copied()),ExtractionExit::CallCap);
    assert_eq!(document_termination([exits[0]].into_iter()),ExtractionExit::NaturalStop);
    assert_eq!(serde_json::to_value(ExtractionExit::NaturalStop).unwrap(),serde_json::json!("natural_stop"));
}

/// A keep network that reads its states and inputs: random output weights, so the logits take both signs.
fn reading_keep(hidden:usize,device:&Device)->dre_relations::triplet_head::KeepNetwork {
    use burn::tensor::Distribution;
    device.seed(31);
    let mut keep=dre_relations::triplet_head::KeepNetwork::new(hidden,false,device);
    keep.decision_output.weight=keep.decision_output.weight.map(|weight|weight.random_like(Distribution::Normal(0.0,1.0)));
    keep
}

/// The keep state belongs to a slot of one trajectory and reaches only the keep decision: two
/// different states of the same slot change its keep logits, and leave the circuit's joint draw
/// and its scores unchanged.
#[test]
fn the_keep_state_changes_field_logits_and_nothing_the_circuit_draws_cpu() {
    use dre_relations::triplet_head::KEEP_WIDTH;
    let (frame,device)=frame(2);
    let pre=step(&frame,&device,false,0,2);
    let keep=reading_keep(1,&device);
    let relations=Tensor::<2>::zeros([2,1],&device);
    let run=|state:f32|{
        let mut masked=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,2,0).unwrap();
        let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
        host.append_births(&SlotBirthPlan{first_newborn_id:0,newborn_count:2,next_level:0.5,last:false,cap_terminal:false}).unwrap();
        host.keep.set(0,vec![state;KEEP_WIDTH].into(),[0.0;CHAIN_FIELDS]);
        let births=SlotBirthPlan{first_newborn_id:2,newborn_count:0,next_level:0.25,last:false,cap_terminal:false};
        let opening=one_prepass(&pre,&mut masked,&frame.reference,&mut host,&births).unwrap();
        let mut rng=StdRng::seed_from_u64(9);
        let mut draws=coupled::refine(&pre,&mut masked,&frame.reference,
            &mut [RowCall{document:0,trajectory:0,host:&mut host,births:&births,rng:&mut rng,revisions:opening.reports[0].clone()}],
            &keep,&relations,&BTreeSet::new()).unwrap();
        let logits=draws.keep.take().expect("an ordinary call reads the keep network").slots.iter().map(|slot|slot.logits).collect::<Vec<_>>();
        let (_,draw,scores)=draws.outcomes.remove(0);
        (draw,scores,logits,host.keep.state(0).map(<[f32]>::to_vec))
    };
    let (draw_a,scores_a,logits_a,stored_a)=run(0.7);
    let (draw_b,scores_b,logits_b,stored_b)=run(-0.9);
    assert_eq!(draw_a,draw_b,"the joint draw does not read the keep state");
    assert_eq!(scores_a,scores_b,"the circuit's scores do not read the keep state");
    assert_ne!(logits_a,logits_b,"the keep decision reads its state");
    assert_ne!(stored_a,stored_b,"the call updates the slot's state from the state it read");
}

/// A slot reads the state its previous call stored; a slot born since starts from the learned
/// initial vector; the states are stored by slot, whatever rows the call holds.
#[test]
fn a_slot_reads_the_state_its_previous_call_stored_and_a_newborn_the_initial_vector_cpu() {
    let (zero,device)=frame(0);
    let mut state=MaskedState::hidden(&zero.plan,&zero.domains,&zero.reference,2,0).unwrap();
    let mut rng=StdRng::seed_from_u64(702);
    let mut host=TrajectoryState::new(BTreeMap::new()).unwrap();
    let keep=reading_keep(1,&device);
    let relations=Tensor::<2>::zeros([2,1],&device);
    let initial=step(&zero,&device,false,2,4);
    let birth=one_opening(&initial,1.0,3,7,0,&host).unwrap().plan;
    let revisions=one_prepass(&initial,&mut state,&zero.reference,&mut host,&birth).unwrap();
    host.append_births(&birth).unwrap();
    let (one,_)=frame(1);
    state=state.expanded(&one.plan,&one.domains,&one.reference).unwrap();
    let content=step(&one,&device,false,2,4);
    let first=coupled::refine(&content,&mut state,&one.reference,
        &mut [RowCall{document:0,trajectory:0,host:&mut host,births:&birth,rng:&mut rng,revisions:revisions.reports[0].clone()}],
        &keep,&relations,&BTreeSet::new()).unwrap();
    assert_eq!(first.keep.expect("the first call reads the keep network").slots.len(),1);
    let stored=host.keep.state(0).expect("the slot's state is stored").to_vec();
    let opening=one_opening(&content,birth.next_level,3,7,1,&host).unwrap();
    assert_eq!(opening.decision.openings,2,"the second call opens two slots");
    let birth=opening.plan;
    let revisions=one_prepass(&content,&mut state,&one.reference,&mut host,&birth).unwrap();
    host.append_births(&birth).unwrap();
    let (three,_)=frame(3);
    state=state.expanded(&three.plan,&three.domains,&three.reference).unwrap();
    let content=step(&three,&device,false,0,4);
    let second=coupled::refine(&content,&mut state,&three.reference,
        &mut [RowCall{document:0,trajectory:0,host:&mut host,births:&birth,rng:&mut rng,revisions:revisions.reports[0].clone()}],
        &keep,&relations,&BTreeSet::new()).unwrap();
    let call=second.keep.expect("the second call reads the keep network");
    let previous=call.slots.iter().map(|slot|(slot.slot==0).then_some(stored.as_slice())).collect::<Vec<_>>();
    assert!(call.slots.iter().any(|slot|slot.slot==0)&&call.slots.iter().any(|slot|slot.slot>0),"the old slot and the newborns are read");
    let state_before=keep.previous_states(&previous);
    let replay=keep.step(call.inputs.clone(),state_before.clone(),&vec![0;previous.len()]);
    let expected=replay.logits.clone().into_data().try_to_vec_as::<f32>().unwrap();
    for (slot,logits) in call.slots.iter().zip(expected.chunks_exact(CHAIN_FIELDS)) {
        for (field,logit) in slot.logits.iter().enumerate() {
            if let Some(logit)=logit {assert!((logit-logits[field]).abs()<1e-5,"slot {} field {field}: {logit} against {}",slot.slot,logits[field]);}
        }
    }
    let rows=Tensor::<1,Int>::from_data(TensorData::new((0..previous.len() as i32).collect::<Vec<_>>(),[previous.len()]),&device);
    let replayed=replay.store_states(state_before,rows).into_data().try_to_vec_as::<f32>().unwrap();
    for (slot,state) in call.slots.iter().zip(replayed.chunks_exact(dre_relations::triplet_head::KEEP_WIDTH)) {
        assert_eq!(host.keep.state(slot.slot).unwrap(),state,"slot {} stores the replayed state",slot.slot);
    }
    assert_ne!(host.keep.state(0).unwrap(),stored.as_slice(),"the old slot's state is updated");
    assert!(host.keep.state(1).is_some()&&host.keep.state(2).is_some(),"the newborns store theirs");
}
