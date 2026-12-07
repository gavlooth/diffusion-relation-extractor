//! The gold measurement one query at a time on the full circuit: the reference the batched slot
//! queries are checked against (`extract::tests::gold_measurement_equals_one_query_at_a_time_cpu`).
use super::*;
use dre_relations::chain_circuit::ChainCall;

thread_local! {
    /// Test-only: `GoldLikelihoodRun::measure` runs `one_at_a_time` instead.
    pub(crate) static ONE_AT_A_TIME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[test]
fn wave5a_gold_diagnostic_keeps_role_pairs_joint_cpu() {
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let [a,b,c,d,e,f]=[point(0,0),point(0,1),point(1,0),point(1,1),point(2,0),point(2,1)];
    let fact=GoldTriplet::new([0,1,1],vec![[a,d],[a,e],[b,d],[b,e],[c,f]],vec![[d,f],[e,f]]);
    let query=fact_slot_query(0,&fact);
    assert_eq!((query.slot,query.relation),(0,fact.label));
    assert_eq!(query.pairs,[vec![[a,d],[b,d],[a,e],[b,e],[c,f]],vec![[d,f],[e,f]]]);
    assert!(!query.pairs[0].contains(&[a,f]));
}

/// Element `index` of a per-document log mass.
fn scalar(tensor:Tensor<1>,index:usize)->Result<f64,String>{
    let values=tensor.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
    values.get(index).map(|&value|f64::from(value)).ok_or_else(||"log mass addresses no chain document".into())
}

/// log P(one alias of `fact` at `slot` | evidence): per alias the whole circuit's event NLL of the
/// alias's fields at that slot, the aliases' probabilities summed.
fn score_at(step:&TripletStep,circuit:&ChainCall,evidence:&[ChainEvidence],document:usize,fact:&GoldTriplet,slot:usize)
    ->Result<TargetScore,String>{
    let mut sum=f64::NEG_INFINITY;
    for alias in 0..fact.alias_count() {
        let assignment=fact.assignment(alias);
        let mut target=evidence.iter().map(|condition|ChainEvidence::hidden(condition.fields.len())).collect::<Vec<_>>();
        target[document].fields[slot][0]=FieldEvidence::Values(vec![assignment.relation]);
        if assignment.relation!=step.no_relation {
            for (field,endpoint) in assignment.endpoints.iter().enumerate() {
                target[document].fields[slot][field+1]=FieldEvidence::EndpointValues(vec![*endpoint]);
            }
        }
        let joint=-scalar(circuit.event_nll(&target,evidence),document)?;
        if joint==f64::NEG_INFINITY {continue;}
        if !joint.is_finite(){return Err("invalid canonical assignment log mass".into());}
        let high=sum.max(joint);
        sum=high+(sum.min(joint)-high).exp().ln_1p();
    }
    Ok(TargetScore{slot,log_p:sum,zero_mass:sum==f64::NEG_INFINITY})
}

/// `owner`: the physical owner of chain position `slot` of `document`. One marginal per point.
fn reveal_curve(circuit:&ChainCall,evidence:&[ChainEvidence],document:usize,owner:usize,slot:usize,fact:&GoldTriplet,alias:usize)->Result<[Reveal;5],String>{
    let endpoints=fact.assignment(alias).endpoints;
    let condition=&evidence[document];
    let mut evidence=evidence.to_vec();
    let mut curve=[Reveal::default();5];
    for (k,point) in curve.iter_mut().enumerate() {
        if k>0 && matches!(condition.fields[slot][k],FieldEvidence::Hidden) {
            evidence[document].fields[slot][k]=FieldEvidence::EndpointValues(vec![endpoints[k-1]]);
        }
        let marginals=circuit.marginals(&evidence);
        let [rows,queries,labels]=marginals.relation.dims();
        let values=marginals.relation.reshape([rows*queries,labels]).slice([owner..owner+1,0..labels]).into_data()
            .convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
        point.normalized_mass=values.iter().map(|&p|f64::from(p)).sum::<f64>();
        point.gold_probability=f64::from(values[fact.label]);
        point.gold_is_unique_maximum=values.iter().enumerate().all(|(i,p)|i==fact.label||*p<values[fact.label]);
        if !point.normalized_mass.is_finite() || !point.gold_probability.is_finite() {return Err("nonfinite fixed-hidden-target reveal query".into());}
    }
    Ok(curve)
}

/// `GoldLikelihoodRun::measure` with every score and reveal point a query of the whole circuit.
pub(crate) fn one_at_a_time(run:&mut GoldLikelihoodRun,call:usize,step:&TripletStep,state:&MaskedState,row:usize,
    supplied_mentions:Option<&[[PointerEndpoint;2]]>,repeats:Option<&[RepeatPenalty]>)->Result<(),String>{
    let documents=step.call.documents();
    let document=documents.iter().position(|document|document.row==row&&document.source_document==0)
        .ok_or("D9 circuit holds no document in the measured row")?;
    let queries=step.hidden.dims()[1];
    let slot_owners=documents[document].slots.iter().map(|&slot|row*queries+slot).collect::<Vec<_>>();
    let slots=slot_owners.len();
    let raw=state.to_chain_evidence(&documents[document..=document]).pop()
        .ok_or("D9 circuit holds no document in the measured row")?;
    let condition=supplied_condition(raw.clone(),state,&documents[document],queries);
    if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
        return Err("D9 supplied mention inventory differs from the extraction law".into());
    }
    let mut evidence=documents.iter().map(|document|ChainEvidence::hidden(document.slots.len())).collect::<Vec<_>>();
    evidence[document]=condition;
    let weighted = repeats.is_some_and(|repeats| repeats.iter().any(|repeat| repeat.strength != 0.0));
    let actual = repeats.map(|_| {
        let chain = step.call.documents_subset(&[document]);
        let law = DiagnosticLaw::new(&chain, &[raw], repeats);
        (chain, law)
    });
    let positions=fact_positions(placed_facts(state,row*queries..row*queries+slots,&run.gold,&run.order,None,PLACEMENT_SEED,run.key),run.gold.len());
    let cost_positions=fact_positions(matched_aliases(&step.call,step.hidden.dims()[1],&evidence,document,&run.gold,
        step.call.marginals(&evidence))?,run.gold.len());
    let fixed=run.fixed.get_or_insert_with(||positions.clone());
    let mut row_call=GoldCall{call,slots,decoding_temperature:step.call.temperature(),
        decoding_law:if weighted {"coupled_repeat_penalties"} else {"plain"},
        decoding_condition:if repeats.is_some() {"surviving_observations"} else {"supplied_only"},
        revealed_fields:slot_owners.iter()
        .map(|&owner|state.revealed_indices()[owner].iter().chain(&state.supplied_indices()[owner]).filter(|x|x.is_some()).count()).sum(),
        no_relation_label:state.no_relation,..Default::default()};
    let unit=step.call.untempered();
    let mut empties=Vec::new();
    if slots>0 && !run.gold.is_empty() {
        let marginals=unit.marginals(&evidence);
        empties=marginals.empty.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
        let [rows,queries,labels]=marginals.relation.dims();
        row_call.first_slot_relation_law=marginals.relation.reshape([rows*queries,labels])
            .slice([slot_owners[0]..slot_owners[0]+1,0..labels]).into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
    }
    let soft=state.soft_mask().filter(|mask|!mask.input_closed&&slot_owners.iter().any(|&owner|mask.present[owner][0]));
    let soft_rows=soft.filter(|_|fixed.iter().any(Option::is_some)).map(|mask|mask.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())).transpose()?;
    for (index,fact) in run.gold.iter().enumerate(){
        let fixed_position=fixed[index].filter(|&(slot,_)|slot<slots);
        let fixed_slot=fixed_position.map(|(slot,_)|slot);
        let rematched_slot=positions[index].map(|(slot,_)|slot);
        let cost_slot=cost_positions[index].map(|(slot,_)|slot);
        let reveal=fixed_position.filter(|(slot,_)|matches!(evidence[document].fields[*slot][0],FieldEvidence::Hidden));
        let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
            let mask=soft?;let owner=slot_owners[slot];
            if !mask.present[owner][0] || state.revealed_indices()[owner][0].is_some(){return None;}
            let width=mask.relation.dims()[2];let values=&soft_rows.as_ref()?[owner*width..(owner+1)*width];
            let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
            values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
        });
        let score=|slot:usize|score_at(step,&unit,&evidence,document,fact,slot);
        let fixed=fixed_slot.map(score).transpose()?;
        let rematched=if rematched_slot==fixed_slot{fixed.clone()}else{rematched_slot.map(score).transpose()?};
        let cost_matched=if cost_slot==fixed_slot{fixed.clone()}else if cost_slot==rematched_slot{rematched.clone()}else{cost_slot.map(score).transpose()?};
        let decoding_fixed = fixed_slot.map(|slot| match &actual {
            Some((chain, law)) => {
                let score = law.answers(chain, &[fact_slot_query(slot, fact)], &[]);
                target_score(score.log_evidence[0], score.log_condition[0], slot)
            }
            None => score_at(step, &step.call, &evidence, document, fact, slot),
        }).transpose()?;
        if let Some(target)=&fixed {row_call.fixed_assigned+=1;row_call.fixed_log_p_sum+=target.log_p;}
        if let Some(target)=&rematched {row_call.rematched_assigned+=1;row_call.rematched_log_p_sum+=target.log_p;}
        if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row_call.rematched_moved_targets+=1;}
        if let Some(target)=&cost_matched {row_call.cost_matched_assigned+=1;row_call.cost_matched_log_p_sum+=target.log_p;}
        let empty=fixed_slot.map(|slot|f64::from(empties[slot_owners[slot]]));
        row_call.targets.push(GoldTarget{entity_triple:fact.entity_triple,fixed,rematched,cost_matched,decoding_fixed,
            fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
            input_soft_relation_argmax,relation_reveal:reveal.map(|(slot,alias)|reveal_curve(&unit,&evidence,document,slot_owners[slot],slot,fact,alias)).transpose()?});
    }
    row_call.fixed_assignment_coverage=(!run.gold.is_empty()).then(||row_call.fixed_assigned as f64/run.gold.len() as f64);
    run.result.calls.push(row_call);
    Ok(())
}

/// D9 since H120: the fixed and re-matched slots are training's own-trajectory placement on the
/// frame under the document's key, the first frame's held for the fixed number, and the
/// cost-matched score stands beside them. Two frames of one tiny head: every slot hidden, then
/// slot 2 showing the fact the first frame put on slot 0.
#[test]
fn wave5a_gold_paired_two_sweeps_match_whole_chain_and_report_coverage_cpu(){
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::cpu();
    device.seed(73);
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let no_relation=2;
    let plan=SlotPlan::queries(&layout.host,&[vec![3]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val()).unwrap();
    let domains=RelationDomains::all(&plan,3,no_relation,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let gold=vec![test_gold([0,1,0], vec![
        RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]},
        RawAlternative{tokens:[0,1,1,1,1],bytes:[0,1,0,1]},
    ]),
        test_gold([1,0,1], vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}])];
    let cache=head.prepare(features.clone(),features,None,&layout);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let key=7;
    let order=creation_order(gold.len(),PLACEMENT_SEED,key);
    let (first,second)=(order[0].0,order[1].0);
    assert_eq!((first,second),(0,1),"H123 source-ordered placement preserves ascending fact order");
    let mut partial=GoldLikelihoodRun{gold:gold.clone(),order:order.clone(),key,fixed:Some(vec![None,Some((1,0))]),
        result:DocumentGoldLikelihood::default(),queries:GoldQueries::default()};
    let mut run=GoldLikelihoodRun{gold:gold.clone(),order,key,fixed:None,
        result:DocumentGoldLikelihood::default(),queries:GoldQueries::default()};
    let hidden=MaskedState::hidden(&plan,&domains,&reference,3,no_relation).unwrap();
    let shown=MaskedState::revealed(&plan,&domains,&reference,3,no_relation,
        &[None,None,Some(gold[first].assignment(0))],&[[false;5],[false;5],[true;5]]).unwrap();
    // A non-unit fixture temperature distinguishes the reference law from the tempered diagnostic.
    let temperature=0.1f32;
    let mut steps=Vec::new();
    for (call,state) in [(1,&hidden),(2,&shown)] {
        let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,state,&reference,temperature).unwrap();
        let before=run.queries.conditioning;
        if call==1 {run.measure(call,&step,state,0,None).unwrap();}
        else {run.measure_paired(Some(&mut partial),call,&step,state,0,None).unwrap();}
        assert_eq!(run.queries.conditioning-before,2,"one conditioned sweep per temperature");
        steps.push((step,state));
    }
    let partial_call=&partial.result.calls[0];
    assert_eq!(partial_call.fixed_assignment_coverage,Some(0.5));
    assert_eq!(partial.queries.conditioning,0,"paired fixed placements use the same passes");
    let calls=run.finish().calls;
    let fixed=|call:&GoldCall|call.targets.iter().map(|target|target.fixed.as_ref().map(|score|score.slot)).collect::<Vec<_>>();
    let rematched=|call:&GoldCall|call.targets.iter().map(|target|target.rematched.as_ref().map(|score|score.slot)).collect::<Vec<_>>();
    // Every slot hidden: slot i takes the fact with the i-th highest lifetime.
    let mut by_lifetime=vec![None;2];
    by_lifetime[first]=Some(0usize);by_lifetime[second]=Some(1);
    assert_eq!((fixed(&calls[0]),rematched(&calls[0])),(by_lifetime.clone(),by_lifetime.clone()));
    // The fact shown on slot 2 is re-matched there and the other takes the first hidden slot; the fixed slots stay.
    let mut on_frame=vec![None;2];
    on_frame[first]=Some(2usize);on_frame[second]=Some(0);
    assert_eq!((fixed(&calls[1]),rematched(&calls[1])),(by_lifetime,on_frame));
    assert_eq!((calls[0].rematched_moved_targets,calls[1].rematched_moved_targets),(0,2));
    for call in &calls {
        assert_eq!(call.fixed_assignment_coverage,Some(1.0));
        assert_eq!((call.fixed_assigned,call.rematched_assigned,call.cost_matched_assigned),(2,2,2));
        assert!(call.rematched_log_p_sum.is_finite()&&call.cost_matched_log_p_sum.is_finite());
        assert!(call.targets.iter().all(|target|target.cost_matched.is_some()));
    }
    // The first slot's whole relation law is saved with its EMPTY entry: it sums to 1 at the f32
    // tolerance of the objective's CPU tests (1e-4), and on the hidden frame the reveal curve's
    // first point of the fact on slot 0 is the law's entry at that fact's relation.
    for call in &calls {
        assert_eq!((call.no_relation_label,call.first_slot_relation_law.len()),(no_relation,3));
        let mass=call.first_slot_relation_law.iter().map(|&p|f64::from(p)).sum::<f64>();
        assert!((mass-1.0).abs()<1e-4,"first-slot relation law sums to {mass}");
    }
    let on_first_slot=&calls[0].targets[first];
    assert_eq!(on_first_slot.fixed.as_ref().map(|score|score.slot),Some(0));
    assert_eq!(on_first_slot.relation_reveal.expect("a hidden slot has its reveal curve")[0].gold_probability,
        f64::from(calls[0].first_slot_relation_law[gold[first].label]));
    for ((step,state),call) in steps.iter().zip(&calls) {
        let doc=&step.call.documents()[0];
        let raw=state.to_chain_evidence(std::slice::from_ref(doc)).pop().expect("single document");
        let evidence=vec![supplied_condition(raw,state,doc,step.hidden.dims()[1])];
        let unit=step.call.untempered();
        for (target,fact) in call.targets.iter().zip(&gold) {
            for (score,circuit) in [(target.fixed.as_ref().unwrap(),&unit),(target.decoding_fixed.as_ref().unwrap(),&step.call)] {
                let expected=score_at(step,circuit,&evidence,0,fact,score.slot).unwrap();
                assert!((score.log_p-expected.log_p).abs()<1e-4);
            }
        }
        // The cost-matched slots are the detached one-to-one cost matching's on this frame.
        let cost_matched=fact_positions(matched_aliases(&step.call,step.hidden.dims()[1],&evidence,0,&gold,
            step.call.marginals(&evidence)).unwrap(),gold.len()).into_iter()
            .map(|position|position.map(|(slot,_)|slot)).collect::<Vec<_>>();
        assert_eq!(call.targets.iter().map(|target|target.cost_matched.as_ref().map(|score|score.slot)).collect::<Vec<_>>(),cost_matched);
        assert!(cost_matched[0].is_some()&&cost_matched[0]!=cost_matched[1],"one slot per fact");
        // The saved law is the untempered one, at the same 1e-4, and differs from the tempered law by more.
        assert_eq!(call.decoding_temperature,temperature);
        let law=&call.first_slot_relation_law;
        let row=|relation:Tensor<3>|relation.into_data().convert::<f32>().to_vec::<f32>().expect("relation law")[..law.len()].to_vec();
        let (untempered,tempered)=(row(step.call.untempered().marginals(&evidence).relation),row(step.call.marginals(&evidence).relation));
        let largest=|other:&[f32]|law.iter().zip(other).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
        assert!(largest(&untempered)<1e-4,"saved law {law:?}, untempered {untempered:?}");
        assert!(largest(&tempered)>1e-4,"saved law {law:?}, tempered {tempered:?}");
    }
    use dre_relations::coupled_revision::{UnitEvent, UnitKind};
    let unit_step = head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&hidden,&reference,1.0).unwrap();
    let mut baseline = GoldLikelihoodRun { gold: gold.clone(), order: creation_order(gold.len(),PLACEMENT_SEED,key),
        key, fixed: None, result: DocumentGoldLikelihood::default(), queries: GoldQueries::default() };
    let mut weighted = GoldLikelihoodRun { gold: gold.clone(), order: baseline.order.clone(), key, fixed: None,
        result: DocumentGoldLikelihood::default(), queries: GoldQueries::default() };
    let repeats = [RepeatPenalty {
        event: UnitEvent { slot: 0, unit: UnitKind::WholeFact, fields: std::array::from_fn(|field| {
            if field == 0 { FieldEvidence::Values(vec![gold[first].label]) } else { FieldEvidence::Hidden }
        }) },
        strength: 1.0,
    }];
    baseline.measure_paired_with_repeats(None,1,&unit_step,&hidden,0,None,Some(&[])).unwrap();
    weighted.measure_paired_with_repeats(None,1,&unit_step,&hidden,0,None,Some(&repeats)).unwrap();
    let (baseline, weighted) = (&baseline.result.calls[0], &weighted.result.calls[0]);
    assert_eq!(weighted.decoding_law, "coupled_repeat_penalties");
    assert_eq!(weighted.decoding_condition, "surviving_observations");
    assert_eq!(weighted.decoding_temperature, 1.0);
    assert_eq!(baseline.fixed_log_p_sum, weighted.fixed_log_p_sum);
    assert_eq!(baseline.cost_matched_log_p_sum, weighted.cost_matched_log_p_sum);
    let before = baseline.targets[first].decoding_fixed.as_ref().unwrap().log_p;
    let after = weighted.targets[first].decoding_fixed.as_ref().unwrap().log_p;
    assert!(after.is_finite() && after < before, "the penalty reduces the repeated gold event");

}
