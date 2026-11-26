//! The gold measurement one query at a time on the full circuit: the reference the batched slot
//! queries are checked against (`extract::tests::gold_measurement_equals_one_query_at_a_time_cpu`).
use super::*;
use dre_relations::chain_circuit::ChainCall;

thread_local! {
    /// Test-only: `GoldLikelihoodRun::measure` runs `one_at_a_time` instead.
    pub(crate) static ONE_AT_A_TIME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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
    for alias in &fact.alternatives {
        let assignment=GoldTriplet::assignment(alias);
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
    let endpoints=GoldTriplet::assignment(&fact.alternatives[alias]).endpoints;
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
    supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
    let documents=step.call.documents();
    let document=documents.iter().position(|document|document.row==row&&document.source_document==0)
        .ok_or("D9 circuit holds no document in the measured row")?;
    let queries=step.hidden.dims()[1];
    let slot_owners=documents[document].slots.iter().map(|&slot|row*queries+slot).collect::<Vec<_>>();
    let slots=slot_owners.len();
    let condition=supplied_condition(step,state,document)?;
    if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
        return Err("D9 supplied mention inventory differs from the extraction law".into());
    }
    let mut evidence=documents.iter().map(|document|ChainEvidence::hidden(document.slots.len())).collect::<Vec<_>>();
    evidence[document]=condition;
    let matched=matched_aliases(step,&evidence,&PlacementMarginals::new(),document,&run.gold,&[])?;
    let mut positions=vec![None;run.gold.len()];
    for (slot,target) in matched.into_iter().enumerate(){if let Some((fact,alias))=target {positions[fact]=Some((slot,alias));}}
    let fixed=run.fixed.get_or_insert_with(||positions.clone());
    let mut row_call=GoldCall{call,slots,decoding_temperature:step.call.temperature(),revealed_fields:slot_owners.iter()
        .map(|&owner|state.revealed_indices()[owner].iter().chain(&state.supplied_indices()[owner]).filter(|x|x.is_some()).count()).sum(),
        ..Default::default()};
    let unit=step.call.untempered();
    let mut empties=Vec::new();
    if slots>0 && !run.gold.is_empty() {
        empties=unit.marginals(&evidence).empty.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
    }
    let soft=state.soft_mask().filter(|mask|!mask.input_closed&&slot_owners.iter().any(|&owner|mask.present[owner]));
    let soft_rows=soft.filter(|_|fixed.iter().any(Option::is_some)).map(|mask|mask.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())).transpose()?;
    for (index,fact) in run.gold.iter().enumerate(){
        let fixed_slot=fixed[index].map(|(slot,_)|slot);
        let rematched_slot=positions[index].map(|(slot,_)|slot);
        let reveal=fixed[index].filter(|(slot,_)|matches!(evidence[document].fields[*slot][0],FieldEvidence::Hidden));
        let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
            let mask=soft?;let owner=slot_owners[slot];
            if !mask.present[owner] || state.revealed_indices()[owner][0].is_some(){return None;}
            let width=mask.relation.dims()[2];let values=&soft_rows.as_ref()?[owner*width..(owner+1)*width];
            let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
            values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
        });
        let score=|slot:usize|score_at(step,&unit,&evidence,document,fact,slot);
        let fixed=fixed_slot.map(score).transpose()?;
        let rematched=if rematched_slot==fixed_slot{fixed.clone()}else{rematched_slot.map(score).transpose()?};
        let decoding_fixed=fixed_slot.map(|slot|score_at(step,&step.call,&evidence,document,fact,slot)).transpose()?;
        if let Some(target)=&fixed {row_call.fixed_assigned+=1;row_call.fixed_log_p_sum+=target.log_p;}
        if let Some(target)=&rematched {row_call.rematched_assigned+=1;row_call.rematched_log_p_sum+=target.log_p;}
        if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row_call.rematched_moved_targets+=1;}
        let empty=fixed_slot.map(|slot|f64::from(empties[slot_owners[slot]]));
        row_call.targets.push(GoldTarget{entity_triple:run.identities[index],fixed,rematched,decoding_fixed,
            fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
            input_soft_relation_argmax,relation_reveal:reveal.map(|(slot,alias)|reveal_curve(&unit,&evidence,document,slot_owners[slot],slot,fact,alias)).transpose()?});
    }
    run.result.calls.push(row_call);
    Ok(())
}
