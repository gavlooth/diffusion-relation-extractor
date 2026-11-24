//! Score the frozen, label-free pre-opening trace after extraction. Neither the
//! reference matching nor the zero-residual counterfactual can change a draw.
use dre_relations::slot_born::{pre_opening_missing_target,SlotTargetState,TargetSlot};
use rand::{Rng,SeedableRng,rngs::StdRng};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::RefinementDiagnostics,train::production_data::ProductionExample};
use super::{diffusion::DiffusionDocument,modes::{exact_entity_matches,percentile}};

#[derive(Debug,Clone,Serialize,Deserialize)]
pub(super) struct PressureScore {
    pub call:usize,pub trajectory:usize,pub missing:Option<usize>,pub prior_rps:Option<f64>,pub trained_rps:Option<f64>,
    pub changed_batch:bool,pub multi_slot_birth:bool,pub natural_stop:bool,pub changed_natural_stop:bool,
}

/// K=0 has no CDF thresholds. An impossible target is a failed measurement,
/// never clipped to the largest value the caller could afford.
fn rps(probabilities:&[f64],capacity:usize,missing:usize)->Result<f64,String>{
    if missing>capacity{return Err(format!("pre-opening count overflow: {missing} missing, {capacity} slots available"));}
    if probabilities.len()!=capacity+1{return Err("pressure support differs from remaining capacity".into());}
    if capacity==0{return Ok(0.);}
    let mut cdf=0.;let mut sum=0.;
    for (k,p) in probabilities[..capacity].iter().enumerate(){cdf+=p;sum+=(cdf-if missing<=k{1.}else{0.}).powi(2);}
    Ok(sum/capacity as f64)
}

pub(super) fn score(example:&ProductionExample,refinement:&RefinementDiagnostics,config:&RelationExtractorConfig)->Result<Vec<PressureScore>,String>{
    let mut rows=Vec::new();
    for step in &refinement.steps {for trace in &step.pressure {
        let remaining=trace.max_slots.checked_sub(trace.existing_slots).ok_or("pre-opening trace exceeds memory ceiling")?;
        let missing=if let Some(references)=example.trusted_facts.as_ref(){
            let mut slots=Vec::with_capacity(trace.represented_facts.len());
            for (subject,predicate,object) in &trace.represented_facts {
                let label=crate::schema_domain::native_label_index(config,&example.output_schema,predicate)?;
                let subjects=exact_entity_matches(&example.record,std::iter::once((subject[0],subject[1])));
                let objects=exact_entity_matches(&example.record,std::iter::once((object[0],object[1])));
                let possible_identities=subjects.iter().flat_map(|&s|objects.iter().map(move |&o|[s,o,label])).collect();
                slots.push(TargetSlot{born_before_decision:true,state:SlotTargetState::Fact,possible_identities});
            }
            Some(pre_opening_missing_target(references,&slots).missing_count)
        }else{None};
        let prior_rps=missing.map(|m|rps(&trace.prior_probabilities,remaining,m)).transpose()?;
        let trained_rps=missing.map(|m|rps(&trace.probabilities,remaining,m)).transpose()?;
        let natural_stop=trace.kind=="NaturalStop"&&remaining>0;
        rows.push(PressureScore{call:step.step,trajectory:trace.trajectory,missing,prior_rps,trained_rps,
            changed_batch:trace.prior_executed_openings!=trace.executed_openings,multi_slot_birth:trace.executed_openings>1,
            natural_stop,changed_natural_stop:natural_stop&&!trace.at_call_cap&&trace.prior_kind!="NaturalStop"});
    }}
    Ok(rows)
}

pub(super) fn report(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64)->Value{
    let mut groups=Vec::with_capacity(clusters.len());
    let (mut states,mut zero,mut positive,mut changed,mut multi,mut changed_zero_stop,mut stopped_missing)=(0,0,0,0,0,0,0);
    for cluster in clusters {
        let (mut sum,mut documents)=([0.;2],0usize);
        for document in cluster {
            let (mut totals,mut n)=([0.;2],0usize);
            for row in &document.pressure {
                states+=1;changed+=usize::from(row.changed_batch);multi+=usize::from(row.multi_slot_birth);
                if let (Some(m),Some(prior),Some(trained))=(row.missing,row.prior_rps,row.trained_rps){
                    zero+=usize::from(m==0);positive+=usize::from(m>0);
                    changed_zero_stop+=usize::from(m==0&&row.changed_natural_stop);
                    stopped_missing+=usize::from(m>0&&row.natural_stop);
                    totals[0]+=prior;totals[1]+=trained;n+=1;
                }
            }
            if n>0{for i in 0..2{sum[i]+=totals[i]/n as f64;}documents+=1;}
        }
        groups.push((sum,documents));
    }
    let mut totals=[0.;2];let mut n=0;
    for (sum,documents) in &groups {for i in 0..2{totals[i]+=sum[i];}n+=documents;}
    let mut rng=StdRng::seed_from_u64(seed);let mut draws=Vec::with_capacity(samples);
    if n>0{for _ in 0..samples {
        let(mut delta,mut count)=(0.,0);
        for _ in &groups {let (sum,docs)=groups[rng.random_range(0..groups.len())];delta+=sum[1]-sum[0];count+=docs;}
        if count>0{draws.push(delta/count as f64);}
    }}
    draws.sort_by(f64::total_cmp);
    json!({"pre_opening_states":states,"trusted_document_rows_with_states":n,"missing_zero_states":zero,"missing_positive_states":positive,
        "changed_executed_batch_states":changed,"executed_multi_slot_birth_states":multi,"natural_stops_with_references_missing":stopped_missing,
        "changed_to_natural_stop_on_zero_missing":changed_zero_stop,"prior_rps":(n>0).then(||totals[0]/n as f64),
        "trained_rps":(n>0).then(||totals[1]/n as f64),"trained_minus_prior_rps":(n>0).then(||(totals[1]-totals[0])/n as f64),
        "trained_minus_prior_ci95":(!draws.is_empty()).then(||[percentile(&draws,0.025),percentile(&draws,0.975)]),"paired_draws":draws.len()})
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn rps_counts_the_full_remaining_support_without_clipping_cpu(){
        assert_eq!(rps(&[1.],0,0),Ok(0.));assert!(rps(&[1.],0,1).is_err());
        assert_eq!(rps(&[0.25,0.5,0.25],2,1),Ok(0.0625));
        assert_eq!(rps(&[0.25,0.5,0.25],2,0),Ok(0.3125));
    }
}
