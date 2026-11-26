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
    /// Trusted facts missing beyond the remaining slots: the law has no value for them, so
    /// this state has no RPS. Counted, never clipped and never a failed document.
    #[serde(default)]
    pub missing_beyond_capacity:Option<usize>,
    pub changed_batch:bool,pub multi_slot_birth:bool,pub natural_stop:bool,pub changed_natural_stop:bool,
}

/// K=0 has no CDF thresholds. A target beyond the remaining capacity has no RPS.
fn rps(probabilities:&[f64],capacity:usize,missing:usize)->Result<Option<f64>,String>{
    if probabilities.len()!=capacity+1{return Err("pressure support differs from remaining capacity".into());}
    if missing>capacity{return Ok(None);}
    if capacity==0{return Ok(Some(0.));}
    let mut cdf=0.;let mut sum=0.;
    for (k,p) in probabilities[..capacity].iter().enumerate(){cdf+=p;sum+=(cdf-if missing<=k{1.}else{0.}).powi(2);}
    Ok(Some(sum/capacity as f64))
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
        let prior_rps=missing.map(|m|rps(&trace.prior_probabilities,remaining,m)).transpose()?.flatten();
        let trained_rps=missing.map(|m|rps(&trace.probabilities,remaining,m)).transpose()?.flatten();
        let natural_stop=trace.kind=="NaturalStop"&&remaining>0;
        rows.push(PressureScore{call:step.step,trajectory:trace.trajectory,missing,prior_rps,trained_rps,
            missing_beyond_capacity:missing.filter(|&m|m>remaining).map(|m|m-remaining),
            changed_batch:trace.prior_executed_openings!=trace.executed_openings,multi_slot_birth:trace.executed_openings>1,
            natural_stop,changed_natural_stop:natural_stop&&!trace.at_call_cap&&trace.prior_kind!="NaturalStop"});
    }}
    Ok(rows)
}

pub(super) fn report(clusters:&[Vec<&DiffusionDocument>],samples:usize,seed:u64)->Value{
    let mut groups=Vec::with_capacity(clusters.len());
    let (mut states,mut zero,mut positive,mut changed,mut multi,mut changed_zero_stop,mut stopped_missing,mut beyond)=(0,0,0,0,0,0,0,0);
    for cluster in clusters {
        let (mut sum,mut documents)=([0.;2],0usize);
        for document in cluster {
            let (mut totals,mut n)=([0.;2],0usize);
            for row in &document.pressure {
                states+=1;changed+=usize::from(row.changed_batch);multi+=usize::from(row.multi_slot_birth);
                beyond+=usize::from(row.missing_beyond_capacity.is_some());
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
        "missing_beyond_capacity_states":beyond,
        "changed_executed_batch_states":changed,"executed_multi_slot_birth_states":multi,"natural_stops_with_references_missing":stopped_missing,
        "changed_to_natural_stop_on_zero_missing":changed_zero_stop,"prior_rps":(n>0).then(||totals[0]/n as f64),
        "trained_rps":(n>0).then(||totals[1]/n as f64),"trained_minus_prior_rps":(n>0).then(||(totals[1]-totals[0])/n as f64),
        "trained_minus_prior_ci95":(!draws.is_empty()).then(||[percentile(&draws,0.025),percentile(&draws,0.975)]),"paired_draws":draws.len()})
}

#[cfg(test)]
pub(super) mod tests{
    use super::*;
    #[test]
    fn rps_counts_the_full_remaining_support_without_clipping_cpu(){
        assert_eq!(rps(&[1.],0,0),Ok(Some(0.)));assert_eq!(rps(&[1.],0,1),Ok(None));
        assert_eq!(rps(&[0.25,0.5,0.25],2,1),Ok(Some(0.0625)));
        assert_eq!(rps(&[0.25,0.5,0.25],2,0),Ok(Some(0.3125)));
    }

    pub(in crate::eval) fn trace(existing_slots:usize,max_slots:usize)->crate::extract::OpeningTrace{
        let support=max_slots-existing_slots+1;
        crate::extract::OpeningTrace{trajectory:0,existing_slots,n_hat:0,max_slots,level:0.5,next_level:0.25,
            content_change:1.0,answer_expected:0.0,lowest_hidden:None,expected_missing:1.0,expected_f1:1.0,probabilities:vec![1.0/support as f64;support],
            prior_probabilities:vec![1.0/support as f64;support],count_draws:[0;4],count_uniforms:[0.0;4],
            represented_facts:Vec::new(),executed_openings:0,executed_next_level:0.25,tail_cut:0,at_call_cap:false,
            capacity_reached:existing_slots==max_slots,prior_mass_beyond_capacity:0.5,
            prior_openings:0,prior_next_level:0.25,prior_kind:"Continue".into(),prior_expected_f1:1.0,prior_tail_cut:0,
            prior_count_draws:[0;4],prior_executed_openings:0,prior_executed_next_level:0.25,openings:0,
            kind:"Continue".into(),elapsed_ms:0.0}
    }
    fn refinement(traces:Vec<crate::extract::OpeningTrace>)->RefinementDiagnostics{
        RefinementDiagnostics{documents:1,steps:vec![crate::extract::StepStatistics{step:1,pressure:traces,..Default::default()}]}
    }

    /// Three trusted facts missing with one slot left: the state is a counted row without RPS,
    /// beside an ordinary scored state, and the document's report goes on.
    #[test]
    fn missing_beyond_capacity_is_a_counted_row_not_a_failed_document_cpu(){
        let (mut example,config)=crate::train::production_loop::exp004_tests::example();
        example.trusted_facts=Some(vec![[0,1,1],[1,2,1],[0,2,1]]);
        let rows=score(&example,&refinement(vec![trace(1,2),trace(0,8)]),&config).unwrap();
        assert_eq!((rows[0].missing,rows[0].missing_beyond_capacity,rows[0].trained_rps,rows[0].prior_rps),(Some(3),Some(2),None,None));
        assert_eq!(rows[1].missing_beyond_capacity,None);assert!(rows[1].trained_rps.is_some());
        let document=DiffusionDocument{record_sha256:"one".into(),exhaustive:true,pressure:rows,
            steps:vec![super::super::diffusion::OutputStep{step:1,documents:1,..Default::default()}],..Default::default()};
        let summary=report(&[vec![&document]],10,1);
        assert_eq!(summary["missing_beyond_capacity_states"],1);
        assert_eq!(summary["pre_opening_states"],2);
        assert_eq!(summary["missing_positive_states"],1,"only the scored state enters the RPS totals");
    }

    /// A document without a legal readout keeps its overflowing pressure state as a counted row.
    #[test]
    fn failed_document_keeps_beyond_capacity_states_cpu(){
        let (mut example,config)=crate::train::production_loop::exp004_tests::example();
        example.trusted_facts=Some(vec![[0,1,1],[1,2,1]]);
        let failed=DiffusionDocument::failed(&example,&config,crate::extract::ExtractionExit::Deadline,3.0,&refinement(vec![trace(2,2)])).unwrap();
        assert_eq!(failed.pressure[0].missing_beyond_capacity,Some(2));
        assert_eq!(super::super::diffusion::report([&failed],10,1)["paired_first_last"]["pressure"]["missing_beyond_capacity_states"],1);
    }
}
