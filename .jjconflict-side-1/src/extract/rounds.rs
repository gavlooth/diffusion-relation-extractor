//! Read-only validation diagnostics over cached joint-refinement outputs.
use burn::prelude::*;
use dre_relations::{PairFeatures,SlotPlan,SourcePointerContext};
use dre_relations::pointer::SourcePointerDocument;
use dre_relations::diffusion_scheduler::ScheduledPointerOutput;
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::RelationExtractor;

pub const CIRCUIT_FIELD_NAMES:[&str;5]=["relation","subject_start","subject_end","object_start","object_end"];
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundFact {
    pub query:usize,pub subject_span:Option<ByteSpan>,pub object_span:Option<ByteSpan>,
    pub predicate_id:String,pub emitted:bool,
}
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundReadout {pub round:usize,pub facts:Vec<RoundFact>,pub mentions:Vec<ByteSpan>}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RoundCommitmentStatistics {
    pub round:usize,pub eligible:[u64;5],pub committed:[u64;5],pub known:[u64;5],pub deferred:[u64;5],
    pub executed_slots:u64,
    pub forced:[u64;5],pub actions:[u64;6],pub allocated_slots:u64,
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {
    pub slots:u64,pub executed_round_sum:u64,pub rounds:Vec<RoundCommitmentStatistics>,
}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.slots+=other.slots;self.executed_round_sum+=other.executed_round_sum;
        for incoming in &other.rounds {
            if let Some(round)=self.rounds.iter_mut().find(|round|round.round==incoming.round) {
                round.executed_slots+=incoming.executed_slots;
                round.allocated_slots+=incoming.allocated_slots;
                for action in 0..6 {round.actions[action]+=incoming.actions[action];}
                for field in 0..5 {
                    round.eligible[field]+=incoming.eligible[field];round.committed[field]+=incoming.committed[field];
                    round.known[field]+=incoming.known[field];round.deferred[field]+=incoming.deferred[field];
                    round.forced[field]+=incoming.forced[field];
                }
            }else{self.rounds.push(incoming.clone());}
        }
        self.rounds.sort_by_key(|round|round.round);
    }
    pub fn merge_layout(&mut self,other:&Self) {self.add(other);}
    pub fn report(&self)->Value{
        json!({"field_order":CIRCUIT_FIELD_NAMES,"slots":self.slots,
            "mean_executed_rounds":(self.slots>0).then(||self.executed_round_sum as f64/self.slots as f64),
            "rounds":self.rounds.iter().map(|round|json!({"round":round.round,"eligible":round.eligible,
                "executed_slots":round.executed_slots,"allocated_slots":round.allocated_slots,"committed":round.committed,"known":round.known,
                "forced_fields":round.forced,"actions":round.actions,
                "deferred":round.deferred,"commitment_rate":std::array::from_fn::<_,5,_>(|field|(round.eligible[field]>0)
                    .then(||round.committed[field] as f64/round.eligible[field] as f64))})).collect::<Vec<_>>(),
            "action_order":["continue_span","form_bank","continue_relation","commit_proposal","forced_form_bank","forced_commit"],
            "semantics":"learned_layout_and_commit_actions;commitments_absorb_after_action;ten_call_maximum_reserves_pair_work;forced_completions_separate",
            "relation_confidence":"current_call_circuit_conditioned_on_exact_output_endpoint_tokens;relation_commitment_is_not_confidence_evidence"})
    }
}
fn cat3(mut values:Vec<Tensor<3>>)->Tensor<3>{if values.len()==1{values.pop().unwrap()}else{Tensor::cat(values,0)}}

pub(super) fn statistics_window(episode:&ScheduledPointerOutput,plan:&SlotPlan,first_round:usize)->Result<RefinementDiagnostics,String>{
    if episode.rounds.is_empty(){return Err("refinement trajectory must contain actual calls".into());}
    let host=|values:Vec<Tensor<3>>|cat3(values).to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string());
    let active=host(episode.rounds.iter().map(|round|round.active.clone().unsqueeze_dim(2)).collect())?;
    let candidates=host(episode.rounds.iter().map(|round|round.candidates.clone().float()).collect())?;
    let committed=host(episode.rounds.iter().map(|round|round.committed.clone().float()).collect())?;
    let known=host(episode.rounds.iter().map(|round|round.commit.known.clone().float()).collect())?;
    let forced=host(episode.rounds.iter().map(|round|round.forced.clone().float()).collect())?;
    let (b,q)=(plan.batch(),plan.slots_per_row());
    let mut output=RefinementDiagnostics{slots:plan.slot_count() as u64,..Default::default()};
    for round in 0..episode.rounds.len(){
        let mut summary=RoundCommitmentStatistics{round:first_round+round+1,..Default::default()};
        summary.allocated_slots=(b*q) as u64;
        let record=&episode.rounds[round].actions;
        for (index,&eligible) in record.eligible.iter().enumerate() {
            if !eligible {continue;}
            let spans=record.queries[index].is_none();
            let action=if record.forced[index] {if spans {4}else{5}}
                else if record.selected[index] {if spans {1}else{3}}else if spans {0}else{2};
            summary.actions[action]+=1;
        }
        for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
            let flat=round*b*q+row*q+query;
            if active[flat]<0.5 {continue;}
            summary.executed_slots+=1;output.executed_round_sum+=1;
            for field in 0..5 {
                let index=flat*5+field;let eligible=candidates[index]>0.5;let written=committed[index]>0.5;
                if written&&!eligible{return Err("commitment outside the active unknown candidate subset".into());}
                summary.eligible[field]+=u64::from(eligible);summary.committed[field]+=u64::from(written);
                summary.known[field]+=u64::from(known[index]>0.5);summary.deferred[field]+=u64::from(eligible&&!written);
                summary.forced[field]+=u64::from(forced[index]>0.5);
            }
        }}
        output.rounds.push(summary);
    }
    Ok(output)
}


/// Optional validation readouts reuse each actual call and the cached source; they never denoise again.
#[allow(clippy::too_many_arguments)]
pub(super) fn episode_readouts(model:&RelationExtractor,config:&crate::RelationExtractorConfig,plan:&SlotPlan,
    domains:&dre_relations::joint_circuit::RelationDomains,pairs:&PairFeatures,context:&SourcePointerContext,documents:&[SourcePointerDocument<'_>],
    episode:&ScheduledPointerOutput,provided:Option<&[crate::learned_output::ProvidedEntity]>,first_round:usize,
    spans_only:bool)->Result<(Vec<RoundReadout>,Vec<crate::learned_output::QueryEndpoint>),String> {
    let mut readouts=Vec::with_capacity(episode.rounds.len());let mut endpoints=Vec::new();
    for (index,frame) in episode.rounds.iter().enumerate() {
        let commit=&frame.commit;
        let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,context,&frame.pointers,
            &frame.output,frame.conditional_tokens(),Some(commit));
        let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
            else{model.boundary_pair_scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()])};
        let first=endpoints.len();
        let prepared=crate::learned_output::prepare_head_batch_observed(model,config,plan,domains,pairs,context,&frame.output,
            &frame.circuit,&frame.supplied,&candidates,&boundary,documents,provided,None,Some(commit),Some(&mut endpoints))?;
        let round=first_round+index+1;for endpoint in &mut endpoints[first..] {endpoint.round=round;}
        if spans_only {
            let mentions=crate::mentions_first::mention_union(context,documents,&[],commit,config.denoiser.refinement_steps,round)?
                .iter().map(|mention|ByteSpan::new(mention.raw_start,mention.raw_end).map_err(|error|error.to_string()))
                .collect::<Result<Vec<_>,_>>()?;
            readouts.push(RoundReadout {round,facts:Vec::new(),mentions});
        }else{
            let decisions=crate::learned_output::decide_outputs(model,config,context,&candidates,&prepared,false)?;
            let facts=prepared.fact_rows.iter().enumerate().map(|(index,fact)| {
                Ok(RoundFact {query:fact.query,
                    subject_span:fact.subject_span.map(|(start,end)|ByteSpan::new(start,end)).transpose().map_err(|error|error.to_string())?,
                    object_span:fact.object_span.map(|(start,end)|ByteSpan::new(start,end)).transpose().map_err(|error|error.to_string())?,
                    predicate_id:config.ontology.labels[decisions.labels[index]].clone(),emitted:decisions.emitted[index]})
            }).collect::<Result<Vec<_>,String>>()?;
            let mut mentions=prepared.link_batch.mentions().iter().map(|mention|ByteSpan::new(mention.byte_start,mention.byte_end)
                .map_err(|error|error.to_string())).collect::<Result<Vec<_>,_>>()?;
            mentions.sort_by_key(|span|(span.start(),span.end()));mentions.dedup();
            readouts.push(RoundReadout {round,facts,mentions});
        }
    }
    Ok((readouts,endpoints))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn commitment_aggregate_uses_actual_candidate_counts() {
        let mut a=RefinementDiagnostics{slots:2,executed_round_sum:20,
            rounds:vec![RoundCommitmentStatistics{round:4,eligible:[2,0,0,0,0],committed:[2,0,0,0,0],
                known:[2,0,0,0,0],executed_slots:2,..Default::default()}]};
        let b=RefinementDiagnostics{slots:1,executed_round_sum:10,
            rounds:vec![RoundCommitmentStatistics{round:4,eligible:[1,0,0,0,0],committed:[1,0,0,0,0],
                known:[1,0,0,0,0],executed_slots:1,..Default::default()}]};
        a.add(&b);let report=a.report();
        assert_eq!(report["mean_executed_rounds"],10.0);assert_eq!(report["rounds"][0]["executed_slots"],3);
        assert_eq!(report["rounds"][0]["committed"],json!([3,0,0,0,0]));
        assert_eq!(report["rounds"][0]["commitment_rate"][0],1.0);
        assert!(report["rounds"][0]["commitment_rate"][1].is_null());
        assert!(RefinementDiagnostics::default().report()["mean_executed_rounds"].is_null());
    }
}
