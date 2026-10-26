//! Read-only validation diagnostics over cached joint-refinement outputs.
use burn::prelude::*;
use dre_relations::{PairFeatures,SlotPlan,SourcePointerContext,StepOutput};
use dre_relations::pointer::{PointerLogits,PointerState,PointerStepOutput,SourcePointerDocument};
use dre_relations::diffusion_scheduler::ScheduledPointerOutput;
use dre_relations::commitment::CommitState;
use dre_relations::joint_circuit::{CircuitCall,CircuitEvidence};
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::RelationExtractor;
use crate::learned_output::{PreparedOutputHeads,OutputDecisions};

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

pub(super) struct BatchedRounds<'a> {
    pub plan:SlotPlan,pub context:SourcePointerContext,pub pairs:PairFeatures,
    pub output:PointerStepOutput,pub pointers:PointerState,pub documents:Vec<SourcePointerDocument<'a>>,
    pub final_row:usize,
    pub commit:CommitState,
    pub circuit:CircuitCall,pub supplied:CircuitEvidence,pub conditional_tokens:[Tensor<3>;4],
}
/// Every actual live call shares one diagnostic head batch, including the terminal call.
/// Each row's confidence is recomputed from that row's current circuit.
pub(super) fn batch<'a>(model:&RelationExtractor,plan:&SlotPlan,context:&SourcePointerContext,pairs:&PairFeatures,
    documents:&[SourcePointerDocument<'a>],episode:&ScheduledPointerOutput)->Result<BatchedRounds<'a>,String>{
    if plan.batch()!=1||plan.documents_in_row(0)!=1||!plan.is_source_query_plan()||documents.len()!=1{
        return Err("round readouts require a single proposed-mode source document".into());
    }
    let executed=episode.rounds.len();
    if executed==0{return Err("round readouts require actual circuit calls".into());}
    let frames=&episode.rounds;let t=plan.tokens();let h=context.h_final.dims()[2];
    let (first,last)=plan.document_range(0,0);
    debug_assert_eq!(episode.slot_steps.len(),plan.slots_per_row());
    debug_assert_eq!(episode.output.steps,executed);
    debug_assert_eq!(context.h_final.dims(),[1,t,h]);
    debug_assert_eq!(context.none,t);debug_assert_eq!(pairs.pairs.dims(),[1,plan.slots_per_row(),h]);
    let m=plan.slots_per_row();let relation_shape=frames[0].output.annotations.relation.dims();
    for frame in frames{
        debug_assert_eq!(frame.output.hidden.dims(),[1,m,h]);
        debug_assert_eq!(frame.output.annotations.relation.dims(),relation_shape);
        debug_assert_eq!(&relation_shape[..2],&[1,m]);
        debug_assert_eq!(&frame.output.annotations.evidence_start.dims()[..2],&[1,m]);
        debug_assert_eq!(&frame.output.annotations.evidence_end.dims()[..2],&[1,m]);
        debug_assert_eq!(frame.pointers.visibility.dims(),[1,m,4]);
        debug_assert_eq!(frame.pointers.observed.dims(),[1,m,4]);
        debug_assert_eq!(frame.pointers.observed_offsets.dims(),[1,m,4]);
        for field in 0..4{
            debug_assert_eq!(frame.output.pointers.token[field].dims(),[1,m,t+1]);
            debug_assert_eq!(&frame.output.pointers.byte[field].dims()[..2],&[1,m]);
            debug_assert_eq!(frame.output.pointers.byte_queries[field].dims(),[1,m,h]);
            debug_assert_eq!(frame.pointers.token[field].dims(),[1,m,t+1]);
        }
    }
    let layout=dre_core::DocumentLayout::one_document_per_row(&vec![last-first+1;executed],t);
    let batched_plan=SlotPlan::queries(&layout,&vec![vec![plan.slot_count()];executed]).map_err(|error|error.to_string())?
        .with_slot_padding(plan.slots_per_row());
    let source=documents[0];
    debug_assert_eq!(source.row,0);debug_assert_eq!(source.document,0);debug_assert_eq!(source.first_token,first);
    debug_assert_eq!(source.token_offsets.len(),last-first+1);
    debug_assert_eq!(batched_plan.batch(),executed);debug_assert_eq!(batched_plan.slots_per_row(),m);
    debug_assert_eq!(batched_plan.tokens(),t);
    let documents:Vec<_>=(0..executed).map(|row|SourcePointerDocument{row,document:0,first_token:0,
        text:source.text,token_offsets:source.token_offsets}).collect();
    let batched_context=SourcePointerContext::new(&batched_plan,context.h_final.clone().expand([executed,t,h]),&documents,
        model.denoiser.pointer_head.none.val())?;
    let output=PointerStepOutput{annotations:StepOutput{
        relation:cat3(frames.iter().map(|frame|frame.output.annotations.relation.clone()).collect()),
        evidence_start:cat3(frames.iter().map(|frame|frame.output.annotations.evidence_start.clone()).collect()),
        evidence_end:cat3(frames.iter().map(|frame|frame.output.annotations.evidence_end.clone()).collect()),
    },pointers:PointerLogits{
        token:std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.output.pointers.token[field].clone()).collect())),
        byte:std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.output.pointers.byte[field].clone()).collect())),
        byte_queries:std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.output.pointers.byte_queries[field].clone()).collect())),
    },hidden:cat3(frames.iter().map(|frame|frame.output.hidden.clone()).collect())};
    let pointers=PointerState::cat_rows(&frames.iter().map(|frame|frame.pointers.clone()).collect::<Vec<_>>());
    let pairs=PairFeatures{entities:pairs.entities.clone(),pairs:pairs.pairs.clone().expand([executed,plan.slots_per_row(),h])};
    let commit=CommitState::cat_rows(&frames.iter().map(|frame|frame.commit.clone()).collect::<Vec<_>>());
    let circuit=CircuitCall::cat_rows(&frames.iter().map(|frame|frame.circuit.clone()).collect::<Vec<_>>());
    let supplied=CircuitEvidence::cat_rows(&frames.iter().map(|frame|frame.supplied.clone()).collect::<Vec<_>>());
    let conditional_tokens=std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.conditional_tokens()[field].clone()).collect()));
    Ok(BatchedRounds{plan:batched_plan,context:batched_context,pairs,output,pointers,documents,commit,circuit,supplied,conditional_tokens,final_row:executed-1})
}

pub(super) fn readouts(prepared:&PreparedOutputHeads,decisions:&OutputDecisions,labels:&[String],executed:usize)->Result<Vec<RoundReadout>,String>{
    if executed==0{return Err("readouts require actual circuit calls".into());}
    let mut output=Vec::with_capacity(executed);
    for row in 0..executed{
        let facts=prepared.fact_rows.iter().enumerate().filter(|(_,fact)|fact.row==row).map(|(index,fact)|{
            Ok(RoundFact{query:fact.query,subject_span:fact.subject_span.map(|span|ByteSpan::new(span.0,span.1)).transpose().map_err(|error|error.to_string())?,
                object_span:fact.object_span.map(|span|ByteSpan::new(span.0,span.1)).transpose().map_err(|error|error.to_string())?,
                predicate_id:labels[decisions.labels[index]].clone(),emitted:decisions.emitted[index]})
        }).collect::<Result<Vec<_>,String>>()?;
        let mentions=prepared.link_batch.mentions().iter().filter(|mention|mention.row==row)
            .map(|mention|ByteSpan::new(mention.byte_start,mention.byte_end).map_err(|error|error.to_string())).collect::<Result<Vec<_>,_>>()?;
        output.push(RoundReadout{round:row+1,facts,mentions});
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
            let decisions=crate::learned_output::decide_outputs(model,config,plan,context,&candidates,&prepared,false)?;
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
