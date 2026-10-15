//! Read-only validation diagnostics over cached joint-refinement outputs.
use burn::prelude::*;
use dre_relations::{PairFeatures,SlotPlan,SourcePointerContext,StepOutput};
use dre_relations::pointer::{PointerLogits,PointerState,PointerStepOutput,SourcePointerDocument};
use dre_relations::diffusion_scheduler::ScheduledPointerOutput;
use dre_relations::remask::{REFINEMENT_ROUNDS,REMASK_FIELDS};
use dre_text::ByteSpan;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::RelationExtractor;
use crate::learned_output::{PreparedOutputHeads,OutputDecisions};

pub const REMASK_FIELD_NAMES:[&str;REMASK_FIELDS]=["relation","subject_start","subject_end","object_start","object_end","evidence"];
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundFact {
    pub query:usize,pub subject_span:Option<ByteSpan>,pub object_span:Option<ByteSpan>,
    pub predicate_id:String,pub emitted:bool,
}
#[derive(Clone,Debug,Serialize,PartialEq,Eq)]
pub struct RoundReadout {pub round:usize,pub facts:Vec<RoundFact>,pub mentions:Vec<ByteSpan>}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RoundRemaskStatistics {
    pub round:usize,pub remasked:[u64;REMASK_FIELDS],pub eligible:[u64;REMASK_FIELDS],
    pub active_slots:u64,pub newly_settled:u64,
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {
    pub slots:u64,pub settled_count:u64,pub unsettled_at_limit:u64,pub settled_round_sum:u64,
    pub executed_round_sum:u64,pub rounds:Vec<RoundRemaskStatistics>,
}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.slots+=other.slots;self.settled_count+=other.settled_count;self.unsettled_at_limit+=other.unsettled_at_limit;
        self.settled_round_sum+=other.settled_round_sum;self.executed_round_sum+=other.executed_round_sum;
        if self.rounds.is_empty(){self.rounds=other.rounds.clone();}
        else if !other.rounds.is_empty(){
            assert_eq!(self.rounds.len(),other.rounds.len());
            for (round,other) in self.rounds.iter_mut().zip(&other.rounds){
                round.active_slots+=other.active_slots;round.newly_settled+=other.newly_settled;
                for field in 0..REMASK_FIELDS{round.remasked[field]+=other.remasked[field];round.eligible[field]+=other.eligible[field];}
            }
        }
    }
    pub fn report(&self)->Value{
        json!({"field_order":REMASK_FIELD_NAMES,"slots":self.slots,"settled_count":self.settled_count,
            "unsettled_at_round8":self.unsettled_at_limit,
            "mean_round_settled":(self.settled_count>0).then(||self.settled_round_sum as f64/self.settled_count as f64),
            "mean_executed_rounds":(self.slots>0).then(||self.executed_round_sum as f64/self.slots as f64),
            "rounds":self.rounds.iter().map(|round|json!({"round":round.round,"remasked":round.remasked,"eligible":round.eligible,
                "active_slots":round.active_slots,"newly_settled":round.newly_settled,
                "remask_rate":std::array::from_fn::<_,REMASK_FIELDS,_>(|field|(round.eligible[field]>0)
                    .then(||round.remasked[field] as f64/round.eligible[field] as f64))})).collect::<Vec<_>>(),
            "semantics":"actual_visibility_resets_over_active_real_unobserved_fields_before_round;no_execution_is_null_not_zero;budget_stop_not_settled"})
    }
}
fn cat3(mut values:Vec<Tensor<3>>)->Tensor<3>{if values.len()==1{values.pop().unwrap()}else{Tensor::cat(values,0)}}
fn cat_int3(mut values:Vec<Tensor<3,Int>>)->Tensor<3,Int>{if values.len()==1{values.pop().unwrap()}else{Tensor::cat(values,0)}}

pub(super) fn statistics(episode:&ScheduledPointerOutput,plan:&SlotPlan)->Result<RefinementDiagnostics,String>{
    let n=episode.rounds.len();let b=plan.batch();let m=plan.slots_per_row();
    if n!=REFINEMENT_ROUNDS{return Err("refinement trajectory must contain all eight cached readouts".into());}
    let active=cat3(episode.rounds.iter().map(|round|round.active.clone().unsqueeze_dim(2)).collect())
        .to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    let remasked=cat3(episode.rounds.iter().map(|round|round.remasked.clone()).collect())
        .to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    let observed=cat3(episode.rounds.iter().map(|round|round.observed.clone()).collect())
        .to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    let mut output=RefinementDiagnostics{slots:plan.slot_count() as u64,..Default::default()};
    for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
        let flat=row*m+query;output.executed_round_sum+=episode.slot_steps[flat] as u64;
        if let Some(round)=episode.settled_rounds[flat]{
            if !(1..=REFINEMENT_ROUNDS).contains(&round){return Err("invalid learned settled round".into());}
            output.settled_count+=1;output.settled_round_sum+=round as u64;
        }else{output.unsettled_at_limit+=1;}
    }}
    for round in 0..n{
        let mut summary=RoundRemaskStatistics{round:round+1,..Default::default()};
        for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
            let flat=row*m+query;let offset=(round*b*m+flat)*REMASK_FIELDS;
            let ran=active[round*b*m+flat]>0.5;
            if ran{summary.active_slots+=1;}
            if episode.settled_rounds[flat]==Some(round+1){summary.newly_settled+=1;}
            for field in 0..REMASK_FIELDS{
                let eligible=ran&&observed[offset+field]<0.5;
                if eligible{summary.eligible[field]+=1;}
                if remasked[offset+field]>0.5{
                    if !eligible{return Err("remask recorded a reset on an observed or inactive field".into());}
                    summary.remasked[field]+=1;
                }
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
}
/// Only executed rounds are decoded. When the entire episode exits early, later F1 points reuse
/// its last readout; no duplicate neural work is performed for identical frozen whole frames.
pub(super) fn batch<'a>(model:&RelationExtractor,plan:&SlotPlan,context:&SourcePointerContext,pairs:&PairFeatures,
    documents:&[SourcePointerDocument<'a>],episode:&ScheduledPointerOutput)->Result<BatchedRounds<'a>,String>{
    if plan.batch()!=1||plan.documents_in_row(0)!=1||!plan.is_source_query_plan()||documents.len()!=1{
        return Err("round readouts require a single proposed-mode source document".into());
    }
    let executed=episode.slot_steps.iter().copied().max().unwrap_or(0);
    if executed==0||executed>REFINEMENT_ROUNDS||episode.rounds.len()!=REFINEMENT_ROUNDS{
        return Err("invalid cached refinement horizon".into());
    }
    let frames=&episode.rounds[..executed];let t=plan.tokens();let h=context.h_final.dims()[2];
    let (first,last)=plan.document_range(0,0);
    debug_assert_eq!(episode.slot_steps.len(),plan.slots_per_row());
    debug_assert_eq!(episode.settled_rounds.len(),plan.slots_per_row());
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
    let pointers=PointerState{
        token:std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.pointers.token[field].clone()).collect())),
        visibility:cat3(frames.iter().map(|frame|frame.pointers.visibility.clone()).collect()),
        observed:cat3(frames.iter().map(|frame|frame.pointers.observed.clone()).collect()),
        observed_offsets:cat_int3(frames.iter().map(|frame|frame.pointers.observed_offsets.clone()).collect()),
    };
    let pairs=PairFeatures{entities:pairs.entities.clone(),pairs:pairs.pairs.clone().expand([executed,plan.slots_per_row(),h])};
    Ok(BatchedRounds{plan:batched_plan,context:batched_context,pairs,output,pointers,documents,final_row:executed-1})
}

pub(super) fn readouts(prepared:&PreparedOutputHeads,decisions:&OutputDecisions,labels:&[String],executed:usize)->Result<Vec<RoundReadout>,String>{
    let mut output=Vec::with_capacity(REFINEMENT_ROUNDS);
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
    for round in executed..REFINEMENT_ROUNDS{
        let mut frozen=output.last().ok_or("missing executed round readout")?.clone();frozen.round=round+1;output.push(frozen);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use dre_relations::{SoftState,diffusion_scheduler::RefinementRound,pointer::PointerDenoiseOutput,remask::RemaskOutput};
    use crate::{RelationExtractorConfig,TextConfig,OntologyConfig};
    use crate::learned_output::{prepare_head_batch,decide_outputs};
    fn values<const D:usize>(tensor:&Tensor<D>)->Vec<f32>{tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    fn raw(frame:&RefinementRound)->Vec<Vec<f32>>{
        let mut tensors=vec![values(&frame.output.hidden),values(&frame.output.annotations.relation),
            values(&frame.output.annotations.evidence_start),values(&frame.output.annotations.evidence_end),
            values(&frame.annotations.relation),values(&frame.annotations.visibility),values(&frame.pointers.visibility)];
        for field in 0..4{
            tensors.push(values(&frame.output.pointers.token[field]));tensors.push(values(&frame.output.pointers.byte[field]));
            tensors.push(values(&frame.output.pointers.byte_queries[field]));tensors.push(values(&frame.pointers.token[field]));
        }
        tensors
    }
    #[test]
    fn exp004_cached_round_readouts_use_real_heads_without_changing_episode_and_reuse_stopped_tail_cpu(){
        let device=Device::ndarray();device.seed(20261019);
        let text="Bob Acme";let offsets=[(0,3),(4,8)];
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("unused.model".into(),"a".repeat(64),32),OntologyConfig::synthetic());
        let mut model=config.init(&device).unwrap().valid();
        for output in [&mut model.fact_output_decider.output,&mut model.duplicate_fact_detector.output]{
            output.weight=Param::from_tensor(Tensor::zeros(output.weight.val().dims(),&device));
        }
        model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_data([8.0f32],&device)));
        model.duplicate_fact_detector.output.bias=Some(Param::from_tensor(Tensor::from_data([-8.0f32],&device)));
        model.same_entity_linker.output.weight=Param::from_tensor(Tensor::zeros(model.same_entity_linker.output.weight.val().dims(),&device));
        model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::from_data([8.0f32],&device)));
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],4);
        let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap().with_slot_padding(4);let slots=plan.tensors(&device);
        let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&offsets}];
        let context=SourcePointerContext::new(&plan,Tensor::ones([1,4,512],&device),&docs,model.denoiser.pointer_head.none.val()).unwrap();
        let left=context.span_endpoints(0,0,0,3)[0];let right=context.span_endpoints(0,0,4,8)[0];
        let observed=[[Some(left[0]),Some(left[1]),Some(right[0]),Some(right[1])],
            [Some(right[0]),Some(right[1]),None,None],[None;4],[None;4]];
        let pointers=PointerState::initial(&context,&observed).unwrap();
        let annotations=SoftState::initial(&plan,&slots,config.ontology.labels.len(),None,&device);
        let hidden=Tensor::ones([1,4,512],&device);
        let output=PointerStepOutput{annotations:StepOutput{relation:model.denoiser.relation_head.forward(hidden.clone()),
            evidence_start:Tensor::zeros([1,4,4],&device),evidence_end:Tensor::zeros([1,4,4],&device)},
            pointers:model.denoiser.pointer_head.logits(hidden.clone(),&context,0..4),hidden};
        let mut rounds=Vec::new();
        for round in 0..REFINEMENT_ROUNDS{
            rounds.push(RefinementRound{output:output.clone(),annotations:annotations.clone(),pointers:pointers.clone(),
                remask:RemaskOutput{field_logits:Tensor::zeros([1,4,6],&device),settled_logits:Tensor::ones([1,4],&device)},
                active:if round==0{Tensor::from_data([[1.0f32,1.0,0.0,0.0]],&device)}else{Tensor::zeros([1,4],&device)},
                remasked:Tensor::zeros([1,4,6],&device),settled:if round==0{Tensor::from_data([[1.0f32,1.0,0.0,0.0]],&device)}else{Tensor::zeros([1,4],&device)},
                features:Tensor::zeros([1,4,90],&device),observed:Tensor::from_data(TensorData::new(vec![
                    0.0f32,1.0,1.0,1.0,1.0,0.0, 0.0,1.0,1.0,0.0,0.0,0.0,
                    0.0,0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0,0.0],[1,4,6]),&device),
                argmaxes:Tensor::zeros([1,4,11],&device)});
        }
        let episode=ScheduledPointerOutput{output:PointerDenoiseOutput{annotations,pointers,last:Some(output),steps:1},
            rounds,slot_steps:vec![1,1,0,0],settled_rounds:vec![Some(1),Some(1),None,None],average_steps:1.0};
        let before:Vec<_>=episode.rounds.iter().map(raw).collect();
        let pairs=model.denoiser.source_pairs(&plan);
        let original_candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,&context,&episode.output.pointers,episode.output.last.as_ref().unwrap());
        assert_eq!(original_candidates.scored_roles,vec![3],"only the unobserved object role may generate candidates");
        assert_eq!((original_candidates.spans.len(),original_candidates.valid.len()),(1,1));
        let original_boundary=if original_candidates.scored_roles.is_empty(){original_candidates.fixed_output()}
            else{let score_gradients=vec![false;original_candidates.scored_roles.len()];
                model.boundary_pair_scorer.forward(&original_candidates,&score_gradients)};
        assert_eq!(original_boundary.logits.dims(),[1,65]);
        assert_eq!(&values(&original_boundary.selected_probability)[..3],&[1.0;3]);
        assert_eq!(&values(&original_boundary.none_probability)[..3],&[0.0;3]);
        assert_eq!(&values(&original_boundary.selected_byte_probability)[..6],&[1.0;6]);
        assert_eq!(&values(&original_boundary.selected_byte_entropies)[..6],&[0.0;6]);
        assert_eq!(&values(&original_boundary.entropies)[..3],&[0.0;3]);
        let original=prepare_head_batch(&model,&config,&plan,&pairs,&context,episode.output.last.as_ref().unwrap(),
            &original_candidates,&original_boundary,&docs,None,None).unwrap();
        assert_eq!(&values(&original.fact.span_probabilities)[..2],&[1.0;2]);
        assert_eq!(&values(&original.fact.none_probabilities)[..2],&[0.0;2]);
        assert_eq!(&values(&original.fact.byte_probabilities)[..4],&[1.0;4]);
        assert_eq!(&values(&original.fact.entropies)[1..11],&[0.0;10]);
        let expected=decide_outputs(&model,&config,&plan,&context,&original_candidates,&original,false).unwrap();
        let batch=batch(&model,&plan,&context,&pairs,&docs,&episode).unwrap();
        assert_eq!(batch.plan.batch(),1,"seven stopped snapshots must not create neural rows");
        assert_eq!((batch.plan.tokens(),batch.plan.slots_per_row(),batch.plan.document_range(0,0)),(4,4,(0,1)));
        assert_eq!(values(&context.prior),values(&batch.context.prior),"padded source keys and query masks must remain identical");
        let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,&batch.context,&batch.pointers,&batch.output);
        let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
            else{let score_gradients=vec![false;candidates.scored_roles.len()];
                model.boundary_pair_scorer.forward(&candidates,&score_gradients)};
        let prepared=prepare_head_batch(&model,&config,&batch.plan,&batch.pairs,&batch.context,&batch.output,
            &candidates,&boundary,&batch.documents,None,None).unwrap();
        let actual=decide_outputs(&model,&config,&batch.plan,&batch.context,&candidates,&prepared,false).unwrap();
        assert_eq!(expected.labels,actual.labels);assert_eq!(expected.emitted,actual.emitted);
        assert!(actual.emitted.iter().any(|&emitted|emitted),"comparison must contain a real emitted positive");
        assert_eq!(expected.fact_probabilities,actual.fact_probabilities);
        assert_eq!(actual.entity_groups.len(),1,"controlled positive links merge endpoint instances within the source");
        let readouts=readouts(&prepared,&actual,&config.ontology.labels,batch.final_row+1).unwrap();
        assert_eq!(readouts.len(),8);
        for round in &readouts[1..]{assert_eq!(readouts[0].facts,round.facts);assert_eq!(readouts[0].mentions,round.mentions);}
        assert_eq!(before,episode.rounds.iter().map(raw).collect::<Vec<_>>(),"diagnostics must not mutate frozen distributions or hidden states");
        let report=statistics(&episode,&plan).unwrap().report();
        assert_eq!(report["settled_count"],2);assert_eq!(report["mean_round_settled"],1.0);
        assert_eq!(report["unsettled_at_round8"],0);assert_eq!(report["rounds"][0]["eligible"],serde_json::json!([2,0,0,1,1,2]));
        assert_eq!(report["rounds"][0]["remask_rate"][0],0.0);
        assert!(report["rounds"][1]["remask_rate"][0].is_null());
        // The same real heads also agree when several executed frames share one neural batch.
        let mut two=episode.clone();two.slot_steps=vec![2,2,0,0];two.settled_rounds=vec![Some(2),Some(2),None,None];two.average_steps=2.0;
        two.output.steps=2;
        two.rounds[1].active=Tensor::from_data([[1.0f32,1.0,0.0,0.0]],&device);
        let batched=super::batch(&model,&plan,&context,&pairs,&docs,&two).unwrap();
        assert_eq!(batched.plan.batch(),2);
        assert_eq!((batched.plan.tokens(),batched.plan.slots_per_row(),batched.plan.document_range(1,0)),(4,4,(0,1)));
        let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,&batched.context,&batched.pointers,&batched.output);
        let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
            else{let score_gradients=vec![false;candidates.scored_roles.len()];
                model.boundary_pair_scorer.forward(&candidates,&score_gradients)};
        assert_eq!(candidates.scored_roles,vec![3,7],"each round scores only its actual unobserved role");
        let prepared=prepare_head_batch(&model,&config,&batched.plan,&batched.pairs,&batched.context,&batched.output,
            &candidates,&boundary,&batched.documents,None,None).unwrap();
        let decisions=decide_outputs(&model,&config,&batched.plan,&batched.context,&candidates,&prepared,false).unwrap();
        assert_eq!(decisions.entity_groups.len(),2,"learned groups remain distinct across the two source rows");
        for (index,fact) in prepared.fact_rows.iter().enumerate(){
            assert_eq!(decisions.labels[index],expected.labels[fact.query]);
            assert_eq!(decisions.emitted[index],expected.emitted[fact.query]);
            assert!((decisions.fact_probabilities[index]-expected.fact_probabilities[fact.query]).abs()<1e-6);
        }
        let batched_readouts=super::readouts(&prepared,&decisions,&config.ontology.labels,2).unwrap();
        assert_eq!(batched_readouts[0].facts,readouts[0].facts);assert_eq!(batched_readouts[1].facts,readouts[0].facts);
        assert_eq!(before,episode.rounds.iter().map(raw).collect::<Vec<_>>());
        let supplied=PointerState::initial(&context,&[
            [Some(left[0]),Some(left[1]),Some(right[0]),Some(right[1])],
            [Some(right[0]),Some(right[1]),Some(left[0]),Some(left[1])],[None;4],[None;4]]).unwrap();
        let supplied_candidates=dre_relations::boundary_pair::BoundaryCandidates::fixed(&context,&supplied,episode.output.last.as_ref().unwrap());
        assert!(supplied_candidates.scored_roles.is_empty());assert!(supplied_candidates.spans.is_empty());
        let supplied_boundary=if supplied_candidates.scored_roles.is_empty(){supplied_candidates.fixed_output()}
            else{let score_gradients=vec![false;supplied_candidates.scored_roles.len()];
                model.boundary_pair_scorer.forward(&supplied_candidates,&score_gradients)};
        assert_eq!(supplied_boundary.logits.dims(),[0,65]);
        assert_eq!(supplied_boundary.chosen,vec![Some((0,3)),Some((4,8)),Some((4,8)),Some((0,3))]);
        assert_eq!(values(&supplied_boundary.selected_probability),vec![1.0;4]);
        assert_eq!(values(&supplied_boundary.none_probability),vec![0.0;4]);
    }
    #[test]
    fn exp004_refinement_aggregate_rates_use_actual_denominators_and_censor_budget_stop_cpu(){
        let mut a=RefinementDiagnostics{slots:2,settled_count:1,unsettled_at_limit:1,settled_round_sum:2,executed_round_sum:10,
            rounds:vec![RoundRemaskStatistics{round:1,remasked:[1,0,0,0,0,0],eligible:[2,0,0,0,0,0],active_slots:2,newly_settled:0}]};
        let b=RefinementDiagnostics{slots:1,settled_count:1,unsettled_at_limit:0,settled_round_sum:4,executed_round_sum:4,
            rounds:vec![RoundRemaskStatistics{round:1,remasked:[1,0,0,0,0,0],eligible:[1,0,0,0,0,0],active_slots:1,newly_settled:0}]};
        a.add(&b);let report=a.report();
        assert_eq!(report["mean_round_settled"],3.0);assert_eq!(report["unsettled_at_round8"],1);
        assert_eq!(report["rounds"][0]["remask_rate"][0],2.0/3.0);assert!(report["rounds"][0]["remask_rate"][1].is_null());
        assert!(RefinementDiagnostics::default().report()["mean_round_settled"].is_null());
    }
}
