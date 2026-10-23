//! Read-only validation diagnostics over cached joint-refinement outputs.
use burn::prelude::*;
use dre_relations::{PairFeatures,SlotPlan,SourcePointerContext,StepOutput};
use dre_relations::pointer::{PointerLogits,PointerState,PointerStepOutput,SourcePointerDocument};
use dre_relations::diffusion_scheduler::ScheduledPointerOutput;
use dre_relations::remask::{RetainedAnswer,REFINEMENT_ROUNDS,REMASK_FIELDS};
use dre_relations::joint_circuit::{CircuitCall,CircuitEvidence};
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
pub const RETAINED_FIELD_NAMES:[&str;4]=["relation","subject","object","evidence"];
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RoundRemaskStatistics {
    pub round:usize,pub remasked:[u64;REMASK_FIELDS],pub policy_remasked:[u64;REMASK_FIELDS],
    pub exploration_flipped:[u64;REMASK_FIELDS],pub eligible:[u64;REMASK_FIELDS],
    pub executed_slots:u64,pub accepted:[u64;4],pub replaced:[u64;4],pub retained:[u64;4],
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct RefinementDiagnostics {
    pub slots:u64,pub executed_round_sum:u64,pub rounds:Vec<RoundRemaskStatistics>,
}
impl RefinementDiagnostics {
    pub fn add(&mut self,other:&Self){
        self.slots+=other.slots;self.executed_round_sum+=other.executed_round_sum;
        for incoming in &other.rounds {
            if let Some(round)=self.rounds.iter_mut().find(|round|round.round==incoming.round) {
                round.executed_slots+=incoming.executed_slots;
                for field in 0..REMASK_FIELDS {
                    round.remasked[field]+=incoming.remasked[field];round.policy_remasked[field]+=incoming.policy_remasked[field];
                    round.exploration_flipped[field]+=incoming.exploration_flipped[field];round.eligible[field]+=incoming.eligible[field];
                }
                for field in 0..4 {
                    round.accepted[field]+=incoming.accepted[field];round.replaced[field]+=incoming.replaced[field];round.retained[field]+=incoming.retained[field];
                }
            }else{self.rounds.push(incoming.clone());}
        }
        self.rounds.sort_by_key(|round|round.round);
    }
    pub fn merge_layout(&mut self,other:&Self) {self.add(other);}
    pub fn report(&self)->Value{
        json!({"field_order":REMASK_FIELD_NAMES,"retained_field_order":RETAINED_FIELD_NAMES,"slots":self.slots,
            "mean_executed_rounds":(self.slots>0).then(||self.executed_round_sum as f64/self.slots as f64),
            "rounds":self.rounds.iter().map(|round|json!({"round":round.round,"remasked":round.remasked,
                "policy_remasked":round.policy_remasked,"exploration_flipped":round.exploration_flipped,"eligible":round.eligible,
                "executed_slots":round.executed_slots,"accepted":round.accepted,"replaced":round.replaced,"retained":round.retained,
                "remask_rate":std::array::from_fn::<_,REMASK_FIELDS,_>(|field|(round.eligible[field]>0)
                    .then(||round.remasked[field] as f64/round.eligible[field] as f64))})).collect::<Vec<_>>(),
            "semantics":"actual_global_calls_per_layout;actions_only_before_next_call_in_same_layout;terminal_acceptance_only;retention_is_not_external_observation",
            "readout_calibration":"retained_span_vs_none_and_fact_probabilities_uncalibrated;missing_gold_candidate_has_zero_boundary_loss;terminal_acceptance_can_exclude_better_unrestricted_spans;writing_statistics_and_later_hidden_context_are_not_independent_evidence"})
    }
}
fn cat3(mut values:Vec<Tensor<3>>)->Tensor<3>{if values.len()==1{values.pop().unwrap()}else{Tensor::cat(values,0)}}
fn cat_int3(mut values:Vec<Tensor<3,Int>>)->Tensor<3,Int>{if values.len()==1{values.pop().unwrap()}else{Tensor::cat(values,0)}}

pub(super) fn statistics(episode:&ScheduledPointerOutput,plan:&SlotPlan)->Result<RefinementDiagnostics,String>{
    statistics_window(episode,plan,0,false)
}
pub(super) fn statistics_window(episode:&ScheduledPointerOutput,plan:&SlotPlan,first_round:usize,spans_only:bool)->Result<RefinementDiagnostics,String>{
    let n=episode.rounds.len();let b=plan.batch();let m=plan.slots_per_row();
    if n==0{return Err("refinement trajectory must contain actual calls".into());}
    let host=|values:Vec<Tensor<3>>|cat3(values).to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string());
    let active=host(episode.rounds.iter().map(|round|round.active.clone().unsqueeze_dim(2)).collect())?;
    let remasked=host(episode.rounds.iter().map(|round|round.remasked.clone()).collect())?;
    let policy=host(episode.rounds.iter().map(|round|round.policy_remasked.clone()).collect())?;
    let flipped=host(episode.rounds.iter().map(|round|round.exploration_flipped.clone()).collect())?;
    let observed=host(episode.rounds.iter().map(|round|round.observed.clone()).collect())?;
    let accepted=host(episode.rounds.iter().map(|round|round.accepted.clone()).collect())?;
    let replaced=host(episode.rounds.iter().map(|round|round.replaced.clone()).collect())?;
    let retained=host(episode.rounds.iter().map(|round|round.retained.filled.clone().int().float()).collect())?;
    let mut output=RefinementDiagnostics{slots:plan.slot_count() as u64,..Default::default()};
    for round in 0..n{
        let mut summary=RoundRemaskStatistics{round:first_round+round+1,..Default::default()};
        for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
            let flat=round*b*m+row*m+query;
            if active[flat]<0.5{return Err("real refinement slot did not execute its layout's actual calls".into());}
            summary.executed_slots+=1;output.executed_round_sum+=1;
            for field in 0..REMASK_FIELDS{
                let offset=flat*REMASK_FIELDS+field;
                let eligible=round+1<n&&observed[offset]<0.5&&!(spans_only&&(field==0||field==5));
                if eligible{summary.eligible[field]+=1;}
                for (value,count) in [(remasked[offset],&mut summary.remasked[field]),
                    (policy[offset],&mut summary.policy_remasked[field]),(flipped[offset],&mut summary.exploration_flipped[field])] {
                    if value>0.5{
                        if !eligible{return Err("refinement action recorded on an inactive field or after its layout's terminal call".into());}
                        *count+=1;
                    }
                }
            }
            for field in 0..4{
                let offset=flat*4+field;
                summary.accepted[field]+=u64::from(accepted[offset]>0.5);
                summary.replaced[field]+=u64::from(replaced[offset]>0.5);
                summary.retained[field]+=u64::from(retained[offset]>0.5);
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
    pub retained:RetainedAnswer,
    pub circuit:CircuitCall,pub supplied:CircuitEvidence,pub conditional_tokens:[Tensor<3>;4],
}
/// All eight live calls share one diagnostic head batch, including the terminal call.
/// Snapshots keep each retained relation posterior from its actual writing call.
pub(super) fn batch<'a>(model:&RelationExtractor,plan:&SlotPlan,context:&SourcePointerContext,pairs:&PairFeatures,
    documents:&[SourcePointerDocument<'a>],episode:&ScheduledPointerOutput)->Result<BatchedRounds<'a>,String>{
    if plan.batch()!=1||plan.documents_in_row(0)!=1||!plan.is_source_query_plan()||documents.len()!=1{
        return Err("round readouts require a single proposed-mode source document".into());
    }
    let executed=REFINEMENT_ROUNDS;
    if episode.rounds.len()!=executed{return Err("round readouts require eight actual refinement calls".into());}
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
    let pointers=PointerState{
        token:std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.pointers.token[field].clone()).collect())),
        visibility:cat3(frames.iter().map(|frame|frame.pointers.visibility.clone()).collect()),
        observed:cat3(frames.iter().map(|frame|frame.pointers.observed.clone()).collect()),
        observed_offsets:cat_int3(frames.iter().map(|frame|frame.pointers.observed_offsets.clone()).collect()),
    };
    let pairs=PairFeatures{entities:pairs.entities.clone(),pairs:pairs.pairs.clone().expand([executed,plan.slots_per_row(),h])};
    let retained=RetainedAnswer{
        filled:Tensor::cat(frames.iter().map(|frame|frame.retained.filled.clone()).collect(),0),
        value:cat_int3(frames.iter().map(|frame|frame.retained.value.clone()).collect()),
        age:cat3(frames.iter().map(|frame|frame.retained.age.clone()).collect()),
        factor_stats:cat3(frames.iter().map(|frame|frame.retained.factor_stats.clone()).collect()),
        relation_posterior:cat3(frames.iter().map(|frame|frame.retained.relation_posterior.clone()).collect()),
    };
    let circuit=CircuitCall::cat_rows(&frames.iter().map(|frame|frame.circuit.clone()).collect::<Vec<_>>());
    let supplied=CircuitEvidence::cat_rows(&frames.iter().map(|frame|frame.supplied.clone()).collect::<Vec<_>>());
    let conditional_tokens=std::array::from_fn(|field|cat3(frames.iter().map(|frame|frame.conditional_tokens[field].clone()).collect()));
    Ok(BatchedRounds{plan:batched_plan,context:batched_context,pairs,output,pointers,documents,retained,circuit,supplied,conditional_tokens,final_row:executed-1})
}

pub(super) fn readouts(prepared:&PreparedOutputHeads,decisions:&OutputDecisions,labels:&[String],executed:usize)->Result<Vec<RoundReadout>,String>{
    if executed!=REFINEMENT_ROUNDS{return Err("readouts require every actual refinement call".into());}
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
    Ok(output)
}

/// Optional validation readouts reuse each actual call and the cached source; they never denoise again.
#[allow(clippy::too_many_arguments)]
pub(super) fn episode_readouts(model:&RelationExtractor,config:&crate::RelationExtractorConfig,plan:&SlotPlan,
    pairs:&PairFeatures,context:&SourcePointerContext,documents:&[SourcePointerDocument<'_>],
    episode:&ScheduledPointerOutput,provided:Option<&[crate::learned_output::ProvidedEntity]>,first_round:usize,
    spans_only:bool)->Result<(Vec<RoundReadout>,Vec<crate::learned_output::QueryEndpoint>),String> {
    let mut readouts=Vec::with_capacity(episode.rounds.len());let mut endpoints=Vec::new();
    for (index,frame) in episode.rounds.iter().enumerate() {
        let retained=frame.retained.answer();
        let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,context,&frame.pointers,
            &frame.output,&frame.conditional_tokens,Some(&retained));
        let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
            else{model.boundary_pair_scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()])};
        let first=endpoints.len();
        let prepared=crate::learned_output::prepare_head_batch_observed(model,config,plan,pairs,context,&frame.output,
            &frame.circuit,&frame.supplied,&candidates,&boundary,documents,provided,None,Some(&retained),Some(&mut endpoints))?;
        let round=first_round+index+1;for endpoint in &mut endpoints[first..] {endpoint.round=round;}
        if spans_only {
            let mentions=crate::mentions_first::mention_union(context,documents,&[],&retained,config.denoiser.refinement_steps)?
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
    use burn::module::Param;
    use dre_relations::{SoftState,diffusion_scheduler::refinement_transition,pointer::PointerDenoiseOutput};
    use crate::{RelationExtractorConfig,TextConfig,OntologyConfig};
    use crate::learned_output::{prepare_head_batch,decide_outputs};
    fn values<const D:usize>(tensor:&Tensor<D>)->Vec<f32>{tensor.to_data().try_to_vec_as::<f32>().unwrap()}

    #[test]
    fn exp004_retained_round_readouts_use_eight_live_calls_and_writing_posteriors_cpu(){
        let device=Device::ndarray();device.seed(20261019);
        let text="Bob Acme";let offsets=[(0,3),(4,8)];
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("unused.model".into(),"a".repeat(64),32),OntologyConfig::synthetic());
        let mut model=config.init(&device).unwrap().valid();
        let r=config.ontology.labels.len();let mut relation_bias=vec![-4.0;r];relation_bias[1]=4.0;
        model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros([512,r],&device));
        model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(relation_bias,[r]),&device)));
        model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::from_data(
            [1000.0f32,-1000.0,-1000.0,-1000.0,-1000.0,-1000.0,-1000.0,-1000.0],&device)));
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],4);
        let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap().with_slot_padding(4);let slots=plan.tensors(&device);
        let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&offsets}];
        let source=Tensor::random([1,4,512],burn::tensor::Distribution::Uniform(-0.1,0.1),&device);
        let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
        let cache=model.denoiser.prepare(source.clone(),source,&dre_core::BatchLayout::new(layout,&device));
        let pairs=model.denoiser.source_pairs(&plan);
        let mut pointers=PointerState::masked(&context);
        let mut annotations=SoftState::initial(&plan,&slots,r,None,&device);
        let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
        let supplied=pointers.circuit_evidence(&slots.slot_valid);
        let mut retained=RetainedAnswer::empty(1,4,r,&device);
        let mut masked=Tensor::zeros([1,4,6],&device);let mut previous=None;let mut frames=Vec::new();
        // The dense graph is the real CPU oracle for the production CSR operation.
        for round in 0..REFINEMENT_ROUNDS{
            let query=model.denoiser.queries_pointer_retained(&pairs,&cache,&slots,&annotations,&pointers,&context,&retained,&masked);
            let outside=slots.outside_document(0..4);
            let first=model.denoiser.sparse_global_attention_1.forward(query,&cache.early_bank,outside.clone());
            let adjacency=Tensor::<3,Bool>::from_data(TensorData::new(plan.dense_adjacency(),[1,4,4]),&device);
            let graph=model.denoiser.graph.forward_dense(first,adjacency);
            let second=model.denoiser.sparse_global_attention_2.forward(graph,&cache.final_bank,outside.clone());
            let hidden=model.denoiser.head_norm.forward(second);
            let evidence=|linear:&burn::nn::Linear,keys:&Tensor<3>|
                (linear.forward(hidden.clone()).matmul(keys.clone().swap_dims(1,2))/(512.0f64).sqrt())
                    .mask_fill(outside.clone(),f32::NEG_INFINITY);
            let output=PointerStepOutput{annotations:StepOutput{
                relation:model.denoiser.relation_head.forward(hidden.clone()).mul_scalar(1.0+round as f64/8.0),
                evidence_start:evidence(&model.denoiser.evidence_start_query,&cache.evidence_start_keys),
                evidence_end:evidence(&model.denoiser.evidence_end_query,&cache.evidence_end_keys),
            },pointers:model.denoiser.pointer_head.logits(hidden.clone(),&context,0..4),hidden};
            let (frame,history)=refinement_transition(&annotations,&pointers,output,&mut retained,previous.as_ref(),
                &context,&model.denoiser,&tables,&supplied,&config.schedule(),&model.refinement_decider,config.no_relation_label(),&slots.slot_valid,round,None,false);
            annotations=frame.annotations.clone();pointers=frame.pointers.clone();masked=frame.remasked.clone();
            previous=Some(history);frames.push(frame);
        }
        let last=frames.last().unwrap().output.clone();
        let episode=ScheduledPointerOutput{output:PointerDenoiseOutput{annotations,pointers,last:Some(last),steps:8},
            rounds:frames,retained,slot_steps:vec![8,8,0,0],average_steps:8.0};
        let before:Vec<_>=episode.rounds.iter().map(|frame|values(&frame.output.hidden)).collect();
        let writing=burn::tensor::activation::softmax(episode.rounds[0].output.annotations.relation.clone(),2);
        assert_ne!(values(&writing),values(&burn::tensor::activation::softmax(episode.rounds[7].output.annotations.relation.clone(),2)));
        let batch=batch(&model,&plan,&context,&pairs,&docs,&episode).unwrap();
        assert_eq!(batch.plan.batch(),8);
        for round in 0..8{
            let posterior=batch.retained.relation_posterior.clone().slice([round..round+1,0..2,0..r]);
            assert_eq!(values(&posterior),values(&writing.clone().slice([0..1,0..2,0..r])));
        }
        let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,&batch.context,&batch.pointers,&batch.output,
            &batch.conditional_tokens,Some(&batch.retained));
        let boundary=model.boundary_pair_scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()]);
        let prepared=prepare_head_batch(&model,&config,&batch.plan,&batch.pairs,&batch.context,&batch.output,&batch.circuit,&batch.supplied,
            &candidates,&boundary,&batch.documents,None,None,Some(&batch.retained)).unwrap();
        let decisions=decide_outputs(&model,&config,&batch.plan,&batch.context,&candidates,&prepared,false).unwrap();
        assert_eq!(prepared.fact_rows.len(),16);assert!(decisions.labels.iter().all(|&label|label==1));
        assert!(decisions.fact_probabilities.iter().all(|value|value.is_finite()));
        let readouts=readouts(&prepared,&decisions,&config.ontology.labels,8).unwrap();
        assert_eq!(readouts.iter().map(|readout|readout.round).collect::<Vec<_>>(),(1..=8).collect::<Vec<_>>());
        assert_eq!(before,episode.rounds.iter().map(|frame|values(&frame.output.hidden)).collect::<Vec<_>>());
        assert!(values(&episode.output.pointers.observed).iter().all(|&value|value==0.0));
        let report=statistics(&episode,&plan).unwrap().report();
        assert_eq!(report["mean_executed_rounds"],8.0);
        assert_eq!(report["rounds"][0]["accepted"],json!([2,0,0,0]));
        assert_eq!(report["rounds"][7]["eligible"],json!([0,0,0,0,0,0]));
        assert!(report["rounds"][7]["remask_rate"][0].is_null());
        assert!(report["rounds"].as_array().unwrap().iter().all(|round|round["executed_slots"]==2));
    }

    #[test]
    fn exp004_refinement_aggregate_rates_use_actual_action_denominators_cpu(){
        let mut a=RefinementDiagnostics{slots:2,executed_round_sum:16,
            rounds:vec![RoundRemaskStatistics{round:1,remasked:[1,0,0,0,0,0],eligible:[2,0,0,0,0,0],
                executed_slots:2,accepted:[0,2,2,0],..Default::default()}]};
        let b=RefinementDiagnostics{slots:1,executed_round_sum:8,
            rounds:vec![RoundRemaskStatistics{round:1,remasked:[1,0,0,0,0,0],eligible:[1,0,0,0,0,0],
                executed_slots:1,accepted:[1,0,0,0],..Default::default()}]};
        a.add(&b);let report=a.report();
        assert_eq!(report["mean_executed_rounds"],8.0);assert_eq!(report["rounds"][0]["executed_slots"],3);
        assert_eq!(report["rounds"][0]["accepted"],json!([1,2,2,0]));
        assert_eq!(report["rounds"][0]["remask_rate"][0],2.0/3.0);assert!(report["rounds"][0]["remask_rate"][1].is_null());
        assert!(RefinementDiagnostics::default().report()["mean_executed_rounds"].is_null());
    }
}
