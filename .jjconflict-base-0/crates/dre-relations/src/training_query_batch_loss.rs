//! Physical-batch losses retain independent document normalization and evidence sampling.
use super::{JointDenoiserLoss,QueryRefinement};
use super::super::RelationTargets;
use crate::denoiser::AnnotationDenoiser;
use super::super::query::SpanTarget;
use crate::pointer::{PointerEndpoint,PointerLogits,SourcePointerContext};
use crate::state::DenoiseSchedule;
use crate::joint_circuit::JointGoldEvents;
use burn::prelude::*;
use burn::tensor::{DType,IndexingUpdateOp,activation::log_softmax};
use rand::{Rng,rngs::StdRng};
use std::collections::{BTreeSet,HashMap};

/// Exact supervision for real slots of one document in the physical query tensors.
pub struct QueryLossDocument {
    pub row:usize,
    pub queries:std::ops::Range<usize>,
    pub pointer_alternatives:Vec<[Vec<PointerEndpoint>;4]>,
    pub pointer_weights:Vec<[f32;4]>,
    /// Each inner list contains equivalent coordinates of one exact raw mention.
    pub mentions:Vec<Vec<SpanTarget>>,
}

#[derive(Clone,Copy,PartialEq,Eq,Hash)]
struct Boundary {field:usize,owner:usize,endpoint:PointerEndpoint}
#[derive(Default)]
struct Boundaries {
    indices:HashMap<Boundary,usize>,
    query:Vec<i32>,source:Vec<i32>,byte:Vec<i32>,
}

struct PreparedBatchLoss {
    evidence_start:Tensor<2,Int>,evidence_end:Tensor<2,Int>,evidence_weight:Tensor<1>,evidence_owners:Tensor<1,Int>,evidence_count:usize,
    query_indices:Tensor<1,Int>,source_indices:Tensor<1,Int>,byte_indices:Tensor<2,Int>,boundary_count:usize,
    query_owners:Tensor<1,Int>,query_count:usize,
    source_byte_scores:Option<Tensor<2>>,source_byte_outside:Option<Tensor<2,Bool>>,
    pointer_indices:Tensor<1,Int>,pointer_weight:Tensor<1>,pointer_count:usize,
    pointer_slot_owners:Tensor<1,Int>,mention_slot_owners:Tensor<1,Int>,
    mention_start:Tensor<1,Int>,mention_end:Tensor<1,Int>,mention_owner:Tensor<1,Int>,
    mention_normalizer:Tensor<1>,mention_weight:Tensor<1>,mentions:usize,mention_scores:usize,
    mention_events:Option<JointGoldEvents>,mention_event_indices:Tensor<1,Int>,
}

fn debug_indices(values:&[i32],axis:usize,name:&str) {
    debug_assert!(values.iter().all(|&index|index>=0&&(index as usize)<axis),
        "{name} must index the actual target axis {axis}");
}

fn validate_endpoint(context:&SourcePointerContext,row:usize,query:usize,endpoint:PointerEndpoint) {
    debug_assert!(row<context.slot_documents.len()&&query<context.slot_documents[row].len());
    debug_assert!(endpoint.token<=context.none&&endpoint.byte_offset<context.byte_classes);
    if endpoint.token==context.none {assert_eq!(endpoint.byte_offset,0);return;}
    let token=context.token_offsets.get(row).and_then(|tokens|tokens.get(endpoint.token)).and_then(Option::as_ref)
        .expect("loss boundary must name a source token");
    assert_eq!(context.slot_documents[row][query],Some(token.document),"loss boundary must remain in its document");
    assert!(token.valid_offsets.binary_search(&endpoint.byte_offset).is_ok(),"loss boundary must use a UTF-8 byte position");
}

impl PreparedBatchLoss {
    fn new(refinement:&QueryRefinement,context:&SourcePointerContext,targets:&RelationTargets,
        documents:&[QueryLossDocument],rngs:&mut[StdRng])->Self {
        let [batch,per_row,positions]=context.prior.dims();
        let slots=batch*per_row;let labels=targets.label_count;let device=context.values.device();
        assert_eq!((targets.batch,targets.slots_per_row),(batch,per_row));
        assert_eq!(documents.len(),rngs.len());
        assert_eq!(refinement.initial_pointers.observed.dims(),[batch,per_row,4]);
        debug_assert_eq!(positions,context.none+1);
        debug_assert_eq!(targets.weights.len(),slots);
        debug_assert_eq!(targets.label_sets.len(),slots);
        debug_assert_eq!(targets.evidence_sets.len(),slots);
        debug_assert_eq!(targets.document_first.len(),slots);
        debug_assert_eq!(context.values.dims()[..2],[batch,positions]);
        debug_assert_eq!(context.byte_outside.dims(),[batch,positions,context.byte_classes]);
        debug_assert_eq!(context.slot_documents.len(),batch);
        debug_assert!(context.slot_documents.iter().all(|row|row.len()==per_row));
        for round in &refinement.rounds {
            debug_assert_eq!(round.output.annotations.relation.dims(),[batch,per_row,labels]);
            debug_assert_eq!(round.output.annotations.evidence_start.dims(),[batch,per_row,context.none]);
            debug_assert_eq!(round.output.annotations.evidence_end.dims(),[batch,per_row,context.none]);
            for field in 0..4 {
                debug_assert_eq!(round.output.pointers.token[field].dims(),[batch,per_row,positions]);
                debug_assert_eq!(round.output.pointers.byte_queries[field].dims(),[batch,per_row,context.values.dims()[2]]);
            }
        }
        let mut selected=vec![false;slots];
        let mut evidence_start=targets.document_first.clone();let mut evidence_end=evidence_start.clone();
        let mut evidence_weight=vec![0.0;slots];
        let mut boundaries=Boundaries::default();
        let mut pointer_indices=Vec::new();let mut pointer_owners=Vec::new();let mut pointer_inverse=Vec::new();
        let mut raw_pointer_weight=vec![0.0;4*slots];let mut pointer_groups=vec![0i32;4*slots];
        let mut pointer_group_indices=Vec::new();
        let mut mention_start=Vec::new();let mut mention_end=Vec::new();let mut mention_owner=Vec::new();
        let mut mention_slots=Vec::new();
        let mut mention_normalizer=Vec::new();let mut mention_weight=Vec::new();
        let mut event_ids=HashMap::new();let mut event_queries=Vec::new();let mut event_values=Vec::new();
        let mut event_groups=Vec::new();let mut event_known=Vec::new();let mut mention_event_indices=Vec::new();
        let mut insert=|field:usize,owner:usize,endpoint:PointerEndpoint| {
            debug_assert!(field<4&&owner<slots&&endpoint.token<positions&&endpoint.byte_offset<context.byte_classes);
            debug_assert!(endpoint.byte_offset<=i32::MAX as usize);
            let boundary=Boundary {field,owner,endpoint};
            match boundaries.indices.entry(boundary) {
                std::collections::hash_map::Entry::Occupied(entry)=>*entry.get(),
                std::collections::hash_map::Entry::Vacant(entry)=> {
                    let index=boundaries.query.len();let field_query=field*slots+owner;
                    debug_assert!(index<=i32::MAX as usize&&field_query<4*slots&&field_query<=i32::MAX as usize);
                    debug_assert!((owner/per_row)*positions+endpoint.token<=i32::MAX as usize);
                    entry.insert(index);
                    boundaries.query.push(field_query as i32);
                    boundaries.source.push(((owner/per_row)*positions+endpoint.token) as i32);
                    boundaries.byte.push(endpoint.byte_offset as i32);index
                }
            }
        };
        for (document_index,(document,rng)) in documents.iter().zip(rngs).enumerate() {
            let range=&document.queries;
            assert!(document.row<batch&&range.start<=range.end&&range.end<=per_row);
            assert_eq!(document.pointer_alternatives.len(),range.len());
            assert_eq!(document.pointer_weights.len(),range.len());
            let first=document.row*per_row+range.start;let end=document.row*per_row+range.end;
            let evidence_mass=(first..end).map(|flat|targets.evidence_weight(flat)).sum::<f32>().max(1.0);
            for (local,query) in range.clone().enumerate() {
                let flat=document.row*per_row+query;
                assert!(!selected[flat],"loss documents must not overlap query slots");selected[flat]=true;
                let spans=&targets.evidence_sets[flat];
                if !spans.is_empty() {
                    let (start,end)=spans[if spans.len()==1 {0}else{rng.random_range(0..spans.len())}];
                    debug_assert!(start<=end&&end<context.none&&end<=i32::MAX as usize);
                    evidence_start[flat]=start as i32;evidence_end[flat]=end as i32;
                }
                evidence_weight[flat]=targets.evidence_weight(flat)/evidence_mass;
                for field in 0..4 {
                    let weight=document.pointer_weights[local][field];
                    assert!(weight.is_finite()&&weight>=0.0,"pointer loss weight must be finite and nonnegative");
                    let choices=document.pointer_alternatives[local][field].iter().copied().collect::<BTreeSet<_>>();
                    let owner=field*slots+flat;let group=document_index*4+field;
                    debug_assert!(owner<4*slots&&owner<=i32::MAX as usize);
                    debug_assert!(group<documents.len()*4&&group<=i32::MAX as usize);
                    pointer_groups[owner]=group as i32;
                    if weight==0.0||choices.is_empty() {continue;}
                    raw_pointer_weight[owner]=weight;
                    let inverse=1.0/choices.len() as f32;
                    for endpoint in choices {
                        validate_endpoint(context,document.row,query,endpoint);
                        pointer_indices.push(insert(field,flat,endpoint) as i32);
                        pointer_owners.push(owner as i32);pointer_inverse.push(inverse);
                        pointer_group_indices.push(group as i32);
                    }
                }
            }
            if range.is_empty() {continue;}
            let owner=context.slot_documents[document.row][range.start].expect("mention queries must name a document");
            assert!(range.clone().all(|query|context.slot_documents[document.row][query]==Some(owner)));
            let available=document.mentions.iter().filter(|group|!group.is_empty()).count();
            for alternatives in document.mentions.iter().filter(|group|!group.is_empty()) {
                let mut spans=Vec::with_capacity(alternatives.len());let mut raw=None;
                for &span in alternatives {
                    assert!(span.start.token<context.none&&span.end.token<context.none&&span.start.token<=span.end.token);
                    validate_endpoint(context,document.row,range.start,span.start);
                    validate_endpoint(context,document.row,range.start,span.end);
                    let start=context.raw_offset(document.row,span.start).unwrap();let end=context.raw_offset(document.row,span.end).unwrap();
                    assert!(start<end);
                    assert!(raw.is_none_or(|previous|previous==(start,end)),"mention representations must describe the same raw interval");
                    raw=Some((start,end));if !spans.contains(&span) {spans.push(span);}
                }
                let mention=mention_normalizer.len();
                debug_assert!(mention<=i32::MAX as usize);
                mention_normalizer.push(((2*range.len()) as f32).ln());mention_weight.push(1.0/available as f32);
                mention_slots.push((document.row*per_row+range.start) as i32);
                for query in range.clone() {for first in [0,2] {for span in &spans {
                    let flat=document.row*per_row+query;
                    mention_start.push(insert(first,flat,span.start) as i32);
                    mention_end.push(insert(first+1,flat,span.end) as i32);
                    mention_owner.push(mention as i32);
                    let key=(flat,first,span.start.token,span.end.token);
                    let next=event_queries.len();
                    let event=*event_ids.entry(key).or_insert_with(|| {
                        event_queries.push(flat as i64);event_groups.push(next as i64);
                        let mut values=[0i64;5];values[first+1]=span.start.token as i64;values[first+2]=span.end.token as i64;
                        event_values.extend(values);
                        let mut known=[false;5];known[first+1]=true;known[first+2]=true;event_known.extend(known);
                        next
                    });
                    mention_event_indices.push(event as i32);
                }}}
            }
        }
        // Zero-loss and padded query rows never enter a softmax, including entirely masked rows.
        let evidence_owners=(0..slots).filter(|&owner|evidence_weight[owner]>0.0).collect::<Vec<_>>();
        let evidence_count=evidence_owners.len();
        debug_assert!(evidence_owners.iter().all(|&owner|owner<slots&&owner<=i32::MAX as usize));
        let evidence_weight=evidence_owners.iter().map(|&owner|evidence_weight[owner]).collect::<Vec<_>>();
        let evidence_start=evidence_owners.iter().map(|&owner|evidence_start[owner]).collect::<Vec<_>>();
        let evidence_end=evidence_owners.iter().map(|&owner|evidence_end[owner]).collect::<Vec<_>>();
        debug_indices(&evidence_start,context.none,"evidence start");
        debug_indices(&evidence_end,context.none,"evidence end");
        let pointer_count=pointer_indices.len();let mention_scores=mention_start.len();let mentions=mention_normalizer.len();
        let boundary_count=boundaries.query.len();
        debug_assert_eq!(boundaries.source.len(),boundary_count);
        debug_assert_eq!(boundaries.byte.len(),boundary_count);
        debug_indices(&boundaries.query,4*slots,"original field-query");
        debug_indices(&boundaries.source,batch*positions,"original source token");
        debug_indices(&boundaries.byte,context.byte_classes,"local byte");
        debug_indices(&pointer_indices,boundary_count,"pointer boundary");
        debug_indices(&pointer_owners,4*slots,"pointer field-query");
        debug_indices(&pointer_group_indices,documents.len()*4,"pointer document-field group");
        if !documents.is_empty() {debug_indices(&pointer_groups,documents.len()*4,"all document-field groups");}
        debug_indices(&mention_start,boundary_count,"mention start boundary");
        debug_indices(&mention_end,boundary_count,"mention end boundary");
        debug_indices(&mention_owner,mentions,"mention alternative group");
        let mut query_map=vec![usize::MAX;if boundary_count>0 {4*slots}else{0}];
        let mut source_map=vec![usize::MAX;if boundary_count>0 {batch*positions}else{0}];
        let mut query_owners=Vec::with_capacity(boundary_count.min(4*slots));
        let mut source_owners=Vec::with_capacity(boundary_count.min(batch*positions));
        for index in 0..boundary_count {
            let query=boundaries.query[index] as usize;let source=boundaries.source[index] as usize;
            if query_map[query]==usize::MAX {query_map[query]=query_owners.len();query_owners.push(query as i32);}
            if source_map[source]==usize::MAX {source_map[source]=source_owners.len();source_owners.push(source as i32);}
            debug_assert!(query_map[query]<query_owners.len()&&source_map[source]<source_owners.len());
            debug_assert!(query_map[query]<=i32::MAX as usize&&source_map[source]<=i32::MAX as usize);
            boundaries.query[index]=query_map[query] as i32;boundaries.source[index]=source_map[source] as i32;
        }
        let query_count=query_owners.len();
        debug_indices(&query_owners,4*slots,"selected original field-query");
        debug_indices(&source_owners,batch*positions,"selected original source token");
        debug_indices(&boundaries.query,query_count,"compact field-query");
        debug_indices(&boundaries.source,source_owners.len(),"compact source token");
        let (source_byte_scores,source_byte_outside)=if boundary_count==0 {(None,None)}else{
            let hidden=context.values.dims()[2];
            let count=source_owners.len();
            let owners=crate::plan::int(source_owners,[count],&device);
            let scores=context.values.clone().cast(DType::F32).reshape([batch*positions,hidden]).select(0,owners.clone())
                .matmul(context.offset_features.clone().cast(DType::F32).transpose());
            let outside=context.byte_outside.clone().reshape([batch*positions,context.byte_classes]).select(0,owners);
            (Some(scores),Some(outside))
        };
        let int=|values,shape|crate::plan::int(values,shape,&device);
        let weights=Tensor::<1>::from_data(TensorData::new(raw_pointer_weight,[4*slots]),&device)
            *refinement.initial_pointers.observed.clone().reshape([slots,4]).swap_dims(0,1).reshape([4*slots]).neg().add_scalar(1.0);
        let groups=int(pointer_groups,[4*slots]);
        let mass=if documents.is_empty() {Tensor::zeros([0],&device)}else{
            Tensor::<1>::zeros([documents.len()*4],&device).select_assign(0,groups,weights.clone(),IndexingUpdateOp::Add)
        };
        let pointer_weight=if pointer_count==0 {Tensor::zeros([0],&device)}else{
            let owners=int(pointer_owners,[pointer_count]);let groups=int(pointer_group_indices,[pointer_count]);
            let mass=mass.clone().mask_fill(mass.equal_elem(0.0),1.0);
            weights.select(0,owners)/mass.select(0,groups)
                *Tensor::from_data(TensorData::new(pointer_inverse,[pointer_count]),&device)
        };
        let pointer_slot_owners=pointer_indices.iter().map(|&index| {
            let compact=boundaries.query[index as usize] as usize;query_owners[compact]%(slots as i32)
        }).collect::<Vec<_>>();
        Self {
            evidence_start:crate::plan::int(evidence_start,[evidence_count,1],&device),
            evidence_end:crate::plan::int(evidence_end,[evidence_count,1],&device),
            evidence_weight:Tensor::from_data(TensorData::new(evidence_weight,[evidence_count]),&device),
            evidence_owners:int(evidence_owners.into_iter().map(|owner|owner as i32).collect(),[evidence_count]),evidence_count,
            query_indices:int(boundaries.query,[boundary_count]),
            source_indices:int(boundaries.source,[boundary_count]),byte_indices:crate::plan::int(boundaries.byte,[boundary_count,1],&device),boundary_count,
            query_owners:int(query_owners,[query_count]),query_count,source_byte_scores,source_byte_outside,
            pointer_indices:int(pointer_indices,[pointer_count]),pointer_weight,pointer_count,
            pointer_slot_owners:int(pointer_slot_owners,[pointer_count]),mention_slot_owners:int(mention_slots,[mentions]),
            mention_start:int(mention_start,[mention_scores]),mention_end:int(mention_end,[mention_scores]),
            mention_owner:int(mention_owner,[mention_scores]),mention_normalizer:Tensor::from_data(TensorData::new(mention_normalizer,[mentions]),&device),
            mention_weight:Tensor::from_data(TensorData::new(mention_weight,[mentions]),&device),mentions,mention_scores,
            mention_events:(!event_queries.is_empty()).then(|| {
                let groups=event_queries.len();
                JointGoldEvents::from_host(event_queries,event_values,event_groups,event_known,groups,&device)
            }),
            mention_event_indices:int(mention_event_indices,[mention_scores]),
        }
    }
    fn boundary_nll(&self,logits:&PointerLogits,context:&SourcePointerContext,chunk:usize)->Tensor<1> {
        let count=self.boundary_count;let device=context.values.device();
        if count==0 {return Tensor::zeros([0],&device);}
        let [batch,per_row,_]=logits.token[0].dims();let slots=batch*per_row;
        let hidden=context.values.dims()[2];
        let offsets=context.offset_features.clone().cast(DType::F32).transpose();
        let query=Tensor::cat(logits.byte_queries.to_vec(),0).cast(DType::F32).reshape([4*slots,hidden])
            .select(0,self.query_owners.clone()).matmul(offsets);
        let source=self.source_byte_scores.as_ref().expect("prepared source byte projection");
        let outside=self.source_byte_outside.as_ref().expect("prepared source byte mask");
        let mut results=Vec::with_capacity(count.div_ceil(chunk.max(1)));
        for first in (0..count).step_by(chunk.max(1)) {
            let end=(first+chunk.max(1)).min(count);let size=end-first;
            let query_indices=self.query_indices.clone().slice([first..end]);
            let source_indices=self.source_indices.clone().slice([first..end]);
            let byte_indices=self.byte_indices.clone().slice([first..end]);
            let byte=((query.clone().select(0,query_indices)+source.clone().select(0,source_indices.clone()))/(hidden as f64).sqrt())
                .mask_fill(outside.clone().select(0,source_indices),f32::NEG_INFINITY);
            let picked=log_softmax(byte,1).gather(1,byte_indices).reshape([size]);
            results.push(picked.neg());
        }
        if results.len()==1 {results.pop().unwrap()}else{Tensor::cat(results,0)}
    }
    fn mention_loss(&self,nll:Tensor<1>,event_log_probability:Tensor<1>,active:&Tensor<1>)->Tensor<1> {
        let device=nll.device();
        if self.mentions==0 {return Tensor::zeros([1],&device);}
        let scores=event_log_probability.select(0,self.mention_event_indices.clone())
            -(nll.clone().select(0,self.mention_start.clone())+nll.select(0,self.mention_end.clone()));
        // The detached per-mention shift cancels algebraically, avoiding a Max backward graph.
        let plain=scores.clone().inner();
        let maximum=Tensor::<1>::full([self.mentions],f32::NEG_INFINITY,&plain.device())
            .select_assign(0,self.mention_owner.clone().inner(),plain,IndexingUpdateOp::Max);
        let maximum=maximum.clone().mask_fill(maximum.equal_elem(f32::NEG_INFINITY),0.0);
        let maximum=if device.is_autodiff() {maximum.autodiff()}else{maximum};
        let exponentials=(scores-maximum.clone().select(0,self.mention_owner.clone())).exp();
        let total=Tensor::<1>::zeros([self.mentions],&device)
            .select_assign(0,self.mention_owner.clone(),exponentials,IndexingUpdateOp::Add);
        (((total.log()+maximum).neg()+self.mention_normalizer.clone())*self.mention_weight.clone()
            *active.clone().select(0,self.mention_slot_owners.clone())).sum()
    }
}

impl AnnotationDenoiser {
    /// Sum document means for retained evidence, conditional bytes and exact partial-event coverage.
    /// `rngs` retain the exact per-document evidence-sampling advances for subsequent energy supervision.
    #[allow(clippy::too_many_arguments)]
    pub fn joint_query_batch_loss(&self,mut refinement:QueryRefinement,context:&SourcePointerContext,
        targets:&RelationTargets,documents:&[QueryLossDocument],schedule:&DenoiseSchedule,
        rngs:&mut[StdRng],boundary_chunk:usize)->JointDenoiserLoss {
        let prepared=PreparedBatchLoss::new(&refinement,context,targets,documents,rngs);
        let device=context.values.device();let [batch,per_row,_]=context.prior.dims();let slots=batch*per_row;
        let steps=refinement.rounds.len();assert!(steps>0);
        let mention_events=prepared.mention_events.as_ref()
            .map(|events|refinement.rounds[0].circuit.prepare_events(events,&refinement.rounds[0].supplied));
        let mut evidence=Tensor::zeros([1],&device);let mut pointer=evidence.clone();let mut mention=evidence.clone();
        for (round_index,round) in refinement.rounds.iter().enumerate() {
            let output=&round.output;
            let active=round.active.clone().reshape([slots]);
            if prepared.evidence_count>0 {
                let pick=|logits:Tensor<3>,indices:&Tensor<2,Int>| {
                    let positions=logits.dims()[2];
                    log_softmax(logits.reshape([slots,positions]).select(0,prepared.evidence_owners.clone()).cast(DType::F32),1)
                        .gather(1,indices.clone()).reshape([prepared.evidence_count])
                };
                evidence=evidence-((pick(output.annotations.evidence_start.clone(),&prepared.evidence_start)
                    +pick(output.annotations.evidence_end.clone(),&prepared.evidence_end))*prepared.evidence_weight.clone()
                    *active.clone().select(0,prepared.evidence_owners.clone())).sum();
            }
            if prepared.boundary_count>0 {
                let nll=prepared.boundary_nll(&output.pointers,context,boundary_chunk);
                if prepared.pointer_count>0 {pointer=pointer+(nll.clone().select(0,prepared.pointer_indices.clone())*prepared.pointer_weight.clone()
                    *active.clone().select(0,prepared.pointer_slot_owners.clone())).sum();}
                if let Some(events)=&mention_events {
                    dre_core::profile::memory_phase("mention_coverage_joint_begin",&device,
                        ||format!("{{\"layout_round\":{},\"events\":{}}}",round_index+1,events.groups()));
                    let event_log_probability=round.joint_event_nll(events).neg();
                    dre_core::profile::memory_phase("mention_coverage_joint_end",&device,
                        ||format!("{{\"layout_round\":{},\"events\":{}}}",round_index+1,events.groups()));
                    mention=mention+prepared.mention_loss(nll,event_log_probability,&active);
                }
            }
        }
        JointDenoiserLoss {evidence:evidence/schedule.steps as f64,
            pointer:pointer/schedule.steps as f64,mention:mention/schedule.steps as f64,
            last:refinement.rounds.pop().expect("positive refinement depth").output}
    }
}

#[cfg(test)]
#[path="training_query_batch_tests.rs"]
mod tests;
