//! Exact one-to-one query matching and source-rated query supervision.
#[cfg(test)]
use burn::prelude::*;
#[cfg(test)]
use burn::tensor::activation::log_softmax;
#[cfg(test)]
use burn::tensor::DType;
use crate::pointer::PointerEndpoint;
#[cfg(test)]
use crate::pointer::{PointerHead, PointerLogits, SourcePointerContext};
use super::{RelationTargets, TargetEligibility};
use crate::SlotPlan;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanTarget { pub start: PointerEndpoint, pub end: PointerEndpoint }

#[derive(Debug, Clone)]
pub struct QueryGold {
    pub label: usize,
    pub subject: Vec<SpanTarget>,
    pub object: Vec<SpanTarget>,
    /// Inclusive row-token evidence alternatives.
    pub evidence: Vec<(usize,usize)>,
}

#[derive(Debug, Clone)]
pub struct QueryMatch {
    pub query: usize,
    pub gold: usize,
    pub subject: SpanTarget,
    pub object: SpanTarget,
}

#[derive(Debug, Clone, Default)]
pub struct QueryMatching {
    pub matches: Vec<QueryMatch>,
    pub unavailable_gold: usize,
    pub overflow_gold: usize,
}

/// Rectangular minimum-cost assignment. Every member of the smaller side is matched.
/// The result has one entry per cost row; unmatched rows occur only when rows exceed columns.
pub fn hungarian(cost: &[Vec<f64>]) -> Result<Vec<Option<usize>>,String> {
    let original_rows=cost.len();
    if original_rows==0 {return Ok(Vec::new());}
    let original_columns=cost[0].len();
    if cost.iter().any(|row|row.len()!=original_columns || row.iter().any(|x|!x.is_finite())) {
        return Err("matching requires a rectangular finite cost matrix".into());
    }
    if original_columns==0 {return Ok(vec![None;original_rows]);}
    let transposed=original_rows>original_columns;
    let (rows,columns)=if transposed {(original_columns,original_rows)}else{(original_rows,original_columns)};
    let mut u=vec![0.0;rows+1];
    let mut v=vec![0.0;columns+1];
    let mut p=vec![0usize;columns+1];
    let mut way=vec![0usize;columns+1];
    let mut minimum=vec![0.0;columns+1];
    let mut used=vec![false;columns+1];
    for row in 1..=rows {
        p[0]=row;
        minimum.fill(f64::INFINITY);
        used.fill(false);
        let mut column=0;
        loop {
            used[column]=true;
            let current=p[column];
            let mut delta=f64::INFINITY;
            let mut next=0;
            for candidate in 1..=columns {
                if used[candidate] {continue;}
                let value=if transposed {cost[candidate-1][current-1]}else{cost[current-1][candidate-1]};
                let reduced=value-u[current]-v[candidate];
                if !reduced.is_finite() {return Err("matching cost range exceeds finite arithmetic".into());}
                if reduced<minimum[candidate] {minimum[candidate]=reduced;way[candidate]=column;}
                if minimum[candidate]<delta {delta=minimum[candidate];next=candidate;}
            }
            for candidate in 0..=columns {
                if used[candidate] {u[p[candidate]]+=delta;v[candidate]-=delta;}
                else {minimum[candidate]-=delta;}
            }
            column=next;
            if p[column]==0 {break;}
        }
        loop {
            let previous=way[column];
            p[column]=p[previous];
            column=previous;
            if column==0 {break;}
        }
    }
    let mut assignment=vec![None;original_rows];
    for column in 1..=columns {
        if p[column]==0 {continue;}
        debug_assert!(p[column]<=rows,"Hungarian row assignment is outside the rectangular cost matrix");
        if transposed {assignment[column-1]=Some(p[column]-1);}
        else {assignment[p[column]-1]=Some(column-1);}
    }
    Ok(assignment)
}

/// Sparse score accessors describe one document's physical query indices.
/// Endpoint NLL includes both token and byte distributions, with bytes conditioned on the gold token.
pub fn match_queries(
    gold:&[QueryGold],queries:&[usize],
    relation_nll:impl Fn(usize,usize)->f64,
    endpoint_nll:impl Fn(usize,usize,PointerEndpoint)->f64,
)->Result<QueryMatching,String> {
    let mut seen=std::collections::HashSet::with_capacity(queries.len());
    for &query in queries {
        if !seen.insert(query) {return Err("query matching indices must be distinct".into());}
    }
    let usable=gold.iter().enumerate().filter(|(_,g)|!g.subject.is_empty()&&!g.object.is_empty()).collect::<Vec<_>>();
    let mut cost=Vec::with_capacity(usable.len());
    let mut alternatives=Vec::with_capacity(usable.len());
    for &(_,g) in &usable {
        let mut row_cost=Vec::with_capacity(queries.len());
        let mut row_alternatives=Vec::with_capacity(queries.len());
        for &query in queries {
            let best=|spans:&[SpanTarget],first:usize|->Result<(f64,usize),String> {
                let mut chosen=None;
                for (index,span) in spans.iter().enumerate() {
                    let score=endpoint_nll(query,first,span.start)+endpoint_nll(query,first+1,span.end);
                    if score.is_nan() {return Err("gold-token byte or boundary matching cost is NaN".into());}
                    if chosen.is_none_or(|(value,_)|score<value) {chosen=Some((score,index));}
                }
                Ok(chosen.expect("nonempty mention alternatives"))
            };
            let (subject_cost,subject)=best(&g.subject,0)?;
            let (object_cost,object)=best(&g.object,2)?;
            row_cost.push(relation_nll(query,g.label)+subject_cost+object_cost);
            row_alternatives.push((subject,object));
        }
        cost.push(row_cost);alternatives.push(row_alternatives);
    }
    let assignment=hungarian(&cost)?;
    debug_assert_eq!(assignment.len(),usable.len());
    debug_assert!(assignment.iter().flatten().all(|&column|column<queries.len()),
        "Hungarian column assignment is outside the supplied query list");
    debug_assert!({
        seen.clear();
        assignment.iter().flatten().all(|&column|seen.insert(column))
    },"Hungarian assignment must not reuse a query column");
    let mut result=QueryMatching {unavailable_gold:gold.len()-usable.len(),
        overflow_gold:usable.len().saturating_sub(queries.len()),matches:Vec::with_capacity(usable.len().min(queries.len()))};
    for (target,column) in assignment.into_iter().enumerate() {
        if let Some(column)=column {
            let (subject,object)=alternatives[target][column];
            let (gold_index,gold)=usable[target];
            result.matches.push(QueryMatch {query:queries[column],gold:gold_index,
                subject:gold.subject[subject],object:gold.object[object]});
        }
    }
    Ok(result)
}

#[derive(Debug,Clone,Default)]
pub struct QuerySupervision {
    pub labels:Vec<usize>,
    pub evidence:Vec<(usize,usize)>,
    pub relation_weight:f32,
}

impl RelationTargets {
    pub fn from_queries(plan:&SlotPlan,supervision:&[QuerySupervision],labels:usize,no_relation:usize)->Self {
        assert!(no_relation<labels,"query NO_RELATION label outside ontology");
        debug_assert!(labels<=i32::MAX as usize&&plan.tokens()<=i32::MAX as usize,
            "target label and source-token indices must fit the uploaded integer type");
        assert_eq!(supervision.len(),plan.batch()*plan.slots_per_row());
        let n=supervision.len();
        let mut result=Self {batch:plan.batch(),slots_per_row:plan.slots_per_row(),labels:vec![no_relation as i32;n],
            label_sets:vec![vec![no_relation];n],label_count:labels,weights:vec![0.0;n],evidence:vec![None;n],
            evidence_sets:vec![Vec::new();n],document_first:vec![0;n],
            eligibility:Some(TargetEligibility::none(plan))};
        for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
            let flat=row*plan.slots_per_row()+query;
            let target=&supervision[flat];
            let (first,last)=plan.document_range(row,slot.document);
            result.document_first[flat]=first as i32;
            assert!(target.relation_weight.is_finite()&&target.relation_weight>=0.0,"query relation weight must be finite and nonnegative");
            if target.relation_weight<=0.0 {continue;}
            assert!(!target.labels.is_empty() && target.labels.iter().all(|&label|label<labels));
            result.labels[flat]=target.labels[0] as i32;
            result.label_sets[flat].clear();
            for &label in &target.labels {
                if !result.label_sets[flat].contains(&label) {result.label_sets[flat].push(label);}
            }
            result.weights[flat]=target.relation_weight;
            for &(start,end) in &target.evidence {
                assert!(first<=start&&start<=end&&end<=last,"query evidence must remain inside its packed document");
                if !result.evidence_sets[flat].contains(&(start,end)) {result.evidence_sets[flat].push((start,end));}
            }
            result.evidence[flat]=result.evidence_sets[flat].first().copied();
            let eligible=result.eligibility.as_mut().unwrap();
            eligible.relation[flat]=true;eligible.evidence[flat]=!target.evidence.is_empty();
        }}
        result
    }

    /// Selects real slots from one physical row without changing source-token coordinates.
    pub fn slot_view(&self,row:usize,slots:std::ops::Range<usize>)->Self {
        assert!(row<self.batch,"target view row outside physical batch");
        assert!(slots.start<=slots.end&&slots.end<=self.slots_per_row,"target view outside physical slots");
        let width=slots.end-slots.start;
        let selected=row*self.slots_per_row+slots.start..row*self.slots_per_row+slots.end;
        Self {
            batch:1,slots_per_row:width,label_count:self.label_count,
            labels:self.labels[selected.clone()].to_vec(),
            label_sets:self.label_sets[selected.clone()].to_vec(),
            weights:self.weights[selected.clone()].to_vec(),
            evidence:self.evidence[selected.clone()].to_vec(),
            evidence_sets:self.evidence_sets[selected.clone()].to_vec(),
            document_first:self.document_first[selected.clone()].to_vec(),
            eligibility:self.eligibility.as_ref().map(|fields|TargetEligibility {
                relation:fields.relation[selected.clone()].to_vec(),
                evidence:fields.evidence[selected.clone()].to_vec(),
                subject:fields.subject[selected.clone()].to_vec(),
                object:fields.object[selected].to_vec(),
            }),
        }
    }
}

/// Each inner list represents one exact raw mention using alternative source coordinates.
#[derive(Debug,Clone)]
pub struct MentionBoundaryDocument {
    pub row:usize,
    pub queries:(usize,usize),
    pub mentions:Vec<Vec<SpanTarget>>,
}

#[cfg(test)]
/// Exact mention likelihood under a uniform mixture of query and subject/object roles.
/// Caller supplies exhaustive Re-DocRED inventories only; missing representations add no loss.
pub fn mention_boundary_loss(
    head:&PointerHead,logits:&PointerLogits,context:&SourcePointerContext,
    circuit:&crate::joint_circuit::CircuitCall,supplied:&crate::joint_circuit::CircuitEvidence,
    documents:&[MentionBoundaryDocument],device:&Device,
)->Tensor<1> {
    let [batch,slots,positions]=logits.token[0].dims();
    let hidden=logits.byte_queries[0].dims()[2];
    assert_eq!(context.prior.dims(),[batch,slots,positions]);
    assert_eq!(positions,context.none+1);
    for field in 0..4 {
        assert_eq!(logits.token[field].dims(),[batch,slots,positions]);
        assert_eq!(logits.byte_queries[field].dims(),[batch,slots,hidden]);
    }
    let mut loss=Tensor::zeros([1],device);
    for doc in documents {
        let (q0,q1)=doc.queries;
        assert!(doc.row<batch&&q0<=q1&&q1<=slots);
        if q0==q1||doc.mentions.iter().all(Vec::is_empty) {continue;}
        let document=context.slot_documents[doc.row][q0].expect("mention query must name a document");
        assert!((q0..q1).all(|query|context.slot_documents[doc.row][query]==Some(document)));
        let active=(q0..q1).map(|query|doc.row*slots+query).collect::<Vec<_>>();
        let indices=crate::plan::int(active.iter().map(|&value|value as i32).collect(),[active.len()],device);
        let compact=context.compact(doc.row,&indices,&active);
        let mut document_loss=Tensor::zeros([1],device);
        let mut mentions=0;
        for alternatives in &doc.mentions {
            if alternatives.is_empty() {continue;}
            let mut spans=Vec::with_capacity(alternatives.len());
            let mut raw=None;
            for &span in alternatives {
                assert!(span.start.token<context.none&&span.end.token<context.none);
                assert!(span.start.token<=span.end.token,"mention token order must follow the source");
                assert!([span.start,span.end].iter().all(|endpoint|
                    context.token_offsets[doc.row][endpoint.token].as_ref().is_some_and(|token|token.document==document)));
                let start=context.raw_offset(doc.row,span.start).expect("valid mention start");
                let end=context.raw_offset(doc.row,span.end).expect("valid mention end");
                assert!(start<end,"mention must have a nonempty raw interval");
                assert!(raw.is_none_or(|previous|previous==(start,end)),
                    "mention representations must describe the same raw interval");
                raw=Some((start,end));
                if !spans.contains(&span) {spans.push(span);}
            }
            let count=active.len()*spans.len();
            let mut owners=Vec::with_capacity(count);
            let mut source_indices:[Vec<i32>;2]=std::array::from_fn(|_|Vec::with_capacity(count));
            let mut byte_indices:[Vec<i32>;2]=std::array::from_fn(|_|Vec::with_capacity(count));
            for &owner in &active {for span in &spans {
                owners.push(owner as i32);
                for (boundary,endpoint) in [span.start,span.end].into_iter().enumerate() {
                    source_indices[boundary].push(endpoint.token as i32);
                    byte_indices[boundary].push(endpoint.byte_offset as i32);
                }
            }}
            let owners=crate::plan::int(owners,[count],device);
            let source_indices=source_indices.map(|values|crate::plan::int(values,[1,count],device));
            let byte_indices=byte_indices.map(|values|crate::plan::int(values,[1,count,1],device));
            let mut roles=Vec::with_capacity(2);
            for first in [0,2] {
                let mut values=Vec::with_capacity(count*5);let mut known=Vec::with_capacity(count*5);
                for _ in &active {for span in &spans {
                    let mut assignment=[0i64;5];assignment[first+1]=span.start.token as i64;assignment[first+2]=span.end.token as i64;
                    values.extend(assignment);let mut mask=[false;5];mask[first+1]=true;mask[first+2]=true;known.extend(mask);
                }}
                let events=crate::joint_circuit::JointGoldEvents::from_host(
                    active.iter().flat_map(|&owner|std::iter::repeat_n(owner as i64,spans.len())).collect(),
                    values,(0..count as i64).collect(),known,count,device);
                let token_log_probability=circuit.joint_event_nll(&events,supplied).neg();
                let boundary=|field:usize,index:usize| {
                    let query=logits.byte_queries[field].clone().reshape([batch*slots,hidden])
                        .select(0,owners.clone()).reshape([1,count,hidden]);
                    let bytes=head.byte_logits(query,&compact,source_indices[index].clone());
                    log_softmax(bytes.cast(DType::F32),2).gather(2,byte_indices[index].clone()).reshape([count])
                };
                roles.push(token_log_probability+boundary(first,0)+boundary(first+1,1));
            }
            let scores=Tensor::cat(roles,0);
            let maximum=scores.clone().max();let maximum=maximum.clone().mask_fill(maximum.equal_elem(f32::NEG_INFINITY),0.0);
            let pooled=(scores-maximum.clone()).exp().sum().log()+maximum;
            document_loss=document_loss-pooled+((2*active.len()) as f64).ln();
            mentions+=1;
        }
        if mentions>0 {loss=loss+document_loss/mentions as f64;}
    }
    loss
}

#[cfg(test)]
mod exp004_tests {
    use super::*;
    use crate::pointer::{PointerState, PointerTargets, SourcePointerDocument};

    fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {
        tensor.to_data().try_to_vec_as::<f32>().unwrap()
    }
    fn endpoint(token:usize,byte_offset:usize)->PointerEndpoint {PointerEndpoint {token,byte_offset}}
    fn coverage_loss(head:&PointerHead,logits:&PointerLogits,context:&SourcePointerContext,
        documents:&[MentionBoundaryDocument],device:&Device)->Tensor<1> {
        let [batch,queries,_]=context.prior.dims();let hidden=context.h_final.dims()[2];
        let mut circuit=crate::joint_circuit::JointCircuitConfig::new(hidden,2).with_states(1).init(device);
        for endpoint in &mut circuit.endpoints {
            endpoint.weight=burn::module::Param::from_tensor(Tensor::zeros([hidden,1],device));
            endpoint.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([1],device)));
        }
        let supplied=crate::joint_circuit::CircuitEvidence::empty(batch,queries,device);
        let valid=Tensor::<2>::ones([batch,queries],device);
        let call=circuit.call(Tensor::zeros([batch,queries,hidden],device),Tensor::zeros([batch,queries,2],device),
            &logits.token,&circuit.endpoint_tables(context),&valid,&supplied);
        mention_boundary_loss(head,logits,context,&call,&supplied,documents,device)
    }
    fn span(start:usize,end:usize)->SpanTarget {
        SpanTarget {start:endpoint(start,0),end:endpoint(end,1)}
    }
    fn fixture(text:&str,offsets:&[(usize,usize)],queries:usize,device:&Device)
        ->(SlotPlan,SourcePointerContext,PointerHead) {
        let layout=dre_core::DocumentLayout::one_document_per_row(&[offsets.len()],offsets.len());
        let plan=SlotPlan::queries(&layout,&[vec![queries]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,offsets.len(),2],device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text,token_offsets:offsets}],
            Tensor::zeros([2],device)).unwrap();
        (plan,context,PointerHead::new(2,device))
    }
    fn logits(context:&SourcePointerContext,queries:usize,device:&Device)->PointerLogits {
        PointerLogits {
            token:std::array::from_fn(|_|Tensor::zeros([1,queries,context.none+1],device).require_grad()),
            // These cached predictions are deliberately wrong for gold-token byte supervision.
            byte:std::array::from_fn(|_|Tensor::full([1,queries,context.byte_classes],99.0,device)),
            byte_queries:std::array::from_fn(|_|Tensor::zeros([1,queries,2],device).require_grad()),
        }
    }
    fn supervision(matching:&QueryMatching,gold:&[QueryGold],queries:usize)->Vec<QuerySupervision> {
        let mut targets=vec![QuerySupervision::default();queries];
        for matched in &matching.matches {
            targets[matched.query]=QuerySupervision {labels:vec![gold[matched.gold].label],
                evidence:gold[matched.gold].evidence.clone(),relation_weight:1.0};
        }
        targets
    }

    #[test]
    fn exp004_hungarian_is_global_and_handles_overflow() {
        assert_eq!(hungarian(&[vec![1.0,2.0],vec![1.1,100.0]]).unwrap(),vec![Some(1),Some(0)]);
        assert_eq!(hungarian(&[vec![1.0,10.0],vec![9.0,1.0],vec![100.0,100.0]]).unwrap(),
            vec![Some(0),Some(1),None]);
        assert_eq!(hungarian(&[vec![],vec![]]).unwrap(),vec![None,None]);
        assert!(hungarian(&[]).unwrap().is_empty());
        assert!(hungarian(&[vec![f64::NAN]]).is_err());
        assert!(hungarian(&[vec![f64::INFINITY]]).is_err());
        assert!(hungarian(&[vec![1.0],vec![1.0,2.0]]).is_err());
    }

    #[test]
    fn exp004_hungarian_drives_gradients_and_unmatched_partial_is_zero() {
        let device=Device::ndarray().autodiff();
        let (plan,context,head)=fixture("abc",&[(0,1),(1,2),(2,3)],3,&device);
        let relation=Tensor::<3>::from_data(TensorData::new(
            vec![0.0f32,-1.0,-1.1,0.0,-2.0,-100.0,100.0,-100.0,-100.0],[1,3,3]),&device).require_grad();
        let pointer=logits(&context,3,&device);
        let gold=vec![
            QueryGold {label:1,subject:vec![span(0,0)],object:vec![span(2,2)],evidence:vec![(0,0)]},
            QueryGold {label:2,subject:vec![span(0,0)],object:vec![span(2,2)],evidence:vec![(2,2)]},
        ];
        let cache=super::super::query_chain::QueryScoreCache::new(&head,relation.clone(),&pointer,&context,&gold,2);
        let matching=match_queries(&gold,&[0,1,2],|query,label|cache.relation_nll(query,label),
            |query,field,endpoint|cache.endpoint_nll(query,field,endpoint)).unwrap();
        assert_eq!(matching.matches.iter().map(|matched|(matched.gold,matched.query)).collect::<Vec<_>>(),
            vec![(0,1),(1,0)]);
        let targets=RelationTargets::from_queries(&plan,&supervision(&matching,&gold,3),3,0);
        assert_eq!(targets.relation_weight(2),0.0);
        assert_eq!(targets.evidence_weight(2),0.0);
        let mut alternatives:Vec<[Vec<PointerEndpoint>;4]>=(0..3).map(|_|std::array::from_fn(|_|Vec::new())).collect();
        let mut weights=vec![[0.0;4];3];
        for matched in &matching.matches {
            alternatives[matched.query]=[matched.subject.start,matched.subject.end,matched.object.start,matched.object.end].map(|value|vec![value]);
            weights[matched.query]=[1.0;4];
        }
        let pointer_targets=PointerTargets::new(&context,&alternatives,&weights,&device).unwrap();
        let evidence_start=Tensor::<3>::zeros([1,3,3],&device).require_grad();
        let evidence_end=Tensor::<3>::zeros([1,3,3],&device).require_grad();
        let tensors=targets.tensors(&device);
        let circuit=crate::joint_circuit::JointCircuitConfig::new(2,3).with_states(1).init(&device);
        let supplied=crate::joint_circuit::CircuitEvidence::empty(1,3,&device);
        let call=circuit.call(Tensor::zeros([1,3,2],&device),relation.clone(),&pointer.token,
            &circuit.endpoint_tables(&context),&plan.tensors(&device).slot_valid,&supplied);
        let mut owners=Vec::new();let mut values=Vec::new();
        for matched in &matching.matches {
            owners.push(matched.query as i64);
            values.extend([gold[matched.gold].label as i64,matched.subject.start.token as i64,matched.subject.end.token as i64,
                matched.object.start.token as i64,matched.object.end.token as i64]);
        }
        let events=crate::joint_circuit::JointGoldEvents::from_host_weighted(owners,values,vec![0,1],vec![true;10],2,vec![0.5;2],&device);
        let mut loss=call.joint_nll_from_call(&events,&supplied).0
            +super::super::evidence_loss(evidence_start.clone(),evidence_end.clone(),&tensors);
        for field in head.loss_fields(&pointer,&PointerState::masked(&context),&context,&pointer_targets) {
            loss=loss+field.mean();
        }
        let gradients=loss.backward();
        let relation_grad=host(&relation.grad(&gradients).unwrap());
        assert!(relation_grad[2]<0.0&&relation_grad[4]<0.0);
        assert_eq!(&relation_grad[6..],&[0.0;3]);
        for field in 0..4 {
            let token_grad=host(&pointer.token[field].grad(&gradients).unwrap());
            let target=if field<2 {0}else{2};
            assert!(token_grad[target]<0.0&&token_grad[4+target]<0.0);
            assert_eq!(&token_grad[8..],&[0.0;4]);
            let bytes_grad=host(&pointer.byte_queries[field].grad(&gradients).unwrap());
            assert!(bytes_grad[..2].iter().any(|value|value.abs()>1e-6));
            assert!(bytes_grad[2..4].iter().any(|value|value.abs()>1e-6));
            assert_eq!(&bytes_grad[4..],&[0.0;2]);
        }
        for evidence in [evidence_start,evidence_end] {
            let gradient=host(&evidence.grad(&gradients).unwrap());
            assert!(gradient[2]<0.0&&gradient[3]<0.0);
            assert_eq!(&gradient[6..],&[0.0;3]);
        }
    }

    #[test]
    fn exp004_overflow_and_unavailable_gold_add_no_loss() {
        let device=Device::ndarray().autodiff();
        let (plan,context,_)=fixture("ab",&[(0,1),(1,2)],2,&device);
        let values=vec![0.0f32,-1.0,-2.0,-100.0,0.0,-2.0,-100.0,-100.0];
        let mut gold=vec![
            QueryGold {label:1,subject:vec![span(0,0)],object:vec![span(1,1)],evidence:vec![]},
            QueryGold {label:2,subject:vec![span(0,0)],object:vec![span(1,1)],evidence:vec![]},
        ];
        let evaluate=|gold:&[QueryGold]| {
            let matching=match_queries(gold,&[0,1],|query,label|-f64::from(values[query*4+label]),|_,_,_|0.0).unwrap();
            let targets=RelationTargets::from_queries(&plan,&supervision(&matching,gold,2),4,0);
            let relation=Tensor::<3>::from_data(TensorData::new(values.clone(),[1,2,4]),&device).require_grad();
            let mut circuit=crate::joint_circuit::JointCircuitConfig::new(2,4).with_states(1).init(&device);
            circuit.relation_table=burn::module::Param::from_tensor(Tensor::zeros([4,1],&device));
            let supplied=crate::joint_circuit::CircuitEvidence::empty(1,2,&device);
            let pointer=PointerLogits::empty(1,2,&context);
            let call=circuit.call(Tensor::zeros([1,2,2],&device),relation.clone(),&pointer.token,
                &circuit.endpoint_tables(&context),&plan.tensors(&device).slot_valid,&supplied);
            let owners=matching.matches.iter().map(|matched|matched.query as i64).collect::<Vec<_>>();
            let values=owners.iter().flat_map(|&owner|[targets.label(owner as usize) as i64,0,0,0,0]).collect();
            let events=crate::joint_circuit::JointGoldEvents::from_host_weighted(owners,values,vec![0,1],
                vec![true,false,false,false,false].repeat(2),2,vec![0.5;2],&device);
            let loss=call.joint_nll_from_call(&events,&supplied).0;
            let scalar=host(&loss)[0];
            let gradient=host(&relation.grad(&loss.backward()).unwrap());
            (matching,scalar,gradient)
        };
        let baseline=evaluate(&gold);
        gold.push(QueryGold {label:3,subject:vec![span(0,0)],object:vec![span(1,1)],evidence:vec![]});
        gold.push(QueryGold {label:1,subject:vec![],object:vec![span(1,1)],evidence:vec![]});
        let expanded=evaluate(&gold);
        assert_eq!(expanded.0.overflow_gold,1);
        assert_eq!(expanded.0.unavailable_gold,1);
        assert_eq!(baseline.1,expanded.1);
        assert_eq!(baseline.2,expanded.2);
        assert_eq!(baseline.0.matches.iter().map(|matched|(matched.query,matched.gold,matched.subject,matched.object)).collect::<Vec<_>>(),
            expanded.0.matches.iter().map(|matched|(matched.query,matched.gold,matched.subject,matched.object)).collect::<Vec<_>>());
        let empty=match_queries(&gold,&[],|_,_|panic!("no relation query cost"),|_,_,_|panic!("no endpoint query cost")).unwrap();
        assert!(empty.matches.is_empty());
        assert_eq!((empty.overflow_gold,empty.unavailable_gold),(3,1));
    }

    #[test]
    fn exp004_matching_keeps_mentions_coherent_and_uses_gold_token_bytes() {
        let a=span(0,1);let b=span(2,3);
        let gold=vec![QueryGold {label:1,subject:vec![a,b],object:vec![span(0,0)],evidence:vec![]}];
        let mut token:[Vec<f32>;4]=std::array::from_fn(|_|vec![0.0;12]);
        token[0][8+2]=-9.0;
        token[1][8+1]=-10.0;
        let coherent=match_queries(&gold,&[2],|_,_|0.0,
            |query,field,endpoint|-f64::from(token[field][query*4+endpoint.token])).unwrap();
        assert_eq!(coherent.matches[0].subject,b);
        assert_ne!(coherent.matches[0].subject,SpanTarget {start:a.start,end:b.end});
        token[0][8+2]=-0.4;token[1][8+1]=-0.02;token[1][8+3]=-0.4;
        let seen=std::cell::RefCell::new(Vec::new());
        let bytes=match_queries(&gold,&[2],|_,_|0.0,|query,field,endpoint| {
                seen.borrow_mut().push((query,field,endpoint));
                -f64::from(token[field][query*4+endpoint.token])
                    +if field<2&&endpoint.token<2 {4.0}else{0.0}
            }).unwrap();
        assert_eq!(bytes.matches[0].subject,b);
        let seen=seen.into_inner();
        assert!(seen.iter().all(|&(query,_,_)|query==2));
        for (field,point) in [(0,a.start),(1,a.end),(0,b.start),(1,b.end),(2,endpoint(0,0)),(3,endpoint(0,1))] {
            assert!(seen.contains(&(2,field,point)));
        }
        assert!(match_queries(&gold,&[0,0],|_,_|0.0,|_,_,_|0.0).is_err());
        assert!(match_queries(&gold,&[2],|_,_|0.0,|_,_,_|f64::NAN).is_err());
        assert!(match_queries(&gold,&[2],|_,_|f64::INFINITY,|_,_,_|0.0).is_err());
    }

    #[test]
    fn exp004_exact_mention_mixture_includes_utf8_bytes_and_gradients() {
        let device=Device::ndarray().autodiff();
        let (_,context,head)=fixture("éx",&[(0,2),(2,3)],2,&device);
        let pointer=logits(&context,2,&device);
        let exact=SpanTarget {start:endpoint(0,0),end:endpoint(0,2)};
        let equivalent=SpanTarget {start:endpoint(0,0),end:endpoint(1,0)};
        let document=|mentions,queries|MentionBoundaryDocument {row:0,queries:(0,queries),mentions};
        let loss=coverage_loss(&head,&pointer,&context,&[document(vec![vec![exact]],2)],&device);
        assert!((host(&loss)[0]-(36.0f32).ln()).abs()<1e-5);
        let one_query=coverage_loss(&head,&pointer,&context,&[document(vec![vec![exact]],1)],&device);
        assert!((host(&loss)[0]-host(&one_query)[0]).abs()<1e-5);
        let duplicates=coverage_loss(&head,&pointer,&context,&[document(vec![vec![exact,exact]],2)],&device);
        assert!((host(&loss)[0]-host(&duplicates)[0]).abs()<1e-5);
        let alternatives=coverage_loss(&head,&pointer,&context,&[document(vec![vec![exact,equivalent]],2)],&device);
        assert!((host(&alternatives)[0]-(18.0f32).ln()).abs()<1e-5);
        let gradients=loss.backward();
        for field in 0..4 {
            let token_grad=host(&pointer.token[field].grad(&gradients).unwrap());
            let byte_grad=host(&pointer.byte_queries[field].grad(&gradients).unwrap());
            assert!(token_grad.iter().all(|value|value.is_finite()));
            assert!(byte_grad.iter().all(|value|value.is_finite()));
            assert!(token_grad.iter().any(|value|value.abs()>1e-6));
            assert!(byte_grad.iter().any(|value|value.abs()>1e-6));
        }
        let absent=coverage_loss(&head,&pointer,&context,&[document(vec![vec![]],2)],&device);
        assert_eq!(host(&absent),vec![0.0]);
        assert_eq!(host(&coverage_loss(&head,&pointer,&context,&[],&device)),vec![0.0]);
    }

    #[test]
    fn exp004_query_targets_distinguish_known_no_relation_from_unknown() {
        let device=Device::ndarray();
        let (plan,_,_)=fixture("abc",&[(0,1),(1,2),(2,3)],3,&device);
        let targets=RelationTargets::from_queries(&plan,&[
            QuerySupervision {labels:vec![1,1,2],evidence:vec![(0,1),(0,1),(2,2)],relation_weight:1.0},
            QuerySupervision {labels:vec![0],relation_weight:1.0,..Default::default()},
            QuerySupervision::default(),
        ],3,0);
        assert_eq!(targets.label_sets[0],vec![1,2]);
        assert_eq!(targets.evidence_spans(0),&[(0,1),(2,2)]);
        assert_eq!(targets.relation_weight(1),1.0);
        assert_eq!(targets.relation_weight(2),0.0);
        assert_eq!(targets.evidence_weight(1),0.0);
        assert_eq!(targets.evidence_weight(2),0.0);
        let eligibility=targets.eligibility().unwrap();
        assert_eq!(eligibility.relation,vec![true,true,false]);
        assert_eq!(eligibility.evidence,vec![true,false,false]);
    }

    #[test]
    fn exp004_distinct_raw_mentions_use_document_average() {
        let device=Device::ndarray();
        let (_,context,head)=fixture("a a",&[(0,1),(2,3)],2,&device);
        let pointer=PointerLogits::empty(1,2,&context);
        let loss=coverage_loss(&head,&pointer,&context,
            &[MentionBoundaryDocument {row:0,queries:(0,2),mentions:vec![vec![span(0,0)],vec![],vec![span(1,1)]]}],&device);
        assert!((host(&loss)[0]-(36.0f32).ln()).abs()<1e-5);
    }

    #[test]
    #[should_panic(expected="mention representations must describe the same raw interval")]
    fn exp004_same_text_mentions_are_distinct_raw_targets() {
        let device=Device::ndarray();
        let (_,context,head)=fixture("a a",&[(0,1),(2,3)],2,&device);
        let pointer=PointerLogits::empty(1,2,&context);
        let documents=[MentionBoundaryDocument {row:0,queries:(0,2),mentions:vec![vec![span(0,0),span(1,1)]]}];
        let _=coverage_loss(&head,&pointer,&context,&documents,&device);
    }

    #[test]
    fn exp004_target_slot_view_preserves_coordinates_losses_and_gradients() {
        let device=Device::ndarray().autodiff();
        let layout=dre_core::DocumentLayout::packed(vec![vec![2,3],vec![1,4]],5);
        let plan=SlotPlan::queries(&layout,&[vec![2,2],vec![1,3]]).unwrap();
        let mut supervision=vec![QuerySupervision::default();8];
        supervision[0]=QuerySupervision {labels:vec![1],evidence:vec![(0,1)],relation_weight:1.0};
        supervision[5]=QuerySupervision {labels:vec![0,1],evidence:vec![(2,3),(3,4)],relation_weight:0.5};
        supervision[6]=QuerySupervision {labels:vec![2],relation_weight:0.25,..Default::default()};
        let mut targets=RelationTargets::from_queries(&plan,&supervision,3,2);
        let fields=targets.eligibility.as_mut().unwrap();
        fields.subject[5]=true;fields.subject[7]=true;fields.object[6]=true;
        let view=targets.slot_view(1,1..4);
        assert_eq!((view.batch,view.slots_per_row,view.label_count),(1,3,3));
        assert_eq!(view.labels,targets.labels[5..8]);
        assert_eq!(view.label_sets,targets.label_sets[5..8]);
        assert_eq!(view.weights,vec![0.5,0.25,0.0]);
        assert_eq!(view.document_first,vec![1,1,1]);
        assert_eq!(view.evidence(0),Some((2,3)));
        assert_eq!(view.evidence_spans(0),&[(2,3),(3,4)]);
        let fields=view.eligibility().unwrap();
        assert_eq!(fields.relation,vec![true,true,false]);
        assert_eq!(fields.evidence,vec![true,false,false]);
        assert_eq!(fields.subject,vec![true,false,true]);
        assert_eq!(fields.object,vec![false,true,false]);

        let relation_values=(0..24).map(|index|(index as f32-8.0)/7.0).collect::<Vec<_>>();
        let start_values=(0..40).map(|index|((index%11) as f32-4.0)/8.0).collect::<Vec<_>>();
        let end_values=(0..40).map(|index|((index%7) as f32-2.0)/4.0).collect::<Vec<_>>();
        let evaluate=|selected:&RelationTargets,sliced:bool| {
            let relation=Tensor::<3>::from_data(TensorData::new(relation_values.clone(),[2,4,3]),&device).require_grad();
            let start=Tensor::<3>::from_data(TensorData::new(start_values.clone(),[2,4,5]),&device).require_grad();
            let end=Tensor::<3>::from_data(TensorData::new(end_values.clone(),[2,4,5]),&device).require_grad();
            let tensors=selected.tensors(&device);
            let pick=|tensor:Tensor<3>|if sliced {tensor.slice([1..2,1..4])} else {tensor};
            let loss=super::super::relation_loss(pick(relation.clone()),&tensors,1.0)
                +super::super::evidence_loss(pick(start.clone()),pick(end.clone()),&tensors);
            let value=host(&loss)[0];
            let gradients=loss.backward();
            (value,[host(&relation.grad(&gradients).unwrap()),host(&start.grad(&gradients).unwrap()),host(&end.grad(&gradients).unwrap())])
        };
        let mut masked=targets.clone();
        for flat in 0..8 {
            if !(5..8).contains(&flat) {
                masked.weights[flat]=0.0;
                masked.evidence[flat]=None;
                masked.evidence_sets[flat].clear();
            }
        }
        let sliced=evaluate(&view,true);
        let reference=evaluate(&masked,false);
        assert!((sliced.0-reference.0).abs()<2e-6);
        for (actual,expected) in sliced.1.iter().zip(&reference.1) {
            for (&actual,&expected) in actual.iter().zip(expected) {
                assert!((actual-expected).abs()<2e-6,"view gradient {actual} != full gradient {expected}");
            }
        }
        let log_probability=|values:&[f32],class:usize| {
            let maximum=values.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max);
            f64::from(values[class])-maximum-values.iter().map(|&value|(f64::from(value)-maximum).exp()).sum::<f64>().ln()
        };
        let expected_relation=-(0.5*(log_probability(&relation_values[15..18],0)
            +log_probability(&relation_values[15..18],1))/2.0
            +0.25*log_probability(&relation_values[18..21],2))/0.75;
        let expected_evidence=-log_probability(&start_values[25..30],2)-log_probability(&end_values[25..30],3);
        assert!((f64::from(sliced.0)-expected_relation-expected_evidence).abs()<2e-6);
    }

    #[test]
    fn exp004_target_slot_view_preserves_optional_eligibility_and_empty_ranges() {
        let device=Device::ndarray();
        let (plan,_,_)=fixture("ab",&[(0,1),(1,2)],2,&device);
        let mut targets=RelationTargets::from_queries(&plan,&[
            QuerySupervision {labels:vec![0],relation_weight:1.0,..Default::default()},
            QuerySupervision {labels:vec![1],relation_weight:1.0,..Default::default()},
        ],2,1);
        targets.eligibility=None;
        let view=targets.slot_view(0,0..1);
        assert!(view.eligibility().is_none());
        let empty=targets.slot_view(0,1..1);
        assert_eq!((empty.batch,empty.slots_per_row),(1,0));
        assert!(empty.labels.is_empty()&&empty.weights.is_empty()&&empty.evidence_sets.is_empty());
    }
}
