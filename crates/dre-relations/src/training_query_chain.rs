//! Joint relation, evidence and exact source-boundary refinement training.
use super::*;
use crate::{AnnotationDenoiser, DenoiseSchedule, PairFeatures, SlotTensors, SoftState};
use crate::pointer::{PointerLogits, PointerState, PointerStepOutput, SourcePointerContext};
use crate::diffusion_scheduler::{advance_with_remask, RefinementRound};
use crate::remask::{RemaskDecider, RemaskFrame, REFINEMENT_ROUNDS};
#[cfg(test)]
use crate::pointer::PointerTargets;
use crate::denoiser::DocumentCache;
#[cfg(test)]
use super::query::{MentionBoundaryDocument,mention_boundary_loss};

#[path="training_query_batch_loss.rs"]
mod batch_loss;
pub use batch_loss::QueryLossDocument;

pub struct QueryForwardInputs<'a> {
    pub plan:&'a SlotPlan,
    pub slots:&'a SlotTensors,
    pub pairs:&'a PairFeatures,
    pub cache:&'a DocumentCache,
    pub context:&'a SourcePointerContext,
    pub observed:&'a [[Option<crate::pointer::PointerEndpoint>;4]],
}

pub struct QueryRefinement {
    pub rounds:Vec<RefinementRound>,
    pub initial_pointers:PointerState,
}

impl QueryRefinement {
    #[cfg(test)]
    /// Retain one document's query tensors without changing packed token coordinates.
    pub fn slot_view(&self,row:usize,queries:std::ops::Range<usize>)->Self {
        Self {
            rounds:self.rounds.iter().map(|round|round.slot_view(row,queries.clone())).collect(),
            initial_pointers:self.initial_pointers.slot_view(row,queries),
        }
    }
}

#[cfg(test)]
#[path="training_query_packed_tests.rs"]
mod packed_tests;

pub struct JointDenoiserLoss {
    pub relation:Tensor<1>,
    pub evidence:Tensor<1>,
    pub pointer:Tensor<1>,
    pub mention:Tensor<1>,
    pub last:PointerStepOutput,
}

/// The detached rollout must not register update operations that no training loss can reach.
/// Raw denoiser/controller outputs stay on the original graph; only the next input is a constant.
#[allow(clippy::too_many_arguments)]
fn advance_query_training_state(annotations:&SoftState,pointers:&PointerState,output:&PointerStepOutput,
    schedule:&DenoiseSchedule,remasked:&Tensor<3>,active:&Tensor<2>,detach_between_steps:bool)
    ->(SoftState,PointerState) {
    if detach_between_steps&&annotations.relation.device().is_autodiff() {
        let output=PointerStepOutput {
            annotations:crate::state::StepOutput {
                relation:output.annotations.relation.clone().inner(),
                evidence_start:output.annotations.evidence_start.clone().inner(),
                evidence_end:output.annotations.evidence_end.clone().inner(),
            },
            pointers:output.pointers.without_autodiff(),
            hidden:output.hidden.clone().inner(),
        };
        let (next,next_pointers)=advance_with_remask(&annotations.without_autodiff(),
            &pointers.without_autodiff(),&output,schedule,&remasked.clone().inner(),&active.clone().inner());
        (next.with_autodiff(),next_pointers.with_autodiff())
    } else {
        advance_with_remask(annotations,pointers,output,schedule,remasked,active)
    }
}

impl AnnotationDenoiser {
    /// Retain the actual refinement outputs for assignment and subsequent supervised losses.
    pub fn joint_query_forward(&self,inputs:QueryForwardInputs<'_>,schedule:&DenoiseSchedule,
        config:&DenoiserTrainingConfig,decider:&RemaskDecider,no_relation:usize)->Result<QueryRefinement,String> {
        if schedule.steps!=REFINEMENT_ROUNDS {
            return Err("EXP-004 joint training runs exactly eight refinement rounds".into());
        }
        self.check_schedule(schedule);
        debug_assert_eq!(inputs.plan.batch(),inputs.slots.batch);
        debug_assert_eq!(inputs.plan.slots_per_row(),inputs.slots.slots_per_row);
        debug_assert_eq!(inputs.plan.tokens(),inputs.slots.tokens);
        debug_assert_eq!(inputs.pairs.pairs.dims()[..2],[inputs.slots.batch,inputs.slots.slots_per_row]);
        debug_assert_eq!(inputs.observed.len(),inputs.slots.batch*inputs.slots.slots_per_row);
        debug_assert_eq!(inputs.context.prior.dims(),[inputs.slots.batch,inputs.slots.slots_per_row,inputs.slots.tokens+1]);
        debug_assert!(schedule.steps<=self.step_embedding.weight.dims()[0]);
        debug_assert!(no_relation<self.labels());
        let device=inputs.pairs.pairs.device();
        let mut annotations=SoftState::initial(inputs.plan,inputs.slots,self.labels(),None,&device);
        let initial_pointers=PointerState::initial(inputs.context,inputs.observed)?;
        let mut pointers=initial_pointers.clone();
        let mut previous:Option<RemaskFrame>=None;
        let mut rounds=Vec::with_capacity(REFINEMENT_ROUNDS);
        for round in 0..REFINEMENT_ROUNDS {
            debug_assert!(round<self.step_embedding.weight.dims()[0]);
            let output=self.step_pointer(inputs.pairs,inputs.cache,inputs.slots,&annotations,&pointers,inputs.context,schedule.slot_chunk);
            let evaluated=decider.evaluate_round(&output,&pointers,previous.as_ref(),no_relation,
                inputs.context.none,&inputs.slots.slot_valid,round);
            let (next,next_pointers)=advance_query_training_state(&annotations,&pointers,&output,schedule,
                &evaluated.decisions.remasked,&inputs.slots.slot_valid,config.detach_between_steps);
            let argmaxes=evaluated.frame.argmaxes();
            previous=Some(if config.detach_between_steps&&device.is_autodiff() {
                evaluated.frame.detached()
            } else {evaluated.frame});
            rounds.push(RefinementRound {output,annotations:next.clone(),pointers:next_pointers.clone(),
                remask:evaluated.remask,active:inputs.slots.slot_valid.clone(),
                remasked:evaluated.decisions.remasked,settled:evaluated.decisions.settled,
                features:evaluated.features,observed:evaluated.observed,argmaxes});
            // Settlement is a supervised output only in training: every real slot executes all rounds.
            annotations=next;
            pointers=next_pointers;
        }
        Ok(QueryRefinement {rounds,initial_pointers})
    }

    /// Independent per-document reference for the physical-batch loss regression tests.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn joint_query_loss(&self,mut refinement:QueryRefinement,context:&SourcePointerContext,
        targets:&RelationTargets,pointers:&PointerTargets,mentions:&[MentionBoundaryDocument],
        schedule:&DenoiseSchedule,rng:&mut StdRng)->JointDenoiserLoss {
        let device=context.values.device();
        let targets=targets.sampled_tensors(&device,rng);
        let steps=refinement.rounds.len();
        let mut relation=Tensor::zeros([1],&device);
        let mut evidence=Tensor::zeros([1],&device);
        let mut pointer=Tensor::zeros([1],&device);
        let mut mention=Tensor::zeros([1],&device);
        for round in &refinement.rounds {
            let output=&round.output;
            relation=relation+relation_loss(output.annotations.relation.clone(),&targets,schedule.temperature);
            evidence=evidence+evidence_loss(output.annotations.evidence_start.clone(),output.annotations.evidence_end.clone(),&targets);
            for field in self.pointer_head.loss_fields(&output.pointers,&refinement.initial_pointers,context,pointers) {
                pointer=pointer+field.mean();
            }
            if !mentions.is_empty() {
                mention=mention+mention_boundary_loss(&self.pointer_head,&output.pointers,context,mentions,&device);
            }
        }
        JointDenoiserLoss {relation:relation/steps as f64,evidence:evidence/steps as f64,
            pointer:pointer/steps as f64,mention:mention/steps as f64,last:refinement.rounds.pop().expect("positive refinement depth").output}
    }
}

/// Only annotated classes cross to host memory; normalization still uses every model class.
struct SparseQueryScores {
    classes:Vec<usize>,
    values:Vec<f32>,
    queries:usize,
}
impl SparseQueryScores {
    fn select(logits:Tensor<3>,classes:Vec<usize>)->Self {
        let [batch,queries,width]=logits.dims();
        assert_eq!(batch,1,"matching score cache requires one document row");
        assert!(classes.iter().all(|&class|class<width));
        debug_assert!(classes.iter().all(|&class|class<=i32::MAX as usize));
        debug_assert!(classes.windows(2).all(|pair|pair[0]<pair[1]),"matching columns must be unique and ordered");
        let values=if classes.is_empty() {Vec::new()} else {
            let indices=crate::plan::int(classes.iter().map(|&class|class as i32).collect(),
                [classes.len()],&logits.device());
            log_softmax(logits.cast(burn::tensor::DType::F32),2).select(2,indices)
                .into_data().try_to_vec_as::<f32>().expect("FP32 selected matching scores")
        };
        debug_assert_eq!(values.len(),queries*classes.len(),"selected matching scores must retain query-major order");
        Self {classes,values,queries}
    }
    fn nll(&self,query:usize,class:usize)->f64 {
        assert!(query<self.queries,"matching query outside score cache");
        let column=self.classes.binary_search(&class).expect("matching class was not annotated");
        debug_assert_eq!(self.values.len(),self.queries*self.classes.len());
        -f64::from(self.values[query*self.classes.len()+column])
    }
}

/// Detached sparse assignment scores for one source document.
pub struct QueryScoreCache {
    relation:SparseQueryScores,
    token:[SparseQueryScores;4],
    byte:[std::collections::BTreeMap<usize,SparseQueryScores>;4],
}
impl QueryScoreCache {
    pub fn new(head:&crate::pointer::PointerHead,relation:Tensor<3>,logits:&PointerLogits,
        context:&SourcePointerContext,gold:&[super::query::QueryGold],chunk:usize)->Self {
        let profiling=dre_core::profile::exp004_enabled();
        let relation_started=profiling.then(std::time::Instant::now);
        let [batch,queries,labels]=relation.dims();
        assert_eq!(batch,1,"matching score cache requires one document row");
        assert_eq!(context.values.dims()[0],1);
        let device=relation.device();
        let positions=context.none+1;
        let hidden=context.values.dims()[2];
        debug_assert_eq!(context.prior.dims(),[1,queries,positions]);
        debug_assert_eq!(context.values.dims(),[1,positions,hidden]);
        debug_assert_eq!(context.byte_outside.dims(),[1,positions,context.byte_classes]);
        debug_assert_eq!(context.offset_features.dims(),[context.byte_classes,hidden]);
        debug_assert_eq!(context.slot_documents.len(),1);
        debug_assert_eq!(context.slot_documents[0].len(),queries);
        debug_assert_eq!(head.none.dims(),[hidden]);
        for field in 0..4 {
            assert_eq!(logits.token[field].dims(),[1,queries,positions]);
            assert_eq!(logits.byte_queries[field].dims(),[1,queries,hidden]);
            debug_assert_eq!(logits.byte[field].dims(),[1,queries,context.byte_classes]);
        }
        let mut relation_classes=std::collections::BTreeSet::new();
        let mut annotated:[std::collections::BTreeMap<usize,std::collections::BTreeSet<usize>>;4]
            =std::array::from_fn(|_|std::collections::BTreeMap::new());
        for target in gold.iter().filter(|target|!target.subject.is_empty()&&!target.object.is_empty()) {
            assert!(target.label<labels,"matching label outside ontology");
            relation_classes.insert(target.label);
            for (spans,first) in [(&target.subject,0),(&target.object,2)] {
                for span in spans {for (field,endpoint) in [(first,span.start),(first+1,span.end)] {
                    assert!(endpoint.token<positions&&endpoint.byte_offset<context.byte_classes,
                        "matching endpoint outside source coordinates");
                    annotated[field].entry(endpoint.token).or_default().insert(endpoint.byte_offset);
                }}
            }
        }
        let relation=SparseQueryScores::select(relation,relation_classes.into_iter().collect());
        let relation_seconds=relation_started.map(|started|started.elapsed().as_secs_f64());
        let token_started=profiling.then(std::time::Instant::now);
        let token:[SparseQueryScores;4]=std::array::from_fn(|field|SparseQueryScores::select(
            logits.token[field].clone(),annotated[field].keys().copied().collect()));
        let token_seconds=token_started.map(|started|started.elapsed().as_secs_f64());
        let byte_started=profiling.then(std::time::Instant::now);
        let mut byte_transfers=0usize;
        let byte:[std::collections::BTreeMap<usize,SparseQueryScores>;4]=std::array::from_fn(|field| {
            let mut result=std::collections::BTreeMap::new();
            for (&token,offsets) in &annotated[field] {
                let classes=offsets.iter().copied().collect::<Vec<_>>();
                debug_assert!(token<positions&&token<=i32::MAX as usize);
                debug_assert!(classes.iter().all(|&offset|offset<context.byte_classes&&offset<=i32::MAX as usize));
                debug_assert!(classes.windows(2).all(|pair|pair[0]<pair[1]));
                let indices=crate::plan::int(classes.iter().map(|&offset|offset as i32).collect(),
                    [classes.len()],&device);
                let mut values=Vec::with_capacity(queries*classes.len());
                for first in (0..queries).step_by(chunk.max(1)) {
                    let end=(first+chunk.max(1)).min(queries);
                    debug_assert!(first<end&&end<=queries);
                    let query=logits.byte_queries[field].clone().slice([0..1,first..end]);
                    let tokens=Tensor::<2,Int>::full([1,end-first],token as i32,&device);
                    let scores=head.byte_logits(query,context,tokens);
                    let selected=log_softmax(scores.cast(burn::tensor::DType::F32),2).select(2,indices.clone())
                        .into_data().try_to_vec_as::<f32>().expect("FP32 selected byte matching scores");
                    debug_assert_eq!(selected.len(),(end-first)*classes.len());
                    values.extend(selected);
                    if profiling {byte_transfers+=1;}
                }
                debug_assert_eq!(values.len(),queries*classes.len());
                result.insert(token,SparseQueryScores {classes,values,queries});
            }
            result
        });
        if profiling {
            let relation_transfers=usize::from(!relation.classes.is_empty());
            let token_transfers=token.iter().filter(|scores|!scores.classes.is_empty()).count();
            let relation_elements=relation.values.len();
            let token_elements=token.iter().map(|scores|scores.values.len()).sum::<usize>();
            let byte_elements=byte.iter().flat_map(|field|field.values()).map(|scores|scores.values.len()).sum::<usize>();
            eprintln!("{}",serde_json::json!({"kind":"exp004_matching_transfers","scope":"core_matching",
                "tokens":context.none,"queries":queries,"gold":gold.len(),"query_tile":chunk.max(1),
                "relation_copies":relation_transfers,"token_copies":token_transfers,"byte_copies":byte_transfers,
                "device_to_host_copies":relation_transfers+token_transfers+byte_transfers,
                "relation_f32_elements":relation_elements,"token_f32_elements":token_elements,
                "byte_f32_elements":byte_elements,"selected_f32_elements":relation_elements+token_elements+byte_elements,
                "relation_seconds":relation_seconds,"token_seconds":token_seconds,
                "byte_seconds":byte_started.expect("profile byte timer").elapsed().as_secs_f64(),
                "timing_semantics":"selected-score normalization, GPU submission/wait and host readback together; not isolated copy latency"}));
        }
        Self {relation,token,byte}
    }
    pub fn relation_nll(&self,query:usize,label:usize)->f64 {self.relation.nll(query,label)}
    pub fn endpoint_nll(&self,query:usize,field:usize,endpoint:crate::pointer::PointerEndpoint)->f64 {
        debug_assert!(field<self.token.len());
        self.token[field].nll(query,endpoint.token)
            +self.byte[field].get(&endpoint.token).expect("matching token was not annotated").nll(query,endpoint.byte_offset)
    }
}

#[cfg(test)]
mod query_score_tests {
    use super::*;
    use super::super::query::{QueryGold,SpanTarget};
    use crate::pointer::{PointerEndpoint,PointerHead,SourcePointerDocument};

    fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {
        tensor.to_data().try_to_vec_as::<f32>().unwrap()
    }
    fn endpoint(token:usize,byte_offset:usize)->PointerEndpoint {PointerEndpoint {token,byte_offset}}
    fn fixture(device:&Device)->(SourcePointerContext,PointerHead,Tensor<3>,PointerLogits,Vec<QueryGold>) {
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],2);
        let plan=SlotPlan::queries(&layout,&[vec![3]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:"éx",token_offsets:&[(0,2),(2,3)]}],
            Tensor::zeros([2],device)).unwrap();
        let relation=Tensor::from_data(TensorData::new(
            vec![0.0f32,1.0,2.0,3.0,4.0,3.0,2.0,1.0,-2.0,0.0,1.0,2.0],[1,3,4]),device);
        let logits=PointerLogits {
            token:std::array::from_fn(|field|Tensor::from_data(TensorData::new(
                (0..9).map(|index|(index as f32-3.0)*(field+1) as f32/7.0).collect::<Vec<_>>(),[1,3,3]),device)),
            byte:std::array::from_fn(|_|Tensor::full([1,3,3],99.0,device)),
            byte_queries:std::array::from_fn(|field|Tensor::from_data(TensorData::new(
                (0..6).map(|index|(index as f32-1.5)*(field+1) as f32/5.0).collect::<Vec<_>>(),[1,3,2]),device)),
        };
        let gold=vec![
            QueryGold {label:2,subject:vec![SpanTarget {start:endpoint(0,0),end:endpoint(0,2)}],
                object:vec![SpanTarget {start:endpoint(1,0),end:endpoint(1,1)}],evidence:vec![]},
            // An unavailable relation must not add classes to the matching transfers.
            QueryGold {label:3,subject:vec![],object:vec![],evidence:vec![]},
        ];
        (context,PointerHead::new(2,device),relation,logits,gold)
    }

    #[test]
    fn exp004_sparse_matching_scores_match_full_normalization() {
        let device=Device::ndarray();
        let (context,head,relation,logits,gold)=fixture(&device);
        let relation_reference=host(&log_softmax(relation.clone(),2));
        for chunk in [0,1,2,7] {
            let cache=QueryScoreCache::new(&head,relation.clone(),&logits,&context,&gold,chunk);
            assert_eq!(cache.relation.classes,vec![2]);
            assert_eq!(cache.relation.values.len(),3);
            for query in 0..3 {
                assert!((cache.relation_nll(query,2)+f64::from(relation_reference[query*4+2])).abs()<1e-6);
            }
            for (field,endpoint) in [endpoint(0,0),endpoint(0,2),endpoint(1,0),endpoint(1,1)].into_iter().enumerate() {
                assert_eq!(cache.token[field].classes,vec![endpoint.token]);
                assert_eq!(cache.token[field].values.len(),3);
                assert_eq!(cache.byte[field].len(),1);
                let bytes=&cache.byte[field][&endpoint.token];
                assert_eq!(bytes.classes,vec![endpoint.byte_offset]);
                assert_eq!(bytes.values.len(),3);
                let token_reference=host(&log_softmax(logits.token[field].clone(),2));
                let byte_reference=host(&log_softmax(head.byte_logits(logits.byte_queries[field].clone(),&context,
                    Tensor::<2,Int>::full([1,3],endpoint.token as i32,&device)),2));
                for query in 0..3 {
                    let expected=-f64::from(token_reference[query*3+endpoint.token])
                        -f64::from(byte_reference[query*3+endpoint.byte_offset]);
                    assert!((cache.endpoint_nll(query,field,endpoint)-expected).abs()<1e-6);
                }
            }
        }
    }

    #[test]
    fn exp004_unavailable_gold_keeps_matching_cache_empty() {
        let device=Device::ndarray();
        let (context,head,relation,logits,gold)=fixture(&device);
        let cache=QueryScoreCache::new(&head,relation,&logits,&context,&gold[1..],2);
        assert!(cache.relation.classes.is_empty()&&cache.relation.values.is_empty());
        for field in 0..4 {
            assert!(cache.token[field].classes.is_empty()&&cache.token[field].values.is_empty());
            assert!(cache.byte[field].is_empty());
        }
    }
}

#[cfg(test)]
mod detached_transition_tests {
    use super::*;
    use burn::module::{Module,ModuleVisitor,Param};
    use crate::denoiser::AnnotationDenoiserConfig;
    use crate::learned_output::KnownBinaryTargets;
    use crate::pointer::{PointerEndpoint,SourcePointerDocument};
    use crate::state::StepOutput;
    use crate::training::query::QuerySupervision;
    use dre_core::{BatchLayout,DocumentLayout};
    use rand::SeedableRng;

    const HIDDEN:usize=4;
    fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {
        tensor.to_data().try_to_vec_as::<f32>().unwrap()
    }
    fn ints<const D:usize>(tensor:&Tensor<D,Int>)->Vec<i32> {
        tensor.to_data().try_to_vec_as::<i32>().unwrap()
    }
    fn close(actual:&[f32],expected:&[f32],name:&str) {
        assert_eq!(actual.len(),expected.len(),"{name} shape");
        for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
            assert!(actual.is_finite()&&expected.is_finite(),"{name}[{index}] is not finite");
            assert!((actual-expected).abs()<3e-5+5e-4*expected.abs(),
                "{name}[{index}]: {actual} != {expected}");
        }
    }

    /// Former production implementation: AD transition first, detach only the next round's inputs.
    /// Keep this independent of advance_query_training_state, including the pre-detach snapshots.
    fn former_forward(model:&AnnotationDenoiser,inputs:QueryForwardInputs<'_>,schedule:&DenoiseSchedule,
        config:&DenoiserTrainingConfig,decider:&RemaskDecider)->QueryRefinement {
        let device=inputs.pairs.pairs.device();
        let mut annotations=SoftState::initial(inputs.plan,inputs.slots,model.labels(),None,&device);
        let initial_pointers=PointerState::initial(inputs.context,inputs.observed).unwrap();
        let mut pointers=initial_pointers.clone();
        let mut previous:Option<RemaskFrame>=None;
        let mut rounds=Vec::new();
        for round in 0..REFINEMENT_ROUNDS {
            let output=model.step_pointer(inputs.pairs,inputs.cache,inputs.slots,&annotations,&pointers,
                inputs.context,schedule.slot_chunk);
            let evaluated=decider.evaluate_round(&output,&pointers,previous.as_ref(),0,inputs.context.none,
                &inputs.slots.slot_valid,round);
            let (next,next_pointers)=advance_with_remask(&annotations,&pointers,&output,schedule,
                &evaluated.decisions.remasked,&inputs.slots.slot_valid);
            let argmaxes=evaluated.frame.argmaxes();
            previous=Some(if config.detach_between_steps&&device.is_autodiff() {
                evaluated.frame.detached()
            } else {evaluated.frame});
            rounds.push(RefinementRound {output,annotations:next.clone(),pointers:next_pointers.clone(),
                remask:evaluated.remask,active:inputs.slots.slot_valid.clone(),
                remasked:evaluated.decisions.remasked,settled:evaluated.decisions.settled,
                features:evaluated.features,observed:evaluated.observed,argmaxes});
            annotations=next;pointers=next_pointers;
            if config.detach_between_steps&&device.is_autodiff() {
                annotations=annotations.without_autodiff().with_autodiff();
                pointers=pointers.without_autodiff().with_autodiff();
            }
        }
        QueryRefinement {rounds,initial_pointers}
    }

    struct Snapshot {
        floats:Vec<Vec<f32>>,
        integers:Vec<Vec<i32>>,
        loss:f32,
        gradients:Vec<Option<Vec<f32>>>,
    }
    fn capture(refinement:&QueryRefinement)->(Vec<Vec<f32>>,Vec<Vec<i32>>) {
        assert_eq!(refinement.rounds.len(),REFINEMENT_ROUNDS);
        let mut floats=Vec::new();let mut integers=Vec::new();
        for (index,round) in refinement.rounds.iter().enumerate() {
            let state=&round.annotations;let pointers=&round.pointers;let output=&round.output;
            assert_eq!(ints(&state.step),vec![(index+1) as i32,(index+1) as i32,0,0]);
            assert_eq!(ints(&pointers.observed_offsets),vec![0,1,0,1,0,2,0,0,0,0,0,0,0,0,0,0]);
            for value in [&state.relation,&state.evidence_start,&state.evidence_end,&state.visibility,
                &pointers.visibility,&pointers.observed,&round.features,&round.observed,
                &round.remasked,&round.remask.field_logits,&output.hidden] {
                let values=host(value);
                assert!(values.iter().all(|value|value.is_finite()),"saved state/features must be finite");
                floats.push(values);
            }
            for value in [&round.active,&round.settled,&round.remask.settled_logits] {
                let values=host(value);
                assert!(values.iter().all(|value|value.is_finite()),"saved active/settled values must be finite");
                floats.push(values);
            }
            for value in [&output.annotations.relation,&output.annotations.evidence_start,&output.annotations.evidence_end] {
                floats.push(host(value));
            }
            for field in 0..4 {
                let values=host(&pointers.token[field]);
                assert!(values.iter().all(|value|value.is_finite()));
                floats.push(values);
                floats.push(host(&output.pointers.token[field]));
                floats.push(host(&output.pointers.byte[field]));
                floats.push(host(&output.pointers.byte_queries[field]));
            }
            integers.extend([ints(&state.subject),ints(&state.object),ints(&state.step),
                ints(&pointers.observed_offsets),ints(&round.argmaxes)]);
        }
        (floats,integers)
    }

    struct ParameterGradients<'a> {
        gradients:&'a burn::tensor::Gradients,
        values:Vec<Option<Vec<f32>>>,
    }
    impl ModuleVisitor for ParameterGradients<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            self.values.push(param.val().grad(self.gradients).map(|value|host(&value)));
        }
    }

    fn run(model:&AnnotationDenoiser,decider:&RemaskDecider,detach:bool,former:bool,device:&Device)->Snapshot {
        run_with_padding(model,decider,detach,former,device,false)
    }
    fn run_with_padding(model:&AnnotationDenoiser,decider:&RemaskDecider,detach:bool,former:bool,
        device:&Device,dirty_padding:bool)->Snapshot {
        let batch=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2],vec![1]],4),device);
        let plan=SlotPlan::queries(&batch.host,&[vec![1,1],vec![0]]).unwrap();
        let slots=plan.tensors(device);
        let source=|scale:f32|Tensor::<3>::from_data(TensorData::new((0..2*4*HIDDEN)
            .map(|index|if dirty_padding&&index>=5*HIDDEN {f32::NAN}else{(index as f32*scale).sin()})
            .collect::<Vec<_>>(),[2,4,HIDDEN]),device).require_grad();
        let early=source(0.17);let final_source=source(0.37);
        let context=SourcePointerContext::new(&plan,final_source.clone(),&[
            SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
            SourcePointerDocument {row:0,document:1,first_token:2,text:"éx",token_offsets:&[(0,2),(2,3)]},
            SourcePointerDocument {row:1,document:0,first_token:0,text:"Z",token_offsets:&[(0,1)]},
        ],model.pointer_head.none.val()).unwrap();
        let cache=model.prepare(early.clone(),final_source.clone(),&batch);
        let mut pairs=model.source_pairs(&plan);
        if dirty_padding {
            pairs.pairs=pairs.pairs.mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim(2),f32::NAN);
        }
        let endpoint=|token,byte_offset|PointerEndpoint {token,byte_offset};
        let gold=[
            [endpoint(0,0),endpoint(0,1),endpoint(1,0),endpoint(1,1)],
            [endpoint(2,0),endpoint(2,2),endpoint(3,0),endpoint(3,1)],
            [endpoint(context.none,0);4],[endpoint(context.none,0);4],
        ];
        let observed=[gold[0].map(Some),[None,Some(gold[1][1]),None,None],[None;4],[None;4]];
        let schedule=DenoiseSchedule {steps:REFINEMENT_ROUNDS,eta:0.5,temperature:1.0,slot_chunk:1};
        let config=DenoiserTrainingConfig::new().with_detach_between_steps(detach);
        let inputs=QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,context:&context,observed:&observed};
        let refinement=if former {former_forward(model,inputs,&schedule,&config,decider)}
            else {model.joint_query_forward(inputs,&schedule,&config,decider,0).unwrap()};
        let (floats,integers)=capture(&refinement);
        let mut total=Tensor::<1>::zeros([1],device);
        for round in &refinement.rounds {
            let flags=host(&round.observed);
            let mut labels=vec![0.0;4*7];let mut weights=vec![0.0;4*7];
            for query in 0..2 {for field in 0..7 {
                labels[query*7+field]=((query+field)%2) as f32;
                weights[query*7+field]=if field==6 {1.0}else{1.0-flags[query*6+field]};
            }}
            total=total+decider.loss(&round.remask,&KnownBinaryTargets {labels,weights})/REFINEMENT_ROUNDS as f64;
        }
        let targets=RelationTargets::from_queries(&plan,&[
            QuerySupervision {labels:vec![1,2],evidence:vec![(0,1)],relation_weight:1.0},
            QuerySupervision {labels:vec![2],evidence:vec![(2,3)],relation_weight:1.0},
            QuerySupervision::default(),QuerySupervision::default(),
        ],3,0);
        let alternatives=gold.into_iter().map(|fields|fields.map(|field|vec![field])).collect::<Vec<_>>();
        let pointer_targets=PointerTargets::new(&context,&alternatives,
            &[[1.0;4],[1.0;4],[0.0;4],[0.0;4]],device).unwrap();
        let mut rng=StdRng::seed_from_u64(7291);
        let objective=model.joint_query_loss(refinement,&context,&targets,&pointer_targets,&[],&schedule,&mut rng);
        total=total+objective.relation+objective.evidence+objective.pointer;
        let loss=host(&total)[0];assert!(loss.is_finite());
        let gradients=total.backward();
        let mut visitor=ParameterGradients {gradients:&gradients,values:Vec::new()};
        model.visit(&mut visitor);decider.visit(&mut visitor);
        let early_gradient=host(&early.grad(&gradients).expect("H_early gradient"));
        let final_gradient=host(&final_source.grad(&gradients).expect("H_final gradient"));
        for (name,values) in [("H_early",&early_gradient),("H_final",&final_gradient)] {
            assert!(values.iter().any(|value|value.abs()>1e-8),"{name} must retain its objective gradient");
            assert!(values[4*HIDDEN..].iter().all(|&value|value==0.0),"empty row has no {name} gradient");
        }
        for (name,values) in [
            ("relation head",host(&model.relation_head.weight.val().grad(&gradients).unwrap())),
            ("token head",host(&model.pointer_head.subject_start_query.weight.val().grad(&gradients).unwrap())),
            ("byte head",host(&model.pointer_head.subject_start_byte_query.weight.val().grad(&gradients).unwrap())),
            ("remask trunk",host(&decider.mlp.first.weight.val().grad(&gradients).unwrap())),
            ("remask logits",host(&decider.output.weight.val().grad(&gradients).unwrap())),
            ("round embedding",host(&decider.round_embedding.weight.val().grad(&gradients).unwrap())),
        ] {assert!(values.iter().any(|value|value.abs()>1e-8),"{name} must keep its AD loss path");}
        visitor.values.extend([Some(early_gradient),Some(final_gradient)]);
        Snapshot {floats,integers,loss,gradients:visitor.values}
    }

    #[test]
    fn exp004_detached_transition_eight_round_values_losses_and_gradients_match_former_cpu() {
        let device=Device::ndarray().autodiff();device.seed(7291);
        let model=AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
            .with_graph_hidden(4).with_labels(3).init(&device);
        let mut decider=RemaskDecider::new(HIDDEN,REFINEMENT_ROUNDS,&device);
        // Disable stochastic masks only in this paired numerical reference, never in production.
        decider.mlp.first_dropout.prob=0.0;decider.mlp.second_dropout.prob=0.0;
        for detach in [true,false] {
            let actual=run(&model,&decider,detach,false,&device);
            let expected=run(&model,&decider,detach,true,&device);
            assert_eq!(actual.integers,expected.integers);
            assert_eq!(actual.floats.len(),expected.floats.len());
            for (actual,expected) in actual.floats.iter().zip(&expected.floats) {
                assert_eq!(actual.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
                    "all saved round values, masks and UTF-8 offsets must be exact (detach={detach})");
                assert!(actual.iter().all(|value|!value.is_nan()));
            }
            close(&[actual.loss],&[expected.loss],"combined supervised loss");
            assert_eq!(actual.gradients.len(),expected.gradients.len());
            for (index,(actual,expected)) in actual.gradients.iter().zip(&expected.gradients).enumerate() {
                match (actual,expected) {
                    (Some(actual),Some(expected))=>close(actual,expected,&format!("parameter/input gradient {index}")),
                    (None,None)=>{},
                    _=>panic!("gradient presence changed for parameter/input {index}"),
                }
            }
        }
    }

    #[test]
    fn exp004_denoiser_nan_source_and_query_padding_preserves_eight_round_outputs_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();device.seed(7293);
        let model=AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
            .with_graph_hidden(4).with_labels(3).init(&device);
        let mut decider=RemaskDecider::new(HIDDEN,REFINEMENT_ROUNDS,&device);
        decider.mlp.first_dropout.prob=0.0;decider.mlp.second_dropout.prob=0.0;
        for detach in [true,false] {
            let clean=run_with_padding(&model,&decider,detach,false,&device,false);
            let dirty=run_with_padding(&model,&decider,detach,false,&device,true);
            assert_eq!(dirty.integers,clean.integers);
            for (dirty,clean) in dirty.floats.iter().zip(&clean.floats) {
                assert_eq!(dirty.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
                    clean.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
                    "NaN padding must not change any real output or explicit padded output");
            }
            close(&[dirty.loss],&[clean.loss],"dirty-padding objective");
            for (index,(dirty,clean)) in dirty.gradients.iter().zip(&clean.gradients).enumerate() {
                match (dirty,clean) {
                    (Some(dirty),Some(clean))=>close(dirty,clean,&format!("dirty-padding parameter/input gradient {index}")),
                    (None,None)=>{},
                    _=>panic!("dirty padding changed gradient presence for parameter/input {index}"),
                }
            }
        }
    }

    #[test]
    fn exp004_zero_visibility_and_nan_query_state_padding_have_finite_actual_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let model=AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
            .with_graph_hidden(4).with_labels(3).init(&device);
        let batch=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],3),&device);
        let plan=SlotPlan::queries(&batch.host,&[vec![1]]).unwrap().with_slot_padding(2);
        let slots=plan.tensors(&device);
        let run=|dirty:bool| {
            let source=Tensor::<3>::ones([1,3,HIDDEN],&device);
            let context=SourcePointerContext::new(&plan,source.clone(),&[
                SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
            ],model.pointer_head.none.val()).unwrap();
            let cache=model.prepare(source.clone(),source,&batch);
            let pointers=PointerState::initial(&context,&[[None;4],[None;4]]).unwrap();
            let mut state=SoftState::initial(&plan,&slots,3,None,&device);
            let mut pairs=model.source_pairs(&plan);
            if dirty {
                state.relation=Tensor::full([1,2,3],f32::NAN,&device).require_grad();
                state.evidence_start=Tensor::full([1,2,3],f32::NAN,&device).require_grad();
                state.evidence_end=Tensor::full([1,2,3],f32::NAN,&device).require_grad();
                state.visibility=state.visibility.mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim(2),f32::NAN);
                state.step=state.step.mask_fill(slots.slot_valid.clone().lower_elem(0.5),99);
                pairs.pairs=pairs.pairs.mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim(2),f32::NAN);
            }
            let queries=model.queries_pointer(&pairs,&cache,&slots,&state,&pointers,&context);
            let values=host(&queries);
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values[HIDDEN..].iter().all(|&value|value==0.0));
            let weights=Tensor::from_data(TensorData::new(vec![1.0f32,2.0,3.0,4.0,1.0,2.0,3.0,4.0],[1,2,HIDDEN]),&device);
            let gradients=(queries*weights).sum().backward();
            if dirty {for tensor in [&state.relation,&state.evidence_start,&state.evidence_end] {
                assert!(host(&tensor.grad(&gradients).unwrap()).iter().all(|&value|value==0.0),
                    "invisible distributions must not enter query values or gradients");
            }}
            let mut visitor=ParameterGradients {gradients:&gradients,values:Vec::new()};model.visit(&mut visitor);
            (values,visitor.values)
        };
        let clean=run(false);let dirty=run(true);
        close(&dirty.0,&clean.0,"zero-visibility dirty state");
        for (dirty,clean) in dirty.1.iter().zip(&clean.1) {match (dirty,clean) {
            (Some(dirty),Some(clean))=>close(dirty,clean,"zero-visibility parameter gradient"),
            (None,None)=>{},_=>panic!("zero-visibility parameter gradient presence changed"),
        }}
    }

    #[test]
    fn exp004_baseline_nan_source_and_pair_padding_preserves_outputs_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let model=crate::baseline::BaselineHeadConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
            .with_labels(3).init(&device);
        let batch=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],3),&device);
        let plan=SlotPlan::queries(&batch.host,&[vec![1]]).unwrap().with_slot_padding(2);
        let slots=plan.tensors(&device);
        let run=|dirty:bool| {
            let source=Tensor::<3>::from_data(TensorData::new((0..3*HIDDEN).map(|index| {
                if index>=2*HIDDEN {if dirty {f32::NAN}else{0.0}}else{(index as f32*0.19).sin()}
            }).collect::<Vec<_>>(),[1,3,HIDDEN]),&device).require_grad();
            let pair=Tensor::<3>::from_data(TensorData::new((0..2*HIDDEN).map(|index| {
                if index>=HIDDEN {if dirty {f32::NAN}else{0.0}}else{(index as f32*0.23).cos()}
            }).collect::<Vec<_>>(),[1,2,HIDDEN]),&device).require_grad();
            let pairs=PairFeatures {entities:Tensor::empty([0,HIDDEN],&device),pairs:pair.clone()};
            let output=model.forward(&pairs,source.clone(),&batch,&slots,1);
            let values=host(&output);assert!(values.iter().all(|value|value.is_finite()));
            assert!(values[3..].iter().all(|&value|value==0.0));
            let gradients=output.square().sum().backward();
            let source_gradient=host(&source.grad(&gradients).unwrap());let pair_gradient=host(&pair.grad(&gradients).unwrap());
            assert!(source_gradient[2*HIDDEN..].iter().all(|&value|value==0.0));
            assert!(pair_gradient[HIDDEN..].iter().all(|&value|value==0.0));
            assert!(source_gradient[..2*HIDDEN].iter().any(|value|value.abs()>1e-8));
            assert!(pair_gradient[..HIDDEN].iter().any(|value|value.abs()>1e-8));
            let mut visitor=ParameterGradients {gradients:&gradients,values:Vec::new()};model.visit(&mut visitor);
            visitor.values.extend([Some(source_gradient),Some(pair_gradient)]);
            (values,visitor.values)
        };
        let clean=run(false);let dirty=run(true);
        close(&dirty.0,&clean.0,"baseline dirty-padding output");
        for (dirty,clean) in dirty.1.iter().zip(&clean.1) {match (dirty,clean) {
            (Some(dirty),Some(clean))=>close(dirty,clean,"baseline dirty-padding gradient"),
            (None,None)=>{},_=>panic!("baseline gradient presence changed"),
        }}
    }

    /// Manual transition inputs keep the registration probe independent of GPU-only profiling regions.
    fn transition_inputs(device:&Device)->(SoftState,PointerState,PointerStepOutput,Tensor<3>,Tensor<2>,DenoiseSchedule) {
        let leaf=|tensor:Tensor<3>|if device.is_autodiff() {tensor.require_grad()}else{tensor};
        let logits=||leaf(Tensor::<3>::from_data(TensorData::new(vec![0.2f32,-0.4,0.7,0.0,0.0,0.0],[1,2,3]),device));
        let state=SoftState {
            relation:leaf(Tensor::<3>::full([1,2,3],1.0/3.0,device)),
            evidence_start:Tensor::full([1,2,3],1.0/3.0,device),evidence_end:Tensor::full([1,2,3],1.0/3.0,device),
            visibility:Tensor::zeros([1,2,4],device),subject:Tensor::<2,Int>::full([1,2],-1,device),
            object:Tensor::<2,Int>::full([1,2],-1,device),step:Tensor::<2,Int>::zeros([1,2],device),
        };
        let pointers=PointerState {token:std::array::from_fn(|_|Tensor::full([1,2,3],1.0/3.0,device)),
            visibility:Tensor::zeros([1,2,4],device),observed:Tensor::zeros([1,2,4],device),
            observed_offsets:Tensor::<3,Int>::zeros([1,2,4],device)};
        let output=PointerStepOutput {annotations:StepOutput {relation:logits(),evidence_start:logits(),evidence_end:logits()},
            pointers:PointerLogits {token:std::array::from_fn(|_|logits()),byte:std::array::from_fn(|_|logits()),
                byte_queries:std::array::from_fn(|_|logits())},hidden:logits()};
        (state,pointers,output,Tensor::zeros([1,2,6],device),
            Tensor::from_data(TensorData::new(vec![1.0f32,0.0],[1,2]),device),
            DenoiseSchedule {steps:REFINEMENT_ROUNDS,eta:0.5,temperature:1.0,slot_chunk:1})
    }

    #[test]
    fn exp004_detached_transition_cuts_only_next_input_gradient_and_keeps_native_path_cpu() {
        let device=Device::ndarray().autodiff();
        for detach in [true,false] {
            let (state,pointers,output,actions,active,schedule)=transition_inputs(&device);
            let (next,_)=advance_query_training_state(&state,&pointers,&output,&schedule,&actions,&active,detach);
            let anchor=Tensor::<1>::ones([1],&device).require_grad();
            let gradients=(next.relation.slice([0..1,0..1,0..1]).sum()+anchor).backward();
            let old=state.relation.grad(&gradients);
            let raw=output.annotations.relation.grad(&gradients);
            if detach {
                assert!(old.is_none()&&raw.is_none(),"next input must not reach the preceding round");
            } else {
                assert!(host(&old.expect("unrolled old-state gradient")).iter().any(|value|value.abs()>0.0));
                assert!(host(&raw.expect("unrolled raw-logit gradient")).iter().any(|value|value.abs()>0.0));
            }
        }
        let device=Device::ndarray();
        let (state,pointers,output,actions,active,schedule)=transition_inputs(&device);
        let (actual,actual_pointers)=advance_query_training_state(&state,&pointers,&output,&schedule,&actions,&active,true);
        let (expected,expected_pointers)=advance_with_remask(&state,&pointers,&output,&schedule,&actions,&active);
        assert_eq!(actual.relation.device(),device);
        assert_eq!(host(&actual.relation),host(&expected.relation));
        assert_eq!(host(&actual_pointers.visibility),host(&expected_pointers.visibility));
    }

    #[test]
    #[ignore="run alone with DRE_EXP004_PROFILE=1 and --test-threads=1; no neural/GPU profiling regions"]
    fn exp004_detached_transition_avoids_dead_autodiff_registrations_cpu() {
        assert_eq!(std::env::var("DRE_EXP004_PROFILE").as_deref(),Ok("1"));
        let device=Device::ndarray().autodiff();
        let (state,pointers,output,actions,active,schedule)=transition_inputs(&device);
        let before=burn::backend::autodiff::profile::registration_counts();
        let (actual,actual_pointers)=advance_query_training_state(&state,&pointers,&output,&schedule,&actions,&active,true);
        let after=burn::backend::autodiff::profile::registration_counts();
        let actual_counts=(after.0-before.0,after.1-before.1);
        let before=after;
        let (former,former_pointers)=advance_with_remask(&state,&pointers,&output,&schedule,&actions,&active);
        let former=former.without_autodiff().with_autodiff();
        let former_pointers=former_pointers.without_autodiff().with_autodiff();
        let after=burn::backend::autodiff::profile::registration_counts();
        let former_counts=(after.0-before.0,after.1-before.1);
        assert_eq!(host(&actual.relation),host(&former.relation));
        for field in 0..4 {assert_eq!(host(&actual_pointers.token[field]),host(&former_pointers.token[field]));}
        assert!(former_counts.0>actual_counts.0,"dead transition registrations must be removed");
        assert!(former_counts.1>actual_counts.1,"dead transition step-map insertions must be removed");
        eprintln!("detached transition registration calls/insertions: native={actual_counts:?}, former={former_counts:?}");
    }
}
