//! Packed physical refinement must equal independent real-query document episodes.
use super::*;
use super::super::query::{QuerySupervision,SpanTarget};
use crate::denoiser::{AnnotationDenoiser,AnnotationDenoiserConfig};
use crate::state::DenoiseSchedule;
use crate::entities::{PairEncoder,PairEncoderConfig};
use crate::plan::{Candidates,DocumentEntities,Entity};
use crate::pointer::{PointerEndpoint,SourcePointerDocument};
use dre_core::{BatchLayout,DocumentLayout};
use rand::{Rng,SeedableRng};

const TOKENS:usize=256;
const QUERIES:usize=64;
const BYTES:usize=32;
const HIDDEN:usize=4;

const DIAGNOSTIC_STEPS:usize=8;
fn uniforms(plan:&SlotPlan,device:&Device)->Vec<Tensor<3>> {
    (0..DIAGNOSTIC_STEPS).map(|round|Tensor::full([plan.batch(),plan.slots_per_row(),5],
        (round as f32+0.5)/DIAGNOSTIC_STEPS as f32,device)).collect()
}
const LENGTHS:[[usize;2];2]=[[3,4],[2,3]];

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Mode {Source,Provided}
#[derive(Clone,Copy)]
struct Modes {source:bool,provided:bool}
impl Modes {
    fn enabled(self,mode:Mode)->bool {match mode {Mode::Source=>self.source,Mode::Provided=>self.provided}}
}
fn metadata(row:usize,document:usize)->SourcePointerDocument<'static> {
    let (text,token_offsets):(&str,&[(usize,usize)])=match (row,document) {
        (0,0)=>("AéZ",&[(0,1),(1,3),(3,4)]),
        (0,1)=>("wxyz",&[(0,1),(1,2),(2,3),(3,4)]),
        (1,0)=>("pq",&[(0,1),(1,2)]),
        (1,1)=>("rst",&[(0,1),(1,2),(2,3)]),
        _=>panic!("fixture document outside layout"),
    };
    SourcePointerDocument {row,document,first_token:if document==0 {0}else{LENGTHS[row][0]},text,token_offsets}
}
fn documents(rows:&[usize])->Vec<SourcePointerDocument<'static>> {
    rows.iter().enumerate().flat_map(|(physical,&original)| (0..2).map(move |document| {
        let mut source=metadata(original,document);source.row=physical;source
    })).collect()
}
fn real_count(mode:Mode,row:usize,document:usize,enabled:bool)->usize {
    if !enabled {return 0;}
    match (mode,row,document) {(Mode::Source,0,0)=>2,(Mode::Source,1,0)=>1,(Mode::Provided,0,1)=>2,_=>0}
}
fn plan(mode:Mode,rows:&[usize],only:Option<usize>,enabled:bool,padded:bool)->SlotPlan {
    let layout=DocumentLayout::packed(rows.iter().map(|&row|LENGTHS[row].to_vec()).collect(),TOKENS);
    let active=|physical:usize,document:usize|real_count(mode,rows[physical],document,enabled&&only.is_none_or(|selected|selected==document));
    let result=match mode {
        Mode::Source=>SlotPlan::queries(&layout,&rows.iter().enumerate().map(|(row,_)|(0..2).map(|doc|active(row,doc)).collect()).collect::<Vec<_>>()).unwrap(),
        Mode::Provided=> {
            let entities=rows.iter().map(|&row|(0..2).map(|document| {
                if (row,document)==(0,1) {DocumentEntities {entities:vec![
                    Entity::provided(vec![TokenSpan::new(0,1),TokenSpan::new(1,2)]),
                    Entity::provided(vec![TokenSpan::new(3,4)]),
                ]}} else {DocumentEntities::default()}
            }).collect()).collect::<Vec<Vec<_>>>();
            let pairs=rows.iter().enumerate().map(|(row,_)|(0..2).map(|doc|
                if active(row,doc)>0 {vec![(0,1),(1,0)]}else{vec![]}).collect()).collect();
            SlotPlan::new(&layout,&entities,&Candidates::Supplied(pairs)).unwrap()
        }
    };
    if padded {result.with_slot_padding(QUERIES)}else{result}
}
fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
fn close(actual:&[f32],expected:&[f32],name:&str) {
    assert_eq!(actual.len(),expected.len(),"{name} shape");
    for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
        if actual.is_infinite()||expected.is_infinite() {assert_eq!(actual,expected,"{name}[{index}]");}
        else {assert!(actual.is_finite()&&expected.is_finite()&&(actual-expected).abs()<3e-5+5e-4*expected.abs(),
            "{name}[{index}]: {actual} != {expected}");}
    }
}
fn targets(plan:&SlotPlan,mode:Mode)->RelationTargets {
    let mut supervision=vec![QuerySupervision::default();plan.batch()*plan.slots_per_row()];
    let mut gold=Vec::new();
    let mut eligibility=TargetEligibility::none(plan);
    for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
        let (first,last)=plan.document_range(row,slot.document);
        let flat=row*plan.slots_per_row()+query;
        let local=slots[..query].iter().filter(|other|other.document==slot.document).count();
        if mode==Mode::Source {
            supervision[flat]=if local==1 {QuerySupervision {labels:vec![0],relation_weight:0.25,..Default::default()}}
                else {QuerySupervision {labels:vec![1],evidence:vec![(first,first),(last,last)],relation_weight:1.0}};
        } else {
            eligibility.relation[flat]=true;eligibility.evidence[flat]=true;
            eligibility.subject[flat]=true;eligibility.object[flat]=true;
            gold.push(GoldRelation {row,document:slot.document,subject:slot.subject,object:slot.object,
                label:1+local,evidence:Some(TokenSpan::new(0,1))});
        }
    }}
    if mode==Mode::Source {RelationTargets::from_queries(plan,&supervision,3,0)}
    else {RelationTargets::new_with_eligibility(plan,&gold,3,0,0.25,eligibility).unwrap()}
}
fn fields(context:&SourcePointerContext,row:usize,document:usize,first:usize,last:usize,mode:Mode,local:usize)->[PointerEndpoint;4] {
    if mode==Mode::Source&&local==1 {return [PointerEndpoint {token:context.none,byte_offset:0};4];}
    let pair=|token:usize| {
        let source=context.token_offsets[row][token].as_ref().unwrap();
        assert_eq!(source.document,document);
        [PointerEndpoint {token,byte_offset:0},PointerEndpoint {token,byte_offset:source.end-source.start}]
    };
    let subject=pair(first);let object=pair(last);
    if mode==Mode::Provided&&local==1 {[object[0],object[1],subject[0],subject[1]]}
    else {[subject[0],subject[1],object[0],object[1]]}
}
fn observed(plan:&SlotPlan,context:&SourcePointerContext,mode:Mode)->Vec<[Option<PointerEndpoint>;4]> {
    let mut observed=vec![[None;4];plan.batch()*plan.slots_per_row()];
    if mode==Mode::Provided {
        for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
            let (first,last)=plan.document_range(row,slot.document);
            let local=slots[..query].iter().filter(|other|other.document==slot.document).count();
            observed[row*plan.slots_per_row()+query]=fields(context,row,slot.document,first,last,mode,local).map(Some);
        }}
    }
    observed
}
fn capture(refinement:&QueryRefinement,context:&SourcePointerContext,document:usize,first:usize,last:usize)->Vec<Vec<f32>> {
    assert_eq!(context.none,TOKENS);
    assert_eq!(context.byte_classes,BYTES);
    assert_eq!(refinement.rounds.len(),DIAGNOSTIC_STEPS,"the labelled diagnostic retains eight calls");
    let mut result=Vec::new();
    for round in &refinement.rounds {
        let output=&round.output;
        assert_eq!(output.annotations.evidence_start.dims()[2],TOKENS);
        for evidence in [&output.annotations.evidence_start,&output.annotations.evidence_end] {
            for query in host(evidence).chunks(TOKENS) {for (token,&score) in query.iter().enumerate() {
                if !(first..=last).contains(&token) {assert_eq!(score,f32::NEG_INFINITY,"cross-document or padded evidence key");}
            }}
        }
        for pointer in &output.pointers.token {
            assert_eq!(pointer.dims()[2],TOKENS+1);
            for query in host(pointer).chunks(TOKENS+1) {for (token,&score) in query.iter().enumerate() {
                if token!=TOKENS&&!(first..=last).contains(&token) {assert_eq!(score,f32::NEG_INFINITY,"cross-document or padded pointer key");}
            }}
        }
        assert!(context.slot_documents[0].iter().all(|&owner|owner==Some(document)));
        result.push(host(&output.hidden));
        result.push(host(&round.proposals.clone().float()));
        result.push(host(&round.candidates.clone().float()));result.push(host(&round.dependence));
        result.push(host(&round.committed.clone().float()));
        result.push(host(&round.commit.known.clone().float()));result.push(host(&round.commit.values.clone().float()));
        result.push(host(&round.commit.bytes.clone().float()));result.push(host(&round.commit.rounds.clone().float()));
        result.push(host(&round.commit.statistics));
        let active=host(&round.active);assert!(active.iter().all(|&value|value==1.0));result.push(active);
        result.push(host(&output.annotations.relation));
        result.push(host(&output.annotations.evidence_start));result.push(host(&output.annotations.evidence_end));
        for field in 0..4 {
            result.push(host(&output.pointers.token[field]));
            result.push(host(&output.pointers.byte[field]));
            result.push(host(&output.pointers.byte_queries[field]));
        }
    }
    result
}
fn loss_document(context:&SourcePointerContext,row:usize,queries:std::ops::Range<usize>,mode:Mode,
    original_row:usize,document:usize,first:usize,last:usize)->QueryLossDocument {
    let count=queries.len();
    let endpoints=(0..count).map(|local|fields(context,row,document,first,last,mode,local)).collect::<Vec<_>>();
    let pointer_alternatives=endpoints.into_iter().map(|endpoints|endpoints.map(|point|vec![point])).collect();
    let pointer_weights=(0..count).map(|local|[if mode==Mode::Source&&local==1 {0.25}else{1.0};4]).collect();
    let metadata=metadata(original_row,document);
    let mentions=if mode==Mode::Source {metadata.token_offsets.iter().map(|&(start,end)|
        context.span_endpoints(row,document,start,end).into_iter().map(|[start,end]|SpanTarget {start,end}).collect()).collect()}else{vec![]};
    QueryLossDocument {row,queries,pointer_alternatives,pointer_weights,mentions}
}
fn joint_objective(refinement:&QueryRefinement,context:&SourcePointerContext,targets:&RelationTargets,
    documents:&[QueryLossDocument],mode:Mode)->Tensor<1> {
    let device=context.values.device();let mut owners=Vec::new();let mut values=Vec::new();
    let mut group=Vec::new();let mut known=Vec::new();let mut weights=Vec::new();
    for document in documents {
        let mass=document.queries.clone().map(|query|targets.relation_weight(document.row*context.prior.dims()[1]+query)).sum::<f32>();
        for (local,query) in document.queries.clone().enumerate() {
            let owner=document.row*context.prior.dims()[1]+query;let weight=targets.relation_weight(owner);
            if weight<=0.0 {continue;}
            let id=weights.len();weights.push(weight/mass);
            known.extend([true,mode==Mode::Source,mode==Mode::Source,mode==Mode::Source,mode==Mode::Source]);
            for &label in targets.labels(owner) {
                owners.push(owner as i64);group.push(id as i64);values.push(label as i64);
                for field in 0..4 {values.push(if mode==Mode::Source {document.pointer_alternatives[local][field][0].token as i64}else{0});}
            }
        }
    }
    if weights.is_empty() {return Tensor::zeros([1],&device);}
    let groups=weights.len();
    let events=crate::joint_circuit::JointGoldEvents::from_host_weighted(owners,values,group,known,groups,weights,&device);
    refinement.rounds.iter().fold(Tensor::zeros([1],&device),|sum,round|
        sum+round.circuit.joint_nll_from_call(&events,&round.supplied).0/refinement.rounds.len() as f64)
}
fn document_loss(model:&AnnotationDenoiser,refinement:QueryRefinement,context:&SourcePointerContext,
    targets:&RelationTargets,mode:Mode,original_row:usize,document:usize,first:usize,last:usize,schedule:&DenoiseSchedule)
    ->(Tensor<1>,[f32;4],Vec<Vec<f32>>,u64) {
    let device=context.values.device();
    let count=context.prior.dims()[1];
    let document_targets=loss_document(context,0,0..count,mode,original_row,document,first,last);
    let joint=joint_objective(&refinement,context,targets,std::slice::from_ref(&document_targets),mode);
    let pointers=PointerTargets::new(context,&document_targets.pointer_alternatives,&document_targets.pointer_weights,&device).unwrap();
    let mentions=if document_targets.mentions.is_empty() {vec![]}else{
        vec![MentionBoundaryDocument {row:0,queries:(0,count),mentions:document_targets.mentions}]
    };
    let snapshots=capture(&refinement,context,document,first,last);
    let mut rng=StdRng::seed_from_u64(1701+original_row as u64*19+document as u64);
    let loss=model.joint_query_loss(refinement,context,targets,&pointers,&mentions,schedule,&mut rng);
    let values=[host(&joint)[0],host(&loss.evidence)[0],host(&loss.pointer)[0],host(&loss.mention)[0]];
    (joint+loss.evidence+loss.pointer+loss.mention,values,snapshots,rng.random::<u64>())
}
struct ResultSnapshot {loss:f32,terms:Vec<f32>,forward:Vec<Vec<f32>>,gradients:Vec<(&'static str,Vec<f32>)>,forwards:usize,rng_next:Vec<u64>}
fn run(model:&AnnotationDenoiser,pool:&PairEncoder,modes:Modes,batched:bool,device:&Device)->ResultSnapshot {
    let early=Tensor::<3>::from_data(TensorData::new((0..2*TOKENS*HIDDEN).map(|i|((i%23) as f32-9.0)/17.0).collect::<Vec<_>>(),[2,TOKENS,HIDDEN]),device).require_grad();
    let final_source=Tensor::<3>::from_data(TensorData::new((0..2*TOKENS*HIDDEN).map(|i|((i%31) as f32-12.0)/19.0).collect::<Vec<_>>(),[2,TOKENS,HIDDEN]),device).require_grad();
    let config=DenoiserTrainingConfig::new().with_detach_between_steps(false);
    let schedule=DenoiseSchedule {steps:DIAGNOSTIC_STEPS,eta:0.5,temperature:1.0,slot_chunk:QUERIES};
    let mut total=Tensor::zeros([1],device);let mut terms=vec![0.0;4];let mut forward=Vec::new();let mut count=0;let mut forwards=0;let mut rng_next=Vec::new();
    if batched {
        let layout=BatchLayout::new(DocumentLayout::packed(LENGTHS.iter().map(|row|row.to_vec()).collect(),TOKENS),device);
        let cache=model.prepare(early.clone(),final_source.clone(),&layout);
        let source_plan=plan(Mode::Source,&[0,1],None,modes.source,true);
        let base=SourcePointerContext::new_padded(&source_plan,final_source.clone(),&documents(&[0,1]),model.pointer_head.none.val(),BYTES).unwrap();
        for mode in [Mode::Source,Mode::Provided] {
            let plan=if mode==Mode::Source {source_plan.clone()}else{plan(mode,&[0,1],None,modes.provided,true)};
            if plan.slot_count()==0 {continue;}
            let context=base.for_plan(&plan).unwrap();let slots=plan.tensors(device);
            let pairs=if mode==Mode::Source {model.source_pairs(&plan)}else{pool.forward(final_source.clone(),&slots)};
            let observed=observed(&plan,&context,mode);
            let draws=uniforms(&plan,device);
            let refinement=model.joint_query_forward(QueryForwardInputs { plan: &plan, slots: &slots, pairs: &pairs, cache: &cache, context: &context, relation_domains: &crate::joint_circuit::RelationDomains::all(&plan,3,0,device), observed: &observed, proposal_uniforms: &draws, action_uniforms: &(&draws).iter().map(|draw|draw.clone().slice([0..draw.dims()[0],0..draw.dims()[1],0..2])).collect::<Vec<_>>(),state_schedule:None },&schedule,&config,0).unwrap();
            forwards+=1;
            let full_targets=targets(&plan,mode);
            let mut descriptors=Vec::new();let mut rngs=Vec::new();
            for (row,entries) in plan.rows().iter().enumerate() {for document in 0..2 {
                let start=entries.iter().position(|slot|slot.document==document);
                let Some(start)=start else {continue;};
                let end=start+entries[start..].iter().take_while(|slot|slot.document==document).count();
                let (first,last)=plan.document_range(row,document);
                let view=refinement.slot_view(row,start..end);let context_view=context.slot_view(row,start..end);
                forward.extend(capture(&view,&context_view,document,first,last));
                descriptors.push(loss_document(&context,row,start..end,mode,row,document,first,last));
                rngs.push(StdRng::seed_from_u64(1701+row as u64*19+document as u64));
                count+=1;
            }}
            let joint=joint_objective(&refinement,&context,&full_targets,&descriptors,mode);
            let objective=model.joint_query_batch_loss(refinement,&context,&full_targets,&descriptors,&schedule,&mut rngs,65_536);
            let values=[host(&joint)[0],host(&objective.evidence)[0],host(&objective.pointer)[0],host(&objective.mention)[0]];
            for (total,value) in terms.iter_mut().zip(values) {*total+=value;}
            total=total+joint+objective.evidence+objective.pointer+objective.mention;
            rng_next.extend(rngs.iter_mut().map(|rng|rng.random::<u64>()));
        }
    } else {
        for mode in [Mode::Source,Mode::Provided] {for row in 0..2 {for document in 0..2 {
            if real_count(mode,row,document,modes.enabled(mode))==0 {continue;}
            let plan=plan(mode,&[row],Some(document),true,false);let slots=plan.tensors(device);
            assert_eq!(plan.slot_count(),real_count(mode,row,document,true));
            let (first,last)=plan.document_range(0,document);
            // Independent references remove every other document's feature values, exposing any missing key mask.
            let mask=Tensor::<3>::from_data(TensorData::new((0..TOKENS).map(|token|if (first..=last).contains(&token) {1.0f32}else{0.0}).collect::<Vec<_>>(),[1,TOKENS,1]),device);
            let early_row=early.clone().slice([row..row+1])*mask.clone();
            let final_row=final_source.clone().slice([row..row+1])*mask;
            let layout=BatchLayout::new(DocumentLayout::packed(vec![LENGTHS[row].to_vec()],TOKENS),device);
            let cache=model.prepare(early_row,final_row.clone(),&layout);
            let context=SourcePointerContext::new_padded(&plan,final_row.clone(),&documents(&[row]),model.pointer_head.none.val(),BYTES).unwrap();
            let pairs=if mode==Mode::Source {model.source_pairs(&plan)}else{pool.forward(final_row,&slots)};
            let observed=observed(&plan,&context,mode);
            let draws=uniforms(&plan,device);
            let refinement=model.joint_query_forward(QueryForwardInputs { plan: &plan, slots: &slots, pairs: &pairs, cache: &cache, context: &context, relation_domains: &crate::joint_circuit::RelationDomains::all(&plan,3,0,device), observed: &observed, proposal_uniforms: &draws, action_uniforms: &(&draws).iter().map(|draw|draw.clone().slice([0..draw.dims()[0],0..draw.dims()[1],0..2])).collect::<Vec<_>>(),state_schedule:None },&schedule,&config,0).unwrap();
            forwards+=1;
            let selected=targets(&plan,mode).slot_view(0,0..plan.slot_count());
            let (loss,values,snapshots,next)=document_loss(model,refinement,&context,&selected,mode,row,document,first,last,&schedule);
            total=total+loss;for (total,value) in terms.iter_mut().zip(values) {*total+=value;}
            forward.extend(snapshots);rng_next.push(next);count+=1;
        }}}
    }
    assert!(count>0);
    let total=total/count as f64;let loss=host(&total)[0];let grads=total.backward();
    macro_rules! gradient {($name:literal,$tensor:expr)=>{{let value=$tensor;($name,value.grad(&grads).map(|gradient|host(&gradient)).unwrap_or_else(||vec![0.0;value.dims().iter().product()]))}};}
    let gradients=vec![gradient!("H_early",early),gradient!("H_final",final_source),
        gradient!("source query",model.source_query.val()),gradient!("query position",model.source_query_position.weight.val()),
        gradient!("relation head",model.relation_head.weight.val()),gradient!("S1 query",model.sparse_global_attention_1.query.weight.val()),
        gradient!("S1 key",model.sparse_global_attention_1.key.weight.val()),gradient!("S2 query",model.sparse_global_attention_2.query.weight.val()),
        gradient!("S2 value",model.sparse_global_attention_2.value.weight.val()),gradient!("pointer start",model.pointer_head.subject_start_query.weight.val()),
        gradient!("pointer byte",model.pointer_head.subject_start_byte_query.weight.val()),gradient!("pair projection",pool.pair_projection.weight.val()),
        gradient!("mention projection",pool.mention_projection.weight.val()),
        gradient!("graph query",model.graph.query.weight.val()),gradient!("graph value",model.graph.value.weight.val()),
        gradient!("graph update",model.graph.update_in.weight.val())];
    ResultSnapshot {loss,terms,forward,gradients,forwards,rng_next}
}
fn compare(modes:Modes) {
    let device=Device::ndarray().autodiff();
    let mut model=AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
        .with_graph_hidden(HIDDEN).with_labels(3).with_refinement_steps(DIAGNOSTIC_STEPS).with_max_refinement_steps(DIAGNOSTIC_STEPS).init(&device);
    model.refinement_actions.relation.weight=burn::module::Param::from_tensor(Tensor::zeros(model.refinement_actions.relation.weight.val().dims(),&device));
    model.refinement_actions.relation.bias=Some(burn::module::Param::from_tensor(Tensor::from_floats([100.0,0.0],&device)));
    let pool=PairEncoderConfig::new().with_hidden(HIDDEN).with_distance_features(2).init(&device);
    let actual=run(&model,&pool,modes,true,&device);
    let expected=run(&model,&pool,modes,false,&device);
    assert_eq!(actual.forwards,usize::from(modes.source)+usize::from(modes.provided));
    assert_eq!(expected.forwards,2*usize::from(modes.source)+usize::from(modes.provided));
    close(&[actual.loss],&[expected.loss],"document-mean total");close(&actual.terms,&expected.terms,"document-normalized term sums");
    assert_eq!(actual.rng_next,expected.rng_next,"per-document evidence RNG continuation");
    assert_eq!(actual.forward.len(),expected.forward.len());
    for (actual,expected) in actual.forward.iter().zip(&expected.forward) {close(actual,expected,"retained logits");}
    for ((name,actual),(expected_name,expected)) in actual.gradients.iter().zip(&expected.gradients) {
        assert_eq!(name,expected_name);close(actual,expected,name);
        let active=match *name {"source query"|"query position"|"pointer start"|"pointer byte"=>modes.source,
            "pair projection"|"mention projection"|"graph query"=>modes.provided,_=>true};
        if active {assert!(actual.iter().any(|value|value.abs()>1e-8),"{name} must receive a gradient");}
        // Conditioning on supplied endpoints cancels algebraically; f32 autodiff can leave ~1e-15 residue.
        // 1e-12 stays four orders below the active-gradient check above.
        else {assert!(actual.iter().all(|value|value.abs()<1e-12),"unused mode parameters have a gradient: {name}");}
    }
    for (_,gradient) in &actual.gradients[..2] {
        // Row one's second document has no real query in either mode; physical padding has no query anywhere.
        for row in 0..2 {for token in 0..TOKENS {
            let unused=token>=LENGTHS[row].iter().sum::<usize>()||(row==1&&token>=LENGTHS[1][0]);
            if unused {assert!(gradient[(row*TOKENS+token)*HIDDEN..(row*TOKENS+token+1)*HIDDEN].iter().all(|value|value.abs()<1e-8),"cross-document/padding leaf gradient");}
        }}
    }
}
#[test]
fn exp004_packed_two_mode_chain_matches_per_document_outputs_losses_and_gradients() {
    compare(Modes {source:true,provided:true});
}
#[test]
fn exp004_packed_chain_skips_empty_other_mode_without_changing_real_queries() {
    compare(Modes {source:true,provided:false});
    compare(Modes {source:false,provided:true});
}

fn source_chunk_snapshot(model:&AnnotationDenoiser,chunk:usize,device:&Device)->ResultSnapshot {
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],TOKENS),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![65]]).unwrap().with_slot_padding(128);
    assert_eq!((plan.slot_count(),plan.slots_per_row()),(65,128));
    assert_eq!(plan.rows()[0][64].document,0,"query 64 must remain real across the chunk boundary");
    let slots=plan.tensors(device);
    let early=Tensor::<3>::from_data(TensorData::new((0..TOKENS*HIDDEN)
        .map(|index|((index%23) as f32-9.0)/17.0).collect::<Vec<_>>(),[1,TOKENS,HIDDEN]),device).require_grad();
    let final_source=Tensor::<3>::from_data(TensorData::new((0..TOKENS*HIDDEN)
        .map(|index|((index%31) as f32-12.0)/19.0).collect::<Vec<_>>(),[1,TOKENS,HIDDEN]),device).require_grad();
    let context=SourcePointerContext::new_padded(&plan,final_source.clone(),&[metadata(0,0)],model.pointer_head.none.val(),BYTES).unwrap();
    let pairs=model.source_pairs(&plan);
    let cache=model.prepare(early.clone(),final_source.clone(),&layout);
    let observations=vec![[None;4];128];
    let schedule=DenoiseSchedule {steps:DIAGNOSTIC_STEPS,eta:0.5,temperature:0.8,slot_chunk:chunk};
    let config=DenoiserTrainingConfig::new().with_detach_between_steps(false);
    let draws=uniforms(&plan,device);
    let refinement=model.joint_query_forward(QueryForwardInputs { plan: &plan, slots: &slots, pairs: &pairs, cache: &cache, context: &context, relation_domains: &crate::joint_circuit::RelationDomains::all(&plan,3,0,device), observed: &observations, proposal_uniforms: &draws, action_uniforms: &(&draws).iter().map(|draw|draw.clone().slice([0..draw.dims()[0],0..draw.dims()[1],0..2])).collect::<Vec<_>>(),state_schedule:None },&schedule,&config,0).unwrap();
    assert_eq!(refinement.rounds.len(),DIAGNOSTIC_STEPS);
    let forward=capture(&refinement.slot_view(0,0..65),&context.slot_view(0,0..65),0,0,2);
    let targets=targets(&plan,Mode::Source);
    let documents=[loss_document(&context,0,0..65,Mode::Source,0,0,0,2)];
    let mut rngs=[StdRng::seed_from_u64(1701)];
    let joint=joint_objective(&refinement,&context,&targets,&documents,Mode::Source);
    let objective=model.joint_query_batch_loss(refinement,&context,&targets,&documents,&schedule,&mut rngs,65_536);
    let terms=vec![host(&joint)[0],host(&objective.evidence)[0],
        host(&objective.pointer)[0],host(&objective.mention)[0]];
    let total=joint+objective.evidence+objective.pointer+objective.mention;
    let loss=host(&total)[0];
    let grads=total.backward();
    macro_rules! gradient {
        ($name:literal,$tensor:expr)=>{{
            let tensor=$tensor;
            ($name,host(&tensor.grad(&grads).expect(concat!("source chunk gradient: ",$name))))
        }};
    }
    let gradients=vec![
        gradient!("H_early",early),gradient!("H_final",final_source),
        gradient!("source query",model.source_query.val()),
        gradient!("query position",model.source_query_position.weight.val()),
        gradient!("relation head",model.relation_head.weight.val()),
        gradient!("evidence source",model.evidence_source.weight.val()),
        gradient!("evidence start key",model.evidence_start_key.weight.val()),
        gradient!("evidence end key",model.evidence_end_key.weight.val()),
        gradient!("evidence start query",model.evidence_start_query.weight.val()),
        gradient!("evidence end query",model.evidence_end_query.weight.val()),
        gradient!("S1 query",model.sparse_global_attention_1.query.weight.val()),
        gradient!("S1 key",model.sparse_global_attention_1.key.weight.val()),
        gradient!("S1 value",model.sparse_global_attention_1.value.weight.val()),
        gradient!("S1 output",model.sparse_global_attention_1.output.weight.val()),
        gradient!("S2 query",model.sparse_global_attention_2.query.weight.val()),
        gradient!("S2 key",model.sparse_global_attention_2.key.weight.val()),
        gradient!("S2 value",model.sparse_global_attention_2.value.weight.val()),
        gradient!("S2 output",model.sparse_global_attention_2.output.weight.val()),
        gradient!("graph query",model.graph.query.weight.val()),
        gradient!("graph key",model.graph.key.weight.val()),
        gradient!("graph value",model.graph.value.weight.val()),
        gradient!("graph output",model.graph.output.weight.val()),
        gradient!("graph update in",model.graph.update_in.weight.val()),
        gradient!("graph update out",model.graph.update_out.weight.val()),
        gradient!("subject start",model.pointer_head.subject_start_query.weight.val()),
        gradient!("subject end",model.pointer_head.subject_end_query.weight.val()),
        gradient!("object start",model.pointer_head.object_start_query.weight.val()),
        gradient!("object end",model.pointer_head.object_end_query.weight.val()),
        gradient!("subject start byte",model.pointer_head.subject_start_byte_query.weight.val()),
        gradient!("subject end byte",model.pointer_head.subject_end_byte_query.weight.val()),
        gradient!("object start byte",model.pointer_head.object_start_byte_query.weight.val()),
        gradient!("object end byte",model.pointer_head.object_end_byte_query.weight.val()),
        gradient!("NONE",model.pointer_head.none.val()),
        gradient!("boundary masks",model.pointer_head.masks.val()),
    ];
    ResultSnapshot {loss,terms,forward,gradients,forwards:1,rng_next:vec![rngs[0].random::<u64>()]}
}

#[test]
fn exp004_source_chain_slot_chunks_match_values_and_gradients() {
    let device=Device::ndarray().autodiff();
    let mut model=AnnotationDenoiserConfig::new().with_hidden(HIDDEN).with_heads(1).with_head_dim(HIDDEN)
        .with_graph_hidden(HIDDEN).with_labels(3).with_refinement_steps(DIAGNOSTIC_STEPS).with_max_refinement_steps(DIAGNOSTIC_STEPS).init(&device);
    model.refinement_actions.relation.weight=burn::module::Param::from_tensor(Tensor::zeros(model.refinement_actions.relation.weight.val().dims(),&device));
    model.refinement_actions.relation.bias=Some(burn::module::Param::from_tensor(Tensor::from_floats([100.0,0.0],&device)));
    let reference=source_chunk_snapshot(&model,64,&device);
    for chunk in [256usize,512,2048] {
        let actual=source_chunk_snapshot(&model,chunk,&device);
        close(&[actual.loss],&[reference.loss],"source chunk total loss");
        close(&actual.terms,&reference.terms,"source chunk document-normalized terms");
        assert_eq!(actual.rng_next,reference.rng_next,"chunking must not change evidence RNG continuation");
        assert_eq!(actual.forward.len(),reference.forward.len());
        for (actual,expected) in actual.forward.iter().zip(&reference.forward) {
            close(actual,expected,"source chunk retained relation/evidence/token/byte logits");
        }
        for ((name,actual),(expected_name,expected)) in actual.gradients.iter().zip(&reference.gradients) {
            assert_eq!(name,expected_name);
            close(actual,expected,name);
            if matches!(*name, "graph query" | "graph key") {
                assert!(actual.iter().all(|&value| value.abs() < 1e-12),
                    "{name}: self-only unknown-query softmax has no Q/K adjoint");
            } else {
                assert!(actual.iter().any(|&value|value!=0.0),"{name} must have an actual source-chain adjoint");
            }
        }
        for (_,gradient) in &actual.gradients[..2] {
            assert!(gradient[3*HIDDEN..].iter().all(|value|value.abs()<1e-8),
                "source chunking must not introduce gradients on padded source tokens");
        }
    }
}
