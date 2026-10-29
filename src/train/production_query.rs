//! EXP-004 source-query and fixed-endpoint training, with one encoder pass per physical batch.
use super::*;
use std::collections::BTreeSet;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::training::query::{QueryGold,QueryMatching,QuerySupervision,SpanTarget,MentionBoundaryDocument,match_queries};
use dre_relations::training::query_chain::{QueryForwardInputs,QueryLossDocument,QueryScoreCache};
use dre_relations::joint_circuit::JointGoldEvents;

#[path="production_head_targets.rs"]
mod head_targets;
#[path="production_learned_heads.rs"]
mod learned_heads;
#[path="production_refinement_rng.rs"]
mod refinement_rng;
#[path="production_mentions_first.rs"]
mod mentions_first;


pub(super) const JOINT_METRIC_ROUNDS:usize=10;
pub(super) const JOINT_METRIC_WIDTH:usize=10;
pub(super) const JOINT_METRIC_VALUES:usize=JOINT_METRIC_ROUNDS*JOINT_METRIC_WIDTH;

/// The central BANK_TRAINING_MIX_POLICY declares 1:1, one episode per logical document.
/// Selection is stable under physical repacking and alternates modes on consecutive updates.
fn gold_bank_episode(example:&ProductionExample,step:usize,rng_seed:u64)->bool {
    use sha2::{Digest,Sha256};
    let mut identity=Sha256::new();
    identity.update(example.record.source.as_bytes());identity.update([0]);
    identity.update(example.record.id.as_bytes());identity.update([0]);identity.update(example.record.text.as_bytes());
    let digest=identity.finalize();
    (u64::from(digest[0])^rng_seed^step as u64)&1==0
}

/// Round NLLs are contributions to the optimized sum, not independently averaged losses.
pub(super) fn joint_round_report(values:&[f64;JOINT_METRIC_VALUES])->Value {
    json!({"rounds":values.chunks_exact(JOINT_METRIC_WIDTH).enumerate().map(|(round,value)|
        json!({"round":round+1,"joint_nll":value[0],"candidates":value[1] as u64,
            "committed":value[2] as u64,"deferred":value[3] as u64,
            "forced_by_cap":value[4] as u64,"cap_queries":value[5] as u64,
            "continue_actions":value[6] as u64,"finish_actions":value[7] as u64,
            "forced_actions":value[8] as u64,"executed_query_rows":value[9] as u64})).collect::<Vec<_>>(),
        "joint_nll_semantics":"weighted contributions; sum equals step joint_nll",
        "commitment_semantics":"learned document form-bank and query commit actions; cap completion is reported separately; dependence is a feature, never a readiness rule"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub baseline:Tensor<1>,pub evidence:Tensor<1>,pub pointer:Tensor<1>,
    pub mention:Tensor<1>,pub energy:Tensor<1>,
    pub boundary_pair:Tensor<1>,pub fact_output:Tensor<1>,pub duplicate_fact:Tensor<1>,pub same_entity:Tensor<1>,
    pub joint_nll:Tensor<1>,pub joint_known_queries:usize,
    /// Direct gold-event NLL of the state circuit (PLAN §0.7); zero when it is off.
    pub state_nll:Tensor<1>,
    pub joint_round_metrics:Tensor<2>,
    pub refinement_action:Tensor<1>,pub refinement_baseline:Tensor<1>,pub refinement_compute:f64,
    pub refinement_returns:Vec<dre_relations::refinement_action::ReturnComponents>,
    /// `(row,document,source,id,provided)` for host returns; `provided` explicitly identifies
    /// gold/supplied-bank episodes rather than inferring their mode from source IDs.
    pub refinement_return_documents:Vec<(usize,usize,String,String,bool)>,
    /// Diagnostic only: same physical-mode/document-weighted sum as the Fact loss, not a pooled F1.
    pub fact_output_soft_f1:Tensor<1>,
    pub head_known:[usize;4],pub head_positive:[usize;4],pub tokens:usize,pub slots:usize,
    pub mention_head_bce:Tensor<1>,pub mention_head_byte:Tensor<1>,pub mention_head_positive:usize,pub mention_head_negative:usize,
    /// Full union/link counts, then capped documents, dropped entities and dropped mentions, before gold substitution.
    pub predicted_bank_counts:[usize;8],
    pub matched:usize,pub overflow:usize,pub unavailable:usize,pub supervised:usize,
    pub unavailable_mentions:usize,
    pub unavailable_span_gold:usize,pub unavailable_predicted_bank_gold:usize,pub unavailable_provided_bank_gold:usize,
    pub proposed_documents:usize,pub provided_documents:usize,
}

impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        let zero=||Tensor::zeros([1],device);
        Self {total:zero(),baseline:zero(),evidence:zero(),pointer:zero(),mention:zero(),energy:zero(),
            boundary_pair:zero(),fact_output:zero(),duplicate_fact:zero(),same_entity:zero(),
            joint_nll:zero(),joint_known_queries:0,state_nll:zero(),fact_output_soft_f1:zero(),
            joint_round_metrics:Tensor::zeros([JOINT_METRIC_ROUNDS,JOINT_METRIC_WIDTH],device),
            refinement_action:zero(),refinement_baseline:zero(),refinement_compute:0.0,
            refinement_returns:Vec::new(),refinement_return_documents:Vec::new(),
            head_known:[0;4],head_positive:[0;4],
            mention_head_bce:zero(),mention_head_byte:zero(),mention_head_positive:0,mention_head_negative:0,
            predicted_bank_counts:[0;8],
            tokens,slots:0,matched:0,overflow:0,unavailable:0,unavailable_mentions:0,supervised:0,
            unavailable_span_gold:0,unavailable_predicted_bank_gold:0,unavailable_provided_bank_gold:0,
            proposed_documents:0,provided_documents:0}
    }
}

fn empty_partial_batch(examples:&[ProductionExample],physical:&PlannedMicrobatch,device:&Device)->Option<JointObjective> {
    if !physical.placement.iter().flatten().all(|&index|examples[index].record.source!="redocred"
        && examples[index].record.relations.is_empty()&&examples[index].record.entities.is_empty()) {return None;}
    let mut result=JointObjective::zero(device,physical.placement.iter().flatten().map(|&index|examples[index].tokenized.len()).sum());
    result.proposed_documents=physical.placement.iter().flatten().count();
    Some(result)
}

fn provided_episode(example:&ProductionExample,step:usize,rng_seed:u64)->bool {
    if example.candidate_pairs.is_empty() {return false;}
    let identity=dre_text::source::sha256(example.record.id.as_bytes());
    (u64::from(identity[0])^rng_seed^step as u64)&1==0
}

pub(super) fn phase2_slot_count(example:&ProductionExample,config:&RelationExtractorConfig,step:usize,rng_seed:u64)->usize {
    if config.is_a5() {
        if gold_bank_episode(example,step,rng_seed) {
            let entities=example.record.entities.len();entities*entities.saturating_sub(1)
        }else{config.denoiser.source_queries.count(example.tokenized.len())}
    }
    else if provided_episode(example,step,rng_seed) {example.candidate_pairs.len()}
    else {config.denoiser.source_queries.count(example.tokenized.len())}
}

pub(crate) fn phase2_plans(examples:&[ProductionExample],config:&RelationExtractorConfig,limits:&MicrobatchLimits,
    step:usize,rng_seed:u64)->Result<Vec<PlannedMicrobatch>,String> {
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    let queries=examples.iter().map(|example|phase2_slot_count(example,config,step,rng_seed)).collect::<Vec<_>>();
    plan_query_microbatches(&lengths,&queries,limits)
}

fn exact_span(context:&SourcePointerContext,row:usize,document:usize,start:usize,end:usize)->Vec<SpanTarget> {
    context.span_endpoints(row,document,start,end).into_iter().map(|[start,end]|SpanTarget {start,end}).collect()
}

fn entity_spans(example:&ProductionExample,context:&SourcePointerContext,row:usize,document:usize)->Vec<Vec<SpanTarget>> {
    example.record.entities.iter().map(|entity|entity.mentions.iter().flat_map(|mention|
        exact_span(context,row,document,mention.start,mention.end)).collect()).collect()
}

fn provided_observation(entities:&[Vec<SpanTarget>],subject:usize,object:usize)->([Option<PointerEndpoint>;4],bool) {
    let subject=entities[subject].first();let object=entities[object].first();
    ([subject.map(|span|span.start),subject.map(|span|span.end),
        object.map(|span|span.start),object.map(|span|span.end)],subject.is_none()||object.is_none())
}

fn released_gold(example:&ProductionExample,entities:&[Vec<SpanTarget>],config:&RelationExtractorConfig,first_token:usize)
    ->(Vec<head_targets::GoldTriple>,Vec<QueryGold>) {
    let released=example.record.relations.iter().map(|relation|(relation.subject,relation.object,relation.label.as_str())).collect::<BTreeSet<_>>();
    let mut targets=std::collections::BTreeMap::<(usize,usize,usize),Vec<(usize,usize)>>::new();
    for target in &example.gold {
        let key=(target.subject,target.object,target.label);
        if !released.contains(&(target.subject,target.object,config.ontology.labels[target.label].as_str())) {continue;}
        let evidence=targets.entry(key).or_default();
        if let Some(span)=target.evidence {
            let span=(first_token+span.start,first_token+span.end-1);
            if !evidence.contains(&span) {evidence.push(span);}
        }
    }
    targets.into_iter().map(|((subject,object,label),evidence)|(head_targets::GoldTriple {subject,object,label},QueryGold {
        label,subject:entities[subject].clone(),object:entities[object].clone(),evidence,
    })).unzip()
}

fn mention_documents(example:&ProductionExample,context:&SourcePointerContext,row:usize,document:usize,queries:usize)->(Vec<MentionBoundaryDocument>,usize) {
    if example.record.source!="redocred" || queries==0 {return (Vec::new(),0);}
    let all=example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end)))
        .collect::<BTreeSet<_>>();
    let mut unavailable=0;
    let mentions=all.into_iter().filter_map(|(start,end)| {
        let spans=exact_span(context,row,document,start,end);
        if spans.is_empty() {unavailable+=1;None} else {Some(spans)}
    }).collect();
    (vec![MentionBoundaryDocument {row:0,queries:(0,queries),mentions}],unavailable)
}

#[derive(Clone)]
struct PackedDocument {
    example:usize,row:usize,document:usize,first_token:usize,
    queries:std::ops::Range<usize>,provided:bool,
}
fn document_matching(model:&RelationExtractor,config:&RelationExtractorConfig,context:&SourcePointerContext,
    output:&dre_relations::pointer::PointerStepOutput,document:&PackedDocument,gold:&[QueryGold],
    profile_context:profile::Context)->Result<QueryMatching,String> {
    if !gold.iter().any(|target|!target.subject.is_empty()&&!target.object.is_empty()) {
        return Ok(QueryMatching {unavailable_gold:gold.len(),..Default::default()});
    }
    let detached=output.pointers.without_autodiff().slot_view(document.row,document.queries.clone());
    let detached_context=context.without_autodiff().slot_view(document.row,document.queries.clone());
    let head=model.denoiser.pointer_head.valid();
    let scores_profile=profile::begin("matching_scores_and_gold_byte_readbacks",profile_context);
    let scores=QueryScoreCache::new(&head,output.annotations.relation.clone().inner()
        .slice([document.row..document.row+1,document.queries.clone()]),&detached,&detached_context,gold,config.train.slot_chunk);
    profile::finish_host(scores_profile);
    let hungarian_profile=profile::begin("hungarian_cpu",profile_context);
    let matching=match_queries(gold,&(0..document.queries.len()).collect::<Vec<_>>(),
        |query,label|scores.relation_nll(query,label),|query,field,endpoint|scores.endpoint_nll(query,field,endpoint))?;
    profile::finish_host(hungarian_profile);Ok(matching)
}


type JointSpans=BTreeMap<(usize,usize,usize),Vec<SpanTarget>>;

/// Loss events condition only on supplied endpoints. Model commitments remain recurrent context,
/// never gold observations. Each document contributes its normalized eligible-query weights once.
#[derive(Default)]
struct JointGoldHost {
    owners:Vec<i64>,values:Vec<i64>,group:Vec<i64>,known:Vec<bool>,weight:Vec<f32>,
}

fn joint_gold(context:&SourcePointerContext,targets:&RelationTargets,spans:&JointSpans,
    document:&PackedDocument,supplied:&[[Option<PointerEndpoint>;4]],merged:&mut JointGoldHost) {
    let [batch,queries,_]=context.prior.dims();
    assert_eq!(supplied.len(),batch*queries);
    let first_group=merged.weight.len();
    for query in document.queries.clone() {
        let flat=document.row*queries+query;
        assert_eq!(context.slot_documents[document.row][query],Some(document.document),
            "joint target query {flat} must belong to document {}",document.document);
        let relation_known=targets.relation_weight(flat)>0.0;
        let mut known=[false;5];known[0]=relation_known;
        let mentions:[Vec<(usize,usize)>;2]=std::array::from_fn(|role| {
            let candidates=spans.get(&(document.row,query,role)).map(Vec::as_slice).unwrap_or_default();
            if candidates.is_empty() {return vec![(0,0)];}
            for span in candidates {
                assert!(span.start.token<=span.end.token&&span.end.token<context.none,
                    "joint target query {flat}, role {role} has invalid token coordinates");
                assert!([span.start,span.end].iter().all(|endpoint|context.token_offsets[document.row][endpoint.token]
                    .as_ref().is_some_and(|token|token.document==document.document)),
                    "joint target query {flat}, role {role} crosses its source document");
            }
            // A partially supplied role stays a coherent event; incompatible alternatives have
            // zero mass rather than creating a cross-mention pair with the supplied endpoint.
            let free=supplied[flat][2*role].is_none()||supplied[flat][2*role+1].is_none();
            known[1+2*role]=free;known[2+2*role]=free;
            candidates.iter().map(|span|(span.start.token,span.end.token)).collect::<BTreeSet<_>>().into_iter().collect()
        });
        if !known.iter().any(|&field|field) {continue;}
        let labels=if relation_known {targets.labels(flat).to_vec()}else{vec![0]};
        let mut assignments=BTreeSet::new();
        for &label in &labels {for &(ss,se) in &mentions[0] {for &(os,oe) in &mentions[1] {
            let mut values=[label as i64,ss as i64,se as i64,os as i64,oe as i64];
            for field in 0..5 {if !known[field] {values[field]=0;}}
            assignments.insert(values);
        }}}
        assert!(!assignments.is_empty(),"joint target query {flat} has no event alternative");
        let group=merged.weight.len();
        for assignment in assignments {
            merged.owners.push(flat as i64);merged.values.extend(assignment);merged.group.push(group as i64);
        }
        merged.known.extend(known);
        merged.weight.push(if relation_known {targets.relation_weight(flat)}else{1.0});
    }
    let mass=merged.weight[first_group..].iter().sum::<f32>();
    if mass>0.0 {for weight in &mut merged.weight[first_group..] {*weight/=mass;}}
}

fn joint_events(host:JointGoldHost,device:&Device)->JointGoldEvents {
    let groups=host.weight.len();
    JointGoldEvents::from_host_weighted(host.owners,host.values,host.group,host.known,groups,host.weight,device)
}

fn add_joint_rounds(result:&mut JointObjective,refinement:&dre_relations::training::query_chain::QueryRefinement,
    host:JointGoldHost,logical_documents:usize,round_divisor:usize,first_round:usize) {
    let groups=host.weight.len();
    let mut owners=vec![0i32;groups];
    for (&owner,&group) in host.owners.iter().zip(&host.group) {owners[group as usize]=owner as i32;}
    let owners=Tensor::<1,Int>::from_data(TensorData::new(owners,[groups]),&result.total.device());
    let events=(groups>0).then(||joint_events(host,&result.total.device()));
    let gold=events.as_ref().map(|events|refinement.rounds[0].circuit.prepare_events(events,&refinement.rounds[0].supplied));
    assert!(first_round+refinement.rounds.len()<=JOINT_METRIC_ROUNDS);
    for (index,round) in refinement.rounds.iter().enumerate() {
        // The state circuit's own likelihood of gold at each executed call, under the provisional
        // evidence that call read (built after Hungarian matching for span windows).
        if let (Some(events),Some(potentials),Some(evidence))=(&events,&refinement.state_potentials,&round.state_evidence) {
            let active=round.active.clone().flatten::<1>(0,1).select(0,owners.clone());
            let nll=dre_relations::StateCircuit::gold_event_nll(potentials,Some(evidence),events,&round.supplied);
            result.state_nll=result.state_nll.clone()
                +(nll*events.group_weight.clone()*active).sum()/(round_divisor*logical_documents.max(1)) as f64;
        }
        let contribution=if let Some(gold)=&gold {
            let active=round.active.clone().flatten::<1>(0,1).select(0,owners.clone());
            let nll=gold.weighted_sum(round.joint_event_nll(gold)*active);
            assert_eq!(gold.groups(),groups);
            nll/(round_divisor*logical_documents.max(1)) as f64
        }else{Tensor::zeros([1],&result.total.device())};
        result.joint_nll=result.joint_nll.clone()+contribution.clone();
        let candidates=round.candidates.clone().float().sum().inner();
        let committed=round.committed.clone().float().sum().inner();
        let deferred=candidates.clone()-committed.clone();
        let forced=round.forced.clone().float().sum().inner();
        let cap_queries=round.forced.clone().int().sum_dim(2).greater_elem(0).float().sum().inner();
        let record=&round.actions;
        let continuing=record.eligible.iter().zip(&record.selected).zip(&record.forced)
            .filter(|((eligible,selected),forced)|**eligible&&!**selected&&!**forced).count();
        let finished=record.eligible.iter().zip(&record.selected).filter(|(eligible,selected)|**eligible&&**selected).count();
        let forced_actions=record.forced.iter().filter(|&&forced|forced).count();
        let action_metrics=Tensor::<1>::from_floats([continuing as f32,finished as f32,forced_actions as f32,record.executed_rows as f32],
            &result.total.device()).inner();
        let metrics=Tensor::cat(vec![contribution.inner(),candidates,
            committed,deferred,forced,cap_queries,action_metrics],0).reshape([1,JOINT_METRIC_WIDTH]);
        let global=first_round+index;
        let previous=result.joint_round_metrics.clone().slice([global..global+1,0..JOINT_METRIC_WIDTH]).inner();
        let metrics=previous+metrics;
        let metrics=if result.total.device().is_autodiff(){metrics.autodiff()}else{metrics};
        result.joint_round_metrics=result.joint_round_metrics.clone()
            .slice_assign([global..global+1,0..JOINT_METRIC_WIDTH],metrics);
    }
    result.joint_known_queries+=groups;
}


/// Opt-in localization (`DRE_DEBUG_NONFINITE_REFINEMENT=1`) of the first NaN in a rollout,
/// in call order. Masked logits legitimately hold -inf, so only NaN is reported, with up to eight
/// `(row, slot)` positions. Each tensor is read back once, so this is for diagnosis runs only.
fn first_nan_in_refinement(refinement:&dre_relations::training::query_chain::QueryRefinement)->Option<String> {
    for (call,round) in refinement.rounds.iter().enumerate() {
        let output=&round.output;
        let mut named:Vec<(String,&Tensor<3>)>=vec![("hidden".into(),&output.hidden),("relation_logits".into(),&output.annotations.relation),
            ("evidence_start_logits".into(),&output.annotations.evidence_start),("evidence_end_logits".into(),&output.annotations.evidence_end)];
        for field in 0..4 {
            named.push((format!("pointer_token_logits[{field}]"),&output.pointers.token[field]));
            named.push((format!("pointer_byte_logits[{field}]"),&output.pointers.byte[field]));
        }
        named.extend([("next_relation_state".into(),&round.annotations.relation),
            ("next_annotation_visibility".into(),&round.annotations.visibility),
            ("next_pointer_visibility".into(),&round.pointers.visibility)]);
        for (name,tensor) in named {
            let [_,m,width]=tensor.dims();
            let values=tensor.clone().inner().to_data().try_to_vec::<f32>().expect("float rollout tensor");
            let positions:Vec<_>=values.iter().enumerate().filter(|(_,value)|value.is_nan())
                .map(|(index,_)|(index/width/m,(index/width)%m)).collect();
            if !positions.is_empty() {
                let mut slots=positions.clone();slots.dedup();slots.truncate(8);
                return Some(format!("call {}, {name}: {} NaN values, first (row, slot) {slots:?}",call+1,positions.len()));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn phase2_objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,consumed_tokens:u64,occurrence_offset:usize,pad:u32,
    logical_documents:usize,device:&Device)->Result<JointObjective,String> {
    for &index in physical.placement.iter().flatten() {crate::schema_domain::example_domain(config,&examples[index])?;}
    if config.is_a5() {
        return mentions_first::objective(model,config,examples,physical,step,rng_seed,consumed_tokens,occurrence_offset,pad,logical_documents,device);
    }
    if let Some(empty)=empty_partial_batch(examples,physical,device) {return Ok(empty);}
    let placement=&physical.placement;
    let real_documents=placement.iter().map(Vec::len).sum::<usize>();
    let batch_context=profile::Context {step:Some(step),rows:Some(placement.len()),
        documents:Some(real_documents),document_capacity:Some(real_documents.next_power_of_two()),
        tokens:Some(physical.tokens),queries:Some(physical.slots_per_row),
        mode:Some("physical_batch"),..Default::default()};
    let input_profile=profile::begin("encoder_input_prepare",batch_context);
    let (ids,layout,tokens)=physical_input_data(examples,physical,pad,true,device);
    let input_ids=Tensor::<2,Int>::from_data(TensorData::new(ids,[placement.len(),physical.tokens]),device);
    profile::finish_host(input_profile);
    let encoder_profile=profile::begin("encoder_forward",batch_context);
    let encoded=model.encode(&input_ids,&layout);
    profile::finish(encoder_profile,|buffers| {
        buffers.push(encoded.h_early.clone());buffers.push(encoded.h_final.clone());
        buffers.push(encoded.relays_final.clone());
    });
    // On CUDA, document/query planning must not leave the encoder queued.
    dre_core::publish_pending_cuda_work(device).map_err(|error|format!("publishing encoder work: {error:?}"))?;
    let mut result=JointObjective::zero(device,tokens);
    let plan_profile=profile::begin("document_layout_and_plan",batch_context);
    let mut documents=Vec::new();
    let mut source_counts=Vec::new();let mut given_entities=Vec::new();let mut given_pairs=Vec::new();
    let mut given_gold=Vec::new();
    for (row,indices) in placement.iter().enumerate() {
        let mut first_token=0;let mut source_query=0;let mut given_query=0;
        let mut counts=Vec::new();let mut entities=Vec::new();let mut pairs=Vec::new();
        for (document,&index) in indices.iter().enumerate() {
            let example=&examples[index];
            let provided=provided_episode(example,step,rng_seed);
            result.provided_documents+=usize::from(provided);result.proposed_documents+=usize::from(!provided);
            let active=provided || example.record.source=="redocred" || !example.record.relations.is_empty() || !example.record.entities.is_empty();
            let queries=if !active {0} else if provided {example.candidate_pairs.len()}
                else {config.denoiser.source_queries.count(example.tokenized.len())};
            let first_query=if provided {given_query} else {source_query};
            if provided {
                given_query+=queries;
                entities.push(DocumentEntities {entities:example.entities.iter().cloned().map(Entity::provided).collect()});
                pairs.push(example.candidate_pairs.clone());
                given_gold.extend(example.gold.iter().map(|gold|GoldRelation {row,document,..gold.clone()}));
            } else {
                source_query+=queries;entities.push(DocumentEntities::default());pairs.push(Vec::new());
            }
            counts.push(if provided {0} else {queries});
            documents.push(PackedDocument {example:index,row,document,first_token,
                queries:first_query..first_query+queries,provided});
            result.refinement_return_documents.push((row,document,example.record.source.clone(),example.record.id.clone(),provided));
            first_token+=example.tokenized.len();
            result.slots+=queries;
        }
        source_counts.push(counts);given_entities.push(entities);given_pairs.push(pairs);
    }
    let source_plan=SlotPlan::queries(&layout.host,&source_counts).map_err(|error|error.to_string())?;
    let source_axis=dre_relations::query_axis_bucket(source_plan.slots_per_row());
    let source_plan=source_plan.with_slot_padding(source_axis);
    let provided_plan=SlotPlan::new(&layout.host,&given_entities,&Candidates::Supplied(given_pairs))
        .map_err(|error|error.to_string())?;
    let provided_axis=dre_relations::query_axis_bucket(provided_plan.slots_per_row());
    let provided_plan=provided_plan.with_slot_padding(provided_axis);
    profile::finish_host(plan_profile);
    let offsets=documents.iter().map(|document|examples[document.example].tokenized.tokens().iter()
        .map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let source_documents=documents.iter().zip(&offsets).map(|(document,offsets)|SourcePointerDocument {
        row:document.row,document:document.document,first_token:document.first_token,
        text:&examples[document.example].record.text,token_offsets:offsets,
    }).collect::<Vec<_>>();
    let byte_classes=dre_relations::source_byte_bucket(offsets.iter().flatten().map(|&(start,end)|end-start+1).max().unwrap_or(1));
    let features_profile=profile::begin("pair_features_and_source_banks",batch_context);
    let cache=model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
    profile::finish(features_profile,|buffers| {
        buffers.push(cache.early_bank.key.clone());buffers.push(cache.early_bank.value.clone());
        buffers.push(cache.final_bank.key.clone());buffers.push(cache.final_bank.value.clone());
        buffers.push(cache.evidence_values.clone());buffers.push(cache.evidence_start_keys.clone());
        buffers.push(cache.evidence_end_keys.clone());
    });
    let mut shared_context:Option<SourcePointerContext>=None;
    let mut action_records=Vec::new();let mut trajectory_returns=BTreeMap::new();
    for provided in [false,true] {
        let plan=if provided {&provided_plan} else {&source_plan};
        if plan.slot_count()==0 {continue;}
        let mode_context=profile::Context {queries:Some(plan.slots_per_row()),byte_classes:Some(byte_classes),
            mode:Some(if provided {"provided_entities"} else {"proposed_entities"}),..batch_context};
        let context_profile=profile::begin("source_pointer_context",mode_context);
        let context=if let Some(context)=&shared_context {context.for_plan(plan)?} else {
            let context=SourcePointerContext::new_padded(plan,encoded.h_final.clone(),&source_documents,
                model.denoiser.pointer_head.none.val(),byte_classes)?;
            shared_context=Some(context.clone());context
        };
        profile::finish(context_profile,|buffers| {
            buffers.push(context.values.clone());buffers.push(context.prior.clone());
            buffers.push(context.offset_features.clone());
        });
        let slots=plan.tensors(device);
        let features_profile=profile::begin("pair_features_and_source_banks",mode_context);
        let pairs=if provided {model.pair_features(&encoded,&slots)} else {model.denoiser.source_pairs(plan)};
        profile::finish(features_profile,|buffers| {
            buffers.push(pairs.entities.clone());buffers.push(pairs.pairs.clone());
        });
        let gold_profile=profile::begin("gold_and_observed_prepare",mode_context);
        let mut observed=vec![[None;4];placement.len()*plan.slots_per_row()];
        let mut joint_spans=JointSpans::new();
        if provided {
            for document in documents.iter().filter(|document|document.provided) {
                let entities=entity_spans(&examples[document.example],&context,document.row,document.document);
                for query in document.queries.clone() {
                    let slot=&plan.rows()[document.row][query];
                    let (fields,unavailable)=provided_observation(&entities,slot.subject,slot.object);
                    for (role,entity) in [slot.subject,slot.object].into_iter().enumerate() {
                        joint_spans.insert((document.row,query,role),entities[entity].clone());
                    }
                    observed[document.row*plan.slots_per_row()+query]=fields;
                    result.unavailable+=usize::from(unavailable);
                    result.unavailable_provided_bank_gold+=usize::from(unavailable);
                }
            }
        }
        profile::finish_host(gold_profile);
        let uniforms=refinement_rng::proposal_uniforms(examples,&documents,plan,Some(provided),rng_seed,step,occurrence_offset,
            0,config.denoiser.refinement_steps,Some((&context,&observed)),device);
        let action_uniforms=refinement_rng::action_uniforms(examples,&documents,plan,Some(provided),rng_seed,step,occurrence_offset,
            0,config.denoiser.refinement_steps,Some((&context,&observed)),device);
        if std::env::var_os("DRE_DEBUG_NONFINITE_REFINEMENT").is_some() {
            // Opt-in: name the first non-finite rollout input (see `first_nan_in_refinement`).
            let count=|values:Vec<f32>|values.iter().filter(|value|!value.is_finite()).count();
            let read=|tensor:Tensor<3>|tensor.inner().to_data().try_to_vec::<f32>().expect("float input");
            let inputs=[("h_early",count(read(encoded.h_early.clone()))),("h_final",count(read(encoded.h_final.clone()))),
                ("pair_features",count(read(pairs.pairs.clone()))),
                ("entity_features",count(pairs.entities.clone().inner().to_data().try_to_vec::<f32>().expect("float input"))),
                ("evidence_values",count(read(cache.evidence_values.clone()))),("pointer_values",count(read(context.values.clone())))];
            let nonfinite:Vec<_>=inputs.iter().filter(|(_,count)|*count>0).collect();
            if !nonfinite.is_empty() {
                return Err(format!("refinement input non-finite at step {step}, {} queries: {nonfinite:?}",if provided {"provided"}else{"proposed"}));
            }
        }
        if model.denoiser.state_circuit.is_some() {
            return Err("the state circuit is wired for A5 training only (PLAN §0.7 step 5)".into());
        }
        let chain_profile=profile::begin("refinement_chain_forward",mode_context);
        let schemas=documents.iter().filter(|document|document.provided==provided)
            .map(|document|(document.row,document.document,examples[document.example].output_schema.as_str())).collect::<Vec<_>>();
        let domains=crate::schema_domain::relation_domains(config,plan,&schemas,device)?;
        let refinement=model.denoiser.joint_query_forward(QueryForwardInputs {plan,slots:&slots,pairs:&pairs,
            cache:&cache,context:&context,relation_domains:&domains,observed:&observed,proposal_uniforms:&uniforms,action_uniforms:&action_uniforms,state_schedule:None},&config.schedule(),&config.train.denoiser,
            config.no_relation_label())?;
        profile::finish(chain_profile,|buffers| {
            for round in &refinement.rounds {
                let output=&round.output;
                buffers.push(output.annotations.relation.clone());buffers.push(output.annotations.evidence_start.clone());
                buffers.push(output.annotations.evidence_end.clone());
                for field in 0..4 {
                    buffers.push(output.pointers.token[field].clone());buffers.push(output.pointers.byte[field].clone());
                    buffers.push(output.pointers.byte_queries[field].clone());
                }
            }
        });
        if std::env::var_os("DRE_DEBUG_NONFINITE_REFINEMENT").is_some()
            && let Some(found)=first_nan_in_refinement(&refinement) {
            return Err(format!("refinement NaN at step {step}, {} queries: {found}",if provided {"provided"}else{"proposed"}));
        }
        let mut supervision=vec![QuerySupervision::default();placement.len()*plan.slots_per_row()];
        let mut boundary_gold=learned_heads::BoundaryGoldSpans::new();
        let mut omitted_gold=learned_heads::OmittedGold::new();
        let mut packed_indices=Vec::new();let mut loss_documents=Vec::new();
        for (packed,document) in documents.iter().enumerate().filter(|(_,document)|document.provided==provided&&!document.queries.is_empty()) {
            let example=&examples[document.example];let queries=document.queries.len();
            debug_assert!(document.row<plan.batch()&&document.queries.start<=document.queries.end
                &&document.queries.end<=plan.slots_per_row(),"loss document queries are outside the physical query bank");
            debug_assert!(document.queries.clone().all(|query|plan.slot(document.row,query)
                .is_some_and(|slot|slot.document==document.document)),"loss query range crosses a packed document");
            let doc_context=profile::Context {document:Some(document.example),source_tokens:Some(example.tokenized.len()),
                queries:Some(queries),..mode_context};
            let supervision_profile=profile::begin("assignment_and_supervision",doc_context);
            let mut alternatives=vec![std::array::from_fn(|_|Vec::<PointerEndpoint>::new());queries];
            let mut pointer_weights=vec![[0.0;4];queries];
            if !provided {
                let entities=entity_spans(example,&context,document.row,document.document);
                let (gold_identities,gold)=released_gold(example,&entities,config,document.first_token);
                let matching=document_matching(model,config,&context,&refinement.rounds[0].output,document,&gold,doc_context)?;
                result.matched+=matching.matches.len();result.overflow+=matching.overflow_gold;result.unavailable+=matching.unavailable_gold;
                result.unavailable_span_gold+=matching.unavailable_gold;
                if matching.overflow_gold>0 {
                    omitted_gold.insert((document.row,document.document),learned_heads::omitted_identities(&gold_identities,&gold,&matching));
                }
                let start=document.row*plan.slots_per_row()+document.queries.start;
                let document_supervision=&mut supervision[start..start+queries];
                if example.record.source=="redocred" && matching.unavailable_gold==0 {
                    for target in document_supervision.iter_mut() {
                        target.labels=vec![config.no_relation_label()];target.relation_weight=config.train.denoiser.no_relation_weight;
                    }
                }
                for matched in matching.matches {
                    debug_assert!(matched.gold<gold.len()&&matched.query<queries,
                        "Hungarian result must use document-local query and gold indices");
                    let target=&gold[matched.gold];let query=matched.query;
                    debug_assert!(target.label<config.ontology.labels.len(),"matched relation label is outside the ontology");
                    debug_assert!(target.subject.contains(&matched.subject)&&target.object.contains(&matched.object),
                        "matched endpoints must come from the annotated mention alternatives");
                    debug_assert!([matched.subject.start,matched.subject.end,matched.object.start,matched.object.end].iter().all(|endpoint|
                        endpoint.token<context.none&&endpoint.byte_offset<context.byte_classes
                            &&context.token_offsets[document.row][endpoint.token].as_ref()
                                .is_some_and(|token|token.document==document.document)),
                        "matched endpoints are outside their packed source document");
                    let weight=if target.label==config.no_relation_label() {config.train.denoiser.no_relation_weight} else {1.0};
                    document_supervision[query]=QuerySupervision {labels:vec![target.label],evidence:target.evidence.clone(),relation_weight:weight};
                    alternatives[query]=[vec![matched.subject.start],vec![matched.subject.end],vec![matched.object.start],vec![matched.object.end]];
                    pointer_weights[query]=[weight;4];
                    joint_spans.insert((document.row,document.queries.start+query,0),target.subject.clone());
                    joint_spans.insert((document.row,document.queries.start+query,1),target.object.clone());
                    boundary_gold.insert((document.row,document.queries.start+query,0),
                        learned_heads::raw_gold_spans(&context,document.row,&target.subject));
                    boundary_gold.insert((document.row,document.queries.start+query,1),
                        learned_heads::raw_gold_spans(&context,document.row,&target.object));
                }
                result.supervised+=document_supervision.iter().filter(|target|target.relation_weight>0.0).count();
            }
            let (mentions,unavailable_mentions)=if config.train.mention_boundary_loss_weight>0.0 {
                mention_documents(example,&context,document.row,document.document,queries)
            } else {(Vec::new(),0)};
            result.unavailable_mentions+=unavailable_mentions;
            result.supervised+=mentions.iter().map(|document|document.mentions.len()).sum::<usize>();
            packed_indices.push(packed);
            loss_documents.push(QueryLossDocument {row:document.row,queries:document.queries.clone(),
                pointer_alternatives:alternatives,pointer_weights,
                mentions:mentions.into_iter().flat_map(|document|document.mentions).collect()});
            profile::finish_host(supervision_profile);
        }
        let targets_profile=profile::begin("pointer_and_mention_targets",mode_context);
        let targets=if provided {
            RelationTargets::new(plan,&given_gold,config.ontology.labels.len(),config.no_relation_label(),
                config.train.denoiser.no_relation_weight).map_err(|error|error.to_string())?
        } else {RelationTargets::from_queries(plan,&supervision,config.ontology.labels.len(),config.no_relation_label())};
        if provided {
            result.supervised+=packed_indices.iter().map(|&packed| {
                let document=&documents[packed];
                document.queries.clone().filter(|&query| {
                    let flat=document.row*plan.slots_per_row()+query;
                    targets.relation_weight(flat)>0.0||targets.evidence_weight(flat)>0.0
                }).count()
            }).sum::<usize>();
        }
        let mut rngs=packed_indices.iter().map(|&packed|StdRng::seed_from_u64(
            seed(rng_seed,step,documents[packed].example))).collect::<Vec<_>>();
        profile::finish_host(targets_profile);
        let mut gold=JointGoldHost::default();
        for &packed in &packed_indices {joint_gold(&context,&targets,&joint_spans,&documents[packed],&observed,&mut gold);}
        add_joint_rounds(&mut result,&refinement,gold,logical_documents,config.denoiser.refinement_steps,0);
        let heads=learned_heads::objective(learned_heads::LearnedHeadInputs {model,config,plan,pairs:&pairs,context:&context,
            refinement:&refinement,examples,documents:&documents,source_documents:&source_documents,boundary_gold:&boundary_gold,omitted_gold:&omitted_gold,
            provided,profile_context:mode_context})?;
        let head_weight=packed_indices.len() as f64/logical_documents.max(1) as f64;
        result.boundary_pair=result.boundary_pair+heads.boundary*head_weight;
        result.fact_output=result.fact_output+heads.fact*head_weight;
        result.fact_output_soft_f1=result.fact_output_soft_f1+heads.fact_soft_f1*head_weight;
        result.duplicate_fact=result.duplicate_fact+heads.duplicate*head_weight;
        result.same_entity=result.same_entity+heads.entity*head_weight;
        for index in 0..4 {result.head_known[index]+=heads.known[index];result.head_positive[index]+=heads.positive[index];}
        result.supervised+=heads.known.iter().sum::<usize>();
        let action_documents=documents.iter().filter(|document|document.provided==provided).collect::<Vec<_>>();
        trajectory_returns.extend(source_trajectory_returns(config,examples,&action_documents,plan,&context,&observed,&refinement.commit));
        action_records.extend(refinement.rounds.iter().map(|round|round.actions.clone()));
        let loss_profile=profile::begin("joint_query_losses",mode_context);
        let objective=model.denoiser.joint_query_batch_loss(refinement,&context,&targets,&loss_documents,
            &config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
        profile::finish(loss_profile,|buffers| {
            buffers.push(objective.evidence.clone());
            buffers.push(objective.pointer.clone());buffers.push(objective.mention.clone());
        });
        let weight=1.0/logical_documents.max(1) as f64;
        result.evidence=result.evidence+objective.evidence*(weight*config.train.denoiser.evidence_loss_weight);
        result.pointer=result.pointer+objective.pointer*(weight*config.train.pointer_loss_weight);
        result.mention=result.mention+objective.mention*(weight*config.train.mention_boundary_loss_weight);
        if let Some(cache)=heads.rank_cache {
            let energy_profile=profile::begin("energy_ranking",profile::Context {
                documents:Some(packed_indices.len()),pairs:Some(plan.slot_count()),..mode_context});
            let energy=crate::guidance::energy_training_losses(&model.energy,config,cache.local_energy,plan,&domains,&targets,cache.proposal,&mut rngs)?;
            result.energy=result.energy+energy.sum()*(weight*config.train.energy_rank_weight);
            profile::finish(energy_profile,|buffers|buffers.push(result.energy.clone()));
        }
    }
    add_action_loss(&mut result,&action_records,&trajectory_returns,config,logical_documents);
    result.total=result.joint_nll.clone()+result.evidence.clone()+result.pointer.clone()+result.mention.clone()+result.energy.clone()
        +result.boundary_pair.clone()+result.fact_output.clone()+result.duplicate_fact.clone()+result.same_entity.clone()
        +result.refinement_action.clone()+result.refinement_baseline.clone();
    Ok(result)
}

fn add_action_loss(result:&mut JointObjective,records:&[dre_relations::refinement_action::ActionRecord],
    returns:&BTreeMap<(usize,usize),f64>,config:&RelationExtractorConfig,logical_documents:usize) {
    let loss=dre_relations::refinement_action::loss_with_returns(records,returns,&BTreeMap::new(),config.denoiser.refinement_steps,
        config.train.refinement_compute_weight,config.train.refinement_baseline_loss_weight,&result.total.device());
    let weight=config.train.refinement_action_loss_weight/logical_documents.max(1) as f64;
    result.refinement_action=result.refinement_action.clone()+loss.policy*weight;
    result.refinement_baseline=result.refinement_baseline.clone()+loss.baseline*weight;
    result.refinement_compute+=loss.compute;
    result.refinement_returns.extend(loss.return_components);
}


/// Detached source-known candidate-quality surrogate on the induced trajectory, before output heads.
/// Known assertions share one semantic triple set; exhaustive unmatched spans add separate penalties.
/// Every released positive remains in the denominator, including gold absent from the selected bank.
/// Partial-source unrated pairs and ambiguous predicted aliases are unknown, never negatives.
fn source_trajectory_returns(config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[&PackedDocument],
    plan:&SlotPlan,context:&SourcePointerContext,observed:&[[Option<PointerEndpoint>;4]],
    commit:&dre_relations::commitment::CommitState)->BTreeMap<(usize,usize),f64> {
    let q=plan.slots_per_row();
    let known=commit.known.clone().to_data().try_to_vec_as::<bool>().expect("terminal commitments");
    let values=commit.values.clone().to_data().try_to_vec_as::<i32>().expect("terminal values");
    let bytes=commit.bytes.clone().to_data().try_to_vec_as::<i32>().expect("terminal bytes");
    let mut returns=BTreeMap::new();
    for document in documents {
        let example=&examples[document.example];
        let gold=example.record.relations.iter().filter_map(|relation| {
            let label=config.ontology.labels.iter().position(|label|label==&relation.label)?;
            (label!=config.no_relation_label()).then_some(head_targets::GoldTriple {subject:relation.subject,object:relation.object,label})
        }).collect::<BTreeSet<_>>();
        let mut predicted=BTreeSet::new();let mut unmatched_exhaustive=BTreeSet::new();
        let mut rated=example.record.source=="redocred"||!example.record.relations.is_empty();
        for query in document.queries.clone() {
            let flat=document.row*q+query;if !known[flat*5] {continue;}
            let label=values[flat*5] as usize;if label==config.no_relation_label() {continue;}
            let span=|role:usize| {
                let endpoint=|field:usize|observed[flat][field].or_else(||known[flat*5+field+1].then_some(PointerEndpoint {
                    token:values[flat*5+field+1] as usize,byte_offset:bytes[flat*4+field] as usize}));
                context.coherent_span(document.row,query,endpoint(2*role)?,endpoint(2*role+1)?)
            };
            let (subject,object)=if document.provided {(None,None)}else{(span(0),span(1))};
            let identities=if document.provided {
                let slot=&plan.rows()[document.row][query];
                (head_targets::EntityIdentity::Known(slot.subject),head_targets::EntityIdentity::Known(slot.object))
            }else{
                (head_targets::entity_identity(&example.record,subject.into_iter()),
                    head_targets::entity_identity(&example.record,object.into_iter()))
            };
            let target=head_targets::fact_target_for_identities(&example.record,config,&example.output_schema,label,
                identities.0,identities.1,None);
            if target.value.is_some() {
                rated=true;
                if let (Some(subject),Some(object))=(identities.0.known(),identities.1.known()) {
                    predicted.insert(head_targets::GoldTriple {subject,object,label});
                }else{
                    // Only exhaustive, non-ambiguous missing identities reach this branch. This
                    // additional source-span penalty is deliberately not a native triple-set FP.
                    unmatched_exhaustive.insert((subject,object,label));
                }
            }
        }
        if rated {
            let true_positive=predicted.intersection(&gold).count();
            let denominator=gold.len()+predicted.len()+unmatched_exhaustive.len();
            let value=if denominator==0 {1.0}else{2.0*true_positive as f64/denominator as f64};
            returns.insert((document.row,document.document),value);
        }
    }
    returns
}

#[cfg(test)]
mod exp004_tests {
    use super::*;
    use crate::train::production_data::prepare_example;

    fn joint_gold_case(device:&Device) {
        let layout=DocumentLayout::packed(vec![vec![8]],8);
        let plan=SlotPlan::queries(&layout,&[vec![7]]).unwrap().with_slot_padding(8);
        let offsets=(0..8).map(|token|(token,token+1)).collect::<Vec<_>>();
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,8,4],device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:"abcdefgh",token_offsets:&offsets}],
            Tensor::zeros([4],device),32).unwrap();
        let document=PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..7,provided:false};
        let mut supervision=vec![QuerySupervision::default();8];
        for (query,target) in supervision.iter_mut().enumerate().take(6) {
            if query!=2 {*target=QuerySupervision {labels:if query==0 {vec![1,2]}else{vec![1]},
                evidence:Vec::new(),relation_weight:if query==1 {0.25}else{1.0}};}
        }
        let targets=RelationTargets::from_queries(&plan,&supervision,3,0);
        let endpoint=|token|PointerEndpoint {token,byte_offset:0};
        let span=|start,end|SpanTarget {start:endpoint(start),end:endpoint(end)};
        let mut spans=JointSpans::new();
        for query in [0,1,2,5] {
            spans.insert((0,query,0),vec![span(1,2),span(4,5)]);
            if query!=1 {spans.insert((0,query,1),vec![span(2,3),span(6,7)]);}
        }
        spans.get_mut(&(0,0,0)).unwrap().push(SpanTarget {start:PointerEndpoint {token:1,byte_offset:1},end:endpoint(2)});
        let mut supplied=vec![[None;4];8];
        supplied[3]=[Some(endpoint(0)),Some(endpoint(1)),Some(endpoint(2)),Some(endpoint(3))];
        supplied[4]=[Some(endpoint(0)),Some(endpoint(1)),None,None];
        supplied[5]=[Some(endpoint(6)),Some(endpoint(7)),None,None];
        let mut host=JointGoldHost::default();
        joint_gold(&context,&targets,&spans,&document,&supplied,&mut host);
        assert_eq!(host.weight.len(),6,"unknown relation and one-role events remain eligible; fully unknown q6 is absent");
        for (actual,raw) in host.weight.iter().zip([1.0,0.25,1.0,1.0,1.0,1.0]) {
            assert!((actual-raw/5.25f32).abs()<1e-7,"class weights normalize once per document");
        }
        assert_eq!(host.known.chunks_exact(5).collect::<Vec<_>>(),vec![
            &[true,true,true,true,true][..],&[true,true,true,false,false][..],&[false,true,true,true,true][..],
            &[true,false,false,false,false][..],&[true,false,false,false,false][..],&[true,false,false,true,true][..]]);
        assert_eq!((0..6).map(|owner|host.owners.iter().filter(|&&value|value==owner).count()).collect::<Vec<_>>(),vec![8,2,4,1,1,2]);
        let tuples=host.owners.iter().zip(host.values.chunks_exact(5)).filter(|(owner,_)|**owner==0)
            .map(|(_,values)|<[i64;5]>::try_from(values).unwrap()).collect::<BTreeSet<_>>();
        let mut expected=BTreeSet::new();
        for relation in [1,2] {for (ss,se) in [(1,2),(4,5)] {for (os,oe) in [(2,3),(6,7)] {
            expected.insert([relation,ss,se,os,oe]);
        }}}
        assert_eq!(tuples,expected,"mention endpoints stay coherent and byte aliases do not multiply event mass");
        assert_eq!(joint_events(host,device).groups,6);
    }

    #[test]
    fn joint_targets_preserve_partial_events_coherent_spans_and_document_class_weights_cpu() {
        joint_gold_case(&Device::ndarray());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_targets_preserve_partial_events_coherent_spans_and_document_class_weights_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        joint_gold_case(&dre_core::gpu_device());
    }

    fn record()->crate::data::Record {
        serde_json::from_value(json!({"id":"exp004-query-data","text":"Alice founded Acme. Bob.",
            "entities":[{"id":0,"mentions":[{"start":1,"end":4,"text":"lic"}],"entity_type":"PER","source_id":null},
                {"id":1,"mentions":[{"start":14,"end":18,"text":"Acme"}],"entity_type":"ORG","source_id":null},
                {"id":2,"mentions":[{"start":20,"end":23,"text":"Bob"}],"entity_type":"PER","source_id":null}],
            "relations":[{"subject":0,"object":1,"label":"redocred:r","evidence":[],"evidence_granularity":null,"metadata":null}],
            "language":"en","source":"redocred","split":"train","licence":"fixture","annotation_quality":"human",
            "text_origin":"released_raw_text","source_id":null,"source_title":null,"converter_version":"exp004-test"})).unwrap()
    }

    pub(super) fn example()->(ProductionExample,RelationExtractorConfig) {
        let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:r".into()],"NO_RELATION".into()));
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
        (prepare_example(record(),&tokenizer,&labels,4096).unwrap().unwrap(),config)
    }


    #[test]
    fn exp004_provided_observation_preparer_preserves_each_available_role_and_counts_queries_cpu() {
        let (example,config)=example();let original=serde_json::to_value(&example.record).unwrap();
        let device=Device::ndarray();let layout=DocumentLayout::one_document_per_row(&[3],3);
        // The two incomplete source pieces overlap their supplied mentions but cannot represent
        // either exact raw endpoint. The first entity's raw alias remains fully representable.
        let offsets=[(0,5),(15,17),(21,22)];
        let entities=vec![DocumentEntities {entities:(0..3).map(|token|
            Entity::provided(vec![dre_relations::TokenSpan::new(token,token+1)])).collect()}];
        let plan=SlotPlan::new(&layout,&[entities],
            &Candidates::Supplied(vec![vec![vec![(0,1),(1,0),(1,2)]]])).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,4],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],
            Tensor::zeros([4],&device)).unwrap();
        let spans=entity_spans(&example,&context,0,0);
        assert!(!spans[0].is_empty());assert!(spans[1].is_empty()&&spans[2].is_empty());
        let mut observations=Vec::new();let mut unavailable=0;
        for slot in &plan.rows()[0] {
            let (fields,missing)=provided_observation(&spans,slot.subject,slot.object);
            observations.push(fields);unavailable+=usize::from(missing);
        }
        let start=Some(PointerEndpoint {token:0,byte_offset:1});let end=Some(PointerEndpoint {token:0,byte_offset:4});
        assert_eq!(observations,vec![[start,end,None,None],[None,None,start,end],[None;4]]);
        assert_eq!(unavailable,3,"one unavailable count per affected query, including when both roles are missing");
        let state=dre_relations::pointer::PointerState::initial(&context,&observations).unwrap();
        assert_eq!(host(state.observed),vec![1.0,1.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0]);
        let targets=RelationTargets::new(&plan,&example.gold,config.ontology.labels.len(),
            config.no_relation_label(),config.train.denoiser.no_relation_weight).unwrap();
        assert_eq!(targets.labels(0),&[1]);assert_eq!(targets.labels(1),&[config.no_relation_label()]);
        for query in 0..3 {assert!(targets.relation_weight(query)>0.0);}
        assert_eq!(serde_json::to_value(&example.record).unwrap(),original);
    }

    #[test]
    fn exp004_fixed_batch_and_document_axes_keep_real_inputs_queries_and_none_masks_cpu() {
        let (example,config)=example();let examples=vec![example.clone();3];let device=Device::ndarray();
        let step=(0..2).find(|&step|!provided_episode(&example,step,17)).unwrap();
        let limits=MicrobatchLimits {row_tokens:example.tokenized.len(),row_slots:128,max_padded_tokens:1024,
            max_padded_slots:1024,length_bucket:32,max_document_tokens:4096};
        let plans=phase2_plans(&examples,&config,&limits,step,17).unwrap();
        assert_eq!(plans.len(),1);let physical=&plans[0];
        assert_eq!(physical.placement.len(),4);assert!(physical.placement[3].is_empty());
        let (ids,layout,used)=physical_input_data(&examples,physical,3,true,&device);
        assert_eq!(used,3*example.tokenized.len());assert_eq!(ids.len(),4*256);
        assert_eq!((layout.host.document_count(),layout.host.document_capacity()),(3,4));
        assert_eq!(layout.host.documents_per_row(),&[vec![example.tokenized.len()],vec![example.tokenized.len()],
            vec![example.tokenized.len()],Vec::new()]);
        for (row,indices) in physical.placement.iter().enumerate().take(3) {
            let expected=examples[indices[0]].tokenized.ids().iter().map(|&id|id as i32).collect::<Vec<_>>();
            assert_eq!(&ids[row*256..row*256+expected.len()],expected.as_slice());
            assert!(ids[row*256+expected.len()..(row+1)*256].iter().all(|&id|id==3));
        }
        assert!(ids[3*256..].iter().all(|&id|id==3));
        assert!(host(layout.valid.clone())[3*256..].iter().all(|&valid|valid==0.0));
        let (_,unpadded_documents,_)=physical_input_data(&examples,physical,3,false,&device);
        assert_eq!(unpadded_documents.host.document_capacity(),3,"phase-1 input construction must not pad document capacity");
        let counts=physical.placement.iter().map(|row|row.iter().map(|_|64).collect()).collect::<Vec<Vec<_>>>();
        let plan=SlotPlan::queries(&layout.host,&counts).unwrap().with_slot_padding(64);
        assert_eq!(plan.slot_count(),192);assert!(plan.rows()[3].is_empty());assert_eq!(plan.documents_in_row(3),0);
        let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        let documents=(0..3).map(|row|SourcePointerDocument {row,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets})
            .collect::<Vec<_>>();
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([4,256,4],&device),
            &documents,Tensor::zeros([4],&device),32).unwrap();
        assert_eq!(context.none,256);assert!(context.slot_documents[3].iter().all(Option::is_none));
        let prior=host(context.prior.clone());
        for probabilities in prior[3*64*257..].chunks_exact(257) {
            assert!(probabilities[..256].iter().all(|&value|value==0.0));assert_eq!(probabilities[256],1.0);
        }
        for row in 0..3 {assert!(!context.span_endpoints(row,0,1,4).is_empty());}
    }

    #[test]
    fn exp004_packed_second_document_keeps_raw_bytes_evidence_and_unknown_slots() {
        let (mut example,config)=example();
        let first=example.tokenized.len();
        example.gold.iter_mut().filter(|gold|gold.label!=config.no_relation_label())
            .for_each(|gold|gold.evidence=Some(dre_relations::TokenSpan::new(1,3)));
        let device=Device::ndarray();
        let layout=DocumentLayout::packed(vec![vec![first,first]],256);
        let plan=SlotPlan::queries(&layout,&[vec![64,64]]).unwrap().with_slot_padding(128);
        let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        let documents=[
            SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets},
            SourcePointerDocument {row:0,document:1,first_token:first,text:&example.record.text,token_offsets:&offsets},
        ];
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,256,4],&device),
            &documents,Tensor::zeros([4],&device),32).unwrap();
        let entities=entity_spans(&example,&context,0,1);
        let (_,gold)=released_gold(&example,&entities,&config,first);
        assert_eq!(gold.len(),1);assert_eq!(gold[0].evidence,vec![(first+1,first+2)]);
        let view=context.slot_view(0,64..128);
        assert_eq!(view.none,256);assert_eq!(view.values.dims(),[1,257,4]);
        assert!(view.slot_documents[0].iter().all(|&document|document==Some(1)));
        for span in &gold[0].subject {
            assert!(span.start.token>=first&&span.end.token>=first);
            assert_eq!(view.raw_offset(0,span.start),Some(1));
            assert_eq!(view.raw_offset(0,span.end),Some(4));
        }
        assert_eq!(entity_spans(&example,&view,0,1),entities);
        let (mentions,unavailable)=mention_documents(&example,&context,0,1,64);
        assert_eq!(unavailable,0);assert_eq!(mentions[0].queries,(0,64));
        assert!(mentions[0].mentions.iter().flatten().all(|span|span.start.token>=first));
        let mut supervision=vec![QuerySupervision::default();128];
        supervision[64]=QuerySupervision {labels:vec![gold[0].label],evidence:gold[0].evidence.clone(),relation_weight:1.0};
        let targets=RelationTargets::from_queries(&plan,&supervision,config.ontology.labels.len(),config.no_relation_label());
        assert!((0..64).all(|query|targets.relation_weight(query)==0.0));
        let target_view=targets.slot_view(0,64..128);
        assert_eq!(target_view.evidence_spans(0),&[(first+1,first+2)]);
        assert_eq!(target_view.relation_weight(0),1.0);
        assert!((1..64).all(|query|target_view.relation_weight(query)==0.0));
        assert!(target_view.eligibility().unwrap().relation[1..].iter().all(|&known|!known));
        let given=SlotPlan::new(&layout,&[vec![DocumentEntities::default(),DocumentEntities {
            entities:example.entities.iter().cloned().map(Entity::provided).collect()}]],
            &Candidates::Supplied(vec![vec![Vec::new(),example.candidate_pairs.clone()]])).unwrap().with_slot_padding(64);
        let mapped=example.gold.iter().map(|gold|GoldRelation {row:0,document:1,..gold.clone()}).collect::<Vec<_>>();
        let provided_targets=RelationTargets::new(&given,&mapped,config.ontology.labels.len(),config.no_relation_label(),
            config.train.denoiser.no_relation_weight).unwrap();
        let provided_view=provided_targets.slot_view(0,0..example.candidate_pairs.len());
        let positive=example.candidate_pairs.iter().position(|&pair|pair==(0,1)).unwrap();
        assert_eq!(provided_view.evidence_spans(positive),&[(first+1,first+2)]);
        let fallback=provided_view.tensors(&device).evidence_start.into_data().try_to_vec_as::<i32>().unwrap();
        assert!(fallback.iter().all(|&token|token>=first as i32));
        assert!((example.candidate_pairs.len()..64).all(|query|provided_targets.relation_weight(query)==0.0));
    }

    #[test]
    fn exp004_raw_targets_and_unlinked_mentions_are_not_query_limited() {
        let (example,config)=example();
        assert_eq!(example.candidate_pairs.len(),6);
        assert_eq!(example.gold.len(),6);
        let device=Device::ndarray();
        let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
        let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap();
        let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,example.tokenized.len(),4],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],
            Tensor::zeros([4],&device)).unwrap();
        let entities=entity_spans(&example,&context,0,0);
        let (_,gold)=released_gold(&example,&entities,&config,0);
        assert_eq!(gold.len(),1,"synthesized exhaustive absent pairs are not matching targets");
        assert!(!gold[0].subject.is_empty());
        for span in &gold[0].subject {
            assert_eq!(context.raw_offset(0,span.start),Some(1));
            assert_eq!(context.raw_offset(0,span.end),Some(4));
        }
        let (documents,unavailable)=mention_documents(&example,&context,0,0,2);
        assert_eq!(unavailable,0);
        assert_eq!(documents[0].mentions.len(),3,"all mentions, including relation-unlinked Bob, train even with only two queries");
        let mut explicit=example;
        let mut no_relation=explicit.record.relations[0].clone();
        no_relation.subject=1;no_relation.object=2;no_relation.label="NO_RELATION".into();
        explicit.record.relations.push(no_relation);
        explicit.gold.push(GoldRelation {row:0,document:0,subject:1,object:2,label:config.no_relation_label(),evidence:None});
        let (_,gold)=released_gold(&explicit,&entities,&config,0);
        assert_eq!(gold.len(),2);
        assert_eq!(gold.iter().filter(|target|target.label==config.no_relation_label()).count(),1);
    }

    #[test]
    fn exp004_recovery_splits_preserve_source_query_counts_and_mix() {
        let (example,config)=example();
        let mut counts=[phase2_slot_count(&example,&config,0,17),phase2_slot_count(&example,&config,1,17)];
        counts.sort_unstable();
        assert_eq!(counts,[6,64]);
        let step=(0..2).find(|&step|!provided_episode(&example,step,17)).unwrap();
        let examples=vec![example.clone(),example];
        let limits=MicrobatchLimits {row_tokens:512,row_slots:128,max_padded_tokens:8192,max_padded_slots:4096,
            length_bucket:32,max_document_tokens:4096};
        let plans=phase2_plans(&examples,&config,&limits,step,17).unwrap();
        let recovery=super::super::super::production_recovery::BatchRecovery {step,max_documents:1,reason:"test physical split".into()};
        let plans=super::super::super::production_recovery::constrain_plans(plans,&examples,&limits,Some(&recovery),None,
            |index|phase2_slot_count(&examples[index],&config,step,17),plan_query_microbatches).unwrap();
        assert_eq!(plans.len(),2);
        assert!(plans.iter().all(|plan|plan.slots_per_row==64));
        assert!(plans.iter().all(|plan|plan.tokens%256==0));
        assert_eq!(plans.iter().map(|plan|plan.placement.iter().flatten().count()).sum::<usize>(),2);
    }

    #[test]
    fn exp004_regrouping_and_recovery_preserve_document_identity_mix_and_evidence_rng() {
        use rand::Rng;
        let (mut example,config)=example();let step=31;let rng_seed=17;
        let positive=example.gold.iter().position(|gold|gold.label!=config.no_relation_label()).unwrap();
        example.gold[positive].evidence=Some(dre_relations::TokenSpan::new(0,1));
        let mut alternate=example.gold[positive].clone();alternate.evidence=Some(dre_relations::TokenSpan::new(1,2));
        example.gold.push(alternate);
        let examples=(0..7).map(|index| {
            let mut item=example.clone();
            for attempt in 0.. {
                item.record.id=format!("exp004-regroup-rng-{index}-{attempt}");
                if provided_episode(&item,step,rng_seed)==(index%2==0) {break;}
            }
            item
        }).collect::<Vec<_>>();
        let identity=super::super::super::production_recovery::batch_identity(&examples);
        let limits=MicrobatchLimits {row_tokens:example.tokenized.len(),row_slots:2048,max_padded_tokens:8192,
            max_padded_slots:8192,length_bucket:32,max_document_tokens:4096};
        let plans=phase2_plans(&examples,&config,&limits,step,rng_seed).unwrap();
        assert_eq!(plans.len(),1);assert_eq!(plans[0].placement.len(),8);
        assert_eq!(plans[0].placement.iter().filter(|row|!row.is_empty()).count(),7);
        assert!(plans[0].placement[7].is_empty(),"execution padding must not create a document or RNG stream");
        let recovery=super::super::super::production_recovery::BatchRecovery {
            step,max_documents:2,reason:"test regrouped physical recovery".into()};
        let split=super::super::super::production_recovery::constrain_plans(plans.clone(),&examples,&limits,Some(&recovery),None,
            |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).unwrap();
        assert_eq!(split.len(),4);
        assert!(split.iter().all(|plan|plan.placement.iter().map(Vec::len).sum::<usize>()<=2));
        let device=Device::ndarray();
        let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
        let provided=SlotPlan::new(&layout,&[vec![DocumentEntities {
            entities:example.entities.iter().cloned().map(Entity::provided).collect()}]],
            &Candidates::Supplied(vec![vec![example.candidate_pairs.clone()]])).unwrap();
        let targets=RelationTargets::new(&provided,&example.gold,config.ontology.labels.len(),config.no_relation_label(),
            config.train.denoiser.no_relation_weight).unwrap();
        let signature=|plans:&[PlannedMicrobatch]| {
            plans.iter().flat_map(|plan|plan.placement.iter().flatten()).map(|&index| {
                let mut rng=StdRng::seed_from_u64(seed(rng_seed,step,index));
                let sampled=targets.sampled_tensors(&device,&mut rng);
                let evidence=sampled.evidence_start.into_data().try_to_vec_as::<i32>().unwrap();
                (index,(examples[index].record.id.clone(),provided_episode(&examples[index],step,rng_seed),
                    phase2_slot_count(&examples[index],&config,step,rng_seed),evidence,rng.random::<u64>()))
            }).collect::<std::collections::BTreeMap<_,_>>()
        };
        let original=signature(&plans);assert_eq!(original.len(),7);assert_eq!(original,signature(&split));
        assert_eq!(original.values().filter(|value|value.1).count(),4);
        assert_eq!(identity,super::super::super::production_recovery::batch_identity(&examples));
        let replay=super::super::super::production_recovery::constrain_plans(plans,&examples,&limits,Some(&recovery),None,
            |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).unwrap();
        assert_eq!(split,replay);
    }

    #[test]
    fn exp004_configured_document_cap_replans_real_shapes_without_losing_supervision_cpu() {
        use super::super::super::production_recovery::{BatchRecovery,RecoveryJournal,constrain_plans};
        let (example,config)=example();let step=31;let rng_seed=17;
        let examples=(0..171).map(|index| {
            let mut item=example.clone();item.record.id=format!("exp004-document-cap-{index}");item
        }).collect::<Vec<_>>();
        let limits=MicrobatchLimits {row_tokens:512,row_slots:512,max_padded_tokens:8192,
            max_padded_slots:16_384,length_bucket:32,max_document_tokens:4096};
        let planned=phase2_plans(&examples,&config,&limits,step,rng_seed).unwrap();
        assert!(planned.iter().any(|plan|plan.placement.iter().flatten().count()>64),
            "the real planner must produce a document-heavy physical batch before the cap is applied");
        let signature=|plans:&[PlannedMicrobatch]|plans.iter().flat_map(|plan|plan.placement.iter().flatten()).map(|&index| {
            let example=&examples[index];
            let gold=example.gold.iter().map(|target|(target.subject,target.object,target.label,
                target.evidence.map(|span|(span.start,span.end)))).collect::<Vec<_>>();
            (index,(example.record.id.clone(),example.tokenized.ids().to_vec(),
                phase2_slot_count(example,&config,step,rng_seed),serde_json::to_value(&example.record).unwrap(),gold))
        }).collect::<BTreeMap<_,_>>();
        let original=signature(&planned);assert_eq!(original.len(),171);
        let journal=RecoveryJournal::default();let journal_before=serde_json::to_value(&journal).unwrap();
        let capped=constrain_plans(planned.clone(),&examples,&limits,None,Some(64),
            |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).unwrap();
        assert_eq!(signature(&capped),original,"every original document ID, token, query count and annotation must remain");
        let device=Device::ndarray();let mut total_tokens=0;let mut total_queries=0;
        for physical in &capped {
            let (ids,layout,tokens)=physical_input_data(&examples,physical,3,true,&device);
            assert!(layout.host.document_count()<=64);assert!(layout.host.document_capacity()<=64);
            assert_eq!(layout.host.document_capacity(),layout.host.document_count().next_power_of_two());
            total_tokens+=tokens;
            let mut counts=Vec::new();
            for (row,indices) in physical.placement.iter().enumerate() {
                let mut cursor=row*physical.tokens;let mut row_counts=Vec::new();
                for &index in indices {
                    let example=&examples[index];let count=phase2_slot_count(example,&config,step,rng_seed);
                    let expected=example.tokenized.ids().iter().map(|&id|id as i32).collect::<Vec<_>>();
                    assert_eq!(&ids[cursor..cursor+expected.len()],expected.as_slice());cursor+=expected.len();
                    row_counts.push(count);total_queries+=count;
                }
                counts.push(row_counts);
            }
            let queries=SlotPlan::queries(&layout.host,&counts).unwrap();
            assert_eq!(queries.slot_count(),counts.iter().flatten().sum::<usize>());
            assert!(queries.slots_per_row()<=physical.slots_per_row);
        }
        assert_eq!(total_tokens,examples.iter().map(|example|example.tokenized.len()).sum::<usize>());
        assert_eq!(total_queries,original.values().map(|value|value.2).sum::<usize>());
        assert_eq!(serde_json::to_value(&journal).unwrap(),journal_before,
            "configured planning must not invent or persist an allocation failure");
        for (configured,recovered,effective) in [(Some(64),85,64),(Some(85),32,32),(None,85,85)] {
            let recovery=BatchRecovery {step,max_documents:recovered,reason:"actual recorded refusal fixture".into()};
            let split=constrain_plans(planned.clone(),&examples,&limits,Some(&recovery),configured,
                |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).unwrap();
            let expected=constrain_plans(planned.clone(),&examples,&limits,None,Some(effective),
                |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).unwrap();
            assert_eq!(split,expected);assert_eq!(signature(&split),original);
        }
        assert!(constrain_plans(planned,&examples,&limits,None,Some(0),
            |index|phase2_slot_count(&examples[index],&config,step,rng_seed),plan_query_microbatches).is_err());
    }
}

#[cfg(test)]
mod exp004_empty_tests {
    use super::*;
    #[test]
    fn exp004_unrated_partial_batch_has_no_targets_or_backward_work() {
        let (mut example,_)=super::exp004_tests::example();
        example.record.source="klue".into();
        example.record.relations.clear();example.gold.clear();example.candidate_pairs.clear();
        example.record.entities.clear();example.entities.clear();
        example.record.validate().unwrap();
        let device=Device::ndarray().autodiff();
        let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:example.tokenized.len(),slots_per_row:64,oversized_document:false};
        let result=empty_partial_batch(&[example],&physical,&device).unwrap();
        assert_eq!(result.supervised,0,"the optimizer loop must not call backward for an unrated partial batch");
        assert_eq!(result.matched,0);
        assert_eq!(result.slots,0);
        assert_eq!(result.joint_known_queries,0);
        assert!(!result.joint_nll.is_tracked(),"unknown joint events must have no gradient path");
        assert_eq!(host(result.total),vec![0.0]);
        for field in [result.baseline,result.evidence,result.pointer,result.mention,result.energy,result.joint_nll,
            result.boundary_pair,result.fact_output,result.fact_output_soft_f1,result.duplicate_fact,result.same_entity] {
            assert_eq!(host(field),vec![0.0]);
        }
    }

    #[test]
    fn exp004_partial_known_entities_without_relations_keep_decoded_link_supervision_available_cpu() {
        let (mut example,_)=super::exp004_tests::example();example.record.source="klue".into();
        example.record.relations.clear();example.gold.clear();example.candidate_pairs.clear();
        let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:256,slots_per_row:64,oversized_document:false};
        assert!(empty_partial_batch(&[example],&physical,&Device::ndarray()).is_none(),
            "known entity identities may supervise decoded links even when every relation pair is unknown");
    }
}
