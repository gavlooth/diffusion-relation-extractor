//! A5 training uses the shared cached-source rollout windows and immutable round-three entity bank.
use super::*;
use dre_relations::diffusion_scheduler::RefinementWindow;
use dre_relations::mention_head::{MentionGoldDocument,MentionTargets,build_mention_targets,mention_loss};
use dre_relations::training::query_chain::QueryRefinement;
use dre_relations::learned_output::{KnownBinaryTargets,binary_bce};
use crate::learned_output::ProvidedEntity;

#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,consumed_tokens:u64,occurrence_offset:usize,pad:u32,
    logical_documents:usize,device:&Device)->Result<JointObjective,String> {
    let (ids,layout,tokens)=physical_input_data(examples,physical,pad,true,device);
    let ids=Tensor::<2,Int>::from_data(TensorData::new(ids,[physical.placement.len(),physical.tokens]),device);
    let encoder_profile=profile::begin("a5_encoder",profile::Context::default());
    let encoded=model.encode(&ids,&layout);
    profile::finish(encoder_profile,|buffers| {
        buffers.push(encoded.h_early.clone());buffers.push(encoded.h_final.clone());
    });
    phase("a5_encoder",device,||serde_json::json!({"rows":physical.placement.len(),"tokens_per_row":physical.tokens,"real_tokens":tokens,
        "documents":physical.placement.iter().map(|row|row.iter().map(|&example|serde_json::json!({"example":example,
            "id":examples[example].record.id,"tokens":examples[example].tokenized.len()})).collect::<Vec<_>>()).collect::<Vec<_>>()}));
    let mut result=JointObjective::zero_rounds(device,tokens,10);
    let mut documents=Vec::new();let mut counts=Vec::new();
    for (row,indices) in physical.placement.iter().enumerate() {
        let mut first_token=0;let mut query=0;let mut row_counts=Vec::new();
        for (document,&example) in indices.iter().enumerate() {
            let count=config.denoiser.source_queries.count(examples[example].tokenized.len());
            documents.push(PackedDocument {example,row,document,first_token,queries:query..query+count,provided:false});
            row_counts.push(count);query+=count;first_token+=examples[example].tokenized.len();
        }
        counts.push(row_counts);
    }
    let source_plan=SlotPlan::queries(&layout.host,&counts).map_err(|error|error.to_string())?;
    let source_slots=dre_relations::query_axis_bucket(source_plan.slots_per_row());
    let source_plan=source_plan.with_slot_padding(source_slots);
    result.slots=source_plan.slot_count();
    let offsets=documents.iter().map(|document|examples[document.example].tokenized.tokens().iter()
        .map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let source_documents=documents.iter().zip(&offsets).map(|(document,offsets)|SourcePointerDocument {
        row:document.row,document:document.document,first_token:document.first_token,
        text:&examples[document.example].record.text,token_offsets:offsets,
    }).collect::<Vec<_>>();
    let byte_classes=dre_relations::source_byte_bucket(offsets.iter().flatten().map(|&(start,end)|end-start+1).max().unwrap_or(1));
    let context=SourcePointerContext::new_padded(&source_plan,encoded.h_final.clone(),&source_documents,
        model.denoiser.pointer_head.none.val(),byte_classes)?;
    let cache=model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
    phase("a5_source_context_and_denoiser_cache",device,||serde_json::json!({"source_batch":source_plan.batch(),
        "source_slots_per_row":source_plan.slots_per_row(),"source_slots":source_plan.slot_count(),"query_counts":counts,"byte_classes":byte_classes}));
    let head=model.mention_head.as_ref().ok_or("A5 training requires the mention head")?;
    let mention_profile=profile::begin("a5_mention_head_forward",profile::Context::default());
    let output=head.forward(encoded.h_final.clone(),&layout,&context);
    profile::finish(mention_profile,|buffers| {
        buffers.push(output.logits.clone());buffers.push(output.start_byte_log_probs.clone());
        buffers.push(output.end_byte_log_probs.clone());
    });
    phase("a5_mention_head_forward",device,||serde_json::json!({"spans":output.spans.len(),"logits":output.logits.dims(),
        "start_byte_log_probs":output.start_byte_log_probs.dims(),"end_byte_log_probs":output.end_byte_log_probs.dims()}));
    let decode_profile=profile::begin("a5_mention_head_decode_and_loss",profile::Context::default());
    let decoded=match head.decode(&output,&context,&layout) {
        Ok(decoded)=>decoded,
        Err(dre_relations::mention_head::MentionDecodeError::Nonfinite)=>{
            // Do not decode invalid values or bypass the existing objective retry/exclusion path.
            result.total=Tensor::full([1],f32::NAN,device);return Ok(result);
        },
        Err(error)=>return Err(error.to_string()),
    };
    let scores=output.logits.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
    let mut mention_targets=MentionTargets::default();
    for document in &documents {
        let example=&examples[document.example];
        let gold=example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end)))
            .collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
        let targets=build_mention_targets(&output.spans,&context,&[MentionGoldDocument {row:document.row,document:document.document,
            source:&example.record.source,gold_spans:&gold,weight:1.0}],&scores,
            refinement_rng::stream_seed(rng_seed,step,occurrence_offset+document.example,example,4));
        mention_targets.documents.extend(targets.documents);mention_targets.positive_intervals+=targets.positive_intervals;
        mention_targets.negative_intervals+=targets.negative_intervals;mention_targets.unavailable_mentions+=targets.unavailable_mentions;
    }
    let eligible=mention_targets.documents.iter().filter(|document|!document.positive.is_empty()||!document.negative.is_empty()).count();
    let mention=mention_loss(&output,&mention_targets);
    let document_weight=1.0/logical_documents.max(1) as f64;
    result.mention_head_bce=mention.bce*(eligible as f64*document_weight);
    result.mention_head_byte=mention.byte*(eligible as f64*document_weight);
    result.mention=(result.mention_head_bce.clone()+result.mention_head_byte.clone())*config.train.mention_head_loss_weight;
    result.mention_head_positive=mention.positive_intervals;result.mention_head_negative=mention.negative_intervals;
    result.unavailable_mentions=mention.unavailable_mentions;result.supervised+=mention.positive_intervals+mention.negative_intervals;
    phase("a5_mention_head_decode_and_loss",device,||serde_json::json!({"decoded":decoded.len(),
        "positive_intervals":result.mention_head_positive,"negative_intervals":result.mention_head_negative}));
    profile::finish_host(decode_profile);
    let strengths=head.prior_strengths();let priors=output.token_priors(&layout);
    let priors=std::array::from_fn(|index|priors[index].clone()*strengths[index].clone().reshape([1,1]));
    let slots=source_plan.tensors(device);let pairs=model.denoiser.source_pairs(&source_plan);
    let observed=vec![[None;4];source_plan.batch()*source_plan.slots_per_row()];
    let flips=refinement_rng::window_flips(config,examples,&documents,&source_plan,step,occurrence_offset,0,3,device);
    let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&source_plan,slots:&slots,pairs:&pairs,
        cache:&cache,context:&context,observed:&observed,exploration_flips:Some(&flips)},&config.schedule(),&config.train.denoiser,
        &model.refinement_decider,config.no_relation_label(),RefinementWindow {first_round:0,end_round:3,spans_only:true},Some(&priors))?;
    check_rollout(&refinement,step,"spans")?;
    phase("a5_rounds_1_3_forward",device,||serde_json::json!({"rounds":refinement.rounds.len(),"batch":source_plan.batch(),
        "slots_per_row":source_plan.slots_per_row(),"tokens":source_plan.tokens()}));
    let (loss_documents,policy,boundary)=span_targets(model,config,examples,&documents,&source_plan,&context,&refinement,&mut result)?;
    let empty=RelationTargets::from_queries(&source_plan,&vec![QuerySupervision::default();source_plan.batch()*source_plan.slots_per_row()],
        config.ontology.labels.len(),config.no_relation_label());
    let policy_targets=RelationTargets::from_queries(&source_plan,&policy.0,config.ontology.labels.len(),config.no_relation_label());
    let indices=(0..documents.len()).collect::<Vec<_>>();
    let mut policy_gold=remask_targets::gold_fields(&context,&policy_targets,&policy.1,&indices,&documents,examples,&observed,source_plan.slots_per_row());
    for gold in &mut policy_gold {gold.spans_only();}
    let policy_loss=remask_targets::document_objective(&refinement,&context,&slots,&policy_gold,profile::Context::default())?;
    add_policy(&mut result,policy_loss,0,document_weight);
    phase("a5_rounds_1_3_policy_objective",device,||serde_json::json!({}));
    let omitted=learned_heads::OmittedGold::new();
    let heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model,config,plan:&source_plan,pairs:&pairs,
        context:&context,refinement:&refinement,examples,documents:&documents,source_documents:&source_documents,
        boundary_gold:&boundary,omitted_gold:&omitted,provided:false,profile_context:profile::Context::default()},None)?;
    add_heads(&mut result,heads,document_weight);
    phase("a5_rounds_1_3_learned_heads",device,||serde_json::json!({}));
    let bank=match crate::mentions_first::predicted_bank(model,&layout,&context,&source_documents,&decoded,&refinement.retained,
        config.mentions_first.max_predicted_entities) {
        Ok(bank)=>bank,
        Err(crate::mentions_first::MentionBankError::NonfiniteLinks)=>{
            result.total=Tensor::full([1],f32::NAN,device);return Ok(result);
        },
        Err(error)=>return Err(error.to_string()),
    };
    phase("a5_linking_predicted_bank",device,||serde_json::json!({"union_mentions_before_cap":bank.counts.union,
        "head_only_before_cap":bank.counts.head_only,"retained_only_before_cap":bank.counts.retained_only,
        "overlap_before_cap":bank.counts.overlap,"linked_entities_before_cap":bank.counts.linked_entities,
        "union_mentions_after_cap":bank.counts.union-bank.counts.dropped_mentions,"linked_entities_after_cap":bank.entities.len(),
        "capped_documents":bank.counts.capped_documents,"dropped_entities":bank.counts.dropped_entities,"dropped_mentions":bank.counts.dropped_mentions,
        "link_pairs":bank.link_batch.pairs().len(),"link_logits":bank.link_logits.dims(),
        "documents":documents.iter().map(|document| {
            let owned=|row:usize,doc:usize|row==document.row&&doc==document.document;
            let mentions=bank.link_batch.mentions();
            serde_json::json!({"example":document.example,"row":document.row,"document":document.document,
                "union_mentions_before_cap":bank.mentions.iter().filter(|mention|owned(mention.row,mention.document)).count(),
                "union_mentions_after_cap":bank.mentions.iter().filter(|mention|owned(mention.row,mention.document)&&mention.kept).count(),
                "linked_entities_before_cap":bank.linked_entities_before_cap[document.row][document.document],
                "linked_entities_after_cap":bank.entities.iter().filter(|entity|owned(entity.row,entity.document)).count(),
                "link_pairs":bank.link_batch.pairs().iter().filter(|&&(left,_)|owned(mentions[left].row,mentions[left].document)).count()})
        }).collect::<Vec<_>>()}));
    result.predicted_bank_counts=[bank.counts.head_only,bank.counts.retained_only,bank.counts.overlap,bank.counts.union,bank.counts.linked_entities,
        bank.counts.capped_documents,bank.counts.dropped_entities,bank.counts.dropped_mentions];
    let identities=bank.link_batch.mentions().iter().map(|mention| {
        let document=documents.iter().find(|document|document.row==mention.row&&document.document==mention.document).expect("union document");
        head_targets::entity_identity(&examples[document.example].record,std::iter::once((mention.byte_start,mention.byte_end))).known()
    }).collect::<Vec<_>>();
    let link_targets=dre_relations::same_entity::link_targets(&bank.link_batch,&identities);
    let mut targets=KnownBinaryTargets {labels:link_targets.iter().map(|target|f32::from(matches!(target,dre_relations::same_entity::LinkTarget::Same))).collect(),
        weights:link_targets.iter().map(|target|f32::from(!matches!(target,dre_relations::same_entity::LinkTarget::Unknown))).collect()};
    result.head_known[3]=targets.weights.iter().filter(|&&weight|weight>0.0).count();
    result.head_positive[3]=targets.labels.iter().zip(&targets.weights).filter(|&(label,weight)|*label==1.0&&*weight>0.0).count();
    let owners=bank.link_batch.pairs().iter().map(|&(left,_)| {
        let mention=&bank.link_batch.mentions()[left];(mention.row,mention.document)
    }).collect::<Vec<_>>();
    let linked_documents=learned_heads::normalize_binary_documents(&mut targets,&owners);
    result.same_entity=binary_bce(bank.link_logits.clone(),&targets)*(linked_documents as f64*document_weight);
    result.supervised+=result.head_known[3];
    phase("a5_same_entity_loss",device,||serde_json::json!({}));
    let mut rngs=document_rngs(examples,&documents,rng_seed,step,occurrence_offset,5);
    let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&empty,&loss_documents,&config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
    result.pointer=loss.pointer*(document_weight*config.train.pointer_loss_weight);
    result.mention=result.mention+loss.mention*(document_weight*config.train.mention_boundary_loss_weight);
    phase("a5_rounds_1_3_batch_loss",device,||serde_json::json!({}));
    let continuation=consumed_tokens.saturating_sub(config.mentions_first.continuation_start_tokens);
    let (bank_documents,supplied)=mixed_bank(examples,&documents,&context,&bank,rng_seed,step,occurrence_offset,continuation,&mut result);
    // Similar pair counts share one seven-round chain without padding all rows to the largest axis.
    for rows in pair_row_groups(&bank_documents) {
        let source=rows.iter().enumerate().flat_map(|(row,&original)|documents.iter().filter(move |document|document.row==original)
            .map(move |document|PackedDocument {example:document.example,row,document:document.document,first_token:document.first_token,
                queries:document.queries.clone(),provided:true})).collect::<Vec<_>>();
        let plan=pair_group_plan(&layout.host,&bank_documents,&rows)?;
        result.slots+=plan.slot_count();
        phase("a5_pair_plan",device,||serde_json::json!({"source_rows":rows,"batch":plan.batch(),
            "slots_per_row":plan.slots_per_row(),"slot_count":plan.slot_count(),
            "documents":source.iter().map(|document| {
            let original=rows[document.row];let predicted=bank.documents[original][document.document].entities.len();
            let entities=bank_documents[original][document.document].entities.len();
            serde_json::json!({"example":document.example,"row":original,"document":document.document,
                "gold_bank":refinement_rng::gold_bank(&examples[document.example],rng_seed,step,occurrence_offset+document.example,continuation),
                "predicted_entities":predicted,"bank_entities":entities,
                "pair_rows":plan.rows()[document.row].iter().filter(|slot|slot.document==document.document).count()})
        }).collect::<Vec<_>>()}));
        let documents=pair_documents(&source,&plan);
        let supplied=rows.iter().enumerate().flat_map(|(row,&original)|supplied.iter().filter(move |entity|entity.row==original)
            .cloned().map(move |mut entity| {entity.row=row;entity})).collect::<Vec<_>>();
        let context=context.for_rows_plan(&rows,&plan)?;
        let observed=bank_observations(&plan,&context,&supplied)?;
        let PairTargets {annotations:targets,coupling:coupling_targets,spans:coupling_spans}=
            pair_targets(config,examples,&documents,&plan,&context,&supplied,&observed,&mut result);
        if plan.slot_count()==0 {continue;}
        let slots=plan.tensors(device);let pairs=model.pairs.forward(context.h_final.clone(),&slots);
        let cache=cache.rows_view(&rows);
        let source_documents=rows.iter().enumerate().flat_map(|(row,&original)|source_documents.iter()
            .filter(move |document|document.row==original).map(move |document|SourcePointerDocument {row,..*document})).collect::<Vec<_>>();
        phase("a5_pair_features",device,||serde_json::json!({"source_rows":rows,"pairs":pairs.pairs.dims()}));
        let flips=refinement_rng::window_flips(config,examples,&documents,&plan,step,occurrence_offset,3,10,device);
        let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,
            context:&context,observed:&observed,exploration_flips:Some(&flips)},&config.schedule(),&config.train.denoiser,
            &model.refinement_decider,config.no_relation_label(),RefinementWindow {first_round:3,end_round:10,spans_only:false},None)?;
        check_rollout(&refinement,step,"relations")?;
        phase("a5_rounds_4_10_forward",device,||serde_json::json!({"source_rows":rows,"rounds":refinement.rounds.len(),"batch":plan.batch(),
            "slots_per_row":plan.slots_per_row(),"tokens":plan.tokens()}));
        let indices=(0..documents.len()).collect::<Vec<_>>();
        let mut policy_gold=remask_targets::gold_fields(&context,&targets,&remask_targets::PolicySpans::new(),&indices,&documents,examples,&observed,plan.slots_per_row());
        for gold in &mut policy_gold {gold.relations_only();}
        add_policy(&mut result,remask_targets::document_objective(&refinement,&context,&slots,&policy_gold,profile::Context::default())?,3,document_weight);
        phase("a5_rounds_4_10_policy_objective",device,||serde_json::json!({"source_rows":rows}));
        let boundary=learned_heads::BoundaryGoldSpans::new();
        let mut heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model,config,plan:&plan,pairs:&pairs,
            context:&context,refinement:&refinement,examples,documents:&documents,source_documents:&source_documents,boundary_gold:&boundary,
            omitted_gold:&omitted,provided:true,profile_context:profile::Context::default()},Some(&supplied))?;
        phase("a5_rounds_4_10_learned_heads",device,||serde_json::json!({"source_rows":rows}));
        if let Some(rank)=heads.rank_cache.take() {
            let mut rngs=documents.iter().filter(|document|!document.queries.is_empty()).map(|document|
                StdRng::seed_from_u64(refinement_rng::stream_seed(rng_seed,step,occurrence_offset+document.example,
                    &examples[document.example],7))).collect::<Vec<_>>();
            result.energy=result.energy+crate::guidance::energy_training_losses(&model.energy,config,rank.local_energy,&plan,&targets,rank.proposal,&mut rngs)?
                .sum()*(document_weight*config.train.energy_rank_weight);
        }
        phase("a5_rounds_4_10_energy",device,||serde_json::json!({"source_rows":rows}));
        add_heads(&mut result,heads,document_weight);
        let mut merged=CouplingGoldHost::default();
        for document in &documents {coupling_gold(&context,&coupling_targets,&coupling_spans,document,&observed,&mut merged);}
        let coupling_known_queries=merged.weight.len();result.coupling_known_queries+=coupling_known_queries;
        if !merged.weight.is_empty()&&config.train.coupling_loss_weight>0.0 {
            let groups=merged.weight.len();
            let gold=GoldCombinations::from_host_weighted(merged.owners,merged.values,merged.group,groups,merged.weight,device);
            for round in &refinement.rounds {
                let (loss,count)=round.circuit.coupling_loss_from_call(&gold,&round.supplied);
                assert_eq!(count,groups);
                result.coupling=result.coupling+loss*(document_weight*config.train.coupling_loss_weight/7.0);
            }
            result.supervised+=groups;
        }
        phase("a5_rounds_4_10_coupling",device,||serde_json::json!({"source_rows":rows,"coupling_known_queries":coupling_known_queries}));
        let loss_documents=documents.iter().map(|document|QueryLossDocument {row:document.row,queries:document.queries.clone(),
            pointer_alternatives:vec![std::array::from_fn(|_|Vec::new());document.queries.len()],pointer_weights:vec![[0.0;4];document.queries.len()],mentions:Vec::new()}).collect::<Vec<_>>();
        let mut rngs=document_rngs(examples,&documents,rng_seed,step,occurrence_offset,6);
        let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&targets,&loss_documents,&config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
        result.relation=result.relation+loss.relation*document_weight;
        result.evidence=result.evidence+loss.evidence*(document_weight*config.train.denoiser.evidence_loss_weight);
        phase("a5_rounds_4_10_batch_loss",device,||serde_json::json!({"source_rows":rows}));
    }
    result.total=result.relation.clone()+result.evidence.clone()+result.pointer.clone()+result.mention.clone()+result.energy.clone()
        +result.boundary_pair.clone()+result.fact_output.clone()+result.duplicate_fact.clone()+result.same_entity.clone()
        +result.acceptance.clone()+result.replacement.clone()+result.keep_outcome.clone()+result.remask_outcome.clone()+result.coupling.clone();
    phase("a5_objective_total",device,||serde_json::json!({"slots":result.slots}));
    Ok(result)
}

/// Opt-in A5 memory telemetry (`DRE_MEMORY_PHASES=1`); `details` is evaluated only when enabled.
fn phase(name:&str,device:&Device,details:impl FnOnce()->serde_json::Value) {
    dre_core::profile::memory_phase(name,device,||details().to_string());
}

fn check_rollout(refinement:&QueryRefinement,step:usize,layout:&str)->Result<(),String> {
    if std::env::var_os("DRE_DEBUG_NONFINITE_REFINEMENT").is_some()&&let Some(found)=first_nan_in_refinement(refinement) {
        return Err(format!("refinement NaN at step {step}, {layout}: {found}"));
    }
    Ok(())
}

fn document_rngs(examples:&[ProductionExample],documents:&[PackedDocument],seed:u64,step:usize,occurrence_offset:usize,stream:u64)->Vec<StdRng> {
    documents.iter().map(|document|StdRng::seed_from_u64(refinement_rng::stream_seed(seed,step,occurrence_offset+document.example,
        &examples[document.example],stream))).collect()
}

/// Minimize chain count, then total padding, over contiguous size-sorted groups.
/// Both each group and the whole microbatch use at most real + 128/row or 1.25 * real slots.
fn pair_row_groups(banks:&[Vec<DocumentEntities>])->Vec<Vec<usize>> {
    let mut rows=banks.iter().enumerate().filter(|(_,documents)|!documents.is_empty()).map(|(row,documents)| {
        let count=documents.iter().map(|document| {
            let n=document.entities.len();n*n.saturating_sub(1)
        }).sum::<usize>();(count,row)
    }).collect::<Vec<_>>();
    rows.sort_unstable();
    let n=rows.len();if n==0 {return Vec::new();}
    let real=rows.iter().map(|&(count,_)|count).sum::<usize>();
    let active=rows.iter().filter(|&&(count,_)|count>0).count();
    let limit=(real+dre_relations::PAIR_SLOT_GRANULE*active).max(real+real/4);
    let width=n+1;let mut best=vec![(usize::MAX,n);width*width];best[n]=(0,n);
    for groups in 1..=n {for first in (0..n).rev() {
        let mut real=0;
        for end in first+1..=n {
            real+=rows[end-1].0;
            if rows[first].0==0&&rows[end-1].0!=0 {break;}
            let count=end-first;let padded=dre_relations::pair_axis_bucket(rows[end-1].0)*count;
            if padded>real+dre_relations::PAIR_SLOT_GRANULE*count&&padded as u128*4>real as u128*5 {continue;}
            let suffix=best[(groups-1)*width+end].0;
            if suffix==usize::MAX {continue;}
            let candidate=padded+suffix;let entry=&mut best[groups*width+first];
            if candidate<=limit&&candidate<entry.0 {*entry=(candidate,end);}
        }
    }}
    let mut remaining=(1..=n).find(|&groups|best[groups*width].0!=usize::MAX).expect("individual pair rows fit the padding limit");
    let mut groups=Vec::with_capacity(remaining);let mut first=0;
    while remaining>0 {
        let end=best[remaining*width+first].1;
        let mut group=rows[first..end].iter().map(|&(_,row)|row).collect::<Vec<_>>();
        group.sort_unstable();groups.push(group);
        first=end;remaining-=1;
    }
    groups
}

fn pair_group_plan(layout:&DocumentLayout,banks:&[Vec<DocumentEntities>],rows:&[usize])->Result<SlotPlan,String> {
    let source=DocumentLayout::packed(rows.iter().map(|&row|layout.documents_per_row()[row].clone()).collect(),layout.tokens());
    let banks=rows.iter().map(|&row|banks[row].clone()).collect::<Vec<_>>();
    let plan=SlotPlan::new(&source,&banks,&Candidates::AllOrderedPairs).map_err(|error|error.to_string())?;
    let slots=dre_relations::pair_axis_bucket(plan.slots_per_row());
    Ok(plan.with_slot_padding(slots))
}

type SpanSupervision=(Vec<QuerySupervision>,remask_targets::PolicySpans);
#[allow(clippy::too_many_arguments)]
fn span_targets(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],
    plan:&SlotPlan,context:&SourcePointerContext,refinement:&QueryRefinement,result:&mut JointObjective)
    ->Result<(Vec<QueryLossDocument>,SpanSupervision,learned_heads::BoundaryGoldSpans),String> {
    let mut supervision=vec![QuerySupervision::default();plan.batch()*plan.slots_per_row()];
    let mut policy_spans=remask_targets::PolicySpans::new();let mut boundary=learned_heads::BoundaryGoldSpans::new();let mut losses=Vec::new();
    let gold=documents.iter().map(|document| {
        let example=&examples[document.example];let entities=entity_spans(example,context,document.row,document.document);
        released_gold(example,&entities,config,document.first_token).1
    }).collect::<Vec<_>>();
    let score_documents=documents.iter().zip(&gold).map(|(document,gold)|dre_relations::training::query_chain::QueryScoreDocument {
        row:document.row,queries:document.queries.clone(),gold,
    }).collect::<Vec<_>>();
    let scores=QueryScoreCache::batch(&model.denoiser.pointer_head.valid(),None,
        &refinement.rounds[0].output.pointers.without_autodiff(),&context.without_autodiff(),&score_documents,config.train.slot_chunk);
    for ((document,gold),scores) in documents.iter().zip(&gold).zip(&scores) {
        let example=&examples[document.example];
        let matching=match_queries(gold,&(0..document.queries.len()).collect::<Vec<_>>(),|_,_|0.0,
            |query,field,endpoint|scores.endpoint_nll(query,field,endpoint))?;
        result.matched+=matching.matches.len();result.overflow+=matching.overflow_gold;result.unavailable+=matching.unavailable_gold;
        let mut alternatives=vec![std::array::from_fn(|_|Vec::new());document.queries.len()];let mut weights=vec![[0.0;4];document.queries.len()];
        for matched in matching.matches {
            let query=document.queries.start+matched.query;let target=&gold[matched.gold];
            supervision[document.row*plan.slots_per_row()+query]=QuerySupervision {labels:vec![target.label],evidence:Vec::new(),relation_weight:1.0};
            alternatives[matched.query]=[vec![matched.subject.start],vec![matched.subject.end],vec![matched.object.start],vec![matched.object.end]];
            weights[matched.query]=[1.0;4];
            for (role,spans) in [&target.subject,&target.object].into_iter().enumerate() {
                let raw=learned_heads::raw_gold_spans(context,document.row,spans);
                policy_spans.insert((document.row,query,role),raw.clone());boundary.insert((document.row,query,role),raw);
            }
            result.supervised+=1;
        }
        let (mentions,unavailable)=if config.train.mention_boundary_loss_weight>0.0 {
            mention_documents(example,context,document.row,document.document,document.queries.len())
        }else{(Vec::new(),0)};
        result.unavailable_mentions+=unavailable;
        let mentions=mentions.into_iter().flat_map(|document|document.mentions).collect::<Vec<_>>();result.supervised+=mentions.len();
        losses.push(QueryLossDocument {row:document.row,queries:document.queries.clone(),pointer_alternatives:alternatives,pointer_weights:weights,mentions});
    }
    Ok((losses,(supervision,policy_spans),boundary))
}

#[allow(clippy::too_many_arguments)]
fn mixed_bank(examples:&[ProductionExample],documents:&[PackedDocument],context:&SourcePointerContext,
    predicted:&crate::mentions_first::PredictedEntityBank,seed:u64,step:usize,occurrence_offset:usize,tokens:u64,result:&mut JointObjective)
    ->(Vec<Vec<DocumentEntities>>,Vec<ProvidedEntity>) {
    let mut bank=predicted.documents.clone();
    let mut supplied=predicted.entities.iter().map(|entity|ProvidedEntity {row:entity.row,document:entity.document,entity:entity.entity,
        id:entity.id.clone(),mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    for document in documents {
        let example=&examples[document.example];
        let gold=refinement_rng::gold_bank(example,seed,step,occurrence_offset+document.example,tokens);
        result.provided_documents+=usize::from(gold);result.proposed_documents+=usize::from(!gold);
        if !gold {continue;}
        supplied.retain(|entity|entity.row!=document.row||entity.document!=document.document);
        let mut entities=Vec::new();
        for record in &example.record.entities {
            let mentions=record.mentions.iter().filter(|mention|!context.span_endpoints(document.row,document.document,mention.start,mention.end).is_empty())
                .map(|mention|(mention.start,mention.end)).collect::<Vec<_>>();
            if mentions.is_empty() {continue;}
            let spans=mentions.iter().map(|&(start,end)| {
                let [start,end]=context.span_endpoints(document.row,document.document,start,end)[0];
                dre_relations::TokenSpan::new(start.token-document.first_token,end.token+1-document.first_token)
            }).collect();
            let entity=entities.len();entities.push(Entity::provided(spans));
            supplied.push(ProvidedEntity {row:document.row,document:document.document,entity,id:format!("training_entity_{entity}"),mentions,facts:None});
        }
        bank[document.row][document.document]=DocumentEntities {entities};
    }
    (bank,supplied)
}

fn pair_documents(source:&[PackedDocument],plan:&SlotPlan)->Vec<PackedDocument> {
    source.iter().map(|document| {
        let row=&plan.rows()[document.row];let first=row.iter().position(|slot|slot.document==document.document).unwrap_or(0);
        let count=row.iter().filter(|slot|slot.document==document.document).count();
        PackedDocument {example:document.example,row:document.row,document:document.document,first_token:document.first_token,
            queries:first..first+count,provided:true}
    }).collect()
}

fn bank_observations(plan:&SlotPlan,context:&SourcePointerContext,supplied:&[ProvidedEntity])->Result<Vec<[Option<PointerEndpoint>;4]>,String> {
    let mut observed=vec![[None;4];plan.batch()*plan.slots_per_row()];
    for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
        let endpoints=|entity|supplied.iter().find(|entry|entry.row==row&&entry.document==slot.document&&entry.entity==entity)
            .and_then(|entry|entry.mentions.iter().find_map(|&(start,end)|context.span_endpoints(row,slot.document,start,end).into_iter().next()))
            .ok_or_else(||"fixed bank entity has no legal exact source mention".to_string());
        let [ss,se]=endpoints(slot.subject)?;let [os,oe]=endpoints(slot.object)?;
        observed[row*plan.slots_per_row()+query]=[Some(ss),Some(se),Some(os),Some(oe)];
    }}
    Ok(observed)
}

struct PairTargets {annotations:RelationTargets,coupling:RelationTargets,spans:CouplingSpans}

fn pair_targets(config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    context:&SourcePointerContext,supplied:&[ProvidedEntity],observed:&[[Option<PointerEndpoint>;4]],result:&mut JointObjective)->PairTargets {
    let mut supervision=vec![QuerySupervision::default();plan.batch()*plan.slots_per_row()];
    let mut coupling_supervision=supervision.clone();let mut spans=CouplingSpans::new();
    for document in documents {
        let example=&examples[document.example];let mut available=BTreeSet::new();
        let identities=supplied.iter().filter(|entity|entity.row==document.row&&entity.document==document.document).map(|entity|
            (entity.entity,head_targets::entity_identity(&example.record,entity.mentions.iter().copied()).known())).collect::<BTreeMap<_,_>>();
        for query in document.queries.clone() {
            let slot=&plan.rows()[document.row][query];
            let (Some(subject),Some(object))=(identities[&slot.subject],identities[&slot.object])else{continue;};
            if subject==object {continue;}
            let gold=example.gold.iter().filter(|gold|gold.subject==subject&&gold.object==object).collect::<Vec<_>>();
            if gold.is_empty() {continue;}
            let labels=gold.iter().map(|gold|gold.label).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
            let evidence=gold.iter().filter_map(|gold|gold.evidence.map(|span|(document.first_token+span.start,document.first_token+span.end-1)))
                .collect::<BTreeSet<_>>().into_iter().collect();
            for &label in &labels {available.insert((subject,object,label));}
            let weight=if labels.iter().all(|&label|label==config.no_relation_label()) {config.train.denoiser.no_relation_weight}else{1.0};
            let flat=document.row*plan.slots_per_row()+query;
            supervision[flat]=QuerySupervision {labels,evidence,relation_weight:weight};
            let mut known_supplied_spans=true;
            for (role,entity) in [subject,object].into_iter().enumerate() {
                let gold=&example.record.entities[entity];
                let supplied=observed[flat][role*2].zip(observed[flat][role*2+1]).and_then(|(start,end)|
                    context.raw_offset(document.row,start).zip(context.raw_offset(document.row,end)));
                known_supplied_spans&=supplied.is_some_and(|span|gold.mentions.iter().any(|mention|span==(mention.start,mention.end)));
                spans.insert((document.row,query,role),gold.mentions.iter().flat_map(|mention|
                    exact_span(context,document.row,document.document,mention.start,mention.end)).collect());
            }
            if known_supplied_spans {coupling_supervision[flat]=supervision[flat].clone();}
            result.supervised+=1;
        }
        result.unavailable+=example.record.relations.iter().filter(|relation|config.ontology.labels.iter().position(|label|label==&relation.label)
            .is_some_and(|label|!available.contains(&(relation.subject,relation.object,label)))).count();
    }
    PairTargets {annotations:RelationTargets::from_queries(plan,&supervision,config.ontology.labels.len(),config.no_relation_label()),
        coupling:RelationTargets::from_queries(plan,&coupling_supervision,config.ontology.labels.len(),config.no_relation_label()),spans}
}

fn add_heads(result:&mut JointObjective,heads:learned_heads::LearnedHeadObjective,weight:f64) {
    result.boundary_pair=result.boundary_pair.clone()+heads.boundary*weight;result.fact_output=result.fact_output.clone()+heads.fact*weight;
    result.fact_output_soft_f1=result.fact_output_soft_f1.clone()+heads.fact_soft_f1*weight;
    result.duplicate_fact=result.duplicate_fact.clone()+heads.duplicate*weight;
    for index in 0..4 {result.head_known[index]+=heads.known[index];result.head_positive[index]+=heads.positive[index];}
    result.supervised+=heads.known.iter().sum::<usize>();
}

fn add_policy(result:&mut JointObjective,policy:remask_targets::RefinementObjective,first:usize,weight:f64) {
    result.acceptance=result.acceptance.clone()+policy.acceptance*weight;result.replacement=result.replacement.clone()+policy.replacement*weight;
    result.keep_outcome=result.keep_outcome.clone()+policy.keep_outcome*weight;result.remask_outcome=result.remask_outcome.clone()+policy.remask_outcome*weight;
    let rounds=policy.acceptance_known.len();
    let mut metrics=Vec::new();let device=result.total.device();
    if first>0 {metrics.push(Tensor::zeros([first,POLICY_METRIC_COLUMNS],&device));}
    metrics.push(policy.metric_counts);
    if first+rounds<10 {metrics.push(Tensor::zeros([10-first-rounds,POLICY_METRIC_COLUMNS],&device));}
    result.policy_metric_counts=result.policy_metric_counts.clone()+Tensor::cat(metrics,0);
    for index in 0..4 {result.head_known[4+index]+=policy.known[index];result.head_positive[4+index]+=policy.positive[index];}
    for round in 0..rounds {for role in 0..4 {
        result.acceptance_known[first+round][role]+=policy.acceptance_known[round][role];
        result.acceptance_positive[first+round][role]+=policy.acceptance_positive[round][role];
        result.replacement_known[first+round][role]+=policy.replacement_known[round][role];
        result.replacement_positive[first+round][role]+=policy.replacement_positive[round][role];
    }}
    for round in 0..rounds-1 {for arm in 0..2 {for field in 0..6 {
        result.outcome_known[first+round][arm][field]+=policy.outcome_known[round][arm][field];
        result.outcome_positive[first+round][arm][field]+=policy.outcome_positive[round][arm][field];
    }}}
    result.supervised+=policy.known.iter().sum::<usize>();
}

#[cfg(test)]
#[path="production_mentions_first_tests.rs"]
mod tests;
