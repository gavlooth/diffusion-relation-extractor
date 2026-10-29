//! Cached-source training on learned per-document layout and per-query proposal trajectories.
use super::*;
use dre_relations::diffusion_scheduler::RefinementWindow;
use dre_relations::mention_head::{MentionGoldDocument,mention_loss};
use dre_relations::training::query_chain::QueryRefinement;
use dre_relations::learned_output::{KnownBinaryTargets,binary_bce};
use crate::learned_output::ProvidedEntity;
use crate::mentions_first::bank_observations;

#[allow(clippy::too_many_arguments)]
pub(super) fn objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,consumed_tokens:u64,occurrence_offset:usize,pad:u32,
    logical_documents:usize,device:&Device)->Result<JointObjective,String> {
    for &index in physical.placement.iter().flatten() {crate::schema_domain::example_domain(config,&examples[index])?;}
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
    // Let CUDA run the encoder while document/query layouts and raw offsets are built.
    dre_core::publish_pending_cuda_work(device).map_err(|error|format!("publishing encoder work: {error:?}"))?;
    let mut result=JointObjective::zero(device,tokens);
    let mut documents=Vec::new();let mut counts=Vec::new();
    for (row,indices) in physical.placement.iter().enumerate() {
        let mut first_token=0;let mut query=0;let mut row_counts=Vec::new();
        for (document,&example) in indices.iter().enumerate() {
            let provided=gold_bank_episode(&examples[example],step,rng_seed);
            let count=if provided {0}else{config.denoiser.source_queries.count(examples[example].tokenized.len())};
            documents.push(PackedDocument {example,row,document,first_token,queries:query..query+count,provided});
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
    let gold_spans=documents.iter().map(|document|examples[document.example].record.entities.iter()
        .flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end))).collect::<BTreeSet<_>>()
        .into_iter().collect::<Vec<_>>()).collect::<Vec<_>>();
    let gold_documents=documents.iter().zip(&gold_spans).map(|(document,gold)|MentionGoldDocument {
        row:document.row,document:document.document,source:&examples[document.example].record.source,gold_spans:gold,weight:1.0,
    }).collect::<Vec<_>>();
    let seeds=documents.iter().map(|document|refinement_rng::stream_seed(rng_seed,step,occurrence_offset+document.example,
        &examples[document.example],4)).collect::<Vec<_>>();
    let mention_targets=head.build_targets_seeded(&output,&context,&gold_documents,&seeds).map_err(|error|error.to_string())?;
    let eligible=mention_targets.documents.iter().filter(|document|!document.positive.is_empty()||!document.negative.is_empty()).count();
    let mention=mention_loss(&output,&mention_targets);
    let document_weight=1.0/logical_documents.max(1) as f64;
    result.mention_head_bce=mention.bce*(eligible as f64*document_weight);
    result.mention_head_byte=(mention.byte+mention.ranking)*(eligible as f64*document_weight);
    result.mention=(result.mention_head_bce.clone()+result.mention_head_byte.clone())*config.train.mention_head_loss_weight;
    result.mention_head_positive=mention.positive_intervals;result.mention_head_negative=mention.negative_intervals;
    result.unavailable_mentions=mention.unavailable_mentions;result.supervised+=mention.positive_intervals+mention.negative_intervals;
    phase("a5_mention_head_decode_and_loss",device,||serde_json::json!({"decoded":decoded.len(),
        "positive_intervals":result.mention_head_positive,"negative_intervals":result.mention_head_negative}));
    profile::finish_host(decode_profile);
    let mut action_records=Vec::new();let mut form_calls=BTreeMap::new();
    // State-controller decisions train with the same returns; kept apart because span
    // layout decisions are indexed by call in `action_records`.
    let mut state_records=Vec::new();
    let mut trajectory_returns=documents.iter().filter(|document| {
        let example=&examples[document.example];example.record.source=="redocred"||!example.record.relations.is_empty()
    }).map(|document| {
        let positive=examples[document.example].record.relations.iter().any(|relation|relation.label!=config.ontology.labels[config.no_relation_label()]);
        ((document.row,document.document),if positive {0.0}else{1.0})
    }).collect::<BTreeMap<_,_>>();
    let horizon=config.denoiser.refinement_steps;
    if horizon<2 {return Err("learned entity-bank extraction needs at least two available calls".into());}
    let mut overhead_seconds=BTreeMap::new();
    let predicted_documents=documents.iter().filter(|document|!document.provided).cloned().collect::<Vec<_>>();
    let predicted_sources=source_documents.iter().filter(|source|predicted_documents.iter()
        .any(|document|source.row==document.row&&source.document==document.document)).copied().collect::<Vec<_>>();
    let predicted_decoded=decoded.iter().filter(|mention|predicted_documents.iter()
        .any(|document|mention.span.row==document.row&&mention.span.document==document.document)).cloned().collect::<Vec<_>>();
    let bank=if !predicted_documents.is_empty() {
    let documents=predicted_documents;let source_documents=&predicted_sources;
    let strengths=head.prior_strengths();let priors=output.token_priors(&layout);
    let priors=std::array::from_fn(|index|priors[index].clone()*strengths[index].clone().reshape([1,1]));
    let slots=source_plan.tensors(device);let pairs=model.denoiser.source_pairs(&source_plan);
    let observed=vec![[None;4];source_plan.batch()*source_plan.slots_per_row()];
    let schemas=documents.iter().map(|document|(document.row,document.document,examples[document.example].output_schema.as_str())).collect::<Vec<_>>();
    let domains=crate::schema_domain::relation_domains(config,&source_plan,&schemas,device)?;
    let uniforms=refinement_rng::proposal_uniforms(examples,&documents,&source_plan,None,rng_seed,step,occurrence_offset,0,horizon-1,None,device);
    let action_uniforms=refinement_rng::action_uniforms(examples,&documents,&source_plan,None,rng_seed,step,occurrence_offset,0,horizon-1,None,device);
    let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&source_plan,slots:&slots,pairs:&pairs,
        cache:&cache,context:&context,relation_domains:&domains,observed:&observed,proposal_uniforms:&uniforms,action_uniforms:&action_uniforms,
        state_schedule:state_schedule(model,examples,&documents,&source_plan,rng_seed,step,occurrence_offset,0,horizon-1,None,None,device).as_ref()},
        &config.schedule(),&config.train.denoiser,
        config.no_relation_label(),RefinementWindow {first_round:0,end_round:horizon-1,spans_only:true},Some(&priors))?;
    check_rollout(&refinement,step,"spans")?;
    action_records.extend(refinement.rounds.iter().map(|round|round.actions.clone()));
    state_records.extend(refinement.rounds.iter().filter_map(|round|round.state_actions.clone()));
    for (round,record) in action_records.iter().enumerate() {for (index,&owner) in record.owners.iter().enumerate() {
        if record.eligible[index]&&(record.selected[index]||record.forced[index]) {form_calls.entry(owner).or_insert(round+1);}
    }}
    let (loss_documents,span_supervision,boundary)=span_targets(model,config,examples,&documents,&source_plan,&context,&refinement,&mut result)?;
    let span_targets=RelationTargets::from_queries(&source_plan,&span_supervision.0,config.ontology.labels.len(),config.no_relation_label());
    let mut gold=JointGoldHost::default();
    for document in &documents {joint_gold(&context,&span_targets,&span_supervision.1,document,&observed,&mut gold);}
    phase("a5_span_targets",device,||serde_json::json!({}));
    add_joint_rounds(&mut result,&refinement,gold,logical_documents,horizon,0);
    phase("a5_span_joint_nll",device,||serde_json::json!({}));
    let omitted=learned_heads::OmittedGold::new();
    let heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model,config,plan:&source_plan,pairs:&pairs,
        context:&context,refinement:&refinement,examples,documents:&documents,source_documents:&source_documents,
        boundary_gold:&boundary,omitted_gold:&omitted,provided:false,profile_context:profile::Context::default()},None)?;
    add_heads(&mut result,heads,document_weight);
    phase("a5_span_learned_heads",device,||serde_json::json!({}));
    let bank_timer=dre_relations::refinement_action::ExecutionTimer::start(device);
    let bank=match crate::mentions_first::predicted_bank(model,&layout,&context,source_documents,&predicted_decoded,&refinement.commit,
        horizon,&form_calls,config.mentions_first.max_predicted_entities) {
        Ok(bank)=>bank,
        Err(crate::mentions_first::MentionBankError::NonfiniteLinks|crate::mentions_first::MentionBankError::NonfiniteUtilities)=>{
            result.total=Tensor::full([1],f32::NAN,device);return Ok(result);
        },
        Err(error)=>return Err(error.to_string()),
    };
    add_document_overhead(&mut overhead_seconds,&documents,false,bank_timer.finish(device));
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
    let mention_labels=bank.link_batch.mentions().iter().map(|mention| {
        let document=documents.iter().find(|document|document.row==mention.row&&document.document==mention.document).expect("union document");
        mention_endpoint_target(&examples[document.example],(mention.byte_start,mention.byte_end))
    }).collect::<Vec<_>>();
    let selection=crate::mentions_first::selection_loss(&bank,&identities,&mention_labels);
    result.mention=result.mention+selection.total*document_weight;
    phase("a5_same_entity_loss",device,||serde_json::json!({}));
    let mut rngs=document_rngs(examples,&documents,rng_seed,step,occurrence_offset,5);
    let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&span_targets,&loss_documents,&config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
    result.pointer=loss.pointer*(document_weight*config.train.pointer_loss_weight);
    result.mention=result.mention+loss.mention*(document_weight*config.train.mention_boundary_loss_weight);
    phase("a5_span_batch_loss",device,||serde_json::json!({}));
    bank
    }else{
        crate::mentions_first::predicted_bank(model,&layout,&context,&[],&[],
            &dre_relations::commitment::CommitState::empty(source_plan.batch(),source_plan.slots_per_row(),device),
            horizon,&BTreeMap::new(),config.mentions_first.max_predicted_entities).map_err(|error|error.to_string())?
    };
    let gold_entities=documents.iter().filter(|document|document.provided).flat_map(|document|
        gold_entity_metadata(&examples[document.example],document.row,document.document)).collect();
    let gold_timer=dre_relations::refinement_action::ExecutionTimer::start(device);
    let gold=match crate::mentions_first::provided_bank(model,&layout,&context,&source_documents,gold_entities) {
        Ok(gold)=>gold,
        Err(crate::mentions_first::MentionBankError::NonfiniteUtilities)=>{
            result.total=Tensor::full([1],f32::NAN,device);return Ok(result);
        },
        Err(error)=>return Err(error.to_string()),
    };
    add_document_overhead(&mut overhead_seconds,&documents,true,gold_timer.finish(device));
    let gold_identities=gold.selection.components.iter().zip(&gold.entities)
        .flat_map(|(group,entity)|std::iter::repeat_n(Some(entity.entity),group.mentions.len())).collect::<Vec<_>>();
    let gold_labels=gold.selection.components.iter().flat_map(|group| {
        let document=documents.iter().find(|document|document.row==group.row&&document.document==group.document).expect("gold document");
        group.byte_spans.iter().map(move |&span|mention_endpoint_target(&examples[document.example],span))
    }).collect::<Vec<_>>();
    result.mention=result.mention+crate::mention_selection::selection_loss(&gold.selection,&gold_identities,&gold_labels).total*document_weight;
    let mut bank_documents=bank.documents.clone();
    for document in &documents {
        result.refinement_return_documents.push((document.row,document.document,
            examples[document.example].record.source.clone(),examples[document.example].record.id.clone(),document.provided));
        if document.provided {
            bank_documents[document.row][document.document]=gold.documents[document.row][document.document].clone();
            form_calls.insert((document.row,document.document),0);
            result.provided_documents+=1;
        }else{result.proposed_documents+=1;}
    }
    let mut supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:entity.row,document:entity.document,entity:entity.entity,
        id:entity.id.clone(),mentions:entity.mentions.clone(),selected_alias:entity.selected_alias,facts:None}).collect::<Vec<_>>();
    supplied.extend(gold.entities);
    // Zero-pair documents never enter a neural chain, but their missing gold still counts once.
    for document in documents.iter().filter(|document|bank_documents[document.row][document.document].entities.len()<2) {
        let unavailable=examples[document.example].record.relations.iter()
            .filter(|relation|config.ontology.labels.contains(&relation.label)).count();
        if document.provided {result.unavailable_provided_bank_gold+=unavailable;}
        else {result.unavailable_predicted_bank_gold+=unavailable;}
    }
    let _=consumed_tokens;
    let omitted=learned_heads::OmittedGold::new();
    for first_round in 0..horizon {
    let phase_banks=bank_documents.iter().enumerate().map(|(row,bank)|bank.iter().enumerate().map(|(document,entities)|
        if form_calls.get(&(row,document))==Some(&first_round) {entities.clone()}else{DocumentEntities::default()}).collect::<Vec<_>>()).collect::<Vec<_>>();
    for rows in pair_row_groups(&phase_banks) {
        let transition_timer=dre_relations::refinement_action::ExecutionTimer::start(device);
        let form_calls=&form_calls;let phase_banks=&phase_banks;
        let source=rows.iter().enumerate().flat_map(|(row,&original)|documents.iter().filter(move |document|
            document.row==original&&form_calls.get(&(document.row,document.document))==Some(&first_round)
                &&phase_banks[original][document.document].entities.len()>=2)
            .map(move |document|PackedDocument {example:document.example,row,document:document.document,first_token:document.first_token,
                queries:document.queries.clone(),provided:document.provided})).collect::<Vec<_>>();
        let plan=pair_group_plan(&layout.host,&phase_banks,&rows)?;
        result.slots+=plan.slot_count();
        phase("a5_pair_plan",device,||serde_json::json!({"source_rows":rows,"batch":plan.batch(),
            "slots_per_row":plan.slots_per_row(),"slot_count":plan.slot_count(),
            "documents":source.iter().map(|document| {
            let original=rows[document.row];let predicted=bank.documents[original][document.document].entities.len();
            let entities=bank_documents[original][document.document].entities.len();
            serde_json::json!({"example":document.example,"row":original,"document":document.document,
                "predicted_entities":predicted,"bank_entities":entities,
                "pair_rows":plan.rows()[document.row].iter().filter(|slot|slot.document==document.document).count()})
        }).collect::<Vec<_>>()}));
        let documents=pair_documents(&source,&plan);
        let supplied=rows.iter().enumerate().flat_map(|(row,&original)|supplied.iter().filter(move |entity|entity.row==original)
            .cloned().map(move |mut entity| {entity.row=row;entity})).collect::<Vec<_>>();
        let context=context.for_rows_plan(&rows,&plan)?;
        let observed=bank_observations(&plan,&context,&supplied)?;
        if plan.slot_count()==0 {continue;}
        let slots=plan.tensors(device);let pairs=model.pairs.forward(context.h_final.clone(),&slots);
        let cache=cache.rows_view(&rows);
        let source_documents=rows.iter().enumerate().flat_map(|(row,&original)|source_documents.iter()
            .filter(move |document|document.row==original).map(move |document|SourcePointerDocument {row,..*document})).collect::<Vec<_>>();
        phase("a5_pair_features",device,||serde_json::json!({"source_rows":rows,"pairs":pairs.pairs.dims()}));
        let uniforms=refinement_rng::proposal_uniforms(examples,&documents,&plan,None,rng_seed,step,occurrence_offset,first_round,horizon,Some((&context,&observed)),device);
        let action_uniforms=refinement_rng::action_uniforms(examples,&documents,&plan,None,rng_seed,step,occurrence_offset,first_round,horizon,Some((&context,&observed)),device);
        let schemas=documents.iter().map(|document|(document.row,document.document,examples[document.example].output_schema.as_str())).collect::<Vec<_>>();
        let domains=crate::schema_domain::relation_domains(config,&plan,&schemas,device)?;
        let document_seconds=transition_timer.finish(device)/documents.len() as f64;
        for document in &documents {*overhead_seconds.entry((rows[document.row],document.document)).or_default()+=document_seconds;}
        let targets=pair_targets(config,examples,&documents,&plan,&supplied,&mut result);
        let state_schedule=state_schedule(model,examples,&documents,&plan,rng_seed,step,occurrence_offset,first_round,horizon,
            Some((&context,&observed)),Some(&targets),device);
        let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,
            context:&context,relation_domains:&domains,observed:&observed,proposal_uniforms:&uniforms,action_uniforms:&action_uniforms,
            state_schedule:state_schedule.as_ref()},&config.schedule(),&config.train.denoiser,
            config.no_relation_label(),RefinementWindow {first_round,end_round:horizon,spans_only:false},None)?;
        let return_documents=documents.iter().collect::<Vec<_>>();
        for ((row,document),value) in source_trajectory_returns(config,examples,&return_documents,&plan,&context,&observed,&refinement.commit) {
            trajectory_returns.insert((rows[row],document),value);
        }
        action_records.extend(refinement.rounds.iter().map(|round| {
            let mut record=round.actions.clone();for owner in &mut record.owners {owner.0=rows[owner.0];}record
        }));
        state_records.extend(refinement.rounds.iter().filter_map(|round|round.state_actions.clone()).map(|mut record| {
            for owner in &mut record.owners {owner.0=rows[owner.0];}record
        }));
        check_rollout(&refinement,step,"relations")?;
        phase("a5_pair_forward",device,||serde_json::json!({"source_rows":rows,"rounds":refinement.rounds.len(),"batch":plan.batch(),
            "slots_per_row":plan.slots_per_row(),"tokens":plan.tokens()}));
        let boundary=learned_heads::BoundaryGoldSpans::new();
        let mut heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model,config,plan:&plan,pairs:&pairs,
            context:&context,refinement:&refinement,examples,documents:&documents,source_documents:&source_documents,boundary_gold:&boundary,
            omitted_gold:&omitted,provided:true,profile_context:profile::Context::default()},Some(&supplied))?;
        phase("a5_pair_learned_heads",device,||serde_json::json!({"source_rows":rows}));
        if let Some(rank)=heads.rank_cache.take() {
            let mut rngs=documents.iter().filter(|document|!document.queries.is_empty()).map(|document|
                StdRng::seed_from_u64(refinement_rng::stream_seed(rng_seed,step,occurrence_offset+document.example,
                    &examples[document.example],7))).collect::<Vec<_>>();
            result.energy=result.energy+crate::guidance::energy_training_losses(&model.energy,config,rank.local_energy,&plan,&domains,&targets,rank.proposal,&mut rngs)?
                .sum()*(document_weight*config.train.energy_rank_weight);
        }
        phase("a5_pair_energy",device,||serde_json::json!({"source_rows":rows}));
        add_heads(&mut result,heads,document_weight);
        let mut gold=JointGoldHost::default();
        for document in &documents {joint_gold(&context,&targets,&JointSpans::new(),document,&observed,&mut gold);}
        add_joint_rounds(&mut result,&refinement,gold,logical_documents,horizon,first_round);
        phase("a5_pair_joint_nll",device,||serde_json::json!({"source_rows":rows,"joint_known_queries":result.joint_known_queries}));
        let loss_documents=documents.iter().map(|document|QueryLossDocument {row:document.row,queries:document.queries.clone(),
            pointer_alternatives:vec![std::array::from_fn(|_|Vec::new());document.queries.len()],pointer_weights:vec![[0.0;4];document.queries.len()],mentions:Vec::new()}).collect::<Vec<_>>();
        let mut rngs=document_rngs(examples,&documents,rng_seed,step,occurrence_offset,6);
        let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&targets,&loss_documents,&config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
        result.evidence=result.evidence+loss.evidence*(document_weight*config.train.denoiser.evidence_loss_weight);
        phase("a5_pair_batch_loss",device,||serde_json::json!({"source_rows":rows}));
    }
    }
    action_records.extend(state_records);
    let actions=dre_relations::refinement_action::loss_with_returns(&action_records,&trajectory_returns,&overhead_seconds,horizon,
        config.train.refinement_compute_weight,config.train.refinement_baseline_loss_weight,device);
    result.refinement_action=actions.policy*(document_weight*config.train.refinement_action_loss_weight);
    result.refinement_baseline=actions.baseline*(document_weight*config.train.refinement_action_loss_weight);
    result.refinement_compute=actions.compute;
    result.refinement_returns=actions.return_components;
    result.total=result.joint_nll.clone()+result.state_nll.clone()+result.evidence.clone()+result.pointer.clone()+result.mention.clone()+result.energy.clone()
        +result.boundary_pair.clone()+result.fact_output.clone()+result.duplicate_fact.clone()+result.same_entity.clone()
        +result.refinement_action.clone()+result.refinement_baseline.clone();
    phase("a5_objective_total",device,||serde_json::json!({"slots":result.slots}));
    Ok(result)
}


/// Allocation is diagnostic only: every policy return is charged the common physical-trajectory total.
/// PLAN §0.7 steps 5-6: replayable state-action draws and the 1:1 gold/sample centering mix. Only
/// relation targets exist before the rollout (source spans are matched afterwards), so gold
/// centers cover R in pair windows; span windows and unsupervised pairs center on draws.
#[allow(clippy::too_many_arguments)]
fn state_schedule(model:&RelationExtractor,examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    seed:u64,step:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    identity:Option<(&SourcePointerContext,&[[Option<dre_relations::pointer::PointerEndpoint>;4]])>,
    relations:Option<&RelationTargets>,device:&Device)->Option<dre_relations::state_circuit::StateSchedule> {
    use dre_relations::joint_circuit::{CircuitEvidence,CIRCUIT_FIELDS};
    model.denoiser.state_circuit.as_ref()?;
    let draws=refinement_rng::state_action_uniforms(examples,documents,plan,None,seed,step,occurrence_offset,
        first_round,end_round,identity,device);
    let gold=relations.map(|targets| {
        let (batch,slots)=(plan.batch(),plan.slots_per_row());
        let mut values=vec![0i64;batch*slots*CIRCUIT_FIELDS];let mut known=vec![false;batch*slots*CIRCUIT_FIELDS];
        let mut mode=vec![false;batch*slots];
        for document in documents {
            let gold_mode=refinement_rng::state_gold_episode(&examples[document.example],step,seed);
            for query in document.queries.clone() {
                let flat=document.row*slots+query;mode[flat]=gold_mode;
                // A label set is a union target; its first label is the deterministic center.
                if targets.relation_weight(flat)>0.0&&let Some(&label)=targets.labels(flat).first() {
                    values[flat*CIRCUIT_FIELDS]=label as i64;known[flat*CIRCUIT_FIELDS]=true;
                }
            }
        }
        (CircuitEvidence::from_host(values,known,batch,slots,device),
            Tensor::<2,Bool>::from_data(TensorData::new(mode,[batch,slots]),device))
    });
    Some(dre_relations::state_circuit::StateSchedule {action_uniforms:Some(draws),gold,
        full_probability:dre_relations::state_circuit::STATE_FULL_MASK_PROBABILITY})
}

fn add_document_overhead(costs:&mut BTreeMap<(usize,usize),f64>,documents:&[PackedDocument],provided_only:bool,seconds:f64) {
    let provided_count=if provided_only {documents.iter().filter(|document|document.provided).count()}else{0};
    let provided=provided_count>0;
    let count=if provided {provided_count}else{documents.len()};
    if count==0 {return;}
    let share=seconds/count as f64;
    // Empty supplied-bank work still ran; allocate it across physical owners rather than losing it.
    for document in documents.iter().filter(|document|!provided||document.provided) {
        *costs.entry((document.row,document.document)).or_default()+=share;
    }
}

fn gold_entity_metadata(example:&ProductionExample,row:usize,document:usize)->Vec<ProvidedEntity> {
    example.record.entities.iter().enumerate().zip(crate::guidance::record_facts(&example.record))
        .map(|((entity,metadata),facts)|ProvidedEntity {row,document,entity,id:facts.id.clone(),
            mentions:metadata.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),
            selected_alias:(0,0),facts:Some(facts)}).collect()
}

fn mention_endpoint_target(example:&ProductionExample,span:(usize,usize))->Option<bool> {
    match head_targets::entity_identity(&example.record,std::iter::once(span)) {
        head_targets::EntityIdentity::Known(identity)=>{
            let positive=example.record.relations.iter().any(|relation|relation.label!="NO_RELATION"
                &&(relation.subject==identity||relation.object==identity));
            if positive {Some(true)}else if example.record.source=="redocred" {Some(false)}else{None}
        },
        head_targets::EntityIdentity::Missing if example.record.source=="redocred"=>Some(false),
        head_targets::EntityIdentity::Missing|head_targets::EntityIdentity::Ambiguous=>None,
    }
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
    }).filter(|&(count,_)|count>0).collect::<Vec<_>>();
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

type SpanSupervision=(Vec<QuerySupervision>,JointSpans);
#[allow(clippy::too_many_arguments)]
fn span_targets(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],
    plan:&SlotPlan,context:&SourcePointerContext,refinement:&QueryRefinement,result:&mut JointObjective)
    ->Result<(Vec<QueryLossDocument>,SpanSupervision,learned_heads::BoundaryGoldSpans),String> {
    let mut supervision=vec![QuerySupervision::default();plan.batch()*plan.slots_per_row()];
    let mut joint_spans=JointSpans::new();let mut boundary=learned_heads::BoundaryGoldSpans::new();let mut losses=Vec::new();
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
        result.unavailable_span_gold+=matching.unavailable_gold;
        let mut alternatives=vec![std::array::from_fn(|_|Vec::new());document.queries.len()];let mut weights=vec![[0.0;4];document.queries.len()];
        for matched in matching.matches {
            let query=document.queries.start+matched.query;let target=&gold[matched.gold];
            supervision[document.row*plan.slots_per_row()+query]=QuerySupervision {labels:vec![target.label],evidence:Vec::new(),relation_weight:1.0};
            alternatives[matched.query]=[vec![matched.subject.start],vec![matched.subject.end],vec![matched.object.start],vec![matched.object.end]];
            weights[matched.query]=[1.0;4];
            for (role,spans) in [&target.subject,&target.object].into_iter().enumerate() {
                let raw=learned_heads::raw_gold_spans(context,document.row,spans);
                joint_spans.insert((document.row,query,role),spans.clone());boundary.insert((document.row,query,role),raw);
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
    Ok((losses,(supervision,joint_spans),boundary))
}


fn pair_documents(source:&[PackedDocument],plan:&SlotPlan)->Vec<PackedDocument> {
    source.iter().map(|document| {
        let row=&plan.rows()[document.row];let first=row.iter().position(|slot|slot.document==document.document).unwrap_or(0);
        let count=row.iter().filter(|slot|slot.document==document.document).count();
        PackedDocument {example:document.example,row:document.row,document:document.document,first_token:document.first_token,
            queries:first..first+count,provided:document.provided}
    }).collect()
}



fn pair_targets(config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    supplied:&[ProvidedEntity],result:&mut JointObjective)->RelationTargets {
    let mut supervision=vec![QuerySupervision::default();plan.batch()*plan.slots_per_row()];
    for document in documents {
        let example=&examples[document.example];let mut available=BTreeSet::new();
        let identities=supplied.iter().filter(|entity|entity.row==document.row&&entity.document==document.document).map(|entity|
            (entity.entity,if document.provided {Some(entity.entity)}else{
                head_targets::entity_identity(&example.record,std::iter::once(entity.selected_alias)).known()
            })).collect::<BTreeMap<_,_>>();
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
            result.supervised+=usize::from(weight>0.0);
        }
        let unavailable=example.record.relations.iter().filter(|relation|config.ontology.labels.iter().position(|label|label==&relation.label)
            .is_some_and(|label|!available.contains(&(relation.subject,relation.object,label)))).count();
        if document.provided {result.unavailable_provided_bank_gold+=unavailable;}
        else {result.unavailable_predicted_bank_gold+=unavailable;}
    }
    RelationTargets::from_queries(plan,&supervision,config.ontology.labels.len(),config.no_relation_label())
}

fn add_heads(result:&mut JointObjective,heads:learned_heads::LearnedHeadObjective,weight:f64) {
    result.boundary_pair=result.boundary_pair.clone()+heads.boundary*weight;result.fact_output=result.fact_output.clone()+heads.fact*weight;
    result.fact_output_soft_f1=result.fact_output_soft_f1.clone()+heads.fact_soft_f1*weight;
    result.duplicate_fact=result.duplicate_fact.clone()+heads.duplicate*weight;
    for index in 0..4 {result.head_known[index]+=heads.known[index];result.head_positive[index]+=heads.positive[index];}
    result.supervised+=heads.known.iter().sum::<usize>();
}


#[cfg(test)]
#[path="production_mentions_first_tests.rs"]
mod tests;
