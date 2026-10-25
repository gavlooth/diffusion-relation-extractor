//! One physical-mode learned-head objective; metadata loops never create per-document neural graphs.
use super::*;
use dre_relations::boundary_pair::{BoundaryCandidates,BoundaryGold,BoundaryOwner,BoundaryRole,BoundarySourceProjection,BoundaryTargets};
use dre_relations::learned_output::{DocumentRoundReduction,KnownBinaryTargets,LearnedOutputDropout,output_row_dropout};
use dre_relations::duplicate_fact::{GoldTriple as DuplicateIdentity,duplicate_targets};
use dre_relations::same_entity::{LinkTarget,link_targets};
use super::head_targets::{GoldTriple,RawSpan,entity_identity,fact_target};

pub(super) type BoundaryGoldSpans=BTreeMap<(usize,usize,usize),Vec<RawSpan>>;
pub(super) type OmittedGold=BTreeMap<(usize,usize),BTreeSet<GoldTriple>>;

#[derive(Clone,Copy)]
pub(super) struct LearnedHeadInputs<'a> {
    pub model:&'a RelationExtractor,pub config:&'a RelationExtractorConfig,
    pub plan:&'a SlotPlan,pub pairs:&'a dre_relations::PairFeatures,
    pub context:&'a SourcePointerContext,pub refinement:&'a dre_relations::training::query_chain::QueryRefinement,
    pub examples:&'a[ProductionExample],pub documents:&'a[PackedDocument],
    pub source_documents:&'a[SourcePointerDocument<'a>],pub boundary_gold:&'a BoundaryGoldSpans,pub omitted_gold:&'a OmittedGold,
    pub provided:bool,pub profile_context:profile::Context,
}

pub(super) struct LearnedHeadObjective {
    pub boundary:Tensor<1>,pub fact:Tensor<1>,pub duplicate:Tensor<1>,pub entity:Tensor<1>,
    /// Detached, unweighted `1 - soft-F1` from the same Fact loss evaluation as `fact`.
    pub fact_soft_f1:Tensor<1>,
    pub known:[usize;4],pub positive:[usize;4],
    pub rank_cache:Option<EnergyRankCache>,
}

pub(super) struct EnergyRankCache {
    pub local_energy:Tensor<3>,pub proposal:Tensor<3>,
}

/// Candidate/query features remain per round; invariant source features share one graph.
struct SpanBoundaryHeads {
    candidates:Vec<BoundaryCandidates>,targets:Vec<BoundaryTargets>,source:Option<BoundarySourceProjection>,
    owners:Vec<(usize,usize,usize)>,weights:Vec<f32>,
}

fn prepare_span_boundaries(inputs:LearnedHeadInputs<'_>)->Result<SpanBoundaryHeads,String> {
    let scorer=&inputs.model.boundary_pair_scorer;let device=inputs.context.h_final.device();
    let mut candidates=Vec::with_capacity(inputs.refinement.rounds.len());
    let mut targets=Vec::with_capacity(inputs.refinement.rounds.len());
    let mut owners=Vec::new();let mut known_weights=Vec::new();
    // Candidates retain raw context handles and masks, not per-round padded or interior source copies.
    for (round,terminal) in inputs.refinement.rounds.iter().enumerate() {
        let candidate_profile=profile::begin("boundary_pair_candidates",inputs.profile_context);
        let candidate=scorer.candidates(&inputs.model.denoiser.pointer_head,inputs.context,&terminal.pointers,
            &terminal.output,terminal.conditional_tokens(),Some(&terminal.commit));
        profile::finish_host(candidate_profile);
        head_phase("heads_boundary_candidates",&device,Some(round),||serde_json::json!({"owners":candidate.owners.len(),
            "scored_roles":candidate.scored_roles.len(),"token_probabilities":candidate.token_probabilities[0].dims()}));
        let (gold,weights)=boundary_labels(&candidate.owners,inputs.boundary_gold,false);
        let target=BoundaryTargets::new(&candidate,&gold,&weights,&device)?;
        for (&full,&known) in candidate.scored_roles.iter().zip(&target.score_gradients) {
            if known {let owner=candidate.owners[full];owners.push((round,owner.row,owner.document));known_weights.push(weights[full]);}
        }
        targets.push(target);
        candidates.push(candidate);
    }
    let source=scorer.prepare_source_projection(&candidates,targets.iter().any(|target|target.count>0));
    Ok(SpanBoundaryHeads {candidates,targets,source,owners,weights:known_weights})
}

fn binary_targets(values:impl IntoIterator<Item=Option<bool>>)->KnownBinaryTargets {
    let (labels,weights)=values.into_iter().map(|value|match value {
        Some(value)=>(f32::from(value),1.0),None=>(0.0,0.0),
    }).unzip();
    KnownBinaryTargets {labels,weights}
}
fn binary_counts(targets:&KnownBinaryTargets)->(usize,usize) {
    targets.labels.iter().zip(&targets.weights).fold((0,0),|(known,positive),(&label,&weight)| {
        (known+usize::from(weight>0.0),positive+usize::from(weight>0.0&&label==1.0))
    })
}

fn known_mention(examples:&[ProductionExample],documents:&BTreeMap<(usize,usize),usize>,
    mention:&dre_relations::same_entity::LinkMention)->bool {
    let example=documents[&(mention.row,mention.document)];
    entity_identity(&examples[example].record,std::iter::once((mention.byte_start,mention.byte_end))).known().is_some()
}

pub(super) fn raw_gold_spans(context:&SourcePointerContext,row:usize,spans:&[SpanTarget])->Vec<RawSpan> {
    spans.iter().filter_map(|span|Some((context.raw_offset(row,span.start)?,context.raw_offset(row,span.end)?)))
        .filter(|&(start,end)|start<end).collect::<BTreeSet<_>>().into_iter().collect()
}

pub(super) fn omitted_identities(identities:&[GoldTriple],gold:&[QueryGold],matching:&QueryMatching)->BTreeSet<GoldTriple> {
    if matching.overflow_gold==0 {return BTreeSet::new();}
    let matched=matching.matches.iter().map(|matched|matched.gold).collect::<BTreeSet<_>>();
    identities.iter().zip(gold).enumerate().filter_map(|(index,(identity,gold))| {
        (!matched.contains(&index)&&!gold.subject.is_empty()&&!gold.object.is_empty()).then_some(*identity)
    }).collect()
}

fn boundary_labels(owners:&[BoundaryOwner],gold:&BoundaryGoldSpans,provided:bool)->(Vec<BoundaryGold>,Vec<f32>) {
    let labels=owners.iter().map(|owner| {
        let role=match owner.role {BoundaryRole::Subject=>0,BoundaryRole::Object=>1};
        match gold.get(&(owner.row,owner.query,role)) {
            Some(spans) if !provided=>BoundaryGold::Spans(spans.clone()),_=>BoundaryGold::Unknown,
        }
    }).collect::<Vec<_>>();
    let weights=labels.iter().map(|label|if matches!(label,BoundaryGold::Spans(_)) {1.0}else{0.0}).collect();
    (labels,weights)
}

/// Score only after the complete dependent rollout, using compact live document/round segments.
pub(super) fn mentions_first_objective(inputs:LearnedHeadInputs<'_>,supplied:Option<&[crate::learned_output::ProvidedEntity]>)
    ->Result<LearnedHeadObjective,String> {
    let device=inputs.context.values.device();
    let mut total=LearnedHeadObjective {boundary:Tensor::zeros([1],&device),fact:Tensor::zeros([1],&device),
        duplicate:Tensor::zeros([1],&device),entity:Tensor::zeros([1],&device),fact_soft_f1:Tensor::zeros([1],&device),
        known:[0;4],positive:[0;4],rank_cache:None};
    let first=inputs.refinement.rounds.first().ok_or("A5 head chain has no rounds")?;
    if !inputs.provided {
        let heads=prepare_span_boundaries(inputs)?;
        let reduction=DocumentRoundReduction::new(&heads.owners,&heads.weights,&device);
        let forward_profile=profile::begin("boundary_pair_forward",inputs.profile_context);
        let logits=inputs.model.boundary_pair_scorer.supervised_round_logits(&heads.candidates,&heads.targets,heads.source.as_ref());
        profile::finish(forward_profile,|buffers|buffers.push(logits.clone()));
        total.boundary=reduction.mean_sum(BoundaryTargets::round_row_losses(&heads.targets,logits));
        total.known[0]=heads.weights.len();total.positive[0]=heads.weights.len();
        head_phase("heads_boundary_loss",&device,None,||serde_json::json!({"supervised":heads.weights.len(),
            "retained_rounds":heads.targets.len()}));
        return Ok(total);
    }
    let document_examples=inputs.documents.iter().map(|document|((document.row,document.document),document.example)).collect::<BTreeMap<_,_>>();
    let select_mention=|mention:&dre_relations::same_entity::LinkMention|known_mention(inputs.examples,&document_examples,mention);
    let chain=crate::learned_output::prepare_pair_chain(inputs.model,inputs.config,inputs.plan,inputs.pairs,inputs.context,
        &first.output,&first.pointers,&first.supplied,inputs.source_documents,
        supplied.ok_or("A5 pair chain is missing its supplied bank")?,Some(&select_mention))?;
    let known_fact=|row:&crate::learned_output::FactRow| {
        let example=document_examples[&(row.row,row.document)];
        fact_target(&inputs.examples[example].record,inputs.config,row.positive_label,row.subject_span,row.object_span,
            inputs.omitted_gold.get(&(row.row,row.document))).gold.is_some()
    };
    let mut fact_features=Vec::new();let mut fact_targets=KnownBinaryTargets::default();let mut fact_owners=Vec::new();let mut fact_draws=Vec::new();
    let mut duplicate_base=Vec::new();let mut duplicate_left=Vec::new();let mut duplicate_right=Vec::new();let mut duplicate_geometry=Vec::new();
    let mut duplicate_labels=KnownBinaryTargets::default();let mut duplicate_owners=Vec::new();let mut duplicate_draws=Vec::new();let mut base_rows=0usize;
    for (round,terminal) in inputs.refinement.rounds.iter().enumerate() {
        let prepare_profile=profile::begin("learned_head_feature_prepare",inputs.profile_context);
        let prepared=crate::learned_output::prepare_pair_round(inputs.model,inputs.config,inputs.plan,inputs.pairs,inputs.context,
            &terminal.output,&terminal.circuit,Some(&known_fact),&terminal.commit,&chain)?;
        profile::finish(prepare_profile,|buffers| {
            buffers.push(prepared.fact.query_hidden.clone());buffers.push(prepared.fact.relation_probabilities.clone());
            buffers.push(prepared.duplicate_base.clone());
        });
        // Publish the round's features before constructing all fact/duplicate labels.
        dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing learned-head features: {error:?}"))?;
        let facts=prepared.fact_rows.iter().map(|row| {
            let example=document_examples[&(row.row,row.document)];
            fact_target(&inputs.examples[example].record,inputs.config,row.positive_label,row.subject_span,row.object_span,
                inputs.omitted_gold.get(&(row.row,row.document)))
        }).collect::<Vec<_>>();
        let targets=binary_targets(facts.iter().map(|target|target.value));
        let (known,positive)=binary_counts(&targets);total.known[1]+=known;total.positive[1]+=positive;
        if known>0 {
            let selected=targets.prepare(&device);
            let features=match selected.indices {Some(indices)=>prepared.fact.select(indices),None=>prepared.fact.clone()};
            fact_features.push(inputs.model.fact_output_decider.prepare_features(&features));
            for (row,(&label,&weight)) in prepared.fact_rows.iter().zip(targets.labels.iter().zip(&targets.weights)) {
                if weight>0.0 {fact_targets.labels.push(label);fact_targets.weights.push(weight);fact_owners.push((round,row.row,row.document));}
            }
            fact_draws.push(output_row_dropout(&inputs.model.fact_output_decider.mlp,&inputs.model.fact_output_decider.output,known,&device));
        }
        let identities=facts.iter().zip(&prepared.fact_rows).map(|(target,row)|target.gold.map(|gold|DuplicateIdentity {
            document:document_examples[&(row.row,row.document)],subject:gold.subject,object:gold.object,relation:gold.label,
        })).collect::<Vec<_>>();
        let targets=duplicate_targets(&identities,&prepared.duplicate_pairs);
        let (known,positive)=binary_counts(&targets);total.known[2]+=known;total.positive[2]+=positive;
        if known>0 {
            let selected=targets.prepare(&device);
            let offset=i32::try_from(base_rows).expect("retained duplicate base exceeds index representation");
            let pick=|tensor:Tensor<1,Int>|match &selected.indices {Some(indices)=>tensor.select(0,indices.clone()),None=>tensor};
            duplicate_left.push(pick(prepared.duplicate_left).add_scalar(offset));
            duplicate_right.push(pick(prepared.duplicate_right).add_scalar(offset));
            duplicate_geometry.push(match selected.indices {Some(indices)=>prepared.duplicate_geometry.select(0,indices),None=>prepared.duplicate_geometry});
            base_rows+=prepared.duplicate_base.dims()[0];duplicate_base.push(prepared.duplicate_base);
            for (&(left,_),(&label,&weight)) in prepared.duplicate_pairs.iter().zip(targets.labels.iter().zip(&targets.weights)) {
                if weight>0.0 {let row=&prepared.fact_rows[left];duplicate_labels.labels.push(label);duplicate_labels.weights.push(weight);
                    duplicate_owners.push((round,row.row,row.document));}
            }
            duplicate_draws.push(output_row_dropout(&inputs.model.duplicate_fact_detector.mlp,&inputs.model.duplicate_fact_detector.output,known,&device));
        }
        // Fixed pair-chain local projection is shared, but ranking uses only the final call's proposal.
        if round+1==inputs.refinement.rounds.len()&&inputs.config.guidance.energy_enabled&&inputs.config.train.energy_rank_weight>0.0 {
            total.rank_cache=Some(EnergyRankCache {local_energy:prepared.full_local_energy,proposal:prepared.full_relation_probabilities});
        }
        head_phase("heads_prepare_batch",&device,Some(round),||serde_json::json!({"fact_rows":prepared.fact_rows.len(),
            "duplicate_pairs":prepared.duplicate_pairs.len(),"fact_known":total.known[1],"duplicate_known":total.known[2]}));
    }
    if !fact_features.is_empty() {
        let targets=fact_targets.prepare(&device);
        let reduction=DocumentRoundReduction::new(&fact_owners,&fact_targets.weights,&device);
        let forward_profile=profile::begin("fact_output_forward_loss",inputs.profile_context);
        let logits=inputs.model.fact_output_decider.forward_rounds(fact_features,&LearnedOutputDropout::cat(fact_draws));
        let loss=targets.document_round_bce_soft_f1(logits,&reduction);
        total.fact=loss.total;total.fact_soft_f1=loss.soft_f1.inner().autodiff();
        profile::finish(forward_profile,|buffers|buffers.push(total.fact.clone()));
    }
    if !duplicate_base.is_empty() {
        assert!(base_rows<=i32::MAX as usize,"retained duplicate base exceeds index representation");
        let targets=duplicate_labels.prepare(&device);
        let reduction=DocumentRoundReduction::new(&duplicate_owners,&duplicate_labels.weights,&device);
        let forward_profile=profile::begin("duplicate_fact_forward_loss",inputs.profile_context);
        let logits=inputs.model.duplicate_fact_detector.forward_with_dropout(Tensor::cat(duplicate_base,0),Tensor::cat(duplicate_left,0),
            Tensor::cat(duplicate_right,0),Tensor::cat(duplicate_geometry,0),&LearnedOutputDropout::cat(duplicate_draws));
        total.duplicate=targets.document_round_bce(logits,&reduction);
        profile::finish(forward_profile,|buffers|buffers.push(total.duplicate.clone()));
    }
    Ok(total)
}

pub(super) fn objective(inputs:LearnedHeadInputs<'_>)->Result<LearnedHeadObjective,String> {
    let LearnedHeadInputs {model,config,plan,pairs,context,refinement,examples,documents,source_documents,
        boundary_gold,omitted_gold,provided,profile_context}=inputs;
    let device=context.h_final.device();let a5_round=None;
    let terminal=&refinement.rounds[refinement.rounds.len()-1];let commit=&refinement.commit;let last=&terminal.output;
    let fresh_candidates={
        let candidate_profile=profile::begin("boundary_pair_candidates",profile_context);
        let candidate=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,context,&terminal.pointers,last,
            terminal.conditional_tokens(),Some(commit));
        profile::finish_host(candidate_profile);
        head_phase("heads_boundary_candidates",&device,a5_round,||serde_json::json!({"owners":candidate.owners.len(),
            "scored_roles":candidate.scored_roles.len(),"token_probabilities":candidate.token_probabilities[0].dims()}));
        candidate
    };
    let candidates=&fresh_candidates;
    let (gold,weights)=boundary_labels(&candidates.owners,boundary_gold,provided);
    let boundary_targets=BoundaryTargets::new(candidates,&gold,&weights,&device)?;
    let boundary_profile=profile::begin("boundary_pair_forward",profile::Context {
        queries:Some(candidates.scored_roles.len()),supervised:Some(boundary_targets.count),..profile_context});
    let boundary=if candidates.scored_roles.is_empty() {candidates.fixed_output()}else {
        model.boundary_pair_scorer.forward(candidates,&boundary_targets.score_gradients)
    };
    profile::finish(boundary_profile,|buffers| {
        buffers.push(boundary.logits.clone());buffers.push(boundary.selected_span_features.clone());
    });
    head_phase("heads_boundary_forward",&device,a5_round,||serde_json::json!({"logits":boundary.logits.dims(),
        "selected_span_features":boundary.selected_span_features.dims()}));
    let boundary_profile=profile::begin("boundary_pair_loss",profile::Context {supervised:Some(boundary_targets.count),..profile_context});
    let boundary_loss=if boundary_targets.count==0 {Tensor::zeros([1],&device)}else{boundary_targets.loss(&boundary)};
    profile::finish(boundary_profile,|buffers|buffers.push(boundary_loss.clone()));
    head_phase("heads_boundary_loss",&device,a5_round,||serde_json::json!({"supervised":boundary_targets.count}));
    // Boundary scoring/loss can overlap supplied-bank and decoded-head metadata.
    dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing boundary-head work: {error:?}"))?;

    let document_examples=documents.iter().map(|document|((document.row,document.document),document.example)).collect::<BTreeMap<_,_>>();
    let supplied=provided.then(|| {
        documents.iter().filter(|document|document.provided).flat_map(|document| {
            let example=&examples[document.example];let facts=crate::guidance::record_facts(&example.record);
            example.record.entities.iter().enumerate().map(|(entity,record)|crate::learned_output::ProvidedEntity {
                row:document.row,document:document.document,entity,id:format!("e{entity}"),
                mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),
                facts:Some(facts[entity].clone()),
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>()
    });
    let known_fact=|row:&crate::learned_output::FactRow| {
        let example=document_examples[&(row.row,row.document)];
        fact_target(&examples[example].record,config,row.positive_label,row.subject_span,row.object_span,
            omitted_gold.get(&(row.row,row.document))).gold.is_some()
    };
    let prepare_profile=profile::begin("learned_head_feature_prepare",profile_context);
    let select_mention=|mention:&dre_relations::same_entity::LinkMention|known_mention(examples,&document_examples,mention);
    let selection=crate::learned_output::HeadPairSelection {mention:&select_mention,fact:&known_fact};
    let prepared=crate::learned_output::prepare_head_batch(model,config,plan,pairs,context,last,&terminal.circuit,&terminal.supplied,candidates,&boundary,
        source_documents,supplied.as_deref(),Some(&selection),Some(commit))?;
    profile::finish(prepare_profile,|buffers| {
        buffers.push(prepared.fact.query_hidden.clone());buffers.push(prepared.fact.relation_probabilities.clone());
        buffers.push(prepared.fact.local_energy.clone());buffers.push(prepared.fact.energy_terms.clone());
        buffers.push(prepared.duplicate_base.clone());
    });
    head_phase("heads_prepare_batch",&device,a5_round,||serde_json::json!({"fact_rows":prepared.fact_rows.len(),
        "duplicate_pairs":prepared.duplicate_pairs.len(),"link_pairs":prepared.link_batch.pair_count(),
        "link_mentions":prepared.link_batch.mentions().len()}));
    let facts=prepared.fact_rows.iter().map(|row| {
        let example=document_examples[&(row.row,row.document)];
        fact_target(&examples[example].record,config,row.positive_label,row.subject_span,row.object_span,
            omitted_gold.get(&(row.row,row.document)))
    }).collect::<Vec<_>>();
    let fact_targets=binary_targets(facts.iter().map(|target|target.value));
    let (fact_known,fact_positive)=binary_counts(&fact_targets);
    let fact_profile=profile::begin("fact_output_forward_loss",profile::Context {queries:Some(facts.len()),supervised:Some(fact_known),..profile_context});
    let (fact_loss,fact_soft_f1)=if fact_known==0 {
        (Tensor::zeros([1],&device),Tensor::zeros([1],&device))
    }else{
        let loss=model.fact_output_decider.loss(&prepared.fact,&fact_targets);
        (loss.total,loss.soft_f1.inner().autodiff())
    };
    profile::finish(fact_profile,|buffers|buffers.push(fact_loss.clone()));
    head_phase("heads_fact_output",&device,a5_round,||serde_json::json!({"fact_known":fact_known}));

    let duplicate_identities=facts.iter().zip(&prepared.fact_rows).map(|(target,row)|target.gold.map(|gold|DuplicateIdentity {
        document:document_examples[&(row.row,row.document)],subject:gold.subject,object:gold.object,relation:gold.label,
    })).collect::<Vec<_>>();
    let duplicate_targets=duplicate_targets(&duplicate_identities,&prepared.duplicate_pairs);
    let (duplicate_known,duplicate_positive)=binary_counts(&duplicate_targets);
    let duplicate_profile=profile::begin("duplicate_fact_forward_loss",profile::Context {
        pairs:Some(prepared.duplicate_pairs.len()),supervised:Some(duplicate_known),..profile_context});
    let duplicate_loss=if duplicate_known==0 {Tensor::zeros([1],&device)}else {
        model.duplicate_fact_detector.loss(prepared.duplicate_base,prepared.duplicate_left,prepared.duplicate_right,
            prepared.duplicate_geometry,&duplicate_targets)
    };
    profile::finish(duplicate_profile,|buffers|buffers.push(duplicate_loss.clone()));
    head_phase("heads_duplicate_fact",&device,a5_round,||serde_json::json!({"duplicate_known":duplicate_known}));

    let identities=prepared.link_batch.mentions().iter().map(|mention| {
        let example=document_examples[&(mention.row,mention.document)];
        entity_identity(&examples[example].record,std::iter::once((mention.byte_start,mention.byte_end))).known()
    }).collect::<Vec<_>>();
    let entity_targets=link_targets(&prepared.link_batch,&identities);
    let entity_known=entity_targets.iter().filter(|target|!matches!(target,LinkTarget::Unknown)).count();
    let entity_positive=entity_targets.iter().filter(|target|matches!(target,LinkTarget::Same)).count();
    let entity_profile=profile::begin("same_entity_forward_loss",profile::Context {
        pairs:Some(prepared.link_batch.pair_count()),supervised:Some(entity_known),..profile_context});
    let entity_loss=if entity_known==0 {Tensor::zeros([1],&device)}else {
        model.same_entity_linker.training_loss(context.h_final.clone(),&prepared.link_batch,None,&entity_targets).loss
    };
    profile::finish(entity_profile,|buffers|buffers.push(entity_loss.clone()));
    head_phase("heads_same_entity",&device,a5_round,||serde_json::json!({"entity_known":entity_known}));
    let rank_cache=if provided&&config.guidance.energy_enabled&&config.train.energy_rank_weight>0.0 {
        let local_energy=if candidates.scored_roles.is_empty() {prepared.full_local_energy}else {
            // Decoded feature contexts and supplied-pair ranking contexts are different tasks.
            // Keep every original ranking label attached to its original supplied entity pair.
            let projection_profile=profile::begin("original_provided_rank_projection",profile_context);
            let original_pairs=pairs.pairs.clone().cast(burn::tensor::DType::F32);
            let [batch,slots,hidden]=original_pairs.dims();
            let original_pairs=if plan.slot_count()==batch*slots {original_pairs}else {
                let missing=plan.rows().iter().flat_map(|row|(0..slots).map(move |slot|slot>=row.len())).collect::<Vec<_>>();
                let missing=Tensor::<3,Bool>::from_data(TensorData::new(missing,[batch,slots,1]),&device);
                original_pairs.mask_fill(missing.expand([batch,slots,hidden]),0.0)
            };
            let local=model.energy.local.forward(original_pairs);
            profile::finish(projection_profile,|buffers|buffers.push(local.clone()));local
        };
        Some(EnergyRankCache {local_energy,proposal:prepared.full_relation_probabilities})
    } else {None};
    head_phase("heads_energy_rank_cache",&device,a5_round,||serde_json::json!({}));
    Ok(LearnedHeadObjective {boundary:boundary_loss,fact:fact_loss,fact_soft_f1,duplicate:duplicate_loss,entity:entity_loss,rank_cache,
        known:[boundary_targets.count,fact_known,duplicate_known,entity_known],
        positive:[boundary_targets.count,fact_positive,duplicate_positive,entity_positive]})
}

/// Opt-in memory telemetry (`DRE_MEMORY_PHASES=1`); `details` is evaluated only when enabled.
fn head_phase(name:&str,device:&Device,round:Option<usize>,details:impl FnOnce()->serde_json::Value) {
    dre_core::profile::memory_phase(name,device,||{let mut value=details();value["a5_round_index"]=serde_json::json!(round);value.to_string()});
}


pub(super) fn normalize_binary_documents(targets:&mut KnownBinaryTargets,owners:&[(usize,usize)])->usize {
    assert_eq!(targets.weights.len(),owners.len());
    let mut mass=BTreeMap::<(usize,usize),f32>::new();
    for (&owner,&weight) in owners.iter().zip(&targets.weights) {if weight>0.0 {*mass.entry(owner).or_default()+=weight;}}
    for (owner,weight) in owners.iter().zip(&mut targets.weights) {if *weight>0.0 {*weight/=mass[owner];}}
    mass.len()
}


#[cfg(test)]
#[path="production_learned_heads_tests.rs"]
mod tests;
