//! One physical-mode learned-head objective; metadata loops never create per-document neural graphs.
use super::*;
use dre_relations::boundary_pair::{BoundaryGold,BoundaryOwner,BoundaryRole,BoundaryTargets};
use dre_relations::learned_output::KnownBinaryTargets;
use dre_relations::duplicate_fact::{GoldTriple as DuplicateIdentity,duplicate_targets};
use dre_relations::same_entity::{LinkTarget,link_targets};
use super::head_targets::{GoldTriple,RawSpan,entity_identity,fact_target};

pub(super) type BoundaryGoldSpans=BTreeMap<(usize,usize,usize),Vec<RawSpan>>;
pub(super) type OmittedGold=BTreeMap<(usize,usize),BTreeSet<GoldTriple>>;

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

pub(super) fn objective(inputs:LearnedHeadInputs<'_>)->Result<LearnedHeadObjective,String> {
    let LearnedHeadInputs {model,config,plan,pairs,context,refinement,examples,documents,source_documents,
        boundary_gold,omitted_gold,provided,profile_context}=inputs;
    let device=context.h_final.device();
    let terminal=refinement.rounds.last().expect("eight refinement rounds");
    let last=&terminal.output;
    let candidate_profile=profile::begin("boundary_pair_candidates",profile_context);
    let candidates=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,context,&terminal.pointers,last,
        &terminal.conditional_tokens,Some(&refinement.retained));
    profile::finish_host(candidate_profile);
    let (gold,weights)=boundary_labels(&candidates.owners,boundary_gold,provided);
    let boundary_targets=BoundaryTargets::new(&candidates,&gold,&weights,&device)?;
    let boundary_profile=profile::begin("boundary_pair_forward",profile::Context {
        queries:Some(candidates.scored_roles.len()),supervised:Some(boundary_targets.count),..profile_context});
    let boundary=if candidates.scored_roles.is_empty() {candidates.fixed_output()}else {
        model.boundary_pair_scorer.forward(&candidates,&boundary_targets.score_gradients)
    };
    profile::finish(boundary_profile,|buffers| {
        buffers.push(boundary.logits.clone());buffers.push(boundary.selected_span_features.clone());
    });
    let boundary_profile=profile::begin("boundary_pair_loss",profile::Context {supervised:Some(boundary_targets.count),..profile_context});
    let boundary_loss=if boundary_targets.count==0 {Tensor::zeros([1],&device)}else{boundary_targets.loss(&boundary)};
    profile::finish(boundary_profile,|buffers|buffers.push(boundary_loss.clone()));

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
    let known_mention=|mention:&dre_relations::same_entity::LinkMention| {
        let example=document_examples[&(mention.row,mention.document)];
        entity_identity(&examples[example].record,std::iter::once((mention.byte_start,mention.byte_end))).known().is_some()
    };
    let known_fact=|row:&crate::learned_output::FactRow| {
        let example=document_examples[&(row.row,row.document)];
        fact_target(&examples[example].record,config,row.positive_label,row.subject_span,row.object_span,
            omitted_gold.get(&(row.row,row.document))).gold.is_some()
    };
    let selection=crate::learned_output::HeadPairSelection {mention:&known_mention,fact:&known_fact};
    let prepare_profile=profile::begin("learned_head_feature_prepare",profile_context);
    let prepared=crate::learned_output::prepare_head_batch(model,config,plan,pairs,context,last,&terminal.circuit,&terminal.supplied,&candidates,&boundary,
        source_documents,supplied.as_deref(),Some(&selection),Some(&refinement.retained))?;
    profile::finish(prepare_profile,|buffers| {
        buffers.push(prepared.fact.query_hidden.clone());buffers.push(prepared.fact.relation_probabilities.clone());
        buffers.push(prepared.fact.local_energy.clone());buffers.push(prepared.fact.energy_terms.clone());
        buffers.push(prepared.duplicate_base.clone());
    });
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
    Ok(LearnedHeadObjective {boundary:boundary_loss,fact:fact_loss,fact_soft_f1,duplicate:duplicate_loss,entity:entity_loss,rank_cache,
        known:[boundary_targets.count,fact_known,duplicate_known,entity_known],
        positive:[boundary_targets.count,fact_positive,duplicate_positive,entity_positive]})
}

#[cfg(test)]
#[path="production_learned_heads_tests.rs"]
mod tests;
