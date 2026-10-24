//! One physical-mode learned-head objective; metadata loops never create per-document neural graphs.
use super::*;
use dre_relations::boundary_pair::{BoundaryCandidates,BoundaryGold,BoundaryOwner,BoundaryRole,BoundarySourceProjection,BoundaryTargets};
use dre_relations::learned_output::{KnownBinaryTargets,DocumentReduction};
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

struct DocumentLosses {documents:Vec<(usize,usize)>,losses:Tensor<1>}
impl DocumentLosses {
    fn empty(device:&Device)->Self {Self {documents:Vec::new(),losses:Tensor::zeros([0],device)}}
}

pub(super) struct LearnedHeadObjective {
    pub boundary:Tensor<1>,pub fact:Tensor<1>,pub duplicate:Tensor<1>,pub entity:Tensor<1>,
    /// Detached, unweighted `1 - soft-F1` from the same Fact loss evaluation as `fact`.
    pub fact_soft_f1:Tensor<1>,
    pub known:[usize;4],pub positive:[usize;4],
    pub rank_cache:Option<EnergyRankCache>,
    pub final_boundary_snapshot:Option<std::sync::Arc<dre_relations::boundary_pair::BoundaryCommitSnapshot>>,
    document_losses:Option<[DocumentLosses;4]>,
}

pub(super) struct EnergyRankCache {
    pub local_energy:Tensor<3>,pub proposal:Tensor<3>,
}

/// Candidate/query features remain per round; invariant source features share one graph.
struct SpanBoundaryHeads {
    candidates:Vec<BoundaryCandidates>,targets:Vec<BoundaryTargets>,source:Option<BoundarySourceProjection>,
}

fn prepare_span_boundaries(inputs:LearnedHeadInputs<'_>)->Result<SpanBoundaryHeads,String> {
    let scorer=&inputs.model.boundary_pair_scorer;let device=inputs.context.h_final.device();
    let mut candidates=Vec::with_capacity(inputs.refinement.rounds.len());
    let mut targets=Vec::with_capacity(inputs.refinement.rounds.len());
    // Candidates retain raw context handles and masks, not per-round padded or interior source copies.
    for (round,terminal) in inputs.refinement.rounds.iter().enumerate() {
        let candidate_profile=profile::begin("boundary_pair_candidates",inputs.profile_context);
        let candidate=scorer.candidates_unobserved(&inputs.model.denoiser.pointer_head,inputs.context,&terminal.pointers,
            &terminal.output,terminal.conditional_tokens(),Some(&terminal.commit));
        profile::finish_host(candidate_profile);
        head_phase("heads_boundary_candidates",&device,Some(round),||serde_json::json!({"owners":candidate.owners.len(),
            "scored_roles":candidate.scored_roles.len(),"token_probabilities":candidate.token_probabilities[0].dims()}));
        let (gold,weights)=boundary_labels(&candidate.owners,inputs.boundary_gold,false);
        targets.push(BoundaryTargets::new(&candidate,&gold,&weights,&device)?);
        candidates.push(candidate);
    }
    let source=scorer.prepare_source_projection(&candidates,targets.iter().any(|target|target.count>0));
    Ok(SpanBoundaryHeads {candidates,targets,source})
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

pub(super) fn objective(inputs:LearnedHeadInputs<'_>)->Result<LearnedHeadObjective,String> {
    objective_impl(inputs,None,None,None)
}

/// Average only the heads applicable to this A5 layout over its actual live calls.
pub(super) fn mentions_first_objective(inputs:LearnedHeadInputs<'_>,supplied:Option<&[crate::learned_output::ProvidedEntity]>)
    ->Result<LearnedHeadObjective,String> {
    let device=inputs.context.values.device();
    let mut total=LearnedHeadObjective {boundary:Tensor::zeros([1],&device),fact:Tensor::zeros([1],&device),
        duplicate:Tensor::zeros([1],&device),entity:Tensor::zeros([1],&device),fact_soft_f1:Tensor::zeros([1],&device),
        known:[0;4],positive:[0;4],rank_cache:None,document_losses:None,final_boundary_snapshot:None};
    let mut by_document:[Vec<DocumentLosses>;4]=std::array::from_fn(|_|Vec::new());
    let pair_chain=if inputs.provided{
        let first=inputs.refinement.rounds.first().ok_or("A5 pair chain has no rounds")?;
        let document_examples=inputs.documents.iter().map(|document|((document.row,document.document),document.example)).collect::<BTreeMap<_,_>>();
        let select_mention=|mention:&dre_relations::same_entity::LinkMention|known_mention(inputs.examples,&document_examples,mention);
        Some(crate::learned_output::prepare_pair_chain(inputs.model,inputs.config,inputs.plan,inputs.pairs,inputs.context,
            &first.output,&first.pointers,&first.supplied,inputs.source_documents,
            supplied.ok_or("A5 pair chain is missing its supplied bank")?,Some(&select_mention))?)
    }else{None};
    let span_boundaries=if inputs.provided {None}else{Some(prepare_span_boundaries(inputs)?)};
    total.final_boundary_snapshot=span_boundaries.as_ref().and_then(|heads|heads.candidates.last())
        .and_then(BoundaryCandidates::commit_snapshot).cloned();
    for round in 0..inputs.refinement.rounds.len() {
        let loss=objective_impl(inputs,Some(round),pair_chain.as_ref(),span_boundaries.as_ref())?;
        for (aggregate,documents) in by_document.iter_mut().zip(loss.document_losses.expect("A5 document losses")) {
            if !documents.documents.is_empty() {aggregate.push(documents);}
        }
        total.rank_cache=loss.rank_cache;
        for index in 0..4 {total.known[index]+=loss.known[index];total.positive[index]+=loss.positive[index];}
    }
    let [boundary,fact,duplicate,soft_f1]=by_document.map(|rounds|mean_document_rounds(rounds,&device));
    total.boundary=boundary;total.fact=fact;total.duplicate=duplicate;total.fact_soft_f1=soft_f1;
    Ok(total)
}

fn objective_impl(inputs:LearnedHeadInputs<'_>,a5_round:Option<usize>,pair_chain:Option<&crate::learned_output::PairChainHeads>,
    span_boundaries:Option<&SpanBoundaryHeads>)->Result<LearnedHeadObjective,String> {
    let a5=a5_round.is_some();
    let LearnedHeadInputs {model,config,plan,pairs,context,refinement,examples,documents,source_documents,
        boundary_gold,omitted_gold,provided,profile_context}=inputs;
    let device=context.h_final.device();
    let terminal=&refinement.rounds[a5_round.unwrap_or(refinement.rounds.len()-1)];
    let commit=a5.then_some(&terminal.commit).unwrap_or(&refinement.commit);
    let last=&terminal.output;
    let span_round=span_boundaries.map(|heads|a5_round.map(|round|(&heads.candidates[round],&heads.targets[round]))
        .expect("shared boundary sources are used only by A5 span rounds"));
    let fresh_candidates=if pair_chain.is_none()&&span_round.is_none() {
        let candidate_profile=profile::begin("boundary_pair_candidates",profile_context);
        let candidate=model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,context,&terminal.pointers,last,
            terminal.conditional_tokens(),Some(commit));
        profile::finish_host(candidate_profile);
        head_phase("heads_boundary_candidates",&device,a5_round,||serde_json::json!({"owners":candidate.owners.len(),
            "scored_roles":candidate.scored_roles.len(),"token_probabilities":candidate.token_probabilities[0].dims()}));
        Some(candidate)
    }else{None};
    let candidates=span_round.map(|(candidates,_)|candidates).or_else(||pair_chain.map(|chain|&chain.candidates))
        .unwrap_or_else(||fresh_candidates.as_ref().expect("round boundary candidates"));
    let mut document_losses:[DocumentLosses;4]=std::array::from_fn(|_|DocumentLosses::empty(&device));
    let fresh_targets=if span_round.is_none(){
        let (gold,weights)=boundary_labels(&candidates.owners,boundary_gold,provided);
        Some(BoundaryTargets::new(candidates,&gold,&weights,&device)?)
    }else{None};
    let boundary_targets=span_round.map(|(_,targets)|targets).unwrap_or_else(||fresh_targets.as_ref().expect("round boundary targets"));
    let boundary_profile=profile::begin("boundary_pair_forward",profile::Context {
        queries:Some(candidates.scored_roles.len()),supervised:Some(boundary_targets.count),..profile_context});
    let logits_only=a5&&!provided;
    let source_logits=logits_only.then(||model.boundary_pair_scorer.forward_logits(candidates,
        &boundary_targets.score_gradients,span_boundaries.and_then(|heads|heads.source.as_ref())));
    let fresh_boundary=(!logits_only&&pair_chain.is_none()).then(||if candidates.scored_roles.is_empty() {candidates.fixed_output()}else {
        match span_boundaries.and_then(|heads|heads.source.as_ref()) {
            Some(source)=>model.boundary_pair_scorer.forward_with_source_projection(candidates,&boundary_targets.score_gradients,source),
            None=>model.boundary_pair_scorer.forward(candidates,&boundary_targets.score_gradients),
        }
    });
    let boundary=pair_chain.map(|chain|&chain.boundary).or(fresh_boundary.as_ref());
    let logits=source_logits.as_ref().unwrap_or_else(||&boundary.expect("decoded boundary output").logits);
    profile::finish(boundary_profile,|buffers| {
        buffers.push(logits.clone());
        if let Some(boundary)=boundary{buffers.push(boundary.selected_span_features.clone());}
    });
    head_phase("heads_boundary_forward",&device,a5_round,||serde_json::json!({"logits":logits.dims(),
        "selected_span_features":boundary.map(|boundary|boundary.selected_span_features.dims())}));
    let boundary_profile=profile::begin("boundary_pair_loss",profile::Context {supervised:Some(boundary_targets.count),..profile_context});
    let boundary_loss=if a5 {
        document_losses[0]=boundary_document_losses(candidates,boundary_targets,logits,a5_round);
        Tensor::zeros([1],&device)
    }else if boundary_targets.count==0 {Tensor::zeros([1],&device)}else{boundary_targets.loss_logits(logits)};
    profile::finish(boundary_profile,|buffers|buffers.push(if a5 {document_losses[0].losses.clone()}else{boundary_loss.clone()}));
    head_phase("heads_boundary_loss",&device,a5_round,||serde_json::json!({"supervised":boundary_targets.count}));
    if a5&&!provided {
        return Ok(LearnedHeadObjective {boundary:boundary_loss,fact:Tensor::zeros([1],&device),duplicate:Tensor::zeros([1],&device),
            entity:Tensor::zeros([1],&device),fact_soft_f1:Tensor::zeros([1],&device),known:[boundary_targets.count,0,0,0],
            positive:[boundary_targets.count,0,0,0],rank_cache:None,document_losses:Some(document_losses),final_boundary_snapshot:None});
    }
    let boundary=boundary.expect("relation output heads require decoded boundaries");

    let document_examples=documents.iter().map(|document|((document.row,document.document),document.example)).collect::<BTreeMap<_,_>>();
    let supplied=(!a5&&provided).then(|| {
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
    let prepared=if let Some(chain)=pair_chain{
        crate::learned_output::prepare_pair_round(model,config,plan,pairs,context,last,&terminal.circuit,Some(&known_fact),commit,chain)?
    }else{
        let select_mention=|mention:&dre_relations::same_entity::LinkMention|known_mention(examples,&document_examples,mention);
        let selection=crate::learned_output::HeadPairSelection {mention:&select_mention,fact:&known_fact};
        crate::learned_output::prepare_head_batch(model,config,plan,pairs,context,last,&terminal.circuit,&terminal.supplied,candidates,boundary,
            source_documents,supplied.as_deref(),Some(&selection),Some(commit))?
    };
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
        if a5 {
            let prepared_targets=fact_targets.prepare(&device);
            let features=match &prepared_targets.indices {Some(indices)=>prepared.fact.select(indices.clone()),None=>prepared.fact.clone()};
            let logits=model.fact_output_decider.forward(&features);
            let owners=prepared.fact_rows.iter().zip(&fact_targets.weights).filter_map(|(row,&weight)|
                (weight>0.0).then_some((row.row,row.document))).collect::<Vec<_>>();
            let (fact,soft)=document_binary_losses(logits,&fact_targets,&owners,true);
            document_losses[1]=fact;document_losses[3]=soft;
            (Tensor::zeros([1],&device),Tensor::zeros([1],&device))
        }else {
            let loss=model.fact_output_decider.loss(&prepared.fact,&fact_targets);
            (loss.total,loss.soft_f1.inner().autodiff())
        }
    };
    profile::finish(fact_profile,|buffers|buffers.push(if a5 {document_losses[1].losses.clone()}else{fact_loss.clone()}));
    head_phase("heads_fact_output",&device,a5_round,||serde_json::json!({"fact_known":fact_known}));

    let duplicate_identities=facts.iter().zip(&prepared.fact_rows).map(|(target,row)|target.gold.map(|gold|DuplicateIdentity {
        document:document_examples[&(row.row,row.document)],subject:gold.subject,object:gold.object,relation:gold.label,
    })).collect::<Vec<_>>();
    let duplicate_targets=duplicate_targets(&duplicate_identities,&prepared.duplicate_pairs);
    let (duplicate_known,duplicate_positive)=binary_counts(&duplicate_targets);
    let duplicate_profile=profile::begin("duplicate_fact_forward_loss",profile::Context {
        pairs:Some(prepared.duplicate_pairs.len()),supervised:Some(duplicate_known),..profile_context});
    let duplicate_loss=if duplicate_known==0 {Tensor::zeros([1],&device)}else if a5 {
        let selected=duplicate_targets.prepare(&device);
        let pick=|tensor:Tensor<1,Int>|match &selected.indices {Some(indices)=>tensor.select(0,indices.clone()),None=>tensor};
        let geometry=match &selected.indices {Some(indices)=>prepared.duplicate_geometry.select(0,indices.clone()),None=>prepared.duplicate_geometry};
        let logits=model.duplicate_fact_detector.forward(prepared.duplicate_base,pick(prepared.duplicate_left),pick(prepared.duplicate_right),geometry);
        let owners=prepared.duplicate_pairs.iter().zip(&duplicate_targets.weights).filter_map(|(&(left,_),&weight)| {
            let row=&prepared.fact_rows[left];(weight>0.0).then_some((row.row,row.document))
        }).collect::<Vec<_>>();
        document_losses[2]=document_binary_losses(logits,&duplicate_targets,&owners,false).0;
        Tensor::zeros([1],&device)
    }else {
        model.duplicate_fact_detector.loss(prepared.duplicate_base,prepared.duplicate_left,prepared.duplicate_right,
            prepared.duplicate_geometry,&duplicate_targets)
    };
    profile::finish(duplicate_profile,|buffers|buffers.push(if a5 {document_losses[2].losses.clone()}else{duplicate_loss.clone()}));
    head_phase("heads_duplicate_fact",&device,a5_round,||serde_json::json!({"duplicate_known":duplicate_known}));

    let identities=prepared.link_batch.mentions().iter().map(|mention| {
        let example=document_examples[&(mention.row,mention.document)];
        entity_identity(&examples[example].record,std::iter::once((mention.byte_start,mention.byte_end))).known()
    }).collect::<Vec<_>>();
    let entity_targets=if a5 {vec![LinkTarget::Unknown;prepared.link_batch.pair_count()]}else{link_targets(&prepared.link_batch,&identities)};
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
        positive:[boundary_targets.count,fact_positive,duplicate_positive,entity_positive],document_losses:a5.then_some(document_losses),
        final_boundary_snapshot:None})
}

/// Opt-in memory telemetry (`DRE_MEMORY_PHASES=1`); `details` is evaluated only when enabled.
fn head_phase(name:&str,device:&Device,round:Option<usize>,details:impl FnOnce()->serde_json::Value) {
    dre_core::profile::memory_phase(name,device,||{let mut value=details();value["a5_round_index"]=serde_json::json!(round);value.to_string()});
}

/// Group compact rows once without changing their order within any document.
fn document_rows(owners:&[(usize,usize)],device:&Device)->(Vec<(usize,usize)>,Tensor<1,Int>,DocumentReduction) {
    let mut grouped=BTreeMap::<(usize,usize),Vec<i32>>::new();
    for (index,&owner) in owners.iter().enumerate() {grouped.entry(owner).or_default().push(index as i32);}
    let mut indices=Vec::with_capacity(owners.len());let mut ranges=Vec::with_capacity(grouped.len());let mut documents=Vec::with_capacity(grouped.len());
    for (document,rows) in grouped {
        let first=indices.len();indices.extend(rows);ranges.push(first..indices.len());documents.push(document);
    }
    (documents,Tensor::from_data(TensorData::new(indices,[owners.len()]),device),DocumentReduction::new(&ranges,device))
}

fn boundary_document_losses(candidates:&BoundaryCandidates,targets:&BoundaryTargets,logits:&Tensor<2>,round:Option<usize>)->DocumentLosses {
    let probe=std::env::var("DRE_DIAG_BOUNDARY_PROBE").as_deref()==Ok("1");
    if targets.count==0 {
        if probe {eprintln!("{}",serde_json::json!({"kind":"boundary_loss_probe_empty","round":round}));}
        return DocumentLosses::empty(&logits.device());
    }
    let device=logits.device();let mut owners=Vec::with_capacity(targets.count);
    for (&full,&known) in candidates.scored_roles.iter().zip(&targets.score_gradients){
        if known{let owner=&candidates.owners[full];owners.push((owner.row,owner.document));}
    }
    let (documents,indices,reduction)=document_rows(&owners,&device);
    let flush=probe&&std::env::var("DRE_DIAG_BOUNDARY_FLUSH_BEFORE_CE").as_deref()==Ok("1");
    if flush {let _=logits.to_data();}
    let known_losses=targets.known_row_losses(logits);
    if probe {
        // diagnostic_known_rows reads the completed CE first; no earlier diagnostic readback.
        let rows=targets.diagnostic_known_rows(candidates,logits,&known_losses);
        eprintln!("{}",serde_json::json!({"kind":"boundary_loss_probe_rows","round":round,"flush_before_ce":flush,"rows":rows}));
    }
    let numerator=reduction.sum(known_losses.select(0,indices.clone()));
    let denominator=reduction.sum(targets.weights().select(0,indices));
    let losses=if probe {
        let losses=numerator.clone()/denominator.clone();
        let actual=host(losses.clone());let numerator=host(numerator);let denominator=host(denominator);
        let number=|value:f32|if value.is_finite(){serde_json::json!(value)}else{serde_json::json!(value.to_string())};
        eprintln!("{}",serde_json::json!({"kind":"boundary_loss_probe_documents","round":round,"flush_before_ce":flush,
            "documents":documents,"numerator":numerator.into_iter().map(number).collect::<Vec<_>>(),
            "denominator":denominator.into_iter().map(number).collect::<Vec<_>>(),
            "loss":actual.into_iter().map(number).collect::<Vec<_>>()}));
        losses
    }else{numerator/denominator};
    DocumentLosses{documents,losses}
}

/// A document contributes its mean over eligible rounds, not a mean over all calls.
fn mean_document_rounds(rounds:Vec<DocumentLosses>,device:&Device)->Tensor<1> {
    if rounds.is_empty() {return Tensor::zeros([1],device);}
    let owners=rounds.iter().flat_map(|round|round.documents.iter().copied()).collect::<Vec<_>>();
    let (documents,indices,reduction)=document_rows(&owners,device);
    let counts=reduction.sum(Tensor::ones([owners.len()],device).select(0,indices.clone()));
    let numerator=reduction.sum(Tensor::cat(rounds.into_iter().map(|round|round.losses).collect(),0).select(0,indices));
    if std::env::var("DRE_DIAG_BOUNDARY_PROBE").as_deref()==Ok("1") {
        let means=numerator.clone()/counts.clone();let loss=means.clone().sum();
        let actual=host(loss.clone());let means=host(means);let numerator=host(numerator);let counts=host(counts);
        let number=|value:f32|if value.is_finite(){serde_json::json!(value)}else{serde_json::json!(value.to_string())};
        eprintln!("{}",serde_json::json!({"kind":"head_loss_probe_round_means","documents":documents,
            "numerator":numerator.into_iter().map(number).collect::<Vec<_>>(),
            "denominator":counts.into_iter().map(number).collect::<Vec<_>>(),
            "means":means.into_iter().map(number).collect::<Vec<_>>(),
            "loss":actual.into_iter().map(number).collect::<Vec<_>>()}));
        loss
    }else{(numerator/counts).sum()}
}

pub(super) fn normalize_binary_documents(targets:&mut KnownBinaryTargets,owners:&[(usize,usize)])->usize {
    assert_eq!(targets.weights.len(),owners.len());
    let mut mass=BTreeMap::<(usize,usize),f32>::new();
    for (&owner,&weight) in owners.iter().zip(&targets.weights) {if weight>0.0 {*mass.entry(owner).or_default()+=weight;}}
    for (owner,weight) in owners.iter().zip(&mut targets.weights) {if *weight>0.0 {*weight/=mass[owner];}}
    mass.len()
}

/// Logits and owners contain only known rows; unknown feature rows never enter a head forward.
fn document_binary_losses(logits:Tensor<1>,targets:&KnownBinaryTargets,owners:&[(usize,usize)],with_soft_f1:bool)->(DocumentLosses,DocumentLosses) {
    let device=logits.device();
    if owners.is_empty() {return (DocumentLosses::empty(&device),DocumentLosses::empty(&device));}
    let labels=targets.labels.iter().zip(&targets.weights).filter_map(|(&label,&weight)|(weight>0.0).then_some(label)).collect::<Vec<_>>();
    assert_eq!(labels.len(),owners.len());
    let (documents,indices,reduction)=document_rows(owners,&device);
    // Production known rows have unit mass; target weights select unknown rows before the head.
    let labels=Tensor::from_data(TensorData::new(labels,[owners.len()]),&device).select(0,indices.clone());
    let loss=dre_relations::learned_output::document_binary_loss(logits.select(0,indices),labels,
        Tensor::ones([owners.len()],&device),&reduction,with_soft_f1);
    let soft=if with_soft_f1 {DocumentLosses {documents:documents.clone(),losses:loss.soft_f1.inner().autodiff()}}
        else {DocumentLosses::empty(&device)};
    (DocumentLosses {documents,losses:loss.total},soft)
}

#[cfg(test)]
#[path="production_learned_heads_tests.rs"]
mod tests;
