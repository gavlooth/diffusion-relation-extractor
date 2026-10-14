//! One resumable real-data run: encoder/baseline then frozen-encoder annotation denoising.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout, Precision, gpu_device};
use dre_relations::{Candidates, DocumentEntities, Entity, GoldRelation, PairFeatures, RelationTargets, SlotPlan, TrainingInputs, relation_loss};
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{OntologyConfig, RelationExtractor, RelationExtractorConfig, TextConfig};
use super::batch::BatchInputs;
use super::checkpoint_bundle::{TOKENIZER_CONFIG_FILE, TokenizerFiles, load_bundle};
use super::production_checkpoint::{OPTIMIZER_FILE, ResumeState, cleanup_incomplete_bundles, read_resume, save_production_bundle};
use super::production_data::{Loader, LoaderConfig, LoaderState, ProductionExample, fixed_validation};
use super::training_loop::clip_and_split;
use super::production_memory::{MINIMUM_RESERVE_BYTES, MemoryGuard, memory_available, memory_snapshot};
use super::production_packing::{PACKING_POLICY, MicrobatchLimits, PlannedMicrobatch, plan_microbatches};
use crate::extract::{EntityMentions, Extraction, ExtractionMode, Extractor, SpanInput};

static STOP: AtomicBool = AtomicBool::new(false);
unsafe extern "C" { fn signal(number: i32, handler: extern "C" fn(i32)) -> usize; }
extern "C" fn stop(_: i32) { STOP.store(true, Ordering::Relaxed); }


struct InitializeParameters;
impl ModuleVisitor for InitializeParameters {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        // Initialize every lazy parameter under the model seed before per-microbatch RNG reseeding.
        let _ = parameter.val();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProductionOptions {
    pub prepared_root: PathBuf,
    pub checked_root: PathBuf,
    pub tokenizer: PathBuf,
    pub output: PathBuf,
    pub steps: usize,
    pub phase1_steps: usize,
    pub warm_start_tokens: u64,
    pub phase1_consolidation_tokens: u64,
    pub phase2_consolidation_tokens: u64,
    pub warmup_steps: usize,
    pub batch_documents: usize,
    pub row_tokens: usize,
    pub row_slots: usize,
    pub max_padded_tokens: usize,
    pub max_padded_slots: usize,
    pub accumulation: usize,
    pub workers: usize,
    pub validation_per_shard: usize,
    pub eval_interval: usize,
    pub checkpoint_minutes: f64,
    pub seed: u64,
    pub precision: Precision,
    pub learning_rate: f64,
    pub memory_headroom_bytes: u64,
    /// A throughput trial writes its own complete resumable bundles, never the production ones.
    pub trial: bool,
    /// Isolate optimizer throughput from separately gated evaluation/calibration; forbidden for production.
    pub throughput_only: bool,
    /// One synchronized forward profile at the second baseline step; excluded from tuning's warm samples.
    pub profile_encoder: bool,
    pub adaptive_refinement: bool,
    pub masked_pointer_training: bool,
    /// Only this extraction mode selects deployable phase-2 checkpoints; all modes are reported.
    pub selection_mode: ExtractionMode,
    pub pointer_loss_weight: f64,
    pub span_loss_weight: f64,
    pub energy_rank_weight: f64,
    pub energy_rank_margin: f64,
    pub guidance: crate::config::GuidanceConfig,
}

impl Default for ProductionOptions {
    fn default() -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        Self {
            prepared_root: home.join("data/dre/relations/prepared"),
            checked_root: home.join("data/dre/relations/llm_eval/checked"),
            tokenizer: PathBuf::from("models/tokenizer/tokenizer.json"),
            output: PathBuf::from("runs/prod"), steps: 10000, phase1_steps: 6000,
            warmup_steps: 500, batch_documents: 16, row_tokens: 512, accumulation: 1,
            workers: 6, validation_per_shard: 8, eval_interval: 200,
            checkpoint_minutes: 15.0, seed: 20261015, precision: Precision::Fp32,
            learning_rate: 2e-4, memory_headroom_bytes: MINIMUM_RESERVE_BYTES, trial: false, profile_encoder: false,
            throughput_only: false,
            row_slots: 512, max_padded_tokens: 8192, max_padded_slots: 2048,
            adaptive_refinement: false, masked_pointer_training: true, pointer_loss_weight: 1.0,
            selection_mode: ExtractionMode::MaskedPointer,
            span_loss_weight: 1.0, energy_rank_weight: 0.1, energy_rank_margin: 1.0,
            guidance: crate::config::GuidanceConfig::new(),
            warm_start_tokens: 500_000_000, phase1_consolidation_tokens: 100_000_000,
            phase2_consolidation_tokens: 100_000_000,
        }
    }
}

impl ProductionOptions {
    fn loader_config(&self) -> LoaderConfig {
        LoaderConfig {
            prepared_root: self.prepared_root.clone(), checked_root: self.checked_root.clone(),
            tokenizer_config: self.tokenizer.clone(), max_tokens: dre_encoder::EncoderConfig::new().max_tokens,
            documents_per_batch: self.batch_documents, workers: self.workers, seed: self.seed,
            warm_start_tokens: self.warm_start_tokens,
            phase1_consolidation_tokens: self.phase1_consolidation_tokens,
            phase2_consolidation_tokens: self.phase2_consolidation_tokens,
        }
    }

    fn packing_limits(&self, config: &RelationExtractorConfig) -> MicrobatchLimits {
        MicrobatchLimits {
            row_tokens: self.row_tokens, row_slots: self.row_slots,
            max_padded_tokens: self.max_padded_tokens, max_padded_slots: self.max_padded_slots,
            length_bucket: config.train.sampling.length_bucket, max_document_tokens: config.encoder.max_tokens,
        }
    }
}

/// Cold checksum/ontology/count inventory is CPU-only and must precede timed GPU trials.
pub fn prepare_production_data(options: &ProductionOptions) -> Result<Value, String> {
    let started = Instant::now();
    let labels = Loader::discover(&options.loader_config())?;
    Ok(json!({"kind":"data_inventory","labels":labels.len(),"seconds":started.elapsed().as_secs_f64(),"prepared_root":options.prepared_root}))
}

fn loader_snapshot(loader: &Loader, bundled_tokenizer: &Path) -> Result<Value, String> {
    let mut snapshot = loader.snapshot();
    // Resume tokenization from the checkpoint's verified tokenizer, never a subsequently replaced model.
    snapshot.config.tokenizer_config = bundled_tokenizer.to_owned();
    serde_json::to_value(snapshot).map_err(|error| error.to_string())
}

struct ProductionBatch<'a> {
    inputs: BatchInputs,
    targets: RelationTargets,
    placement: &'a [Vec<usize>],
    tokens: usize,
}

fn make_batch<'a>(examples: &[ProductionExample], config: &RelationExtractorConfig, physical: &'a PlannedMicrobatch, pad: u32, device: &Device) -> Result<ProductionBatch<'a>, String> {
    let placement = &physical.placement;
    let tokens = physical.tokens;
    let host = DocumentLayout::packed(placement.iter().map(|row| row.iter().map(|&i| examples[i].tokenized.len()).collect()).collect(), tokens);
    let mut ids = vec![pad as i32; placement.len() * tokens];
    let mut documents = Vec::new();
    let mut pairs = Vec::new();
    let mut gold = Vec::new();
    for (row, indices) in placement.iter().enumerate() {
        let mut cursor = row * tokens;
        let mut row_documents = Vec::new();
        let mut row_pairs = Vec::new();
        for (document, &index) in indices.iter().enumerate() {
            let example = &examples[index];
            for &id in example.tokenized.ids() { ids[cursor] = id as i32; cursor += 1; }
            row_documents.push(DocumentEntities { entities: example.entities.iter().map(|mentions| Entity::provided(mentions.clone())).collect() });
            row_pairs.push(example.candidate_pairs.clone());
            gold.extend(example.gold.iter().map(|g| GoldRelation { row, document, ..g.clone() }));
        }
        documents.push(row_documents);
        pairs.push(row_pairs);
    }
    let plan = SlotPlan::new(&host, &documents, &Candidates::Supplied(pairs)).map_err(|e| e.to_string())?;
    let targets = RelationTargets::new(&plan, &gold, config.ontology.labels.len(), config.no_relation_label(), config.train.denoiser.no_relation_weight).map_err(|e| e.to_string())?;
    let slots = plan.tensors(device);
    let input_ids = Tensor::from_data(burn::tensor::TensorData::new(ids.clone(), [placement.len(), tokens]), device);
    let used = placement.iter().flatten().map(|&i| examples[i].tokenized.len()).sum();
    Ok(ProductionBatch { inputs: BatchInputs { layout: BatchLayout::new(host, device), input_ids, host_ids: ids, plan, slots }, targets, placement, tokens: used })
}

#[derive(Clone, Copy, Default)]
struct SupervisionMass { relation: f64, evidence: f64, subject: f64, object: f64 }

fn supervision_mass(candidates: &[(usize, usize)], gold: &[GoldRelation], no_relation: usize, negative_weight: f32) -> SupervisionMass {
    let mut annotated: HashMap<(usize, usize), u8> = HashMap::new();
    for relation in gold {
        let flags = u8::from(relation.label != no_relation) | (u8::from(relation.evidence.is_some()) << 1);
        if flags != 0 { *annotated.entry((relation.subject, relation.object)).or_default() |= flags; }
    }
    let mut mass = SupervisionMass::default();
    for pair in candidates {
        let flags = annotated.get(pair).copied().unwrap_or(0);
        mass.relation += if flags & 1 != 0 { 1.0 } else { f64::from(negative_weight) };
        mass.evidence += f64::from(u8::from(flags & 2 != 0));
        let pointer_mass = if flags & 1 != 0 {1.0} else {f64::from(negative_weight)};
        mass.subject += pointer_mass;
        mass.object += pointer_mass;
    }
    mass
}

fn physical_plans(examples: &[ProductionExample], limits: &MicrobatchLimits) -> Result<Vec<PlannedMicrobatch>, String> {
    let lengths: Vec<_> = examples.iter().map(|example| example.tokenized.len()).collect();
    let candidates: Vec<_> = examples.iter().map(|example| example.candidate_pairs.len()).collect();
    plan_microbatches(&lengths, &candidates, limits)
}

fn encode_observed(
    encoder: &dre_encoder::Encoder, ids: &Tensor<2, Int>, layout: &BatchLayout,
    config: &RelationExtractorConfig, device: &Device, profile: bool,
) -> Result<(dre_encoder::EncoderOutput, Option<Value>), String> {
    if !profile { return Ok((encoder.forward(ids, layout), None)); }
    device.sync().map_err(|error| format!("profile sync: {error:?}"))?;
    let mut previous = Instant::now();
    let mut stages = Vec::with_capacity(17);
    let encoded = encoder.forward_observed(ids, layout, |stage, _| {
        device.sync().expect("encoder stage profile sync");
        let seconds = previous.elapsed().as_secs_f64();
        let operator = if stage == 0 { json!("embedding_and_stream_init") } else { json!(&config.encoder.backbone.schedule[stage-1]) };
        stages.push(json!({"stage":stage,"operator":operator,"seconds":seconds}));
        previous = Instant::now();
    });
    device.sync().map_err(|error| format!("profile readout sync: {error:?}"))?;
    stages.push(json!({"stage":"final_readout","seconds":previous.elapsed().as_secs_f64()}));
    Ok((encoded, Some(json!({"rows":layout.host.batch(),"tokens_per_row":layout.host.tokens(),"precision":config.encoder.precision,"gdn_scan":config.encoder.backbone.gdn2.scan,"stages":stages,"semantics":"synchronized_forward_only; excludes_backward; synchronization_changes_fusion"}))))
}

/// Equal document weighting keeps proposer supervision unchanged by physical packing.
fn proposer_training_loss(model: &RelationExtractor, h_final: Tensor<3>, examples: &[ProductionExample],
    placement: &[Vec<usize>], effective_documents: usize, device: &Device) -> Tensor<1> {
    use dre_relations::span_proposer::{SpanScores, SpanTargets, span_proposal_loss};
    let scores = model.span_proposer.forward(h_final);
    let mut loss = Tensor::zeros([1], device);
    for (row, documents) in placement.iter().enumerate() {
        let mut first = 0;
        for &index in documents {
            let example = &examples[index];
            let tokens = example.tokenized.len();
            let mentions: Vec<_> = example.entities.iter().flatten().map(|&span| (0, span, None)).collect();
            let coverage = if example.record.source == "redocred" { 1.0 } else { 0.0 };
            let targets = SpanTargets::new(1,tokens,&mentions,vec![coverage;tokens],device);
            let local = SpanScores {
                start: scores.start.clone().slice([row..row+1,first..first+tokens]),
                end: scores.end.clone().slice([row..row+1,first..first+tokens]),
                types: scores.types.as_ref().map(|types| types.clone().slice([row..row+1,first..first+tokens,0..types.dims()[2]])),
            };
            loss = loss + span_proposal_loss(&local,&targets).div_scalar(effective_documents as f64);
            first += tokens;
        }
    }
    loss
}

struct Phase2Objective {
    relation:Tensor<1>, evidence:Tensor<1>,
    pointer:Option<(dre_relations::pointer::PointerFieldLoss,dre_relations::pointer::PointerFieldLoss)>,
    energy:Option<Tensor<1>>,
}

/// Shared by production and the resume replay regression. Encoder/pair features are frozen,
/// but denoiser, pointer, evidence and energy parameters retain the real unrolled training graph.
fn phase2_objective(model:&RelationExtractor,config:&RelationExtractorConfig,batch:&ProductionBatch<'_>,
    encoded:dre_encoder::EncoderOutput,pair_encoder:&dre_relations::PairEncoder,
    conditioning:&dre_relations::SelfConditioningSchedule,rng:&mut StdRng,device:&Device)->Result<Phase2Objective,String> {
    let inputs=&batch.inputs;
    let pairs=pair_encoder.forward(encoded.h_final.clone(),&inputs.slots.without_autodiff());
    let pairs=PairFeatures {entities:pairs.entities.autodiff(),pairs:pairs.pairs.autodiff()};
    let energy=if config.guidance.energy_enabled && config.train.energy_rank_weight>0.0 {
        let logits=model.baseline.forward(&pairs,encoded.h_final.clone().autodiff(),&inputs.layout,&inputs.slots,config.train.slot_chunk);
        let proposal=burn::tensor::activation::softmax(logits,2).inner().autodiff();
        Some(crate::guidance::energy_training_loss(model,config,&inputs.plan,&pairs,&batch.targets.tensors(device),proposal,rng)?)
    } else {None};
    let cache=model.denoiser.prepare(encoded.h_early.autodiff(),encoded.h_final.autodiff(),&inputs.layout);
    let inputs=TrainingInputs {plan:&inputs.plan,slots:&inputs.slots,pairs:&pairs,cache:&cache,targets:&batch.targets,relation_prior:None};
    if config.train.masked_pointer_training {
        use dre_relations::pointer::{PointerBank,PointerTargets};
        let bank=PointerBank::from_plan(inputs.plan,&pairs,model.denoiser.pointer_head.none.val());
        let targets=PointerTargets::from_pairs(inputs.plan,&bank,batch.targets.tensors(device).weights);
        let steps=if config.train.denoiser.refinement_chain_steps==0 {config.denoiser.max_refinement_steps} else {config.train.denoiser.refinement_chain_steps};
        let loss=model.denoiser.pointer_training_loss_with_policy(inputs,&bank,&targets,&config.schedule(),steps,
            config.train.pointer_loss_weight,config.train.denoiser.evidence_loss_weight,rng,&config.refinement_policy());
        Ok(Phase2Objective {relation:loss.relation,evidence:loss.evidence,pointer:Some((loss.subject,loss.object)),energy})
    } else {
        let loss=model.denoiser.training_loss_with_policy(inputs,&config.schedule(),&config.train.denoiser,conditioning.sample(rng),rng,&config.refinement_policy());
        Ok(Phase2Objective {relation:loss.relation,evidence:loss.evidence,pointer:None,energy})
    }
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f32> { tensor.into_data().try_to_vec_as::<f32>().expect("float tensor") }

fn label_set_counts(predicted: usize, gold: &[usize], no_relation: usize) -> [u64; 3] {
    let positives = gold.iter().filter(|&&label| label != no_relation).count() as u64;
    let hit = u64::from(predicted != no_relation && gold.contains(&predicted));
    [hit, u64::from(predicted != no_relation) - hit, positives - hit]
}

fn baseline_validation(model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample], limits: &MicrobatchLimits, pad: u32, device: &Device) -> Result<Value, String> {
    let mut slices: BTreeMap<(&str, &str, &str), [u64; 3]> = BTreeMap::new();
    let mut overall = [0u64; 3];
    let mut span_counts = [0u64;3]; // matched annotated mentions, annotated mentions, proposed mentions.
    let mut span_slices: BTreeMap<String,[u64;3]> = BTreeMap::new();
    let labels = config.ontology.labels.len();
    let nr = config.no_relation_label();
    let plans = physical_plans(examples, limits)?;
    for physical in &plans {
        if physical.slots_per_row == 0 { continue; } // Unknown-only diagnostics are not negative supervision.
        let batch = make_batch(examples, config, physical, pad, device)?;
        let i = &batch.inputs;
        let encoded = model.encode(&i.input_ids, &i.layout);
        let offsets: Vec<Vec<_>> = physical.placement.iter().flatten().map(|&index|
            examples[index].tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect()).collect();
        let mut documents = Vec::with_capacity(offsets.len());
        let mut index = 0;
        for (row, indices) in physical.placement.iter().enumerate() {
            let mut first_token = 0;
            for &example in indices {
                documents.push(dre_relations::ProposalDocument {row,first_token,text:&examples[example].record.text,token_offsets:&offsets[index]});
                first_token += examples[example].tokenized.len();
                index += 1;
            }
        }
        let proposals = model.span_proposer.forward(encoded.h_final.clone()).propose(&documents,&config.span_proposer);
        for (&index, proposed) in physical.placement.iter().flatten().zip(proposals) {
            let example = &examples[index];
            let gold: HashSet<_> = example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end))).collect();
            let predicted: HashSet<_> = proposed.iter().map(|span|(span.start,span.end)).collect();
            let counts = [gold.intersection(&predicted).count() as u64,gold.len() as u64,predicted.len() as u64];
            let slice = span_slices.entry(format!("{}/{}/{}",example.record.source,example.record.language,example.record.split)).or_default();
            for j in 0..3 { span_counts[j] += counts[j]; slice[j] += counts[j]; }
        }
        let predictions: Vec<usize> =
            host(model.baseline_logits(&encoded, &i.layout, &i.slots, config.train.slot_chunk)).chunks(labels)
                .map(|scores| scores.iter().enumerate().max_by(|a,b| a.1.total_cmp(b.1)).unwrap().0).collect();
        for (row, slots) in i.plan.rows().iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                let flat = row * i.plan.slots_per_row() + k;
                let gold = batch.targets.labels(flat);
                let counts = label_set_counts(predictions[flat], gold, nr);
                let example = &examples[batch.placement[row][slot.document]];
                let key = (example.record.source.as_str(), example.record.language.as_str(), example.record.split.as_str());
                let slice = slices.entry(key).or_default();
                for j in 0..3 { overall[j] += counts[j]; slice[j] += counts[j]; }
            }
        }
    }
    let f1 = |c: [u64; 3]| { let den = 2*c[0]+c[1]+c[2]; if den == 0 {0.0} else {2.0*c[0] as f64/den as f64} };
    let span_recall = (span_counts[1] > 0).then(||span_counts[0] as f64/span_counts[1] as f64);
    Ok(json!({"f1": f1(overall), "counts": overall, "slices": slices.iter().map(|(&(source,language,split),&v)| (format!("{source}/{language}/{split}"),json!({"counts":v,"f1":f1(v)}))).collect::<BTreeMap<_,_>>(), "documents":examples.len(), "span_proposer":{"counts_matched_gold_proposed":span_counts,"recall":span_recall,"target":config.span_proposer.recall_target,"target_met":span_recall.is_some_and(|value|value>=f64::from(config.span_proposer.recall_target)),"slices":span_slices,"scope":"documents_with_rated_relation_candidates; unannotated_mentions_not_negatives"},"semantics":"single_prediction_gold_label_set; unknown_pairs_not_scored; native_ontologies_separate"}))
}

/// Score extracted triples only on source-rated pairs. Missing proposals or wrong pointer endpoints
/// miss gold positives; an unannotated reverse pair is never manufactured into a negative.
pub fn extraction_counts(example: &ProductionExample, extraction: &Extraction, config: &RelationExtractorConfig) -> [u64;3] {
    let rated: HashSet<_> = example.candidate_pairs.iter().copied().collect();
    let nr = config.no_relation_label();
    let gold: HashSet<_> = example.gold.iter().filter(|g| g.label != nr)
        .map(|g|(g.subject,g.object,g.label)).collect();
    let native: HashMap<_,Vec<usize>> = extraction.output.entities.iter().map(|entity| {
        let provided_index=(extraction.mode==ExtractionMode::ProvidedEntities)
            .then(||entity.id.strip_prefix('e').and_then(|id|id.parse::<usize>().ok()))
            .flatten().filter(|&index|index<example.record.entities.len());
        let indices=if let Some(index)=provided_index {vec![index]} else {
            example.record.entities.iter().enumerate().filter(|(_,gold)| gold.mentions.iter().any(|mention|
                (mention.start == entity.span.start() && mention.end == entity.span.end()) ||
                entity.mentions.iter().flatten().any(|span|mention.start==span.start() && mention.end==span.end())))
                .map(|(index,_)|index).collect()
        };
        (entity.id.as_str(),indices)
    }).collect();
    let mut predicted = HashSet::new();
    for slot in &extraction.slots {
        let Some(label) = config.ontology.labels.iter().position(|label|label==&slot.predicate_id) else {continue;};
        if label == nr {continue;}
        let (Some(subjects),Some(objects)) = (native.get(slot.subject_entity_id.as_str()),native.get(slot.object_entity_id.as_str())) else {continue;};
        for &s in subjects {for &o in objects {
            if rated.contains(&(s,o)) {predicted.insert((s,o,label));}
        }}
    }
    let matched = predicted.intersection(&gold).count() as u64;
    [matched,predicted.len() as u64-matched,gold.len() as u64-matched]
}

fn validation_extraction(extractor:&mut Extractor,example:&ProductionExample,mode:ExtractionMode)->Result<Extraction,String> {
    let provided:Vec<_>=example.record.entities.iter().map(|entity|EntityMentions {
        id:format!("e{}",entity.id),mentions:entity.mentions.iter().map(|span|SpanInput {start_byte:span.start,end_byte:span.end}).collect()
    }).collect();
    extractor.entity_facts=(mode==ExtractionMode::ProvidedEntities).then(||crate::guidance::record_facts(&example.record));
    extractor.extract_mode(&example.record.id,example.record.text.as_bytes(),
        (mode==ExtractionMode::ProvidedEntities).then_some(provided.as_slice()),mode).map_err(|e|e.to_string())
}

/// Validation delegates candidate planning, refinement, guidance and pointer decoding to extraction.
/// The scoring mask is host-only and cannot alter the model's graph or posterior.
pub fn extraction_validation(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], tokenizer: dre_text::SentencePieceTokenizer, selection_mode: ExtractionMode,
    device: &Device) -> Result<Value,String> {
    let mut extractor = Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).map_err(|e|e.to_string())?;
    let mut modes = serde_json::Map::new();
    let f1 = |c:[u64;3]| {let d=2*c[0]+c[1]+c[2];if d==0 {0.0} else {2.0*c[0] as f64/d as f64}};
    for mode in [ExtractionMode::ProvidedEntities,ExtractionMode::ProposedEntities,ExtractionMode::MaskedPointer] {
        let mut total=[0;3];
        let mut slices:BTreeMap<String,[u64;3]>=BTreeMap::new();
        let mut span_counts=[0u64;3];
        for example in examples {
            let extraction=validation_extraction(&mut extractor,example,mode)?;
            let counts=extraction_counts(example,&extraction,config);
            let slice=slices.entry(format!("{}/{}/{}",example.record.source,example.record.language,example.record.split)).or_default();
            for i in 0..3 {total[i]+=counts[i];slice[i]+=counts[i];}
            if mode!=ExtractionMode::ProvidedEntities {
                let gold:HashSet<_>=example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|span|(span.start,span.end))).collect();
                let proposed:HashSet<_>=extraction.output.entities.iter().map(|entity|(entity.span.start(),entity.span.end())).collect();
                span_counts[0]+=gold.intersection(&proposed).count() as u64;
                span_counts[1]+=gold.len() as u64;span_counts[2]+=proposed.len() as u64;
            }
        }
        let key=serde_json::to_value(mode).expect("mode serializes").as_str().expect("mode string").to_owned();
        let recall=(span_counts[1]>0).then(||span_counts[0] as f64/span_counts[1] as f64);
        modes.insert(key,json!({"f1":f1(total),"counts":total,"slices":slices.iter().map(|(key,&c)|(key,json!({"counts":c,"f1":f1(c)}))).collect::<BTreeMap<_,_>>(),
            "span_proposer":{"counts_matched_gold_proposed":span_counts,"recall":recall,"target":config.span_proposer.recall_target,
                "target_met":recall.is_some_and(|value|value>=f64::from(config.span_proposer.recall_target)),"scope":"annotated_mentions; unannotated_mentions_not_negatives"}}));
    }
    let selected=serde_json::to_value(selection_mode).expect("mode serializes");
    let metric=&modes[selected.as_str().expect("mode string")];
    Ok(json!({"f1":metric["f1"],"counts":metric["counts"],"selection_phase":2,"selection_mode":selection_mode,
        "modes":modes,"documents":examples.len(),"semantics":"extraction_candidate_graph; rated_pair_scoring_mask_only; unknown_pairs_not_scored; missed_endpoints_are_false_negatives"}))
}

fn validation(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],phase:u8,
    limits:&MicrobatchLimits,pad:u32,device:&Device,tokenizer:&TokenizerFiles,selection_mode:ExtractionMode)->Result<Value,String> {
    if phase==1 {return baseline_validation(model,config,examples,limits,pad,device);}
    let tokenizer=dre_text::SentencePieceTokenizer::from_model_bytes(&tokenizer.model_bytes).map_err(|e|e.to_string())?;
    extraction_validation(model,config,examples,tokenizer,selection_mode,device)
}

/// Native-validation predictions from the same final-state modes exposed by `extract`.
/// The source's known candidate pairs determine scoring only, never unknown-pair negatives.
pub fn calibration_examples(model: &RelationExtractor, config: &RelationExtractorConfig,
    examples: &[ProductionExample], phase: u8, limits: &MicrobatchLimits, _pad: u32, device: &Device)
    -> Result<Vec<crate::eval::calibration::CalibrationExample>, String> {
    use std::collections::BTreeSet;
    use crate::eval::calibration::{CalibrationExample, CalibrationField, dominant_script};
    use dre_relations::{PointerBank, ProposalDocument, proposal_entities};
    if phase < 2 { return Err("calibration requires a phase-2 bundle: the phase-1 denoiser is untrained".into()); }
    // Check the entire collection before any model computation.
    if examples.iter().any(|e| e.record.split != "validation") {
        return Err("calibration refuses non-validation split metadata".into());
    }
    let mut rows = Vec::new();
    let labels = config.ontology.labels.len();
    let nr = config.no_relation_label();
    for example in examples {
        let t = example.tokenized.len();
        if t == 0 || t > limits.max_document_tokens { return Err("calibration document outside encoder token limits".into()); }
        let script = dominant_script(&example.record.text);
        let make = |field, probabilities, gold_labels, mention_confidence| CalibrationExample {
            split: example.record.split.clone(), native_validation: true, namespace: example.record.source.clone(),
            language: example.record.language.clone(), script: script.clone(), source: example.record.source.clone(),
            field, probabilities, gold_labels, mention_confidence, no_relation: (matches!(field,
                CalibrationField::Relation | CalibrationField::ProposedRelation | CalibrationField::MaskedRelation)).then_some(nr),
        };
        let input_ids = Tensor::<2, Int>::from_data(TensorData::new(
            example.tokenized.ids().iter().map(|&id| id as i32).collect::<Vec<_>>(), [1,t]), device);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t), device);
        let encoded = model.encode(&input_ids,&layout);
        let cache = model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
        let offsets: Vec<_> = example.tokenized.tokens().iter().map(|token| (token.raw.start(),token.raw.end())).collect();
        let proposals = model.span_proposer.forward(encoded.h_final.clone()).propose(
            &[ProposalDocument { row:0, first_token:0, text:&example.record.text, token_offsets:&offsets }],
            &config.span_proposer).pop().expect("one proposal document");
        let gold_mentions: BTreeSet<_> = example.record.entities.iter().flat_map(|e| e.mentions.iter().map(|m| (m.start,m.end))).collect();
        // Only an exhaustive source supports declaring an unmatched proposed mention incorrect.
        if example.record.source == "redocred" {
            for proposal in &proposals {
                let p = f64::from(proposal.confidence);
                rows.push(make(CalibrationField::Span,vec![1.0-p,p],
                    vec![usize::from(gold_mentions.contains(&(proposal.start,proposal.end)))],None));
            }
        }
        let mut native_gold: BTreeMap<(usize,usize),BTreeSet<usize>> = BTreeMap::new();
        for gold in &example.gold { native_gold.entry((gold.subject,gold.object)).or_default().insert(gold.label); }
        let provided = DocumentEntities { entities: example.entities.iter().cloned().map(Entity::provided).collect() };
        let mut proposed_gold: BTreeMap<(usize,usize),BTreeSet<usize>> = BTreeMap::new();
        let matches: Vec<Vec<usize>> = example.record.entities.iter().map(|entity| proposals.iter().enumerate()
            .filter(|(_,p)| entity.mentions.iter().any(|m| m.start==p.start && m.end==p.end)).map(|(i,_)|i).collect()).collect();
        for (&(subject,object), gold) in &native_gold {
            for &s in &matches[subject] { for &o in &matches[object] {
                if s!=o { proposed_gold.entry((s,o)).or_default().extend(gold); }
            }}
        }
        let proposed = proposal_entities(&proposals);
        for (document, gold, field, has_mentions) in [
            (&provided,&native_gold,CalibrationField::Relation,false),
            (&proposed,&proposed_gold,CalibrationField::ProposedRelation,true),
        ] {
            if document.entities.len()<2 { continue; }
            // Keep the inference graph intact; supervision is restricted below to source-rated pairs.
            let plan = SlotPlan::new(&layout.host,&[vec![document.clone()]],&Candidates::AllOrderedPairs).map_err(|e|e.to_string())?;
            let slots = plan.tensors(device);
            let pairs = model.pair_features(&encoded,&slots);
            let facts = if has_mentions { crate::guidance::unknown_facts(&plan) }
                else { vec![vec![crate::guidance::record_facts(&example.record)]] };
            let state = crate::guidance::run_guided_episode(model,config,&plan,&slots,&pairs,&cache,None,&facts,|_|{})?.state;
            let relation = host(state.relation);
            for (k,slot) in plan.rows()[0].iter().enumerate() {
                if let Some(gold) = gold.get(&(slot.subject,slot.object)) {
                    let confidence = has_mentions.then_some(f64::from(document.entities[slot.subject].confidence*document.entities[slot.object].confidence));
                    rows.push(make(field,relation[k*labels..(k+1)*labels].iter().map(|&p|f64::from(p)).collect(),gold.iter().copied().collect(),confidence));
                }
            }
            let bank = PointerBank::from_plan(&plan,&pairs,model.denoiser.pointer_head.none.val());
            let output = crate::guidance::run_guided_episode(model,config,&plan,&slots,&pairs,&cache,Some(&bank),&facts,|_|{})?;
            let pointer_relation = host(output.state.relation);
            let pointers = output.pointers.expect("pointer inference returns pointer state");
            let subject = host(pointers.subject);
            let object = host(pointers.object);
            let e = bank.none+1;
            let argmax = |p:&[f32]| p.iter().enumerate().max_by(|a,b| a.1.total_cmp(b.1)).expect("nonempty pointer distribution").0;
            for (k,slot) in plan.rows()[0].iter().enumerate() {
                let sp = &subject[k*e..(k+1)*e]; let op = &object[k*e..(k+1)*e];
                if gold.contains_key(&(slot.subject,slot.object)) {
                    for (probabilities,index) in [(sp,slot.subject),(op,slot.object)] {
                        let alternatives = if has_mentions {
                            matches.iter().filter(|set|set.contains(&index)).flat_map(|set|set.iter().copied()).collect::<BTreeSet<_>>().into_iter().collect()
                        } else { vec![index] };
                        rows.push(make(CalibrationField::Pointer,probabilities.iter().map(|&p|f64::from(p)).collect(),alternatives,None));
                    }
                }
                let (s,o) = (argmax(sp),argmax(op));
                if s==bank.none || o==bank.none || s==o { continue; }
                if let Some(gold) = gold.get(&(s,o)) {
                    let confidence = has_mentions.then_some(f64::from(document.entities[s].confidence*document.entities[o].confidence));
                    rows.push(make(CalibrationField::MaskedRelation,pointer_relation[k*labels..(k+1)*labels].iter().map(|&p|f64::from(p)).collect(),gold.iter().copied().collect(),confidence));
                }
            }
        }
    }
    Ok(rows)
}

fn seed(base: u64, step: usize, micro: usize) -> u64 {
    let mut x = base ^ (step as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (micro as u64).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}



fn update_cuda_memory_metrics(metrics: &mut Value) {
    #[cfg(feature = "cuda")]
    {
        let usage = burn::cubecl::cuda::cuda_memory_usage();
        for (key, value) in [
            ("cuda_pool_current_bytes", usage.committed_bytes),
            ("cuda_pool_peak_bytes", usage.peak_committed_bytes),
            ("cuda_reserved_current_bytes", usage.reserved_bytes),
            ("cuda_reserved_peak_bytes", usage.peak_reserved_bytes),
        ] {
            if let Some(slot) = metrics.get_mut(key) { *slot = json!(value); }
            else { metrics[key] = json!(value); }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = metrics;
}
fn gpu_metrics() -> Value {
    let result = std::process::Command::new("nvidia-smi").args(["--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]).output();
    let mut metrics = match result {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            let values: Vec<Option<f64>> = text.lines().next().unwrap_or("").split(',').map(|v| v.trim().parse().ok()).collect();
            json!({"utilization_percent":values.first().copied().flatten(),"used_mib":values.get(1).copied().flatten(),"total_mib":values.get(2).copied().flatten(),"mem_available_bytes":memory_available()})
        }
        _ => json!({"utilization_percent":null,"used_mib":null,"total_mib":null,"mem_available_bytes":memory_available()}),
    };
    update_cuda_memory_metrics(&mut metrics);
    #[cfg(feature = "cuda")]
    {
        metrics["cuda_memory_semantics"] = json!("process CUDA backing pages including retained CubeCL pool; excludes context/driver/pinned CPU; reserved includes in-flight requests");
    }
    metrics
}

fn log(file: &mut File, mut value: Value) -> Result<(), String> {
    value["unix_time"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs_f64());
    writeln!(file, "{value}").and_then(|_| file.flush()).map_err(|e| e.to_string())
}

pub fn production_train(options: &ProductionOptions) -> Result<(), String> {
    if options.throughput_only && !options.trial {
        return Err("throughput_only is restricted to explicitly marked trials".into());
    }
    if options.steps == 0 || options.phase1_steps == 0 || options.phase1_steps >= options.steps || options.batch_documents == 0 || options.accumulation == 0 || options.workers == 0 || options.validation_per_shard == 0 || options.eval_interval == 0 || options.row_slots == 0 || options.max_padded_tokens == 0 || options.max_padded_slots == 0 || !options.checkpoint_minutes.is_finite() || options.checkpoint_minutes <= 0.0 || !options.learning_rate.is_finite() || options.learning_rate <= 0.0 || options.memory_headroom_bytes < MINIMUM_RESERVE_BYTES {
        return Err("invalid production schedule/batch/worker/evaluation options".into());
    }
    let encoder_limit = dre_encoder::EncoderConfig::new().max_tokens;
    if options.row_tokens == 0 || options.row_tokens > encoder_limit {
        return Err(format!("row_tokens must be in 1..={encoder_limit}"));
    }
    cleanup_incomplete_bundles(&options.output).map_err(|e| e.to_string())?;
    STOP.store(false, Ordering::Relaxed);
    let memory_guard = MemoryGuard::start(options.memory_headroom_bytes, &STOP)?;
    unsafe { signal(15, stop); signal(2, stop); }
    let device = gpu_device().autodiff();
    let plain = gpu_device();
    let latest = options.output.join("latest");
    let bundled_tokenizer = latest.join(TOKENIZER_CONFIG_FILE);
    let mut loader_config = options.loader_config();
    if latest.exists() { loader_config.tokenizer_config = bundled_tokenizer.clone(); }
    let (config, mut model, tokenizer_files, tokenizer, mut state) = if latest.exists() {
        let bundle = load_bundle(&latest, &device).map_err(|e| e.to_string())?;
        let state = read_resume(&latest).map_err(|e| e.to_string())?;
        if state.packing_policy != PACKING_POLICY { return Err("checkpoint physical planning/RNG policy differs from this executable".into()); }
        if state.token_budget_schedule == options.trial {
            return Err("resume schedule termination policy differs from checkpoint".into());
        }
        if serde_json::to_value(&bundle.config.guidance).map_err(|e|e.to_string())?
            != serde_json::to_value(&options.guidance).map_err(|e|e.to_string())? {
            return Err("resume guidance options differ from checkpoint".into());
        }
        if state.validation_per_shard != options.validation_per_shard
            || state.selection_mode != options.selection_mode
            || bundle.config.train.adaptive_refinement != options.adaptive_refinement
            || bundle.config.train.masked_pointer_training != options.masked_pointer_training
            || bundle.config.train.pointer_loss_weight != options.pointer_loss_weight
            || bundle.config.train.span_loss_weight != options.span_loss_weight
            || bundle.config.train.energy_rank_weight != options.energy_rank_weight
            || bundle.config.train.energy_rank_margin != options.energy_rank_margin {
            return Err("resume feature-training or validation options differ from checkpoint".into());
        }
        if state.total_steps != options.steps || state.phase1_steps != options.phase1_steps || state.rng_seed != options.seed || state.accumulation != options.accumulation || state.batch_documents != options.batch_documents || state.packing != options.packing_limits(&bundle.config) || bundle.config.encoder.precision != options.precision || bundle.config.train.optimizer.learning_rate != options.learning_rate || bundle.config.train.optimizer.warmup_steps != options.warmup_steps {
            return Err("resume options differ from saved schedule, RNG, precision or batch layout".into());
        }
        (bundle.config, bundle.model, bundle.tokenizer_files, bundle.tokenizer, state)
    } else {
        let (files, tokenizer) = TokenizerFiles::read(&options.tokenizer).map_err(|e| e.to_string())?;
        if !options.trial && tokenizer.vocab_size() != 131072 { return Err("production requires the 131072-piece tokenizer; fixture models only allowed for explicitly marked trials".into()); }
        let labels = Loader::discover(&loader_config)?;
        let ontology = OntologyConfig::new(labels, "NO_RELATION".into()).with_version("prepared-native-v1".into());
        let text = TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
        let mut config = RelationExtractorConfig::for_tokenizer(text, ontology);
        config.encoder = config.encoder.with_precision(options.precision);
        config.pairs = config.pairs.with_precision(options.precision);
        config.baseline = config.baseline.with_precision(options.precision);
        config.denoiser = config.denoiser.with_precision(options.precision);
        config.train.optimizer.learning_rate = options.learning_rate;
        config.train.optimizer.warmup_steps = options.warmup_steps;
        config.train.adaptive_refinement = options.adaptive_refinement;
        config.train.masked_pointer_training = options.masked_pointer_training;
        config.train.pointer_loss_weight = options.pointer_loss_weight;
        config.train.span_loss_weight = options.span_loss_weight;
        config.train.energy_rank_weight = options.energy_rank_weight;
        config.train.energy_rank_margin = options.energy_rank_margin;
        config.guidance = options.guidance.clone();
        config.train.max_document_tokens = encoder_limit;
        config.train.packed_row_tokens = encoder_limit;
        config.train.model_seed = options.seed;
        config.train.sampling_seed = options.seed;
        config.train.precision = format!("{:?}; FP32 master parameters, AdamW state and sensitive reductions", options.precision);
        device.seed(options.seed);
        let model = config.init(&device).map_err(|e| e.to_string())?;
        model.visit(&mut InitializeParameters);
        let state = ResumeState { version:4,next_step:0,total_steps:options.steps,phase1_steps:options.phase1_steps,phase1_finished_at:None,elapsed_seconds:0.0,consumed_tokens:0,rng_seed:options.seed,accumulation:options.accumulation,batch_documents:options.batch_documents,packing:options.packing_limits(&config),packing_policy:PACKING_POLICY.into(),best_f1:None,baseline_best_f1:None,selection_phase:None,selection_mode:options.selection_mode,latest_f1:None,loader:Value::Null,self_conditioning:dre_relations::SelfConditioningSchedule::new(config.train.self_conditioning.clone()),validation_identity:String::new(),validation_per_shard:options.validation_per_shard,token_budget_schedule:!options.trial };
        (config, model, files, tokenizer, state)
    };
    config.validate().map_err(|e| e.to_string())?;
    let limits = options.packing_limits(&config);
    let mut loader = if state.loader.is_null() { Loader::new(loader_config.clone(), &config.ontology)? } else {
        Loader::restore(loader_config.clone(), &config.ontology, serde_json::from_value::<LoaderState>(state.loader.clone()).map_err(|e| e.to_string())?)?
    };
    let validation_set = fixed_validation(&loader_config, &config.ontology, options.validation_per_shard)?;
    let validation_skips = validation_set.skipped;
    let (mut heldout, mut checked): (Vec<_>, Vec<_>) = validation_set.examples.into_iter().partition(|example| example.record.split == "validation");
    if heldout.is_empty() { return Err("no native validation documents".into()); }
    let order = |example: &ProductionExample| (example.tokenized.len() / 32, example.candidate_pairs.len() / 32);
    heldout.sort_by_key(order);
    checked.sort_by_key(order);
    let identity = dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&heldout.iter().chain(&checked).map(|e| &e.record).collect::<Vec<_>>()).map_err(|e| e.to_string())?));
    if !state.validation_identity.is_empty() && state.validation_identity != identity { return Err("fixed validation subset changed since checkpoint".into()); }
    state.validation_identity = identity;
    let pad = tokenizer.special_id("<pad>").unwrap_or(0);
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_beta_1(config.train.optimizer.beta_1 as f32).with_beta_2(config.train.optimizer.beta_2 as f32).with_epsilon(config.train.optimizer.epsilon as f32).with_weight_decay(config.train.optimizer.weight_decay as f32).init();
    if latest.exists() { optimizer = optimizer.load(latest.join(OPTIMIZER_FILE)).map_err(|e| format!("optimizer load: {e:?}"))?; }
    if options.output.join("best").exists() {
        let saved = read_resume(&options.output.join("best")).map_err(|e| e.to_string())?;
        if saved.selection_phase != Some(2) || saved.selection_mode != state.selection_mode {
            return Err("existing best has incompatible extraction selection phase or mode".into());
        }
        let saved_best = saved.best_f1;
        state.best_f1 = match (state.best_f1, saved_best) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        state.selection_phase=Some(2);
    }
    std::fs::create_dir_all(&options.output).map_err(|e| e.to_string())?;
    let mut metrics = OpenOptions::new().create(true).append(true).open(options.output.join("metrics.jsonl")).map_err(|e| e.to_string())?;
    log(&mut metrics,json!({"kind":"start","resume_step":state.next_step,"precision":config.train.precision,"options":options,"validation_identity":state.validation_identity,"validation_skipped":validation_skips,"native_validation_documents":heldout.len(),"checked_diagnostic_documents":checked.len()}))?;
    let run_started = Instant::now();
    let previous_elapsed = state.elapsed_seconds;
    let mut last_checkpoint = Instant::now();
    let mut last_gpu = Instant::now();
    let mut telemetry = gpu_metrics();
    let no_tables = HashSet::new();
    if !latest.exists() && !options.throughput_only {
        plain.seed(seed(state.rng_seed, 0, usize::MAX));
        let evaluated = Instant::now();
        let report = validation(&model.valid(), &config, &heldout, 1, &limits, pad, &plain,&tokenizer_files,state.selection_mode)?;
        let f1 = report["f1"].as_f64().expect("validation F1");
        state.record_selection(1,f1);
        state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
        state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
        log(&mut metrics, json!({"kind":"eval","step":0,"phase":1,"seconds":evaluated.elapsed().as_secs_f64(),"metrics":report,"f1":f1}))?;
        save_production_bundle(&options.output, "latest", &model, &config, &tokenizer_files, &optimizer, &state, None).map_err(|e| e.to_string())?;
        log(&mut metrics, json!({"kind":"checkpoint","bundle":"latest","step":0}))?;
        last_checkpoint = Instant::now();
    }
    let mut exhausted = false;
    while (!options.trial || state.next_step < state.total_steps) && !STOP.load(Ordering::Relaxed) {
        let step = state.next_step;
        if options.trial && step >= state.phase1_steps && state.phase1_finished_at.is_none() {
            state.phase1_finished_at = Some(step);
        }
        let phase = if state.phase1_finished_at.is_none() {1} else {2};
        let started = Instant::now();
        let load_started = Instant::now();
        let mut examples = Vec::with_capacity(options.batch_documents * options.accumulation);
        let mut logical_batches = 0usize;
        for _ in 0..options.accumulation {
            let logical = loader.next_batch(phase)?;
            if logical.is_empty() { exhausted = true; break; }
            examples.extend(logical);
            logical_batches += 1;
        }
        let loader_wait_seconds = load_started.elapsed().as_secs_f64();
        if examples.is_empty() {
            if phase == 1 {
                state.phase1_finished_at = Some(step);
                state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
                state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
                save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|e| e.to_string())?;
                log(&mut metrics,json!({"kind":"phase_transition","step":step,"phase":2,"reason":"phase1_data_budget_exhausted"}))?;
                exhausted = false;
                continue;
            }
            break;
        }
        let masses: Vec<_> = examples.iter().map(|example| supervision_mass(&example.candidate_pairs, &example.gold, config.no_relation_label(), config.train.denoiser.no_relation_weight)).collect();
        let total_relation_mass = masses.iter().map(|mass| mass.relation).sum::<f64>();
        let total_evidence_mass = masses.iter().map(|mass| mass.evidence).sum::<f64>();
        let total_subject_mass = masses.iter().map(|mass| mass.subject).sum::<f64>();
        let total_object_mass = masses.iter().map(|mass| mass.object).sum::<f64>();
        if total_relation_mass <= 0.0 { return Err("loader emitted no supervised candidate mass".into()); }
        let plans = physical_plans(&examples, &limits)?;
        let mut accumulator = GradientsAccumulator::<RelationExtractor>::new();
        let mut loss_value = 0.0;
        let mut relation_value = 0.0;
        let mut evidence_value = 0.0;
        let mut pointer_value = 0.0;
        let mut span_value = 0.0;
        let mut energy_value = 0.0;
        let mut tokens = 0usize;
        let mut slots = 0usize;
        let mut shapes = Vec::with_capacity(plans.len());
        let frozen = (phase == 2).then(|| (model.encoder.valid(), model.pairs.valid()));
        let profile_components = options.profile_encoder && (step == 1 || step == state.phase1_steps + 1);
        let mut encoder_seconds = 0.0;
        let mut relation_seconds = 0.0;
        let mut backward_seconds = 0.0;
        for (micro, physical) in plans.iter().enumerate() {
            let micro_seed = seed(state.rng_seed, step, micro);
            device.seed(micro_seed);
            let mut rng = StdRng::seed_from_u64(micro_seed);
            let batch = make_batch(&examples, &config, physical, pad, &device)?;
            if batch.inputs.plan.slot_count() == 0 { return Err("physical batch has no supervised slots".into()); }
            let mass = physical.placement.iter().flatten().fold(SupervisionMass::default(), |sum, &index| SupervisionMass {
                relation:sum.relation+masses[index].relation,evidence:sum.evidence+masses[index].evidence,
                subject:sum.subject+masses[index].subject,object:sum.object+masses[index].object });
            let relation_weight = mass.relation / total_relation_mass;
            let evidence_weight = if total_evidence_mass == 0.0 {0.0} else {mass.evidence / total_evidence_mass};
            let inputs = &batch.inputs;
            shapes.push(json!({"rows":inputs.layout.host.batch(),"tokens_per_row":physical.tokens,"slots_per_row":physical.slots_per_row,"padded_slots":inputs.layout.host.batch()*physical.slots_per_row,"real_slots":inputs.plan.slot_count(),"graph_edges":inputs.slots.graph_edges.dims()[0],"oversized_document":physical.oversized_document,"nonpadding_tokens":batch.tokens}));
            if profile_components { plain.sync().map_err(|error| format!("profile sync: {error:?}"))?; }
            let encode_started = Instant::now();
            let (encoded, profile) = if phase == 1 {
                encode_observed(&model.encoder, &inputs.input_ids, &inputs.layout, &config, &plain, options.profile_encoder && step == 1 && micro == 0)?
            } else {
                let layout = BatchLayout {
                    host:inputs.layout.host.clone(), doc_start:inputs.layout.doc_start.clone().inner(),
                    doc_end:inputs.layout.doc_end.clone().inner(), valid:inputs.layout.valid.clone().inner(),
                };
                encode_observed(&frozen.as_ref().expect("phase2 frozen encoder").0, &inputs.input_ids.clone().inner(), &layout, &config, &plain, false)?
            };
            if profile_components {
                plain.sync().map_err(|error| format!("encoder profile sync: {error:?}"))?;
                encoder_seconds += encode_started.elapsed().as_secs_f64();
            }
            if let Some(mut profile) = profile {
                profile["kind"] = json!("encoder_profile"); profile["step"] = json!(step); profile["microbatch"] = json!(micro);
                log(&mut metrics,profile)?;
            }
            let relation_started = Instant::now();
            let proposal_loss = if config.train.span_loss_weight > 0.0 {
                Some(proposer_training_loss(&model,encoded.h_final.clone().autodiff(),&examples,batch.placement,examples.len(),&device))
            } else { None };
            let (relation, evidence, pointer, energy) = if phase == 1 {
                let logits = model.baseline_logits(&encoded, &inputs.layout, &inputs.slots, config.train.slot_chunk);
                (relation_loss(logits, &batch.targets.tensors(&device), 1.0), None, None, None)
            } else {
                let objective=phase2_objective(&model,&config,&batch,encoded,&frozen.as_ref().expect("phase2 frozen pairs").1,
                    &state.self_conditioning,&mut rng,&device)?;
                (objective.relation,Some(objective.evidence),objective.pointer,objective.energy)
            };
            // Relation and evidence have different denominators. Preserve both full-effective-batch means.
            let mut loss = match &evidence {
                Some(evidence) if evidence_weight > 0.0 => relation.clone().mul_scalar(relation_weight) + evidence.clone().mul_scalar(evidence_weight * config.train.denoiser.evidence_loss_weight),
                _ => relation.clone().mul_scalar(relation_weight),
            };
            let pointer_term = pointer.map(|(subject,object)| {
                let subject = if total_subject_mass>0.0 {subject.numerator/total_subject_mass} else {Tensor::zeros([1],&device)};
                let object = if total_object_mass>0.0 {object.numerator/total_object_mass} else {Tensor::zeros([1],&device)};
                (subject+object)*config.train.pointer_loss_weight
            }).unwrap_or_else(|| Tensor::zeros([1],&device));
            let span_term = proposal_loss.map(|value| value.mul_scalar(config.train.span_loss_weight))
                .unwrap_or_else(|| Tensor::zeros([1],&device));
            let energy_term = energy.map(|value| {
                let documents = physical.placement.iter().flatten().filter(|&&index| !examples[index].candidate_pairs.is_empty()).count();
                let total = examples.iter().filter(|example| !example.candidate_pairs.is_empty()).count();
                value.mul_scalar(config.train.energy_rank_weight * documents as f64 / total.max(1) as f64)
            }).unwrap_or_else(|| Tensor::zeros([1],&device));
            loss = loss + pointer_term.clone() + span_term.clone() + energy_term.clone();
            let parts = vec![loss.clone().inner(),relation.inner(),
                evidence.map(|value|value.inner()).unwrap_or_else(||Tensor::zeros([1],&plain)),
                pointer_term.inner(),span_term.inner(),energy_term.inner()];
            let values = host(Tensor::cat(parts,0));
            if values.iter().any(|value| !value.is_finite()) { return Err(format!("non-finite loss at step{step}/micro{micro}: {values:?}")); }
            if profile_components { relation_seconds += relation_started.elapsed().as_secs_f64(); }
            let backward_started = Instant::now();
            let grads = GradientsParams::from_grads(loss.backward(),&model);
            accumulator.accumulate(&model,grads);
            if profile_components {
                plain.sync().map_err(|error| format!("backward profile sync: {error:?}"))?;
                backward_seconds += backward_started.elapsed().as_secs_f64();
            }
            loss_value += f64::from(values[0]);
            relation_value += f64::from(values[1]) * relation_weight;
            evidence_value += f64::from(values.get(2).copied().unwrap_or(0.0)) * evidence_weight;
            pointer_value += f64::from(values[3]);
            span_value += f64::from(values[4]);
            energy_value += f64::from(values[5]);
            tokens += batch.tokens;
            slots += inputs.plan.slot_count();
        }
        drop(frozen);
        let optimizer_started = Instant::now();
        let (grads,_,norm) = clip_and_split(&model,accumulator.grads(),&no_tables,1.0);
        if !norm.is_finite() { return Err(format!("non-finite gradient norm at step {step}")); }
        let lr = config.train.optimizer.learning_rate_at(step,state.total_steps);
        model = optimizer.step(lr,model,grads);
        plain.sync().map_err(|e| format!("device sync: {e:?}"))?;
        let optimizer_seconds = optimizer_started.elapsed().as_secs_f64();
        if phase == 2 { state.self_conditioning.record_loss(loss_value); }
        state.next_step += 1;
        state.consumed_tokens += tokens as u64;
        state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
        let seconds = started.elapsed().as_secs_f64();
        if last_gpu.elapsed().as_secs() >= 30 { telemetry = gpu_metrics(); last_gpu = Instant::now(); }
        telemetry["mem_available_bytes"] = json!(memory_available());
        update_cuda_memory_metrics(&mut telemetry);
        log(&mut metrics,json!({"kind":"step","step":state.next_step,"phase":phase,"loss":loss_value,"relation_loss":relation_value,"evidence_loss":if phase==2 {Some(evidence_value)} else {None},"pointer_loss_contribution":pointer_value,"span_loss_contribution":span_value,"energy_loss_contribution":energy_value,"gradient_norm":norm,"learning_rate":lr,"tokens":tokens,"tokens_per_second":tokens as f64/seconds,"consumed_tokens":state.consumed_tokens,"seconds":seconds,"elapsed_seconds":state.elapsed_seconds,"f1":state.latest_f1,"gpu":telemetry,"memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes(),"slots":slots,"logical_batches":logical_batches,"physical_microbatches":plans.len(),"physical_shapes":shapes,"loader_wait_seconds":loader_wait_seconds,"optimizer_and_pending_backward_seconds":optimizer_seconds,"component_profile":if profile_components {Some(json!({"encoder_seconds":encoder_seconds,"relation_seconds":relation_seconds,"backward_seconds":backward_seconds,"semantics":"synchronized_components; profiling_changes_fusion"}))} else {None},"data_mix":loader.realized_mix()}))?;
        if memory_guard.checkpoint_requested() || memory_available().is_some_and(|available| available < options.memory_headroom_bytes.saturating_add(5_000_000_000)) {
            STOP.store(true,Ordering::Relaxed);
            state.loader = loader_snapshot(&loader,&bundled_tokenizer)?;
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|error| error.to_string())?;
            return Err("memory guard requested a checkpoint and stop before reserve pressure".into());
        }
        let last = options.trial && state.next_step == state.total_steps;
        let phase_end = options.trial && state.next_step == state.phase1_steps;
        if !options.throughput_only && (last || phase_end || state.next_step % options.eval_interval == 0) {
            plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
            let started = Instant::now();
            let report = validation(&model.valid(),&config,&heldout,phase,&limits,pad,&plain,&tokenizer_files,state.selection_mode)?;
            let f1 = report["f1"].as_f64().expect("validation F1");
            state.latest_f1 = Some(f1);
            log(&mut metrics,json!({"kind":"eval","step":state.next_step,"phase":phase,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"f1":f1}))?;
            if state.record_selection(phase,f1) {
                state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
                state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
                let calibration = if phase == 2 {
                    Some(calibration_examples(&model.valid(),&config,&heldout,phase,&limits,pad,&plain)?)
                } else { None };
                save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&state,calibration.as_deref()).map_err(|e| e.to_string())?;
                log(&mut metrics,json!({"kind":"checkpoint","bundle":"best","step":state.next_step,"f1":f1}))?;
                if !checked.is_empty() {
                    let started = Instant::now();
                    let report = validation(&model.valid(),&config,&checked,phase,&limits,pad,&plain,&tokenizer_files,state.selection_mode)?;
                    log(&mut metrics, json!({"kind":"diagnostics","step":state.next_step,"phase":phase,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"selection":false,"reason":"new_native_validation_best"}))?;
                }
            }
        }
        if last || phase_end || last_checkpoint.elapsed().as_secs_f64() >= options.checkpoint_minutes*60.0 {
            state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
            state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
            save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,None).map_err(|e| e.to_string())?;
            last_checkpoint = Instant::now();
            log(&mut metrics,json!({"kind":"checkpoint","bundle":"latest","step":state.next_step}))?;
        }
    }
    state.loader = loader_snapshot(&loader, &bundled_tokenizer)?;
    state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
    let phase2 = state.phase() == 2;
    plain.seed(seed(state.rng_seed,state.next_step,usize::MAX));
    let calibration = if !options.throughput_only && phase2 && !STOP.load(Ordering::Relaxed) && !memory_guard.checkpoint_requested() {
        Some(calibration_examples(&model.valid(),&config,&heldout,2,&limits,pad,&plain)?)
    } else { None };
    if !options.trial && exhausted && phase2 && !STOP.load(Ordering::Relaxed) && !memory_guard.checkpoint_requested() {
        let started = Instant::now();
        let report = validation(&model.valid(),&config,&heldout,2,&limits,pad,&plain,&tokenizer_files,state.selection_mode)?;
        let f1 = report["f1"].as_f64().expect("validation F1");
        state.latest_f1 = Some(f1);
        log(&mut metrics,json!({"kind":"eval","step":state.next_step,"phase":2,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"f1":f1,"reason":"final_token_budget_exhausted"}))?;
        if state.record_selection(2,f1) {
            state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
            save_production_bundle(&options.output,"best",&model,&config,&tokenizer_files,&optimizer,&state,calibration.as_deref()).map_err(|e|e.to_string())?;
            log(&mut metrics,json!({"kind":"checkpoint","bundle":"best","step":state.next_step,"f1":f1}))?;
            if !checked.is_empty() {
                let started = Instant::now();
                let report = validation(&model.valid(),&config,&checked,2,&limits,pad,&plain,&tokenizer_files,state.selection_mode)?;
                log(&mut metrics,json!({"kind":"diagnostics","step":state.next_step,"phase":2,"seconds":started.elapsed().as_secs_f64(),"metrics":report,"selection":false,"reason":"new_native_validation_best"}))?;
            }
        }
    }
    state.elapsed_seconds = previous_elapsed + run_started.elapsed().as_secs_f64();
    save_production_bundle(&options.output,"latest",&model,&config,&tokenizer_files,&optimizer,&state,calibration.as_deref()).map_err(|e| e.to_string())?;
    log(&mut metrics,json!({"kind":if STOP.load(Ordering::Relaxed) {"stopped"} else {"complete"},"step":state.next_step,"planned_steps":state.total_steps,"elapsed_seconds":state.elapsed_seconds,"tokens":state.consumed_tokens,"best_f1":state.best_f1,"baseline_best_f1":state.baseline_best_f1,"selection_phase":state.selection_phase,"selection_mode":state.selection_mode,"data_budget_exhausted":exhausted,"gpu":gpu_metrics(),"memory":memory_snapshot(),"minimum_available_bytes":memory_guard.minimum_available_bytes()}))?;
    if memory_guard.checkpoint_requested() { return Err("memory guard requested graceful checkpoint exit".into()); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{label_set_counts, supervision_mass};
    use dre_relations::GoldRelation;
    #[test]
    fn production_cannot_disable_validation_for_throughput() {
        let options = super::ProductionOptions {throughput_only:true,trial:false,..Default::default()};
        assert_eq!(super::production_train(&options).unwrap_err(),"throughput_only is restricted to explicitly marked trials");
    }
    #[test]
    fn categorical_predictions_score_every_gold_relation() {
        assert_eq!(label_set_counts(2, &[2, 3], 0), [1, 0, 1]);
        assert_eq!(label_set_counts(4, &[2, 3], 0), [0, 1, 2]);
        assert_eq!(label_set_counts(0, &[2, 3], 0), [0, 0, 2]);
        assert_eq!(label_set_counts(0, &[0], 0), [0, 0, 0]);
        assert_eq!(label_set_counts(2, &[0], 0), [0, 1, 0]);
    }

    #[test]
    fn physical_groups_preserve_distinct_relation_and_evidence_denominators() {
        let candidates = [(0,1),(1,0),(0,2)];
        let gold = [
            GoldRelation {row:0,document:0,subject:0,object:1,label:2,evidence:Some(dre_relations::TokenSpan::new(1,3))},
            GoldRelation {row:0,document:0,subject:0,object:1,label:3,evidence:Some(dre_relations::TokenSpan::new(4,5))},
            GoldRelation {row:0,document:0,subject:1,object:0,label:0,evidence:None},
        ];
        let mass = supervision_mass(&candidates,&gold,0,0.25);
        assert_eq!(mass.relation,1.5);
        assert_eq!(mass.evidence,1.0);
        let first = supervision_mass(&candidates[..1],&gold,0,0.25);
        let second = supervision_mass(&candidates[1..],&gold,0,0.25);
        assert_eq!(first.relation + second.relation,mass.relation);
        assert_eq!(first.evidence + second.evidence,mass.evidence);
    }
}

#[cfg(test)]
#[path = "production_loop_regressions.rs"]
mod review_regressions;
