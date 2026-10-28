//! Source-anchored extraction with fixed provided entities or full-source boundary queries (EXP-004).
//!
//! Raw UTF-8 bytes and entity mentions (raw byte spans) in, spec §9 JSON out. The source bytes are snapshotted
//! with their sha256 and the token ids are copied before the encoder runs; after **every** denoising step both are
//! compared with their snapshots, and every entity and evidence span of the output is checked to slice the
//! original bytes. Nothing is decoded from the vocabulary: surfaces exist only as slices of the source.

use std::fmt;
use std::path::Path;

use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::{Candidates, SourcePointerContext, SlotPlan, decode};
use dre_text::source::sha256;
use dre_text::{
    AnnotationOverlay, ByteSpan, ExtractionOutput, Ontology, SentencePieceTokenizer, SlotFields, SourceText,
};
use serde::{Deserialize, Serialize};

use crate::config::RelationExtractorConfig;
use crate::model::RelationExtractor;
use crate::text::{TokenizedSource, tokens_to_raw};
use crate::train::checkpoint_bundle::{BundleError, BundleManifest, MANIFEST_FILE, load_bundle};
use crate::proposal_identity::{inference_proposal_uniforms,inference_action_uniforms};

use crate::eval::calibration::{self, Calibration, CalibrationField};

mod rounds;
pub use rounds::{RefinementDiagnostics,RoundReadout,RoundFact,RoundCommitmentStatistics};
#[cfg(all(test,feature="cuda"))]
mod probability_integrity;
#[cfg(test)]
mod a5_chain_tests;
/// Entity availability and annotation task are explicit and never inferred from pointer predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionMode { ProvidedEntities, ProposedEntities }

/// One provided entity: an id and its mention spans in raw source bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityMentions {
    pub id: String,
    pub mentions: Vec<SpanInput>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanInput {
    pub start_byte: usize,
    pub end_byte: usize,
}

/// The entity mentions file: `{"entities": [{"id": "e1", "mentions": [{"start_byte": 0, "end_byte": 5}]}]}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityMentionsFile {
    pub entities: Vec<EntityMentions>,
}

/// Source and id checks after one denoising step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StepCheck {
    /// 1-based refinement step.
    pub step: usize,
    /// sha256 of the caller's raw bytes and of the held snapshot both equal the sha256 taken before encoding.
    pub source_unchanged: bool,
    /// The device `input_ids` read back equal the copy taken before encoding.
    pub input_ids_unchanged: bool,
}

/// Selected mentions and a positive predicate proposal for every valid BoundaryPair query.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SlotReport {
    pub subject_entity_id:String,
    pub object_entity_id:String,
    pub subject_span:ByteSpan,
    pub object_span:ByteSpan,
    /// Positive predicate proposal, also retained for non-emitted query diagnostics.
    pub predicate_id:String,
    pub emitted:bool,
    pub fact_probability:f32,
    pub duplicate_representative:Option<usize>,
    pub hard_constraint_repair:bool,
    #[serde(skip_serializing_if="Option::is_none")]
    pub calibrated_relation_probability:Option<f32>,
    pub raw_score:f32,
    /// Current last-call circuit P(R | exact selected endpoint tokens), excluding R commitment.
    pub distribution:Vec<f32>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub calibrated_distribution:Option<Vec<f32>>,
    pub boundary_probabilities:[f32;2],
    pub boundary_none_probabilities:[f32;2],
    /// Actual learned option index; null when this role was supplied and never scored.
    pub boundary_selected_options:[Option<usize>;2],
    /// Endpoint readouts (hard points for committed fields); never used to rewrite committed bytes.
    pub pointer_distributions:[Vec<f32>;4],
    pub byte_offsets:[usize;4],
}

/// Result of one extraction.
#[derive(Debug, Clone)]
pub struct Extraction {
    pub output: ExtractionOutput,
    pub step_checks: Vec<StepCheck>,
    pub slots: Vec<SlotReport>,
    /// Cached Fact scores for terminal fact rows, including Boundary NONE; retained NR has no row.
    /// Diagnostic-only; not a second inference path or an output gate.
    pub terminal_fact_probabilities:Vec<f32>,
    pub input_ids: Vec<u32>,
    pub mode: ExtractionMode,
    pub average_refinement_steps: f64,
    pub slot_steps: Vec<usize>,
    pub energy_candidates: usize,
    pub output_diagnostics:OutputDiagnostics,
    pub diagnostics: Option<ExtractionDiagnostics>,
    pub refinement:RefinementDiagnostics,
    pub round_readouts:Vec<RoundReadout>,
    pub mention_bank:Option<crate::mentions_first::MentionBankCounts>,
    pub mention_union:Vec<crate::mentions_first::UnionMention>,
}

/// Actual learned output decisions. These counters do not treat self-identity as rejection.
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub struct OutputDiagnostics {
    pub queries:u64,
    pub boundary_no_answer:u64,
    pub fact_rejected:u64,
    pub duplicate_removed:u64,
    pub hard_repaired:u64,
    pub retained_no_relation:u64,
    /// Queries omitted because their chosen spans have no circuit probability mass.
    pub zero_mass_relation:u64,
}

#[derive(Debug,Clone,Serialize)]
pub struct ThresholdReplayFact {
    pub query:usize,pub subject_span:Option<(usize,usize)>,pub object_span:Option<(usize,usize)>,
    pub predicate_id:String,pub emitted:bool,pub fact_probability:f32,
    pub duplicate_representative:Option<usize>,pub hard_constraint_repair:bool,
}
#[derive(Debug,Clone,Serialize)]
pub struct ThresholdReplay {
    pub threshold:f32,pub seconds:f64,pub facts:Vec<ThresholdReplayFact>,
    pub duplicate_pairs_scored:usize,pub energy_candidates:usize,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExtractionDiagnostics {
    pub fact_probabilities:Vec<f32>,
    pub duplicate_links:Vec<(usize,usize,f32)>,
    pub same_entity_links:Vec<(usize,usize,f32)>,
    pub mention_groups:Vec<usize>,
    pub duplicate_representatives:Vec<Option<usize>>,
    pub hard_repaired_queries:Vec<usize>,
    pub limited_search_conflicts:Vec<usize>,
    pub report_slot_indices:Vec<usize>,
    pub query_endpoints:Vec<crate::learned_output::QueryEndpoint>,
    pub threshold_replays:Vec<ThresholdReplay>,
}

/// Machine-readable verification report (`extract --report`). Only successful extractions have one: an
/// extraction whose output spans do not slice the source, or whose source/ids changed, is an error instead.
#[derive(Debug, Clone, Serialize)]
pub struct ExtractionReport<'a> {
    pub source_sha256: String,
    pub token_count: usize,
    pub refinement_steps: usize,
    pub step_checks: &'a [StepCheck],
    pub slots: &'a [SlotReport],
    pub mode: ExtractionMode,
    pub average_refinement_steps: f64,
    pub slot_steps: &'a [usize],
    pub energy_candidates: usize,
    pub calibration_status: &'a str,
    pub output_diagnostics:OutputDiagnostics,
    pub refinement:serde_json::Value,
    pub mention_bank:Option<&'a crate::mentions_first::MentionBankCounts>,
    pub mention_union:&'a [crate::mentions_first::UnionMention],
    #[serde(skip_serializing_if="Option::is_none")]
    pub learned_heads:Option<&'a ExtractionDiagnostics>,
}

#[derive(Debug)]
pub enum ExtractError {
    Bundle(BundleError),
    InvalidUtf8 { valid_up_to: usize },
    Tokenizer(String),
    Entity(String),
    /// The source tokenizes to no token (spec §4.1.2): there is no source position to read or annotate.
    EmptySource,
    /// The document has more tokens than the encoder accepts; long-document windows (PLAN D5 / M11) are not
    /// implemented.
    TooLong { tokens: usize, max_tokens: usize },
    /// Source bytes or token ids changed during denoising (must never happen).
    SourceChanged { step: usize, check: StepCheck },
    Output(String),
}

impl fmt::Display for ExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bundle(error) => write!(f, "{error}"),
            Self::InvalidUtf8 { valid_up_to } => write!(f, "input is not valid UTF-8 after byte {valid_up_to}"),
            Self::Tokenizer(error) => write!(f, "tokenizer: {error}"),
            Self::Entity(error) => write!(f, "entity mentions: {error}"),
            Self::EmptySource => write!(f, "invalid input: the source has no token to annotate"),
            Self::TooLong { tokens, max_tokens } => write!(
                f,
                "the document has {tokens} tokens; the encoder accepts {max_tokens} and long-document windows \
                 (PLAN D5 / M11) are not implemented"
            ),
            Self::SourceChanged { step, check } => write!(f, "denoising step {step} changed the source: {check:?}"),
            Self::Output(error) => write!(f, "output: {error}"),
        }
    }
}

impl std::error::Error for ExtractError {}

fn predicate_output_error(error:dre_text::OverlayError,query:usize,predicate:&str)->ExtractError{
    if matches!(&error,dre_text::OverlayError::InvalidConfidence(_)){
        ExtractError::Output(format!("{} relation raw_score; query={query}; predicate={predicate}; {error}",
            crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT))
    }else{ExtractError::Output(error.to_string())}
}

/// A loaded model ready for extraction, on the plain GPU device.
#[derive(Debug)]
pub struct Extractor {
    pub config: RelationExtractorConfig,
    pub model: RelationExtractor,
    pub tokenizer: SentencePieceTokenizer,
    pub ontology: Ontology,
    pub manifest: Option<BundleManifest>,
    pub calibration: Option<Calibration>,
    pub calibration_namespace: Option<String>,
    pub calibration_language: Option<String>,
    /// Optional ontology-compatible facts in the same order as supplied mentions.
    pub entity_facts: Option<Vec<dre_relations::factor_constraints::EntityFacts>>,
    pub capture_diagnostics:bool,
    /// Validation-only batched output-head readouts; never adds encoder or denoiser passes.
    pub record_round_readouts:bool,
    pub output_schema:Option<String>,
    device: Device,
}

fn read_ids(input_ids: &Tensor<2, Int>) -> Vec<i64> {
    input_ids.to_data().iter::<i64>().collect()
}


impl Extractor {
    /// Loads a checkpoint bundle onto the GPU (no autodiff).
    pub fn from_bundle(dir: &Path) -> Result<Self, ExtractError> {
        // Reject baseline-only bundles before initializing a device or allocating model parameters.
        let path=dir.join(MANIFEST_FILE);
        let bytes=std::fs::read(&path).map_err(|e|ExtractError::Bundle(BundleError::Io(path.clone(),e.to_string())))?;
        let manifest:BundleManifest=serde_json::from_slice(&bytes).map_err(|e|ExtractError::Bundle(BundleError::Json(path,e.to_string())))?;
        if manifest.phase < 2 {
            return Err(ExtractError::Output(format!("non-deployable phase-{} bundle: annotation denoiser is untrained; train phase 2 before extraction",manifest.phase)));
        }
        let device = gpu_device();
        let bundle = load_bundle(dir, &device).map_err(ExtractError::Bundle)?;
        let mut extractor = Self::new(bundle.config, bundle.model.valid(), bundle.tokenizer, device)?;
        extractor.manifest = Some(bundle.manifest);
        extractor.calibration = calibration::read_bundle(dir).map_err(ExtractError::Output)?;
        Ok(extractor)
    }

    /// Wraps an in-memory model (it is switched to validation mode).
    pub fn new(
        config: RelationExtractorConfig,
        model: RelationExtractor,
        tokenizer: SentencePieceTokenizer,
        device: Device,
    ) -> Result<Self, ExtractError> {
        let ontology = config.ontology.ontology().map_err(|error| ExtractError::Output(error.to_string()))?;
        Ok(Self { config, model: model.valid(), tokenizer, ontology, manifest: None, calibration: None,
            calibration_namespace:None,calibration_language:None,entity_facts:None,capture_diagnostics:false,record_round_readouts:false,output_schema:None,device })
    }


    /// Provided-entity extraction. Explicit empty entities means no relation candidates.
    pub fn extract(&self, source_id: &str, text_raw: &[u8], entities: &[EntityMentions]) -> Result<Extraction, ExtractError> {
        self.extract_mode(source_id, text_raw, Some(entities), ExtractionMode::ProvidedEntities)
    }

    /// One immutable source encoding, followed by fixed entities or learned full-source queries.
    pub fn extract_mode(&self, source_id: &str, text_raw: &[u8], provided: Option<&[EntityMentions]>,
        mode: ExtractionMode) -> Result<Extraction, ExtractError> {
        self.extract_mode_with_facts(source_id,text_raw,provided,mode,self.entity_facts.as_deref())
    }

    pub fn extract_mode_with_schema(&self,source_id:&str,text_raw:&[u8],provided:Option<&[EntityMentions]>,
        mode:ExtractionMode,facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str)
        ->Result<Extraction,ExtractError> {
        self.extract_mode_with_rounds(source_id,text_raw,provided,mode,facts,self.capture_diagnostics,&[],None,Some(output_schema))
    }

    /// Per-call facts let independent validation documents share immutable model/tokenizer state.
    /// Both public extraction and validation enter this same implementation.
    pub(crate) fn extract_mode_with_facts(&self, source_id: &str, text_raw: &[u8],
        provided: Option<&[EntityMentions]>, mode: ExtractionMode,
        supplied_facts: Option<&[dre_relations::factor_constraints::EntityFacts]>) -> Result<Extraction,ExtractError> {
        self.extract_mode_with_facts_observed(source_id,text_raw,provided,mode,supplied_facts,self.capture_diagnostics)
    }

    /// Optional traces observe the same decoding and guidance decisions.
    pub(crate) fn extract_mode_with_facts_observed(&self,source_id:&str,text_raw:&[u8],
        provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,capture:bool)
        ->Result<Extraction,ExtractError>{
        let schema=crate::schema_domain::schema_domain(&self.config,self.output_schema.as_deref()).map_err(ExtractError::Output)?;
        self.extract_mode_with_prechecks(source_id,text_raw,provided,mode,supplied_facts,capture,&[],schema.id())
    }
    /// Validation-only endpoint capture and downstream replay over one cached refinement episode.
    pub(crate) fn extract_mode_with_prechecks(&self,source_id:&str,text_raw:&[u8],
        provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,capture:bool,thresholds:&[f32],output_schema:&str)
        ->Result<Extraction,ExtractError>{
        self.extract_mode_with_rounds(source_id,text_raw,provided,mode,supplied_facts,capture,thresholds,None,Some(output_schema))
    }

    /// Equal-call supplied-entity validation only; the loaded A5 policy and calibration remain untouched.
    pub(crate) fn extract_provided_diagnostic(&self,source_id:&str,text_raw:&[u8],entities:&[EntityMentions],
        supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,steps:usize,output_schema:&str)->Result<Extraction,ExtractError> {
        if !self.config.is_a5()||steps!=8 {
            return Err(ExtractError::Output("the equal-call diagnostic requires A5 and exactly eight provided calls".into()));
        }
        self.extract_mode_with_rounds(source_id,text_raw,Some(entities),ExtractionMode::ProvidedEntities,supplied_facts,
            self.capture_diagnostics,&[],Some(steps),Some(output_schema))
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_mode_with_rounds(&self,source_id:&str,text_raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,capture:bool,thresholds:&[f32],
        provided_steps:Option<usize>,requested_schema:Option<&str>)->Result<Extraction,ExtractError> {
        use crate::learned_output::{ProvidedEntity,prepare_head_batch_observed,decide_outputs,decide_outputs_at_threshold};
        let profile=std::env::var("DRE_VALIDATION_PROFILE").as_deref()==Ok("1");
        let mut schedule=self.config.schedule();
        let schema=crate::schema_domain::schema_domain(&self.config,requested_schema).map_err(ExtractError::Output)?;
        if let Some(steps)=provided_steps {schedule.steps=steps;}
        if (mode==ExtractionMode::ProvidedEntities)!=provided.is_some(){
            return Err(ExtractError::Entity("provided_entities requires mentions; proposed_entities accepts source text only".into()));
        }
        if supplied_facts.is_some()&&provided.is_none(){return Err(ExtractError::Entity("entity facts require provided entities".into()));}
        let snapshot=sha256(text_raw);
        let source=SourceText::from_bytes(text_raw).map_err(|error|ExtractError::InvalidUtf8{valid_up_to:error.valid_up_to})?;
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|error|ExtractError::Tokenizer(format!("{error:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();
        if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        let frozen_ids=tokenized.ids().to_vec();let frozen_device_ids:Vec<_>=frozen_ids.iter().map(|&id|i64::from(id)).collect();
        debug_assert!(frozen_ids.iter().all(|&id|(id as usize)<self.config.encoder.embedding.vocab_size&&id<=i32::MAX as u32),
            "source token ID outside the embedding vocabulary or GPU i32 index range");
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(frozen_ids.iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),&self.device);
        let encoded=self.model.encode(&input_ids,&layout);let entities=provided.unwrap_or_default();
        if let Some(facts)=supplied_facts{
            if facts.len()!=entities.len()||facts.iter().zip(entities).any(|(fact,entity)|fact.id!=entity.id){
                return Err(ExtractError::Entity("entity facts must match provided entity IDs and order".into()));
            }
        }
        for entity in entities {for span in &entity.mentions {
            let raw=ByteSpan::new(span.start_byte,span.end_byte).map_err(|error|ExtractError::Entity(error.to_string()))?;
            source.check_span(raw).map_err(|error|ExtractError::Entity(error.to_string()))?;
        }}
        // Supplied inventories choose their learned alias before allocating the pair layout.
        let queries=if provided.is_some(){0}else{self.config.denoiser.source_queries.count(t)};
        let plan=if provided.is_some()&&entities.len()<2 {None}else {
            Some(SlotPlan::queries(&layout.host,&[vec![queries]]).map_err(|error|ExtractError::Entity(error.to_string()))?)
        };
        let field=if provided.is_some(){CalibrationField::Relation}else{CalibrationField::ProposedRelation};
        let calibration=self.calibration.as_ref().filter(|fit|provided_steps.is_none()&&fit.matches_policy(&self.config));
        let calibrate=|field,values:&[f32]|->Result<Option<Vec<f32>>,ExtractError>{
            let Some(fit)=calibration else{return Ok(None);};
            let Some(namespace)=fit.resolve_namespace(self.calibration_namespace.as_deref(),field).map_err(ExtractError::Output)?else{return Ok(None);};
            let temperature=fit.temperature(namespace,self.calibration_language.as_deref(),field).map_err(ExtractError::Output)?;
            let values:Vec<_>=values.iter().map(|&probability|f64::from(probability)).collect();
            calibration::temperature_scale(&values,temperature).map(|values|Some(values.into_iter().map(|value|value as f32).collect()))
                .map_err(ExtractError::Output)
        };
        let mut overlay=AnnotationOverlay::new(source.clone(),self.ontology.clone());
        let mut reports=Vec::new();let mut step_checks=Vec::new();let mut slot_steps=Vec::new();
        let mut terminal_fact_probabilities=Vec::new();
        let mut constraint_reports=Vec::new();let mut average_refinement_steps=0.0;let mut energy_candidates=0;
        let mut output_diagnostics=OutputDiagnostics::default();let mut diagnostics=None;
        let mut refinement=RefinementDiagnostics::default();let mut round_readouts=Vec::new();
        let mut mention_bank=None;let mut mention_union=Vec::new();
        let mut cached_query_endpoints=Vec::new();
        if let Some(mut plan)=plan{
            let mut slots=plan.tensors(&self.device);
            let mut pairs;
            let cache=self.model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
            let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
            let source_docs=[dre_relations::pointer::SourcePointerDocument{
                row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets,
            }];
            let mut context=SourcePointerContext::new(&plan,encoded.h_final.clone(),&source_docs,self.model.denoiser.pointer_head.none.val()).map_err(ExtractError::Entity)?;
            let mut selected_provided=Vec::new();
            let mut initial=if provided.is_some(){
                let metadata=entities.iter().enumerate().map(|(entity,metadata)|ProvidedEntity {
                    row:0,document:0,entity,id:metadata.id.clone(),
                    mentions:metadata.mentions.iter().map(|span|(span.start_byte,span.end_byte)).collect(),
                    selected_alias:(0,0),facts:supplied_facts.map(|facts|facts[entity].clone()),
                }).collect();
                let bank=crate::mentions_first::provided_bank(&self.model,&layout,&context,&source_docs,metadata)
                    .map_err(|error|ExtractError::Entity(error.to_string()))?;
                plan=SlotPlan::new(&layout.host,&bank.documents,&Candidates::AllOrderedPairs)
                    .map_err(|error|ExtractError::Entity(error.to_string()))?;
                slots=plan.tensors(&self.device);context=context.for_plan(&plan).map_err(ExtractError::Entity)?;
                pairs=self.model.pair_features(&encoded,&slots);
                let observed=crate::mentions_first::bank_observations(&plan,&context,&bank.entities).map_err(ExtractError::Entity)?;
                selected_provided=bank.entities;
                Some(dre_relations::PointerState::initial(&context,&observed).map_err(ExtractError::Entity)?)
            }else{pairs=self.model.denoiser.source_pairs(&plan);None};
            let mut relation_domains=crate::schema_domain::relation_domains(&self.config,&plan,&[(0,0,schema.id())],&self.device)
                .map_err(ExtractError::Output)?;
            let mut predicted_entities=Vec::new();
            let mut predicted_aliases=Vec::new();
            let mut span_statistics=None;
            let mut first_round=0;
            if self.config.is_a5()&&mode==ExtractionMode::ProposedEntities {
                use dre_relations::diffusion_scheduler::RefinementWindow;
                let head=self.model.mention_head.as_ref().ok_or_else(||ExtractError::Output("A5 mention head is missing".into()))?;
                let scored=head.forward(encoded.h_final.clone(),&layout,&context);
                let proposals=head.decode(&scored,&context,&layout).map_err(|error|ExtractError::Output(error.to_string()))?;
                let strengths=head.prior_strengths();
                let priors=scored.token_priors(&layout);
                let priors=std::array::from_fn(|field|priors[field].clone()*strengths[field].clone().reshape([1,1]));
                {
                    let observed=vec![[None;4];plan.batch()*plan.slots_per_row()];
                    let uniforms=inference_proposal_uniforms(&plan,self.config.train.sampling_seed,source_id,&snapshot,schema.id(),
                        &context,&observed,0,schedule.steps-1,&self.device);
                    let action_uniforms=inference_action_uniforms(&plan,self.config.train.sampling_seed,source_id,&snapshot,schema.id(),
                        &context,&observed,0,schedule.steps-1,&self.device);
                    let spans=self.model.denoiser.run_pointer_window_with_hooks(&plan,&pairs,&cache,&slots,&context,&relation_domains,None,
                        &schedule,self.config.no_relation_label(),
                        RefinementWindow {first_round:0,end_round:schedule.steps-1,spans_only:true},
                        &uniforms,&action_uniforms,Some(&priors),|step|{
                            step_checks.push(StepCheck {step,source_unchanged:sha256(text_raw)==snapshot&&source.matches(text_raw),
                                input_ids_unchanged:read_ids(&input_ids)==frozen_device_ids&&tokenized.ids()==frozen_ids.as_slice()});
                        });
                    span_statistics=Some(rounds::statistics_window(&spans,&plan,0).map_err(ExtractError::Output)?);
                    average_refinement_steps=spans.average_steps;
                    if self.record_round_readouts {
                        let (readouts,endpoints)=rounds::episode_readouts(&self.model,&self.config,&plan,&relation_domains,&pairs,&context,&source_docs,&spans,None,0,true)
                            .map_err(ExtractError::Output)?;
                        round_readouts.extend(readouts);cached_query_endpoints.extend(endpoints);
                    }
                    let bank=crate::mentions_first::predicted_bank(&self.model,&layout,&context,&source_docs,&proposals,&spans.commit,
                        schedule.steps,&std::collections::BTreeMap::from([((0,0),spans.rounds.len())]),self.config.mentions_first.max_predicted_entities)
                        .map_err(|error|ExtractError::Output(error.to_string()))?;
                    mention_bank=Some(bank.counts.clone());mention_union=bank.mentions.clone();
                    predicted_aliases=bank.entities.iter().map(|entity|entity.selected_alias).collect();
                    predicted_entities=bank.entities.iter().map(|entity|EntityMentions {id:entity.id.clone(),
                        mentions:entity.mentions.iter().map(|&(start_byte,end_byte)|SpanInput {start_byte,end_byte}).collect()}).collect();
                    context=context.for_plan(&bank.plan).map_err(ExtractError::Output)?;
                    let observed=bank.observed(&context).map_err(ExtractError::Output)?;
                    initial=Some(dre_relations::PointerState::initial(&context,&observed).map_err(ExtractError::Output)?);
                    plan=bank.plan;slots=plan.tensors(&self.device);pairs=self.model.pair_features(&encoded,&slots);
                    relation_domains=crate::schema_domain::relation_domains(&self.config,&plan,&[(0,0,schema.id())],&self.device)
                        .map_err(ExtractError::Output)?;
                    first_round=spans.rounds.len();
                }
            }
            let provided=if first_round>0 {Some(predicted_entities.as_slice())}else{provided};
            let entities=provided.unwrap_or_default();
            if plan.slot_count()==0 {
                for entity in entities {
                    let spans=entity.mentions.iter().map(|span|ByteSpan::new(span.start_byte,span.end_byte)).collect::<Result<Vec<_>,_>>()
                        .map_err(|error|ExtractError::Entity(error.to_string()))?;
                    overlay.add_entity(&entity.id,&spans).map_err(|error|ExtractError::Entity(error.to_string()))?;
                }
                if let Some(statistics)=span_statistics {refinement=statistics;}
                if capture {
                    diagnostics=Some(ExtractionDiagnostics {fact_probabilities:Vec::new(),duplicate_links:Vec::new(),
                        same_entity_links:Vec::new(),mention_groups:Vec::new(),duplicate_representatives:Vec::new(),
                        hard_repaired_queries:Vec::new(),limited_search_conflicts:Vec::new(),report_slot_indices:Vec::new(),
                        query_endpoints:cached_query_endpoints.clone(),threshold_replays:Vec::new()});
                }
            }else{
            let observed=initial.as_ref().and_then(|state|state.host_observations()).map(<[_]>::to_vec)
                .unwrap_or_else(||vec![[None;4];plan.batch()*plan.slots_per_row()]);
            let uniforms=inference_proposal_uniforms(&plan,self.config.train.sampling_seed,source_id,&snapshot,schema.id(),&context,&observed,
                first_round,schedule.steps,&self.device);
            let action_uniforms=inference_action_uniforms(&plan,self.config.train.sampling_seed,source_id,&snapshot,schema.id(),&context,&observed,
                first_round,schedule.steps,&self.device);
            let episode=self.model.denoiser.run_pointer_window_with_hooks(&plan,&pairs,&cache,&slots,&context,&relation_domains,initial.as_ref(),
                &schedule,self.config.no_relation_label(),
                dre_relations::diffusion_scheduler::RefinementWindow {first_round,end_round:schedule.steps,spans_only:false},&uniforms,&action_uniforms,None,|step|{
                if profile {eprintln!("{}",serde_json::json!({"kind":"validation_round","id":source_id,
                    "mode":mode,"round":step,"tokens":t,"queries":plan.slot_count(),
                    "provenance":"host refinement callback, not kernel origin"}));}
                step_checks.push(StepCheck{step,source_unchanged:sha256(text_raw)==snapshot&&source.matches(text_raw),
                    input_ids_unchanged:read_ids(&input_ids)==frozen_device_ids&&tokenized.ids()==frozen_ids.as_slice()});
            });
            if let Some(&check)=step_checks.iter().find(|check|!check.source_unchanged||!check.input_ids_unchanged){
                return Err(ExtractError::SourceChanged{step:check.step,check});
            }
            refinement=rounds::statistics_window(&episode,&plan,first_round).map_err(ExtractError::Output)?;
            if let Some(statistics)=span_statistics {refinement.merge_layout(&statistics);}
            let batched=if self.record_round_readouts&&mode==ExtractionMode::ProposedEntities&&!self.config.is_a5(){
                Some(rounds::batch(&self.model,&plan,&context,&pairs,&source_docs,&episode).map_err(ExtractError::Output)?)
            }else{None};
            let last=episode.output.last.as_ref().ok_or_else(||ExtractError::Output("joint pointer episode has no terminal output".into()))?;
            let terminal=episode.rounds.last().ok_or_else(||ExtractError::Output("joint pointer episode has no terminal circuit".into()))?;
            let (head_plan,head_context,head_pairs,head_last,head_pointers,head_docs,head_retained,head_circuit,head_supplied,head_tokens,final_row)=if let Some(batch)=&batched{
                (&batch.plan,&batch.context,&batch.pairs,&batch.output,&batch.pointers,batch.documents.as_slice(),&batch.commit,
                    &batch.circuit,&batch.supplied,&batch.conditional_tokens,batch.final_row)
            }else{(&plan,&context,&pairs,last,&episode.output.pointers,source_docs.as_slice(),&episode.commit,
                &terminal.circuit,&terminal.supplied,terminal.conditional_tokens(),0)};
            let candidates=self.model.boundary_pair_scorer.candidates(&self.model.denoiser.pointer_head,head_context,head_pointers,head_last,
                head_tokens,Some(head_retained));
            let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
                else{let score_gradients=vec![false;candidates.scored_roles.len()];
                    self.model.boundary_pair_scorer.forward(&candidates,&score_gradients)};
            let provided_bank=if first_round==0&&provided.is_some() {Some(selected_provided)}else {
                provided.map(|entities|entities.iter().enumerate().map(|(entity,metadata)|ProvidedEntity{
                    row:0,document:0,entity,id:metadata.id.clone(),selected_alias:predicted_aliases[entity],
                    mentions:metadata.mentions.iter().map(|span|(span.start_byte,span.end_byte)).collect(),
                    facts:supplied_facts.map(|facts|facts[entity].clone()),
                }).collect::<Vec<_>>())
            };
            let mut query_endpoints=cached_query_endpoints;
            if self.record_round_readouts&&self.config.is_a5() {
                let (readouts,endpoints)=rounds::episode_readouts(&self.model,&self.config,&plan,&relation_domains,&pairs,&context,&source_docs,&episode,
                    provided_bank.as_deref(),first_round,false).map_err(ExtractError::Output)?;
                round_readouts.extend(readouts);
                query_endpoints.extend(endpoints.into_iter().filter(|endpoint|endpoint.round<schedule.steps));
            }
            let terminal_endpoints_start=query_endpoints.len();
            let head_schemas=(0..head_plan.batch()).map(|row|(row,0,schema.id())).collect::<Vec<_>>();
            let head_domains=crate::schema_domain::relation_domains(&self.config,head_plan,&head_schemas,&self.device).map_err(ExtractError::Output)?;
            let prepared=prepare_head_batch_observed(&self.model,&self.config,head_plan,&head_domains,head_pairs,head_context,head_last,head_circuit,head_supplied,
                &candidates,&boundary,head_docs,provided_bank.as_deref(),None,Some(head_retained),
                capture.then_some(&mut query_endpoints)).map_err(ExtractError::Output)?;
            for endpoint in &mut query_endpoints[terminal_endpoints_start..]{endpoint.round=if batched.is_some(){endpoint.row+1}else{first_round+episode.rounds.len()};}
            if profile {eprintln!("{}",serde_json::json!({"kind":"validation_output_heads","id":source_id,
                "mode":mode,"tokens":t,"queries":plan.slot_count(),"head_queries":head_plan.slot_count(),
                "head_rows":head_context.h_final.dims()[0],"final_row":final_row,
                "fact_rows":prepared.fact_rows.len(),
                "link_pairs":prepared.link_batch.pairs().len(),
                "provenance":"host graph boundary without device readback; pending kernels may predate this label"}));}
            let decided=decide_outputs(&self.model,&self.config,head_plan,head_context,&candidates,&prepared,capture).map_err(ExtractError::Output)?;
            if batched.is_some(){round_readouts=rounds::readouts(&prepared,&decided,&self.config.ontology.labels,final_row+1).map_err(ExtractError::Output)?;}
            let mut threshold_replays=Vec::with_capacity(thresholds.len());
            for &threshold in thresholds{
                let started=std::time::Instant::now();
                let replay=decide_outputs_at_threshold(&self.model,&self.config,head_plan,head_context,&candidates,&prepared,false,threshold)
                    .map_err(ExtractError::Output)?;
                let facts=prepared.fact_rows.iter().enumerate().filter(|(_,row)|row.row==final_row).map(|(index,row)|ThresholdReplayFact{
                    query:prepared.query_indices[index],subject_span:row.subject_span,object_span:row.object_span,
                    predicate_id:self.config.ontology.labels[replay.labels[index]].clone(),emitted:replay.emitted[index],
                    fact_probability:replay.fact_probabilities[index],duplicate_representative:replay.duplicate_representative_for[index]
                        .map(|representative|prepared.query_indices[representative]),hard_constraint_repair:replay.hard_repaired[index],
                }).collect();
                threshold_replays.push(ThresholdReplay{threshold,seconds:started.elapsed().as_secs_f64(),facts,
                    duplicate_pairs_scored:replay.duplicate_pairs_scored,energy_candidates:replay.energy_candidates});
            }
            let mut references=vec![None;decided.entity_groups.len()];let mut ids=vec![String::new();decided.entity_groups.len()];let mut local_group=0;
            for (group,metadata) in decided.entity_groups.iter().enumerate().filter(|(_,metadata)|metadata.row==final_row){
                if metadata.document!=0{return Err(ExtractError::Output("entity link crossed a source document".into()));}
                let id=metadata.provided_entity.map_or_else(||format!("entity_{local_group}"),|entity|entities[entity].id.clone());
                let spans=metadata.mentions.iter().map(|&mention|{
                    let mention=&prepared.link_batch.mentions()[mention];ByteSpan::new(mention.byte_start,mention.byte_end)
                }).collect::<Result<Vec<_>,_>>().map_err(|error|ExtractError::Output(error.to_string()))?;
                references[group]=Some(overlay.add_entity(&id,&spans).map_err(|error|ExtractError::Output(error.to_string()))?);ids[group]=id;local_group+=1;
            }
            output_diagnostics.queries=plan.slot_count() as u64;
            output_diagnostics.zero_mass_relation=prepared.zero_mass_relation_rows[final_row] as u64;
            output_diagnostics.retained_no_relation=plan.slot_count() as u64
                -prepared.fact_rows.iter().filter(|row|row.row==final_row).count() as u64-output_diagnostics.zero_mass_relation;
            if mode==ExtractionMode::ProposedEntities{
                terminal_fact_probabilities=prepared.fact_rows.iter().enumerate()
                    .filter(|(_,row)|row.row==final_row).map(|(index,_)|decided.fact_probabilities[index]).collect();
            }
            let pointer_values:[Vec<f32>;4]=std::array::from_fn(|field|candidates.token_probabilities[field]
                .to_data().try_to_vec_as::<f32>().expect("FP32 token probabilities"));
            let span_probabilities=boundary.selected_probability.to_data().try_to_vec_as::<f32>().map_err(|error|ExtractError::Output(error.to_string()))?;
            let none_probabilities=boundary.none_probability.to_data().try_to_vec_as::<f32>().map_err(|error|ExtractError::Output(error.to_string()))?;
            let mut selected_options=vec![None;candidates.owners.len()];
            if !candidates.scored_roles.is_empty(){
                let scored_options=boundary.selected_indices.to_data().try_to_vec_as::<i32>().map_err(|error|ExtractError::Output(error.to_string()))?;
                for (&role,&option) in candidates.scored_roles.iter().zip(&scored_options){selected_options[role]=Some(option as usize);}
            }
            let byte_offsets=boundary.selected_byte_offsets.to_data().try_to_vec_as::<i32>().map_err(|error|ExtractError::Output(error.to_string()))?;
            let mut terminal_annotations=episode.output.annotations.clone();
            terminal_annotations.evidence_start=burn::tensor::activation::softmax(last.annotations.evidence_start.clone(),2);
            terminal_annotations.evidence_end=burn::tensor::activation::softmax(last.annotations.evidence_end.clone(),2);
            let evidence=decode(&plan,&terminal_annotations,usize::MAX,1.0);
            let labels=self.config.ontology.labels.len();let mut report_slot_indices=Vec::new();
            for (index,row) in prepared.fact_rows.iter().enumerate().filter(|(_,row)|row.row==final_row){
                let (Some(subject),Some(object))=(row.subject_span,row.object_span)else{output_diagnostics.boundary_no_answer+=1;continue;};
                let subject_span=ByteSpan::new(subject.0,subject.1).map_err(|error|ExtractError::Output(error.to_string()))?;
                let object_span=ByteSpan::new(object.0,object.1).map_err(|error|ExtractError::Output(error.to_string()))?;
                let subject_group=decided.entity_of_mention[row.subject_mention.ok_or_else(||ExtractError::Output("selected subject has no actual mention".into()))?];
                let object_group=decided.entity_of_mention[row.object_mention.ok_or_else(||ExtractError::Output("selected object has no actual mention".into()))?];
                let label=decided.labels[index];let raw=&decided.relation_probabilities[index*labels..(index+1)*labels];
                let raw_score=raw[label];let calibrated=calibrate(field,raw)?;
                let pointer_query=row.row*head_plan.slots_per_row()+row.query;
                let pointer_distributions:[Vec<f32>;4]=std::array::from_fn(|field|pointer_values[field][pointer_query*(t+1)..(pointer_query+1)*(t+1)].to_vec());
                if decided.fact_probabilities[index]<0.5{output_diagnostics.fact_rejected+=1;}
                else if decided.duplicate_representative_for[index]!=Some(index){output_diagnostics.duplicate_removed+=1;}
                if decided.hard_repaired[index]{output_diagnostics.hard_repaired+=1;}
                if decided.emitted[index]{
                    let slot=overlay.add_slot(SlotFields{subject:if provided.is_some(){references[subject_group]}else{None},
                        object:if provided.is_some(){references[object_group]}else{None},predicate:None,evidence:None})
                        .map_err(|error|ExtractError::Output(error.to_string()))?;
                    if provided.is_none(){
                        overlay.resolve_subject(slot,references[subject_group].ok_or_else(||ExtractError::Output("missing final subject group".into()))?).map_err(|error|ExtractError::Output(error.to_string()))?;
                        overlay.resolve_object(slot,references[object_group].ok_or_else(||ExtractError::Output("missing final object group".into()))?).map_err(|error|ExtractError::Output(error.to_string()))?;
                    }
                    let predicate=self.ontology.find(&self.config.ontology.labels[label]).expect("native positive predicate");
                    overlay.resolve_predicate(slot,predicate,raw_score)
                        .map_err(|error|predicate_output_error(error,row.query,&self.config.ontology.labels[label]))?;
                    let evidence=evidence[row.query].evidence.map(|span|tokens_to_raw(tokenized.tokens(),span));
                    overlay.resolve_evidence(slot,evidence.into_iter().collect())
                        .map_err(|error|ExtractError::Output(error.to_string()))?;
                }
                report_slot_indices.push(prepared.query_indices[index]);
                reports.push(SlotReport{subject_entity_id:ids[subject_group].clone(),object_entity_id:ids[object_group].clone(),subject_span,object_span,
                    predicate_id:self.config.ontology.labels[label].clone(),emitted:decided.emitted[index],fact_probability:decided.fact_probabilities[index],
                    duplicate_representative:decided.duplicate_representative_for[index].map(|representative|prepared.query_indices[representative]),
                    hard_constraint_repair:decided.hard_repaired[index],calibrated_relation_probability:calibrated.as_ref().map(|values|values[label]),
                    raw_score,distribution:raw.to_vec(),calibrated_distribution:calibrated,
                    boundary_probabilities:[span_probabilities[2*prepared.owner_indices[index]],span_probabilities[2*prepared.owner_indices[index]+1]],
                    boundary_none_probabilities:[none_probabilities[2*prepared.owner_indices[index]],none_probabilities[2*prepared.owner_indices[index]+1]],
                    boundary_selected_options:[selected_options[2*prepared.owner_indices[index]],selected_options[2*prepared.owner_indices[index]+1]],
                    pointer_distributions,byte_offsets:std::array::from_fn(|field|byte_offsets[4*prepared.owner_indices[index]+field] as usize)});
            }
            if capture{diagnostics=Some(ExtractionDiagnostics{fact_probabilities:decided.fact_probabilities,
                duplicate_links:decided.duplicate_links,same_entity_links:decided.same_entity_links,mention_groups:decided.entity_of_mention,
                duplicate_representatives:decided.duplicate_representative_for,
                hard_repaired_queries:decided.hard_repaired.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(prepared.query_indices[index])).collect(),
                limited_search_conflicts:decided.limited_search_conflicts.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(prepared.query_indices[index])).collect(),
                report_slot_indices,query_endpoints,threshold_replays});}
            constraint_reports=decided.constraints.into_iter().filter(|report|report.row==final_row).map(|mut report|{report.row=0;report}).collect();
            energy_candidates=decided.energy_candidates;
            slot_steps=episode.slot_steps;
            average_refinement_steps=if refinement.slots>0 {refinement.executed_round_sum as f64/refinement.slots as f64}else{0.0};
            }
        }else{
            for entity in entities{
                let spans=entity.mentions.iter().map(|span|ByteSpan::new(span.start_byte,span.end_byte)).collect::<Result<Vec<_>,_>>()
                    .map_err(|error|ExtractError::Entity(error.to_string()))?;
                overlay.add_entity(&entity.id,&spans).map_err(|error|ExtractError::Entity(error.to_string()))?;
            }
        }
        let mut output=overlay.to_output(source_id,text_raw).map_err(|error|ExtractError::Output(error.to_string()))?;
        output.calibration_status="uncalibrated_fact_head".into();output.constraints=crate::guidance::output_constraints(&constraint_reports);
        for entity in &mut output.entities{if entity.mentions.is_none(){entity.mentions=Some(vec![entity.span]);}}
        let emitted:Vec<_>=reports.iter().filter(|slot|slot.emitted).collect();
        if emitted.len()!=output.relations.len(){return Err(ExtractError::Output("learned facts and serialized relations disagree".into()));}
        for (relation,slot) in output.relations.iter_mut().zip(emitted){
            relation.confidence=None;relation.fact_probability=Some(slot.fact_probability);
            relation.subject_span=slot.subject_span;relation.object_span=slot.object_span;
        }
        verify_grounding(&output,&source)?;
        if !output.source_text_unchanged{return Err(ExtractError::Output("source_text_unchanged is false".into()));}
        if let Some(&check)=step_checks.iter().find(|check|!check.source_unchanged||!check.input_ids_unchanged){
            return Err(ExtractError::SourceChanged{step:check.step,check});
        }
        Ok(Extraction{output,step_checks,slots:reports,terminal_fact_probabilities,input_ids:frozen_ids,mode,average_refinement_steps,slot_steps,energy_candidates,output_diagnostics,diagnostics,refinement,round_readouts,mention_bank,mention_union})
    }

    /// Verification report of an extraction.
    pub fn report<'a>(&self, text_raw: &[u8], extraction: &'a Extraction) -> ExtractionReport<'a> {
        ExtractionReport {
            source_sha256: dre_text::source::sha256_hex(&sha256(text_raw)),
            token_count: extraction.input_ids.len(),
            refinement_steps: extraction.step_checks.len(),
            average_refinement_steps: extraction.average_refinement_steps,
            slot_steps: &extraction.slot_steps,
            energy_candidates: extraction.energy_candidates,
            step_checks: &extraction.step_checks,
            slots: &extraction.slots,
            mode: extraction.mode,
            calibration_status: &extraction.output.calibration_status,
            output_diagnostics:extraction.output_diagnostics,
            refinement:extraction.refinement.report(),
            mention_bank:extraction.mention_bank.as_ref(),
            mention_union:&extraction.mention_union,
            learned_heads:extraction.diagnostics.as_ref(),

        }
    }
}


/// Every selected fact mention belongs to its referenced group and slices the immutable source.
pub fn verify_grounding(output: &ExtractionOutput, source: &SourceText) -> Result<(), ExtractError> {
    let spans = output
        .entities
        .iter()
        .flat_map(|entity| std::iter::once(entity.span).chain(entity.mentions.iter().flatten().copied()))
        .chain(output.relations.iter().flat_map(|relation|std::iter::once(relation.subject_span)
            .chain(std::iter::once(relation.object_span)).chain(relation.evidence.iter().copied())));
    for span in spans {
        source.slice(span).map_err(|error| ExtractError::Output(format!("span {span} does not slice the source: {error}")))?;
    }
    let groups:std::collections::BTreeMap<_,_>=output.entities.iter().map(|entity|(entity.id.as_str(),entity)).collect();
    if groups.len()!=output.entities.len(){return Err(ExtractError::Output("duplicate entity-group IDs".into()));}
    for relation in &output.relations{
        for (id,span) in [(&relation.subject_entity_id,relation.subject_span),(&relation.object_entity_id,relation.object_span)]{
            let group=groups.get(id.as_str()).ok_or_else(||ExtractError::Output(format!("fact references missing entity group {id}")))?;
            let members=group.mentions.as_deref().unwrap_or(std::slice::from_ref(&group.span));
            if !members.contains(&span){return Err(ExtractError::Output(format!("fact mention {span} does not belong to entity group {id}")));}
        }
    }
    Ok(())
}

#[cfg(test)]
mod exp004_tests{
    use super::*;
    #[test]
    fn exp004_invalid_relation_probability_is_fatal_without_clamping_or_reclassifying_other_output_errors_cpu(){
        let source=SourceText::new("Alice Bob");
        let ontology=Ontology::new(vec!["NO_RELATION".into(),"knows".into()],Some("NO_RELATION")).unwrap();
        let predicate=ontology.find("knows").unwrap();let mut overlay=AnnotationOverlay::new(source,ontology);
        let subject=overlay.add_entity("alice",&[ByteSpan::new(0,5).unwrap()]).unwrap();
        let object=overlay.add_entity("bob",&[ByteSpan::new(6,9).unwrap()]).unwrap();
        let slot=overlay.add_slot(SlotFields{subject:Some(subject),object:Some(object),predicate:None,evidence:None}).unwrap();
        let error=overlay.resolve_predicate(slot,predicate,1.0684011).unwrap_err();
        let error=predicate_output_error(error,17,"knows").to_string();
        assert!(error.contains(crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT));
        assert!(error.contains("1.0684011")&&error.contains("query=17")&&error.contains("predicate=knows"));
        for value in [f32::NAN,f32::INFINITY,-0.1]{
            let error=overlay.resolve_predicate(slot,predicate,value).unwrap_err();
            assert!(predicate_output_error(error,17,"knows").to_string()
                .contains(crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT));
        }
        let other=overlay.resolve_subject(slot,object).unwrap_err();
        assert!(!predicate_output_error(other,17,"knows").to_string()
            .contains(crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT));
    }
    #[test]
    fn exp004_fact_grounding_requires_selected_mentions_in_referenced_groups(){
        let source=SourceText::new("Alice Bob Carol");
        let ontology=Ontology::new(vec!["NO_RELATION".into(),"knows".into()],Some("NO_RELATION")).unwrap();
        let predicate=ontology.find("knows").unwrap();
        let mut overlay=AnnotationOverlay::new(source.clone(),ontology);
        let subject=overlay.add_entity("linked",&[ByteSpan::new(0,5).unwrap(),ByteSpan::new(10,15).unwrap()]).unwrap();
        let object=overlay.add_entity("bob",&[ByteSpan::new(6,9).unwrap()]).unwrap();
        let slot=overlay.add_slot(SlotFields{subject:Some(subject),object:Some(object),predicate:None,evidence:None}).unwrap();
        overlay.resolve_predicate(slot,predicate,0.4).unwrap();overlay.resolve_evidence(slot,Vec::new()).unwrap();
        let mut output=overlay.to_output("doc",source.as_str().as_bytes()).unwrap();
        output.relations[0].subject_span=ByteSpan::new(10,15).unwrap();
        assert!(verify_grounding(&output,&source).is_ok());
        output.relations[0].subject_span=ByteSpan::new(6,9).unwrap();
        assert!(matches!(verify_grounding(&output,&source),Err(ExtractError::Output(message)) if message.contains("does not belong")));
        output.relations[0].subject_span=ByteSpan::new(10,15).unwrap();
        output.relations[0].object_entity_id="absent".into();
        assert!(matches!(verify_grounding(&output,&source),Err(ExtractError::Output(message)) if message.contains("missing entity group")));
    }
}
