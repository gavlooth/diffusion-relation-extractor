//! Source-anchored extraction (spec §9) in provided-entity mode.
//!
//! Raw UTF-8 bytes and entity mentions (raw byte spans) in, spec §9 JSON out. The source bytes are snapshotted
//! with their sha256 and the token ids are copied before the encoder runs; after **every** denoising step both are
//! compared with their snapshots, and every entity and evidence span of the output is checked to slice the
//! original bytes. Nothing is decoded from the vocabulary: surfaces exist only as slices of the source.

use std::fmt;
use std::path::Path;

use burn::prelude::*;
use dre_core::gpu_device;
use dre_relations::{SoftState, TokenSpan, decode};
use dre_text::source::sha256;
use dre_text::{
    AnnotationOverlay, ByteSpan, ExtractionOutput, Ontology, SentencePieceTokenizer, SlotFields, SourceText,
};
use serde::{Deserialize, Serialize};

use crate::config::RelationExtractorConfig;
use crate::model::RelationExtractor;
use crate::text::{TokenizedSource, raw_to_tokens, tokens_to_raw};
use crate::train::batch::{BatchInputs, DocumentInput};
use crate::train::checkpoint_bundle::{BundleError, BundleManifest, load_bundle};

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

/// Decoded label and probability of one candidate slot (all slots, `NO_RELATION` included).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SlotReport {
    pub subject_entity_id: String,
    pub object_entity_id: String,
    pub predicate_id: String,
    pub probability: f32,
    /// Final relation distribution `Z_rel` in ontology order.
    pub distribution: Vec<f32>,
}

/// Result of one extraction.
#[derive(Debug, Clone)]
pub struct Extraction {
    pub output: ExtractionOutput,
    pub step_checks: Vec<StepCheck>,
    pub slots: Vec<SlotReport>,
    pub input_ids: Vec<u32>,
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

/// A loaded model ready for extraction, on the plain GPU device.
#[derive(Debug)]
pub struct Extractor {
    pub config: RelationExtractorConfig,
    pub model: RelationExtractor,
    pub tokenizer: SentencePieceTokenizer,
    pub ontology: Ontology,
    pub manifest: Option<BundleManifest>,
    device: Device,
}

fn read_ids(input_ids: &Tensor<2, Int>) -> Vec<i64> {
    input_ids.to_data().iter::<i64>().collect()
}

impl Extractor {
    /// Loads a checkpoint bundle onto the GPU (no autodiff).
    pub fn from_bundle(dir: &Path) -> Result<Self, ExtractError> {
        let device = gpu_device();
        let bundle = load_bundle(dir, &device).map_err(ExtractError::Bundle)?;
        let mut extractor = Self::new(bundle.config, bundle.model.valid(), bundle.tokenizer, device)?;
        extractor.manifest = Some(bundle.manifest);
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
        Ok(Self { config, model: model.valid(), tokenizer, ontology, manifest: None, device })
    }

    /// spec §9 `extract_relations` with provided entity mentions.
    pub fn extract(
        &self,
        source_id: &str,
        text_raw: &[u8],
        entities: &[EntityMentions],
    ) -> Result<Extraction, ExtractError> {
        let snapshot = sha256(text_raw);
        let source =
            SourceText::from_bytes(text_raw).map_err(|error| ExtractError::InvalidUtf8 { valid_up_to: error.valid_up_to })?;
        let tokenized = TokenizedSource::new(&self.tokenizer, source.clone())
            .map_err(|error| ExtractError::Tokenizer(format!("{error:?}")))?;
        if tokenized.is_empty() {
            return Err(ExtractError::EmptySource);
        }
        let frozen_ids: Vec<u32> = tokenized.ids().to_vec();
        let max_tokens = self.config.encoder.max_tokens;
        if tokenized.len() > max_tokens {
            return Err(ExtractError::TooLong { tokens: tokenized.len(), max_tokens });
        }

        let mut overlay = AnnotationOverlay::new(source.clone(), self.ontology.clone());
        let mut entity_refs = Vec::with_capacity(entities.len());
        let mut token_entities: Vec<Vec<TokenSpan>> = Vec::with_capacity(entities.len());
        for entity in entities {
            let spans = entity
                .mentions
                .iter()
                .map(|span| ByteSpan::new(span.start_byte, span.end_byte))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| ExtractError::Entity(format!("{}: {error}", entity.id)))?;
            entity_refs.push(
                overlay.add_entity(&entity.id, &spans).map_err(|error| ExtractError::Entity(error.to_string()))?,
            );
            let mentions = spans
                .iter()
                .map(|&span| {
                    raw_to_tokens(tokenized.tokens(), span)
                        .ok_or_else(|| ExtractError::Entity(format!("{}: span {span} covers no token", entity.id)))
                })
                .collect::<Result<Vec<_>, _>>()?;
            token_entities.push(mentions);
        }

        let mut step_checks = Vec::new();
        let mut slots = Vec::new();
        if entities.len() >= 2 {
            let tokens = tokenized.len();
            let inputs = BatchInputs::new(
                &[vec![DocumentInput { ids: tokenized.ids(), entities: &token_entities }]],
                tokens,
                self.tokenizer.special_id("<pad>").unwrap_or(0),
                &self.device,
            )
            .map_err(|error| ExtractError::Entity(error.to_string()))?;
            let frozen_device_ids: Vec<i64> = frozen_ids.iter().map(|&id| i64::from(id)).collect();

            let encoded = self.model.encode(&inputs.input_ids, &inputs.layout);
            let pairs = self.model.pair_features(&encoded, &inputs.slots);
            let cache = self.model.denoiser.prepare(encoded.h_early.clone(), encoded.h_final.clone(), &inputs.layout);
            let schedule = self.config.schedule();
            self.model.denoiser.check_schedule(&schedule);
            let labels = self.model.denoiser.labels();
            let mut state = SoftState::initial(&inputs.plan, &inputs.slots, labels, None, &self.device);
            for step in 1..=schedule.steps {
                let output = self.model.denoiser.step(&pairs, &cache, &inputs.slots, &state, schedule.slot_chunk);
                state = state.update(&output, &schedule);
                let check = StepCheck {
                    step,
                    source_unchanged: sha256(text_raw) == snapshot && source.matches(text_raw),
                    input_ids_unchanged: read_ids(&inputs.input_ids) == frozen_device_ids
                        && tokenized.ids() == frozen_ids.as_slice(),
                };
                step_checks.push(check);
                if !(check.source_unchanged && check.input_ids_unchanged) {
                    return Err(ExtractError::SourceChanged { step, check });
                }
            }

            let no_relation = self.config.no_relation_label();
            let distributions: Vec<f32> =
                state.relation.to_data().try_to_vec_as::<f32>().expect("float relation state");
            let m = inputs.plan.slots_per_row();
            for (k, prediction) in decode(&inputs.plan, &state, no_relation, 1.0).into_iter().enumerate() {
                let slot = overlay
                    .add_slot(SlotFields {
                        subject: Some(entity_refs[prediction.subject]),
                        object: Some(entity_refs[prediction.object]),
                        predicate: None,
                        evidence: None,
                    })
                    .map_err(|error| ExtractError::Output(error.to_string()))?;
                let predicate = self.ontology.find(&self.config.ontology.labels[prediction.label]).expect("label of the ontology");
                overlay
                    .resolve_predicate(slot, predicate, prediction.probability.clamp(0.0, 1.0))
                    .map_err(|error| ExtractError::Output(error.to_string()))?;
                let evidence: Vec<ByteSpan> =
                    prediction.evidence.map(|span| tokens_to_raw(tokenized.tokens(), span)).into_iter().collect();
                overlay.resolve_evidence(slot, evidence).map_err(|error| ExtractError::Output(error.to_string()))?;
                let flat = prediction.row * m + k;
                slots.push(SlotReport {
                    subject_entity_id: entities[prediction.subject].id.clone(),
                    object_entity_id: entities[prediction.object].id.clone(),
                    predicate_id: self.config.ontology.labels[prediction.label].clone(),
                    probability: prediction.probability,
                    distribution: distributions[flat * labels..(flat + 1) * labels].to_vec(),
                });
            }
        }

        let output = overlay.to_output(source_id, text_raw).map_err(|error| ExtractError::Output(error.to_string()))?;
        verify_grounding(&output, &source)?;
        if !output.source_text_unchanged {
            return Err(ExtractError::Output("source_text_unchanged is false".to_string()));
        }
        Ok(Extraction { output, step_checks, slots, input_ids: frozen_ids })
    }

    /// Verification report of an extraction.
    pub fn report<'a>(&self, text_raw: &[u8], extraction: &'a Extraction) -> ExtractionReport<'a> {
        ExtractionReport {
            source_sha256: dre_text::source::sha256_hex(&sha256(text_raw)),
            token_count: extraction.input_ids.len(),
            refinement_steps: extraction.step_checks.len(),
            step_checks: &extraction.step_checks,
            slots: &extraction.slots,
        }
    }
}

/// Every entity and evidence span of the output slices the original source on character boundaries.
pub fn verify_grounding(output: &ExtractionOutput, source: &SourceText) -> Result<(), ExtractError> {
    let spans = output
        .entities
        .iter()
        .flat_map(|entity| std::iter::once(entity.span).chain(entity.mentions.iter().flatten().copied()))
        .chain(output.relations.iter().flat_map(|relation| relation.evidence.iter().copied()));
    for span in spans {
        source.slice(span).map_err(|error| ExtractError::Output(format!("span {span} does not slice the source: {error}")))?;
    }
    Ok(())
}
