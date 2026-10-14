//! Source-anchored extraction (spec §9) in provided-entity mode.
//!
//! Raw UTF-8 bytes and entity mentions (raw byte spans) in, spec §9 JSON out. The source bytes are snapshotted
//! with their sha256 and the token ids are copied before the encoder runs; after **every** denoising step both are
//! compared with their snapshots, and every entity and evidence span of the output is checked to slice the
//! original bytes. Nothing is decoded from the vocabulary: surfaces exist only as slices of the source.

use std::fmt;
use std::path::Path;

use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout, gpu_device};
use dre_relations::{Candidates, DocumentEntities, Entity, PointerBank, ProposalDocument, SlotPlan, decode, proposal_entities};
use dre_text::source::sha256;
use dre_text::{
    AnnotationOverlay, ByteSpan, ExtractionOutput, Ontology, SentencePieceTokenizer, SlotFields, SourceText,
};
use serde::{Deserialize, Serialize};

use crate::config::RelationExtractorConfig;
use crate::model::RelationExtractor;
use crate::text::{TokenizedSource, raw_to_tokens, tokens_to_raw};
use crate::train::checkpoint_bundle::{BundleError, BundleManifest, MANIFEST_FILE, load_bundle};

use crate::eval::calibration::{self, Calibration, CalibrationField};
/// Entity availability and annotation task are explicit and never inferred from pointer predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionMode { ProvidedEntities, ProposedEntities, MaskedPointer }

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probability: Option<f32>,
    pub raw_score: f32,
    /// Final raw relation distribution `Z_rel` in ontology order.
    pub distribution: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_distribution: Option<Vec<f32>>,
    pub mention_confidence: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject_pointer_distribution: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub object_pointer_distribution: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_subject_pointer_distribution: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibrated_object_pointer_distribution: Option<Vec<f32>>,
}

/// Result of one extraction.
#[derive(Debug, Clone)]
pub struct Extraction {
    pub output: ExtractionOutput,
    pub step_checks: Vec<StepCheck>,
    pub slots: Vec<SlotReport>,
    pub input_ids: Vec<u32>,
    pub mode: ExtractionMode,
    pub average_refinement_steps: f64,
    pub slot_steps: Vec<usize>,
    pub energy_candidates: usize,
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
    pub calibration: Option<Calibration>,
    pub calibration_namespace: Option<String>,
    pub calibration_language: Option<String>,
    /// Optional ontology-compatible facts in the same order as supplied mentions.
    pub entity_facts: Option<Vec<dre_relations::factor_constraints::EntityFacts>>,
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
            calibration_namespace: None, calibration_language: None, entity_facts: None, device })
    }

    /// Provided-entity baseline. Explicit empty entities means no candidates, not span proposal.
    pub fn extract(&self, source_id: &str, text_raw: &[u8], entities: &[EntityMentions]) -> Result<Extraction, ExtractError> {
        self.extract_mode(source_id, text_raw, Some(entities), ExtractionMode::ProvidedEntities)
    }

    /// One source-only encoder pass followed by either fixed or masked pointer annotations.
    /// Missing entities invoke the proposer; provided-entity mode rejects missing entities.
    pub fn extract_mode(&self, source_id: &str, text_raw: &[u8], provided: Option<&[EntityMentions]>,
        mode: ExtractionMode) -> Result<Extraction, ExtractError> {
        if mode == ExtractionMode::ProvidedEntities && provided.is_none() {
            return Err(ExtractError::Entity("provided_entities mode requires entity mentions".into()));
        }
        if mode == ExtractionMode::ProposedEntities && provided.is_some() {
            return Err(ExtractError::Entity("proposed_entities mode does not accept supplied entities".into()));
        }
        let snapshot = sha256(text_raw);
        let source = SourceText::from_bytes(text_raw).map_err(|e| ExtractError::InvalidUtf8 { valid_up_to: e.valid_up_to })?;
        let tokenized = TokenizedSource::new(&self.tokenizer, source.clone()).map_err(|e| ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty() { return Err(ExtractError::EmptySource); }
        if tokenized.len() > self.config.encoder.max_tokens {
            return Err(ExtractError::TooLong { tokens: tokenized.len(), max_tokens: self.config.encoder.max_tokens });
        }
        let frozen_ids = tokenized.ids().to_vec();
        let frozen_device_ids: Vec<i64> = frozen_ids.iter().map(|&id| i64::from(id)).collect();
        let t = tokenized.len();
        let input_ids = Tensor::<2, Int>::from_data(TensorData::new(frozen_ids.iter().map(|&id| id as i32).collect::<Vec<_>>(), [1,t]), &self.device);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t), &self.device);
        let encoded = self.model.encode(&input_ids, &layout);
        let (entities, document) = match provided {
            Some(entities) => {
                let mut planned = Vec::with_capacity(entities.len());
                for entity in entities {
                    let mentions = entity.mentions.iter().map(|s| {
                        let span = ByteSpan::new(s.start_byte,s.end_byte).map_err(|e| ExtractError::Entity(e.to_string()))?;
                        source.check_span(span).map_err(|e| ExtractError::Entity(e.to_string()))?;
                        raw_to_tokens(tokenized.tokens(),span).ok_or_else(|| ExtractError::Entity(format!("{}: span {span} covers no token",entity.id)))
                    }).collect::<Result<Vec<_>,_>>()?;
                    planned.push(Entity::provided(mentions));
                }
                (entities.to_vec(), DocumentEntities { entities: planned })
            }
            None => {
                let offsets: Vec<_> = tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
                let proposals = self.model.span_proposer.forward(encoded.h_final.clone()).propose(
                    &[ProposalDocument {row:0,first_token:0,text:source.as_str(),token_offsets:&offsets}], &self.config.span_proposer);
                let entities = proposals[0].iter().enumerate().map(|(k,p)| EntityMentions {
                    id:format!("span_{k}"),mentions:vec![SpanInput {start_byte:p.start,end_byte:p.end}]
                }).collect();
                (entities,proposal_entities(&proposals[0]))
            }
        };
        let field = match mode {
            ExtractionMode::ProvidedEntities => CalibrationField::Relation,
            ExtractionMode::ProposedEntities => CalibrationField::ProposedRelation,
            ExtractionMode::MaskedPointer => CalibrationField::MaskedRelation,
        };
        // Compare on every extraction: callers may mutate public configuration after bundle loading.
        let calibration = self.calibration.as_ref().filter(|fit|fit.matches_policy(&self.config));
        let mut applicable_fields=0;
        let mut output_fields=0;
        if let Some(fit)=calibration {
            for field in std::iter::once(field)
                .chain((mode==ExtractionMode::MaskedPointer).then_some(CalibrationField::Pointer))
                .chain(provided.is_none().then_some(CalibrationField::Span)) {
                output_fields+=1;
                if fit.resolve_namespace(self.calibration_namespace.as_deref(),field).map_err(ExtractError::Output)?.is_some() {
                    applicable_fields+=1;
                }
            }
        }
        let calibration_status = match (&self.calibration,calibration) {
            (None,_)=>"uncalibrated_missing",
            (Some(_),None)=>"uncalibrated_policy_mismatch",
            (Some(_),Some(_)) if applicable_fields==0=>"uncalibrated_missing_fit",
            (Some(_),Some(_)) if applicable_fields<output_fields=>"partially_calibrated",
            (Some(_),Some(_))=>"calibrated",
        };
        let calibrated_distribution = |field, values: &[f32], mention_confidence| -> Result<Option<Vec<f32>>, ExtractError> {
            let Some(calibration) = calibration else { return Ok(None); };
            let Some(namespace) = calibration.resolve_namespace(self.calibration_namespace.as_deref(), field).map_err(ExtractError::Output)? else { return Ok(None); };
            let probabilities: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
            calibration.apply(namespace, self.calibration_language.as_deref(), field, &probabilities, mention_confidence,
                mention_confidence.map(|_| self.config.no_relation_label()))
                .map(|p| Some(p.into_iter().map(|v| v as f32).collect())).map_err(ExtractError::Output)
        };
        let mut overlay = AnnotationOverlay::new(source.clone(),self.ontology.clone());
        let mut entity_refs = Vec::with_capacity(entities.len());
        for entity in &entities {
            let spans = entity.mentions.iter().map(|s| ByteSpan::new(s.start_byte,s.end_byte)).collect::<Result<Vec<_>,_>>().map_err(|e|ExtractError::Entity(e.to_string()))?;
            entity_refs.push(overlay.add_entity(&entity.id,&spans).map_err(|e|ExtractError::Entity(e.to_string()))?);
        }
        let mut step_checks=Vec::new();let mut reports=Vec::new();
        let mut constraint_reports=Vec::new();let mut slot_steps=Vec::new();let mut average_refinement_steps=0.0;let mut energy_candidates=0;
        if entities.len()>=2 {
            let plan=SlotPlan::new(&layout.host,&[vec![document.clone()]],&Candidates::AllOrderedPairs).map_err(|e|ExtractError::Entity(e.to_string()))?;
            let slots=plan.tensors(&self.device);
            let pairs=self.model.pair_features(&encoded,&slots);
            let cache=self.model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
            let labels=self.model.denoiser.labels();
            let bank=(mode==ExtractionMode::MaskedPointer).then(||PointerBank::from_plan(&plan,&pairs,self.model.denoiser.pointer_head.none.val()));
            let mut facts=crate::guidance::unknown_facts(&plan);
            for (fact,entity) in facts[0][0].iter_mut().zip(&entities){fact.id=entity.id.clone();}
            if let Some(supplied)=&self.entity_facts {
                if provided.is_none() || supplied.len()!=entities.len() || supplied.iter().zip(&entities).any(|(f,e)|f.id!=e.id){
                    return Err(ExtractError::Entity("entity facts must match provided entity IDs and order".into()));
                }
                facts[0][0]=supplied.clone();
            }
            let guided=crate::guidance::run_guided_episode(&self.model,&self.config,&plan,&slots,&pairs,&cache,bank.as_ref(),&facts,|step|{
                step_checks.push(StepCheck{step,source_unchanged:sha256(text_raw)==snapshot&&source.matches(text_raw),
                    input_ids_unchanged:read_ids(&input_ids)==frozen_device_ids&&tokenized.ids()==frozen_ids.as_slice()});
            }).map_err(ExtractError::Output)?;
            if let Some(&check)=step_checks.iter().find(|check|!(check.source_unchanged&&check.input_ids_unchanged)){
                return Err(ExtractError::SourceChanged{step:check.step,check});
            }
            let state=guided.state;let pointers=guided.pointers;let decision=guided.decision;
            constraint_reports=decision.constraints;energy_candidates=decision.energy_candidates;
            slot_steps=guided.slot_steps;average_refinement_steps=guided.average_steps;
            let distributions=state.relation.to_data().try_to_vec_as::<f32>().expect("FP32 relation state");
            let pointer_values=pointers.as_ref().map(|p|(p.subject.to_data().try_to_vec_as::<f32>().expect("FP32 subject pointer"),p.object.to_data().try_to_vec_as::<f32>().expect("FP32 object pointer")));
            let argmax=|p:&[f32]| p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).expect("nonempty pointer bank").0;
            let no_relation=self.config.no_relation_label();
            for (k,mut prediction) in decode(&plan,&state,usize::MAX,1.0).into_iter().enumerate() {
                prediction.label=decision.labels[k];
                if prediction.label==no_relation{prediction.evidence=None;}
                let (mut subject_distribution,mut object_distribution)=(None,None);
                if let (Some(bank),Some((subject,object)))=(&bank,&pointer_values) {
                    let e=bank.none+1;let sp=&subject[k*e..(k+1)*e];let op=&object[k*e..(k+1)*e];
                    prediction.subject=argmax(sp);prediction.object=argmax(op);
                    // NONE and self-pairs are absent annotations, never invented entities or fallback pointers.
                    if prediction.subject==bank.none||prediction.object==bank.none||prediction.subject==prediction.object {continue;}
                    subject_distribution=Some(sp.to_vec());object_distribution=Some(op.to_vec());
                }
                let mention_confidence = document.entities[prediction.subject].confidence * document.entities[prediction.object].confidence;
                let raw_distribution = &distributions[k*labels..(k+1)*labels];
                let calibrated = calibrated_distribution(field, raw_distribution, provided.is_none().then_some(f64::from(mention_confidence)))?;
                let confidence = calibrated.as_ref().map(|p| p[prediction.label]);
                let raw_score = raw_distribution[prediction.label];
                let calibrated_subject = subject_distribution.as_deref().map(|p| calibrated_distribution(CalibrationField::Pointer,p,None)).transpose()?.flatten();
                let calibrated_object = object_distribution.as_deref().map(|p| calibrated_distribution(CalibrationField::Pointer,p,None)).transpose()?.flatten();
                let masked=mode==ExtractionMode::MaskedPointer;
                let slot=overlay.add_slot(SlotFields {subject:(!masked).then_some(entity_refs[prediction.subject]),
                    object:(!masked).then_some(entity_refs[prediction.object]),predicate:None,evidence:None}).map_err(|e|ExtractError::Output(e.to_string()))?;
                if masked {
                    overlay.resolve_subject(slot,entity_refs[prediction.subject]).map_err(|e|ExtractError::Output(e.to_string()))?;
                    overlay.resolve_object(slot,entity_refs[prediction.object]).map_err(|e|ExtractError::Output(e.to_string()))?;
                }
                let predicate=self.ontology.find(&self.config.ontology.labels[prediction.label]).expect("ontology label");
                overlay.resolve_predicate(slot,predicate,raw_score.clamp(0.0,1.0)).map_err(|e|ExtractError::Output(e.to_string()))?;
                let evidence=prediction.evidence.map(|span|tokens_to_raw(tokenized.tokens(),span)).into_iter().collect();
                overlay.resolve_evidence(slot,evidence).map_err(|e|ExtractError::Output(e.to_string()))?;
                reports.push(SlotReport {subject_entity_id:entities[prediction.subject].id.clone(),object_entity_id:entities[prediction.object].id.clone(),
                    predicate_id:self.config.ontology.labels[prediction.label].clone(),probability:confidence,raw_score,
                    distribution:raw_distribution.to_vec(),calibrated_distribution:calibrated,
                    mention_confidence,
                    subject_pointer_distribution:subject_distribution,object_pointer_distribution:object_distribution,
                    calibrated_subject_pointer_distribution:calibrated_subject,calibrated_object_pointer_distribution:calibrated_object});
            }
        }
        let mut output=overlay.to_output(source_id,text_raw).map_err(|e|ExtractError::Output(e.to_string()))?;
        output.calibration_status=calibration_status.into();
        output.constraints=crate::guidance::output_constraints(&constraint_reports);
        let mut included = reports.iter().filter(|r| r.predicate_id != self.config.ontology.no_relation);
        for relation in &mut output.relations {
            relation.confidence = included.next().expect("one report per resolved output relation").probability;
        }
        if provided.is_none() {
            for (entity, planned) in output.entities.iter_mut().zip(&document.entities) {
                entity.raw_score = Some(planned.confidence);
                if let Some(calibration) = calibration {
                    if let Some(namespace) = calibration.resolve_namespace(self.calibration_namespace.as_deref(), CalibrationField::Span).map_err(ExtractError::Output)? {
                        entity.confidence = Some(calibration::calibrate_binary(calibration, namespace, self.calibration_language.as_deref(),
                            CalibrationField::Span, f64::from(planned.confidence)).map_err(ExtractError::Output)? as f32);
                    }
                }
            }
        }
        verify_grounding(&output,&source)?;
        if !output.source_text_unchanged {return Err(ExtractError::Output("source_text_unchanged is false".into()));}
        Ok(Extraction {output,step_checks,slots:reports,input_ids:frozen_ids,mode,average_refinement_steps,slot_steps,energy_candidates})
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
