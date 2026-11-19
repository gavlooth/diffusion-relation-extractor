//! Source-anchored whole-triplet extraction.
//!
//! Encode immutable source bytes once and reverse twelve Gaussian annotation-noise levels along
//! `readout_trajectories` independent trajectories. Circuit samples remain revisable proposals;
//! the output reads each proposed fact by its inclusion probability under the final circuit with
//! its count node, averaged over the trajectories, and emits the top k with the k of largest
//! expected F1 (design §24.3), the same rule at every recorded call.
//! Native schemas and supplied per-call ontologies encode relation names and definitions
//! with the source encoder once; all steps and terminal consumers share those vectors.
use std::{collections::{BTreeMap,BTreeSet},fmt,path::Path};
use burn::prelude::*;
use dre_core::{BatchLayout,DocumentLayout,gpu_device};
use dre_relations::{SourcePointerContext,SlotPlan};
use dre_relations::count_field::CountRandom;
use dre_relations::field_state::{FieldAssignment,FieldState};
use dre_relations::triplet::{TripletCandidate,TripletValue,probability_with_roundoff};
use dre_relations::triplet_head::{TripletDenoiserConfig,TripletStep,TRIPLET_STEPS};
use crate::counted::{CountedFrame,DocumentCount,PreviousCall,SetSize,SetSource,SlotSets,count_draws,extended_sizes,reverse_call};
use crate::train::count_network::{CountNetwork,pooled_document_features};
use dre_relations::triplet_head::GpuCandidatePool;
use dre_relations::same_entity::{LinkMention,PreparedLinkMentions};
use dre_relations::duplicate_fact::{FactLocation,duplicate_geometry};
use dre_text::{ByteSpan,ExtractionOutput,Ontology,SentencePieceTokenizer,SourceText};
use dre_text::source::sha256;
use serde::{Deserialize,Serialize};
use crate::{config::RelationExtractorConfig,model::RelationExtractor,text::TokenizedSource};
use crate::train::checkpoint_bundle::{BundleError,BundleManifest,load_bundle};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldLikelihoodRun,StateStatistics};
mod steps;
mod terminal;
mod selection;
mod decision;
mod oracle;
mod count_score;
mod inclusion;
pub use count_score::DocumentCountScore;
#[cfg(test)] pub(crate) mod integration_probe;
pub use steps::{RefinementDiagnostics,StepReadout,StepFact,StepStatistics};
use terminal::{FinalFact,Inventory};
#[cfg(test)] mod tests;

/// Keyed streams of the D6 sampler comparison's forward state (count and slot noise).
const SAMPLER_FORWARD_PURPOSE:usize=77;

/// Statistics of one call's state for the D6 sampler comparison, single-document sets only.
fn state_statistics(state:&FieldState,sets:&SlotSets,no_relation:usize,count_mean:f64)->Result<StateStatistics,ExtractError> {
    let materialised=sets.sizes[0][0].materialised;
    let map=state.relation_log_z().argmax(2).to_data().try_to_vec_as::<i64>().map_err(|error|ExtractError::Output(error.to_string()))?;
    let map_positive=(0..materialised).filter(|&slot|sets.owner(0,0,slot).is_some_and(|owner|map[owner]!=no_relation as i64)).count();
    Ok(StateStatistics{materialised,map_positive,count_mean})
}

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ExtractionMode {ProvidedEntities,ProposedEntities}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct EntityMentions {pub id:String,pub mentions:Vec<SpanInput>}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
pub struct SpanInput {pub start_byte:usize,pub end_byte:usize}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct EntityMentionsFile {pub entities:Vec<EntityMentions>}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize)]
pub struct StepCheck {pub step:usize,pub source_unchanged:bool,pub input_ids_unchanged:bool}
/// One grounded final tuple, including nonrepresentative duplicate diagnostics.
#[derive(Debug,Clone,PartialEq,Serialize)]
pub struct SlotReport {
    pub subject_entity_id:String,pub object_entity_id:String,pub subject_span:ByteSpan,pub object_span:ByteSpan,
    pub predicate_id:String,pub emitted:bool,
    /// Inclusion probability of the fact in the document, averaged over the trajectories
    /// (design §24.3); a probability under the model, not calibrated fact correctness.
    pub fact_probability:f32,pub duplicate_representative:Option<usize>,
    pub raw_score:f32,pub distribution:Vec<f32>,pub byte_offsets:[usize;4],
}
#[derive(Debug,Clone)]
pub struct Extraction {
    pub output:ExtractionOutput,pub step_checks:Vec<StepCheck>,pub slots:Vec<SlotReport>,
    pub input_ids:Vec<u32>,pub mode:ExtractionMode,
    pub average_refinement_steps:f64,pub slot_steps:Vec<usize>,pub output_diagnostics:OutputDiagnostics,
    pub diagnostics:Option<ExtractionDiagnostics>,pub refinement:RefinementDiagnostics,pub step_readouts:Vec<StepReadout>,
    pub diffusion_times:Vec<Vec<[usize;5]>>,
    #[cfg(test)]
    pub(crate) integration_probe:Option<integration_probe::Probe>,
}
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub struct OutputDiagnostics {
    pub queries:u64,pub boundary_no_answer:u64,pub hard_repaired:u64,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExtractionDiagnostics {
    pub same_entity_links:Vec<(usize,usize,f32)>,pub duplicate_links:Vec<(usize,usize,f32)>,
    pub mention_groups:Vec<usize>,pub duplicate_representatives:Vec<Option<usize>>,
    pub hard_repaired_queries:Vec<usize>,pub report_slot_indices:Vec<usize>,
    pub retained_candidates:RetainedCandidateDiagnostics,
}
/// Host-only view of the complete source/schema-valid candidate union of the final readout.
/// `chosen[i]` says whether `facts[i]` was emitted, `decided[i]` whether it is in the expected-F1
/// top k before document constraints; `legal` is unary ontology legality, not a claim of joint
/// document feasibility.
#[derive(Debug,Clone,Serialize)]
pub struct RetainedCandidateDiagnostics {
    pub facts:Vec<RetainedFactDiagnostic>,
    pub decided:Vec<bool>,
    /// Expected F1 of the top k under the model (design §24.3).
    pub expected_f1:f64,
    pub chosen:Vec<bool>,
}
#[derive(Debug,Clone,Serialize)]
pub struct RetainedFactDiagnostic {
    /// The slot of trajectory 0's final circuit most likely to hold the fact.
    pub query:usize,
    pub subject:[usize;2],
    pub relation:usize,
    pub object:[usize;2],
    /// Inclusion probability P(fact ∈ X | final state), averaged over the trajectories.
    pub score:f32,
    pub legal:bool,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExtractionReport<'a> {
    pub source_sha256:String,pub token_count:usize,pub refinement_steps:usize,pub step_checks:&'a [StepCheck],
    pub slots:&'a [SlotReport],pub mode:ExtractionMode,pub average_refinement_steps:f64,pub slot_steps:&'a [usize],
    pub calibration_status:&'a str,pub output_diagnostics:OutputDiagnostics,pub refinement:serde_json::Value,
    #[serde(skip_serializing_if="Option::is_none")]pub learned_heads:Option<&'a ExtractionDiagnostics>,
    pub call_readouts:&'a [StepReadout],pub diffusion_times:&'a [Vec<[usize;5]>],
}
#[derive(Debug)]
pub enum ExtractError {
    Bundle(BundleError),InvalidUtf8{valid_up_to:usize},Tokenizer(String),Entity(String),EmptySource,
    TooLong{tokens:usize,max_tokens:usize},SourceChanged{step:usize,check:StepCheck},Output(String),
}
impl fmt::Display for ExtractError {
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result {match self {
        Self::Bundle(e)=>write!(f,"{e}"),Self::InvalidUtf8{valid_up_to}=>write!(f,"invalid UTF-8 after byte {valid_up_to}"),
        Self::Tokenizer(e)=>write!(f,"tokenizer: {e}"),Self::Entity(e)=>write!(f,"entity mentions: {e}"),
        Self::EmptySource=>write!(f,"the source has no token to annotate"),
        Self::TooLong{tokens,max_tokens}=>write!(f,"source has {tokens} tokens; encoder maximum is {max_tokens}"),
        Self::SourceChanged{step,check}=>write!(f,"step {step} changed immutable source: {check:?}"),Self::Output(e)=>write!(f,"output: {e}"),
    }}
}
impl std::error::Error for ExtractError {}
#[derive(Debug)]
pub struct Extractor {
    pub config:RelationExtractorConfig,pub model:RelationExtractor,pub tokenizer:SentencePieceTokenizer,pub ontology:Ontology,
    pub manifest:Option<BundleManifest>,pub entity_facts:Option<Vec<dre_relations::factor_constraints::EntityFacts>>,
    pub capture_diagnostics:bool,pub record_step_readouts:bool,pub output_schema:Option<String>,pub(crate) device:Device,
    /// H049 count network of the bundle (κ and the count evidence strength).
    pub count_network:CountNetwork,
    pub(crate) oracle_gold_proposals:bool,
    #[cfg(test)]
    pub(crate) diagnostic_gold:Vec<integration_probe::GoldRelation>,
}
#[derive(Default)]
struct EntityLinkCache {
    probabilities:BTreeMap<((usize,usize),(usize,usize)),f32>,
    positive:BTreeMap<(usize,usize),Vec<(usize,usize)>>,
    /// The previous completely prepared induced graph. A trial differing by one
    /// candidate discovers only pairs incident to its newly activated mentions.
    active:BTreeSet<(usize,usize)>,
}

#[derive(Default)]
struct DuplicateCache {
    probabilities:BTreeMap<(usize,usize),f32>,
    /// Immutable unary banks: adding candidates never recopies earlier rows.
    banks:Vec<Tensor<2>>,
    rows:BTreeMap<usize,(usize,usize)>,
}

/// Content-token pools for one directed raw fact, never its sampled pointer aliases.
#[derive(Debug,Clone,PartialEq,Eq)]
pub(crate) struct DuplicateRow {
    pub(crate) row:usize,
    pub(crate) query:usize,
    subject:std::ops::Range<usize>,
    object:std::ops::Range<usize>,
}
impl DuplicateRow {
    pub(crate) fn from_raw_spans(row:usize,document:usize,first_token:usize,query:usize,text:&str,
        covers:impl Iterator<Item=(usize,usize)>+Clone,spans:[(usize,usize);2])->Option<Self>{
        let subject=LinkMention::from_raw_span(row,document,first_token,text,covers.clone(),spans[0])?;
        let object=LinkMention::from_raw_span(row,document,first_token,text,covers,spans[1])?;
        Some(Self{row,query,subject:subject.token_start..subject.token_end,object:object.token_start..object.token_end})
    }
}

/// Shared source-grounded duplicate features for current training and inference.
/// Rows use the shared raw-mention content covers, with directed subject/object pools.
/// The exact weighted circuit relation marginal is detached input metadata.
/// Feature construction preserves source/hidden/definition attachment; detector callers
/// detach the completed base so duplicate BCE trains only the detector.
pub(crate) fn terminal_duplicate_base(source:Tensor<3>,hidden:Tensor<3>,rows:&[DuplicateRow],
    relation_probabilities:Tensor<2>,relations:Tensor<2>)->Tensor<2> {
    let h=source.dims()[2];let device=source.device();
    assert_eq!(relation_probabilities.dims(),[rows.len(),relations.dims()[0]]);
    assert_eq!(relations.dims()[1],h);
    if rows.is_empty(){return Tensor::zeros([0,4*h],&device);}
    let semantic_relation=relation_probabilities.detach().matmul(relations);
    let mut features=Vec::with_capacity(rows.len());
    for (index,entry) in rows.iter().enumerate() {
        let row=entry.row;let query=entry.query;
        let pool=|tokens:std::ops::Range<usize>|source.clone().slice([row..row+1,tokens]).mean_dim(1).reshape([1,h]);
        features.push(Tensor::cat(vec![hidden.clone().slice([row..row+1,query..query+1]).reshape([1,h]),
            pool(entry.subject.clone()),pool(entry.object.clone()),semantic_relation.clone().slice([index..index+1])],1));
    }
    Tensor::cat(features,0)
}

/// One validated, current-call inventory shared by native schemas and supplied definitions.
/// Indices are transient positions, never learned classifier rows.
struct PreparedExtractionOntology<'a> {
    definitions:&'a [crate::ontology::RelationDefinition],
    labels:Vec<String>,
    allowed:Vec<usize>,
    no_relation:usize,
    identity:String,
    solver:dre_relations::factor_constraints::ConstraintSolver,
}
impl<'a> PreparedExtractionOntology<'a> {
    fn native(config:&'a RelationExtractorConfig,schema:&str)->Result<Self,ExtractError> {
        config.ontology.validate_definitions().map_err(ExtractError::Output)?;
        let domain=crate::schema_domain::schema_domain(config,Some(schema)).map_err(ExtractError::Output)?;
        let mut labels=config.ontology.labels.clone();
        for &index in domain.labels() {
            labels[index]=crate::schema_domain::native_label(config,schema,index).map_err(ExtractError::Output)?.to_owned();
        }
        Ok(Self{definitions:&config.ontology.relations,labels,allowed:domain.labels().to_vec(),
            no_relation:config.no_relation_label(),identity:schema.to_owned(),
            solver:crate::guidance::PreparedOntology::for_schema(config,schema).map_err(ExtractError::Output)?.solver})
    }
    fn supplied(config:&RelationExtractorConfig,ontology:&'a crate::config::OntologyConfig)->Result<Self,ExtractError> {
        crate::ontology::validate_definitions(&ontology.relations,&ontology.no_relation).map_err(ExtractError::Output)?;
        let labels=ontology.relations.iter().map(|definition|definition.id.clone()).collect::<Vec<_>>();
        if labels!=ontology.labels{return Err(ExtractError::Output("ontology labels must match relation definition IDs in order".into()));}
        for definition in &ontology.relations {
            let canonical=config.output_schemas.iter().find_map(|schema|schema.label_mapping.get(&definition.id))
                .unwrap_or(&definition.id);
            if let Some(known)=config.ontology.relations.iter().find(|known|known.id==*canonical) {
                if known.name!=definition.name||known.description!=definition.description {
                    return Err(ExtractError::Output(format!("supplied relation {} collides with a configured definition",definition.id)));
                }
            }
        }
        let no_relation=ontology.no_relation_index().ok_or_else(||ExtractError::Output("supplied ontology requires its explicit EMPTY entry".into()))?;
        let identity=format!("supplied:{}",dre_text::source::sha256_hex(&sha256(
            &serde_json::to_vec(ontology).map_err(|error|ExtractError::Output(error.to_string()))?)));
        // Native source rules are not inferred from arbitrary caller-chosen IDs.
        let solver=dre_relations::factor_constraints::OntologyConstraints::compile_many(&[],&labels,no_relation).map_err(ExtractError::Output)?;
        Ok(Self{definitions:&ontology.relations,allowed:(0..labels.len()).collect(),labels,no_relation,identity,solver})
    }
}

impl Extractor {
    pub fn from_bundle(dir:&Path)->Result<Self,ExtractError>{
        let device=gpu_device();let bundle=load_bundle(dir,&device).map_err(ExtractError::Bundle)?;
        let count_network=CountNetwork::load(dir).map_err(ExtractError::Output)?;
        let mut extractor=Self::new(bundle.config,bundle.model.valid(),bundle.tokenizer,count_network,device)?;
        extractor.manifest=Some(bundle.manifest);Ok(extractor)
    }
    pub fn new(config:RelationExtractorConfig,model:RelationExtractor,tokenizer:SentencePieceTokenizer,count_network:CountNetwork,
        device:Device)->Result<Self,ExtractError>{
        config.ontology.validate_definitions().map_err(ExtractError::Output)?;
        crate::schema_domain::validate_schemas(&config).map_err(ExtractError::Output)?;
        let ontology=config.ontology.ontology().map_err(|e|ExtractError::Output(e.to_string()))?;
        if count_network.input_width!=crate::train::count_network::feature_width(&config)||count_network.roots!=dre_relations::triplet_head::DOCUMENT_STATES {
            return Err(ExtractError::Output("count network widths differ from the encoder and document root".into()));
        }
        Ok(Self{config,model:model.valid(),tokenizer,ontology,manifest:None,entity_facts:None,
            capture_diagnostics:false,record_step_readouts:false,output_schema:None,device,count_network,oracle_gold_proposals:false,
            #[cfg(test)]
            diagnostic_gold:Vec::new()})
    }
    pub fn extract(&self,id:&str,raw:&[u8],entities:&[EntityMentions])->Result<Extraction,ExtractError>{
        self.extract_mode(id,raw,Some(entities),ExtractionMode::ProvidedEntities)
    }
    pub fn extract_mode(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode)->Result<Extraction,ExtractError>{
        self.extract_mode_with_facts(id,raw,provided,mode,self.entity_facts.as_deref())
    }
    pub(crate) fn extract_mode_with_facts(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>)->Result<Extraction,ExtractError>{
        let schema=crate::schema_domain::schema_domain(&self.config,self.output_schema.as_deref()).map_err(ExtractError::Output)?;
        self.extract_mode_with_schema(id,raw,provided,mode,facts,schema.id())
    }
    pub fn extract_mode_with_schema(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str)->Result<Extraction,ExtractError>{
        let relations=self.model.encode_relations(&self.tokenizer,&self.config.ontology.relations,&self.device).map_err(ExtractError::Output)?;
        self.extract_mode_with_schema_and_relations(id,raw,provided,mode,facts,output_schema,&relations)
    }
    pub fn extract_mode_with_schema_and_relations(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str,
        relations:&Tensor<2>)->Result<Extraction,ExtractError>{
        let ontology=PreparedExtractionOntology::native(&self.config,output_schema)?;
        self.extract_prepared(id,raw,provided,mode,facts,&ontology,relations,None).map(|(extraction,_)|extraction)
    }
    /// Measure fixed source-gold events on the actual frames of either entity mode.
    /// Measurement does not change the extraction state, proposals or selected output.
    pub(crate) fn extract_with_gold_likelihood(&self,example:&ProductionExample,relations:&Tensor<2>,
        provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>)
        ->Result<(Extraction,DocumentGoldLikelihood),ExtractError>{
        let ontology=PreparedExtractionOntology::native(&self.config,&example.output_schema)?;
        let (extraction,likelihood)=self.extract_prepared(&example.record.id,example.record.text.as_bytes(),provided,
            mode,facts,&ontology,relations,Some(example))?;
        Ok((extraction,likelihood.expect("gold likelihood was requested")))
    }
    /// Extract with a supplied text ontology using the already-loaded model weights.
    /// The ontology includes one explicit EMPTY definition named by `no_relation`.
    /// Positive output IDs are exactly the supplied definition IDs.
    pub fn extract_mode_with_ontology(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        ontology:&crate::config::OntologyConfig)->Result<Extraction,ExtractError>{
        let ontology=PreparedExtractionOntology::supplied(&self.config,ontology)?;
        let relations=self.model.encode_relations(&self.tokenizer,ontology.definitions,&self.device).map_err(ExtractError::Output)?;
        self.extract_prepared(id,raw,provided,mode,self.entity_facts.as_deref(),&ontology,&relations,None).map(|(extraction,_)|extraction)
    }
    #[allow(clippy::too_many_arguments)]
    fn extract_prepared(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,ontology:&PreparedExtractionOntology<'_>,
        relations:&Tensor<2>,gold:Option<&ProductionExample>)->Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>{
        if (mode==ExtractionMode::ProvidedEntities)!=provided.is_some(){return Err(ExtractError::Entity("provided mode requires mentions; proposed mode accepts source only".into()));}
        if facts.is_some()&&provided.is_none(){return Err(ExtractError::Entity("entity facts require provided entities".into()));}
        let source=SourceText::from_bytes(raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        validate_provided(&source,provided,facts)?;
        let snapshot=sha256(raw);
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|e|ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        let frozen_ids=tokenized.ids().to_vec();
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(frozen_ids.iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),&self.device);
        let phase=|name:&'static str|dre_core::profile::component(name,||self.device.clone());
        let encode_phase=phase("extract_encode");
        let encoded=self.model.encode(&input_ids,&layout);
        let prior=self.model.prepare_source_prior(encoded.h_final.clone(),&layout);
        // H049 (design §23): Q is the layout capacity, the support of the count field. Each call's
        // slot set is the count state's materialised prefix (phase 2 adds slots up to C*).
        let capacity=TripletDenoiserConfig::query_count(t);
        let source_plan=SlotPlan::queries(&layout.host,&[vec![1]]).map_err(|e|ExtractError::Output(e.to_string()))?;
        let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
        let docs=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}];
        let source_context=SourcePointerContext::new(&source_plan,encoded.h_final.clone(),&docs,self.model.denoiser.pointer_head.none.val()).map_err(ExtractError::Output)?;
        let supplied=provided.map(|entities|supplied_span_coordinates(&source_context,entities)).transpose()?;
        let mut cache=self.model.denoiser.prepare(encoded.h_early,encoded.h_final.clone(),&layout);
        cache.token_priors=Some(self.model.source_token_priors(&prior,&layout));
        cache.span_prior=Some((self.model.mention_head.clone(),prior.cache));
        let mut identity=id.as_bytes().to_vec();identity.extend_from_slice(&snapshot);identity.extend_from_slice(ontology.identity.as_bytes());
        let identity=sha256(&identity);
        let seed=self.config.train.sampling_seed;
        let features=pooled_document_features(&encoded.h_final,&[vec![(0,t)]]).map_err(ExtractError::Output)?.remove(0);
        drop(encode_phase);
        let set_source=SetSource{layout:&layout.host,source:&source_context,allowed:vec![(0,0,ontology.allowed.clone())],
            labels:ontology.labels.len(),no_relation:ontology.no_relation,device:self.device.clone()};
        // Independent reverse trajectories (design §24.3), keyed by the document and their index;
        // trajectory 0 keeps the document key of a single-trajectory extraction.
        let mut chains=(0..self.config.guidance.readout_trajectories).map(|trajectory|{
            let mut bytes=identity.to_vec();if trajectory>0 {bytes.extend_from_slice(&(trajectory as u64).to_le_bytes());}
            let key=u64::from_le_bytes(sha256(&bytes)[..8].try_into().expect("eight hash bytes"));
            let key=if trajectory==0 {u64::from_le_bytes(identity[..8].try_into().expect("eight hash bytes"))} else {key};
            let counts=vec![vec![DocumentCount::hidden(capacity,features.clone(),t,key).map_err(ExtractError::Output)?]];
            let sets=set_source.sets(vec![vec![SetSize::of(&counts[0][0].state)]]).map_err(ExtractError::Output)?;
            let state=sets.hidden_state(&set_source).map_err(ExtractError::Output)?;
            let pool=GpuCandidatePool::new(&sets.plan,ontology.no_relation,&self.device);
            Ok(Chain{keys:vec![vec![key]],counts,sets,state,pool,previous:None,dropped:Vec::new()})
        }).collect::<Result<Vec<_>,ExtractError>>()?;
        let mut step_checks=Vec::with_capacity(TRIPLET_STEPS);let mut readouts=Vec::new();
        let mut diffusion_times=Vec::with_capacity(TRIPLET_STEPS);
        let mut refinement=RefinementDiagnostics::default();
        let mut slot_calls=vec![0usize;capacity];
        let mut terminal=None;let mut terminal_calls=None;
        #[cfg(test)]
        let mut integration_probe=None;
        let mut gold_likelihood=gold.map(|example|GoldLikelihoodRun::new(&self.config,example,&source_context,capacity));
        let oracle=if self.oracle_gold_proposals{
            Some(oracle::OracleInventory::new(gold.ok_or_else(||ExtractError::Output("gold oracle requires a validation example".into()))?,
                &self.config,&source_context)?)
        }else{None};
        for step in 0..TRIPLET_STEPS {
            let last=step+1==TRIPLET_STEPS;
            // A call's fact readout (and its readout extension) is computed where it is reported: the
            // last call, and the first call when readouts are recorded (D9 compares the two). The
            // reverse step reads neither, so the chain does not depend on which calls are read.
            let read=last||(step==0&&(self.record_step_readouts||gold.is_some()));
            diffusion_times.push(chains[0].state.field_times());
            let mut calls=Vec::with_capacity(chains.len());
            for (trajectory,chain) in chains.iter_mut().enumerate() {
                let call_phase=phase("extract_call_forward");
                cache.reset_slot_metadata();
                // S1 self-conditioning (design §7): each call reads its own trajectory's previous call's
                // circuit marginals as a separate query input; call one reads none.
                let frame=self.model.denoiser.step_with(&chain.sets.plan,&chain.sets.slots,&cache,&chain.sets.context,relations,&chain.sets.domains,
                    &chain.state,&chain.sets.reference,supplied.as_deref(),chain.previous.as_ref().map(|call|call.on(&chain.sets)).as_ref())
                    .map_err(ExtractError::Output)?;
                let materialised=chain.sets.sizes[0][0].materialised;
                let mut counted=CountedFrame::new(frame,&chain.sets,&chain.counts,&self.count_network).map_err(ExtractError::Output)?;
                let draws=count_draws(&counted.posteriors,&chain.counts,seed).map_err(ExtractError::Output)?;
                drop(call_phase);
                let drawn=draws[0][0].1;
                // Phase 2: slots M..C* join this call without a state; materialised slots do not read them.
                // The count law is read again on the extended frame, so the call's view, readout and
                // diagnostics combine it with slot factors of one frame.
                if let Some(sizes)=extended_sizes(&chain.sets,&[vec![drawn]]) {
                    let _phase=phase("extract_phase_two_forward");
                    (chain.sets,chain.state,chain.pool)=chain.sets.moved(&set_source,sizes,&chain.state,&chain.pool).map_err(ExtractError::Output)?;
                    cache.reset_slot_metadata();
                    let frame=self.model.denoiser.step_with(&chain.sets.plan,&chain.sets.slots,&cache,&chain.sets.context,relations,&chain.sets.domains,
                        &chain.state,&chain.sets.reference,supplied.as_deref(),chain.previous.as_ref().map(|call|call.on(&chain.sets)).as_ref())
                        .map_err(ExtractError::Output)?;
                    counted=CountedFrame::new(frame,&chain.sets,&chain.counts,&self.count_network).map_err(ExtractError::Output)?;
                }
                let q=chain.sets.owners();
                let view=counted.view(&chain.sets).map_err(ExtractError::Output)?;
                let propose_phase=phase("extract_propose");
                let feedback=self.model.denoiser.propose(&view,&chain.sets.context,&mut chain.pool,&chain.keys,&chain.sets.logical_ids,
                    seed,step,last).map_err(ExtractError::Output)?;
                drop(propose_phase);
                // Executed slot-steps and `refinement.slots` both describe trajectory 0's chain, so
                // their ratio is the refinement depth per slot, independent of R and of readout extensions.
                if trajectory==0 {
                    refinement.executed_step_sum+=q as u64;
                    let check=StepCheck{step:step+1,source_unchanged:sha256(raw)==snapshot&&source.matches(raw),
                        input_ids_unchanged:tokenized.ids()==frozen_ids.as_slice()};
                    if !check.source_unchanged||!check.input_ids_unchanged{return Err(ExtractError::SourceChanged{step:step+1,check});}
                    step_checks.push(check);
                    for &slot in &chain.sets.logical_ids {slot_calls[slot]+=1;}
                    let feedback_counts=Tensor::cat(vec![feedback.invalid_draws,feedback.rejection_counts,
                        feedback.valid_unique_candidates,feedback.valid_modal_proposals],0)
                        .to_data().try_to_vec_as::<i64>().map_err(|error|ExtractError::Output(error.to_string()))?;
                    let count_mean=counted.posteriors[0][0].counts().iter().enumerate().map(|(count,p)|count as f64*p).sum();
                    refinement.steps.push(StepStatistics{step:step+1,executed_slots:q as u64,
                        invalid_draws:feedback_counts[0] as u64,total_draws:feedback.total_draws as u64,
                        unsupported_token_byte_draws:feedback_counts[1] as u64,invalid_raw_span_draws:feedback_counts[2] as u64,
                        supplied_inventory_draws:feedback_counts[3] as u64,unavailable_positive_draws:feedback_counts[4] as u64,
                        valid_unique_slot_candidates:feedback_counts[5] as u64,modal_attempts:feedback.modal_attempts as u64,
                        valid_modal_proposals:feedback_counts[6] as u64,probability_clamps:feedback.probability_clamps as u64,
                        materialised_slots:materialised as u64,phase_two_slots:(q-materialised) as u64,count_draw:drawn as u64,count_mean,
                        ..Default::default()});
                    // After the step's draw readback, so its wall time contains only this measurement.
                    if let Some(run)=gold_likelihood.as_mut(){
                        if run.prefix_slots()>q {
                            // Diagnostic only: the gold prefix needs slots this call does not compute.
                            let _phase=phase("extract_gold_diagnostic_forward");
                            let started=std::time::Instant::now();
                            let sizes=vec![vec![SetSize{size:run.prefix_slots(),materialised}]];
                            let (diagnostic,diagnostic_state,diagnostic_pool)=chain.sets.moved(&set_source,sizes,&chain.state,&chain.pool).map_err(ExtractError::Output)?;
                            cache.reset_slot_metadata();
                            let diagnostic_frame=self.model.denoiser.step_with(&diagnostic.plan,&diagnostic.slots,&cache,&diagnostic.context,relations,
                                &diagnostic.domains,&diagnostic_state,&diagnostic.reference,supplied.as_deref(),
                                chain.previous.as_ref().map(|call|call.on(&diagnostic)).as_ref()).map_err(ExtractError::Output)?;
                            let measured=CountedFrame::new(diagnostic_frame,&diagnostic,&chain.counts,&self.count_network).map_err(ExtractError::Output)?;
                            let diagnostic_view=measured.view(&diagnostic).map_err(ExtractError::Output)?;
                            run.add_seconds(started.elapsed().as_secs_f64());
                            run.measure(step+1,&measured.frame,&diagnostic_view,&diagnostic_pool,&diagnostic.context,&measured.inputs[0][0]);
                        }else{let _phase=phase("extract_gold_diagnostic");run.measure(step+1,&counted.frame,&view,&chain.pool,&chain.sets.context,&counted.inputs[0][0]);}
                        // D6 sampler comparison, no gradient, exhaustive documents: the chain's state against
                        // a forward corruption of the gold document at this call's noise level (zero
                        // self-conditioning input), and the recovery of that gold document from it.
                        if let Some(clean)=run.sampler_clean() {
                            let _phase=phase("extract_d6_forward");
                            let started=std::time::Instant::now();let time=TRIPLET_STEPS-step;let document_key=chain.keys[0][0];
                            let chain_statistics=state_statistics(&chain.state,&chain.sets,ontology.no_relation,count_mean)?;
                            let mut forward=vec![vec![DocumentCount::hidden(capacity,chain.counts[0][0].features.clone(),t,document_key).map_err(ExtractError::Output)?]];
                            let count=&mut forward[0][0];
                            count.state=count.state.corrupt(clean.len(),time,&mut CountRandom::new(document_key,seed,SAMPLER_FORWARD_PURPOSE,time))
                                .map_err(ExtractError::Output)?;
                            let materialised=count.state.materialised();
                            let forward_sets=set_source.sets(vec![vec![SetSize{size:materialised.max(clean.len()).max(1),materialised}]]).map_err(ExtractError::Output)?;
                            let empty=FieldAssignment{relation:ontology.no_relation,endpoints:[dre_relations::PointerEndpoint{token:0,byte_offset:0};4]};
                            let (mut assignments,mut times)=(vec![None;forward_sets.owners()],vec![TRIPLET_STEPS;forward_sets.owners()]);
                            for slot in 0..materialised {
                                let owner=forward_sets.owner(0,0,slot).expect("materialised slot is present");
                                assignments[owner]=Some(clean.get(slot).cloned().unwrap_or_else(||empty.clone()));times[owner]=time;
                            }
                            let forward_state=FieldState::corrupt(&forward_sets.plan,&forward_sets.domains,&forward_sets.reference,ontology.labels.len(),
                                ontology.no_relation,&assignments,&times,&chain.keys,seed,SAMPLER_FORWARD_PURPOSE).map_err(ExtractError::Output)?;
                            cache.reset_slot_metadata();
                            let forward_frame=self.model.denoiser.step(&forward_sets.plan,&forward_sets.slots,&cache,&forward_sets.context,relations,
                                &forward_sets.domains,&forward_state,&forward_sets.reference,supplied.as_deref()).map_err(ExtractError::Output)?;
                            let forward_counted=CountedFrame::new(forward_frame,&forward_sets,&forward,&self.count_network).map_err(ExtractError::Output)?;
                            let forward_mean=forward_counted.posteriors[0][0].counts().iter().enumerate().map(|(count,p)|count as f64*p).sum();
                            let forward_statistics=state_statistics(&forward_state,&forward_sets,ontology.no_relation,forward_mean)?;
                            run.measure_sampler(chain_statistics,forward_statistics,&forward_counted.frame,&forward_counted.inputs[0][0]);
                            run.add_seconds(started.elapsed().as_secs_f64());
                        }
                    }
                }
                refinement.steps.last_mut().expect("current step").sampled_positive_slots+=drawn as u64;
                // The readout's slots cover the count law (design §24.3): extend this call's set while
                // P(C > S | s) exceeds the f32 roundoff of a reported probability.
                let size=chain.sets.sizes[0][0];
                let covering=dre_relations::fact_inclusion::covering_slots(&counted.posteriors[0][0],size.size,inclusion::log_omitted_tolerance());
                let extended=if read&&covering>size.size {
                    let _phase=phase("extract_readout_extension_forward");
                    let (sets,state,_)=chain.sets.moved(&set_source,vec![vec![SetSize{size:covering,..size}]],&chain.state,&chain.pool)
                        .map_err(ExtractError::Output)?;
                    cache.reset_slot_metadata();
                    let frame=self.model.denoiser.step_with(&sets.plan,&sets.slots,&cache,&sets.context,relations,&sets.domains,&state,&sets.reference,
                        supplied.as_deref(),chain.previous.as_ref().map(|call|call.on(&sets)).as_ref()).map_err(ExtractError::Output)?;
                    let counted=CountedFrame::new(frame,&sets,&chain.counts,&self.count_network).map_err(ExtractError::Output)?;
                    Some((sets,counted))
                }else{None};
                let previous=(!last).then(||PreviousCall::new(view.self_condition(),&chain.sets));
                calls.push(Call{counted,draw:draws[0][0],extended,previous});
            }
            if read {
                let read_phase=phase("extract_read_call");
                let call=self.read_call(&source,&chains,&calls,ontology,provided,oracle.as_ref().filter(|_|last))?;
                drop(read_phase);
                let statistics=refinement.steps.last_mut().expect("current step");
                call.record(statistics);
                if last {terminal=Some(call);} else {
                    let _phase=phase("extract_call_projection");
                    let (counted,_)=calls[0].reporting(&chains[0]);
                    let (selection,legal)=self.project_final(&source,&offsets,&encoded.h_final,&counted.frame,&call.inventory,&call.count_law,provided,facts,
                        &ontology.solver,&mut EntityLinkCache::default(),&mut DuplicateCache::default())?;
                    if let Some(run)=gold_likelihood.as_mut(){run.measure_projection(step+1,&call.proposed_values,&call.scored(),&selection.chosen,&selection.decided);}
                    readouts.push(step_readout(step+1,&call.inventory.facts,&selection,&legal,&ontology.labels));
                }
            }
            if last {
                #[cfg(test)]
                if !self.diagnostic_gold.is_empty(){
                    let (call,chain)=(&calls[0],&chains[0]);
                    let view=call.counted.view(&chain.sets).map_err(ExtractError::Output)?;
                    let scores=view.score_candidate_pool(&chain.pool);
                    integration_probe=Some(integration_probe::measure(&view,&chain.pool,&scores,&self.diagnostic_gold,
                        &chains[0].sets.context,&chains[0].sets.reference,ontology.no_relation)?);
                }
                terminal_calls=Some(calls);
                break;
            }
            for (trajectory,(chain,call)) in chains.iter_mut().zip(calls).enumerate() {
                let _phase=phase("extract_reverse_call");
                let (next,next_state,next_pool,moves)=reverse_call(&call.counted.frame,&chain.sets,&chain.state,&chain.pool,&mut chain.counts,
                    &[vec![Some(call.draw)]],&chain.keys,seed,step,&set_source).map_err(ExtractError::Output)?;
                // The candidate union holds everything proposed so far (§24.3): facts proposed on slots
                // this bridge removes stay candidates as facts, not as slot rows.
                if moves[0][0].removals>0 {
                    chain.dropped.extend(chain.pool.materialize().map_err(ExtractError::Output)?.into_iter().map(|(_,candidate)|candidate));
                }
                if trajectory==0 {
                    let statistics=refinement.steps.last_mut().expect("current step");
                    statistics.births=moves[0][0].births as u64;statistics.removals=moves[0][0].removals as u64;
                }
                (chain.sets,chain.state,chain.pool,chain.previous)=(next,next_state,next_pool,call.previous);
            }
        }
        refinement.slots=slot_calls.iter().filter(|&&calls|calls>0).count() as u64;
        let call=terminal.expect("all denoising steps");
        let calls=terminal_calls.expect("the last call's frames");
        refinement.oracle=call.oracle.clone();
        let (counted,reporting)=calls[0].reporting(&chains[0]);
        let frame=&counted.frame;
        let context=&reporting.context;
        let labels=&ontology.labels;
        let pool=&call.inventory;
        let mut link_cache=EntityLinkCache::default();
        let final_phase=phase("extract_final_projection_and_evidence");
        let mut duplicate_cache=DuplicateCache::default();
        let (selection,legal)=self.project_final(&source,&offsets,&encoded.h_final,frame,pool,&call.count_law,provided,facts,&ontology.solver,
            &mut link_cache,&mut duplicate_cache)?;
        let selected=selection.chosen.clone();
        if let Some(run)=gold_likelihood.as_mut(){run.measure_projection(TRIPLET_STEPS,&call.proposed_values,&call.scored(),&selected,&selection.decided);}
        if self.record_step_readouts||gold.is_some() {readouts.push(step_readout(TRIPLET_STEPS,&pool.facts,&selection,&legal,labels));}
        let mut decisions=pool.facts.iter().zip(&selected).filter(|(_,chosen)|**chosen)
            .map(|(fact,_)|fact.clone()).collect::<Vec<_>>();
        // Evidence spans read each emitted fact at its most likely slot of trajectory 0's final
        // circuit; facts sharing a slot are read in successive rounds.
        cache.reset_slot_metadata();
        let slots=frame.hidden.dims()[1];
        let mut pending=(0..decisions.len()).collect::<Vec<_>>();
        while !pending.is_empty() {
            let mut chosen=vec![None;slots];let mut round=Vec::new();
            pending.retain(|&index|{let fact=&decisions[index];
                if chosen[fact.query].is_some() {return true;}
                chosen[fact.query]=Some(fact.candidate());round.push(index);false});
            let (evidence_start,evidence_end)=self.model.denoiser.evidence_for_candidates(&cache,context,frame,&chosen,ontology.no_relation);
            let starts=evidence_start.argmax(2).to_data().try_to_vec_as::<i32>().map_err(|e|ExtractError::Output(e.to_string()))?;
            let ends=evidence_end.argmax(2).to_data().try_to_vec_as::<i32>().map_err(|e|ExtractError::Output(e.to_string()))?;
            for index in round {let fact=&mut decisions[index];let query=fact.query;
                if starts[query]>=0&&ends[query]>=starts[query]&&(ends[query] as usize)<t {
                    fact.evidence=ByteSpan::new(offsets[starts[query] as usize].0,offsets[ends[query] as usize].1).ok().into_iter().collect();
                }
            }
        }
        drop(final_phase);
        let inventory=terminal::inventory(&source,decisions,labels,&ontology.allowed,ontology.no_relation);
        let (groups,same_entity_links)=Self::link_final(&inventory.mentions,provided,&link_cache,self.capture_diagnostics)?;
        let index_of=pool.facts.iter().enumerate().map(|(index,fact)|((fact.subject,fact.relation,fact.object),index)).collect::<BTreeMap<_,_>>();
        let selected_indices=inventory.facts.iter().map(|fact|index_of[&(fact.subject,fact.relation,fact.object)]).collect::<Vec<_>>();
        let selected_final=inventory.facts.iter().collect::<Vec<_>>();
        let duplicate_links=self.duplicate_final(&selected_final,&inventory.endpoints,&groups,&selected_indices,&duplicate_cache.probabilities)?;
        let representatives=(0..inventory.facts.len()).collect::<Vec<_>>();
        let repaired_facts=selection.repaired.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(index)).collect::<Vec<_>>();
        let emitted=vec![true;inventory.facts.len()];
        let (mut output,reports)=terminal::output(id,&source,labels,&inventory,&groups,&representatives,&emitted,provided)?;
        let fallback=selection.components.iter().any(|component|component.status!=dre_relations::factor_constraints::ComponentStatus::Exact);
        let constraint_report=dre_relations::factor_constraints::ConstraintReport{
            namespace:ontology.identity.clone(),
            fallback,components:selection.components};
        output.constraints=crate::guidance::output_constraints(&[crate::guidance::DocumentConstraintReport{row:0,document:0,report:constraint_report}]);
        let mut diagnostics=inventory.diagnostics;
        // The slots read by trajectory 0's final readout, not the emitted facts.
        diagnostics.queries=reporting.owners() as u64;
        diagnostics.hard_repaired=repaired_facts.len() as u64;
        let report_slot_indices=inventory.facts.iter().map(|fact|fact.query).collect();
        Ok((Extraction{output,step_checks,slots:reports,
            #[cfg(test)]
            integration_probe,
            input_ids:frozen_ids,mode,average_refinement_steps:refinement.executed_step_sum as f64/refinement.slots.max(1) as f64,
            slot_steps:chains[0].sets.logical_ids.iter().map(|&slot|slot_calls[slot]).collect(),output_diagnostics:diagnostics,
            diagnostics:self.capture_diagnostics.then(||ExtractionDiagnostics{same_entity_links,duplicate_links,mention_groups:groups,
                duplicate_representatives:representatives.iter().map(|&index|Some(inventory.facts[index].query)).collect(),
                hard_repaired_queries:repaired_facts.iter().map(|&index|pool.facts[index].query).collect::<BTreeSet<_>>().into_iter().collect(),
                report_slot_indices,
                retained_candidates:RetainedCandidateDiagnostics{
                    facts:pool.facts.iter().zip(legal).map(|(fact,legal)|RetainedFactDiagnostic{
                        query:fact.query,subject:[fact.subject.0,fact.subject.1],relation:fact.relation,
                        object:[fact.object.0,fact.object.1],score:fact.score,legal,
                    }).collect(),
                    decided:selection.decided,expected_f1:selection.decision.expected_f1,chosen:selected,
                }}),
            refinement,step_readouts:readouts,diffusion_times},gold_likelihood.map(GoldLikelihoodRun::finish)))
    }
    pub fn report<'a>(&self,raw:&[u8],extraction:&'a Extraction)->ExtractionReport<'a>{
        ExtractionReport{source_sha256:dre_text::source::sha256_hex(&sha256(raw)),token_count:extraction.input_ids.len(),
            refinement_steps:extraction.step_checks.len(),step_checks:&extraction.step_checks,slots:&extraction.slots,mode:extraction.mode,
            average_refinement_steps:extraction.average_refinement_steps,slot_steps:&extraction.slot_steps,
            calibration_status:&extraction.output.calibration_status,output_diagnostics:extraction.output_diagnostics,
            refinement:extraction.refinement.report(),learned_heads:extraction.diagnostics.as_ref(),
            call_readouts:&extraction.step_readouts,diffusion_times:&extraction.diffusion_times}
    }
}

fn validate_provided(source:&SourceText,provided:Option<&[EntityMentions]>,facts:Option<&[dre_relations::factor_constraints::EntityFacts]>)->Result<(),ExtractError>{
    let Some(entities)=provided else{return Ok(());};let mut ids=BTreeSet::new();let mut spans=BTreeMap::new();
    for (index,entity) in entities.iter().enumerate(){
        if !ids.insert(entity.id.as_str())||entity.mentions.is_empty(){return Err(ExtractError::Entity("provided entity IDs must be unique and have a mention".into()));}
        for span in &entity.mentions {
            let bytes=ByteSpan::new(span.start_byte,span.end_byte).map_err(|e|ExtractError::Entity(e.to_string()))?;
            source.check_span(bytes).map_err(|e|ExtractError::Entity(e.to_string()))?;
            if bytes.start()==bytes.end(){return Err(ExtractError::Entity("empty provided mention".into()));}
            if let Some(previous)=spans.insert((span.start_byte,span.end_byte),index).filter(|&previous|previous!=index){
                return Err(ExtractError::Entity(format!("provided mention belongs to multiple clusters: {}..{} in {} and {}; shared-span provided diagnostics are skipped",
                    span.start_byte,span.end_byte,entities[previous].id,entity.id)));
            }
        }
    }
    if let Some(facts)=facts {if facts.len()!=entities.len()||facts.iter().zip(entities).any(|(fact,entity)|fact.id!=entity.id){return Err(ExtractError::Entity("entity facts must match provided IDs and order".into()));}}
    Ok(())
}

fn supplied_span_coordinates(context:&SourcePointerContext,entities:&[EntityMentions])->Result<Vec<Vec<Vec<[usize;4]>>>,ExtractError>{
    let mut spans=BTreeSet::new();
    for entity in entities {for span in &entity.mentions {
        let representations=context.span_endpoints(0,0,span.start_byte,span.end_byte);
        if representations.is_empty(){return Err(ExtractError::Entity(format!("supplied mention {}..{} has no exact token/byte representation",span.start_byte,span.end_byte)));}
        for [start,end] in representations {spans.insert([start.token,end.token,start.byte_offset,end.byte_offset]);}
    }}
    Ok(vec![vec![spans.into_iter().collect()]])
}

/// One reverse trajectory of the extraction (design §24.3) with its previous call's marginals
/// (self-conditioning input, design §7; none before the first call) and the facts proposed on
/// slots a bridge has since removed (still candidates of the union).
struct Chain {keys:Vec<Vec<u64>>,counts:Vec<Vec<DocumentCount>>,sets:SlotSets,state:FieldState,pool:GpuCandidatePool,previous:Option<PreviousCall>,
    dropped:Vec<TripletCandidate>}

/// One trajectory's call: its circuit with the count law read on it, the drawn (root, count), when
/// the call's slots did not cover the count law the readout extension, and the marginals the next
/// call reads (none at the last call).
struct Call {counted:CountedFrame,draw:(usize,usize),extended:Option<(SlotSets,CountedFrame)>,previous:Option<PreviousCall>}
impl Call {
    /// The readout circuit, with its count law, and its slot set.
    fn reporting<'a>(&'a self,chain:&'a Chain)->(&'a CountedFrame,&'a SlotSets) {
        match &self.extended {Some((sets,counted))=>(counted,sets),None=>(&self.counted,&chain.sets)}
    }
    fn readout<'a>(&'a self,chain:&'a Chain)->inclusion::CircuitReadout<'a> {
        let (counted,sets)=self.reporting(chain);
        inclusion::CircuitReadout{frame:&counted.frame,inputs:&counted.inputs[0][0],posterior:&counted.posteriors[0][0],
            owners:(0..sets.sizes[0][0].size).map(|slot|sets.owner(0,0,slot).expect("readout slot is present")).collect()}
    }
}

/// One call's fact readout over all trajectories.
struct CallReadout {
    inventory:Inventory,
    /// The count law P(C = c), averaged over the trajectories (the decision's P(no fact) and |T|).
    count_law:Vec<f64>,
    slots:u64,positive_mass:f64,inclusion_sum:f64,variance:f64,omitted:f64,proposed:u64,
    /// Every raw tuple sampled so far by any trajectory (the gold-projection diagnostic).
    proposed_values:BTreeSet<TripletValue>,
    oracle:Option<serde_json::Value>,
}
impl CallReadout {
    fn record(&self,statistics:&mut StepStatistics) {
        statistics.measured_circuit_slots=self.slots;statistics.positive_mass_sum=self.positive_mass;
        statistics.inclusion_probability_sum=self.inclusion_sum;statistics.inclusion_trajectory_variance=self.variance;
        statistics.distinct_valid_facts=self.proposed;statistics.omitted_count_mass=self.omitted;
    }
    /// Each candidate fact's raw value with its trajectory-mean inclusion probability.
    fn scored(&self)->Vec<(TripletValue,f32)> {
        self.inventory.facts.iter().map(|fact|(fact.candidate().value,fact.score)).collect()
    }
}

/// Every legal candidate of a recorded call with its inclusion probability and whether it was
/// emitted (the calibration table reads the unemitted ones too), with the expected-F1 decision.
fn step_readout(step:usize,facts:&[FinalFact],selection:&selection::Selection,legal:&[bool],labels:&[String])->StepReadout {
    let facts:Vec<_>=facts.iter().zip(&selection.chosen).zip(legal).filter(|(_,legal)|**legal).map(|((fact,&emitted),_)|StepFact{query:fact.query,
        subject_span:ByteSpan::new(fact.subject.0,fact.subject.1).ok(),object_span:ByteSpan::new(fact.object.0,fact.object.1).ok(),
        predicate_id:labels[fact.relation].clone(),emitted,fact_probability:f64::from(fact.score)}).collect();
    let mentions=facts.iter().filter(|fact|fact.emitted).flat_map(|fact|[fact.subject_span,fact.object_span]).flatten()
        .collect::<BTreeSet<_>>().into_iter().collect();
    StepReadout{step,facts,mentions,chosen_size:selection.decision.size,expected_f1:selection.decision.expected_f1}
}

/// The evaluated fact of a candidate: its raw spans, or its entities when entities are provided.
type FactKey=([usize;2],usize,[usize;2]);

impl Extractor {
    /// Fact readout of one call (design §24.3): candidates are the union of the legal facts proposed
    /// so far by every trajectory (plus the diagnostic gold oracle at the final call); each is read
    /// out by its inclusion probability and its joint probability with each count under every
    /// trajectory's circuit, averaged in probability space, as is the count law. Trajectory 0's
    /// circuit supplies each fact's most likely slot and relation marginal.
    fn read_call(&self,source:&SourceText,chains:&[Chain],calls:&[Call],ontology:&PreparedExtractionOntology<'_>,
        provided:Option<&[EntityMentions]>,oracle:Option<&oracle::OracleInventory>)->Result<CallReadout,ExtractError>{
        let entity_of=provided.map(|entities|entities.iter().enumerate().flat_map(|(index,entity)|entity.mentions.iter()
            .map(move|span|((span.start_byte,span.end_byte),index))).collect::<BTreeMap<_,_>>());
        let valid=|span:(usize,usize)|ByteSpan::new(span.0,span.1).ok().is_some_and(|span|span.start()<span.end()&&source.check_span(span).is_ok());
        let mut candidates=BTreeMap::<FactKey,((usize,usize),(usize,usize),TripletCandidate)>::new();
        let insert=|candidates:&mut BTreeMap<FactKey,((usize,usize),(usize,usize),TripletCandidate)>,candidate:TripletCandidate|{
            let TripletValue::Fact{subject,relation,object}=candidate.value else {return};
            let (s,o)=((subject.start,subject.end),(object.start,object.end));
            if relation==ontology.no_relation||!ontology.allowed.contains(&relation)||!valid(s)||!valid(o) {return;}
            let key=match &entity_of {
                Some(map)=>{let (Some(&a),Some(&b))=(map.get(&s),map.get(&o)) else {return};([a,usize::MAX],relation,[b,usize::MAX])}
                None=>([s.0,s.1],relation,[o.0,o.1]),
            };
            // The representative of an entity fact is its proposed mention pair earliest in the source.
            let entry=candidates.entry(key).or_insert((s,o,candidate));
            if (s,o)<(entry.0,entry.1) {*entry=(s,o,candidate);}
        };
        let mut proposed_values=BTreeSet::new();
        for chain in chains {
            let current=chain.pool.materialize().map_err(ExtractError::Output)?.into_iter().map(|(_,candidate)|candidate);
            for candidate in current.chain(chain.dropped.iter().copied()) {proposed_values.insert(candidate.value);insert(&mut candidates,candidate);}
        }
        let proposed=candidates.len();
        if let Some(oracle)=oracle {for candidate in oracle.candidates() {insert(&mut candidates,candidate);}}
        let oracle=oracle.map(|oracle|oracle.report(proposed,candidates.len()));
        let context=&chains[0].sets.context;
        let mentions=|key:[usize;2],span:(usize,usize)|match provided {
            Some(entities)=>entities[key[0]].mentions.iter().map(|mention|(mention.start_byte,mention.end_byte)).collect::<Vec<_>>(),
            None=>vec![span],
        };
        let (keys,events):(Vec<_>,Vec<_>)=candidates.into_iter().map(|(key,(s,o,candidate))|
            ((key,candidate),inclusion::FactEvent::new(context,key.1,&mentions(key.0,s),&mentions(key.2,o))))
            .filter(|(_,event)|!event.is_empty()).unzip();
        let readouts=chains.iter().zip(calls).map(|(chain,call)|inclusion::read_facts(&call.readout(chain),&events))
            .collect::<Result<Vec<_>,_>>().map_err(ExtractError::Output)?;
        let (means,joints,variance)=inclusion::average(&readouts);
        let mut count_law=Vec::new();
        for (chain,call) in chains.iter().zip(calls) {
            let counts=call.readout(chain).posterior.counts();
            if count_law.len()<counts.len() {count_law.resize(counts.len(),0.0);}
            for (total,p) in count_law.iter_mut().zip(counts) {*total+=p/chains.len() as f64;}
        }
        let reporting=calls[0].readout(&chains[0]);
        let (counted,sets)=calls[0].reporting(&chains[0]);
        let view=counted.view(sets).map_err(ExtractError::Output)?;
        let (relation,_)=view.prepared().conditional_log_marginals(false);
        let (relation,_)=bounded_probability_readout(relation.exp().to_data().try_to_vec_as::<f32>()
            .map_err(|error|ExtractError::Output(error.to_string()))?)?;
        let distributions=relation.chunks_exact(ontology.labels.len()).map(std::sync::Arc::<[f32]>::from).collect::<Vec<_>>();
        let decisions=keys.iter().zip(&means).zip(joints).zip(&readouts[0]).map(|((((_,candidate),&mean),joint),readout)|{
            let TripletValue::Fact{subject,relation,object}=candidate.value else {unreachable!("candidates are facts")};
            let query=reporting.owners[readout.slot];
            FinalFact{query,subject:(subject.start,subject.end),object:(object.start,object.end),relation,
                probability:Some(mean as f32),score:mean as f32,count_joint:joint.into(),tokens:candidate.tokens,
                distribution:distributions[query].clone(),evidence:Vec::new(),byte_offsets:candidate.byte_offsets}
        }).collect();
        let slots=reporting.owners.len();
        let positive_mass=reporting.posterior.log_positive_roots(slots).iter()
            .map(|row|dre_relations::count_field::log_sum_exp(row.iter().copied()).exp()).sum();
        let omitted=readouts.iter().flatten().map(|readout|readout.log_omitted).fold(f64::NEG_INFINITY,f64::max).exp();
        Ok(CallReadout{inventory:terminal::inventory(source,decisions,&ontology.labels,&ontology.allowed,ontology.no_relation),count_law,
            slots:slots as u64,positive_mass,inclusion_sum:means.iter().sum(),variance,omitted,proposed:proposed as u64,proposed_values,oracle})
    }
}

/// Every selected relation mention must belong to its referenced alias group and
/// every public interval must slice the original UTF-8 bytes exactly.
pub fn verify_grounding(output:&ExtractionOutput,source:&SourceText)->Result<(),ExtractError>{
    let spans=output.entities.iter().flat_map(|entity|std::iter::once(entity.span).chain(entity.mentions.iter().flatten().copied()))
        .chain(output.relations.iter().flat_map(|relation|[relation.subject_span,relation.object_span].into_iter().chain(relation.evidence.iter().copied())));
    for span in spans {source.slice(span).map_err(|e|ExtractError::Output(format!("span {span} does not slice source: {e}")))?;}
    let groups:BTreeMap<_,_>=output.entities.iter().map(|entity|(entity.id.as_str(),entity)).collect();
    if groups.len()!=output.entities.len(){return Err(ExtractError::Output("duplicate entity-group IDs".into()));}
    for relation in &output.relations {for (id,span) in [(&relation.subject_entity_id,relation.subject_span),(&relation.object_entity_id,relation.object_span)] {
        let group=groups.get(id.as_str()).ok_or_else(||ExtractError::Output(format!("fact references missing entity group {id}")))?;
        let members=group.mentions.as_deref().unwrap_or(std::slice::from_ref(&group.span));
        if !members.contains(&span){return Err(ExtractError::Output(format!("fact mention {span} does not belong to entity group {id}")));}
    }}Ok(())
}

pub(crate) fn final_link_mentions(source:&SourceText,offsets:&[(usize,usize)],spans:&[(usize,usize)])
    ->Result<Vec<LinkMention>,ExtractError>{
    spans.iter().map(|&span|LinkMention::from_raw_span(0,0,0,source.as_str(),offsets.iter().copied(),span)
        .ok_or_else(||ExtractError::Output("endpoint has no overlapping source token or valid raw span".into()))).collect()
}

pub(crate) fn extraction_duplicate_rows(source:&SourceText,offsets:&[(usize,usize)],
    facts:impl Iterator<Item=(usize,[(usize,usize);2])>)->Result<Vec<DuplicateRow>,ExtractError>{
    facts.map(|(query,spans)|{
        DuplicateRow::from_raw_spans(0,0,0,query,source.as_str(),offsets.iter().copied(),spans)
            .ok_or_else(||ExtractError::Output("duplicate endpoint has no overlapping source token or valid raw span".into()))
    }).collect()
}

impl Extractor {
    /// Complete only this selected graph's missing edges. The prepared GPU unary
    /// vectors and Unicode metadata are shared by every assignment trial.
    fn prepare_link_cache(linker:&dre_relations::same_entity::SameEntityLinker,spans:&[(usize,usize)],indices:&BTreeMap<(usize,usize),usize>,
        prepared:Option<&PreparedLinkMentions>,cache:&mut EntityLinkCache)->Result<(),ExtractError>{
        let Some(prepared)=prepared else{return Ok(());};
        let mut missing=BTreeSet::new();
        for &span in spans.iter().filter(|span|!cache.active.contains(*span)) {
            for &other in spans {
                if span==other{continue;}
                let pair=if span<other{(span,other)}else{(other,span)};
                if !cache.probabilities.contains_key(&pair){missing.insert(pair);}
            }
        }
        if !missing.is_empty(){
            let pairs=missing.iter().map(|&(a,b)|(indices[&a],indices[&b])).collect::<Vec<_>>();
            let probabilities=burn::tensor::activation::sigmoid(linker.score_prepared(prepared,&pairs))
                .to_data().try_to_vec_as::<f32>().map_err(|e|ExtractError::Output(e.to_string()))?;
            checked_probabilities(&probabilities)?;
            for (pair,p) in missing.into_iter().zip(probabilities){
                cache.probabilities.insert(pair,p);
                if p>=0.5{cache.positive.entry(pair.0).or_default().push(pair.1);cache.positive.entry(pair.1).or_default().push(pair.0);}
            }
        }
        cache.active=spans.iter().copied().collect();
        Ok(())
    }
    /// Group only the selected induced graph, not global transitive components.
    /// Pair probabilities are cached; connectivity is recomputed for this subset.
    fn link_final(spans:&[(usize,usize)],supplied:Option<&[EntityMentions]>,cache:&EntityLinkCache,
        capture:bool)->Result<(Vec<usize>,Vec<(usize,usize,f32)>),ExtractError>{
        if let Some(entities)=supplied {
            let provided:BTreeMap<_,_>=entities.iter().enumerate().flat_map(|(index,entity)|
                entity.mentions.iter().map(move |span|((span.start_byte,span.end_byte),index))).collect();
            let groups=spans.iter().map(|span|provided.get(span).copied()
                .ok_or_else(||ExtractError::Output("hard supplied evidence emitted an unsupplied endpoint".into()))).collect::<Result<_,_>>()?;
            return Ok((groups,Vec::new()));
        }
        let indices=spans.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
        let mut pairs=Vec::new();let mut links=Vec::new();
        for (a,span) in spans.iter().enumerate(){
            for other in cache.positive.get(span).into_iter().flatten(){
                if let Some(&b)=indices.get(other){if a<b{pairs.push((a,b));}}
            }
        }
        if capture{for a in 0..spans.len(){for b in a+1..spans.len(){links.push((a,b,cache.probabilities[&(spans[a],spans[b])]));}}}
        let components=dre_relations::connected_components(spans.len(),pairs);
        let mut ids=BTreeMap::new();
        let groups=components.into_iter().map(|component|{let next=ids.len();*ids.entry(component).or_insert(next)}).collect();
        Ok((groups,links))
    }
    /// Prepare only duplicate pairs queried by the current induced graph, never
    /// full-inventory component buckets. Each tuple's unary projection is cached.
    fn prepare_duplicate_cache(&self,source:&Tensor<3>,frame:&TripletStep,inventory:&Inventory,
        selected:&[usize],endpoints:&[[usize;2]],groups:&[usize],text:&SourceText,offsets:&[(usize,usize)],
        cache:&mut DuplicateCache)->Result<(),ExtractError>{
        let mut buckets=BTreeMap::<_,Vec<usize>>::new();
        for (local,&global) in selected.iter().enumerate(){
            let ends=endpoints[local];let fact=&inventory.facts[global];
            buckets.entry((fact.relation,groups[ends[0]],groups[ends[1]])).or_default().push(global);
        }
        let mut pairs=Vec::new();
        for bucket in buckets.into_values(){for (position,&a) in bucket.iter().enumerate(){for &b in &bucket[position+1..]{
            let pair=if a<b{(a,b)}else{(b,a)};
            if cache.probabilities.contains_key(&pair){continue;}
            let x=&inventory.facts[a];let y=&inventory.facts[b];
            if (x.subject,x.object)==(y.subject,y.object){cache.probabilities.insert(pair,1.0);}
            else{pairs.push(pair);}
        }}}
        if pairs.is_empty(){return Ok(());}
        let touched=pairs.iter().flat_map(|&(a,b)|[a,b]).collect::<BTreeSet<_>>();
        let unseen=touched.iter().copied().filter(|i|!cache.rows.contains_key(i)).collect::<Vec<_>>();
        if !unseen.is_empty(){
            let rows=extraction_duplicate_rows(text,offsets,unseen.iter().map(|&index|{
                let fact=&inventory.facts[index];(fact.query,[fact.subject,fact.object])
            }))?;
            let relation=Tensor::<2>::from_data(TensorData::new(unseen.iter().flat_map(|&i|inventory.facts[i].distribution.iter().copied()).collect::<Vec<_>>(),
                [unseen.len(),frame.relations.dims()[0]]),&self.device);
            let base=terminal_duplicate_base(source.clone(),frame.hidden.clone(),&rows,relation,frame.relations.clone()).detach();
            let bank=cache.banks.len();
            cache.banks.push(self.model.duplicate_fact_detector.prepare(base));
            for (row,&global) in unseen.iter().enumerate(){cache.rows.insert(global,(bank,row));}
        }
        let mut bank_rows=BTreeMap::<usize,Vec<(usize,usize)>>::new();
        for global in touched{let (bank,row)=cache.rows[&global];bank_rows.entry(bank).or_default().push((global,row));}
        let mut encoded=Vec::with_capacity(bank_rows.len());let mut local=BTreeMap::new();let mut locations=Vec::new();
        for (bank,rows) in bank_rows {
            let index=Tensor::<1,Int>::from_data(TensorData::new(rows.iter().map(|&(_,row)|row as i32).collect::<Vec<_>>(),[rows.len()]),&self.device);
            encoded.push(cache.banks[bank].clone().select(0,index));
            for (global,_) in rows {
                local.insert(global,locations.len());let fact=&inventory.facts[global];
                locations.push(FactLocation{document:0,subject:fact.subject,object:fact.object,
                    relation:fact.relation,document_bytes:text.as_str().len(),source_index:fact.query});
            }
        }
        let encoded=if encoded.len()==1{encoded.pop().unwrap()}else{Tensor::cat(encoded,0)};
        let local_pairs=pairs.iter().map(|&(a,b)|(local[&a],local[&b])).collect::<Vec<_>>();
        let index=|role:usize|Tensor::<1,Int>::from_data(TensorData::new(local_pairs.iter()
            .map(|pair|if role==0{pair.0 as i32}else{pair.1 as i32}).collect::<Vec<_>>(),[pairs.len()]),&self.device);
        let probabilities=burn::tensor::activation::sigmoid(self.model.duplicate_fact_detector.forward_prepared(encoded,index(0),index(1),
            duplicate_geometry(&locations,&local_pairs,&self.device))).to_data().try_to_vec_as::<f32>()
            .map_err(|e|ExtractError::Output(e.to_string()))?;
        checked_probabilities(&probabilities)?;
        for (pair,p) in pairs.into_iter().zip(probabilities){cache.probabilities.insert(pair,p);}
        Ok(())
    }
    /// Consume prepared values in exactly the original bucket and pair order.
    fn duplicate_final(&self,facts:&[&FinalFact],endpoints:&[[usize;2]],groups:&[usize],
        indices:&[usize],cache:&BTreeMap<(usize,usize),f32>)->Result<Vec<(usize,usize,f32)>,ExtractError>{
        let mut links=Vec::new();let mut buckets=BTreeMap::<_,Vec<usize>>::new();
        for (i,fact) in facts.iter().enumerate(){buckets.entry((fact.relation,groups[endpoints[i][0]],groups[endpoints[i][1]])).or_default().push(i);}
        for bucket in buckets.into_values(){for (position,&a) in bucket.iter().enumerate(){for &b in &bucket[position+1..]{
            let x=facts[a];let y=facts[b];
            if (x.subject,x.object)==(y.subject,y.object){return Ok(vec![(a,b,1.0)]);}
            let key=if indices[a]<indices[b]{(indices[a],indices[b])}else{(indices[b],indices[a])};
            let p=*cache.get(&key).ok_or_else(||ExtractError::Output("missing prepared learned duplicate check".into()))?;
            if p>=0.5{return Ok(vec![(a,b,p)]);}links.push((a,b,p));
        }}}
        Ok(links)
    }
    /// Ontology/document constraints, learned linking and the duplicate rule over the candidate
    /// facts, which are ranked by inclusion probability and cut at the size of largest expected F1
    /// under `count_law` and their joint probabilities by count (design §24.3; `selection::select`).
    fn project_final(&self,source:&SourceText,offsets:&[(usize,usize)],features:&Tensor<3>,frame:&TripletStep,
        inventory:&Inventory,count_law:&[f64],provided:Option<&[EntityMentions]>,
        supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,
        solver:&dre_relations::factor_constraints::ConstraintSolver,
        link_cache:&mut EntityLinkCache,duplicate_cache:&mut DuplicateCache)->Result<(selection::Selection,Vec<bool>),ExtractError>{
        use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance,SolverLimits};
        let unknown=|id:String|EntityFacts{id,canonical_id:None,types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false};
        let supplied_spans:BTreeMap<_,_>=provided.into_iter().flatten().enumerate().flat_map(|(i,entity)|
            entity.mentions.iter().map(move |span|((span.start_byte,span.end_byte),i))).collect();
        let entities:Vec<_>=if let Some(provided)=provided{provided.iter().enumerate().map(|(i,entity)|
            supplied_facts.map_or_else(||unknown(entity.id.clone()),|facts|facts[i].clone())).collect()}
            else{inventory.mentions.iter().enumerate().map(|(i,_)|unknown(format!("mention_{i}"))).collect()};
        let slots=inventory.endpoints.iter().map(|ends|ConstraintSlot{
            subject:if provided.is_some(){supplied_spans.get(&inventory.mentions[ends[0]]).copied().unwrap_or(entities.len())}else{ends[0]},
            object:if provided.is_some(){supplied_spans.get(&inventory.mentions[ends[1]]).copied().unwrap_or(entities.len())}else{ends[1]},
        }).collect::<Vec<_>>();
        let mut legal=vec![false;inventory.facts.len()];
        let valid_slots=slots.iter().enumerate().filter(|(_,slot)|slot.subject<entities.len()&&slot.object<entities.len()).map(|(i,slot)|(i,*slot)).collect::<Vec<_>>();
        let allowed=solver.allowed_positive_labels(&valid_slots.iter().map(|(_,slot)|*slot).collect::<Vec<_>>(),&entities).map_err(ExtractError::Output)?;
        for ((index,_),allowed) in valid_slots.iter().zip(allowed){legal[*index]=allowed[inventory.facts[*index].relation];}
        let mut identities=BTreeMap::new();
        let entity_keys=entities.iter().map(|entity|{let key=entity.canonical_id.as_deref().unwrap_or(&entity.id);
            let next=identities.len();*identities.entry(key).or_insert(next)}).collect::<Vec<_>>();
        // Unobserved aliases can connect any proposed endpoints. Preserve the
        // conservative search components and subset-specific CPU constraints.
        let keys=slots.iter().map(|slot|if provided.is_some()&&slot.subject<entities.len()&&slot.object<entities.len(){
            vec![entity_keys[slot.subject],entity_keys[slot.object]]}else{vec![0]}).collect::<Vec<_>>();
        let limits=SolverLimits{max_component_slots:self.config.guidance.max_component_slots,
            max_assignments:self.config.guidance.max_assignments,max_total_assignments:self.config.guidance.max_total_assignments.unwrap_or(usize::MAX)};
        let link_indices=inventory.mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
        let prepared=if provided.is_none()&&inventory.mentions.len()>1 {
            let mentions=final_link_mentions(source,offsets,&inventory.mentions)?;
            Some(self.model.same_entity_linker.prepare_mentions(features.clone(),&mentions,None))
        }else{None};
        let active_entities=(0..2*inventory.facts.len()).map(|i|unknown(format!("mention_{i}"))).collect::<Vec<_>>();
        let provided_identity=(0..entities.len()).collect::<Vec<_>>();
        let selection=selection::select(inventory,count_law,&legal,&keys,limits,|selected|{
            let mut exact=BTreeSet::new();
            for &i in selected{let fact=&inventory.facts[i];
                if !exact.insert((fact.subject,fact.relation,fact.object)){return Ok(false);}
            }
            let mentions=selected.iter().flat_map(|&i|inventory.endpoints[i]).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
            let mention_indices=mentions.iter().enumerate().map(|(local,&global)|(global,local)).collect::<BTreeMap<_,_>>();
            let spans=mentions.iter().map(|&i|inventory.mentions[i]).collect::<Vec<_>>();
            let endpoints=selected.iter().map(|&i|inventory.endpoints[i].map(|global|mention_indices[&global])).collect::<Vec<_>>();
            Self::prepare_link_cache(&self.model.same_entity_linker,&spans,&link_indices,prepared.as_ref(),link_cache)?;
            let (groups,_)=Self::link_final(&spans,provided,link_cache,false)?;
            let identity=if provided.is_some(){provided_identity.as_slice()}else{groups.as_slice()};
            let active_slots=endpoints.iter().map(|ends|ConstraintSlot{
                subject:if provided.is_some(){groups[ends[0]]}else{ends[0]},
                object:if provided.is_some(){groups[ends[1]]}else{ends[1]}}).collect::<Vec<_>>();
            let labels=selected.iter().map(|&i|inventory.facts[i].relation).collect::<Vec<_>>();
            let facts=selected.iter().map(|&i|&inventory.facts[i]).collect::<Vec<_>>();
            let entity_facts=if provided.is_some(){entities.as_slice()}else{&active_entities[..spans.len()]};
            if !solver.validate_assignments(&active_slots,entity_facts,identity,&labels).map_err(ExtractError::Output)?{return Ok(false);}
            self.prepare_duplicate_cache(features,frame,inventory,selected,&endpoints,&groups,source,offsets,duplicate_cache)?;
            let duplicates=self.duplicate_final(&facts,&endpoints,&groups,selected,&duplicate_cache.probabilities)?;
            Ok(!duplicates.iter().any(|&(_,_,p)|p>=0.5))
        })?;
        Ok((selection,legal))
    }
}
fn checked_probabilities(values:&[f32])->Result<(),ExtractError>{
    if values.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p)) {
        return Err(ExtractError::Output("nonfinite or out-of-domain learned terminal probability".into()));
    }Ok(())
}

/// Preserve the circuit readout exactly except for counted roundoff excursions
/// outside probability bounds. This is not a distribution renormalizer.
fn bounded_probability_readout(mut values:Vec<f32>)->Result<(Vec<f32>,u64),ExtractError>{
    let mut clamps=0;
    for value in &mut values {
        let (bounded,clamped)=probability_with_roundoff(f64::from(*value))
            .map_err(|error|ExtractError::Output(format!("circuit marginal probability: {error}")))?;
        *value=bounded as f32;clamps+=u64::from(clamped);
    }
    Ok((values,clamps))
}
