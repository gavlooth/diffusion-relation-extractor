//! Source-anchored extraction with slots born during diffusion (H070).
//!
//! Each call freezes its normalized count law and content uncertainty before opening slots.
//! The second pass draws one normalized joint over just the materialized slots. EMPTY closes
//! only its own slot, and every unsupplied field remains revisable until the document ends.
//! First and terminal legal readouts include pooling, constraint projection and entity linking.
//! The source encoding is immutable; gold diagnostics never participate in decoding.
use std::{cmp::Ordering,collections::{BTreeMap,BTreeSet,BinaryHeap},fmt,path::Path,rc::Rc,sync::Arc,time::Instant};
use burn::prelude::*;
use rand::{Rng,SeedableRng,rngs::StdRng};
use dre_core::{BatchLayout,DocumentLayout,gpu_device};
use dre_relations::{SourcePointerContext,SlotPlan};
use dre_relations::chain_circuit::{CHAIN_FIELDS,ChainEvidence,ChainUniforms,DocumentSample,FieldEvidence,FieldRef,RELATION};
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::PointerEndpoint;
use dre_relations::triplet_head::{CountPriorInput,TripletStep};
use dre_relations::slot_born::{CountPrior,MissingCountLaw,SlotBirthPlan,opening_decision,slot_birth_plan};
use dre_relations::same_entity::LinkMention;
use dre_text::{ByteSpan,ExtractionOutput,Ontology,SentencePieceTokenizer,SourceText};
use dre_text::source::sha256;
use serde::{Deserialize,Serialize};
use crate::{config::RelationExtractorConfig,model::RelationExtractor,text::TokenizedSource};
use crate::reverse::{CallReport,FieldValue,TrajectoryState};
use crate::train::checkpoint_bundle::{BundleError,BundleManifest,load_bundle};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldCall,GoldLikelihoodRun};
mod steps;
mod terminal;
mod selection;
mod decision;
pub(crate) mod coupled;
pub use steps::{OpeningTrace,RefinementDiagnostics,SoftMaskFamily,SoftMaskStatistics,StepReadout,StepFact,StepStatistics};
use terminal::{FinalFact,Inventory};
#[cfg(test)] mod tests;
#[cfg(test)] mod live_tests;

#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum ExtractionMode {ProvidedEntities,ProposedEntities}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct EntityMentions {pub id:String,pub mentions:Vec<SpanInput>}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
pub struct SpanInput {pub start_byte:usize,pub end_byte:usize}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct EntityMentionsFile {pub entities:Vec<EntityMentions>}
/// Operational safety limits, supplied anew for each document; neither is a model quantity.
#[derive(Debug,Clone,Copy)]
pub struct ExtractionLimits {pub max_slots:usize,pub max_calls:usize,pub deadline:Option<Instant>}
#[derive(Debug,Clone,Copy)]
pub struct ExtractionRequest<'a> {pub source:&'a str,pub language:&'a str,pub limits:ExtractionLimits}
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
/// Why a document or trajectory ended: the stop (a call added nothing, or no eligible field was
/// left hidden, and the last call followed), capacity, the call cap or a deadline.
pub enum ExtractionExit {NaturalStop,CallCap,Capacity,Deadline}
impl ExtractionLimits {
    fn before_readout(self)->Result<(),ExtractError>{
        let reason=if self.deadline.is_some_and(|deadline|Instant::now()>=deadline){Some(ExtractionExit::Deadline)}
            else if self.max_calls==0 {Some(ExtractionExit::CallCap)}
            else if self.max_slots==0 {Some(ExtractionExit::Capacity)}else{None};
        reason.map_or(Ok(()),|reason|Err(ExtractError::NoReadout{reason,
            refinement:Box::new(RefinementDiagnostics{documents:1,steps:Vec::new()}),elapsed_ms:0.0}))
    }
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize)]
pub struct StepCheck {pub step:usize,pub source_unchanged:bool,pub input_ids_unchanged:bool}
/// One grounded pooled fact; `fact_probability` is its frequency over the trajectories' final
/// documents, a probability under the model's sampler, not calibrated fact correctness.
#[derive(Debug,Clone,PartialEq,Serialize)]
pub struct SlotReport {
    pub subject_entity_id:String,pub object_entity_id:String,pub subject_span:ByteSpan,pub object_span:ByteSpan,
    pub predicate_id:String,pub emitted:bool,pub fact_probability:f32,
    /// The chain slot that held the fact first (trajectory order).
    pub query:usize,
}
#[derive(Debug,Clone)]
pub struct Extraction {
    pub output:ExtractionOutput,pub step_checks:Vec<StepCheck>,pub slots:Vec<SlotReport>,
    pub input_ids:Vec<u32>,pub mode:ExtractionMode,pub output_diagnostics:OutputDiagnostics,
    pub diagnostics:Option<ExtractionDiagnostics>,pub refinement:RefinementDiagnostics,pub step_readouts:Vec<StepReadout>,
    /// The readout at the first call from which trajectory zero opened no more slots: the
    /// growth-free partner of the terminal readout. None when its last call still opened slots.
    pub settled_readout:Option<StepReadout>,
    pub termination:ExtractionExit,pub elapsed_ms:f64,
}
impl Extraction {
    fn charge_preparation(&mut self,milliseconds:f64){
        self.elapsed_ms+=milliseconds;
        for readout in self.step_readouts.iter_mut().chain(self.settled_readout.as_mut()) {readout.completed_ms+=milliseconds;}
    }
}
/// `queries`: chain slots per trajectory; `boundary_no_answer`: final positive slots that are no
/// valid fact (a NONE endpoint or no exact source interval); `hard_repaired`: facts of the
/// expected-F1 output left out by a document rule.
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub struct OutputDiagnostics {
    pub queries:u64,pub boundary_no_answer:u64,pub hard_repaired:u64,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExtractionDiagnostics {
    pub same_entity_links:Vec<(usize,usize,f32)>,pub mention_groups:Vec<usize>,
    pub hard_repaired_queries:Vec<usize>,pub retained_candidates:RetainedCandidateDiagnostics,
}
/// Every valid pooled fact: `decided[i]` whether the expected-F1 output holds it, `chosen[i]`
/// whether it was emitted; `legal` is unary ontology legality.
#[derive(Debug,Clone,Serialize)]
pub struct RetainedCandidateDiagnostics {
    pub facts:Vec<RetainedFactDiagnostic>,
    pub decided:Vec<bool>,
    /// Expected F1 of the expected-F1 output under the pooled documents.
    pub expected_f1:f64,
    pub chosen:Vec<bool>,
}
#[derive(Debug,Clone,Serialize)]
pub struct RetainedFactDiagnostic {
    pub query:usize,
    pub subject:[usize;2],
    pub relation:usize,
    pub object:[usize;2],
    /// Trajectory frequency.
    pub score:f32,
    pub legal:bool,
}
#[derive(Debug,Clone,Serialize)]
pub struct ExtractionReport<'a> {
    pub source_sha256:String,pub token_count:usize,pub refinement_steps:usize,pub step_checks:&'a [StepCheck],
    pub slots:&'a [SlotReport],pub mode:ExtractionMode,
    pub calibration_status:&'a str,pub output_diagnostics:OutputDiagnostics,pub refinement:serde_json::Value,
    #[serde(skip_serializing_if="Option::is_none")]pub learned_heads:Option<&'a ExtractionDiagnostics>,
    pub call_readouts:&'a [StepReadout],
    pub termination:ExtractionExit,pub elapsed_ms:f64,
}
#[derive(Debug)]
pub enum ExtractError {
    Bundle(BundleError),InvalidUtf8{valid_up_to:usize},Tokenizer(String),Entity(String),EmptySource,
    TooLong{tokens:usize,max_tokens:usize},SourceChanged{step:usize,check:StepCheck},Output(String),
    NoReadout{reason:ExtractionExit,refinement:Box<RefinementDiagnostics>,elapsed_ms:f64},
}
impl fmt::Display for ExtractError {
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result {match self {
        Self::Bundle(e)=>write!(f,"{e}"),Self::InvalidUtf8{valid_up_to}=>write!(f,"invalid UTF-8 after byte {valid_up_to}"),
        Self::Tokenizer(e)=>write!(f,"tokenizer: {e}"),Self::Entity(e)=>write!(f,"entity mentions: {e}"),
        Self::EmptySource=>write!(f,"the source has no token to annotate"),
        Self::TooLong{tokens,max_tokens}=>write!(f,"source has {tokens} tokens; encoder maximum is {max_tokens}"),
        Self::SourceChanged{step,check}=>write!(f,"step {step} changed immutable source: {check:?}"),Self::Output(e)=>write!(f,"output: {e}"),
        Self::NoReadout{reason,..}=>write!(f,"no legal readout completed before {reason:?}"),
    }}
}
impl std::error::Error for ExtractError {}
impl ExtractError {
    fn charge_preparation(mut self,milliseconds:f64)->Self {
        if let Self::NoReadout{elapsed_ms,..}=&mut self {*elapsed_ms+=milliseconds;}
        self
    }
}
#[derive(Debug)]
pub struct Extractor {
    pub config:RelationExtractorConfig,pub model:RelationExtractor,pub tokenizer:Arc<SentencePieceTokenizer>,pub ontology:Ontology,
    pub manifest:Option<BundleManifest>,pub entity_facts:Option<Vec<dre_relations::factor_constraints::EntityFacts>>,
    pub capture_diagnostics:bool,pub output_schema:Option<String>,pub(crate) device:Device,
}
#[derive(Default)]
struct EntityLinkCache {
    probabilities:BTreeMap<((usize,usize),(usize,usize)),f32>,
    /// The previous completely prepared induced graph. A trial differing by one
    /// candidate discovers only pairs incident to its newly activated mentions.
    active:BTreeSet<(usize,usize)>,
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

/// Supplied entity mentions in the chain's token pairs (plan §A1.6) and their exact boundaries.
struct SuppliedMentions {mentions:Vec<[PointerEndpoint;2]>}
impl SuppliedMentions {
    /// `row`: a physical row holding the mentions' document.
    fn new(context:&SourcePointerContext,row:usize,entities:&[EntityMentions])->Result<Self,ExtractError> {
        let mut mentions=BTreeSet::new();
        for entity in entities {for span in &entity.mentions {
            let representations=context.span_endpoints(row,0,span.start_byte,span.end_byte);
            if representations.is_empty(){return Err(ExtractError::Entity(format!("supplied mention {}..{} has no exact token/byte representation",span.start_byte,span.end_byte)));}
            mentions.extend(representations);
        }}
        let mentions=mentions.into_iter().collect::<Vec<_>>();
        Ok(Self{mentions})
    }
}

/// A joint draw's canonical values per slot (inactive endpoints of EMPTY slots).
fn record_values(draw:&DocumentSample,owners:&[usize],reference:&FieldReference,no_relation:usize)->Result<Vec<[usize;CHAIN_FIELDS]>,String>{
    draw.facts.iter().enumerate().map(|(s,fact)|{
        let owner=owners[s];
        let mut values=[reference.inactive_index(owner);CHAIN_FIELDS];values[RELATION]=fact[RELATION];
        if fact[RELATION]!=no_relation {
            for (f,&point) in draw.endpoints[s].iter().enumerate(){
                values[f+1]=reference.canonical_index(owner,point).ok_or("draw outside source boundary support")?;
            }
        }
        Ok(values)
    }).collect()
}

fn drawn_value(values:&[[usize;CHAIN_FIELDS]],no_relation:usize,field:FieldRef)->FieldValue {
    let slot=values[field.slot];
    if slot[RELATION]==no_relation {FieldValue::Empty} else {FieldValue::Value(slot[field.field])}
}

/// A completed document of canonical values as raw facts: (subject span, relation, object span,
/// first slot); slots whose endpoints are not source boundaries are counted, not returned.
fn raw_facts(document:&[[usize;CHAIN_FIELDS]],boundaries:&[usize],no_relation:usize)
    ->(Vec<((usize,usize),usize,(usize,usize),usize)>,u64) {
    let mut facts=Vec::new();let mut invalid=0;
    for (position,fact) in document.iter().enumerate() {
        if fact[RELATION]==no_relation {continue;}
        let span=|start:usize,end:usize|Some((*boundaries.get(start)?,*boundaries.get(end)?));
        match (span(fact[1],fact[2]),span(fact[3],fact[4])) {
            (Some(subject),Some(object)) if fact[RELATION]!=no_relation=>facts.push((subject,fact[RELATION],object,position)),
            _=>invalid+=1,
        }
    }
    (facts,invalid)
}

/// One immutable source encoding, independent of the number of materialized slots.
struct DocumentFrame {tokenized:TokenizedSource,offsets:Vec<(usize,usize)>,h_early:Tensor<3>,h_final:Tensor<3>,relays_final:Tensor<4>}
/// The batch's source rows (one document per row, padded to the longest), shared by every call.
struct BatchSource {layout:DocumentLayout,context:SourcePointerContext,cache:dre_relations::triplet_head::TripletSourceCache}
impl BatchSource {
    fn select_rows(&self,rows:&[usize])->Result<Self,String> {
        if rows.iter().copied().eq(0..self.layout.batch()) {
            return Ok(Self{layout:self.layout.clone(),context:self.context.clone(),cache:self.cache.clone()});
        }
        let layout=DocumentLayout::packed(rows.iter().map(|&row|self.layout.documents_per_row()[row].clone()).collect(),
            self.layout.tokens());
        let plan=SlotPlan::queries(&layout,&vec![vec![1];rows.len()]).map_err(|error|error.to_string())?;
        let context=self.context.select_source_rows(rows,&plan)?;
        Ok(Self{layout,context,cache:self.cache.select_rows(rows)})
    }
}
/// A call's legal materialized slots in creation order. A zero-slot document is real, not padding.
struct SlotFrame {plan:SlotPlan,context:SourcePointerContext,domains:RelationDomains,slots:dre_relations::SlotTensors,reference:FieldReference}

struct ExtractionTrajectory {
    host:TrajectoryState,row:Option<usize>,level:f64,key:u64,rng:StdRng,
    draw:Option<Vec<[usize;CHAIN_FIELDS]>>,draw_scores:Option<Vec<f32>>,exit:Option<ExtractionExit>,
    /// The previous ordinary call opened no slot, kept no field and accepted no revision: the next call is the last.
    last_next:bool,
    /// A pre-opening state had no slot left while the prior still held mass beyond the ceiling.
    capacity_reached:bool,
}

/// One document of a batched extraction.
pub(crate) struct DocumentRequest<'a> {
    pub id:&'a str,pub raw:&'a [u8],pub provided:Option<&'a [EntityMentions]>,pub mode:ExtractionMode,
    pub facts:Option<&'a [dre_relations::factor_constraints::EntityFacts]>,pub request:ExtractionRequest<'a>,
    pub gold:Option<&'a ProductionExample>,
}
/// One ingested example of a batched extraction (`Extractor::extract_examples`).
pub(crate) struct ExampleRequest<'a> {
    pub example:&'a ProductionExample,pub provided:Option<&'a [EntityMentions]>,pub mode:ExtractionMode,
    pub facts:Option<&'a [dre_relations::factor_constraints::EntityFacts]>,pub limits:ExtractionLimits,
}
/// A gold-measured call: its number, the batch's content step and state, and the document's row.
type GoldFrame=(TripletStep,MaskedState);
type GoldStep=(usize,Rc<GoldFrame>,usize);

/// One document's progress through a batched extraction.
struct DocumentRun<'a> {
    request:&'a DocumentRequest<'a>,ontology:&'a PreparedExtractionOntology<'a>,started:Instant,
    source:SourceText,snapshot:[u8;32],frame:DocumentFrame,frozen_ids:Vec<u32>,
    supplied:Option<Vec<[PointerEndpoint;2]>>,runs:Vec<ExtractionTrajectory>,refinement:RefinementDiagnostics,
    step_checks:Vec<StepCheck>,link_cache:EntityLinkCache,completed:Option<LegalReadout>,first:Option<StepReadout>,
    first_gold:Option<GoldStep>,terminal_gold:Option<GoldStep>,
    /// Growth-free anchor beside first/terminal, with its gold call.
    settled:Option<(StepReadout,Option<GoldStep>)>,
    termination:ExtractionExit,done:bool,error:Option<ExtractError>,
    /// This call's statistics, whether trajectory zero opened nothing, and its gold call.
    statistics:Option<StepStatistics>,zero_growth:Option<bool>,current_gold:Option<GoldStep>,
}

impl Extractor {
    fn tokenize_source(&self,source:&SourceText)->Result<TokenizedSource,ExtractError> {
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|e|ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();
        if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        Ok(tokenized)
    }
    /// Encode one or more already-validated tokenized sources in a single batched encoder forward
    /// (document isolation is enforced by `DocumentLayout::one_document_per_row`).
    fn encode_tokenized_frames(&self,tokenized_list:Vec<TokenizedSource>)->Vec<DocumentFrame> {
        if tokenized_list.is_empty() { return Vec::new(); }
        #[cfg(test)]
        if tests::STAND_IN_ENCODER.with(std::cell::Cell::get) {
            return tokenized_list.into_iter().map(|tokenized|{
                let encoded=tests::stand_in_encoding(&self.config,tokenized.ids(),&self.device);
                let offsets=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
                DocumentFrame{tokenized,offsets,h_early:encoded.h_early,h_final:encoded.h_final,relays_final:encoded.relays_final}
            }).collect();
        }
        let batch=tokenized_list.len();
        let lengths:Vec<usize>=tokenized_list.iter().map(TokenizedSource::len).collect();
        let max_t=lengths.iter().copied().max().unwrap_or(0);
        let mut flat_ids=vec![0i32;batch*max_t];
        for (row,tokenized) in tokenized_list.iter().enumerate() {
            for (col,&id) in tokenized.ids().iter().enumerate() {
                flat_ids[row*max_t+col]=id as i32;
            }
        }
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(flat_ids,[batch,max_t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&lengths,max_t),&self.device);
        let encoded=self.model.encode(&input_ids,&layout);
        let [_,_,h]=encoded.h_final.dims();
        let [_,d_row,r,rh]=encoded.relays_final.dims();
        tokenized_list.into_iter().enumerate().map(|(row,tokenized)|{
            let t=tokenized.len();
            let offsets=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
            let h_early=if batch==1 && t==max_t { encoded.h_early.clone() } else { encoded.h_early.clone().slice([row..row+1,0..t,0..h]) };
            let h_final=if batch==1 && t==max_t { encoded.h_final.clone() } else { encoded.h_final.clone().slice([row..row+1,0..t,0..h]) };
            let relays_final=if batch==1 { encoded.relays_final.clone() } else { encoded.relays_final.clone().slice([row..row+1,0..d_row,0..r,0..rh]) };
            DocumentFrame{tokenized,offsets,h_early,h_final,relays_final}
        }).collect()
    }
    /// One row per entry of `rows` (a document's encoding and text), each padded with zeros to the
    /// longest; padded positions are outside every document.
    fn batch_source(&self,rows:&[(&DocumentFrame,&str)])->Result<BatchSource,String> {
        let tokens=rows.iter().map(|(frame,_)|frame.tokenized.len()).max().ok_or("a batch holds a document")?;
        let pad=|bank:&Tensor<3>|{
            let [_,t,h]=bank.dims();
            if t==tokens {bank.clone()} else {Tensor::cat(vec![bank.clone(),Tensor::zeros([1,tokens-t,h],&self.device)],1)}
        };
        let h_early=Tensor::cat(rows.iter().map(|(frame,_)|pad(&frame.h_early)).collect(),0);
        let h_final=Tensor::cat(rows.iter().map(|(frame,_)|pad(&frame.h_final)).collect(),0);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&rows.iter().map(|(frame,_)|frame.tokenized.len()).collect::<Vec<_>>(),tokens),&self.device);
        let prior=self.model.prepare_source_prior(h_final.clone(),&layout);
        let source_plan=SlotPlan::queries(&layout.host,&vec![vec![1];rows.len()]).map_err(|error|error.to_string())?;
        let documents=rows.iter().enumerate().map(|(row,(frame,text))|dre_relations::pointer::SourcePointerDocument{row,document:0,first_token:0,
            text,token_offsets:&frame.offsets}).collect::<Vec<_>>();
        let context=SourcePointerContext::new(&source_plan,h_final.clone(),&documents,self.model.denoiser.pointer_head.none.val())?;
        let relays=Tensor::cat(rows.iter().map(|(frame,_)|frame.relays_final.clone()).collect(),0);
        let mut cache=self.model.denoiser.prepare(h_early,h_final,Some(relays),&layout);
        cache.token_priors=Some(self.model.source_token_priors(&prior,&layout));
        cache.span_band=Some(self.model.source_span_band(&prior,&layout));
        Ok(BatchSource{layout:layout.host,context,cache})
    }
    /// Only creation-rank IDs that exist at this call (row r: its first `slots[r]`); no fixed
    /// canvas or suffix. `allowed[r]`: row r's legal relations.
    fn slot_frame(&self,source:&BatchSource,allowed:&[Vec<usize>],labels:usize,no_relation:usize,slots:&[usize])->Result<SlotFrame,String> {
        let plan=SlotPlan::logical(&source.layout,&slots.iter().map(|&count|vec![(0..count).collect()]).collect::<Vec<_>>())
            .map_err(|error|format!("{error:?}"))?;
        let context=source.context.with_plan(&plan)?;
        let documents=allowed.iter().enumerate().map(|(row,allowed)|(row,0,allowed.clone())).collect::<Vec<_>>();
        let domains=RelationDomains::new(&plan,&documents,labels,no_relation,&self.device)?;
        let reference=FieldReference::new(&plan,&context)?;
        Ok(SlotFrame{slots:plan.tensors(&self.device),plan,context,domains,reference})
    }
}

/// The log masses of every row's normalized missing-count law, in one read.
fn count_logs(laws:&[dre_relations::triplet_head::MissingCountDistribution])->Result<Vec<Vec<f64>>,String>{
    Ok(read_count_logs(laws,std::iter::empty())?.0)
}

fn read_count_logs(laws:&[dre_relations::triplet_head::MissingCountDistribution],extra:impl Iterator<Item=Tensor<1>>)
    ->Result<(Vec<Vec<f64>>,Vec<f64>),String>{
    let lengths=laws.iter().map(|law|law.log_probabilities.dims()[0]).collect::<Vec<_>>();
    let tensors=laws.iter().map(|law|law.log_probabilities.clone().inner()).chain(extra).collect::<Vec<_>>();
    if tensors.is_empty() {return Ok((Vec::new(),Vec::new()));}
    let mut values=Tensor::cat(tensors,0).into_data().try_to_vec_as::<f64>()
        .map_err(|error|format!("cannot read missing-count information: {error}"))?;
    let extra=values.split_off(lengths.iter().sum());
    let mut start=0;
    let logs=lengths.into_iter().map(|length|{let row=values[start..start+length].to_vec();start+=length;row}).collect();
    Ok((logs,extra))
}

fn count_logs_and_changes(laws:&[dre_relations::triplet_head::MissingCountDistribution],changes:Option<Tensor<2>>)
    ->Result<(Vec<Vec<f64>>,Vec<CountPrior>,Vec<f64>),String>{
    let diagnostics=laws.iter().map(|law|law.prior_parameters.clone().inner())
        .chain(changes.map(|values|{let count=values.shape().num_elements();values.reshape([count])}));
    let (logs,mut parameters)=read_count_logs(laws,diagnostics)?;
    let changes=parameters.split_off(2*laws.len());
    let priors=parameters.chunks_exact(2).map(|pair|CountPrior{mean:pair[0],dispersion:pair[1]}).collect();
    Ok((logs,priors,changes))
}

/// One row of `pre_openings`: its physical row (one document per row), level, count key and call;
/// whether the previous ordinary call added nothing, whether any eligible field is hidden, and
/// whether the call ceiling makes this call the last.
pub(crate) struct OpeningRow {
    pub row:usize,pub level:f64,pub key:u64,pub call:usize,
    pub after_nothing_added:bool,pub has_hidden:bool,pub at_call_cap:bool,
}

/// A row's frozen count decision and the call's slot growth and stop it gives.
pub(crate) struct Opening {pub decision:dre_relations::slot_born::OpeningDecision,pub plan:SlotBirthPlan}

/// The stop: the call is the last when the previous ordinary call added nothing, or when the
/// count law opens no slot and no eligible field is hidden.
fn stops(row:&OpeningRow,decision:&dre_relations::slot_born::OpeningDecision)->bool {
    row.after_nothing_added||decision.openings==0&&!row.has_hidden
}

/// Frozen pre-opening decisions of `rows` on one step, shared with detached training exposure and
/// the attached decision: one read of the count laws for all of them.
pub(crate) fn pre_openings(step:&TripletStep,rows:&[OpeningRow],seed:u64)->Result<Vec<Opening>,String>{
    if rows.is_empty() {return Ok(Vec::new());}
    let laws=step.missing_count_laws.as_ref().ok_or("pre-opening call has no normalized missing-count law")?;
    pre_openings_with_laws(step,rows,seed,laws)
}
/// `pre_openings` under the given count laws (one per row), with the same opening code;
/// the H078 trace's counterfactual at n̂ = fact-target slots reads it.
pub(crate) fn pre_openings_with_laws(step:&TripletStep,rows:&[OpeningRow],seed:u64,
    laws:&[dre_relations::triplet_head::MissingCountDistribution])->Result<Vec<Opening>,String>{
    if rows.is_empty() {return Ok(Vec::new());}
    let logs=count_logs(laws)?;
    let documents=step.call.documents();
    rows.iter().map(|row|{
        let existing=documents.iter().find(|document|document.row==row.row).ok_or("pressure addresses no chain document")?.slots.len();
        let (Some(law),Some(logs))=(laws.get(row.row),logs.get(row.row)) else {return Err("pressure addresses no row".into());};
        Ok(opening_pressure(law,logs,existing,row,seed,None,Instant::now())?.0)
    }).collect()
}

/// One row's decision and plan from its normalized missing-count law (`logs`, its log masses,
/// read with the other rows'), its existing slots and its stop; host arithmetic only. With the
/// document's prior and the call's content change U (a reading only, H113), the trace also reads
/// the zero-residual baseline law (H108's posterior at this level and the law's unrounded filled
/// slots) and its mass beyond the remaining slots.
fn opening_pressure(distribution:&dre_relations::triplet_head::MissingCountDistribution,logs:&[f64],existing_slots:usize,
    row:&OpeningRow,seed:u64,trace:Option<(&dre_relations::slot_born::CountPrior,f64)>,started:Instant)
    ->Result<(Opening,Option<steps::OpeningTrace>),String>{
    let level=row.level;
    let plan_of=|decision:&dre_relations::slot_born::OpeningDecision|->Result<SlotBirthPlan,String>{
        let plan=slot_birth_plan(existing_slots,level,decision,stops(row,decision))?;
        Ok(if row.at_call_cap {plan.at_call_cap(decision)} else {plan})
    };
    // Simplification X17 (operational limit): the caller's remaining slot capacity truncates the count-law support; this is reported as capacity, never treated as a learned count decision.
    let remaining=distribution.max_slots.checked_sub(existing_slots).ok_or("existing slots exceed memory limit")?;
    let law=MissingCountLaw::from_log_masses(logs,0,remaining,None)?;
    // Simplification X02 (design choice): openings use the law's expected-F1 cut and rounded expected share, not reverse sampling of missing counts; toy comparisons favored recovering facts over count-sample fidelity (slots_born_design.md §1).
    let decision=opening_decision(&law,distribution.n_hat,existing_slots,distribution.max_slots,level)?;
    let births=plan_of(&decision)?;
    let trace=if let Some((total_prior,content_change))=trace {
        let prior=MissingCountLaw::from_log_masses(&total_prior.missing_log_weights(distribution.filled,level,remaining)?,0,remaining,None)?;
        // Keep the keyed draws in the trace for comparisons with saved validation runs.
        let count_uniforms=std::array::from_fn(|draw|f64::from(dre_relations::triplet::indexed_uniform(seed,row.key,row.call,0,draw,70)));
        let count_draws=missing_count_draws(&law,count_uniforms);
        let prior_count_draws=missing_count_draws(&prior,count_uniforms);
        let baseline=opening_decision(&prior,distribution.n_hat,existing_slots,distribution.max_slots,level)?;
        let prior_births=plan_of(&baseline)?;
        Some(steps::OpeningTrace{trajectory:0,existing_slots,n_hat:distribution.n_hat,max_slots:distribution.max_slots,
            level,next_level:decision.next_level,content_change,expected_missing:decision.expected_missing,
            answer_expected:distribution.measures.answer_expected,
            expected_f1:decision.expected_f1,probabilities:law.probabilities().to_vec(),prior_probabilities:prior.probabilities().to_vec(),
            count_draws,count_uniforms,represented_facts:Vec::new(),executed_openings:births.newborn_count,executed_next_level:births.next_level,
            openings:decision.openings,tail_cut:decision.tail_cut,at_call_cap:row.at_call_cap,last:births.last,
            capacity_reached:remaining==0,
            prior_mass_beyond_capacity:total_prior.missing_mass_beyond(distribution.filled,level,remaining)?,
            prior_openings:baseline.openings,prior_next_level:baseline.next_level,
            prior_expected_f1:baseline.expected_f1,prior_tail_cut:baseline.tail_cut,prior_count_draws,
            prior_executed_openings:prior_births.newborn_count,prior_executed_next_level:prior_births.next_level,
            elapsed_ms:started.elapsed().as_secs_f64()*1000.0})
    }else{None};
    Ok((Opening{decision,plan:births},trace))
}

fn missing_count_draws(law:&MissingCountLaw,uniforms:[f64;4])->[usize;4] {
    uniforms.map(|uniform|{
        let mut cumulative=0.0;
        law.probabilities().iter().position(|&probability|{cumulative+=probability;uniform<cumulative})
            .unwrap_or(law.probabilities().len()-1)
    })
}

/// Why one trajectory ended at this call, if it did. A trajectory that met the slot ceiling while
/// the prior still held mass beyond it ends for capacity, whichever rule then stopped it.
pub(crate) fn trajectory_exit(births:&SlotBirthPlan,capacity_reached:bool)->Option<ExtractionExit>{
    births.last.then(||if capacity_reached {ExtractionExit::Capacity}
        else if births.cap_terminal {ExtractionExit::CallCap} else {ExtractionExit::NaturalStop})
}

/// A document ends for capacity if any trajectory did, else for the call cap, else by the stop.
fn document_termination(exits:impl Iterator<Item=Option<ExtractionExit>>+Clone)->ExtractionExit{
    let any=|exit|exits.clone().any(|value|value==Some(exit));
    if any(ExtractionExit::Capacity) {ExtractionExit::Capacity}
    else if any(ExtractionExit::CallCap) {ExtractionExit::CallCap} else {ExtractionExit::NaturalStop}
}

/// The growth-free anchor: the first readout of trajectory zero's last run of calls without
/// births. A call that opens slots clears it; once trajectory zero has stopped
/// (`zero_growth` is None) its slots are final and the anchor stays.
// Simplification X28 (owner-approved D9 adaptation): only trajectory zero defines this anchor;
// pooled readouts can still include other trajectories that continue opening slots.
fn growth_free<T>(anchor:&mut Option<T>,zero_growth:Option<bool>,candidate:impl FnOnce()->T){
    match zero_growth {
        Some(false)=>*anchor=None,
        Some(true) if anchor.is_none()=>*anchor=Some(candidate()),
        _=>{}
    }
}

fn needs_readout(run:&DocumentRun<'_>,terminal:bool)->bool {
    run.first.is_none() || run.zero_growth==Some(true)&&run.settled.is_none()
        || terminal || run.request.request.limits.deadline.is_some() || dre_core::profile::component_profile_enabled()
}

/// Simplification X27 (task adaptation): instrumentation counts only ordered, nonempty spans;
/// terminal output applies its stricter source-span validator, so sampled invalid spans disappear.
/// The facts the revealed and supplied fields of `owners` already state.
fn represented_facts(state:&MaskedState,owners:std::ops::Range<usize>,labels:&[String],empty:usize)
    ->Vec<([usize;2],String,[usize;2])>{
    let reference=state.reference();
    owners.filter_map(|owner|{
        let (revealed,supplied)=(state.revealed_indices()[owner],state.supplied_indices()[owner]);
        let values=std::array::from_fn::<_,CHAIN_FIELDS,_>(|field|supplied[field].or(revealed[field]));
        let relation=values[RELATION]?;
        if relation==empty {return None;}
        let boundaries=reference.boundaries(owner);
        let mut point=[0;4];
        for field in 0..4 {point[field]=*boundaries.get(values[field+1]?)?;}
        (point[0]<point[1]&&point[2]<point[3]).then(||([point[0],point[1]],labels[relation].clone(),[point[2],point[3]]))
    }).collect()
}

pub(crate) struct PrepassRow<'a> {
    pub document:usize,pub host:&'a mut TrajectoryState,pub births:&'a SlotBirthPlan,pub revision_key:u64,
}

/// One trajectory row of a batched reverse call: its chain document (= physical row), its
/// trajectory index within its source document (logged by the terminal slot dump), host state,
/// births and random stream.
pub(crate) struct RowCall<'a> {
    pub document:usize,pub trajectory:usize,pub host:&'a mut TrajectoryState,pub births:&'a SlotBirthPlan,pub rng:&'a mut StdRng,
    pub revisions:CallReport,
}

#[cfg(test)]
thread_local! {
    pub(super) static KEEP_STOPPED_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) type RefinedDraw = (CallReport, Vec<[usize; CHAIN_FIELDS]>, Option<Vec<f32>>);

impl Extractor {
    pub fn from_bundle(dir:&Path)->Result<Self,ExtractError>{
        let device=gpu_device();let bundle=load_bundle(dir,&device).map_err(ExtractError::Bundle)?;
        let mut extractor=Self::new(bundle.config,bundle.model.valid(),bundle.tokenizer,device)?;
        extractor.manifest=Some(bundle.manifest);Ok(extractor)
    }
    pub fn new(config:RelationExtractorConfig,model:RelationExtractor,tokenizer:impl Into<Arc<SentencePieceTokenizer>>,device:Device)->Result<Self,ExtractError>{
        config.ontology.validate_definitions().map_err(ExtractError::Output)?;
        crate::schema_domain::validate_schemas(&config).map_err(ExtractError::Output)?;
        let ontology=config.ontology.ontology().map_err(|e|ExtractError::Output(e.to_string()))?;
        let mut model=model.valid();
        model.mention_head.set_precision(config.span_prior.precision);
        model.same_entity_linker.set_precision(config.denoiser.precision);
        Ok(Self{config,model,tokenizer:tokenizer.into(),ontology,manifest:None,entity_facts:None,
            capture_diagnostics:false,output_schema:None,device})
    }
    pub fn extract(&self,id:&str,raw:&[u8],entities:&[EntityMentions],request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        self.extract_mode(id,raw,Some(entities),ExtractionMode::ProvidedEntities,request)
    }
    pub fn extract_mode(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        self.extract_mode_with_facts(id,raw,provided,mode,self.entity_facts.as_deref(),request)
    }
    pub(crate) fn extract_mode_with_facts(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        let schema=crate::schema_domain::schema_domain(&self.config,self.output_schema.as_deref()).map_err(ExtractError::Output)?;
        self.extract_mode_with_schema(id,raw,provided,mode,facts,schema.id(),request)
    }
    pub fn extract_mode_with_schema(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str,request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        let started=Instant::now();request.limits.before_readout()?;
        let relations=self.model.encode_relations(&self.tokenizer,&self.config.ontology.relations,&self.device).map_err(ExtractError::Output)?;
        let preparation=started.elapsed().as_secs_f64()*1000.0;
        let mut extraction=self.extract_mode_with_schema_and_relations(id,raw,provided,mode,facts,output_schema,&relations,request)
            .map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);Ok(extraction)
    }
    pub fn extract_mode_with_schema_and_relations(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str,
        relations:&Tensor<2>,request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        let started=Instant::now();request.limits.before_readout()?;
        let ontology=PreparedExtractionOntology::native(&self.config,output_schema)?;
        let preparation=started.elapsed().as_secs_f64()*1000.0;
        let document=DocumentRequest{id,raw,provided,mode,facts,request,gold:None};
        let (mut extraction,_)=self.extract_documents(&[document],&[ontology],relations).pop().expect("one result per document")
            .map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);Ok(extraction)
    }
    /// Extract ingested examples together (one batch), each with its caller-supplied limits, and
    /// with `measure_gold` measure the gold likelihood on their production calls. One result per
    /// example, in order.
    pub(crate) fn extract_examples(&self,examples:&[ExampleRequest<'_>],relations:&Tensor<2>,measure_gold:bool)
        ->Vec<Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>>{
        let started=Instant::now();
        let mut prepared=Vec::with_capacity(examples.len());
        let mut results:Vec<Option<Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>>>=(0..examples.len()).map(|_|None).collect();
        for (index,document) in examples.iter().enumerate() {
            match document.limits.before_readout().and_then(|()|PreparedExtractionOntology::native(&self.config,&document.example.output_schema)) {
                Ok(ontology)=>prepared.push((index,ontology)),
                Err(error)=>results[index]=Some(Err(error)),
            }
        }
        let preparation=started.elapsed().as_secs_f64()*1000.0;
        let requests=prepared.iter().map(|&(index,_)|{let document=&examples[index];DocumentRequest{
            id:&document.example.record.id,raw:document.example.record.text.as_bytes(),provided:document.provided,mode:document.mode,
            facts:document.facts,gold:measure_gold.then_some(document.example),
            request:ExtractionRequest{source:&document.example.record.source,language:&document.example.record.language,limits:document.limits}}}).collect::<Vec<_>>();
        let (indices,ontologies):(Vec<_>,Vec<_>)=prepared.into_iter().unzip();
        for (index,result) in indices.into_iter().zip(self.extract_documents(&requests,&ontologies,relations)) {
            results[index]=Some(result.map(|(mut extraction,likelihood)|{extraction.charge_preparation(preparation);(extraction,likelihood)})
                .map_err(|error|error.charge_preparation(preparation)));
        }
        results.into_iter().map(|result|result.expect("every example has a result")).collect()
    }

    /// Extract with a supplied text ontology using the already-loaded model weights.
    /// The ontology includes one explicit EMPTY definition named by `no_relation`.
    /// Positive output IDs are exactly the supplied definition IDs.
    pub fn extract_mode_with_ontology(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        ontology:&crate::config::OntologyConfig,request:ExtractionRequest<'_>)->Result<Extraction,ExtractError>{
        let started=Instant::now();request.limits.before_readout()?;
        let ontology=PreparedExtractionOntology::supplied(&self.config,ontology)?;
        let relations=self.model.encode_relations(&self.tokenizer,ontology.definitions,&self.device).map_err(ExtractError::Output)?;
        let preparation=started.elapsed().as_secs_f64()*1000.0;
        let document=DocumentRequest{id,raw,provided,mode,facts:self.entity_facts.as_deref(),request,gold:None};
        let (mut extraction,_)=self.extract_documents(&[document],&[ontology],&relations).pop().expect("one result per document")
            .map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);Ok(extraction)
    }

    /// Validate and tokenize one document before batched encoding.
    fn prepare_document_source<'a>(&self,request:&'a DocumentRequest<'a>,ontology:&'a PreparedExtractionOntology<'a>,
        trajectories:usize)->Result<(Instant,SourceText,[u8;32],TokenizedSource,Vec<ExtractionTrajectory>),ExtractError>{
        let started=Instant::now();
        let limits=request.request.limits;
        limits.before_readout()?;
        if (request.mode==ExtractionMode::ProvidedEntities)!=request.provided.is_some(){return Err(ExtractError::Entity("provided mode requires mentions; proposed mode accepts source only".into()));}
        if request.facts.is_some()&&request.provided.is_none(){return Err(ExtractError::Entity("entity facts require provided entities".into()));}
        if trajectories==0{return Err(ExtractError::Output("extraction needs at least one trajectory".into()));}
        let source=SourceText::from_bytes(request.raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        validate_provided(&source,request.provided,request.facts)?;
        let snapshot=sha256(request.raw);
        let tokenized=self.tokenize_source(&source)?;
        let mut identity=request.id.as_bytes().to_vec();identity.extend_from_slice(&snapshot);identity.extend_from_slice(ontology.identity.as_bytes());
        let identity=sha256(&identity);
        let seed=self.config.train.sampling_seed;
        let host=TrajectoryState::new(BTreeMap::new()).map_err(ExtractError::Output)?;
        let runs=(0..trajectories).map(|trajectory|{
            let mut bytes=identity.to_vec();bytes.extend_from_slice(&(trajectory as u64).to_le_bytes());bytes.extend_from_slice(&seed.to_le_bytes());
            let key=u64::from_le_bytes(sha256(&bytes)[..8].try_into().expect("eight hash bytes"));
            ExtractionTrajectory{host:host.clone(),row:None,level:1.0,key,rng:StdRng::seed_from_u64(key),
                draw:None,draw_scores:None,exit:None,last_next:false,capacity_reached:false}
        }).collect();
        Ok((started,source,snapshot,tokenized,runs))
    }

    /// Extract documents together: every trajectory of every document is one row of each network
    /// and circuit call, so the launches of a call do not grow with its rows. Each row keeps its own
    /// slots, opening decisions, random streams and stop; a stopped row stays in the batch
    /// unchanged and unread. A document's deadline is checked before each call and before each
    /// readout, as for a document alone; a document past it leaves the batch. A document's result
    /// never depends on the other documents of its batch.
    fn extract_documents<'a>(&self,documents:&'a [DocumentRequest<'a>],ontologies:&'a [PreparedExtractionOntology<'a>],relations:&Tensor<2>)
        ->Vec<Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>>{
        // Simplification X14 (design choice): finite R-trajectory pooling stands in for integrating the final document law; R is a cost/variance setting, not an exact expectation.
        let trajectories=self.config.guidance.readout_trajectories;
        let prepared:Vec<_>=documents.iter().zip(ontologies)
            .map(|(request,ontology)|self.prepare_document_source(request,ontology,trajectories))
            .collect();
        let mut tokenized_batch=Vec::new();
        let mut metas=Vec::with_capacity(prepared.len());
        for item in prepared {
            match item {
                Ok((started,source,snapshot,tokenized,runs))=>{
                    tokenized_batch.push(tokenized);
                    metas.push(Ok((started,source,snapshot,runs)));
                }
                Err(error)=>metas.push(Err(error)),
            }
        }
        let mut encoded_frames={
            let _phase=dre_core::profile::component("extract_encode",||self.device.clone());
            self.encode_tokenized_frames(tokenized_batch).into_iter()
        };
        let mut runs:Vec<Result<DocumentRun<'a>,ExtractError>>=metas.into_iter().enumerate().map(|(index,meta)|{
            let (started,source,snapshot,runs)=meta?;
            let frame=encoded_frames.next().expect("encoded frame for valid document");
            Ok(DocumentRun{request:&documents[index],ontology:&ontologies[index],started,
                frozen_ids:frame.tokenized.ids().to_vec(),source,snapshot,frame,
                supplied:None,runs,refinement:RefinementDiagnostics{documents:1,steps:Vec::new()},step_checks:Vec::new(),
                link_cache:EntityLinkCache::default(),completed:None,first:None,first_gold:None,terminal_gold:None,settled:None,
                termination:ExtractionExit::CallCap,done:false,error:None,statistics:None,zero_growth:None,current_gold:None})
        }).collect();
        let mut active=runs.iter_mut().filter_map(|run|run.as_mut().ok()).collect::<Vec<_>>();
        if !active.is_empty() {
            if let Err(error)=self.run_batch(&mut active,relations) {
                for run in active.iter_mut().filter(|run| !run.done) {
                    run.error.get_or_insert_with(|| ExtractError::Output(error.clone()));
                }
            }
        }
        runs.into_iter().map(|run|run.and_then(|run|self.finish_document(run))).collect()
    }

    /// The batched reverse calls of `runs` until every document has stopped. Errors that belong to
    /// one document stop only that document; an error of a shared call is returned.
    fn run_batch(&self,runs:&mut [&mut DocumentRun<'_>],relations:&Tensor<2>)->Result<(),String>{
        let phase=|name:&'static str|dre_core::profile::component(name,||self.device.clone());
        let trajectories=self.config.guidance.readout_trajectories;
        let labels=runs[0].ontology.labels.len();let no_relation=runs[0].ontology.no_relation;
        if runs.iter().any(|run|run.ontology.labels.len()!=labels||run.ontology.no_relation!=no_relation) {
            return Err("a batch shares one relation inventory".into());
        }
        let seed=self.config.train.sampling_seed;
        // Row r holds trajectory r % trajectories of document r / trajectories.
        let mut rows=runs.len()*trajectories;
        for (index,run) in runs.iter_mut().enumerate() {
            for (trajectory,row) in run.runs.iter_mut().enumerate() {row.row=Some(index*trajectories+trajectory);}
        }
        let mut source={let _phase=phase("extract_batch_source");
            let documents=self.batch_source(&runs.iter().map(|run|(&run.frame,run.source.as_str())).collect::<Vec<_>>())?;
            documents.select_rows(&(0..runs.len()).flat_map(|row|std::iter::repeat_n(row,trajectories)).collect::<Vec<_>>())?};
        let mut allowed=runs.iter().flat_map(|run|std::iter::repeat_n(run.ontology.allowed.clone(),trajectories)).collect::<Vec<_>>();
        // Each call sets the rows' level and call; a row's previous call's measures carry over (H095).
        let mut priors=runs.iter().enumerate().flat_map(|(index,run)|(0..trajectories).map(move |trajectory|
            CountPriorInput::new(index*trajectories+trajectory,0,run.request.request.source,run.request.request.language,
                run.request.raw.len(),run.request.request.limits.max_slots))).collect::<Vec<_>>();
        {
            let _phase=phase("extract_source_projections");
            self.model.denoiser.prepare_extraction_source(&mut source.cache,&source.context,relations,&priors)?;
        }
        let mut slots=vec![0;rows];
        let mut frame=self.slot_frame(&source,&allowed,labels,no_relation,&slots)?;
        let mut state=MaskedState::hidden(&frame.plan,&frame.domains,&frame.reference,labels,no_relation)?;
        for (index,run) in runs.iter_mut().enumerate() {
            let Some(entities)=run.request.provided else {continue;};
            let mentions=match SuppliedMentions::new(&source.context,index*trajectories,entities) {
                Ok(mentions)=>mentions.mentions,
                Err(error)=>{run.error=Some(error);run.done=true;continue;}
            };
            for row in index*trajectories..(index+1)*trajectories {
                let document=frame.reference.document_index(row,0).ok_or("every row holds one document")?;
                state.with_supplied_mentions(document,Some(mentions.clone()))?;
            }
            run.supplied=Some(mentions);
        }
        let max_calls=runs.iter().map(|run|run.request.request.limits.max_calls).max().unwrap_or(0);
        for call in 0..max_calls {
            #[cfg(test)]
            tests::BEFORE_CALL.with(|hook|if let Some(hook)=hook.borrow_mut().as_mut(){hook(call);});
            for run in runs.iter_mut().filter(|run|!run.done) {
                if run.request.request.limits.deadline.is_some_and(|deadline|Instant::now()>=deadline) {
                    run.termination=ExtractionExit::Deadline;run.done=true;
                }
            }
            let active=runs.iter().filter(|run|!run.done).flat_map(|run|run.runs.iter()
                .filter(|row|row.exit.is_none()).map(|row|row.row.expect("unfinished trajectory has a row"))).collect::<Vec<_>>();
            if active.is_empty() {break;}
            #[cfg(test)]
            let compact=!KEEP_STOPPED_ROWS.with(std::cell::Cell::get);
            #[cfg(not(test))]
            let compact=true;
            if compact && active.len()!=rows {
                let _phase=phase("extract_select_source_rows");
                let mut new_index=vec![None;rows];
                let pairs=active.iter().enumerate().map(|(new,&old)|{
                    new_index[old]=Some(new);(old,new)
                }).collect::<Vec<_>>();
                for run in runs.iter_mut() {for row in &mut run.runs {
                    row.row=row.row.and_then(|old|new_index[old]);
                }}
                rows=active.len();
                source=source.select_rows(&active)?;
                allowed=active.iter().map(|&row|allowed[row].clone()).collect();
                priors=active.iter().enumerate().map(|(new,&old)|CountPriorInput{row:new,..priors[old].clone()}).collect();
                slots=active.iter().map(|&row|slots[row]).collect();
                frame=self.slot_frame(&source,&allowed,labels,no_relation,&slots)?;
                state=MaskedState::from_document_rows(&frame.plan,&frame.domains,&frame.reference,labels,no_relation,&[(&state,&pairs)])?;
                self.model.denoiser.prepare_extraction_source(&mut source.cache,&source.context,relations,&priors)?;
            }
            let call_started=Instant::now();
            // With the component profile on: this call's fusion operation count at its start.
            let call_operations=dre_core::profile::component_profile_enabled().then(dre_core::profile::fusion_counts);
            for run in runs.iter_mut().filter(|run|!run.done) {
                run.statistics=Some(StepStatistics{step:call+1,..Default::default()});
                run.zero_growth=None;run.current_gold=None;
            }
            let queries=frame.plan.slots_per_row();
            for run in runs.iter() {for row in &run.runs {if let Some(r)=row.row {
                priors[r].context.level=row.level;priors[r].context.call=call;
            }}}
            let (prepass,_)={let _phase=phase("extract_preopening_pass");
                self.model.denoiser.step_with_count_inputs(&frame.plan,&frame.slots,&source.cache,&frame.context,
                    relations,&frame.domains,&state,&frame.reference,&priors)?};
            let preopening_marginals=prepass.call.documents().iter().any(|document|!document.slots.is_empty())
                .then(||prepass.own_canonical_marginals(&state,&frame.reference)).transpose()?;
            let change_rows=preopening_marginals.as_ref().map(|marginals|
                prepass.content_change_rows_from_marginals(&state,marginals)).transpose()?;
            let laws=prepass.missing_count_laws.as_ref().ok_or("pre-opening call has no normalized missing-count law")?;
            let (logs,total_priors,change_rows)=count_logs_and_changes(laws,change_rows)?;
            let content=prepass.call.documents().iter().map(|document|{
                let sum=if change_rows.is_empty() {0.0} else {document.slots.iter()
                    .map(|&slot|change_rows[document.row*queries+slot]).sum::<f64>()};
                if sum.is_finite() {Ok(sum)} else {Err("nonfinite content-change expectation".to_owned())}
            }).collect::<Result<Vec<_>,_>>()?;
            let mut births=vec![None;rows];
            for run in runs.iter_mut().filter(|run|!run.done) {
                let limits=run.request.request.limits;
                // Simplification X03 (operational limit): max_calls terminates a trajectory even if the learned opening schedule has not naturally stopped; it is a cost/safety ceiling, not a learned stop law.
                let last=call+1==limits.max_calls;
                let mut traces=Vec::new();
                let outcome=(||->Result<(),String>{
                    for (trajectory,row) in run.runs.iter_mut().enumerate().filter(|(_,row)|row.exit.is_none()) {
                        let r=row.row.expect("unfinished trajectory has a row");
                        #[cfg(test)]
                        tests::COUNT_CONTEXT.with(|hook|if let Some(hook)=hook.borrow_mut().as_mut(){
                            hook(r,call,row.level,row.host.slots,priors[r].context,laws[r].measures);});
                        let opening_row=OpeningRow{row:r,level:row.level,key:row.key,call,after_nothing_added:row.last_next,
                            has_hidden:row.host.has_hidden(),at_call_cap:last};
                        let (opening,trace)=opening_pressure(&laws[r],&logs[r],row.host.slots,&opening_row,seed,
                            Some((&total_priors[r],content[r])),Instant::now())?;
                        let mut trace=trace.expect("inference pressure capture was requested");
                        trace.trajectory=trajectory;
                        trace.represented_facts=represented_facts(&state,r*queries..r*queries+row.host.slots,&run.ontology.labels,no_relation);
                        let birth=opening.plan;
                        let at_capacity=trace.capacity_reached&&trace.prior_mass_beyond_capacity>0.0;
                        row.capacity_reached|=at_capacity;
                        traces.push((trace,at_capacity));
                        births[r]=Some(birth);
                    }
                    Ok(())
                })();
                if let Err(error)=outcome {run.error=Some(ExtractError::Output(error));run.done=true;continue;}
                let statistics=run.statistics.as_mut().expect("an active document has this call's statistics");
                for (trace,at_capacity) in traces {statistics.capacity_reached+=u64::from(at_capacity);statistics.pressure.push(trace);}
            }
            // Inactive and failed rows keep their slots; their births are not read.
            for run in runs.iter().filter(|run|run.done) {for row in &run.runs {
                if let Some(r)=row.row {births[r]=None;}
            }}
            // A row that advances carries this call's measures to its next call (the trainer's rule).
            for row in (0..rows).filter(|&row|births[row].is_some()) {priors[row].context.carry(laws[row].measures);}
            let opening = {
                let mut advancing = runs.iter_mut().flat_map(|run| run.runs.iter_mut()).filter_map(|row| {
                    let document = row.row?;
                    let births = births[document].as_ref()?;
                    Some(PrepassRow { document, revision_key: coupled::revision_seed(row.key,call), host: &mut row.host, births })
                }).collect::<Vec<_>>();
                let documents = advancing.iter().map(|row| row.document).collect::<Vec<_>>();
                let soft_rows = documents.iter().copied()
                    .filter(|&document| !prepass.call.documents()[document].slots.is_empty()).collect::<Vec<_>>();
                let soft_mask = preopening_marginals.as_ref().map(|marginals| prepass.soft_mask(marginals, &frame.reference));
                coupled::open(&prepass, &mut state, &frame.reference, &mut advancing,
                    soft_mask.as_ref(), &soft_rows)?
            };
            let mut revisions = opening.reports;
            for run in runs.iter_mut() {
                for (trajectory,row) in run.runs.iter_mut().enumerate() {
                    let Some(r)=row.row else {continue;};
                    let Some(birth)=births[r].as_ref() else {continue;};
                    if let Some(trace)=run.statistics.as_mut().and_then(|stats|stats.pressure.iter_mut()
                        .find(|trace|trace.trajectory==trajectory)) {
                        trace.executed_next_level=birth.next_level;
                        if dre_core::profile::component_profile_enabled() {
                            let law=&laws[r];
                            eprintln!("{}",serde_json::json!({"kind":"extract_opening","call":call,"trajectory":trajectory,
                                "slots":row.host.slots,"n_hat":law.n_hat,"empty_mass":law.empty_mass,
                                "mu":trace.expected_missing,"c_star":trace.tail_cut,"u":trace.content_change,
                                "newborns":birth.newborn_count,"level":row.level,"next_level":birth.next_level,
                                "last":birth.last,"cap_terminal":birth.cap_terminal,"capacity_reached":trace.capacity_reached,
                                "p_zero":trace.probabilities.first(),"f_star":trace.expected_f1,
                                "answer_expected":law.measures.answer_expected,
                                "represented":&trace.represented_facts}));
                        }
                    }
                    row.host.append_births(birth)?;
                    slots[r]=row.host.slots;
                    if trajectory==0 {run.zero_growth=Some(birth.newborn_count==0);}
                }
            }
            drop(preopening_marginals);
            drop(prepass);
            if slots.iter().enumerate().any(|(row,&count)|frame.plan.rows()[row].len()!=count) {
                let _phase=phase("extract_slot_frame");
                frame=self.slot_frame(&source,&allowed,labels,no_relation,&slots)?;
                state=state.expanded(&frame.plan,&frame.domains,&frame.reference)?;
            }
            let step = {
                let _phase = phase("extract_content_pass");
                self.model.denoiser.step(&frame.plan, &frame.slots, &source.cache, &frame.context, relations,
                    &frame.domains, &state, &frame.reference)?
            };
            let queries=frame.plan.slots_per_row();
            let owners=(0..rows).map(|row|row*queries..row*queries+slots[row]).collect::<Vec<_>>();
            let soft=soft_mask_statistics(&step,&state,&owners).map_err(|error|error.to_string())?;
            let documents=step.call.documents().to_vec();
            let mut calls=Vec::new();
            let mut readout_rows=BTreeSet::new();
            let mut gold_frame=None;
            for run in runs.iter_mut().filter(|run|!run.done) {
                let terminal=run.runs.iter().all(|row|row.exit.is_some()
                    ||row.row.and_then(|r|births[r]).is_some_and(|birth|birth.last));
                let score_all=needs_readout(run,terminal);
                if let Some(row)=run.runs[0].row.filter(|&row|run.request.gold.is_some()&&births[row].is_some()) {
                    let frame=gold_frame.get_or_insert_with(||Rc::new((step.clone(),state.clone())));
                    run.current_gold=Some((call+1,Rc::clone(frame),row));
                }
                for (trajectory,row) in run.runs.iter_mut().enumerate() {
                    let Some(r)=row.row else {continue;};
                    if let Some(birth)=births[r].as_ref() {
                        if score_all||birth.last {readout_rows.insert(r);}
                        calls.push(RowCall{document:r,trajectory,host:&mut row.host,births:birth,rng:&mut row.rng,
                            revisions:std::mem::take(&mut revisions[r])});
                    }
                }
            }
            if documents.len()!=rows {return Err("the content call holds one document per row".into());}
            let outcomes = {
                let _phase = phase("extract_refinement");
                let result = coupled::refine(&step, &mut state, &frame.reference, &mut calls,
                    &self.model.denoiser.keep_network, relations, &readout_rows)?;
                result.outcomes
            };
            drop(calls);
            let mut outcomes=outcomes.into_iter();
            for run in runs.iter_mut().filter(|run|!run.done) {
                let statistics=run.statistics.as_mut().expect("an active document has this call's statistics");
                for (trajectory,row) in run.runs.iter_mut().enumerate() {
                    let Some(r)=row.row else {continue;};
                    let Some(birth)=births[r].as_ref() else {continue;};
                    let (report,draw,scores)=outcomes.next().expect("one outcome per row call");
                    let nothing_added=!birth.last&&report.added_nothing(birth);
                    if dre_core::profile::component_profile_enabled() {
                        let selected = report.selected.iter().map(|&(field, score)|
                            serde_json::json!([field.slot, field.field, score])).collect::<Vec<_>>();
                        // Every slot a field was kept in, as the offline right/wrong count reads it:
                        // its drawn relation, drawn endpoint bytes and the fields it holds after the
                        // call's keeps (before any reopening at its end, H172).
                        let held_after_keeps = |slot: usize| {
                            let mut held = row.host.held(slot);
                            for field in report.reopened.iter().filter(|field| field.slot == slot) { held[field.field] = true; }
                            held
                        };
                        let slot_values = |slot: usize| {
                            let boundaries = frame.reference.boundaries(r * queries + slot);
                            serde_json::json!({"slot": slot, "relation": draw[slot][RELATION],
                                "bytes": draw[slot][1..].iter().map(|&index| boundaries.get(index).copied()).collect::<Vec<_>>(),
                                "held": held_after_keeps(slot)})
                        };
                        let kept_slots = report.committed.iter().map(|(field, _)| field.slot).collect::<BTreeSet<_>>().into_iter()
                            .map(|slot| slot_values(slot)).collect::<Vec<_>>();
                        // H172: the reopened fields, and their slots' values before the reopening.
                        let reopened_slots = report.reopened.iter().map(|field| field.slot).collect::<BTreeSet<_>>().into_iter()
                            .map(|slot| slot_values(slot)).collect::<Vec<_>>();
                        eprintln!("{}", serde_json::json!({"kind":"reveal_call","document":run.request.id,"call":call,"trajectory":trajectory,
                            "last":birth.last,"selected":selected,"kept_slots":kept_slots,
                            "reopened":report.reopened.iter().map(|field|[field.slot,field.field]).collect::<Vec<_>>(),
                            "reopened_slots":reopened_slots,
                            "revised_units":{"subject_pair":report.revised_units[0],
                                "object_pair":report.revised_units[1],"whole_fact":report.revised_units[2]},
                            "remasked":report.remasked.iter().map(|field|[field.slot,field.field]).collect::<Vec<_>>(),
                            "offered":report.offered,"kept":report.committed.len(),"deferred":report.deferred,"hidden":report.hidden,
                            "added_nothing":nothing_added,
                            "drawn_changed_units":report.drawn_changed_units,"drawn_same_units":report.drawn_same_units,
                            "committed_changed_units":report.committed_changed_units,"committed_same_units":report.committed_same_units,
                            "returned_changed":report.returned_changed,"returned_same":report.returned_same}));
                    }
                    let drawn=draw.iter().filter(|fact|fact[RELATION]!=no_relation).count();
                    row.draw=Some(draw);
                    row.draw_scores=scores;
                    row.level=birth.next_level;
                    row.last_next=nothing_added;
                    row.exit=trajectory_exit(birth,row.capacity_reached);
                    let existing=birth.first_newborn_id;
                    statistics.preopening_slots+=existing as u64;
                    statistics.openings+=birth.newborn_count as u64;
                    // Both network passes are charged; newborns occur only in pass two.
                    statistics.slot_calls+=(existing+row.host.slots) as u64;
                    statistics.add_call(&report,drawn,nothing_added);
                    let soft=&soft[r];
                    statistics.soft_mask.relation.fields+=soft.relation.fields;
                    statistics.soft_mask.relation.strength_sum+=soft.relation.strength_sum;
                    statistics.soft_mask.relation.entropy_sum+=soft.relation.entropy_sum;
                    statistics.soft_mask.endpoint.fields+=soft.endpoint.fields;
                    statistics.soft_mask.endpoint.strength_sum+=soft.endpoint.strength_sum;
                    statistics.soft_mask.endpoint.entropy_sum+=soft.endpoint.entropy_sum;
                    match row.exit {Some(ExtractionExit::NaturalStop)=>{statistics.natural_stops+=1;statistics.nothing_hidden_stops+=u64::from(report.hidden==0);}
                        Some(ExtractionExit::CallCap)=>statistics.call_caps+=1,Some(ExtractionExit::Capacity)=>statistics.capacity_exits+=1,_=>{}}
                }
                statistics.call_ms=call_started.elapsed().as_secs_f64()*1000.0;
            }
            for run in runs.iter_mut().filter(|run|!run.done) {
                if let Err(error)=self.document_readout(run,call,&frame.reference) {run.error=Some(error);run.done=true;}
            }
            if let Some(operations)=call_operations {
                eprintln!("{}",serde_json::json!({"kind":"extract_call","call":call,"rows_active":active.len(),
                    "widest_slots":frame.plan.slots_per_row(),"operations":dre_core::profile::fusion_counts().since(operations).operations,
                    "seconds":call_started.elapsed().as_secs_f64()}));
            }
        }
        Ok(())
    }

    /// A document's step statistics, source check and legal readout after one batched call.
    fn document_readout(&self,run:&mut DocumentRun<'_>,call:usize,reference:&FieldReference)->Result<(),ExtractError>{
        let statistics=run.statistics.take().expect("an active document has this call's statistics");
        run.refinement.steps.push(statistics);
        let raw=run.request.raw;
        let check=StepCheck{step:call+1,source_unchanged:sha256(raw)==run.snapshot&&run.source.matches(raw),
            input_ids_unchanged:run.frame.tokenized.ids()==run.frozen_ids.as_slice()};
        if !check.source_unchanged||!check.input_ids_unchanged{return Err(ExtractError::SourceChanged{step:call+1,check});}
        run.step_checks.push(check);
        let limits=run.request.request.limits;
        if limits.deadline.is_some_and(|deadline|Instant::now()>=deadline){run.termination=ExtractionExit::Deadline;run.done=true;return Ok(());}
        let terminal=run.runs.iter().all(|row|row.exit.is_some());
        if !needs_readout(run,terminal) {
            if run.zero_growth==Some(false) {run.settled=None;}
            if let Some(gold)=run.current_gold.take() {run.terminal_gold=Some(gold);}
            return Ok(());
        }
        let readout_started=Instant::now();
        let documents=run.runs.iter().map(|row|(
            row.draw.as_deref().expect("all trajectories completed their first content draw"),
            row.draw_scores.as_deref().expect("all trajectories used in readout have circuit scores"),
        )).collect::<Vec<_>>();
        let queries=run.runs.iter().map(|row|row.host.slots).max().unwrap_or(0);
        let row=run.runs.iter().find_map(|row|row.row).ok_or_else(||ExtractError::Output("readout needs a source row".into()))?;
        let boundaries=reference.document_boundaries(reference.document_index(row,0)
            .ok_or_else(||ExtractError::Output("every row holds one document".into()))?);
        let mut legal={let _phase=dre_core::profile::component("extract_legal_readout",||self.device.clone());
            self.legal_readout(run.request.id,&run.source,&run.frame,boundaries,queries,&documents,run.ontology,run.request.provided,
                run.request.facts,&mut run.link_cache,call+1)?};
        self.device.sync().map_err(|error|ExtractError::Output(format!("readout synchronization: {error:?}")))?;
        let completed_at=Instant::now();
        if limits.deadline.is_some_and(|deadline|completed_at>=deadline){run.termination=ExtractionExit::Deadline;run.done=true;return Ok(());}
        legal.readout.completed_ms=completed_at.duration_since(run.started).as_secs_f64()*1000.0;
        if let Some(statistics)=run.refinement.steps.last_mut() {
            statistics.readout_ms=readout_started.elapsed().as_secs_f64()*1000.0;
            statistics.pooled_drawn_facts=Some(documents.iter().flat_map(|(draw,_)|draw.iter())
                .filter(|fact|fact[RELATION]!=run.ontology.no_relation).count() as u64);
        }
        let current_gold=run.current_gold.take();
        if run.first.is_none(){run.first=Some(legal.readout.clone());run.first_gold=current_gold.clone();}
        growth_free(&mut run.settled,run.zero_growth,||(legal.readout.clone(),current_gold.clone()));
        if current_gold.is_some(){run.terminal_gold=current_gold;}
        run.completed=Some(legal);
        if terminal {
            run.termination=document_termination(run.runs.iter().map(|row|row.exit));
            run.done=true;
        }
        Ok(())
    }

    /// A stopped document's result: its readouts, or no readout, and its gold diagnostic.
    fn finish_document(&self,run:DocumentRun<'_>)->Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>{
        let output=|error:String|ExtractError::Output(error);
        let DocumentRun{request,started,frozen_ids,mut refinement,step_checks,completed,first,first_gold,terminal_gold,settled,termination,
            error,supplied,..}=run;
        if let Some(error)=error {return Err(error);}
        if termination==ExtractionExit::Deadline {
            if let Some(last)=refinement.steps.last_mut(){last.deadline_exits+=1;}
        }
        let elapsed_ms=started.elapsed().as_secs_f64()*1000.0;
        let legal=match completed {
            Some(legal)=>legal,
            None=>return Err(ExtractError::NoReadout{reason:termination,refinement:Box::new(refinement),elapsed_ms}),
        };
        // Gold is consulted only after decoding/readout and outside inference timing.
        let mentions=supplied.as_deref();
        let gold_likelihood=if let Some(example)=request.gold {
            let diagnostic_started=Instant::now();
            let reads=dre_core::profile::host_readback_counts();
            let profile=dre_core::profile::component("extract_gold_measurement",||self.device.clone());
            let fusion=dre_core::profile::component_profile_enabled().then(dre_core::profile::fusion_counts);
            let first=first_gold.as_ref().ok_or_else(||output("a completed readout has its first gold call".into()))?;
            let terminal=terminal_gold.as_ref().ok_or_else(||output("a completed readout has its terminal gold call".into()))?;
            let anchor=settled.as_ref().and_then(|(_,gold)|gold.as_ref());
            let new_run=|(_,frame,row):&GoldStep| GoldLikelihoodRun::new(&self.config,example,&frame.0.context,*row).map_err(output);
            let measure=|run:&mut GoldLikelihoodRun,(call,frame,row):&GoldStep|{
                run.measure_paired_with_actual_condition(None,*call,&frame.0,&frame.1,*row,mentions,true).map_err(output)
            };
            let mut initial=new_run(first)?;
            if first.0!=terminal.0 {measure(&mut initial,first)?;}
            let mut shifted=if let Some(anchor)=anchor.filter(|anchor|anchor.0!=first.0) {
                let mut run=new_run(anchor)?;
                if anchor.0!=terminal.0 {measure(&mut run,anchor)?;}
                Some(run)
            } else {None};
            let (call,frame,row)=terminal;
            initial.measure_paired_with_actual_condition(shifted.as_mut(),*call,&frame.0,&frame.1,*row,mentions,true).map_err(output)?;
            self.device.sync().map_err(|error|output(format!("gold diagnostic synchronization: {error:?}")))?;
            let mut queries=initial.queries;
            if let Some(run)=&shifted {
                queries.calls+=run.queries.calls;
                queries.conditioning+=run.queries.conditioning;
                queries.slot_queries+=run.queries.slot_queries;
                queries.score_evaluations+=run.queries.score_evaluations;
                queries.reveal_queries+=run.queries.reveal_queries;
            }
            let mut result=initial.finish();
            // The growth-free and terminal calls can share a frame and still form a pair.
            result.settled_calls=match (anchor,shifted) {
                (Some(_),Some(run))=>paired_gold_calls(run.finish().calls),
                (Some(_),None)=>paired_gold_calls(result.calls.clone()),
                (None,_)=>Vec::new(),
            };
            drop(profile);
            result.elapsed_ms=diagnostic_started.elapsed().as_secs_f64()*1000.0;
            // H099 part B: the measurement's cost per document (it runs after decoding, outside the deadline),
            // with the tensor operations the fusion server registered and the blocks it ran.
            if dre_core::profile::component_profile_enabled() {
                let reads=dre_core::profile::host_readback_counts().since(reads);
                let fusion=dre_core::profile::fusion_counts().since(fusion.unwrap_or_default());
                eprintln!("{}",serde_json::json!({"kind":"gold_measurement","document":request.id,
                    "labelled_facts":result.labelled_facts,"queries":queries,"host_reads":reads.calls,
                    "host_read_seconds":reads.seconds,"operations":fusion.operations,"blocks":fusion.blocks,
                    "seconds":result.elapsed_ms/1000.0}));
            }
            Some(result)
        }else{None};
        let settled=settled.map(|(readout,_)|readout);
        let first=first.expect("a completed readout has a first");
        let readouts=if first.step==legal.readout.step {vec![legal.readout]}else{vec![first,legal.readout]};
        Ok((Extraction{output:legal.output,step_checks,slots:legal.slots,input_ids:frozen_ids,mode:request.mode,
            output_diagnostics:legal.output_diagnostics,diagnostics:legal.diagnostics,refinement,step_readouts:readouts,
            settled_readout:settled,termination,elapsed_ms},gold_likelihood))
    }
    /// Link the candidate mentions before taking each trajectory's set of directed facts.
    fn pool(&self,source:&SourceText,frame:&DocumentFrame,boundaries:&[usize],
        documents:&[(&[[usize;CHAIN_FIELDS]],&[f32])],ontology:&PreparedExtractionOntology<'_>,
        provided:Option<&[EntityMentions]>,link_cache:&mut EntityLinkCache)->Result<Pooled,ExtractError> {
        let mut mentions=BTreeSet::new();
        let mut samples=Vec::with_capacity(documents.len());let mut diagnostics=OutputDiagnostics::default();
        for &(document,scores) in documents {
            if document.len()!=scores.len(){return Err(ExtractError::Output("readout draws and circuit scores differ".into()));}
            let (raw,invalid)=raw_facts(document,boundaries,ontology.no_relation);
            diagnostics.boundary_no_answer+=invalid;
            let mut sample=Vec::new();
            for (subject,relation,object,query) in raw {
                let fact=FinalFact{query,subject,object,relation,probability:scores[query]};
                if !terminal::valid_fact(source,&fact,&ontology.labels,&ontology.allowed,ontology.no_relation) {diagnostics.boundary_no_answer+=1;continue;}
                mentions.extend([subject,object]);
                sample.push(fact);
            }
            samples.push(sample);
        }
        let mentions=mentions.into_iter().collect::<Vec<_>>();
        if provided.is_none() && mentions.len()>1 {
            self.prepare_link_cache(source,frame,&mentions,link_cache)?;
        }
        let (groups,_)=Self::link_final(&mentions,provided,link_cache,false)?;
        let (inventory,law)=terminal::pool_linked(samples,&mentions,&groups,diagnostics);
        Ok(Pooled{inventory,law})
    }
}

/// Pooled canonical facts with the size joint of the trajectories' samples.
struct Pooled {inventory:Inventory,law:decision::SizeJoint}

struct LegalReadout {
    output:ExtractionOutput,slots:Vec<SlotReport>,diagnostics:Option<ExtractionDiagnostics>,
    output_diagnostics:OutputDiagnostics,readout:StepReadout,
}

impl Extractor {
    /// `boundaries`: the document's raw boundaries; `queries`: its widest trajectory's slots.
    #[allow(clippy::too_many_arguments)]
    fn legal_readout(&self,id:&str,source:&SourceText,frame:&DocumentFrame,boundaries:&[usize],queries:usize,
        documents:&[(&[[usize;CHAIN_FIELDS]],&[f32])],ontology:&PreparedExtractionOntology<'_>,
        provided:Option<&[EntityMentions]>,facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,
        link_cache:&mut EntityLinkCache,call:usize)->Result<LegalReadout,ExtractError>{
        let pooled=self.pool(source,frame,boundaries,documents,ontology,provided,link_cache)?;
        let (selection,legal)=self.project(&pooled,provided,facts,&ontology.solver,link_cache)?;
        let mut readout=step_readout(call,&pooled,&selection,&legal,&ontology.labels);
        let emitted_facts=pooled.inventory.facts.iter().zip(&selection.chosen).filter(|(_,chosen)|**chosen)
            .map(|(fact,_)|fact.clone()).collect::<Vec<_>>();
        if dre_core::profile::component_profile_enabled() {
            // The answer's own expected F1 at this call (the pooled readout's decision), beside F*; every
            // pooled fact with its trajectory frequency, legality and whether it was emitted.
            let pooled_list=pooled.inventory.facts.iter().zip(&legal).zip(&selection.chosen).map(|((fact,&legal),&chosen)|
                serde_json::json!([[fact.subject.0,fact.subject.1],ontology.labels[fact.relation],[fact.object.0,fact.object.1],fact.probability,legal,chosen])).collect::<Vec<_>>();
            eprintln!("{}",serde_json::json!({"kind":"extract_readout","call":call-1,"document":id,
                "expected_f1":selection.decision.expected_f1,"answer_facts":emitted_facts.len(),"pooled_facts":pooled.inventory.facts.len(),
                "pooled":pooled_list}));
        }
        let inventory=terminal::inventory(emitted_facts,pooled.inventory.diagnostics);
        let (groups,same_entity_links)=Self::link_final(&inventory.mentions,provided,link_cache,self.capture_diagnostics)?;
        let (mut output,reports)=terminal::output(id,source,&ontology.labels,&inventory,&groups,&vec![true;inventory.facts.len()],provided)?;
        let fallback=selection.components.iter().any(|component|component.status!=dre_relations::factor_constraints::ComponentStatus::Exact);
        let report=dre_relations::factor_constraints::ConstraintReport{namespace:ontology.identity.clone(),fallback,components:selection.components.clone()};
        output.constraints=crate::guidance::output_constraints(&[crate::guidance::DocumentConstraintReport{row:0,document:0,report}]);
        let repaired=selection.repaired.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(index)).collect::<Vec<_>>();
        let mut output_diagnostics=inventory.diagnostics;
        output_diagnostics.queries=queries as u64;
        output_diagnostics.hard_repaired=repaired.len() as u64;
        let all=&pooled.inventory.facts;
        let diagnostics=self.capture_diagnostics.then(||ExtractionDiagnostics{same_entity_links,mention_groups:groups,
            hard_repaired_queries:repaired.iter().map(|&index|all[index].query).collect::<BTreeSet<_>>().into_iter().collect(),
            retained_candidates:RetainedCandidateDiagnostics{
                facts:all.iter().zip(&legal).map(|(fact,&legal)|RetainedFactDiagnostic{query:fact.query,
                    subject:[fact.subject.0,fact.subject.1],relation:fact.relation,object:[fact.object.0,fact.object.1],
                    score:fact.probability,legal}).collect(),
                decided:selection.decided.clone(),expected_f1:selection.decision.expected_f1,chosen:selection.chosen.clone(),
            }});
        readout.predictions=output.relations.iter().map(|fact|[fact.subject_entity_id.clone(),fact.predicate_id.clone(),fact.object_entity_id.clone()]).collect();
        Ok(LegalReadout{output,slots:reports,diagnostics,output_diagnostics,readout})
    }
}

fn paired_gold_calls(mut calls:Vec<GoldCall>)->Vec<GoldCall>{
    if let [call]=calls.as_slice() {calls.push(call.clone());}
    calls
}

/// Every pooled fact of a readout with its trajectory frequency and whether it was emitted.
fn step_readout(step:usize,pooled:&Pooled,selection:&selection::Selection,legal:&[bool],labels:&[String])->StepReadout {
    let facts=&pooled.inventory.facts;
    let readout=facts.iter().zip(legal).zip(&selection.chosen).filter(|((_,legal),_)|**legal).map(|((fact,_),&emitted)|StepFact{
        query:fact.query,subject_span:ByteSpan::new(fact.subject.0,fact.subject.1).ok(),object_span:ByteSpan::new(fact.object.0,fact.object.1).ok(),
        predicate_id:labels[fact.relation].clone(),emitted,fact_probability:f64::from(fact.probability)}).collect();
    let mentions=facts.iter().zip(&selection.chosen).filter(|(_,chosen)|**chosen)
        .flat_map(|(fact,_)|[fact.subject,fact.object]).collect::<BTreeSet<_>>().into_iter()
        .filter_map(|(start,end)|ByteSpan::new(start,end).ok()).collect();
    StepReadout{step,facts:readout,mentions,chosen_size:selection.decision.chosen.len(),expected_f1:selection.decision.expected_f1,
        completed_ms:0.0,predictions:Vec::new()}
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

/// Per row (its owners): the soft-mask strength λ and the soft mask's entropy of every hidden
/// field with a soft mask at one call (S1 Eq.(3)), summed per family: whether the graded inputs
/// sharpen as fields are revealed. One device read for every row.
fn soft_mask_statistics(step:&TripletStep,state:&MaskedState,rows:&[std::ops::Range<usize>])->Result<Vec<SoftMaskStatistics>,ExtractError> {
    let (Some(strength),Some(mask))=(step.soft_mask_strength.as_ref(),state.soft_mask()) else {return Ok(vec![SoftMaskStatistics::default();rows.len()]);};
    let owners=state.owners()*5;
    let values=Tensor::cat(vec![strength.clone().inner().reshape([owners]),mask.entropy.clone().inner().reshape([owners])],0)
        .to_data().try_to_vec_as::<f32>().map_err(|error|ExtractError::Output(error.to_string()))?;
    let (strength,entropy)=values.split_at(owners);
    Ok(rows.iter().map(|range|{
        let mut statistics=SoftMaskStatistics::default();
        for owner in range.clone() {
            for field in 0..CHAIN_FIELDS {
                if !mask.present[owner][field] || state.revealed_indices()[owner][field].or(state.supplied_indices()[owner][field]).is_some() {continue;}
                let (lambda,entropy)=(f64::from(strength[owner*5+field]),f64::from(entropy[owner*5+field]));
                let family=if field==0 {&mut statistics.relation} else {&mut statistics.endpoint};
                family.fields+=1;family.strength_sum+=lambda;family.entropy_sum+=entropy;
            }
        }
        statistics
    }).collect())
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

#[derive(Clone, Copy, PartialEq)]
struct MentionMerge {
    gain: f64,
    left: usize,
    right: usize,
}

impl Eq for MentionMerge {}
impl Ord for MentionMerge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain.total_cmp(&other.gain).then_with(|| (other.left, other.right).cmp(&(self.left, self.right)))
    }
}
impl PartialOrd for MentionMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

fn mention_pair_index(a: usize, b: usize) -> usize {
    let high = a.max(b);
    high * (high - 1) / 2 + a.min(b)
}

/// H153: merge the pair with the largest positive reduction in expected disagreements.
/// Mentions arrive in byte order. A cluster's first mention remains its key after merging.
fn cluster_mentions(mentions: usize, mut gains: Vec<f64>) -> Vec<usize> {
    let mut candidates = BinaryHeap::from((1..mentions).flat_map(|right| (0..right).map(move |left| (left, right)))
        .filter_map(|(left, right)| {
            let gain = gains[mention_pair_index(left, right)];
            (gain > 0.0).then_some(MentionMerge { gain, left, right })
        }).collect::<Vec<_>>());
    let mut parent = (0..mentions).collect::<Vec<_>>();
    while let Some(MentionMerge { gain, left, right }) = candidates.pop() {
        if parent[left] != left || parent[right] != right || gains[mention_pair_index(left, right)] != gain {
            continue;
        }
        parent[right] = left;
        for other in 0..mentions {
            if other == left || parent[other] != other { continue; }
            let kept = mention_pair_index(left, other);
            let gain = gains[kept] + gains[mention_pair_index(right, other)];
            gains[kept] = gain;
            if gain > 0.0 {
                candidates.push(MentionMerge { gain, left: left.min(other), right: left.max(other) });
            }
        }
    }
    // Every merged key points to a smaller key. Assign the group IDs in one ordered pass.
    let mut groups = Vec::with_capacity(mentions);
    let mut group_count = 0;
    for (mention, root) in parent.into_iter().enumerate() {
        let group = if root == mention {
            let next = group_count;
            group_count += 1;
            next
        } else { groups[root] };
        groups.push(group);
    }
    groups
}

impl Extractor {
    pub fn report<'a>(&self,raw:&[u8],extraction:&'a Extraction)->ExtractionReport<'a>{
        ExtractionReport{source_sha256:dre_text::source::sha256_hex(&sha256(raw)),token_count:extraction.input_ids.len(),
            refinement_steps:extraction.step_checks.len(),step_checks:&extraction.step_checks,slots:&extraction.slots,mode:extraction.mode,
            calibration_status:&extraction.output.calibration_status,output_diagnostics:extraction.output_diagnostics,
            refinement:extraction.refinement.report(),learned_heads:extraction.diagnostics.as_ref(),
            call_readouts:&extraction.step_readouts,termination:extraction.termination,elapsed_ms:extraction.elapsed_ms}
    }
    /// Score only missing edges of the pooled mention graph. Identity trials read the cache.
    fn prepare_link_cache(&self,source:&SourceText,frame:&DocumentFrame,spans:&[(usize,usize)],
        cache:&mut EntityLinkCache)->Result<(),ExtractError>{
        let mut missing=BTreeSet::new();
        for &span in spans.iter().filter(|span|!cache.active.contains(*span)) {
            for &other in spans {
                if span==other{continue;}
                let pair=if span<other{(span,other)}else{(other,span)};
                if !cache.probabilities.contains_key(&pair){missing.insert(pair);}
            }
        }
        if !missing.is_empty(){
            let indices=spans.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
            let pairs=missing.iter().map(|&(a,b)|(indices[&a],indices[&b])).collect::<Vec<_>>();
            let input=final_link_mentions(source,&frame.offsets,spans)?;
            let linker=&self.model.same_entity_linker;
            let prepared=linker.prepare_mentions(frame.h_final.clone(),&input,None);
            let probabilities=burn::tensor::activation::sigmoid(linker.score_prepared(&prepared,&pairs))
                .to_data().try_to_vec_as::<f32>().map_err(|e|ExtractError::Output(e.to_string()))?;
            if probabilities.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p)) {
                return Err(ExtractError::Output("nonfinite or out-of-domain learned link probability".into()));
            }
            for (pair,p) in missing.into_iter().zip(probabilities){
                cache.probabilities.insert(pair,p);
            }
        }
        cache.active=spans.iter().copied().collect();
        Ok(())
    }
    /// Group the current induced graph from cached scores, both for legality and for output.
    fn link_final(spans:&[(usize,usize)],supplied:Option<&[EntityMentions]>,cache:&EntityLinkCache,
        capture:bool)->Result<(Vec<usize>,Vec<(usize,usize,f32)>),ExtractError>{
        if let Some(entities)=supplied {
            let provided:BTreeMap<_,_>=entities.iter().enumerate().flat_map(|(index,entity)|
                entity.mentions.iter().map(move |span|((span.start_byte,span.end_byte),index))).collect();
            let groups=spans.iter().map(|span|provided.get(span).copied()
                .ok_or_else(||ExtractError::Output("hard supplied evidence emitted an unsupplied endpoint".into()))).collect::<Result<_,_>>()?;
            return Ok((groups,Vec::new()));
        }
        debug_assert!(spans.windows(2).all(|pair|pair[0]<pair[1]));
        let mut gains=Vec::with_capacity(spans.len()*spans.len().saturating_sub(1)/2);
        let mut links=Vec::new();
        for (right,&b) in spans.iter().enumerate() {
            for (left,&a) in spans[..right].iter().enumerate() {
                let &p=cache.probabilities.get(&(a,b))
                    .ok_or_else(||ExtractError::Output("missing entity link probability for selected mentions".into()))?;
                gains.push(2.0*f64::from(p)-1.0);
                if capture {links.push((left,right,p));}
            }
        }
        if capture {links.sort_unstable_by_key(|&(left,right,_)|(left,right));}
        Ok((cluster_mentions(spans.len(),gains),links))
    }
    /// Unary ontology legality of every pooled fact and the output choice under the document
    /// rules (`selection::select`) over the pooled samples' size joint.
    #[allow(clippy::too_many_arguments)]
    fn project(&self,pooled:&Pooled,
        provided:Option<&[EntityMentions]>,supplied_facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,
        solver:&dre_relations::factor_constraints::ConstraintSolver,link_cache:&mut EntityLinkCache)->Result<(selection::Selection,Vec<bool>),ExtractError>{
        use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance,SolverLimits};
        let inventory=&pooled.inventory;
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
        // Unobserved aliases can connect any proposed endpoints: proposed mode is one component.
        let keys=slots.iter().map(|slot|if provided.is_some()&&slot.subject<entities.len()&&slot.object<entities.len(){
            vec![entity_keys[slot.subject],entity_keys[slot.object]]}else{vec![0]}).collect::<Vec<_>>();
        let limits=SolverLimits{max_component_slots:self.config.guidance.max_component_slots,
            max_assignments:self.config.guidance.max_assignments,max_total_assignments:self.config.guidance.max_total_assignments.unwrap_or(usize::MAX)};
        let active_entities=(0..2*inventory.facts.len()).map(|i|unknown(format!("mention_{i}"))).collect::<Vec<_>>();
        let provided_identity=(0..entities.len()).collect::<Vec<_>>();
        let selection=selection::select(&pooled.law,&legal,&keys,limits,|selected|{
            let mentions=selected.iter().flat_map(|&i|inventory.endpoints[i]).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
            let mention_indices=mentions.iter().enumerate().map(|(local,&global)|(global,local)).collect::<BTreeMap<_,_>>();
            let spans=mentions.iter().map(|&i|inventory.mentions[i]).collect::<Vec<_>>();
            let endpoints=selected.iter().map(|&i|inventory.endpoints[i].map(|global|mention_indices[&global])).collect::<Vec<_>>();
            let (groups,_)=Self::link_final(&spans,provided,link_cache,false)?;
            let identity=if provided.is_some(){provided_identity.as_slice()}else{groups.as_slice()};
            let active_slots=endpoints.iter().map(|ends|ConstraintSlot{
                subject:if provided.is_some(){groups[ends[0]]}else{ends[0]},
                object:if provided.is_some(){groups[ends[1]]}else{ends[1]}}).collect::<Vec<_>>();
            let labels=selected.iter().map(|&i|inventory.facts[i].relation).collect::<Vec<_>>();
            let mut facts=BTreeSet::new();
            if endpoints.iter().zip(&labels).any(|(ends,&label)|!facts.insert((groups[ends[0]],label,groups[ends[1]]))) {
                return Ok(false);
            }
            let entity_facts=if provided.is_some(){entities.as_slice()}else{&active_entities[..spans.len()]};
            solver.validate_assignments(&active_slots,entity_facts,identity,&labels).map_err(ExtractError::Output)
        })?;
        Ok((selection,legal))
    }
}
