//! Source-anchored extraction with slots born during diffusion (H070).
//!
//! Each call freezes its normalized count law and content uncertainty before opening slots.
//! The second pass draws one normalized joint over just the materialized slots. EMPTY closes
//! only its own slot, and every unsupplied field remains revisable until the document ends.
//! First and terminal legal readouts include pooling, constraint projection and entity linking.
//! The source encoding is immutable; gold diagnostics never participate in decoding.
use std::{collections::{BTreeMap,BTreeSet},fmt,path::Path,time::Instant};
use burn::prelude::*;
use rand::{Rng,SeedableRng,rngs::StdRng};
use dre_core::{BatchLayout,DocumentLayout,gpu_device};
use dre_relations::{SourcePointerContext,SlotPlan};
use dre_relations::chain_circuit::{CHAIN_FIELDS,ChainEvidence,ChainSample,ChainUniforms,ConditionPass,DocumentSample,FieldEvidence,FieldRef,HeldRows,RELATION};
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::PointerEndpoint;
use dre_relations::triplet_head::{CountPriorInput,TripletStep};
use dre_relations::slot_born::{MissingCountLaw,OpeningKind,SlotBirthPlan,opening_decision,slot_birth_plan};
use dre_relations::same_entity::{LinkMention,PreparedLinkMentions};
use dre_text::{ByteSpan,ExtractionOutput,Ontology,SentencePieceTokenizer,SourceText};
use dre_text::source::sha256;
use serde::{Deserialize,Serialize};
use crate::{config::RelationExtractorConfig,model::RelationExtractor,text::TokenizedSource};
use crate::reverse::{CallLaw,CallReport,Condition,FieldValue,TrajectoryState,reverse_call};
use crate::train::checkpoint_bundle::{BundleError,BundleManifest,load_bundle};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldLikelihoodRun};
mod steps;
mod terminal;
mod selection;
mod decision;
pub use steps::{RefinementDiagnostics,SoftMaskFamily,SoftMaskStatistics,StepReadout,StepFact,StepStatistics};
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
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize)]
#[serde(rename_all="snake_case")]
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
    pub termination:ExtractionExit,pub elapsed_ms:f64,
}
impl Extraction {
    fn charge_preparation(&mut self,milliseconds:f64){
        self.elapsed_ms+=milliseconds;
        for readout in &mut self.step_readouts {readout.completed_ms+=milliseconds;}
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
    pub config:RelationExtractorConfig,pub model:RelationExtractor,pub tokenizer:SentencePieceTokenizer,pub ontology:Ontology,
    pub manifest:Option<BundleManifest>,pub entity_facts:Option<Vec<dre_relations::factor_constraints::EntityFacts>>,
    pub capture_diagnostics:bool,pub output_schema:Option<String>,pub(crate) device:Device,
}
#[derive(Default)]
struct EntityLinkCache {
    probabilities:BTreeMap<((usize,usize),(usize,usize)),f32>,
    positive:BTreeMap<(usize,usize),Vec<(usize,usize)>>,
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
    fn new(context:&SourcePointerContext,entities:&[EntityMentions])->Result<Self,ExtractError> {
        let mut mentions=BTreeSet::new();
        for entity in entities {for span in &entity.mentions {
            let representations=context.span_endpoints(0,0,span.start_byte,span.end_byte);
            if representations.is_empty(){return Err(ExtractError::Entity(format!("supplied mention {}..{} has no exact token/byte representation",span.start_byte,span.end_byte)));}
            mentions.extend(representations);
        }}
        let mentions=mentions.into_iter().collect::<Vec<_>>();
        Ok(Self{mentions})
    }
}

/// One call's circuit for one trajectory's document (`reverse::CallLaw` over `ChainCall`). Values
/// are canonical: relations by index; endpoints by their canonical boundary (or NONE), completed
/// from a drawn token by the byte inside it, drawn from this call's byte conditional; supplied
/// mentions restrict each role's (start, end) pair to one supplied mention. `pass` is the call's
/// pass under the last condition asked: the draw, the scores and the dependence read one pass
/// while their condition is the same (a re-mask changes the dependence's condition).
struct ChainLaw<'a> {
    step:&'a TripletStep,reference:&'a FieldReference,slots:&'a [usize],
    supplied:Option<&'a SuppliedMentions>,supplied_endpoints:Option<&'a [[PointerEndpoint;2]]>,held:&'a HeldRows,rng:&'a mut StdRng,
    values:BTreeMap<FieldRef,usize>,pass:Option<(Condition,ConditionPass)>,
}
impl ChainLaw<'_> {
    fn owner(&self,position:usize)->usize {self.slots[position]}
    /// A profiled part of the call (`DRE_COMPONENT_PROFILE=1`).
    fn phase(&self,name:&'static str)->Option<dre_core::profile::ComponentProfile> {
        dre_core::profile::component(name,||self.step.hidden.device())
    }
    fn pass(&mut self,condition:&Condition)->&ConditionPass {
        if self.pass.as_ref().is_none_or(|(key,_)|key!=condition) {
            let _phase=self.phase("extract_call_pass");
            let pass=self.step.call.condition_pass(&[self.evidence(condition)]);
            self.pass=Some((condition.clone(),pass));
        }
        &self.pass.as_ref().expect("the pass was just set").1
    }
    fn evidence(&self,condition:&Condition)->ChainEvidence {
        let mut evidence=ChainEvidence::hidden(self.slots.len());
        for (&field,&value) in &condition.values {
            let owner=self.owner(field.slot);
            evidence.fields[field.slot][field.field]=if field.field==RELATION {
                FieldEvidence::Values(vec![value])
            }else if value==self.reference.none_index(owner) {
                FieldEvidence::Values(vec![self.step.context.none])
            }else {
                FieldEvidence::EndpointValues(self.reference.aliases(owner,value).to_vec())
            };
        }
        for &slot in &condition.empty_slots {
            evidence.fields[slot][RELATION]=FieldEvidence::Values(vec![self.step.no_relation]);
        }
        for &field in &condition.inactive_endpoints {
            evidence.fields[field.slot][field.field]=FieldEvidence::Values(vec![self.step.context.none+1]);
        }
        evidence.supplied_endpoint_mentions=self.supplied_endpoints.map(<[_]>::to_vec);
        evidence
    }
    fn sample(draw:&DocumentSample)->ChainSample {ChainSample{documents:vec![draw.clone()]}}
    /// Draw the boundaries of the drawn endpoint tokens: one draw per role and slot (a pair of
    /// boundaries) among the candidates consistent with the revealed values, weighted by the byte
    /// conditionals of this call at its temperature, P(b | t)^{1/γ} normalised.
    fn complete(&mut self,draw:&DocumentSample,condition:&Condition)->Result<(),String> {
        self.values.clear();
        let none=self.step.context.none;
        // (position, role, candidate boundary pairs as (field, token, byte) per endpoint).
        let mut choices=Vec::new();let mut points=Vec::new();
        for (position,fact) in draw.facts.iter().enumerate() {
            if fact[RELATION]==self.step.no_relation {
                self.values.insert(FieldRef{slot:position,field:RELATION},self.step.no_relation);
                for field in 1..CHAIN_FIELDS {
                    self.values.insert(FieldRef{slot:position,field},self.reference.inactive_index(self.owner(position)));
                }
                continue;
            }
            let owner=self.owner(position);
            self.values.insert(FieldRef{slot:position,field:RELATION},fact[RELATION]);
            for role in 0..2 {
                let fields=[1+2*role,2+2*role];
                let fixed=fields.map(|field|condition.values.get(&FieldRef{slot:position,field}).copied());
                let tokens=fields.map(|field|fact[field]);
                let candidates:Vec<[Option<PointerEndpoint>;2]>=match self.supplied {
                    Some(supplied)=>supplied.mentions.iter().filter(|mention|mention[0].token==tokens[0]&&mention[1].token==tokens[1])
                        .map(|mention|[Some(mention[0]),Some(mention[1])]).collect(),
                    None=>{
                        let options=|token:usize|->Vec<Option<PointerEndpoint>> {
                            if token==none {vec![None]} else {
                                self.reference.legal_pairs(owner).iter().filter(|pair|pair.token==token).map(|&pair|Some(pair)).collect()
                            }
                        };
                        let (starts,ends)=(options(tokens[0]),options(tokens[1]));
                        starts.iter().flat_map(|&start|ends.iter().map(move |&end|[start,end])).collect()
                    },
                };
                let canonical=|endpoint:Option<PointerEndpoint>|match endpoint {
                    None=>Some(self.reference.none_index(owner)),
                    Some(endpoint)=>self.reference.canonical_index(owner,endpoint),
                };
                let candidates=candidates.into_iter().filter_map(|pair|{
                    let values=[canonical(pair[0])?,canonical(pair[1])?];
                    (0..2).all(|k|fixed[k].is_none_or(|value|value==values[k])).then_some((pair,values))
                }).collect::<Vec<_>>();
                if candidates.is_empty() {
                    return Err(format!("slot {position} role {role}: the drawn tokens have no boundary consistent with the revealed values"));
                }
                let first=points.len();
                for (pair,_) in &candidates {for (k,endpoint) in pair.iter().enumerate() {
                    if let Some(endpoint)=endpoint {points.push([fields[k]-1,owner,endpoint.token,endpoint.byte_offset]);}
                }}
                choices.push((position,fields,candidates,first));
            }
        }
        let log=if points.is_empty() {Vec::new()} else {
            self.step.byte_log_probs(&points).inner().into_data().convert::<f64>().to_vec::<f64>().map_err(|error|format!("{error:?}"))?
        };
        for (position,fields,candidates,first) in choices {
            let mut at=first;
            let weights=candidates.iter().map(|(pair,_)|{
                let mut weight=0.0;
                for endpoint in pair.iter().flatten() {let _=endpoint;weight+=log[at];at+=1;}
                weight
            }).collect::<Vec<_>>();
            // P(b|t)^{1/γ} normalised: with the byte sums in the token leaf, the drawn (token, byte)
            // follows the tempered joint (ψ(t)·P(b|t))^{1/γ} (S2 §5).
            let law=dre_relations::chain_circuit::tempered_law(&weights,self.step.call.temperature());
            let mut u=self.rng.random::<f64>();
            let chosen=law.iter().position(|&p|{u-=p;u<0.0}).unwrap_or(law.len()-1);
            for (k,&field) in fields.iter().enumerate() {self.values.insert(FieldRef{slot:position,field},candidates[chosen].1[k]);}
        }
        Ok(())
    }
}
impl CallLaw for ChainLaw<'_> {
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String> {
        let length=ChainUniforms::per_document(self.slots.len());
        let uniforms=ChainUniforms{documents:vec![(0..length).map(|_|self.rng.random::<f64>()).collect()]};
        let step=self.step;
        let pass=self.pass(condition);
        let draw_phase=dre_core::profile::component("extract_call_draw",||step.hidden.device());
        let mut sample=step.call.sample(pass,&uniforms);
        drop(draw_phase);
        let draw=sample.documents.pop().ok_or("the chain drew no document")?;
        let complete_phase=self.phase("extract_call_byte_completion");
        self.complete(&draw,condition)?;
        drop(complete_phase);
        Ok(draw)
    }
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue {
        if draw.facts[field.slot][RELATION]==self.step.no_relation {return FieldValue::Empty;}
        self.values.get(&field).map_or(FieldValue::Empty,|&value|FieldValue::Value(value))
    }
    fn scores(&mut self,condition:&Condition,draw:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        let _phase=self.phase("extract_call_scores");
        let (step,held)=(self.step,self.held);
        let scores=step.call.scores(self.pass(condition),&Self::sample(draw),held);
        let read=|table:&[Vec<[Option<f64>;CHAIN_FIELDS]>],field:FieldRef|table.first().and_then(|document|document.get(field.slot))
            .and_then(|fields|fields[field.field]).ok_or_else(||format!("no call score at slot {} field {}",field.slot,field.field));
        Ok((hidden.iter().map(|&field|read(&scores.confidence,field)).collect::<Result<_,_>>()?,
            revealed.iter().map(|&field|read(&scores.remask,field)).collect::<Result<_,_>>()?))
    }
    fn dependence(&mut self,condition:&Condition,draw:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {
        let _phase=self.phase("extract_call_dependence");
        let step=self.step;
        step.call.dependence(self.pass(condition),&Self::sample(draw),&[candidates.to_vec()]).pop()
            .ok_or_else(||"no dependence scores".into())
    }
}

/// A completed document of canonical values as raw facts: (subject span, relation, object span,
/// first slot); slots whose endpoints are not source boundaries are counted, not returned.
fn raw_facts(document:&[[usize;CHAIN_FIELDS]],reference:&FieldReference,slots:&[usize],no_relation:usize)
    ->(Vec<((usize,usize),usize,(usize,usize),usize)>,u64) {
    let mut facts=Vec::new();let mut invalid=0;
    for (position,fact) in document.iter().enumerate() {
        if fact[RELATION]==no_relation {continue;}
        let owner=slots[position];let boundaries=reference.boundaries(owner);
        let span=|start:usize,end:usize|Some((*boundaries.get(start)?,*boundaries.get(end)?));
        match (span(fact[1],fact[2]),span(fact[3],fact[4])) {
            (Some(subject),Some(object)) if fact[RELATION]!=no_relation=>facts.push((subject,fact[RELATION],object,position)),
            _=>invalid+=1,
        }
    }
    (facts,invalid)
}

/// One immutable source encoding, independent of the number of materialized slots.
struct DocumentFrame {
    tokenized:TokenizedSource,offsets:Vec<(usize,usize)>,h_final:Tensor<3>,source_context:SourcePointerContext,
    layout:DocumentLayout,cache:dre_relations::triplet_head::TripletSourceCache,
}
/// A call's legal materialized slots in creation order. A zero-slot document is real, not padding.
struct SlotFrame {plan:SlotPlan,context:SourcePointerContext,domains:RelationDomains,slots:dre_relations::SlotTensors,reference:FieldReference}

struct ExtractionTrajectory {
    host:TrajectoryState,state:MaskedState,level:f64,key:u64,rng:StdRng,
    draw:Option<Vec<[usize;CHAIN_FIELDS]>>,exit:Option<ExtractionExit>,
}
impl Extractor {
    fn document_frame(&self,source:&SourceText)->Result<DocumentFrame,ExtractError> {
        let output=|error:String|ExtractError::Output(error);
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|e|ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(tokenized.ids().iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),&self.device);
        let encoded=self.model.encode(&input_ids,&layout);
        let prior=self.model.prepare_source_prior(encoded.h_final.clone(),&layout);
        let source_plan=SlotPlan::queries(&layout.host,&[vec![1]]).map_err(|e|ExtractError::Output(e.to_string()))?;
        let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
        let docs=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}];
        let source_context=SourcePointerContext::new(&source_plan,encoded.h_final.clone(),&docs,self.model.denoiser.pointer_head.none.val()).map_err(output)?;
        let mut cache=self.model.denoiser.prepare(encoded.h_early,encoded.h_final.clone(),&layout);
        cache.token_priors=Some(self.model.source_token_priors(&prior,&layout));
        Ok(DocumentFrame{tokenized,offsets,h_final:encoded.h_final,source_context,layout:layout.host,cache})
    }
    /// Only creation-rank IDs that exist at this call; no fixed canvas or suffix.
    fn slot_frame(&self,frame:&DocumentFrame,ontology:&PreparedExtractionOntology<'_>,slots:usize)->Result<SlotFrame,ExtractError> {
        let output=|error:String|ExtractError::Output(error);
        let plan=SlotPlan::logical(&frame.layout,&[vec![(0..slots).collect()]]).map_err(|error|output(format!("{error:?}")))?;
        let context=frame.source_context.with_plan(&plan).map_err(output)?;
        let domains=RelationDomains::new(&plan,&[(0,0,ontology.allowed.clone())],ontology.labels.len(),ontology.no_relation,&self.device).map_err(output)?;
        let reference=FieldReference::new(&plan,&context).map_err(output)?;
        Ok(SlotFrame{slots:plan.tensors(&self.device),plan,context,domains,reference})
    }
}

/// One frozen pre-opening decision shared with detached training exposure. Count keys are
/// independent of the content-temperature stream and never consume labels.
pub(crate) fn pre_opening(step:&TripletStep,state:&MaskedState,level:f64,seed:u64,key:u64,call:usize)
    ->Result<dre_relations::slot_born::OpeningDecision,String>{
    Ok(opening_pressure(step,state,level,seed,key,call,None,false)?.0)
}

#[allow(clippy::too_many_arguments)]
fn opening_pressure(step:&TripletStep,state:&MaskedState,level:f64,seed:u64,key:u64,call:usize,
    total_prior:Option<&[f64]>,at_call_cap:bool)
    ->Result<(dre_relations::slot_born::OpeningDecision,Option<steps::OpeningTrace>),String>{
    let started=Instant::now();
    let distributions=step.missing_count_laws.as_ref().ok_or("pre-opening call has no normalized missing-count law")?;
    if distributions.len()!=1 {return Err("extraction pressure measures exactly one document".into());}
    let distribution=&distributions[0];
    let existing_slots=state.owners();
    let remaining=distribution.max_slots.checked_sub(existing_slots).ok_or("existing slots exceed memory limit")?;
    let logs=distribution.log_probabilities.clone().inner().into_data().try_to_vec_as::<f64>()
        .map_err(|error|format!("cannot read missing-count law: {error}"))?;
    let law=MissingCountLaw::from_log_masses(&logs,0,remaining,None)?;
    let count_uniforms=std::array::from_fn(|draw|f64::from(dre_relations::triplet::indexed_uniform(seed,key,call,0,draw,70)));
    let count_draws=missing_count_draws(&law,count_uniforms);
    let content_change=step.content_change(state)?;
    let decision=opening_decision(&law,distribution.n_hat,existing_slots,distribution.max_slots,level,count_draws,content_change)?;
    let trace=if let Some(total_prior)=total_prior {
        let prior=MissingCountLaw::from_log_masses(total_prior,distribution.n_hat,remaining,None)?;
        let prior_count_draws=missing_count_draws(&prior,count_uniforms);
        let baseline=opening_decision(&prior,distribution.n_hat,existing_slots,distribution.max_slots,level,prior_count_draws,content_change)?;
        let mut prior_births=slot_birth_plan(existing_slots,level,&baseline)?;
        let mut births=slot_birth_plan(existing_slots,level,&decision)?;
        if at_call_cap {prior_births=prior_births.at_call_cap(&baseline);births=births.at_call_cap(&decision);}
        Some(steps::OpeningTrace{trajectory:0,existing_slots,n_hat:distribution.n_hat,max_slots:distribution.max_slots,
            level,next_level:decision.next_level,content_change,expected_missing:decision.expected_missing,
            expected_f1:decision.expected_f1,probabilities:law.probabilities().to_vec(),prior_probabilities:prior.probabilities().to_vec(),
            count_draws,count_uniforms,represented_facts:Vec::new(),executed_openings:births.newborn_count,executed_next_level:births.next_level,
            openings:decision.openings,tail_cut:decision.tail_cut,at_call_cap,kind:format!("{:?}",decision.kind),
            prior_openings:baseline.openings,prior_next_level:baseline.next_level,prior_kind:format!("{:?}",baseline.kind),
            prior_expected_f1:baseline.expected_f1,prior_tail_cut:baseline.tail_cut,prior_count_draws,
            prior_executed_openings:prior_births.newborn_count,prior_executed_next_level:prior_births.next_level,
            elapsed_ms:started.elapsed().as_secs_f64()*1000.0})
    }else{None};
    Ok((decision,trace))
}

fn missing_count_draws(law:&MissingCountLaw,uniforms:[f64;4])->[usize;4] {
    uniforms.map(|uniform|{
        let mut cumulative=0.0;
        law.probabilities().iter().position(|&probability|{cumulative+=probability;uniform<cumulative})
            .unwrap_or(law.probabilities().len()-1)
    })
}

fn represented_facts(state:&MaskedState,reference:&FieldReference,labels:&[String],empty:usize)
    ->Vec<([usize;2],String,[usize;2])>{
    state.revealed_indices().iter().zip(state.supplied_indices()).enumerate().filter_map(|(owner,(revealed,supplied))|{
        let values=std::array::from_fn::<_,CHAIN_FIELDS,_>(|field|supplied[field].or(revealed[field]));
        let relation=values[RELATION]?;
        if relation==empty {return None;}
        let boundaries=reference.boundaries(owner);
        let mut point=[0;4];
        for field in 0..4 {point[field]=*boundaries.get(values[field+1]?)?;}
        (point[0]<point[1]&&point[2]<point[3]).then(||([point[0],point[1]],labels[relation].clone(),[point[2],point[3]]))
    }).collect()
}

/// Apply the same normalized content draw, canonical byte completion and revisable state update
/// in extraction and training's detached own-state exposure.
pub(crate) fn refinement_call(step:&TripletStep,state:&mut MaskedState,reference:&FieldReference,
    host:&mut TrajectoryState,births:&SlotBirthPlan,threshold:f64,rng:&mut StdRng)
    ->Result<(CallReport,Vec<[usize;CHAIN_FIELDS]>),String>{
    refinement_call_with_mentions(step,state,reference,host,births,threshold,rng,None)
}

#[allow(clippy::too_many_arguments)]
fn refinement_call_with_mentions(step:&TripletStep,state:&mut MaskedState,reference:&FieldReference,
    host:&mut TrajectoryState,births:&SlotBirthPlan,threshold:f64,rng:&mut StdRng,supplied:Option<&SuppliedMentions>)
    ->Result<(CallReport,Vec<[usize;CHAIN_FIELDS]>),String>{
    let document=step.call.documents().first().ok_or("the content call holds no document")?;
    if document.slots.len()!=host.slots {return Err("content call differs from materialized slots".into());}
    let held=state.held_rows(step);
    let mut reveal_rng=StdRng::seed_from_u64(rng.random());
    let mut law=ChainLaw{step,reference,slots:&document.slots,supplied,supplied_endpoints:state.supplied_endpoint_mentions(),
        held:&held,rng,values:BTreeMap::new(),pass:None};
    let evidence=law.evidence(&host.condition());
    #[cfg(test)]
    let report=if tests::RANDOM_MARKS.with(std::cell::Cell::get) {
        reverse_call(host,&mut tests::RandomMarks(&mut law),births,threshold,&mut reveal_rng)
    }else{reverse_call(host,&mut law,births,threshold,&mut reveal_rng)}?;
    #[cfg(not(test))]
    let report=reverse_call(host,&mut law,births,threshold,&mut reveal_rng)?;
    let drawn=(0..host.slots).map(|slot|std::array::from_fn(|field|law.values[&FieldRef{slot,field}])).collect();
    drop(law);
    if host.slots>0 {
        if !births.terminal&&!births.cap_terminal {
            let marginals=soft_mask_marginals(step,&evidence,reference)?;
            let left_out=remasked_marginals(step,&evidence,&report.remasked,&held,&document.slots,reference)?;
            state.record_call(step,&marginals,&left_out);
        }
        for field in &report.remasked {state.remask(document.slots[field.slot],field.field)?;}
        for &(field,value) in &report.committed {
            let owner=document.slots[field.slot];
            let value=match value {FieldValue::Value(value)=>value,FieldValue::Empty if field.field==RELATION=>step.no_relation,
                FieldValue::Empty=>reference.inactive_index(owner)};
            state.reveal(owner,field.field,value)?;
        }
    }
    Ok((report,drawn))
}


impl Extractor {
    pub fn from_bundle(dir:&Path)->Result<Self,ExtractError>{
        let device=gpu_device();let bundle=load_bundle(dir,&device).map_err(ExtractError::Bundle)?;
        let mut extractor=Self::new(bundle.config,bundle.model.valid(),bundle.tokenizer,device)?;
        extractor.manifest=Some(bundle.manifest);Ok(extractor)
    }
    pub fn new(config:RelationExtractorConfig,model:RelationExtractor,tokenizer:SentencePieceTokenizer,device:Device)->Result<Self,ExtractError>{
        config.ontology.validate_definitions().map_err(ExtractError::Output)?;
        crate::schema_domain::validate_schemas(&config).map_err(ExtractError::Output)?;
        let ontology=config.ontology.ontology().map_err(|e|ExtractError::Output(e.to_string()))?;
        Ok(Self{config,model:model.valid(),tokenizer,ontology,manifest:None,entity_facts:None,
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
        let (mut extraction,_)=self.extract_prepared(id,raw,provided,mode,facts,&ontology,relations,request,None)
            .map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);Ok(extraction)
    }
    /// Extract an ingested training example with explicit caller-supplied slot safety limit, while
    /// measuring the gold likelihood on its production calls.
    pub(crate) fn extract_with_gold_likelihood(&self,example:&ProductionExample,relations:&Tensor<2>,
        provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,limits:ExtractionLimits)
        ->Result<(Extraction,DocumentGoldLikelihood),ExtractError>{
        let started=Instant::now();limits.before_readout()?;
        let ontology=PreparedExtractionOntology::native(&self.config,&example.output_schema)?;
        let request=ExtractionRequest{source:&example.record.source,language:&example.record.language,limits};
        let preparation=started.elapsed().as_secs_f64()*1000.0;
        let (mut extraction,likelihood)=self.extract_prepared(&example.record.id,example.record.text.as_bytes(),provided,
            mode,facts,&ontology,relations,request,Some(example)).map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);
        Ok((extraction,likelihood.expect("gold likelihood was requested")))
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
        let (mut extraction,_)=self.extract_prepared(id,raw,provided,mode,self.entity_facts.as_deref(),&ontology,&relations,request,None)
            .map_err(|error|error.charge_preparation(preparation))?;
        extraction.charge_preparation(preparation);Ok(extraction)
    }
    #[allow(clippy::too_many_arguments)]
    fn extract_prepared(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,ontology:&PreparedExtractionOntology<'_>,
        relations:&Tensor<2>,request:ExtractionRequest<'_>,gold:Option<&ProductionExample>)->Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>{
        let started=Instant::now();
        let limits=request.limits;
        let expired=||limits.deadline.is_some_and(|deadline|Instant::now()>=deadline);
        limits.before_readout()?;
        if (mode==ExtractionMode::ProvidedEntities)!=provided.is_some(){return Err(ExtractError::Entity("provided mode requires mentions; proposed mode accepts source only".into()));}
        if facts.is_some()&&provided.is_none(){return Err(ExtractError::Entity("entity facts require provided entities".into()));}
        let source=SourceText::from_bytes(raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        validate_provided(&source,provided,facts)?;
        let snapshot=sha256(raw);
        let phase=|name:&'static str|dre_core::profile::component(name,||self.device.clone());
        let output=|error:String|ExtractError::Output(error);
        let prior=CountPriorInput::h070_document(0,0,request.source,request.language,raw.len(),limits.max_slots).map_err(output)?;
        let total_prior=prior.total_count_log_masses.iter().map(|&mass|f64::from(mass)).collect::<Vec<_>>();
        let frame={let _phase=phase("extract_encode");self.document_frame(&source)?};
        let frozen_ids=frame.tokenized.ids().to_vec();
        let supplied=provided.map(|entities|SuppliedMentions::new(&frame.source_context,entities)).transpose()?;
        let mut identity=id.as_bytes().to_vec();identity.extend_from_slice(&snapshot);identity.extend_from_slice(ontology.identity.as_bytes());
        let identity=sha256(&identity);
        let seed=self.config.train.sampling_seed;
        let temperature=self.config.guidance.decoding_temperature as f32;
        let threshold=self.config.guidance.dependence_threshold;
        let zero=self.slot_frame(&frame,ontology,0)?;
        let mut initial=MaskedState::hidden(&zero.plan,&zero.domains,&zero.reference,ontology.labels.len(),ontology.no_relation).map_err(output)?;
        initial.with_supplied_mentions(supplied.as_ref().map(|mentions|mentions.mentions.clone())).map_err(output)?;
        let host=TrajectoryState::new(BTreeMap::new()).map_err(output)?;
        let trajectories=self.config.guidance.readout_trajectories;
        if trajectories==0{return Err(output("extraction needs at least one trajectory".into()));}
        let mut runs=(0..trajectories).map(|trajectory|{
            let mut bytes=identity.to_vec();bytes.extend_from_slice(&(trajectory as u64).to_le_bytes());bytes.extend_from_slice(&seed.to_le_bytes());
            let key=u64::from_le_bytes(sha256(&bytes)[..8].try_into().expect("eight hash bytes"));
            ExtractionTrajectory{host:host.clone(),state:initial.clone(),level:1.0,
                key,rng:StdRng::seed_from_u64(key),draw:None,exit:None}
        }).collect::<Vec<_>>();
        let mut frames=BTreeMap::from([(0,zero)]);
        let mut refinement=RefinementDiagnostics{documents:1,steps:Vec::new()};
        let mut step_checks=Vec::new();
        let mut link_cache=EntityLinkCache::default();
        let mut completed=None;
        let mut first=None;
        let mut first_gold=None;
        let mut terminal_gold=None;
        let mut termination=ExtractionExit::CallCap;
        for call in 0..limits.max_calls {
            frames.retain(|slots,_|*slots==0||runs.iter().any(|run|run.host.slots==*slots));
            if expired(){termination=ExtractionExit::Deadline;break;}
            let mut statistics=StepStatistics{step:call+1,..Default::default()};
            let mut current_gold=None;
            for (trajectory,run) in runs.iter_mut().enumerate() {
                if run.exit.is_some(){continue;}
                if expired(){termination=ExtractionExit::Deadline;break;}
                let before=frames.get(&run.host.slots).expect("every materialized frame is retained");
                let prepass={let _phase=phase("extract_preopening_pass");
                    self.model.denoiser.step_with_count_inputs(&before.plan,&before.slots,&frame.cache,&before.context,
                        relations,&before.domains,&run.state,&before.reference,1.0,std::slice::from_ref(&prior)).map_err(output)?};
                let (decision,trace)=opening_pressure(&prepass,&run.state,run.level,seed,run.key,call,
                    Some(&total_prior),call+1==limits.max_calls).map_err(output)?;
                let mut trace=trace.expect("inference pressure capture was requested");
                trace.trajectory=trajectory;
                trace.represented_facts=represented_facts(&run.state,&before.reference,&ontology.labels,ontology.no_relation);
                let mut births=slot_birth_plan(run.host.slots,run.level,&decision).map_err(output)?;
                if call+1==limits.max_calls {births=births.at_call_cap(&decision);}
                trace.executed_openings=births.newborn_count;
                trace.executed_next_level=births.next_level;
                if run.host.slots>0 {
                    let evidence=run.state.to_chain_evidence(prepass.call.documents());
                    let marginals=prepass.call.canonical_field_marginals(&evidence,&before.reference).map_err(output)?;
                    run.state.set_soft_mask(prepass.soft_mask(&marginals,&before.reference));
                }
                run.host.append_births(&births).map_err(output)?;
                if let std::collections::btree_map::Entry::Vacant(entry)=frames.entry(run.host.slots) {
                    let _phase=phase("extract_slot_frame");
                    entry.insert(self.slot_frame(&frame,ontology,run.host.slots)?);
                }
                let slots=frames.get(&run.host.slots).expect("the slot frame was just inserted");
                if births.newborn_count>0 {run.state=run.state.expanded(&slots.plan,&slots.domains,&slots.reference).map_err(output)?;}
                let step={let _phase=phase("extract_content_pass");
                    self.model.denoiser.step(&slots.plan,&slots.slots,&frame.cache,&slots.context,relations,
                        &slots.domains,&run.state,&slots.reference,temperature).map_err(output)?};
                if trajectory==0&&gold.is_some(){current_gold=Some((call+1,step.clone(),run.state.clone()));}
                let soft=soft_mask_statistics(&step,&run.state)?;
                let (report,draw)={let _phase=phase("extract_refinement");
                    refinement_call_with_mentions(&step,&mut run.state,&slots.reference,&mut run.host,&births,threshold,
                        &mut run.rng,supplied.as_ref()).map_err(output)?};
                let drawn=draw.iter().filter(|fact|fact[RELATION]!=ontology.no_relation).count();
                run.draw=Some(draw);
                run.level=births.next_level;
                run.exit=if decision.kind==OpeningKind::NaturalStop {
                    Some(if run.host.slots==limits.max_slots {ExtractionExit::Capacity}else{ExtractionExit::NaturalStop})
                }else if decision.kind==OpeningKind::Capacity {Some(ExtractionExit::Capacity)}
                else if births.cap_terminal {Some(ExtractionExit::CallCap)}else{None};
                statistics.preopening_slots+=trace.existing_slots as u64;
                statistics.openings+=births.newborn_count as u64;
                // Both network passes are charged; newborns occur only in pass two.
                statistics.slot_calls+=(trace.existing_slots+run.host.slots) as u64;
                statistics.pressure.push(trace);
                statistics.add_call(&report,drawn);
                statistics.soft_mask.relation.fields+=soft.relation.fields;
                statistics.soft_mask.relation.strength_sum+=soft.relation.strength_sum;
                statistics.soft_mask.relation.entropy_sum+=soft.relation.entropy_sum;
                statistics.soft_mask.endpoint.fields+=soft.endpoint.fields;
                statistics.soft_mask.endpoint.strength_sum+=soft.endpoint.strength_sum;
                statistics.soft_mask.endpoint.entropy_sum+=soft.endpoint.entropy_sum;
                match run.exit {Some(ExtractionExit::NaturalStop)=>statistics.natural_stops+=1,
                    Some(ExtractionExit::CallCap)=>statistics.call_caps+=1,Some(ExtractionExit::Capacity)=>statistics.capacity_exits+=1,_=>{}}
            }
            refinement.steps.push(statistics);
            let check=StepCheck{step:call+1,source_unchanged:sha256(raw)==snapshot&&source.matches(raw),
                input_ids_unchanged:frame.tokenized.ids()==frozen_ids.as_slice()};
            if !check.source_unchanged||!check.input_ids_unchanged{return Err(ExtractError::SourceChanged{step:call+1,check});}
            step_checks.push(check);
            if expired(){termination=ExtractionExit::Deadline;break;}
            let documents=runs.iter().map(|run|run.draw.clone().expect("all trajectories completed their first content draw")).collect::<Vec<_>>();
            let widest=frames.values().next_back().expect("the zero frame exists");
            let mut legal={let _phase=phase("extract_legal_readout");
                self.legal_readout(id,&source,&frame,widest,&documents,ontology,provided,facts,&mut link_cache,call+1)?};
            self.device.sync().map_err(|error|output(format!("readout synchronization: {error:?}")))?;
            let completed_at=Instant::now();
            if limits.deadline.is_some_and(|deadline|completed_at>=deadline){termination=ExtractionExit::Deadline;break;}
            legal.readout.completed_ms=completed_at.duration_since(started).as_secs_f64()*1000.0;
            if first.is_none(){first=Some(legal.readout.clone());first_gold=current_gold.clone();}
            if current_gold.is_some(){terminal_gold=current_gold;}
            completed=Some(legal);
            if runs.iter().all(|run|run.exit.is_some()) {
                termination=if runs.iter().any(|run|run.exit==Some(ExtractionExit::CallCap)){ExtractionExit::CallCap}
                    else if runs.iter().any(|run|run.exit==Some(ExtractionExit::Capacity)){ExtractionExit::Capacity}
                    else{ExtractionExit::NaturalStop};
                break;
            }
        }
        if termination==ExtractionExit::Deadline {
            if let Some(last)=refinement.steps.last_mut(){last.deadline_exits+=1;}
        }
        let elapsed_ms=started.elapsed().as_secs_f64()*1000.0;
        let legal=match completed {
            Some(legal)=>legal,
            None=>return Err(ExtractError::NoReadout{reason:termination,refinement:Box::new(refinement),elapsed_ms}),
        };
        // Gold is consulted only after decoding/readout and outside inference timing.
        let diagnostic_started=gold.map(|_|Instant::now());
        let zero=frames.get(&0).expect("the source-only frame is retained");
        let mut gold_likelihood=gold.map(|example|GoldLikelihoodRun::new(&self.config,example,&zero.plan,&frame.source_context,&zero.reference))
            .transpose().map_err(output)?;
        if let Some(run)=gold_likelihood.as_mut() {
            let mentions=supplied.as_ref().map(|mentions|mentions.mentions.as_slice());
            if let Some((call,step,state))=&first_gold {run.measure(*call,step,state,mentions).map_err(output)?;}
            if let Some((call,step,state))=&terminal_gold {
                if first_gold.as_ref().is_none_or(|(first,_,_)|first!=call){run.measure(*call,step,state,mentions).map_err(output)?;}
            }
            self.device.sync().map_err(|error|output(format!("gold diagnostic synchronization: {error:?}")))?;
        }
        let gold_likelihood=gold_likelihood.map(|run|{
            let mut result=run.finish();
            result.elapsed_ms=diagnostic_started.expect("the diagnostic clock starts before construction").elapsed().as_secs_f64()*1000.0;
            result
        });
        let first=first.expect("a completed readout has a first");
        let readouts=if first.step==legal.readout.step {vec![legal.readout]}else{vec![first,legal.readout]};
        Ok((Extraction{output:legal.output,step_checks,slots:legal.slots,input_ids:frozen_ids,mode,
            output_diagnostics:legal.output_diagnostics,diagnostics:legal.diagnostics,refinement,step_readouts:readouts,
            termination,elapsed_ms},gold_likelihood))
    }
    /// The documents of the trajectories pooled into canonical facts (provided mode: by entity,
    /// proposed mode: by raw spans; the first occurrence gives the spans) with their trajectory
    /// frequency, and each trajectory's sample of fact indices for the expected-F1 decision.
    fn pool(&self,source:&SourceText,reference:&FieldReference,slots:&[usize],documents:&[Vec<[usize;CHAIN_FIELDS]>],
        ontology:&PreparedExtractionOntology<'_>,provided:Option<&[EntityMentions]>)->Result<Pooled,ExtractError> {
        let entity_of:BTreeMap<(usize,usize),usize>=provided.into_iter().flatten().enumerate().flat_map(|(index,entity)|
            entity.mentions.iter().map(move |span|((span.start_byte,span.end_byte),index))).collect();
        let key=|span:(usize,usize)|entity_of.get(&span).map_or((usize::MAX,span.0,span.1),|&entity|(entity,0,0));
        let mut index=BTreeMap::new();let mut facts=Vec::<FinalFact>::new();let mut counts=Vec::<usize>::new();
        let mut samples=Vec::with_capacity(documents.len());let mut diagnostics=OutputDiagnostics::default();
        for document in documents {
            let (raw,invalid)=raw_facts(document,reference,slots,ontology.no_relation);
            diagnostics.boundary_no_answer+=invalid;
            let mut sample=BTreeSet::new();
            for (subject,relation,object,query) in raw {
                let fact=FinalFact{query,subject,object,relation,probability:0.0};
                if !terminal::valid_fact(source,&fact,&ontology.labels,&ontology.allowed,ontology.no_relation) {diagnostics.boundary_no_answer+=1;continue;}
                let at=*index.entry((key(subject),relation,key(object))).or_insert_with(||{facts.push(fact);counts.push(0);facts.len()-1});
                if sample.insert(at) {counts[at]+=1;}
            }
            samples.push(sample.into_iter().collect::<Vec<_>>());
        }
        for (fact,&count) in facts.iter_mut().zip(&counts) {fact.probability=(count as f64/documents.len() as f64) as f32;}
        let law=decision::SizeJoint::from_samples(&samples,facts.len());
        Ok(Pooled{inventory:terminal::inventory(facts,diagnostics),law})
    }
}

/// Pooled canonical facts with the size joint of the trajectories' samples.
struct Pooled {inventory:Inventory,law:decision::SizeJoint}

struct LegalReadout {
    output:ExtractionOutput,slots:Vec<SlotReport>,diagnostics:Option<ExtractionDiagnostics>,
    output_diagnostics:OutputDiagnostics,readout:StepReadout,
}

impl Extractor {
    #[allow(clippy::too_many_arguments)]
    fn legal_readout(&self,id:&str,source:&SourceText,frame:&DocumentFrame,slots:&SlotFrame,
        documents:&[Vec<[usize;CHAIN_FIELDS]>],ontology:&PreparedExtractionOntology<'_>,
        provided:Option<&[EntityMentions]>,facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,
        link_cache:&mut EntityLinkCache,call:usize)->Result<LegalReadout,ExtractError>{
        let owners=(0..slots.plan.slots_per_row()).collect::<Vec<_>>();
        let pooled=self.pool(source,&slots.reference,&owners,documents,ontology,provided)?;
        let (selection,legal)=self.project(source,&frame.offsets,&frame.h_final,&pooled,provided,facts,&ontology.solver,link_cache)?;
        let mut readout=step_readout(call,&pooled,&selection,&legal,&ontology.labels);
        let emitted_facts=pooled.inventory.facts.iter().zip(&selection.chosen).filter(|(_,chosen)|**chosen)
            .map(|(fact,_)|fact.clone()).collect::<Vec<_>>();
        let inventory=terminal::inventory(emitted_facts,pooled.inventory.diagnostics);
        let (groups,same_entity_links)=Self::link_final(&inventory.mentions,provided,link_cache,self.capture_diagnostics)?;
        let (mut output,reports)=terminal::output(id,source,&ontology.labels,&inventory,&groups,&vec![true;inventory.facts.len()],provided)?;
        let fallback=selection.components.iter().any(|component|component.status!=dre_relations::factor_constraints::ComponentStatus::Exact);
        let report=dre_relations::factor_constraints::ConstraintReport{namespace:ontology.identity.clone(),fallback,components:selection.components.clone()};
        output.constraints=crate::guidance::output_constraints(&[crate::guidance::DocumentConstraintReport{row:0,document:0,report}]);
        let repaired=selection.repaired.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(index)).collect::<Vec<_>>();
        let mut output_diagnostics=inventory.diagnostics;
        output_diagnostics.queries=owners.len() as u64;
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

/// The marginals the next soft mask is built from: the call's circuit at temperature 1, whatever
/// the decoding temperature (S1 Algorithm 2 takes the soft mask from the model's distribution;
/// S2 §5 puts γ on sampling), the same as training's first pass at temperature 1.
fn soft_mask_marginals(step:&TripletStep,evidence:&ChainEvidence,reference:&FieldReference)
    ->Result<dre_relations::chain_circuit::CanonicalFieldMarginals,String>{
    step.call.untempered().canonical_field_marginals(std::slice::from_ref(evidence),reference)
}

/// The soft-mask law of each field the call re-masks, at temperature 1 like the rest of the soft
/// mask: its exact canonical leave-one-out law given every other revealed field,
/// per field index with the owners re-masked there. `slots`: the chain positions' owners.
fn remasked_marginals(step:&TripletStep,evidence:&ChainEvidence,remasked:&[FieldRef],held:&HeldRows,slots:&[usize],reference:&FieldReference)
    ->Result<Vec<(usize,dre_relations::chain_circuit::CanonicalFieldMarginals,Vec<usize>)>,String> {
    let mut output=Vec::new();
    if remasked.is_empty(){return Ok(output);}
    let call=step.call.untempered();
    for field in 0..CHAIN_FIELDS {
        let positions=remasked.iter().filter(|at|at.field==field).map(|at|at.slot).collect::<Vec<_>>();
        if positions.is_empty(){continue;}
        let at=(0..slots.len()).map(|position|positions.contains(&position)).collect::<Vec<_>>();
        output.push((field,call.left_out_canonical_marginals(std::slice::from_ref(evidence),field,&[at],held,reference)?,
            positions.iter().map(|&position|slots[position]).collect()));
    }
    Ok(output)
}

/// The soft-mask strength λ and the soft mask's entropy of every hidden field with a soft mask at
/// one call (S1 Eq.(3)), summed per family: whether the graded inputs sharpen as fields are revealed.
fn soft_mask_statistics(step:&TripletStep,state:&MaskedState)->Result<SoftMaskStatistics,ExtractError> {
    let (Some(strength),Some(mask))=(step.soft_mask_strength.as_ref(),state.soft_mask()) else {return Ok(SoftMaskStatistics::default());};
    let host=|value:Tensor<3>|value.inner().to_data().try_to_vec_as::<f32>().map_err(|error|ExtractError::Output(error.to_string()));
    let (strength,entropy)=(host(strength.clone())?,host(mask.entropy.clone())?);
    let mut statistics=SoftMaskStatistics::default();
    for (owner,&present) in mask.present.iter().enumerate() {
        if !present {continue;}
        for field in 0..5 {
            if state.revealed_indices()[owner][field].or(state.supplied_indices()[owner][field]).is_some() {continue;}
            let (lambda,entropy)=(f64::from(strength[owner*5+field]),f64::from(entropy[owner*5+field]));
            let family=if field==0 {&mut statistics.relation} else {&mut statistics.endpoint};
            family.fields+=1;family.strength_sum+=lambda;family.entropy_sum+=entropy;
        }
    }
    Ok(statistics)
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

impl Extractor {
    pub fn report<'a>(&self,raw:&[u8],extraction:&'a Extraction)->ExtractionReport<'a>{
        ExtractionReport{source_sha256:dre_text::source::sha256_hex(&sha256(raw)),token_count:extraction.input_ids.len(),
            refinement_steps:extraction.step_checks.len(),step_checks:&extraction.step_checks,slots:&extraction.slots,mode:extraction.mode,
            calibration_status:&extraction.output.calibration_status,output_diagnostics:extraction.output_diagnostics,
            refinement:extraction.refinement.report(),learned_heads:extraction.diagnostics.as_ref(),
            call_readouts:&extraction.step_readouts,termination:extraction.termination,elapsed_ms:extraction.elapsed_ms}
    }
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
            if probabilities.iter().any(|p|!p.is_finite()||!(0.0..=1.0).contains(p)) {
                return Err(ExtractError::Output("nonfinite or out-of-domain learned link probability".into()));
            }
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
        if capture{for a in 0..spans.len(){for b in a+1..spans.len(){
            if let Some(&p)=cache.probabilities.get(&(spans[a],spans[b])) {links.push((a,b,p));}
        }}}
        let components=dre_relations::connected_components(spans.len(),pairs);
        let mut ids=BTreeMap::new();
        let groups=components.into_iter().map(|component|{let next=ids.len();*ids.entry(component).or_insert(next)}).collect();
        Ok((groups,links))
    }
    /// Unary ontology legality of every pooled fact and the output choice under the document
    /// rules (`selection::select`) over the pooled samples' size joint.
    #[allow(clippy::too_many_arguments)]
    fn project(&self,source:&SourceText,offsets:&[(usize,usize)],features:&Tensor<3>,pooled:&Pooled,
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
        let link_indices=inventory.mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
        let prepared=if provided.is_none()&&inventory.mentions.len()>1 {
            let mentions=final_link_mentions(source,offsets,&inventory.mentions)?;
            Some(self.model.same_entity_linker.prepare_mentions(features.clone(),&mentions,None))
        }else{None};
        let active_entities=(0..2*inventory.facts.len()).map(|i|unknown(format!("mention_{i}"))).collect::<Vec<_>>();
        let provided_identity=(0..entities.len()).collect::<Vec<_>>();
        let selection=selection::select(&pooled.law,&legal,&keys,limits,|selected|{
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
            let entity_facts=if provided.is_some(){entities.as_slice()}else{&active_entities[..spans.len()]};
            solver.validate_assignments(&active_slots,entity_facts,identity,&labels).map_err(ExtractError::Output)
        })?;
        Ok((selection,legal))
    }
}
