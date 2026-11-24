//! Source-anchored whole-triplet extraction (plan §A4).
//!
//! The source bytes are encoded once. Each of R independent trajectories runs the reverse calls of
//! `crate::reverse` on the document chain block by block (S2 Algorithm 3: blocks of 32 chain
//! positions, `block_steps` calls each, until no field is hidden): one network pass at the
//! trajectory's state, an exact joint draw at the decoding temperature (on the potentials only),
//! confidence and held-row leave-one-out ranked together, re-masking, δ ranking of the
//! candidates, commits; a block's last call commits every hidden field of the block. A drawn
//! endpoint token takes its boundary from the byte
//! conditional inside the token. The output reads each trajectory's final committed document (S2:
//! "the output is the final sequence"), pools the canonical facts over the trajectories with
//! their trajectory frequency, and chooses the set by the exact expected-F1 maximiser over the
//! pooled documents (`decision`); document rules and linking follow (`selection`).
//! Native schemas and supplied per-call ontologies encode relation names and definitions with
//! the source encoder once.
use std::{collections::{BTreeMap,BTreeSet},fmt,path::Path};
use burn::prelude::*;
use rand::{Rng,SeedableRng,rngs::StdRng};
use dre_core::{BatchLayout,DocumentLayout,gpu_device};
use dre_relations::{SourcePointerContext,SlotPlan};
use dre_relations::plan::CanvasEnd;
use dre_relations::chain_circuit::{CHAIN_FIELDS,ChainEvidence,ChainSample,ChainUniforms,ConditionPass,DocumentSample,FieldEvidence,FieldRef,HeldRows,RELATION};
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::relation_domains::RelationDomains;
use dre_relations::pointer::PointerEndpoint;
use dre_relations::triplet_head::{CountPriorInput,TripletDenoiserConfig,TripletStep};
use dre_relations::same_entity::{LinkMention,PreparedLinkMentions};
use dre_text::{ByteSpan,ExtractionOutput,Ontology,SentencePieceTokenizer,SourceText};
use dre_text::source::sha256;
use serde::{Deserialize,Serialize};
use crate::{config::RelationExtractorConfig,model::RelationExtractor,text::TokenizedSource};
use crate::reverse::{BLOCK_POSITIONS,CallLaw,Condition,FieldValue,TrajectoryState,reverse_call};
use crate::train::checkpoint_bundle::{BundleError,BundleManifest,load_bundle};
use crate::train::production_data::ProductionExample;
use crate::train::production_loop::gold_likelihood::{DocumentGoldLikelihood,GoldLikelihoodRun};
mod steps;
mod terminal;
mod selection;
mod decision;
mod count_score;
pub use count_score::DocumentCountScore;
pub use steps::{RefinementDiagnostics,SoftMaskFamily,SoftMaskStatistics,StepReadout,StepFact,StepStatistics};
use terminal::{FinalFact,Inventory};
#[cfg(test)] mod tests;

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
struct SuppliedMentions {pairs:Vec<[usize;2]>,mentions:Vec<[PointerEndpoint;2]>}
impl SuppliedMentions {
    fn new(context:&SourcePointerContext,entities:&[EntityMentions])->Result<Self,ExtractError> {
        let mut mentions=BTreeSet::new();
        for entity in entities {for span in &entity.mentions {
            let representations=context.span_endpoints(0,0,span.start_byte,span.end_byte);
            if representations.is_empty(){return Err(ExtractError::Entity(format!("supplied mention {}..{} has no exact token/byte representation",span.start_byte,span.end_byte)));}
            mentions.extend(representations);
        }}
        let mentions=mentions.into_iter().collect::<Vec<_>>();
        let pairs=mentions.iter().map(|[start,end]|[start.token,end.token]).collect::<BTreeSet<_>>().into_iter().collect();
        Ok(Self{pairs,mentions})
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
    supplied:Option<&'a SuppliedMentions>,held:&'a HeldRows,rng:&'a mut StdRng,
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
            let tokens=if field.field==RELATION {vec![value]} else {
                let mut tokens=self.reference.aliases(self.owner(field.slot),value).iter().map(|alias|alias.token).collect::<Vec<_>>();
                tokens.sort_unstable();tokens.dedup();tokens
            };
            evidence.fields[field.slot][field.field]=FieldEvidence::Values(tokens);
        }
        evidence.stopped_by=condition.stopped_by;
        evidence.continues_through=condition.continues_through;
        evidence.supplied_mentions=self.supplied.map(|supplied|supplied.pairs.clone());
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
        for (position,fact) in draw.facts.iter().enumerate().take(draw.count) {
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
        if field.slot>=draw.count {return FieldValue::Empty;}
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
    fn revealed_empty(&mut self,condition:&Condition,field:FieldRef)->Result<f64,String> {
        let _phase=self.phase("extract_call_revealed_empty");
        self.step.call.revealed_empty(&[self.evidence(condition)],&[field],self.held).pop().ok_or_else(||"no revealed ∅ score".into())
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
        let owner=slots[position];let boundaries=reference.boundaries(owner);
        let span=|start:usize,end:usize|Some((*boundaries.get(start)?,*boundaries.get(end)?));
        match (span(fact[1],fact[2]),span(fact[3],fact[4])) {
            (Some(subject),Some(object)) if fact[RELATION]!=no_relation=>facts.push((subject,fact[RELATION],object,position)),
            _=>invalid+=1,
        }
    }
    (facts,invalid)
}

/// One encoded source document (plan §A0): its tokens, source pointer context, layout and the
/// denoiser's source cache, and its capacity Q (`query_count`).
struct DocumentFrame {
    tokenized:TokenizedSource,offsets:Vec<(usize,usize)>,h_final:Tensor<3>,source_context:SourcePointerContext,
    layout:DocumentLayout,cache:dre_relations::triplet_head::TripletSourceCache,queries:usize,
    count_prior:Option<CountPriorInput>,
}
/// The slot side of one canvas of the document (H054): the slot plan, pointer context, relation
/// domains, slot tensors and field reference every call on it reads. Slot i is query i; the cap
/// is the canvas of all Q slots.
struct CanvasFrame {plan:SlotPlan,context:SourcePointerContext,domains:RelationDomains,slots:dre_relations::SlotTensors,reference:FieldReference}
impl Extractor {
    fn document_frame(&self,source:&SourceText,count_prior:Option<CountPriorInput>)->Result<DocumentFrame,ExtractError> {
        let output=|error:String|ExtractError::Output(error);
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|e|ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(tokenized.ids().iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),&self.device);
        let encoded=self.model.encode(&input_ids,&layout);
        let prior=self.model.prepare_source_prior(encoded.h_final.clone(),&layout);
        let queries=TripletDenoiserConfig::query_count(t);
        let source_plan=SlotPlan::queries(&layout.host,&[vec![1]]).map_err(|e|ExtractError::Output(e.to_string()))?;
        let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
        let docs=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}];
        let source_context=SourcePointerContext::new(&source_plan,encoded.h_final.clone(),&docs,self.model.denoiser.pointer_head.none.val()).map_err(output)?;
        let mut cache=self.model.denoiser.prepare(encoded.h_early,encoded.h_final.clone(),&layout);
        cache.token_priors=Some(self.model.source_token_priors(&prior,&layout));
        Ok(DocumentFrame{tokenized,offsets,h_final:encoded.h_final,source_context,layout:layout.host,cache,queries,count_prior})
    }
    /// The canvas of `slots` slots ending at `end` (slots 0..slots as queries 0..slots).
    fn canvas_frame(&self,frame:&DocumentFrame,ontology:&PreparedExtractionOntology<'_>,slots:usize,end:CanvasEnd)->Result<CanvasFrame,ExtractError> {
        let output=|error:String|ExtractError::Output(error);
        let plan=SlotPlan::logical(&frame.layout,&[vec![(0..slots).collect()]]).map_err(|error|output(format!("{error:?}")))?
            .with_canvas_ends(vec![vec![end]]);
        let context=frame.source_context.with_plan(&plan).map_err(output)?;
        let domains=RelationDomains::new(&plan,&[(0,0,ontology.allowed.clone())],ontology.labels.len(),ontology.no_relation,&self.device).map_err(output)?;
        let reference=FieldReference::new(&plan,&context).map_err(output)?;
        Ok(CanvasFrame{slots:plan.tensors(&self.device),plan,context,domains,reference})
    }
}

/// The network state of a trajectory on a canvas (H054): every field hidden with the plain mask (no
/// soft evidence, no held rows, as at call 1), then the trajectory's revealed values (a ∅ is its
/// slot's relation EMPTY).
fn canvas_state(canvas:&CanvasFrame,host:&TrajectoryState,labels:usize,no_relation:usize)->Result<MaskedState,String> {
    let mut state=MaskedState::hidden(&canvas.plan,&canvas.domains,&canvas.reference,labels,no_relation)?;
    for (&field,&value) in &host.revealed {
        let value=match value {
            FieldValue::Value(value)=>value,
            FieldValue::Empty if field.field==RELATION=>no_relation,
            FieldValue::Empty=>return Err(format!("slot {} field {}: a ∅ commit at an endpoint",field.slot,field.field)),
        };
        state.reveal(field.slot,field.field,value)?;
    }
    Ok(state)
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
            capture_diagnostics:false,record_step_readouts:false,output_schema:None,device})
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
        self.extract_prepared(id,raw,provided,mode,facts,&ontology,relations,None,None).map(|(extraction,_)|extraction)
    }
    /// Extract an ingested training example with explicit caller-supplied slot safety limit, while
    /// measuring the gold likelihood on its production calls.
    pub(crate) fn extract_with_gold_likelihood(&self,example:&ProductionExample,relations:&Tensor<2>,
        provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,max_slots:usize)
        ->Result<(Extraction,DocumentGoldLikelihood),ExtractError>{
        let ontology=PreparedExtractionOntology::native(&self.config,&example.output_schema)?;
        let count_prior=CountPriorInput::h070_document(0,0,&example.record.source,&example.record.language,
            example.record.text.as_bytes().len(),max_slots).map_err(ExtractError::Output)?;
        let (extraction,likelihood)=self.extract_prepared(&example.record.id,example.record.text.as_bytes(),provided,
            mode,facts,&ontology,relations,Some(count_prior),Some(example))?;
        Ok((extraction,likelihood.expect("gold likelihood was requested")))
    }

    /// Ingestion-backed extraction entry for callers that have source and language metadata.
    pub(crate) fn extract_ingested_with_schema_and_relations(&self,id:&str,raw:&[u8],source_name:&str,language:&str,
        max_slots:usize,provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,output_schema:&str,relations:&Tensor<2>)
        ->Result<Extraction,ExtractError>{
        let ontology=PreparedExtractionOntology::native(&self.config,output_schema)?;
        let count_prior=CountPriorInput::h070_document(0,0,source_name,language,raw.len(),max_slots)
            .map_err(ExtractError::Output)?;
        self.extract_prepared(id,raw,provided,mode,facts,&ontology,relations,Some(count_prior),None)
            .map(|(extraction,_)|extraction)
    }
    /// Extract with a supplied text ontology using the already-loaded model weights.
    /// The ontology includes one explicit EMPTY definition named by `no_relation`.
    /// Positive output IDs are exactly the supplied definition IDs.
    pub fn extract_mode_with_ontology(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        ontology:&crate::config::OntologyConfig)->Result<Extraction,ExtractError>{
        let ontology=PreparedExtractionOntology::supplied(&self.config,ontology)?;
        let relations=self.model.encode_relations(&self.tokenizer,ontology.definitions,&self.device).map_err(ExtractError::Output)?;
        self.extract_prepared(id,raw,provided,mode,self.entity_facts.as_deref(),&ontology,&relations,None,None).map(|(extraction,_)|extraction)
    }
    #[allow(clippy::too_many_arguments)]
    fn extract_prepared(&self,id:&str,raw:&[u8],provided:Option<&[EntityMentions]>,mode:ExtractionMode,
        facts:Option<&[dre_relations::factor_constraints::EntityFacts]>,ontology:&PreparedExtractionOntology<'_>,
        relations:&Tensor<2>,count_prior:Option<CountPriorInput>,gold:Option<&ProductionExample>)->Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>{
        if (mode==ExtractionMode::ProvidedEntities)!=provided.is_some(){return Err(ExtractError::Entity("provided mode requires mentions; proposed mode accepts source only".into()));}
        if facts.is_some()&&provided.is_none(){return Err(ExtractError::Entity("entity facts require provided entities".into()));}
        let source=SourceText::from_bytes(raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        validate_provided(&source,provided,facts)?;
        let snapshot=sha256(raw);
        let phase=|name:&'static str|dre_core::profile::component(name,||self.device.clone());
        let output=|error:String|ExtractError::Output(error);
        let encode_phase=phase("extract_encode");
        let frame=self.document_frame(&source,count_prior)?;
        let queries=frame.queries;
        let frozen_ids=frame.tokenized.ids().to_vec();
        let labels=ontology.labels.len();
        let supplied=provided.map(|entities|SuppliedMentions::new(&frame.source_context,entities)).transpose()?;
        let mut identity=id.as_bytes().to_vec();identity.extend_from_slice(&snapshot);identity.extend_from_slice(ontology.identity.as_bytes());
        let identity=sha256(&identity);
        let seed=self.config.train.sampling_seed;
        let temperature=self.config.guidance.decoding_temperature as f32;
        drop(encode_phase);
        let mut step_checks=Vec::new();
        let mut refinement=RefinementDiagnostics{documents:1,steps:Vec::new()};
        // The labelled full-cap diagnostic (H054): the first-call readout is a complete draw and the
        // gold likelihood reads the labelled facts over every slot, so both use the cap's circuit,
        // built and run only when they are read, in phases of their own outside the extraction's.
        let read=self.record_step_readouts||gold.is_some();
        let cap=if read {let _phase=phase("extract_full_cap_diagnostic");Some(self.canvas_frame(&frame,ontology,queries,CanvasEnd::Cap)?)} else {None};
        let cap_step=|state:&MaskedState|->Result<TripletStep,ExtractError> {
            let cap=cap.as_ref().expect("the full-cap diagnostic is built when it is read");
            let result=if let Some(prior)=frame.count_prior.as_ref(){
                self.model.denoiser.step_with_count_inputs(&cap.plan,&cap.slots,&frame.cache,&cap.context,relations,
                    &cap.domains,state,&cap.reference,temperature,std::slice::from_ref(prior))
            }else{self.model.denoiser.step(&cap.plan,&cap.slots,&frame.cache,&cap.context,relations,
                &cap.domains,state,&cap.reference,temperature)};
            result.map_err(output)
        };
        let cap_first=match &cap {
            Some(cap)=>{let _phase=phase("extract_full_cap_diagnostic");
                Some(cap_step(&MaskedState::hidden(&cap.plan,&cap.domains,&cap.reference,labels,ontology.no_relation).map_err(output)?)?)},
            None=>None,
        };
        let mut gold_likelihood=gold.map(|example|{let cap=cap.as_ref().expect("built for the gold likelihood");
            GoldLikelihoodRun::new(&self.config,example,&cap.plan,&cap.context,&cap.reference)}).transpose().map_err(output)?;
        let trajectories=self.config.guidance.readout_trajectories;
        let (mut first_documents,mut final_documents)=(Vec::with_capacity(trajectories),Vec::with_capacity(trajectories));
        // The canvases by slot count, shared by the trajectories.
        let mut canvases=BTreeMap::<usize,CanvasFrame>::new();
        // Calls per block (S2 Algorithm 3's step cap) and its dependence threshold τ; the
        // document's last call over the trajectories.
        let (steps,threshold)=(self.config.guidance.block_steps,self.config.guidance.dependence_threshold);
        let mut final_call=0;
        for trajectory in 0..trajectories {
            // Independent trajectories keyed by the document and their index.
            let mut bytes=identity.to_vec();bytes.extend_from_slice(&(trajectory as u64).to_le_bytes());bytes.extend_from_slice(&seed.to_le_bytes());
            let mut rng=StdRng::seed_from_u64(u64::from_le_bytes(sha256(&bytes)[..8].try_into().expect("eight hash bytes")));
            if let (Some(step),Some(cap))=(&cap_first,&cap) {
                // The first-call readout (D9): a complete joint draw of the all-hidden cap circuit, on
                // a random stream of its own, so reading it changes nothing in the extraction.
                let _phase=phase("extract_full_cap_diagnostic");
                bytes.extend_from_slice(b"first-call readout");
                let mut readout_rng=StdRng::seed_from_u64(u64::from_le_bytes(sha256(&bytes)[..8].try_into().expect("eight hash bytes")));
                let document=step.call.documents().first().ok_or_else(||output("the call holds no document".into()))?.clone();
                let held=HeldRows{relation:step.heads.relation_log_potential.clone(),endpoints:step.heads.endpoint_log_potential.clone(),
                    held:vec![vec![[false;CHAIN_FIELDS];queries]],byte_sums:step.call.byte_sums().cloned()};
                let mut law=ChainLaw{step,reference:&cap.reference,slots:&document.slots,supplied:supplied.as_ref(),
                    held:&held,rng:&mut readout_rng,values:BTreeMap::new(),pass:None};
                let draw=law.draw(&Condition::default()).map_err(output)?;
                first_documents.push((0..draw.count).map(|slot|std::array::from_fn(|field|law.values[&FieldRef{slot,field}]))
                    .collect::<Vec<[usize;CHAIN_FIELDS]>>());
            }
            let mut host=TrajectoryState::new(queries,BLOCK_POSITIONS,BTreeMap::new());
            let mut state=None;
            let mut call=0;
            // Block by block until no field is hidden: the list is complete or has ended. When the
            // active block lies past the canvas's open edge the canvas grows by one block and the
            // network state is rebuilt on it: the revealed values with the plain mask (H054).
            loop {
                if host.grows() {host.grow();state=None;continue;}
                if host.active_block().is_none() {break;}
                let canvas=match canvases.entry(host.slots) {
                    std::collections::btree_map::Entry::Occupied(entry)=>entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry)=>{let _phase=phase("extract_canvas_frame");
                        entry.insert(self.canvas_frame(&frame,ontology,host.slots,host.end)?)},
                };
                if state.is_none() {state=Some(canvas_state(canvas,&host,labels,ontology.no_relation).map_err(output)?);}
                let state=state.as_mut().expect("the canvas state was just built");
                let call_phase=phase("extract_call");
                let network_phase=phase("extract_call_network");
                let step=if let Some(prior)=frame.count_prior.as_ref(){
                    self.model.denoiser.step_with_count_inputs(&canvas.plan,&canvas.slots,&frame.cache,&canvas.context,relations,
                        &canvas.domains,state,&canvas.reference,temperature,std::slice::from_ref(prior))
                }else{self.model.denoiser.step(&canvas.plan,&canvas.slots,&frame.cache,&canvas.context,relations,
                    &canvas.domains,state,&canvas.reference,temperature)}.map_err(output)?;
                drop(network_phase);
                let document=step.call.documents().first().ok_or_else(||ExtractError::Output("the call holds no document".into()))?.clone();
                if document.slots.len()!=host.slots {return Err(ExtractError::Output("the chain document does not hold its canvas".into()));}
                let documents=std::slice::from_ref(&document);
                let held=match state.held_rows(documents) {
                    Some(held)=>held,
                    None=>HeldRows{relation:step.heads.relation_log_potential.clone(),endpoints:step.heads.endpoint_log_potential.clone(),
                        held:vec![vec![[false;CHAIN_FIELDS];host.slots]],byte_sums:step.call.byte_sums().cloned()},
                };
                let soft=soft_mask_statistics(&step,state)?;
                // The trajectory before this call, for the gold likelihood's full-cap diagnostic.
                let before=(trajectory==0&&gold_likelihood.is_some()).then(||host.clone());
                let mut law=ChainLaw{step:&step,reference:&canvas.reference,slots:&document.slots,supplied:supplied.as_ref(),
                    held:&held,rng:&mut rng,values:BTreeMap::new(),pass:None};
                let evidence=law.evidence(&host.condition());
                // Test-only: the reveal by the schedule's random marks (decision 8's comparison).
                #[cfg(test)]
                let report=if tests::RANDOM_MARKS.with(std::cell::Cell::get) {
                    reverse_call(&mut host,&mut tests::RandomMarks(&mut law),steps,threshold)
                } else {reverse_call(&mut host,&mut law,steps,threshold)}.map_err(output)?;
                #[cfg(not(test))]
                let report=reverse_call(&mut host,&mut law,steps,threshold).map_err(output)?;
                let drawn=law.values.keys().map(|field|field.slot+1).max().unwrap_or(0);
                drop(law);
                // The next call reads this canvas, or a wider one (rebuilt with the plain mask), or
                // none (the list is complete or ended).
                let next_on_canvas=host.active_block().is_some()&&!host.grows();
                let last=host.active_block().is_none()&&!host.grows();
                let marginals_phase=phase("extract_call_marginals");
                // S1 Algorithm 2: the next soft mask comes from the model's distribution; γ belongs
                // to the draw, the scores and δ only, so the marginals are at temperature 1, as in
                // training's first pass (production_triplet `detached_step` at 1.0). A field this
                // call re-masks reads its leave-one-out law of this call (line 6, sm with the current p).
                let marginals=next_on_canvas.then(||(soft_mask_marginals(&step,&evidence),
                    remasked_marginals(&step,&evidence,&report.remasked,&held,&document.slots)));
                drop(marginals_phase);
                // Network state: this call's held rows and next soft mask, then the commits and
                // re-masks of the reverse call.
                let record_phase=phase("extract_call_record");
                if let Some((marginals,left_out))=&marginals {state.record_call(&step,marginals,left_out);}
                drop(record_phase);
                for &(field,value) in &report.committed {
                    let owner=document.slots[field.slot];
                    // A ∅ commit is the relation EMPTY (`reverse`: a slot's ⊥ endpoints follow
                    // from its relation), so an endpoint is never revealed ⊥ in decoding.
                    let value=match value {
                        FieldValue::Value(value)=>value,
                        FieldValue::Empty if field.field==RELATION=>ontology.no_relation,
                        FieldValue::Empty=>return Err(output(format!("slot {} field {}: a ∅ commit at an endpoint",field.slot,field.field))),
                    };
                    state.reveal(owner,field.field,value).map_err(output)?;
                }
                for field in &report.remasked {state.remask(document.slots[field.slot],field.field).map_err(output)?;}
                drop(call_phase);
                if trajectory==0 {
                    let check=StepCheck{step:call+1,source_unchanged:sha256(raw)==snapshot&&source.matches(raw),
                        input_ids_unchanged:frame.tokenized.ids()==frozen_ids.as_slice()};
                    if !check.source_unchanged||!check.input_ids_unchanged{return Err(ExtractError::SourceChanged{step:call+1,check});}
                    step_checks.push(check);
                    if let Some(run)=gold_likelihood.as_mut().filter(|_|call==0||last) {
                        // On the cap: the circuit of this call's revealed values with the plain mask
                        // (at the first call exactly this call's input), the revealed count after it.
                        let _phase=phase("extract_gold_diagnostic");
                        let cap=cap.as_ref().expect("built for the gold likelihood");
                        let before=before.as_ref().expect("kept for the gold likelihood");
                        let measured=if call==0 {None} else {Some(cap_step(&canvas_state(cap,before,labels,ontology.no_relation).map_err(output)?)?)};
                        let step=measured.as_ref().or(cap_first.as_ref()).expect("the cap's first call is built for the gold likelihood");
                        run.measure(call+1,step,&canvas_state(cap,&host,labels,ontology.no_relation).map_err(output)?).map_err(output)?;
                    }
                }
                if refinement.steps.len()<=call {refinement.steps.push(StepStatistics{step:call+1,..Default::default()});}
                let statistics=&mut refinement.steps[call];
                statistics.add_call(&report,drawn);
                let previous=statistics.soft_mask;
                statistics.soft_mask=SoftMaskStatistics{relation:SoftMaskFamily{fields:previous.relation.fields+soft.relation.fields,
                    strength_sum:previous.relation.strength_sum+soft.relation.strength_sum,entropy_sum:previous.relation.entropy_sum+soft.relation.entropy_sum},
                    endpoint:SoftMaskFamily{fields:previous.endpoint.fields+soft.endpoint.fields,
                    strength_sum:previous.endpoint.strength_sum+soft.endpoint.strength_sum,entropy_sum:previous.endpoint.entropy_sum+soft.endpoint.entropy_sum}};
                call+=1;
            }
            final_call=final_call.max(call);
            final_documents.push(host.document().map_err(output)?);
        }
        // Slot i is query i on every canvas, so the widest canvas's field reference decodes every
        // trajectory's document, and the cap's every first-call readout.
        let widest=canvases.values().next_back().ok_or_else(||ExtractError::Output("no call ran".into()))?;
        let widest_slots=(0..widest.plan.slots_per_row()).collect::<Vec<_>>();
        let mut link_cache=EntityLinkCache::default();
        let mut readouts=Vec::new();
        if let Some(cap)=&cap {
            let pooled=self.pool(&source,&cap.reference,&(0..queries).collect::<Vec<_>>(),&first_documents,ontology,provided)?;
            let (selection,legal)=self.project(&source,&frame.offsets,&frame.h_final,&pooled,provided,facts,&ontology.solver,&mut link_cache)?;
            readouts.push(step_readout(1,&pooled,&selection,&legal,&ontology.labels));
        }
        let final_phase=phase("extract_final_projection");
        let pooled=self.pool(&source,&widest.reference,&widest_slots,&final_documents,ontology,provided)?;
        let (selection,legal)=self.project(&source,&frame.offsets,&frame.h_final,&pooled,provided,facts,&ontology.solver,&mut link_cache)?;
        if read {readouts.push(step_readout(final_call,&pooled,&selection,&legal,&ontology.labels));}
        let emitted_facts=pooled.inventory.facts.iter().zip(&selection.chosen).filter(|(_,chosen)|**chosen).map(|(fact,_)|fact.clone()).collect::<Vec<_>>();
        let inventory=terminal::inventory(emitted_facts,pooled.inventory.diagnostics);
        let (groups,same_entity_links)=Self::link_final(&inventory.mentions,provided,&link_cache,self.capture_diagnostics)?;
        let emitted=vec![true;inventory.facts.len()];
        let (mut output,reports)=terminal::output(id,&source,&ontology.labels,&inventory,&groups,&emitted,provided)?;
        drop(final_phase);
        let fallback=selection.components.iter().any(|component|component.status!=dre_relations::factor_constraints::ComponentStatus::Exact);
        let constraint_report=dre_relations::factor_constraints::ConstraintReport{namespace:ontology.identity.clone(),fallback,components:selection.components.clone()};
        output.constraints=crate::guidance::output_constraints(&[crate::guidance::DocumentConstraintReport{row:0,document:0,report:constraint_report}]);
        let repaired=selection.repaired.iter().enumerate().filter_map(|(index,&repair)|repair.then_some(index)).collect::<Vec<_>>();
        let mut diagnostics=inventory.diagnostics;
        diagnostics.queries=widest_slots.len() as u64;
        diagnostics.hard_repaired=repaired.len() as u64;
        let all=&pooled.inventory.facts;
        Ok((Extraction{output,step_checks,slots:reports,input_ids:frozen_ids,mode,output_diagnostics:diagnostics,
            diagnostics:self.capture_diagnostics.then(||ExtractionDiagnostics{same_entity_links,mention_groups:groups,
                hard_repaired_queries:repaired.iter().map(|&index|all[index].query).collect::<BTreeSet<_>>().into_iter().collect(),
                retained_candidates:RetainedCandidateDiagnostics{
                    facts:all.iter().zip(&legal).map(|(fact,&legal)|RetainedFactDiagnostic{
                        query:fact.query,subject:[fact.subject.0,fact.subject.1],relation:fact.relation,
                        object:[fact.object.0,fact.object.1],score:fact.probability,legal,
                    }).collect(),
                    decided:selection.decided.clone(),expected_f1:selection.decision.expected_f1,chosen:selection.chosen.clone(),
                }}),
            refinement,step_readouts:readouts},gold_likelihood.map(GoldLikelihoodRun::finish)))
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

/// Every pooled fact of a readout with its trajectory frequency and whether it was emitted.
fn step_readout(step:usize,pooled:&Pooled,selection:&selection::Selection,legal:&[bool],labels:&[String])->StepReadout {
    let facts=&pooled.inventory.facts;
    let readout=facts.iter().zip(legal).zip(&selection.chosen).filter(|((_,legal),_)|**legal).map(|((fact,_),&emitted)|StepFact{
        query:fact.query,subject_span:ByteSpan::new(fact.subject.0,fact.subject.1).ok(),object_span:ByteSpan::new(fact.object.0,fact.object.1).ok(),
        predicate_id:labels[fact.relation].clone(),emitted,fact_probability:f64::from(fact.probability)}).collect();
    let mentions=facts.iter().zip(&selection.chosen).filter(|(_,chosen)|**chosen)
        .flat_map(|(fact,_)|[fact.subject,fact.object]).collect::<BTreeSet<_>>().into_iter()
        .filter_map(|(start,end)|ByteSpan::new(start,end).ok()).collect();
    StepReadout{step,facts:readout,mentions,chosen_size:selection.decision.chosen.len(),expected_f1:selection.decision.expected_f1}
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
fn soft_mask_marginals(step:&TripletStep,evidence:&ChainEvidence)->dre_relations::chain_circuit::FieldMarginals {
    step.call.untempered().marginals(std::slice::from_ref(evidence))
}

/// The soft-mask law of each field the call re-masks, at temperature 1 like the rest of the soft
/// mask: its leave-one-out law given every other revealed field (`ChainCall::left_out_marginals`),
/// per field index with the owners re-masked there. `slots`: the chain positions' owners.
fn remasked_marginals(step:&TripletStep,evidence:&ChainEvidence,remasked:&[FieldRef],held:&HeldRows,slots:&[usize])
    ->Vec<(usize,dre_relations::chain_circuit::FieldMarginals,Vec<usize>)> {
    if remasked.is_empty() {return Vec::new();}
    let call=step.call.untempered();
    (0..CHAIN_FIELDS).filter_map(|field|{
        let positions=remasked.iter().filter(|at|at.field==field).map(|at|at.slot).collect::<Vec<_>>();
        if positions.is_empty() {return None;}
        let at=(0..slots.len()).map(|position|positions.contains(&position)).collect::<Vec<_>>();
        Some((field,call.left_out_marginals(std::slice::from_ref(evidence),field,&[at],held),
            positions.iter().map(|&position|slots[position]).collect()))
    }).collect()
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
            call_readouts:&extraction.step_readouts}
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
