//! Fixed native-validation referee. No fitting, checked diagnostics, or test paths.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use dre_text::source::{sha256, sha256_hex};
use crate::extract::{EntityMentions,ExampleRequest,ExtractError,Extraction,ExtractionLimits,ExtractionMode,Extractor,SpanInput};
use crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood;
use crate::train::checkpoint_bundle::{MANIFEST_FILE, TOKENIZER_CONFIG_FILE, WEIGHTS_FILE};
use crate::train::production_data::{LoaderConfig, ProductionExample, fixed_native_validation};
#[cfg(test)]
pub(crate) use super::diffusion::{document_reports,omit_gold_likelihood};
/// The report's statement when the gold likelihood was switched off (`--gold-likelihood off`).
pub const GOLD_LIKELIHOOD_NOT_MEASURED:&str="not measured: eval_modes --gold-likelihood off";

/// Cohort seed is independent of every evaluated checkpoint's training seed.
pub const COHORT_SEED: u64 = 20261015;
#[derive(Debug, Clone, Serialize)]
struct TupleEndpoint {
    entity_id: String,
    start_byte: usize,
    end_byte: usize,
}

#[derive(Debug, Clone, Serialize)]
struct EmittedTuple {
    subject: TupleEndpoint,
    predicate_id: String,
    object: TupleEndpoint,
}

#[derive(Debug, Clone, Serialize)]
struct TupleDocument {
    source: String,
    language: String,
    id: String,
    record_sha256: String,
    tuples: Option<Vec<EmittedTuple>>,
}

#[derive(Debug, Serialize)]
struct TupleCohort {
    name: String,
    seed: u64,
    sha256: String,
    split: String,
    record_rows: usize,
}

#[derive(Debug, Serialize)]
struct TupleProvenance {
    bundle_manifest_sha256: String,
    model_sha256: String,
    evaluator_sha256: String,
    cohort: TupleCohort,
}

#[derive(Debug, Serialize)]
struct ProposedTupleSidecar {
    version: u32,
    kind: &'static str,
    manifest: TupleProvenance,
    documents: Vec<TupleDocument>,
}

pub struct Evaluation {
    report: Value,
    proposed_tuples: ProposedTupleSidecar,
}

fn emitted_tuples(extraction: &Extraction) -> Vec<EmittedTuple> {
    extraction.slots.iter().filter(|slot| slot.emitted).map(|slot| EmittedTuple {
        subject: TupleEndpoint {
            entity_id: slot.subject_entity_id.clone(),
            start_byte: slot.subject_span.start(),
            end_byte: slot.subject_span.end(),
        },
        predicate_id: slot.predicate_id.clone(),
        object: TupleEndpoint {
            entity_id: slot.object_entity_id.clone(),
            start_byte: slot.object_span.start(),
            end_byte: slot.object_span.end(),
        },
    }).collect()
}

#[derive(Debug, Clone)]
pub struct Options {
    pub bundle: PathBuf,
    pub prepared_root: PathBuf,
    pub documents: usize,
    pub bootstrap_samples: usize,
    pub bootstrap_seed: u64,
    pub threads: usize,
    /// Skip the gold-entity diagnostic mode; proposed mode alone is the native metric.
    pub proposed_only: bool,
    /// Frozen validation-only record inventory; never selects by model output.
    pub cohort_manifest:Option<PathBuf>,
    pub max_slots:usize,
    pub max_calls:usize,
    /// Rows × padded tokens of one extraction batch (documents × trajectories, each padded to the
    /// batch's longest document); a longer document runs alone.
    pub max_padded_tokens:usize,
    /// Frozen wall-clock budgets, in milliseconds, keyed by canonical record SHA-256.
    pub deadlines:Option<PathBuf>,
    pub trusted_inventory:Option<PathBuf>,
    pub trusted_inventory_sha256:Option<String>,
    /// Measure the gold likelihood (D9) after each document's readout (default on). Off, the
    /// report carries no likelihood keys and states `GOLD_LIKELIHOOD_NOT_MEASURED`.
    pub gold_likelihood:bool,
}

impl Options {
    pub(super) fn budgets(&self)->Result<Option<BTreeMap<String,std::time::Duration>>,String>{
        self.deadlines.as_ref().map(|path|{
            let bytes=std::fs::read(path).map_err(|e|format!("{}: {e}",path.display()))?;
            serde_json::from_slice::<BTreeMap<String,f64>>(&bytes).map_err(|e|e.to_string())?.into_iter().map(|(hash,ms)|{
                std::time::Duration::try_from_secs_f64(ms/1000.).map(|duration|(hash,duration)).map_err(|e|e.to_string())
            }).collect()
        }).transpose()
    }
    pub(super) fn limits(&self,budgets:Option<&BTreeMap<String,std::time::Duration>>,example:&ProductionExample)
        ->Result<crate::extract::ExtractionLimits,String>{
        let deadline=budgets.map(|budgets|{
            let hash=example.record.sha256();
            let duration=budgets.get(&hash).ok_or_else(||format!("no frozen deadline for {hash}"))?;
            Instant::now().checked_add(*duration).ok_or_else(||"deadline overflow".to_string())
        }).transpose()?;
        Ok(crate::extract::ExtractionLimits{max_slots:self.max_slots,max_calls:self.max_calls,deadline})
    }
}

// Named integer counters remain auditable in per-document JSON and additive under resampling.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub tp: u64, pub fp: u64, pub fn_: u64,
    pub span_matched: u64, pub span_gold: u64, pub decoded_spans: u64,
    pub pair_covered: u64, pub pair_gold: u64,
    pub missing_span:u64,pub wrong_boundary_or_no_answer:u64,pub wrong_relation:u64,
    #[serde(default)]
    pub no_readout_misses:u64,
    pub query_slots:u64,pub boundary_no_answer:u64,pub hard_repaired:u64,
    pub emitted_positive_slots: u64, pub unscored_positive_slots: u64,
    pub tokens: u64,
}
impl Counts {
    pub(super) fn add(&mut self, c: &Self) {
        self.tp+=c.tp; self.fp+=c.fp; self.fn_+=c.fn_;
        self.span_matched+=c.span_matched; self.span_gold+=c.span_gold; self.decoded_spans+=c.decoded_spans;
        self.pair_covered+=c.pair_covered; self.pair_gold+=c.pair_gold;
        self.missing_span+=c.missing_span;self.wrong_boundary_or_no_answer+=c.wrong_boundary_or_no_answer;
        self.no_readout_misses+=c.no_readout_misses;
        self.wrong_relation+=c.wrong_relation;self.query_slots+=c.query_slots;self.boundary_no_answer+=c.boundary_no_answer;
        self.hard_repaired+=c.hard_repaired;
        self.emitted_positive_slots+=c.emitted_positive_slots; self.unscored_positive_slots+=c.unscored_positive_slots;
        self.tokens+=c.tokens;
    }
    pub(super) fn metrics(&self) -> [f64; 8] {
        [self.tp as f64,self.fp as f64,self.fn_ as f64,
         ratio(self.tp,self.tp+self.fp),ratio(self.tp,self.tp+self.fn_),
         ratio(2*self.tp,2*self.tp+self.fp+self.fn_),
         ratio(self.span_matched,self.span_gold),ratio(self.pair_covered,self.pair_gold)]
    }
}
fn ratio(n:u64,d:u64)->f64 { if d==0 {0.0} else {n as f64/d as f64} }
pub(super) fn process_memory_report()->Value{
    use crate::train::production_memory::{memory_snapshot,cuda_memory_snapshot};
    json!({"host":memory_snapshot(),"cuda_allocator":cuda_memory_snapshot(),
        "scope":"process RSS high-water since launch; CUDA allocator peaks since its last reset. Includes concurrent documents, diagnostics and checkpoint tensors; not per-document peaks."})
}

/// Counts retain their actual materialization step, never a vector-position label.
pub type StepCounts = (usize, [u64; 3]);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentScore {
    pub id: String, pub source: String, pub language: String, pub record_sha256: String,
    pub counts: Counts, pub seconds: f64,
    pub boundary_variants: BTreeMap<String,Counts>,
    pub missed_spans: Vec<Value>,
    pub step_counts:Vec<StepCounts>,
    pub refinement:crate::extract::RefinementDiagnostics,
    #[serde(default)]
    pub(super) proposed_selected_candidate_diagnostics:super::slot_diagnostics::SelectedCandidateDiagnostics,
    #[serde(default)]
    pub(super) diffusion:super::diffusion::DiffusionDocument,
}

impl DocumentScore {
    pub(super) fn no_readout(example:&ProductionExample,config:&crate::RelationExtractorConfig,reason:crate::extract::ExtractionExit,
        elapsed_ms:f64,refinement:crate::extract::RefinementDiagnostics)->Result<Self,String>{
        let diffusion=super::diffusion::DiffusionDocument::failed(example,config,reason,elapsed_ms,&refinement)?;
        let missed=diffusion.missed_without_readout.unwrap();
        let counts=Counts{fn_:missed,no_readout_misses:missed,tokens:example.tokenized.len() as u64,..Default::default()};
        Ok(Self{id:example.record.id.clone(),source:example.record.source.clone(),language:example.record.language.clone(),
            record_sha256:diffusion.record_sha256.clone(),counts,seconds:elapsed_ms/1000.,boundary_variants:Default::default(),missed_spans:vec![],
            step_counts:vec![],refinement,proposed_selected_candidate_diagnostics:Default::default(),diffusion})
    }
}

pub(super) fn reference_facts(example:&ProductionExample,config:&crate::RelationExtractorConfig)->BTreeSet<[usize;3]>{
    if let Some(facts)=&example.trusted_facts {return facts.iter().copied().collect();}
    example.gold.iter().filter(|g|g.label!=config.no_relation_label()).map(|g|[g.subject,g.object,g.label]).collect()
}
pub(super) fn digest(bytes:&[u8])->String {sha256_hex(&sha256(bytes))}

/// Shared native-1000-v2 extension: preserve all 216 referee rows, select 784 distinct new records.
/// The historical referee contains repeated rows; only the extension must be internally unique.
pub(crate) fn native_validation_extension(base:&[ProductionExample],pool:Vec<ProductionExample>)->Result<Vec<ProductionExample>,String> {
    if base.len()!=216 {return Err(format!("expected the fixed 216-document base, got {}",base.len()));}
    let keys:HashSet<_>=base.iter().map(|e|(e.record.source.as_str(),e.record.language.as_str(),e.record.id.as_str())).collect();
    let base_hashes:HashSet<_>=base.iter().map(|example|example.record.sha256()).collect();
    let mut extra:Vec<_>=pool.into_iter().filter(|e|!keys.contains(&(e.record.source.as_str(),e.record.language.as_str(),e.record.id.as_str())))
        .map(|e|(e.record.sha256(),e)).collect();
    extra.sort_unstable_by(|a,b|a.0.cmp(&b.0));
    // Duplicate released rows must not consume selection slots. Deduplicate before the cap.
    extra.dedup_by(|a,b|a.0==b.0);
    if extra.len()<784 {return Err("fewer than 784 unique native-validation extension records".into());}
    extra.truncate(784);
    let extra_hashes:HashSet<_>=extra.iter().map(|(hash,_)|hash.as_str()).collect();
    if extra_hashes.len()!=784 || extra_hashes.iter().any(|hash|base_hashes.contains(*hash)) {
        return Err("native-784 selection records must have unique hashes disjoint from all native-216 referee hashes".into());
    }
    Ok(extra.into_iter().map(|(_,example)|example).collect())
}
/// Resolve a frozen inventory against immutable validation bytes, without replacement or re-ranking.
fn frozen_cohort(path:&Path,options:&Options,extractor:&Extractor)->Result<(Vec<ProductionExample>,Value),String>{
    let bytes=std::fs::read(path).map_err(|e|e.to_string())?;
    let manifest:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
    if manifest["format"]!="diffusion-step0-cohort-v1"{return Err("unsupported frozen cohort format".into());}
    let source=manifest["source_file"].as_str().ok_or("frozen cohort lacks source_file")?;
    let source_bytes=std::fs::read(source).map_err(|e|e.to_string())?;
    if Some(digest(&source_bytes).as_str())!=manifest["source_sha256"].as_str(){return Err("frozen cohort source bytes changed".into());}
    let records=manifest["records"].as_array().ok_or("frozen cohort lacks records")?;
    if records.len()!=options.documents||records.is_empty(){return Err("frozen cohort record count differs from --documents".into());}
    let mut wanted=BTreeMap::new();
    for row in records{
        if row["source"]!="redocred"||row["language"]!="en"||!matches!(row["partition"].as_str(),Some("report"|"choosing")){
            return Err("frozen cohort requires partitioned English ReDocRED validation records".into());
        }
        let id=row["id"].as_str().ok_or("frozen cohort lacks id")?;
        if wanted.insert(id,row).is_some(){return Err("duplicate frozen cohort id".into());}
    }
    let labels=crate::schema_domain::native_label_indices(&extractor.config.ontology)?;
    use crate::train::production_data::{TrustedFactInventory,TrustedFactSplit};
    let inventory=options.trusted_inventory.as_ref().map(|path|TrustedFactInventory::load(path,&extractor.config.ontology)).transpose()?;
    if inventory.as_ref().map(|inventory|inventory.sha256.as_str())!=options.trusted_inventory_sha256.as_deref(){
        return Err("trusted inventory differs from its caller-provided sha256".into());
    }
    let mut found=BTreeMap::new();
    for line in source_bytes.split(|&byte|byte==b'\n').filter(|line|!line.is_empty()){
        let record:crate::data::Record=serde_json::from_slice(line).map_err(|e|e.to_string())?;
        if record.split!="validation"||record.source!="redocred"||record.language!="en"{return Err("non-validation source row in frozen cohort input".into());}
        let Some(row)=wanted.get(record.id.as_str())else{continue};
        if row["line_sha256"].as_str()!=Some(digest(line).as_str()){
            return Err(format!("frozen cohort record changed: {}",record.id));
        }
        let id=record.id.clone();
        let mut example=crate::train::production_data::prepare_example(record,&extractor.tokenizer,&labels,extractor.config.encoder.max_tokens)?
            .ok_or_else(||format!("frozen cohort record exceeds encoder capacity: {id}; no replacement permitted"))?;
        if let Some(inventory)=&inventory {inventory.apply(&mut example,TrustedFactSplit::Scoring)?;}
        if found.insert(id,example).is_some(){return Err("duplicate frozen cohort source id".into());}
    }
    let examples=records.iter().map(|row|{
        let id=row["id"].as_str().expect("checked id");
        found.remove(id).ok_or_else(||format!("missing frozen cohort record {id}"))
    }).collect::<Result<Vec<_>,_>>()?;
    let records=records.iter().zip(&examples).map(|(row,example)|{
        let mut row=row.clone();row["record_sha256"]=example.record.sha256().into();row
    }).collect::<Vec<_>>();
    Ok((examples,json!({"name":"diffusion-step0-cohort-v1","seed":COHORT_SEED,"sha256":digest(&serde_json::to_vec(&records).map_err(|e|e.to_string())?),
        "manifest_sha256":digest(&bytes),"manifest":manifest,"records":records,"split":"validation","record_rows":records.len(),
        "unique_record_hashes":records.len(),"duplicate_record_rows":0,"selection":"frozen choosing/report inventory; source bytes and exact line hashes verified; Rust canonical record hashes recorded; no replacements",
        "checked_diagnostics":false,"test_splits_opened":false})))
}

/// The 216 cohort is exactly the prior bottom-eight-per-native-shard cohort.
/// The 1,000 cohort retains all of it, adding bottom-hash documents from a larger per-shard pool.
pub(super) fn cohort(options:&Options, extractor:&Extractor)->Result<(Vec<ProductionExample>,Value),String> {
    if let Some(path)=&options.cohort_manifest{return frozen_cohort(path,options,extractor);}
    let loader=LoaderConfig {
        prepared_root:options.prepared_root.clone(), checked_root:PathBuf::new(),
        tokenizer_config:options.bundle.join(TOKENIZER_CONFIG_FILE),
        max_tokens:extractor.config.encoder.max_tokens,documents_per_batch:1,tokens_per_batch:0,
        workers:6,seed:COHORT_SEED,training_tokens:0,train_indefinitely:false,allocation_recovery:None,
        trusted_inventory:options.trusted_inventory.clone(),trusted_inventory_sha256:options.trusted_inventory_sha256.clone(),
    };
    let per_shard=if options.documents==54 {2}else{8};
    let expected=if options.documents==54 {54}else{216};
    let base=fixed_native_validation(&loader,&extractor.config.ontology,per_shard)?;
    if base.examples.len()!=expected {
        return Err(format!("fixed native cohort changed: expected {expected} usable documents, found {}; skipped {:?}",base.examples.len(),base.skipped));
    }
    let mut examples=base.examples;
    let mut skipped=base.skipped;
    if options.documents==1000 {
        let larger=fixed_native_validation(&loader,&extractor.config.ontology,128)?;
        skipped=larger.skipped;
        examples.extend(native_validation_extension(&examples,larger.examples)?);
    }
    let records:Vec<_>=examples.iter().map(|e|json!({"source":e.record.source,"language":e.record.language,
        "id":e.record.id,"record_sha256":e.record.sha256()})).collect();
    let identity=digest(&serde_json::to_vec(&records).expect("cohort serializes"));
    let unique_records=records.iter().map(|record|record["record_sha256"].as_str().expect("record hash")).collect::<HashSet<_>>().len();
    Ok((examples,json!({"name":match options.documents {54=>"native-54-v1",216=>"native-216-v1",_=>"native-1000-v2"},"seed":COHORT_SEED,
        "sha256":identity,"records":records,"skipped":skipped,"split":"validation",
        "record_rows":records.len(),"unique_record_hashes":unique_records,"duplicate_record_rows":records.len()-unique_records,
        "selection":if options.documents==54 {"two bottom-hash examples per native validation shard"}else{"unchanged bottom-eight-per-native-shard referee; extension canonical-record-sha256 order after exclusion and deduplication"},
        "checked_diagnostics":false,"test_splits_opened":false})))
}

/// Exact source-byte mention alternatives only; ambiguous native identities remain a union.
pub fn exact_entity_matches(record:&crate::data::Record,
    mentions:impl Clone+Iterator<Item=(usize,usize)>)->Vec<usize> {
// Simplification X18 (task adaptation): proposed mentions match native entities only by exact raw-byte interval; overlap/approximate textual matches are not credited.
    record.entities.iter().enumerate().filter(|(_,gold)|
        gold.mentions.iter().any(|m|mentions.clone().any(|span|span==(m.start,m.end))))
        .map(|(index,_)|index).collect()
}

pub(super) fn native_entities(example:&ProductionExample,extraction:&Extraction,provided:bool)->HashMap<String,Vec<usize>> {
    extraction.output.entities.iter().map(|entity| {
        let mapped=if provided {
            entity.id.strip_prefix('e').and_then(|id|id.parse::<usize>().ok())
                .filter(|&i|i<example.record.entities.len()).into_iter().collect()
        } else {
            exact_entity_matches(&example.record,std::iter::once((entity.span.start(),entity.span.end()))
                .chain(entity.mentions.iter().flatten().map(|span|(span.start(),span.end()))))
        };
        (entity.id.clone(),mapped)
    }).collect()
}

/// Group inventories measure coverage; a fact is scored only on its own selected mentions.
pub(super) fn native_slot_matches<'a>(example:&ProductionExample,slot:&crate::extract::SlotReport,provided:bool,
    bank:&'a HashMap<String,Vec<usize>>)->(std::borrow::Cow<'a,[usize]>,std::borrow::Cow<'a,[usize]>){
    use std::borrow::Cow;
    if provided{
        (Cow::Borrowed(bank.get(&slot.subject_entity_id).map(Vec::as_slice).unwrap_or(&[])),
            Cow::Borrowed(bank.get(&slot.object_entity_id).map(Vec::as_slice).unwrap_or(&[])))
    }else{
        (Cow::Owned(exact_entity_matches(&example.record,std::iter::once((slot.subject_span.start(),slot.subject_span.end())))),
            Cow::Owned(exact_entity_matches(&example.record,std::iter::once((slot.object_span.start(),slot.object_span.end())))))
    }
}

/// Public source-rated extraction metric shared by production and the standalone referee.
pub fn extraction_counts(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->[u64;3]{
    let counts=score(example,extraction,config,extraction.mode==ExtractionMode::ProvidedEntities);
    [counts.tp,counts.fp,counts.fn_]
}

/// Error buckets partition false-negative triples, not seed slots: moved/duplicate slots can rescue a triple.
fn missed_bucket(covered:bool,endpoints_decoded:bool)->usize {
    if !covered {0} else if !endpoints_decoded {1} else {2}
}
pub(super) fn score(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig,provided:bool)->Counts {
    let decisions=extraction.output_diagnostics;
    let mut c=Counts{tokens:example.tokenized.len() as u64,query_slots:decisions.queries,
        boundary_no_answer:decisions.boundary_no_answer,hard_repaired:decisions.hard_repaired,..Default::default()};
    let gold_spans:BTreeSet<_>=example.record.entities.iter().flat_map(|e|e.mentions.iter().map(|m|(m.start,m.end))).collect();
    let spans:BTreeSet<_>=extraction.output.entities.iter().flat_map(|e|
        std::iter::once((e.span.start(),e.span.end())).chain(e.mentions.iter().flatten().map(|m|(m.start(),m.end())))).collect();
    c.span_matched=gold_spans.intersection(&spans).count() as u64;
    c.span_gold=gold_spans.len() as u64;c.decoded_spans=spans.len() as u64;
    let bank=native_entities(example,extraction,provided&&extraction.mode==ExtractionMode::ProvidedEntities);
    let present:HashSet<_>=bank.values().flatten().copied().collect();
    let nr=config.no_relation_label();
    let gold=reference_facts(example,config);
    let pairs:HashSet<_>=gold.iter().map(|&[s,o,_]|(s,o)).collect();
    c.pair_gold=pairs.len() as u64;
    c.pair_covered=pairs.iter().filter(|&&(s,o)|present.contains(&s)&&present.contains(&o)).count() as u64;
    let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
    let labels=crate::schema_domain::schema_label_indices(config,&example.output_schema).expect("validated native output schema");
    let mut predicted=BTreeSet::new();let mut endpoints=HashSet::new();
    let mut linked_mapped=BTreeMap::new();
    for slot in &extraction.slots {
        let label=labels[slot.predicate_id.as_str()];
        let (subjects,objects)=native_slot_matches(example,slot,provided&&extraction.mode==ExtractionMode::ProvidedEntities,&bank);
        let mut scored=false;
        for &s in subjects.iter(){for &o in objects.iter(){
            endpoints.insert((s,o));
            // Simplification X23 (task adaptation): on partial records, score only candidate pairs with a known judgment; an unjudged emitted fact is not silently counted false. Trusted complete lists score all facts.
            if example.trusted_facts.is_some()||(rated.contains(&(s,o))&&example.record.relation_judgement(s,o,&slot.predicate_id).is_some()){
                scored=true;if slot.emitted&&label!=nr{predicted.insert([s,o,label]);}
            }
        }}
        if slot.emitted&&label!=nr{
            c.emitted_positive_slots+=1;
            if example.trusted_facts.is_some(){
                *linked_mapped.entry([&slot.subject_entity_id,&slot.predicate_id,&slot.object_entity_id]).or_insert(false)|=scored;
            }else if !scored{c.unscored_positive_slots+=1;}
        }
    }
    c.tp=predicted.intersection(&gold).count() as u64;
    c.fp=predicted.difference(&gold).count() as u64+linked_mapped.values().filter(|mapped|!**mapped).count() as u64;
    c.fn_=gold.difference(&predicted).count() as u64;
    for &[s,o,_] in gold.difference(&predicted) {
        match missed_bucket(present.contains(&s)&&present.contains(&o),endpoints.contains(&(s,o))) {
            0=>c.missing_span+=1,1=>c.wrong_boundary_or_no_answer+=1,_=>c.wrong_relation+=1,
        }
    }
    assert_eq!(c.missing_span+c.wrong_boundary_or_no_answer+c.wrong_relation,c.fn_,
        "false-negative diagnostic buckets must agree with strict selected-mention triple scoring");
    c
}


#[cfg(test)]
/// Validation-only exact per-fact scoring; learned groups never lend an endpoint identity.
pub(super) fn step_counts(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->Vec<StepCounts>{
    super::diffusion::DiffusionDocument::from_extraction(example,extraction,config,None).unwrap().steps.into_iter()
        .map(|step|(step.step,step.counts)).collect()
}
/// Descriptive by-call totals over observed readouts only. Paired cohort
/// metrics instead select each document's own endpoints in `diffusion`.
pub(super) fn aggregate_step_counts<'a>(documents:impl Iterator<Item=&'a [StepCounts]>)->Vec<StepCounts>{
    let mut totals=BTreeMap::<usize,[u64;3]>::new();
    for &(step,counts) in documents.flatten(){
        for (total,n) in totals.entry(step).or_default().iter_mut().zip(counts){*total+=n;}
    }
    totals.into_iter().collect()
}
pub(super) fn step_curve(counts:&[StepCounts])->Value{
    json!(counts.iter().map(|&(step,[tp,fp,fn_])|json!({"step":step,"tp":tp,"fp":fp,"fn":fn_,
        "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn_),"f1":ratio(2*tp,2*tp+fp+fn_)})).collect::<Vec<_>>())
}

pub(super) fn percentile(values:&[f64],p:f64)->f64 {
    if values.is_empty() {return 0.0;}
    let position=p*(values.len()-1) as f64;let low=position.floor() as usize;let high=position.ceil() as usize;
    values[low]+(values[high]-values[low])*(position-low as f64)
}
pub(super) fn aggregate(documents:&[&DocumentScore],samples:usize,seed:u64,wall_seconds:Option<f64>)->Value {
    let mut total=Counts::default();
    let mut groups=BTreeMap::<&str,Counts>::new();
    for document in documents{
        total.add(&document.counts);
        groups.entry(&document.record_sha256).or_default().add(&document.counts);
    }
    let groups:Vec<_>=groups.into_values().collect();
    let mut rng=StdRng::seed_from_u64(seed);
    let mut draws:[Vec<f64>;8]=std::array::from_fn(|_|Vec::with_capacity(samples));
    for _ in 0..samples {
        let mut c=Counts::default();
        for _ in 0..groups.len(){c.add(&groups[rng.random_range(0..groups.len())]);}
        for (v,m) in draws.iter_mut().zip(c.metrics()) {v.push(m);}
    }
    let mut metrics=serde_json::Map::new();
    for ((name,value),mut values) in ["tp","fp","fn","precision","recall","f1","span_recall","relation_pair_coverage"]
        .into_iter().zip(total.metrics()).zip(draws) {
        values.sort_by(f64::total_cmp);
        metrics.insert(name.into(),json!({"value":value,"ci95":[percentile(&values,0.025),percentile(&values,0.975)]}));
    }
    let mut times:Vec<_>=documents.iter().map(|d|d.seconds).collect();times.sort_by(f64::total_cmp);
    let sum_seconds:f64=times.iter().sum();
    let mut refinement=crate::extract::RefinementDiagnostics::default();
    let steps=aggregate_step_counts(documents.iter().map(|document|document.step_counts.as_slice()));
    let mut selected_diagnostics=super::slot_diagnostics::SelectedCandidateDiagnostics::default();
    for document in documents{
        refinement.add(&document.refinement);
        selected_diagnostics.add(&document.proposed_selected_candidate_diagnostics);
    }
    let report=json!({"documents":documents.len(),"canonical_document_clusters":groups.len(),"counts":total,"metrics":metrics,
        "refinement":refinement.report(),"per_step":step_curve(&steps),
        "diffusion":super::diffusion::report(documents.iter().map(|document|&document.diffusion),samples,seed),
        "proposed_selected_candidate_diagnostics":selected_diagnostics.report(),
        "latency":{"document_seconds_sum":sum_seconds,"mean_seconds":if times.is_empty(){0.0}else{sum_seconds/times.len() as f64},
            "p50_seconds":percentile(&times,0.5),"p95_seconds":percentile(&times,0.95),
            "mode_wall_seconds":wall_seconds,"tokens_per_wall_second":wall_seconds.map(|s|total.tokens as f64/s),
            "gpu_hours":wall_seconds.map(|s|s/3600.0)}});
    report
}
pub(super) fn slices(documents:&[DocumentScore],samples:usize,seed:u64,source:bool)->BTreeMap<String,Value> {
    let mut groups:BTreeMap<String,Vec<&DocumentScore>>=BTreeMap::new();
    for d in documents {groups.entry(if source {d.source.clone()} else {d.language.clone()}).or_default().push(d);}
    groups.into_iter().map(|(key,docs)|(key,aggregate(&docs,samples,seed,None))).collect()
}

/// Keep a fixed number of documents in flight even when GPU waits re-enter Rayon.
/// Each scoped stream evaluates its documents sequentially; input order is preserved.
pub(super) fn document_map<I: Sync, O: Send>(
    pool: &rayon::ThreadPool, items: &[I], streams: usize,
    evaluate: &(impl Fn(&I) -> Result<O, String> + Sync),
) -> Result<Vec<O>, String> {
    if streams == 0 { return Err("evaluation streams must be positive".into()); }
    // Keep encoder, refinement and readouts on the creating thread for explicit serial execution.
    if streams==1{return items.iter().map(evaluate).collect();}
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(streams);
        for worker in 0..streams {
            handles.push(scope.spawn(move || pool.install(|| items.iter().enumerate()
                .skip(worker).step_by(streams).map(|(index, item)|
                    evaluate(item).map(|score| (index, score))).collect::<Result<Vec<_>, String>>())));
        }
        let mut scored = Vec::with_capacity(items.len());
        for handle in handles {
            scored.extend(handle.join().map_err(|_| "evaluation worker panicked")??);
        }
        scored.sort_unstable_by_key(|(index, _)| *index);
        Ok(scored.into_iter().map(|(_, score)| score).collect())
    })
}

/// Consecutive examples whose rows (documents × trajectories, each padded to the batch's longest
/// document) fit `max_padded_tokens`; a document over the budget forms a batch of its own.
pub(crate) fn extraction_batches(examples:&[ProductionExample],trajectories:usize,max_padded_tokens:usize)->Vec<std::ops::Range<usize>>{
    let mut batches=Vec::new();let (mut start,mut longest)=(0,0);
    for (index,example) in examples.iter().enumerate() {
        let tokens=longest.max(example.tokenized.len());
        if index>start && (index+1-start)*trajectories*tokens>max_padded_tokens {
            batches.push(start..index);start=index;longest=example.tokenized.len();
        } else {longest=tokens;}
    }
    if start<examples.len() {batches.push(start..examples.len());}
    batches
}

/// Invalid supplied entity inputs are counted diagnostic skips. Backend, numerical,
/// and internal errors still fail either mode; proposed documents are never skipped.
/// `evaluate` extracts one batch of `batches` (ranges of `examples`) and returns one result per
/// document, in order.
pub(super) fn mode_document_map<O:Send>(pool:&rayon::ThreadPool,examples:&[ProductionExample],
    streams:usize,mode:ExtractionMode,batches:&[std::ops::Range<usize>],
    evaluate:&(impl Fn(&[ProductionExample])->Vec<Result<O,ExtractError>>+Sync))
    ->Result<(Vec<O>,Vec<Value>),String>{
    let finished=std::sync::atomic::AtomicUsize::new(0);let started=Instant::now();let total=examples.len();
    let outcomes=document_map(pool,batches,streams,&|range:&std::ops::Range<usize>|{
        let batch=&examples[range.clone()];
        let results=evaluate(batch);
        if results.len()!=batch.len() {return Err(format!("{mode:?}: a batch of {} documents returned {} results",batch.len(),results.len()));}
        let outcomes=batch.iter().zip(results).map(|(example,result)|match result {
            Ok(document)=>Ok(Ok(document)),
            Err(error) if mode==ExtractionMode::ProvidedEntities&&matches!(error,ExtractError::Entity(_))=>Ok(Err(json!({
                "mode":mode,"id":example.record.id,"source":example.record.source,
                "language":example.record.language,"split":example.record.split,"error":error.to_string()}))),
            Err(error)=>Err(format!("{mode:?}/{}/{}/{}: {error}",example.record.source,example.record.language,example.record.id)),
        }).collect::<Result<Vec<_>,String>>()?;
        let done=finished.fetch_add(batch.len(),std::sync::atomic::Ordering::Relaxed)+batch.len();let elapsed=started.elapsed().as_secs_f64();
        eprintln!("{mode:?} {done}/{total} documents, {elapsed:.0} s elapsed, about {:.0} s remaining",elapsed/done as f64*(total-done) as f64);
        Ok(outcomes)
    })?;
    let mut documents=Vec::with_capacity(total);let mut failures=Vec::new();
    for outcome in outcomes.into_iter().flatten() {match outcome {Ok(document)=>documents.push(document),Err(failure)=>failures.push(failure)}}
    Ok((documents,failures))
}

/// Extract one batch of examples together (provided mode: each record's entities and facts) and
/// return each example's extraction and, with `measure_gold`, gold likelihood, in order.
pub(crate) fn extract_batch(extractor:&Extractor,relations:&burn::prelude::Tensor<2>,batch:&[ProductionExample],mode:ExtractionMode,
    measure_gold:bool,limits:&dyn Fn(&ProductionExample)->Result<ExtractionLimits,String>)
    ->Vec<Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>>{
    let provided=mode==ExtractionMode::ProvidedEntities;
    let entities=batch.iter().map(|example|if provided {example.record.entities.iter().map(|entity|EntityMentions {
        id:format!("e{}",entity.id),mentions:entity.mentions.iter().map(|m|SpanInput {start_byte:m.start,end_byte:m.end}).collect()
    }).collect()} else {Vec::new()}).collect::<Vec<Vec<_>>>();
    let facts=batch.iter().map(|example|provided.then(||crate::guidance::record_facts(&example.record))).collect::<Vec<_>>();
    let mut results:Vec<Option<Result<_,ExtractError>>>=(0..batch.len()).map(|_|None).collect();
    let (mut requests,mut indices)=(Vec::with_capacity(batch.len()),Vec::with_capacity(batch.len()));
    for (index,example) in batch.iter().enumerate() {
        match limits(example) {
            Ok(limits)=>{requests.push(ExampleRequest{example,provided:provided.then_some(entities[index].as_slice()),mode,
                facts:facts[index].as_deref(),limits});indices.push(index);},
            Err(error)=>results[index]=Some(Err(ExtractError::Output(error))),
        }
    }
    for (index,result) in indices.into_iter().zip(extractor.extract_examples(&requests,relations,measure_gold)) {results[index]=Some(result);}
    results.into_iter().map(|result|result.expect("every example has a result")).collect()
}

pub(super) fn report_mode_coverage(report:&mut Value,evaluated:usize,failures:Vec<Value>){
    let object=report.as_object_mut().expect("mode report");
    let status=if failures.is_empty(){"complete"}else if evaluated==0{"failed"}else{"partial"};
    object.insert("status".into(),status.into());
    object.insert("documents_total".into(),(evaluated+failures.len()).into());
    object.insert("documents_evaluated".into(),evaluated.into());
    object.insert("documents_skipped".into(),failures.len().into());
    object.insert("failures".into(),Value::Array(failures));
    object.insert("metric_scope".into(),"all evaluated documents, including forced exits without a legal readout; skipped diagnostic inputs listed separately".into());
}

/// Recall over every document and precision over the exhaustively judged documents only (where
/// an emitted unlabelled fact is known false), each with the documents it rests on, in order.
pub(super) fn recall_and_exhaustive_precision<'a>(documents:impl Iterator<Item=(&'a str,bool,&'a Counts)>)->Value{
    let (mut all,mut exhaustive)=(Counts::default(),Counts::default());
    let (mut recall_documents,mut precision_documents)=(Vec::new(),Vec::new());
    for (id,judged,counts) in documents {
        all.add(counts);recall_documents.push(id);
        if judged {exhaustive.add(counts);precision_documents.push(id);}
    }
    json!({"recall":{"value":ratio(all.tp,all.tp+all.fn_),"true_positives":all.tp,"missed":all.fn_,"documents":recall_documents},
        "exhaustive_precision":{"value":(!precision_documents.is_empty()).then(||ratio(exhaustive.tp,exhaustive.tp+exhaustive.fp)),
            "true_positives":exhaustive.tp,"false_positives":exhaustive.fp,"documents":precision_documents},
        "semantics":"recall: references recovered over every evaluated document; exhaustive_precision: emitted facts that are gold over record-level trusted scoring members only; an unjudged partial-record prediction is not a negative"})
}

pub fn evaluate(options:&Options)->Result<Evaluation,String> {
    if (options.cohort_manifest.is_none()&&!matches!(options.documents,54|216|1000))||options.bootstrap_samples<100||options.threads==0 {
        return Err("documents must be 54, 216 or 1000 unless a frozen cohort is supplied; bootstrap >=100; threads positive".into());
    }
    let started=Instant::now();
    let executable=std::env::current_exe().map_err(|e|e.to_string())?;
    let evaluator_sha256=crate::train::checkpoint_bundle::checksum(&executable).map_err(|e|e.to_string())?;
    let mut extractor=Extractor::from_bundle(&options.bundle).map_err(|e|e.to_string())?;
    let bundle_manifest_sha256=crate::train::checkpoint_bundle::checksum(&options.bundle.join(MANIFEST_FILE))
        .map_err(|error|error.to_string())?;
    // Captures the retained candidate pool for loss-stage accounting; selection is unchanged.
    extractor.capture_diagnostics=true;
    let (examples,cohort)=cohort(options,&extractor)?;
    let budgets=options.budgets()?;
    // The checkpoint and definition inventory are immutable for this evaluation.
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&dre_core::gpu_device())?;
    let pool=rayon::ThreadPoolBuilder::new().num_threads(options.threads).build().map_err(|e|e.to_string())?;
    let mut modes=serde_json::Map::new();
    let mut tuple_documents=Vec::with_capacity(examples.len());
    for (name,mode,provided) in [
        ("provided_entities",ExtractionMode::ProvidedEntities,true),
        ("proposed_entities",ExtractionMode::ProposedEntities,false),
    ].into_iter().filter(|&(_,_,provided)|!(options.proposed_only&&provided)) {
        let mode_started=Instant::now();
        let evaluate_document=|example:&ProductionExample,result:Result<(Extraction,Option<DocumentGoldLikelihood>),ExtractError>|
            ->Result<(DocumentScore,Option<super::loss_stages::LossDocument>,Option<Vec<EmittedTuple>>),ExtractError> {
            // Both entity modes measure the labelled facts on their actual first and last calls.
            let (extraction,likelihood)=match result{
                Err(ExtractError::NoReadout{reason,refinement,elapsed_ms})=>return Ok((DocumentScore::no_readout(example,&extractor.config,
                    reason,elapsed_ms,*refinement).map_err(ExtractError::Output)?,None,None)),
                other=>other?,
            };
            let seconds=extraction.elapsed_ms/1000.;
            let gold_likelihood=likelihood;
            let diagnostics_phase=dre_core::profile::component("eval_document_diagnostics",dre_core::gpu_device);
            let diffusion=super::diffusion::DiffusionDocument::from_extraction(example,&extraction,&extractor.config,gold_likelihood.as_ref()).map_err(ExtractError::Output)?;
            let (boundary_variants,missed_spans)=super::boundaries::diagnostics(example,&extraction,&extractor.config);
            let loss=super::loss_stages::LossDocument::from_extraction(example,&extraction,&extractor.config,gold_likelihood);
            let tuples=if mode==ExtractionMode::ProposedEntities {emitted_tuples(&extraction)}else{Vec::new()};
            let counts=score(example,&extraction,&extractor.config,provided);
            let selected=super::slot_diagnostics::SelectedCandidateDiagnostics::from_extraction(example,&extraction,&counts);
            let document=DocumentScore {id:example.record.id.clone(),source:example.record.source.clone(),language:example.record.language.clone(),
                record_sha256:example.record.sha256(),counts,seconds,boundary_variants,missed_spans,
                step_counts:diffusion.steps.iter().map(|step|(step.step,step.counts)).collect(),diffusion,
                proposed_selected_candidate_diagnostics:selected,
                refinement:extraction.refinement};
            drop(diagnostics_phase);
            Ok((document,Some(loss),Some(tuples)))
        };
        let evaluate_batch=|batch:&[ProductionExample]|extract_batch(&extractor,&relations,batch,mode,options.gold_likelihood,
            &|example|options.limits(budgets.as_ref(),example)).into_iter().zip(batch)
            .map(|(result,example)|evaluate_document(example,result)).collect::<Vec<_>>();
        let batches=extraction_batches(&examples,extractor.config.guidance.readout_trajectories,options.max_padded_tokens);
        let (scored,failures)=mode_document_map(&pool,&examples,options.threads,mode,&batches,&evaluate_batch)?;
        let mut documents=Vec::with_capacity(scored.len());
        let mut losses=Vec::with_capacity(scored.len());
        for (document,loss,tuples) in scored {
            if mode==ExtractionMode::ProposedEntities {
                tuple_documents.push(TupleDocument {source:document.source.clone(),language:document.language.clone(),
                    id:document.id.clone(),record_sha256:document.record_sha256.clone(),tuples});
            }
            documents.push(document);
            losses.extend(loss);
        }
        let wall=mode_started.elapsed().as_secs_f64();
        let refs:Vec<_>=documents.iter().collect();
        let mut overall=aggregate(&refs,options.bootstrap_samples,options.bootstrap_seed,Some(wall));
        if documents.is_empty()&&!failures.is_empty(){overall["metrics"]=Value::Null;}
        eprintln!("{name}: {}",overall["metrics"]);
        let mut boundary_variants=BTreeMap::new();
        for name in ["iou_ge_0_5","containment","trim_punctuation_quotes_english_articles"] {
            let relaxed:Vec<_>=documents.iter().map(|d|DocumentScore {
                id:d.id.clone(),source:d.source.clone(),language:d.language.clone(),record_sha256:d.record_sha256.clone(),
                counts:d.boundary_variants.get(name).unwrap_or(&d.counts).clone(),seconds:d.seconds,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),
                step_counts:Vec::new(),refinement:Default::default(),proposed_selected_candidate_diagnostics:Default::default(),diffusion:Default::default(),
            }).collect();
            let refs:Vec<_>=relaxed.iter().collect();
            boundary_variants.insert(name,aggregate(&refs,options.bootstrap_samples,options.bootstrap_seed,None));
        }
        let mut missing_span_categories:BTreeMap<String,u64>=BTreeMap::new();
        for missed in documents.iter().flat_map(|d|&d.missed_spans) {
            *missing_span_categories.entry(missed["category"].as_str().expect("category").into()).or_default()+=1;
        }
        let coverage=recall_and_exhaustive_precision(documents.iter()
            .map(|document|(document.id.as_str(),document.diffusion.exhaustive,&document.counts)));
        let mut report=json!({"overall":overall,"recall_and_exhaustive_precision":coverage,"loss_stages":super::loss_stages::report(&losses),
            "diagnostics":{"boundary_variants":boundary_variants,"missing_span_categories":missing_span_categories,
                "warning":"NON-PRIMARY; permissive many-to-many endpoint matching is optimistic and can match broad spans to several gold entities; unknown pairs remain unscored",
                "missing_span_category_precedence":"inside source token piece (now representable); same text at unannotated decoded occurrence; any overlapping decoded span; no overlap; flags retained; same string does not prove entity identity"},
            "by_source":slices(&documents,options.bootstrap_samples,options.bootstrap_seed,true),
            "by_language":slices(&documents,options.bootstrap_samples,options.bootstrap_seed,false),
            "documents":documents});
        report_mode_coverage(&mut report,documents.len(),failures);
        if !options.gold_likelihood {
            super::diffusion::omit_gold_likelihood(&mut report);
            report["gold_likelihood"]=GOLD_LIKELIHOOD_NOT_MEASURED.into();
        }
        modes.insert(name.into(),report);
    }

    let cohort_records=cohort["records"].as_array().expect("cohort has its ordered record inventory");
    if tuple_documents.len()!=cohort_records.len()||!tuple_documents.iter().zip(cohort_records).all(|(document,record)|
        record["source"].as_str()==Some(document.source.as_str())
            &&record["language"].as_str()==Some(document.language.as_str())
            &&record["id"].as_str()==Some(document.id.as_str())
            &&record["record_sha256"].as_str()==Some(document.record_sha256.as_str())) {
        return Err("proposed tuple sidecar documents do not match the ordered batch cohort".into());
    }
    let manifest=extractor.manifest.as_ref().expect("loaded bundle manifest");
    let model_sha256=manifest.files.iter().find(|file|file.file==WEIGHTS_FILE)
        .expect("verified bundle manifest contains model weights").sha256.clone();
    let proposed_tuples=ProposedTupleSidecar {
        version:1,
        kind:"proposed_entity_relation_tuples",
        manifest:TupleProvenance {
            bundle_manifest_sha256,
            model_sha256,
            evaluator_sha256:evaluator_sha256.clone(),
            cohort:TupleCohort {
                name:cohort["name"].as_str().expect("cohort has a name").into(),
                seed:cohort["seed"].as_u64().expect("cohort has a seed"),
                sha256:cohort["sha256"].as_str().expect("cohort has a digest").into(),
                split:cohort["split"].as_str().expect("cohort has a split").into(),
                record_rows:cohort["record_rows"].as_u64().expect("cohort has a row count") as usize,
            },
        },
        documents:tuple_documents,
    };
    let report=json!({"version":3,"bundle":options.bundle,"manifest":manifest,
        "evaluator_sha256":evaluator_sha256,
        "model_sha256":manifest.files.iter().find(|f|f.file==WEIGHTS_FILE).map(|f|&f.sha256),
        "posterior_policy_sha256":extractor.config.posterior_policy_sha256(),
        "candidate_selection_policy":crate::config::CANDIDATE_SELECTION_POLICY,
        "trusted_inventory":options.trusted_inventory,"trusted_inventory_sha256":options.trusted_inventory_sha256,"deadlines":options.deadlines,
        "gold_likelihood":if options.gold_likelihood {"measured"} else {GOLD_LIKELIHOOD_NOT_MEASURED},
        "deadline_ns_by_record":budgets.as_ref().map(|durations|durations.iter().map(|(hash,duration)|(hash,duration.as_nanos())).collect::<BTreeMap<_,_>>()),
        "max_calls":options.max_calls,
        "memory":process_memory_report(),
        "local_attention_radius":dre_attention::LOCAL_ATTENTION_RADIUS,"local_attention_policy":crate::config::LOCAL_ATTENTION_POLICY,
        "query_policy":{"canvas":"adaptive slot births from zero; local EMPTY","max_slots":options.max_slots,"max_calls":options.max_calls},"cohort":cohort,"modes":modes,
        "provided_inference":{"kind":"same_adaptive_extraction_with_supplied_entity_inventory","calibration":"not applied"},
        "bootstrap":{"unit":"canonical record hash clusters preserving repeated referee row exposures","samples":options.bootstrap_samples,"seed":options.bootstrap_seed,
            "method":"deterministic percentile cluster bootstrap; same canonical document draws across modes; slice-local resampling",
            "zero_denominator":"zero; empty slices omitted"},
        "latency":{"threads":options.threads,"total_wall_seconds":started.elapsed().as_secs_f64(),
            "document_execution":if options.threads==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "scope":"per-document extraction measures source encoding through completed legal readout, including overrun, excluding separate gold diagnostics; mode wall includes diagnostics and contention"},
        "semantics":{"scoring":"source-rated entity-pair label-set triples; unknown pairs NEVER negatives; duplicate triples deduplicated",
            "precision_limit":"Unjudged predictions on partial records are not negatives. On the record-level trusted scoring intersection, a distinct linked prediction whose endpoints never map is a false positive.",
            "pair_coverage":"unique positive gold ordered entity pairs; any exact raw mention alternative suffices for each endpoint",
            "error_buckets":"false-negative triples partition: no completed legal readout; missing decoded span; endpoints present but never selected together; otherwise wrong relation or terminal duplicate/projection",
            "output_counters":"first and terminal completed legal model outputs per document, including natural empty; forced exits without output retain every reference in recall",
            "span_recall":"unique exact raw gold mentions in the output entity inventory, including aliases; not coverage of every query; provided inputs are diagnostic only",
            "calibration":"not fitted or applied; configured label decisions and guidance unchanged"}});
    Ok(Evaluation {report,proposed_tuples})
}

fn tuple_sidecar_path(report_path:&Path)->Result<PathBuf,String> {
    let filename=report_path.file_stem().or_else(||report_path.file_name())
        .ok_or_else(||format!("{} has no report filename",report_path.display()))?;
    let mut sidecar_name=OsString::from(filename);
    sidecar_name.push(".proposed-tuples.json");
    Ok(report_path.with_file_name(sidecar_name))
}

fn write_atomic(path:&Path,bytes:&[u8])->Result<(),String> {
    static NEXT_TEMP:AtomicU64=AtomicU64::new(0);
    let parent=path.parent().filter(|parent|!parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|error|format!("{}: {error}",parent.display()))?;
    let filename=path.file_name().ok_or_else(||format!("{} has no filename",path.display()))?;
    loop {
        let mut temporary_name=OsString::from(".");
        temporary_name.push(filename);
        temporary_name.push(format!(".{}.{}.tmp",std::process::id(),NEXT_TEMP.fetch_add(1,Ordering::Relaxed)));
        let temporary=parent.join(temporary_name);
        let mut file=match OpenOptions::new().write(true).create_new(true).open(&temporary) {
            Ok(file)=>file,
            Err(error) if error.kind()==std::io::ErrorKind::AlreadyExists=>continue,
            Err(error)=>return Err(format!("{}: {error}",temporary.display())),
        };
        let result=file.write_all(bytes).and_then(|()|file.sync_all());
        drop(file);
        if let Err(error)=result {
            let _=std::fs::remove_file(&temporary);
            return Err(format!("{}: {error}",temporary.display()));
        }
        if let Err(error)=std::fs::rename(&temporary,path) {
            let _=std::fs::remove_file(&temporary);
            return Err(format!("{}: {error}",path.display()));
        }
        return Ok(());
    }
}

pub fn write_evaluation(report_path:&Path,evaluation:&Evaluation)->Result<(),String> {
    write_report(report_path,&evaluation.report)?;
    let sidecar_path=tuple_sidecar_path(report_path)
        .map_err(|error|format!("report was written to {} but proposed tuple sidecar path failed: {error}",report_path.display()))?;
    let mut bytes=serde_json::to_vec_pretty(&evaluation.proposed_tuples).map_err(|error|format!(
        "report was written to {} but proposed tuple sidecar serialization failed: {error}",report_path.display()))?;
    bytes.push(b'\n');
    write_atomic(&sidecar_path,&bytes).map_err(|error|format!(
        "report was written to {} but proposed tuple sidecar {} could not be finalized: {error}",
        report_path.display(),sidecar_path.display()))?;
    Ok(())
}

pub fn write_report(path:&Path,report:&Value)->Result<(),String> {
    if let Some(parent)=path.parent().filter(|p|!p.as_os_str().is_empty()) {std::fs::create_dir_all(parent).map_err(|e|e.to_string())?;}
    std::fs::write(path,serde_json::to_vec_pretty(report).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Calls of the fixture extractions; a test choice, not a model quantity.
    const FIXTURE_CALLS:usize=12;
    #[cfg(feature="cuda")]
    #[test]
    #[ignore="requires managed CUDA, explicit real bundle and saved production options"]
    fn native54_real_bundle_step_diagnostics_and_document_cost_gpu(){
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let bundle=PathBuf::from(std::env::var_os("DRE_INTEGRATION_BUNDLE").expect("immutable converted real bundle"));
        let saved:crate::train::production_loop::ProductionOptions=serde_json::from_slice(&std::fs::read(
            std::env::var_os("DRE_INTEGRATION_OPTIONS").expect("saved production options")).unwrap()).unwrap();
        let options=Options{bundle:bundle.clone(),prepared_root:saved.prepared_root,documents:54,
            bootstrap_samples:100,bootstrap_seed:41,threads:1,proposed_only:false,cohort_manifest:None,trusted_inventory:None,trusted_inventory_sha256:None,deadlines:None,gold_likelihood:true,
            max_slots:std::env::var("DRE_MAX_SLOTS").unwrap().parse().unwrap(),max_calls:std::env::var("DRE_MAX_CALLS").unwrap().parse().unwrap(),
            max_padded_tokens:saved.max_padded_tokens};
        let started=Instant::now();
        let mut extractor=Extractor::from_bundle(&bundle).unwrap();
        extractor.capture_diagnostics=true;
        // Conversion measurement (DRE_NATIVE54_PROJECTION_COPY_MEAN=1): each leaf projection column of the 16
        // copies of one stored state is set to the copies' mean, which removes the converter's fresh draw per
        // copy (plan §B4) and keeps the stored column up to the mean of 16 draws; prints the draw's size.
        if std::env::var("DRE_NATIVE54_PROJECTION_COPY_MEAN").as_deref()==Ok("1") {
            // The stored form's 32×32 grid at group width 2: 64 stored states.
            let stored_states=extractor.model.denoiser.chain_circuit.gate_groups*crate::train::checkpoint_conversion::STORED_GATE_GROUP_WIDTH;
            let copies=extractor.model.denoiser.chain_circuit.states()/stored_states;
            let circuit=&mut extractor.model.denoiser.chain_circuit;
            let projections=std::iter::once(("relation",&mut circuit.relation_projection))
                .chain(["subject_start","subject_end","object_start","object_end"].into_iter().zip(circuit.endpoint_projection.iter_mut()));
            for (name,linear) in projections {
                let weight=linear.weight.val();
                let [hidden,states]=weight.dims();
                let mean=weight.clone().reshape([hidden,states/copies,copies]).mean_dim(2)
                    .expand([hidden,states/copies,copies]).reshape([hidden,states]);
                let rms=|tensor:burn::prelude::Tensor<2>|f64::from(tensor.clone().mul(tensor).mean().sqrt().into_data()
                    .convert::<f32>().to_vec::<f32>().expect("rms")[0]);
                eprintln!("PROJECTION_COPY_NOISE {}",json!({"projection":name,"copy_mean_rms":rms(mean.clone()),
                    "deviation_rms":rms(weight-mean.clone()),"bias":linear.bias.is_some()}));
                linear.weight=burn::module::Param::from_tensor(mean);
            }
        }
        let (examples,identity)=cohort(&options,&extractor).unwrap();
        let relations=extractor.model.encode_relations(&extractor.tokenizer,
            &extractor.config.ontology.relations,&dre_core::gpu_device()).unwrap();
        let setup_seconds=started.elapsed().as_secs_f64();
        let mut by_tokens=(0..examples.len()).collect::<Vec<_>>();
        by_tokens.sort_by_key(|&index|(examples[index].tokenized.len(),index));
        // The median document, or the cohort indices in DRE_NATIVE54_DOCUMENTS (comma separated, the
        // validation's document order); DRE_COMPONENT_PROFILE=1 adds the per-phase timings on stderr.
        let representatives=std::env::var("DRE_NATIVE54_DOCUMENTS").map_or_else(|_|vec![by_tokens[examples.len()/2]],
            |list|list.split(',').map(|index|index.trim().parse::<usize>().expect("cohort index")).collect());
        let mut measurements=Vec::new();
        {
            for &index in &representatives{
                let example=&examples[index];
                let started=Instant::now();
                let (extraction,likelihood)=extract_batch(&extractor,&relations,std::slice::from_ref(example),
                    ExtractionMode::ProposedEntities,true,&|example|options.limits(None,example))
                    .pop().unwrap().unwrap();
                let likelihood=likelihood.unwrap();
                dre_core::gpu_device().sync().unwrap();
                let seconds=started.elapsed().as_secs_f64();
                let calls=extraction.refinement.steps.len();
                assert_eq!(extraction.step_readouts.first().unwrap().step,1);
                assert_eq!(extraction.step_readouts.last().unwrap().step,calls);
                // D9: the exact log P(labelled facts) at the first and the last call of trajectory 0.
                assert_eq!(likelihood.calls.first().unwrap().call,1);
                assert!(likelihood.calls.last().unwrap().call<=extraction.step_readouts.last().unwrap().step);
                // The first and last call scored on the same document (D9): judged-only [tp, fp, missed]
                // overall and on exhaustive documents, drawn facts, and the call's exact log P.
                let steps=crate::eval::diffusion::DiffusionDocument::from_extraction(example,&extraction,&extractor.config,Some(&likelihood)).unwrap().steps;
                measurements.push(json!({"max_slots":options.max_slots,"max_calls":options.max_calls,"calls":calls,"index":index,"id":example.record.id,
                    "record_sha256":example.record.sha256(),"tokens":example.tokenized.len(),"gold":example.gold.len(),
                    "seconds_including_gold_diagnostics":seconds,
                    "metrics":score(example,&extraction,&extractor.config,false).metrics(),
                    "first":extraction.step_readouts.first(),"last":extraction.step_readouts.last(),"steps":steps,
                    "refinement":extraction.refinement,"gold_likelihood":likelihood}));
            }
        }
        println!("NATIVE54_DOCUMENT_COST {}",json!({"bundle":bundle,
            "manifest_sha256":crate::train::checkpoint_bundle::checksum(&bundle.join(MANIFEST_FILE)).unwrap(),
            "cohort":identity,"selection":if std::env::var_os("DRE_NATIVE54_DOCUMENTS").is_some() {"the listed cohort indices"} else {"the median token count of the fixed cohort"},
            "setup_seconds":setup_seconds,"measurements":measurements,"seconds":started.elapsed().as_secs_f64(),
            "scope":"real checkpoint and unmodified native54 documents; not full-cohort quality or a claimed upper bound"}));
    }

    /// Every call checked and counted, an empty first-call readout and `last` as the final one.
    fn twelve_calls(extraction:&mut Extraction,last:crate::extract::StepReadout) {
        let calls=FIXTURE_CALLS;
        extraction.step_checks=(1..=calls).map(|step|crate::extract::StepCheck{step,source_unchanged:true,input_ids_unchanged:true}).collect();
        extraction.refinement=crate::extract::RefinementDiagnostics{documents:1,
            steps:(1..=calls).map(|step|crate::extract::StepStatistics{step,..Default::default()}).collect()};
        extraction.step_readouts=vec![crate::extract::StepReadout{step:1,facts:Vec::new(),mentions:Vec::new(),chosen_size:0,expected_f1:0.0,completed_ms:0.,predictions:vec![]},
            crate::extract::StepReadout{step:calls,..last}];
    }
    fn final_counts(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->StepCounts {
        *step_counts(example,extraction,config).last().expect("the final readout")
    }
    fn rated_fixture(source:&str,votes:usize)->(ProductionExample,Extraction,crate::RelationExtractorConfig){
        use crate::{OntologyConfig,TextConfig,RelationExtractorConfig,fixture_tokenizer_config};
        use crate::extract::{SlotReport,OutputDiagnostics,StepReadout,StepFact};
        use dre_text::{ByteSpan,EntityOutput,ExtractionOutput,SentencePieceTokenizer};
        let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),format!("{source}:P3373"),format!("{source}:P1038")],"NO_RELATION".into(),
                vec![crate::ontology::empty_definition(),
                    crate::ontology::RelationDefinition::new(format!("{source}:P3373"),"Sibling".into(),"The subject is a sibling of the object.".into()),
                    crate::ontology::RelationDefinition::new(format!("{source}:P1038"),"Relative".into(),"The subject is a relative of the object.".into())]));
        let mut record=crate::data::convert(&json!({
            "id":"tiny","sentence":"SUBJ{Alice} met OBJ{Bob}, her brother.","relation_id":"P3373",
            "num_pos_raters":votes,"num_raters":3,
        }),"webred","en","validation",&Default::default()).unwrap();
        record.source=source.into();
        if votes>=2{record.relations[0].label=config.ontology.labels[1].clone();}
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,label)|(label,i)).collect();
        let example=crate::train::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap();
        let spans=[ByteSpan::new(0,5).unwrap(),ByteSpan::new(10,13).unwrap()];
        let entities=spans.iter().enumerate().map(|(i,&span)|EntityOutput{
            id:format!("e{i}"),span,mentions:None,confidence:None,raw_score:None,
        }).collect();
        let slots:Vec<_>=[(0,1,1),(0,1,2),(1,0,1)].into_iter().map(|(s,o,label)|SlotReport{
            subject_entity_id:format!("e{s}"),object_entity_id:format!("e{o}"),
            subject_span:spans[s],object_span:spans[o],predicate_id:config.ontology.labels[label].clone(),
            emitted:true,fact_probability:0.9,query:0,
        }).collect();
        let step=StepReadout{step:0,completed_ms:0.,predictions:slots.iter().map(|s|[s.subject_entity_id.clone(),s.predicate_id.clone(),s.object_entity_id.clone()]).collect(),
            mentions:Vec::new(),facts:slots.iter().enumerate().map(|(query,slot)|StepFact{
            query,subject_span:Some(slot.subject_span),object_span:Some(slot.object_span),
            predicate_id:slot.predicate_id.clone(),emitted:true,fact_probability:0.0,
        }).collect(),chosen_size:3,expected_f1:0.5};
        let mut extraction=Extraction{
            termination:crate::extract::ExtractionExit::NaturalStop,elapsed_ms:0.,settled_readout:None,
            output:ExtractionOutput{source_id:"tiny".into(),source_text_unchanged:true,calibration_status:"missing".into(),
                entities,relations:Vec::new(),constraints:Vec::new()},
            step_checks:Vec::new(),slots,input_ids:Vec::new(),mode:ExtractionMode::ProposedEntities,
            output_diagnostics:OutputDiagnostics{queries:3,..Default::default()},diagnostics:None,
            refinement:Default::default(),step_readouts:Vec::new(),
        };
        twelve_calls(&mut extraction,step);
        (example,extraction,config)
    }
    #[test]
    fn proposed_tuple_sidecar_uses_only_emitted_slots_in_extraction_order_cpu(){
        let (_,mut extraction,_)=rated_fixture("webred",3);
        extraction.slots[1].emitted=false;
        let tuples=emitted_tuples(&extraction);
        assert_eq!(tuples.len(),2);
        assert_eq!(tuples[0].subject.entity_id,"e0");
        assert_eq!((tuples[0].subject.start_byte,tuples[0].subject.end_byte),(0,5));
        assert_eq!(tuples[0].predicate_id,"webred:P3373");
        assert_eq!(tuples[0].object.entity_id,"e1");
        assert_eq!((tuples[0].object.start_byte,tuples[0].object.end_byte),(10,13));
        assert_eq!(tuples[1].subject.entity_id,"e1","retained slot order is preserved");
        assert_eq!(tuples[1].predicate_id,"webred:P3373");
    }

    struct SidecarScratch(PathBuf);
    impl SidecarScratch {
        fn new()->Self {
            static NEXT:AtomicU64=AtomicU64::new(0);
            let path=std::env::temp_dir().join(format!("dre-proposed-tuples-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for SidecarScratch {
        fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}
    }

    #[test]
    fn proposed_tuple_sidecar_is_deterministic_and_report_survives_sidecar_failure_cpu(){
        let scratch=SidecarScratch::new();
        let evaluation=Evaluation {
            report:json!({"version":3,"modes":{"proposed_entities":{"documents":[]}}}),
            proposed_tuples:ProposedTupleSidecar {
                version:1,kind:"proposed_entity_relation_tuples",
                manifest:TupleProvenance {
                    bundle_manifest_sha256:"bundle-manifest-hash".into(),model_sha256:"model-hash".into(),
                    evaluator_sha256:"evaluator-hash".into(),
                    cohort:TupleCohort{name:"native-216-v1".into(),seed:COHORT_SEED,sha256:"cohort-hash".into(),
                        split:"validation".into(),record_rows:1},
                },
                documents:vec![TupleDocument {
                    source:"redfm".into(),language:"en".into(),id:"doc-1".into(),record_sha256:"record-hash".into(),
                    tuples:Some(vec![EmittedTuple {
                        subject:TupleEndpoint{entity_id:"entity_0".into(),start_byte:4,end_byte:9},
                        predicate_id:"redfm:P3373".into(),
                        object:TupleEndpoint{entity_id:"entity_1".into(),start_byte:15,end_byte:19},
                    }]),
                }],
            },
        };
        let report_path=scratch.0.join("batch.json");
        write_evaluation(&report_path,&evaluation).unwrap();
        let report_bytes=std::fs::read(&report_path).unwrap();
        assert_eq!(report_bytes,serde_json::to_vec_pretty(&evaluation.report).unwrap());
        let sidecar_path=scratch.0.join("batch.proposed-tuples.json");
        let sidecar_bytes=std::fs::read(&sidecar_path).unwrap();
        let sidecar:Value=serde_json::from_slice(&sidecar_bytes).unwrap();
        assert_eq!(sidecar["manifest"]["bundle_manifest_sha256"],"bundle-manifest-hash");
        assert_eq!(sidecar["manifest"]["model_sha256"],"model-hash");
        assert_eq!(sidecar["manifest"]["evaluator_sha256"],"evaluator-hash");
        assert_eq!(sidecar["manifest"]["cohort"]["sha256"],"cohort-hash");
        assert_eq!(sidecar["documents"][0]["source"],"redfm");
        assert_eq!(sidecar["documents"][0]["language"],"en");
        assert_eq!(sidecar["documents"][0]["id"],"doc-1");
        assert_eq!(sidecar["documents"][0]["record_sha256"],"record-hash");
        assert_eq!(sidecar["documents"][0]["tuples"][0]["subject"]["start_byte"],4);
        assert_eq!(sidecar["documents"][0]["tuples"][0]["predicate_id"],"redfm:P3373");
        assert_eq!(sidecar["documents"][0]["tuples"][0]["object"]["end_byte"],19);

        let second_report=scratch.0.join("repeat.json");
        write_evaluation(&second_report,&evaluation).unwrap();
        assert_eq!(std::fs::read(scratch.0.join("repeat.proposed-tuples.json")).unwrap(),sidecar_bytes);

        let blocked_report=scratch.0.join("blocked.json");
        std::fs::create_dir(scratch.0.join("blocked.proposed-tuples.json")).unwrap();
        let error=write_evaluation(&blocked_report,&evaluation).unwrap_err();
        assert!(error.contains("report was written"));
        assert_eq!(serde_json::from_slice::<Value>(&std::fs::read(blocked_report).unwrap()).unwrap(),evaluation.report);
    }

    fn assert_rated_scores(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig,
        expected:[u64;3],unscored:u64){
        let counts=score(example,extraction,config,false);
        assert_eq!([counts.tp,counts.fp,counts.fn_],expected);
        assert_eq!((counts.emitted_positive_slots,counts.unscored_positive_slots),(3,unscored));
        assert_eq!(extraction_counts(example,extraction,config),expected);
        assert_eq!(final_counts(example,extraction,config),(FIXTURE_CALLS,expected));
        let mut provided=extraction.clone();provided.mode=ExtractionMode::ProvidedEntities;
        assert_eq!(extraction_counts(example,&provided,config),expected);
        let (variants,_)=super::super::boundaries::diagnostics(example,extraction,config);
        for counts in variants.values(){assert_eq!([counts.tp,counts.fp,counts.fn_],expected);}
        let selected=super::super::slot_diagnostics::SelectedCandidateDiagnostics::from_extraction(example,extraction,&counts);
        assert_eq!(selected.selected_counts,expected);
        assert_eq!(selected.unscored_candidates,unscored);
    }
    #[test]
    fn canonical_model_ids_never_replace_native_referee_labels_cpu(){
        let (example,extraction,mut config)=rated_fixture("webred",3);
        for index in 1..config.ontology.labels.len() {
            let native=config.ontology.labels[index].clone();
            let canonical=format!("canonical:fixture-{index}");
            config.ontology.labels[index]=canonical.clone();
            config.ontology.relations[index].id=canonical.clone();
            for schema in &mut config.output_schemas {
                if let Some(mapping)=schema.label_mapping.get_mut(&native){*mapping=canonical.clone();}
            }
        }
        crate::schema_domain::validate_schemas(&config).unwrap();
        assert_eq!(example.record.relations[0].label,"webred:P3373");
        assert_eq!(extraction.slots[0].predicate_id,"webred:P3373");
        assert_rated_scores(&example,&extraction,&config,[1,0,0],2);
    }

    #[test]
    fn webred_final_step_and_diagnostic_scores_judge_only_the_converted_candidate_cpu(){
        for votes in [0,1,2,3]{
            let (example,mut extraction,config)=rated_fixture("webred",votes);
            assert_eq!(example.record.relations[0].metadata["candidate_label"],"webred:P3373");
            assert_rated_scores(&example,&extraction,&config,if votes>=2{[1,0,0]}else{[0,1,0]},2);
            // Both sibling and relative fit the text, but only the sibling assertion was rated.
            extraction.slots[0].emitted=false;extraction.step_readouts[1].facts[0].emitted=false;
            extraction.step_readouts[1].predictions.remove(0);
            let expected=[0,0,u64::from(votes>=2)];
            assert_eq!(extraction_counts(&example,&extraction,&config),expected);
            assert_eq!(final_counts(&example,&extraction,&config),(FIXTURE_CALLS,expected));
        }
    }

    #[test]
    fn source_label_scores_preserve_partial_silver_klue_and_exhaustive_redocred_cpu(){
        // A source name never grants trust: the exhaustive Re-DocRED case carries its trusted list.
        for (source,expected,unscored) in [
            ("redfm",[1,0,0],2),("sredfm",[1,0,0],2),("klue",[1,1,0],1),("redocred",[1,2,0],0),
        ]{
            let (mut example,extraction,config)=rated_fixture(source,3);
            if source=="redocred" {example.trusted_facts=Some(reference_facts(&example,&config).into_iter().collect());}
            assert_rated_scores(&example,&extraction,&config,expected,unscored);
        }
        let (example,extraction,config)=rated_fixture("klue",0);
        assert_rated_scores(&example,&extraction,&config,[0,2,0],1);
    }

    #[test]
    fn trusted_unmapped_linked_fact_is_one_false_positive_partial_is_unknown_cpu(){
        let (mut example,mut extraction,config)=rated_fixture("redfm",3);
        let mut unmatched=extraction.slots[0].clone();
        unmatched.subject_entity_id="unmapped".into();unmatched.subject_span=dre_text::ByteSpan::new(6,9).unwrap();
        extraction.slots[1]=unmatched.clone();extraction.slots[2]=unmatched;
        let last=extraction.step_readouts.last_mut().unwrap();
        for (i,s) in extraction.slots.iter().enumerate(){
            last.facts[i].subject_span=Some(s.subject_span);last.facts[i].object_span=Some(s.object_span);
            last.facts[i].predicate_id=s.predicate_id.clone();
            last.predictions[i]=[s.subject_entity_id.clone(),s.predicate_id.clone(),s.object_entity_id.clone()];
        }
        for trusted in [false,true]{
            example.trusted_facts=trusted.then(||vec![[0,1,1]]);
            let expected=[1,u64::from(trusted),0];
            let primary=score(&example,&extraction,&config,false);
            assert_eq!([primary.tp,primary.fp,primary.fn_],expected);
            assert_eq!(primary.unscored_positive_slots,if trusted{0}else{2});
            let d=super::super::diffusion::DiffusionDocument::from_extraction(&example,&extraction,&config,None).unwrap();
            let end=d.steps.last().unwrap();
            assert_eq!(end.counts,expected);assert_eq!(end.distinct_predicted_entity_facts,2);
            assert_eq!(end.trusted_available_predictions,u64::from(trusted));
        }
    }

    fn step_document(id:&str,counts:Counts,step_counts:Vec<StepCounts>)->DocumentScore{
        DocumentScore{id:id.into(),source:"s".into(),language:"en".into(),record_sha256:id.into(),
            counts,seconds:0.0,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),step_counts,
            refinement:Default::default(),proposed_selected_candidate_diagnostics:Default::default(),diffusion:Default::default()}
    }
    #[test]
    fn aggregate_steps_preserve_sparse_actual_materialization_steps(){
        let final_step=FIXTURE_CALLS;
        let long=step_document("long",Counts{tp:8,fp:2,fn_:2,..Default::default()},
            vec![(2,[4,0,6]),(final_step,[8,2,2])]);
        let short=step_document("short",Counts{tp:3,fp:4,fn_:3,..Default::default()},
            vec![(final_step,[3,4,3])]);
        let report=aggregate(&[&long,&short],0,17,None);
        assert_eq!(report["per_step"],step_curve(&[(2,[4,0,6]),(final_step,[11,6,5])]));
        assert_eq!(report["per_step"][1]["step"],final_step);
        assert_eq!(report["per_step"],aggregate(&[&short,&long],0,17,None)["per_step"]);
        assert_eq!(report["counts"]["tp"],11);assert_eq!(report["counts"]["fp"],6);
        assert_eq!(report["counts"]["fn_"],5,"primary final scoring is not replaced by terminal readouts");
    }
    #[test]
    fn aggregate_steps_never_impute_an_unobserved_final_call(){
        let final_step=FIXTURE_CALLS;
        let stopped=step_document("stopped",Counts{tp:2,fp:1,fn_:5,..Default::default()},Vec::new());
        let live=step_document("live",Counts{tp:1,fn_:1,..Default::default()},vec![(final_step,[1,0,1])]);
        let report=aggregate(&[&stopped,&live],0,17,None);
        assert_eq!(report["per_step"],step_curve(&[(final_step,[1,0,1])]));
        assert_eq!(report["per_step"],aggregate(&[&live,&stopped],0,17,None)["per_step"]);
        assert_eq!(report["counts"]["fn_"],6);
        assert_eq!(aggregate(&[&stopped],0,17,None)["per_step"],json!([]));
        assert_eq!(aggregate(&[],0,17,None)["per_step"],json!([]));
    }
    #[test]
    fn exp004_absolute_bootstrap_keeps_repeated_document_exposures_together() {
        let a=DocumentScore{id:"a".into(),source:"s".into(),language:"en".into(),record_sha256:"a".into(),
            counts:Counts{tp:1,..Default::default()},seconds:0.0,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),step_counts:Vec::new(),refinement:Default::default(),proposed_selected_candidate_diagnostics:Default::default(),diffusion:Default::default()};
        let b=DocumentScore{id:"b".into(),record_sha256:"b".into(),counts:Counts{fn_:2,..Default::default()},..a.clone()};
        let report=aggregate(&[&a,&a,&b],2000,17,None);
        assert_eq!(report["documents"],3);
        assert_eq!(report["canonical_document_clusters"],2);
        assert_eq!(report["counts"]["tp"],2);
        assert_eq!(report["metrics"]["tp"]["ci95"],json!([0.0,4.0]));
    }
    #[test]
    fn document_streams_preserve_order_and_propagate_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let input: Vec<_> = (0..32).collect();
        let output = document_map(&pool, &input, 4, &|value| {
            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(current, Ordering::SeqCst);
            std::thread::yield_now();
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(value * 2)
        }).unwrap();
        assert_eq!(output, input.iter().map(|value| value * 2).collect::<Vec<_>>());
        assert!(peak.load(Ordering::SeqCst) <= 4);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(document_map(&pool, &input, 4, &|_| Err::<(), _>("failed".into())).unwrap_err(), "failed");
        assert!(document_map(&pool, &input, 0, &|value| Ok(*value)).is_err());
    }

    #[test]
    fn provided_document_errors_are_counted_and_proposed_documents_stay_strict_cpu(){
        let (example,_,_)=rated_fixture("redfm",3);
        let examples:Vec<_>=["good-a","bad-a","good-b","bad-b"].into_iter().map(|id|{
            let mut example=example.clone();example.record.id=id.into();example
        }).collect();
        let evaluate=|batch:&[ProductionExample]|batch.iter().map(|example|if example.record.id.starts_with("bad"){
            Err(ExtractError::Entity(format!("record-specific error: {}",example.record.id)))
        }else{Ok(example.record.id.clone())}).collect::<Vec<_>>();
        let pool=rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for (workers,batches) in [(1,vec![0..1,1..2,2..3,3..4]),(3,vec![0..2,2..4]),(1,vec![0..4])]{
            let (documents,failures)=mode_document_map(&pool,&examples,workers,ExtractionMode::ProvidedEntities,&batches,&evaluate).unwrap();
            assert_eq!(documents,vec!["good-a","good-b"]);
            assert_eq!(failures.len(),2);
            for (failure,id) in failures.iter().zip(["bad-a","bad-b"]){
                assert_eq!(failure["mode"],"provided_entities");assert_eq!(failure["id"],id);
                assert_eq!(failure["source"],example.record.source);assert_eq!(failure["language"],example.record.language);
                assert_eq!(failure["split"],example.record.split);assert_eq!(failure["error"],format!("entity mentions: record-specific error: {id}"));
            }
            let mut report=json!({});report_mode_coverage(&mut report,documents.len(),failures);
            assert_eq!(report["status"],"partial");assert_eq!(report["documents_total"],4);
            assert_eq!(report["documents_evaluated"],2);assert_eq!(report["documents_skipped"],2);
            assert!(mode_document_map(&pool,&examples,workers,ExtractionMode::ProposedEntities,&batches,&evaluate).unwrap_err()
                .contains("record-specific error: bad-"));
            for mode in [ExtractionMode::ProvidedEntities,ExtractionMode::ProposedEntities]{
                let error=mode_document_map(&pool,&examples,workers,mode,&batches,&|batch:&[ProductionExample]|batch.iter().map(|_|Err::<String,_>(
                    ExtractError::Output("nonfinite/internal extraction failure".into()))).collect()).unwrap_err();
                assert!(error.contains("nonfinite/internal extraction failure"),"internal failures must not become diagnostic skips");
            }
        }
    }
    #[test]
    fn error_partition_preserves_bank_pointer_relation_order() {
        assert_eq!(missed_bucket(false,false),0);assert_eq!(missed_bucket(false,true),0);
        assert_eq!(missed_bucket(true,false),1);assert_eq!(missed_bucket(true,true),2);
    }
    #[test]
    fn bootstrap_is_document_clustered_reproducible_and_empty_safe() {
        let d=DocumentScore {id:"x".into(),source:"s".into(),language:"en".into(),record_sha256:"h".into(),seconds:2.0,
            boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),step_counts:Vec::new(),refinement:Default::default(),proposed_selected_candidate_diagnostics:Default::default(),diffusion:Default::default(),
            counts:Counts {tp:2,fp:1,fn_:1,span_matched:1,span_gold:4,pair_covered:1,pair_gold:2,tokens:20,..Default::default()}};
        let a=aggregate(&[&d],100,17,Some(2.0));
        assert_eq!(a,aggregate(&[&d],100,17,Some(2.0)));
        assert_eq!(a["metrics"]["f1"]["ci95"],json!([2.0/3.0,2.0/3.0]));
        assert_eq!(a["metrics"]["relation_pair_coverage"]["value"],0.5);
        assert_eq!(aggregate(&[],100,17,None)["metrics"]["f1"]["ci95"],json!([0.0,0.0]));
    }
    #[test]
    fn counts_combine_without_averaging_document_f1() {
        let mut c=Counts {tp:1,..Default::default()};c.add(&Counts {fn_:9,..Default::default()});
        assert_eq!(c.metrics()[5],2.0/11.0);
        assert_eq!(percentile(&[1.0,3.0],0.95),2.9);
    }
    #[test]
    fn exp004_selected_fact_spans_ignore_bad_groups_and_preserve_unknown_alias_semantics() {
        use crate::{OntologyConfig,TextConfig,RelationExtractorConfig,fixture_tokenizer_config};
        use crate::extract::{SlotReport,OutputDiagnostics};
        use crate::train::production_data::prepare_example;
        use dre_text::{ByteSpan,EntityOutput,ExtractionOutput,SentencePieceTokenizer};
        let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into()],"NO_RELATION".into(),
                vec![crate::ontology::empty_definition(),
                    crate::ontology::RelationDefinition::new("redfm:R".into(),"R".into(),"The subject has relation R to the object.".into())]));
        let record=serde_json::from_value(json!({
            "id":"fixture","text":"Acme met Bob. Acme","source":"redfm","language":"en","split":"validation",
            "licence":"fixture","annotation_quality":"gold","text_origin":"publisher","source_id":null,
            "source_title":null,"converter_version":"fixture",
            "entities":[
                {"id":0,"mentions":[{"start":0,"end":4,"text":"Acme"},{"start":14,"end":18,"text":"Acme"}],"entity_type":"unknown","source_id":null},
                {"id":1,"mentions":[{"start":9,"end":12,"text":"Bob"}],"entity_type":"unknown","source_id":null}],
            "relations":[{"subject":0,"object":1,"label":"redfm:R","evidence":[],"evidence_granularity":null,"metadata":{}}]
        })).unwrap();
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(i,l)|(l,i)).collect();
        let example=prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap();
        let entity=|id:&str,s,e|EntityOutput {id:id.into(),span:ByteSpan::new(s,e).unwrap(),mentions:None,confidence:None,raw_score:None};
        let slot=|s:&str,o:&str,label:&str|{
            let span=|id:&str|if id=="span_0"||id=="e0"{ByteSpan::new(14,18).unwrap()}else{ByteSpan::new(9,12).unwrap()};
            SlotReport{subject_entity_id:s.into(),object_entity_id:o.into(),subject_span:span(s),object_span:span(o),
                predicate_id:label.into(),emitted:true,fact_probability:0.9,query:0}
        };
        let mut extraction=Extraction {
            termination:crate::extract::ExtractionExit::NaturalStop,elapsed_ms:0.,settled_readout:None,
            output:ExtractionOutput {source_id:"fixture".into(),source_text_unchanged:true,calibration_status:"missing".into(),
                entities:vec![entity("span_0",14,18),entity("span_1",9,12)],relations:vec![],constraints:vec![]},
            step_checks:vec![],slots:vec![slot("span_0","span_1","redfm:R"),slot("span_0","span_1","redfm:R"),
                slot("span_1","span_0","redfm:R")],input_ids:vec![],mode:ExtractionMode::ProposedEntities,
            output_diagnostics:OutputDiagnostics{queries:4,..Default::default()},
            diagnostics:None,refinement:Default::default(),step_readouts:Vec::new(),
        };
        let c=score(&example,&extraction,&config,false);
        assert_eq!((c.tp,c.fp,c.fn_,c.span_matched,c.span_gold,c.pair_covered),(1,0,0,2,3,1));
        assert_eq!((c.emitted_positive_slots,c.unscored_positive_slots),(3,1));
        let mut selected_extraction=extraction.clone();
        for slot in &mut selected_extraction.slots{
            slot.emitted=false;slot.fact_probability=0.0;
        }
        let unchanged_slots=selected_extraction.slots.clone();let unchanged_output=serde_json::to_value(&selected_extraction.output).unwrap();
        let selected=super::super::slot_diagnostics::SelectedCandidateDiagnostics::from_extraction(&example,&selected_extraction,&score(&example,&selected_extraction,&config,false));
        assert_eq!(selected.selected_counts,[0,0,1],"rejected candidates do not count as selected predictions");
        assert_eq!((selected.total_queries,selected.selected_candidates,selected.unscored_candidates),(4,0,0));
        assert_eq!(selected.report()["selected_fact_inclusion_probability"]["count"],0);
        assert_eq!(selected_extraction.slots,unchanged_slots);assert_eq!(serde_json::to_value(&selected_extraction.output).unwrap(),unchanged_output);
        selected_extraction.slots[0].emitted=true;selected_extraction.slots[0].fact_probability=0.25;
        let selected=super::super::slot_diagnostics::SelectedCandidateDiagnostics::from_extraction(&example,&selected_extraction,&score(&example,&selected_extraction,&config,false));
        assert_eq!(selected.selected_counts,[1,0,0],"marginal argmax cannot replace the selected tuple label");
        assert_eq!((selected.total_queries,selected.selected_candidates,selected.unscored_candidates),(4,1,0));
        assert_eq!(selected.fact_probabilities,vec![0.25],"probability diagnostics contain only the actual selected candidate");
        let calls=FIXTURE_CALLS;
        let last=crate::extract::StepReadout{step:calls,
            completed_ms:0.,predictions:extraction.slots.iter().map(|s|[s.subject_entity_id.clone(),s.predicate_id.clone(),s.object_entity_id.clone()]).collect(),
            facts:extraction.slots.iter().map(|slot|crate::extract::StepFact{query:0,subject_span:Some(slot.subject_span),
                object_span:Some(slot.object_span),predicate_id:slot.predicate_id.clone(),emitted:slot.emitted,
                fact_probability:0.0}).collect(),mentions:Vec::new(),chosen_size:3,expected_f1:0.5};
        twelve_calls(&mut extraction,last);
        assert_eq!(final_counts(&example,&extraction,&config),(calls,[c.tp,c.fp,c.fn_]),
            "final step metrics use the same rated exact selected-span triples as the primary score");
        let rows=super::super::diffusion::DiffusionDocument::from_extraction(&example,&extraction,&config,None).unwrap();
        assert_eq!((rows.steps[1].emitted_slots,rows.steps[1].distinct_raw_facts,rows.steps[1].unjudged_slots),(3,2,1));
        assert_eq!(rows.steps[1].counts,[1,0,0],"repeated slot emissions deduplicate only the judged facts");
        extraction.step_readouts[1].facts.iter_mut().for_each(|fact|fact.emitted=false);
        extraction.step_readouts[1].predictions.clear();
        assert_eq!(final_counts(&example,&extraction,&config),(calls,[0,0,1]));
        assert_eq!(step_curve(&[(10,[1,0,1])])[0]["f1"],2.0/3.0);
        extraction.slots[0].emitted=false;extraction.slots.remove(1);
        let c=score(&example,&extraction,&config,false);
        assert_eq!((c.missing_span,c.wrong_boundary_or_no_answer,c.wrong_relation),(0,0,1));
        extraction.slots.remove(0);
        let c=score(&example,&extraction,&config,false);
        assert_eq!((c.missing_span,c.wrong_boundary_or_no_answer,c.wrong_relation),(0,1,0));
        extraction.output.entities[1].span=ByteSpan::new(9,13).unwrap();
        extraction.slots[0].subject_span=ByteSpan::new(9,13).unwrap();
        let c=score(&example,&extraction,&config,false);
        assert_eq!((c.missing_span,c.wrong_boundary_or_no_answer,c.wrong_relation),(1,0,0));
        extraction.slots.push(slot("span_0","span_1","redfm:R"));
        extraction.slots.last_mut().unwrap().object_span=ByteSpan::new(9,13).unwrap();
        let (variants,missed)=super::super::boundaries::diagnostics(&example,&extraction,&config);
        assert_eq!(variants["iou_ge_0_5"].tp,1);
        assert_eq!(variants["containment"].tp,1);
        assert_eq!(variants["trim_punctuation_quotes_english_articles"].tp,1);
        assert!(missed.iter().any(|m|m["gold"]["text"]=="Bob"));
        // Proposed scoring admits every exact mention alias, even when identities share a span.
        let mut aliased=example.clone();
        let mut alias=aliased.record.entities[1].clone();alias.id=2;
        aliased.record.entities.push(alias);
        aliased.entities.push(aliased.entities[1].clone());
        let mut alias_gold=aliased.gold[0].clone();alias_gold.object=2;
        aliased.gold.push(alias_gold);aliased.candidate_pairs.push((0,2));
        let mut alias_relation=aliased.record.relations[0].clone();alias_relation.object=2;
        aliased.record.relations.push(alias_relation);
        extraction.output.entities[0].id="e0".into();
        extraction.output.entities[1].id="e1".into();
        extraction.output.entities[1].span=ByteSpan::new(9,12).unwrap();
        extraction.slots=vec![slot("e0","e1","redfm:R")];
        let c=score(&aliased,&extraction,&config,false);
        assert_eq!((c.tp,c.fp,c.fn_,c.missing_span+c.wrong_boundary_or_no_answer+c.wrong_relation),(2,0,0,0));
        // A bad group containing both entities cannot lend the other member's gold identity
        // to a fact whose selected mention is Acme on both sides.
        let mut grouped=example.clone();grouped.gold[0].subject=1;grouped.gold[0].object=0;
        grouped.candidate_pairs=vec![(1,0)];
        extraction.output.entities=vec![EntityOutput{id:"e0".into(),span:ByteSpan::new(14,18).unwrap(),
            mentions:Some(vec![ByteSpan::new(14,18).unwrap(),ByteSpan::new(9,12).unwrap()]),confidence:None,raw_score:None}];
        extraction.slots=vec![slot("e0","e0","redfm:R")];
        let c=score(&grouped,&extraction,&config,false);
        assert_eq!((c.tp,c.fp,c.fn_,c.unscored_positive_slots),(0,0,1,1));
    }
}
