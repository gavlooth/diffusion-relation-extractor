//! Fixed native-validation referee. No fitting, checked diagnostics, or test paths.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use dre_text::source::{sha256, sha256_hex};
use crate::extract::{EntityMentions, Extraction, ExtractionMode, Extractor, SpanInput};
use crate::train::checkpoint_bundle::{TOKENIZER_CONFIG_FILE, WEIGHTS_FILE};
use crate::train::production_data::{LoaderConfig, ProductionExample, fixed_native_validation};
pub use super::mention_bank::MentionBankCoverage;

/// Cohort seed is independent of every evaluated checkpoint's training seed.
pub const COHORT_SEED: u64 = 20261015;
#[derive(Debug, Clone)]
pub struct Options {
    pub bundle: PathBuf,
    pub prepared_root: PathBuf,
    pub documents: usize,
    pub bootstrap_samples: usize,
    pub bootstrap_seed: u64,
    pub threads: usize,
}

// Named integer counters remain auditable in per-document JSON and additive under resampling.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub tp: u64, pub fp: u64, pub fn_: u64,
    pub span_matched: u64, pub span_gold: u64, pub decoded_spans: u64,
    pub pair_covered: u64, pub pair_gold: u64,
    pub missing_span:u64,pub wrong_boundary_or_no_answer:u64,pub wrong_relation:u64,
    pub query_slots:u64,pub boundary_no_answer:u64,pub fact_rejected:u64,pub duplicate_removed:u64,pub hard_repaired:u64,
    pub emitted_positive_slots: u64, pub unscored_positive_slots: u64,
    pub tokens: u64,
    pub retained_no_relation:u64,
}
impl Counts {
    pub(super) fn add(&mut self, c: &Self) {
        self.tp+=c.tp; self.fp+=c.fp; self.fn_+=c.fn_;
        self.span_matched+=c.span_matched; self.span_gold+=c.span_gold; self.decoded_spans+=c.decoded_spans;
        self.pair_covered+=c.pair_covered; self.pair_gold+=c.pair_gold;
        self.missing_span+=c.missing_span;self.wrong_boundary_or_no_answer+=c.wrong_boundary_or_no_answer;
        self.wrong_relation+=c.wrong_relation;self.query_slots+=c.query_slots;self.boundary_no_answer+=c.boundary_no_answer;
        self.fact_rejected+=c.fact_rejected;self.duplicate_removed+=c.duplicate_removed;self.hard_repaired+=c.hard_repaired;
        self.retained_no_relation+=c.retained_no_relation;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentScore {
    pub id: String, pub source: String, pub language: String, pub record_sha256: String,
    pub counts: Counts, pub seconds: f64,
    pub boundary_variants: BTreeMap<String,Counts>,
    pub missed_spans: Vec<Value>,
    pub round_counts:Vec<[u64;3]>,
    pub refinement:crate::extract::RefinementDiagnostics,
    #[serde(default)]
    pub(super) proposed_slot_diagnostics:super::slot_diagnostics::SlotDiagnostics,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub mention_bank:Option<MentionBankCoverage>,
}
fn digest(bytes:&[u8])->String {sha256_hex(&sha256(bytes))}
pub(super) fn record_digest(example:&ProductionExample)->String {
    digest(&serde_json::to_vec(&example.record).expect("record serializes"))
}

/// Shared native-1000-v2 extension: preserve all 216 referee rows, select 784 distinct new records.
/// The historical referee contains repeated rows; only the extension must be internally unique.
pub(crate) fn native_validation_extension(base:&[ProductionExample],pool:Vec<ProductionExample>)->Result<Vec<ProductionExample>,String> {
    if base.len()!=216 {return Err(format!("expected the fixed 216-document base, got {}",base.len()));}
    let keys:HashSet<_>=base.iter().map(|e|(e.record.source.as_str(),e.record.language.as_str(),e.record.id.as_str())).collect();
    let base_hashes:HashSet<_>=base.iter().map(record_digest).collect();
    let mut extra:Vec<_>=pool.into_iter().filter(|e|!keys.contains(&(e.record.source.as_str(),e.record.language.as_str(),e.record.id.as_str())))
        .map(|e|(record_digest(&e),e)).collect();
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

/// The 216 cohort is exactly the prior bottom-eight-per-native-shard cohort.
/// The 1,000 cohort retains all of it, adding bottom-hash documents from a larger per-shard pool.
pub(super) fn cohort(options:&Options, extractor:&Extractor)->Result<(Vec<ProductionExample>,Value),String> {
    let loader=LoaderConfig {
        prepared_root:options.prepared_root.clone(), checked_root:PathBuf::new(),
        tokenizer_config:options.bundle.join(TOKENIZER_CONFIG_FILE),
        max_tokens:extractor.config.encoder.max_tokens,documents_per_batch:1,tokens_per_batch:0,
        workers:6,seed:COHORT_SEED,warm_start_tokens:0,phase1_consolidation_tokens:0,
        phase2_consolidation_tokens:0,train_indefinitely:false,allocation_recovery:None,
    };
    let base=fixed_native_validation(&loader,&extractor.config.ontology,8)?;
    if base.examples.len()!=216 {
        return Err(format!("fixed native cohort changed: expected 216 usable documents, found {}; skipped {:?}",base.examples.len(),base.skipped));
    }
    let mut examples=base.examples;
    let mut skipped=base.skipped;
    if options.documents==1000 {
        let larger=fixed_native_validation(&loader,&extractor.config.ontology,128)?;
        skipped=larger.skipped;
        examples.extend(native_validation_extension(&examples,larger.examples)?);
    }
    let records:Vec<_>=examples.iter().map(|e|json!({"source":e.record.source,"language":e.record.language,
        "id":e.record.id,"record_sha256":record_digest(e)})).collect();
    let identity=digest(&serde_json::to_vec(&records).expect("cohort serializes"));
    let unique_records=records.iter().map(|record|record["record_sha256"].as_str().expect("record hash")).collect::<HashSet<_>>().len();
    Ok((examples,json!({"name":if options.documents==216 {"native-216-v1"} else {"native-1000-v2"},"seed":COHORT_SEED,
        "sha256":identity,"records":records,"skipped":skipped,"split":"validation",
        "record_rows":records.len(),"unique_record_hashes":unique_records,"duplicate_record_rows":records.len()-unique_records,
        "selection":"unchanged bottom-eight-per-native-shard referee rows; extension uses canonical-record-sha256 order after key exclusion and hash deduplication, then takes784 from bottom128 native pools",
        "checked_diagnostics":false,"test_splits_opened":false})))
}

/// Exact source-byte mention alternatives only; ambiguous native identities remain a union.
pub fn exact_entity_matches(record:&crate::data::Record,
    mentions:impl Clone+Iterator<Item=(usize,usize)>)->Vec<usize> {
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
        boundary_no_answer:decisions.boundary_no_answer,fact_rejected:decisions.fact_rejected,
        duplicate_removed:decisions.duplicate_removed,hard_repaired:decisions.hard_repaired,
        retained_no_relation:decisions.retained_no_relation,..Default::default()};
    let gold_spans:BTreeSet<_>=example.record.entities.iter().flat_map(|e|e.mentions.iter().map(|m|(m.start,m.end))).collect();
    let spans:BTreeSet<_>=extraction.output.entities.iter().flat_map(|e|
        std::iter::once((e.span.start(),e.span.end())).chain(e.mentions.iter().flatten().map(|m|(m.start(),m.end())))).collect();
    c.span_matched=gold_spans.intersection(&spans).count() as u64;
    c.span_gold=gold_spans.len() as u64;c.decoded_spans=spans.len() as u64;
    let bank=native_entities(example,extraction,provided&&extraction.mode==ExtractionMode::ProvidedEntities);
    let present:HashSet<_>=bank.values().flatten().copied().collect();
    let nr=config.no_relation_label();
    let gold:HashSet<_>=example.gold.iter().filter(|g|g.label!=nr).map(|g|(g.subject,g.object,g.label)).collect();
    let pairs:HashSet<_>=gold.iter().map(|&(s,o,_)|(s,o)).collect();
    c.pair_gold=pairs.len() as u64;
    c.pair_covered=pairs.iter().filter(|&&(s,o)|present.contains(&s)&&present.contains(&o)).count() as u64;
    let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
    let labels:HashMap<_,_>=config.ontology.labels.iter().enumerate().map(|(i,l)|(l.as_str(),i)).collect();
    let mut predicted=HashSet::new();let mut endpoints=HashSet::new();
    for slot in &extraction.slots {
        let label=labels[slot.predicate_id.as_str()];
        let (subjects,objects)=native_slot_matches(example,slot,provided&&extraction.mode==ExtractionMode::ProvidedEntities,&bank);
        let mut scored=false;
        for &s in subjects.iter(){for &o in objects.iter(){
            endpoints.insert((s,o));
            if rated.contains(&(s,o)){scored=true;if slot.emitted&&label!=nr{predicted.insert((s,o,label));}}
        }}
        if slot.emitted&&label!=nr{c.emitted_positive_slots+=1;if !scored{c.unscored_positive_slots+=1;}}
    }
    c.tp=predicted.intersection(&gold).count() as u64;
    c.fp=predicted.difference(&gold).count() as u64;
    c.fn_=gold.difference(&predicted).count() as u64;
    for &(s,o,l) in gold.difference(&predicted) {
        let _=l;
        match missed_bucket(present.contains(&s)&&present.contains(&o),endpoints.contains(&(s,o))) {
            0=>c.missing_span+=1,1=>c.wrong_boundary_or_no_answer+=1,_=>c.wrong_relation+=1,
        }
    }
    assert_eq!(c.missing_span+c.wrong_boundary_or_no_answer+c.wrong_relation,c.fn_,
        "false-negative diagnostic buckets must agree with strict selected-mention triple scoring");
    c
}

/// Diagnostic denominators are independent of native relation scoring and its FN partition.
#[derive(Debug,Clone,Default,Serialize,Deserialize)]
pub struct EndpointCoverage {
    pub gold_mentions:u64,pub all_query_mentions_matched:u64,pub inventory_mentions_matched:u64,
    pub excluded_only_mentions:u64,pub retained_no_relation_only_mentions:u64,pub zero_mass_only_mentions:u64,
    pub one_none_role_mentions:u64,pub gold_entities:u64,pub all_query_entities_covered:u64,pub inventory_entities_covered:u64,
    pub gold_pairs:u64,pub all_query_pairs_covered:u64,pub inventory_pairs_covered:u64,pub same_query_pairs_covered:u64,
    pub queries:u64,pub subject_none:u64,pub object_none:u64,pub retained_no_relation_rows:u64,pub zero_mass_rows:u64,
}
impl EndpointCoverage {
    pub(super) fn add(&mut self,other:&Self){
        macro_rules! add {($($field:ident),*)=>{$(self.$field+=other.$field;)*};}
        add!(gold_mentions,all_query_mentions_matched,inventory_mentions_matched,excluded_only_mentions,
            retained_no_relation_only_mentions,zero_mass_only_mentions,one_none_role_mentions,gold_entities,
            all_query_entities_covered,inventory_entities_covered,gold_pairs,all_query_pairs_covered,
            inventory_pairs_covered,same_query_pairs_covered,queries,subject_none,object_none,retained_no_relation_rows,zero_mass_rows);
    }
    pub fn report(&self)->Value{
        json!({"counts":self,"all_query_mention_recall":ratio(self.all_query_mentions_matched,self.gold_mentions),
            "output_inventory_mention_recall":ratio(self.inventory_mentions_matched,self.gold_mentions),
            "all_query_entity_coverage":ratio(self.all_query_entities_covered,self.gold_entities),
            "output_inventory_entity_coverage":ratio(self.inventory_entities_covered,self.gold_entities),
            "all_query_ordered_pair_coverage":ratio(self.all_query_pairs_covered,self.gold_pairs),
            "output_inventory_ordered_pair_coverage":ratio(self.inventory_pairs_covered,self.gold_pairs),
            "same_query_ordered_pair_coverage":ratio(self.same_query_pairs_covered,self.gold_pairs)})
    }
}
/// Count real endpoints, including a chosen role whose counterpart is NONE. No SlotReport input.
pub(super) fn endpoint_coverage(example:&ProductionExample,endpoints:&[&crate::learned_output::QueryEndpoint],
    inventory:&BTreeSet<(usize,usize)>,no_relation:usize,mention_width:Option<Option<usize>>)->EndpointCoverage{
    let eligible=|span:(usize,usize)|mention_width.is_none_or(|width|{
        let actual=crate::text::raw_to_tokens(example.tokenized.tokens(),dre_text::ByteSpan::new(span.0,span.1).expect("gold span"))
            .map(|tokens|tokens.end-tokens.start);
        actual==width
    });
    let gold:BTreeSet<_>=example.record.entities.iter().flat_map(|entity|entity.mentions.iter()
        .map(|mention|(mention.start,mention.end))).filter(|&span|eligible(span)).collect();
    let mut all=BTreeSet::new();let mut retained=BTreeSet::new();let mut zero=BTreeSet::new();let mut one_none=BTreeSet::new();
    let mut selected_pairs=BTreeSet::new();let mut counts=EndpointCoverage{gold_mentions:gold.len() as u64,..Default::default()};
    for endpoint in endpoints{
        counts.queries+=1;counts.subject_none+=u64::from(endpoint.subject_none);counts.object_none+=u64::from(endpoint.object_none);
        counts.retained_no_relation_rows+=u64::from(endpoint.retained_no_relation);counts.zero_mass_rows+=u64::from(endpoint.zero_mass);
        for span in [endpoint.subject_span,endpoint.object_span].into_iter().flatten(){
            all.insert(span);
            if endpoint.retained_no_relation{retained.insert(span);}
            if endpoint.zero_mass{zero.insert(span);}
            if endpoint.subject_none!=endpoint.object_none{one_none.insert(span);}
        }
        if let (Some(subject),Some(object))=(endpoint.subject_span,endpoint.object_span)
            &&(mention_width.is_none()||(gold.contains(&subject)&&gold.contains(&object))){
            for subject in exact_entity_matches(&example.record,std::iter::once(subject)){
                for object in exact_entity_matches(&example.record,std::iter::once(object)){selected_pairs.insert((subject,object));}
            }
        }
    }
    counts.all_query_mentions_matched=gold.intersection(&all).count() as u64;
    counts.inventory_mentions_matched=gold.intersection(inventory).count() as u64;
    let absent: BTreeSet<_>=gold.difference(inventory).copied().collect();
    counts.excluded_only_mentions=absent.iter().filter(|&span|retained.contains(span)||zero.contains(span)).count() as u64;
    counts.retained_no_relation_only_mentions=absent.intersection(&retained).count() as u64;
    counts.zero_mass_only_mentions=absent.intersection(&zero).count() as u64;
    counts.one_none_role_mentions=gold.intersection(&one_none).count() as u64;
    let mut eligible_entities=BTreeSet::new();let mut all_entities=BTreeSet::new();let mut inventory_entities=BTreeSet::new();
    for (index,entity) in example.record.entities.iter().enumerate(){
        let aliases:Vec<_>=entity.mentions.iter().map(|mention|(mention.start,mention.end)).filter(|span|gold.contains(span)).collect();
        if aliases.is_empty(){continue;}
        eligible_entities.insert(index);
        if aliases.iter().any(|span|all.contains(span)){all_entities.insert(index);}
        if aliases.iter().any(|span|inventory.contains(span)){inventory_entities.insert(index);}
    }
    counts.gold_entities=eligible_entities.len() as u64;counts.all_query_entities_covered=all_entities.len() as u64;
    counts.inventory_entities_covered=inventory_entities.len() as u64;
    let pairs:BTreeSet<_>=example.gold.iter().filter(|gold|gold.label!=no_relation
        &&eligible_entities.contains(&gold.subject)&&eligible_entities.contains(&gold.object)).map(|gold|(gold.subject,gold.object)).collect();
    counts.gold_pairs=pairs.len() as u64;
    counts.all_query_pairs_covered=pairs.iter().filter(|(s,o)|all_entities.contains(s)&&all_entities.contains(o)).count() as u64;
    counts.inventory_pairs_covered=pairs.iter().filter(|(s,o)|inventory_entities.contains(s)&&inventory_entities.contains(o)).count() as u64;
    counts.same_query_pairs_covered=pairs.intersection(&selected_pairs).count() as u64;
    counts
}

/// Validation-only exact per-fact scoring; learned groups never lend an endpoint identity.
pub(super) fn round_counts(example:&ProductionExample,extraction:&Extraction,config:&crate::RelationExtractorConfig)->Vec<[u64;3]>{
    let nr=config.no_relation_label();
    let gold:HashSet<_>=example.gold.iter().filter(|g|g.label!=nr).map(|g|(g.subject,g.object,g.label)).collect();
    let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
    let labels:HashMap<_,_>=config.ontology.labels.iter().enumerate().map(|(index,label)|(label.as_str(),index)).collect();
    extraction.round_readouts.iter().map(|round|{
        let mut predicted=HashSet::new();
        for fact in round.facts.iter().filter(|fact|fact.emitted){
            let (Some(subject),Some(object))=(fact.subject_span,fact.object_span)else{continue;};
            let label=labels[fact.predicate_id.as_str()];if label==nr{continue;}
            let subjects=exact_entity_matches(&example.record,std::iter::once((subject.start(),subject.end())));
            let objects=exact_entity_matches(&example.record,std::iter::once((object.start(),object.end())));
            for &subject in &subjects{for &object in &objects{if rated.contains(&(subject,object)){predicted.insert((subject,object,label));}}}
        }
        [predicted.intersection(&gold).count() as u64,predicted.difference(&gold).count() as u64,gold.difference(&predicted).count() as u64]
    }).collect()
}
/// Cohort curves use only executed rounds, carrying each stopped document's last readout.
/// Documents without readouts contribute their final native counts, even before the first
/// document with rounds; an entirely round-free cohort still has no curve.
pub(super) fn aggregate_round_counts<'a>(
    documents:impl Iterator<Item=(&'a [[u64;3]],&'a Counts)>+Clone,
)->Vec<[u64;3]>{
    let horizon=documents.clone().map(|(rounds,_)|rounds.len()).max().unwrap_or(0);
    if horizon==0{return Vec::new();}
    let mut totals=vec![[0;3];horizon];
    for (rounds,counts) in documents{
        let terminal=rounds.last().copied().unwrap_or([counts.tp,counts.fp,counts.fn_]);
        for (total,round) in totals.iter_mut().zip(rounds){
            for field in 0..3{total[field]+=round[field];}
        }
        for total in &mut totals[rounds.len()..]{
            for field in 0..3{total[field]+=terminal[field];}
        }
    }
    totals
}
pub(super) fn round_curve(counts:&[[u64;3]])->Value{
    json!(counts.iter().enumerate().map(|(index,&[tp,fp,fn_])|json!({"round":index+1,"tp":tp,"fp":fp,"fn":fn_,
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
    let rounds=aggregate_round_counts(documents.iter().map(|document|(document.round_counts.as_slice(),&document.counts)));
    let mut slot_diagnostics=super::slot_diagnostics::SlotDiagnostics::default();
    let mut mention_bank=MentionBankCoverage::default();
    for document in documents{
        refinement.add(&document.refinement);
        slot_diagnostics.add(&document.proposed_slot_diagnostics);
        if let Some(bank)=&document.mention_bank{mention_bank.add(bank);}
    }
    let mut report=json!({"documents":documents.len(),"canonical_document_clusters":groups.len(),"counts":total,"metrics":metrics,
        "refinement":refinement.report(),"per_round":round_curve(&rounds),
        "proposed_slot_diagnostics":slot_diagnostics.report(),
        "latency":{"document_seconds_sum":sum_seconds,"mean_seconds":if times.is_empty(){0.0}else{sum_seconds/times.len() as f64},
            "p50_seconds":percentile(&times,0.5),"p95_seconds":percentile(&times,0.95),
            "mode_wall_seconds":wall_seconds,"tokens_per_wall_second":wall_seconds.map(|s|total.tokens as f64/s),
            "gpu_hours":wall_seconds.map(|s|s/3600.0)}});
    if mention_bank.documents>0{report["mention_bank"]=mention_bank.report();}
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

pub fn evaluate(options:&Options)->Result<Value,String> {
    evaluate_with_provided_steps(options,None)
}
/// The only non-native horizon here is the labelled equal-eight-call A5 provided diagnostic.
pub fn evaluate_with_provided_steps(options:&Options,provided_steps:Option<usize>)->Result<Value,String>{
    if !matches!(options.documents,216|1000)||options.bootstrap_samples<100||options.threads==0 {
        return Err("documents must be 216 or 1000; bootstrap >=100; threads positive".into());
    }
    let started=Instant::now();
    let executable=std::env::current_exe().map_err(|e|e.to_string())?;
    let evaluator_sha256=crate::train::checkpoint_bundle::checksum(&executable).map_err(|e|e.to_string())?;
    let mut extractor=Extractor::from_bundle(&options.bundle).map_err(|e|e.to_string())?;
    if provided_steps.is_some_and(|steps|steps!=8)||provided_steps.is_some()&&!extractor.config.is_a5(){
        return Err("provided-step override is only the equal-eight-call A5 validation diagnostic".into());
    }
    // Temperatures cannot change labels; referee deliberately uses raw configured deployment decisions.
    extractor.calibration=None;
    extractor.record_round_readouts=true;
    let (examples,cohort)=cohort(options,&extractor)?;
    let pool=rayon::ThreadPoolBuilder::new().num_threads(options.threads).build().map_err(|e|e.to_string())?;
    let mut modes=serde_json::Map::new();
    for (name,mode,provided) in [
        ("provided_entities",ExtractionMode::ProvidedEntities,true),
        ("proposed_entities",ExtractionMode::ProposedEntities,false),
    ] {
        let mode_started=Instant::now();
        let evaluate_document=|example:&ProductionExample|->Result<DocumentScore,String> {
            let entities:Vec<_>=if provided {example.record.entities.iter().map(|e|EntityMentions {
                id:format!("e{}",e.id),mentions:e.mentions.iter().map(|m|SpanInput {start_byte:m.start,end_byte:m.end}).collect()
            }).collect()} else {Vec::new()};
            let facts=provided.then(||crate::guidance::record_facts(&example.record));
            let now=Instant::now();
            let mut extraction=if provided&&provided_steps==Some(8){
                extractor.extract_provided_diagnostic(&example.record.id,example.record.text.as_bytes(),&entities,facts.as_deref(),8,&example.output_schema)
            }else{
                extractor.extract_mode_with_schema(&example.record.id,example.record.text.as_bytes(),
                    provided.then_some(entities.as_slice()),mode,facts.as_deref(),&example.output_schema)
            }.map_err(|e|format!("{name}/{}/{}/{}: {e}",example.record.source,example.record.language,example.record.id))?;
            let seconds=now.elapsed().as_secs_f64();
            let (boundary_variants,missed_spans)=super::boundaries::diagnostics(example,&extraction,&extractor.config);
            Ok(DocumentScore {id:example.record.id.clone(),source:example.record.source.clone(),language:example.record.language.clone(),
                record_sha256:record_digest(example),counts:score(example,&extraction,&extractor.config,provided),seconds,boundary_variants,missed_spans,
                round_counts:round_counts(example,&extraction,&extractor.config),
                proposed_slot_diagnostics:super::slot_diagnostics::SlotDiagnostics::from_extraction(example,&mut extraction,&extractor.config),
                mention_bank:MentionBankCoverage::from_extraction(example,&extraction,extractor.config.no_relation_label()),
                refinement:extraction.refinement})
        };
        let documents = document_map(&pool, &examples, options.threads, &evaluate_document)?;
        let wall=mode_started.elapsed().as_secs_f64();
        let refs:Vec<_>=documents.iter().collect();
        let overall=aggregate(&refs,options.bootstrap_samples,options.bootstrap_seed,Some(wall));
        eprintln!("{name}: {}",overall["metrics"]);
        let mut boundary_variants=BTreeMap::new();
        for name in ["iou_ge_0_5","containment","trim_punctuation_quotes_english_articles"] {
            let relaxed:Vec<_>=documents.iter().map(|d|DocumentScore {
                id:d.id.clone(),source:d.source.clone(),language:d.language.clone(),record_sha256:d.record_sha256.clone(),
                counts:d.boundary_variants[name].clone(),seconds:d.seconds,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),
                round_counts:Vec::new(),refinement:Default::default(),proposed_slot_diagnostics:Default::default(),mention_bank:None,
            }).collect();
            let refs:Vec<_>=relaxed.iter().collect();
            boundary_variants.insert(name,aggregate(&refs,options.bootstrap_samples,options.bootstrap_seed,None));
        }
        let mut missing_span_categories:BTreeMap<String,u64>=BTreeMap::new();
        for missed in documents.iter().flat_map(|d|&d.missed_spans) {
            *missing_span_categories.entry(missed["category"].as_str().expect("category").into()).or_default()+=1;
        }
        modes.insert(name.into(),json!({"overall":overall,
            "diagnostics":{"boundary_variants":boundary_variants,"missing_span_categories":missing_span_categories,
                "warning":"NON-PRIMARY; permissive many-to-many endpoint matching is optimistic and can match broad spans to several gold entities; unknown pairs remain unscored",
                "missing_span_category_precedence":"inside source token piece (now representable); same text at unannotated decoded occurrence; any overlapping decoded span; no overlap; flags retained; same string does not prove entity identity"},
            "by_source":slices(&documents,options.bootstrap_samples,options.bootstrap_seed,true),
            "by_language":slices(&documents,options.bootstrap_samples,options.bootstrap_seed,false),
            "documents":documents}));
    }
    let manifest=extractor.manifest.as_ref().expect("loaded bundle manifest");
    Ok(json!({"version":3,"bundle":options.bundle,"manifest":manifest,
        "evaluator_sha256":evaluator_sha256,
        "model_sha256":manifest.files.iter().find(|f|f.file==WEIGHTS_FILE).map(|f|&f.sha256),
        "posterior_policy_sha256":crate::eval::calibration::posterior_policy_sha256(&extractor.config),
        "query_policy":extractor.config.denoiser.source_queries,"cohort":cohort,"modes":modes,
        "provided_inference":{"kind":if provided_steps.is_some(){"equal_eight_call_a5_diagnostic"}else{"native"},
            "steps":provided_steps.unwrap_or(extractor.config.denoiser.refinement_steps),
            "native_steps":extractor.config.denoiser.refinement_steps,"calibration":"not applied",
            "proposed_mode":"unchanged native computation; override applies only to provided mode"},
        "bootstrap":{"unit":"canonical record hash clusters preserving repeated referee row exposures","samples":options.bootstrap_samples,"seed":options.bootstrap_seed,
            "method":"deterministic percentile cluster bootstrap; same canonical document draws across modes; slice-local resampling",
            "zero_denominator":"zero; empty slices omitted"},
        "latency":{"threads":options.threads,"total_wall_seconds":started.elapsed().as_secs_f64(),
            "document_execution":if options.threads==1{"inline_caller_thread"}else{"parallel_document_streams"},
            "scope":"per-document extraction includes tokenization, encoder, learned refinement, grounding and batched validation readouts over cached actual rounds; source tokens counted once; mode wall excludes bootstrap; concurrent latency includes contention; cold/JIT retained"},
        "semantics":{"scoring":"source-rated entity-pair label-set triples; unknown pairs NEVER negatives; duplicate triples deduplicated",
            "precision_limit":"unscored_positive_slots counts outputs on unknown/unmapped endpoints, NOT false positives; annotation-complete precision is not established",
            "pair_coverage":"unique positive gold ordered entity pairs; any exact raw mention alternative suffices for each endpoint",
            "error_buckets":"false-negative triples partition: missing decoded span; endpoints in inventory but not selected together by any query; otherwise wrong relation or learned Fact/Duplicate/hard-projection rejection",
            "output_counters":"query count and actual Boundary NONE, Fact rejection, Duplicate removal and hard repair decisions; no blanket self rejection; not additive to false-negative buckets",
            "span_recall":"unique exact raw gold mentions in the output entity inventory, including aliases; not coverage of every query; provided inputs are diagnostic only",
            "calibration":"not fitted or applied; configured label decisions and guidance unchanged"}}))
}

pub fn write_report(path:&Path,report:&Value)->Result<(),String> {
    if let Some(parent)=path.parent().filter(|p|!p.as_os_str().is_empty()) {std::fs::create_dir_all(parent).map_err(|e|e.to_string())?;}
    std::fs::write(path,serde_json::to_vec_pretty(report).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn round_document(id:&str,counts:Counts,round_counts:Vec<[u64;3]>)->DocumentScore{
        DocumentScore{id:id.into(),source:"s".into(),language:"en".into(),record_sha256:id.into(),
            counts,seconds:0.0,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),round_counts,
            refinement:Default::default(),proposed_slot_diagnostics:Default::default(),mention_bank:None}
    }
    #[test]
    fn aggregate_rounds_carry_six_calls_through_ten_independent_of_document_order(){
        let long=round_document("long",Counts{tp:8,fp:2,fn_:2,..Default::default()},
            (1..=10).map(|round|[round,0,10-round]).collect());
        let short=round_document("short",Counts{tp:3,fp:4,fn_:3,..Default::default()},
            (1..=6).map(|round|[round,2,6-round]).collect());
        let report=aggregate(&[&long,&short],0,17,None);
        let expected:Vec<_>=(1..=10).map(|round|{
            let short_round=round.min(6);
            [round+short_round,2,16-round-short_round]
        }).collect();
        assert_eq!(report["per_round"],round_curve(&expected));
        assert_eq!(report["per_round"],aggregate(&[&short,&long],0,17,None)["per_round"]);
        assert_eq!(report["counts"]["tp"],11);assert_eq!(report["counts"]["fp"],6);
        assert_eq!(report["counts"]["fn_"],5,"primary final scoring is not replaced by terminal readouts");
    }
    #[test]
    fn aggregate_rounds_include_round_free_final_counts_but_keep_round_free_cohorts_empty(){
        let stopped=round_document("stopped",Counts{tp:2,fp:1,fn_:5,..Default::default()},Vec::new());
        let live=round_document("live",Counts{tp:1,fn_:1,..Default::default()},vec![[0,1,2],[1,0,1]]);
        let report=aggregate(&[&stopped,&live],0,17,None);
        assert_eq!(report["per_round"],round_curve(&[[2,2,7],[3,1,6]]));
        assert_eq!(report["per_round"],aggregate(&[&live,&stopped],0,17,None)["per_round"]);
        assert_eq!(report["counts"]["fn_"],6);
        assert_eq!(aggregate(&[&stopped],0,17,None)["per_round"],json!([]));
        assert_eq!(aggregate(&[],0,17,None)["per_round"],json!([]));
    }
    #[test]
    fn exp004_absolute_bootstrap_keeps_repeated_document_exposures_together() {
        let a=DocumentScore{id:"a".into(),source:"s".into(),language:"en".into(),record_sha256:"a".into(),
            counts:Counts{tp:1,..Default::default()},seconds:0.0,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),round_counts:Vec::new(),refinement:Default::default(),proposed_slot_diagnostics:Default::default(),mention_bank:None};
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
    fn error_partition_preserves_bank_pointer_relation_order() {
        assert_eq!(missed_bucket(false,false),0);assert_eq!(missed_bucket(false,true),0);
        assert_eq!(missed_bucket(true,false),1);assert_eq!(missed_bucket(true,true),2);
    }
    #[test]
    fn bootstrap_is_document_clustered_reproducible_and_empty_safe() {
        let d=DocumentScore {id:"x".into(),source:"s".into(),language:"en".into(),record_sha256:"h".into(),seconds:2.0,
            boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),round_counts:Vec::new(),refinement:Default::default(),proposed_slot_diagnostics:Default::default(),mention_bank:None,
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
            OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into()],"NO_RELATION".into()));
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
                predicate_id:label.into(),emitted:true,fact_probability:0.9,duplicate_representative:None,hard_constraint_repair:false,
                calibrated_relation_probability:None,raw_score:0.5,distribution:vec![0.5,0.5],calibrated_distribution:None,
                boundary_probabilities:[0.9;2],boundary_none_probabilities:[0.1;2],boundary_selected_options:[Some(0);2],
                pointer_distributions:std::array::from_fn(|_|Vec::new()),byte_offsets:[0;4]}
        };
        let mut extraction=Extraction {
            output:ExtractionOutput {source_id:"fixture".into(),source_text_unchanged:true,calibration_status:"missing".into(),
                entities:vec![entity("span_0",14,18),entity("span_1",9,12)],relations:vec![],constraints:vec![]},
            step_checks:vec![],slots:vec![slot("span_0","span_1","redfm:R"),slot("span_0","span_1","redfm:R"),
                slot("span_1","span_0","redfm:R")],input_ids:vec![],mode:ExtractionMode::ProposedEntities,
            average_refinement_steps:0.0,slot_steps:vec![],energy_candidates:0,output_diagnostics:OutputDiagnostics{queries:4,..Default::default()},
            diagnostics:None,refinement:Default::default(),round_readouts:Vec::new(),terminal_fact_probabilities:vec![0.1,0.5,0.9,0.8],
            mention_bank:None,mention_union:Vec::new(),
        };
        let c=score(&example,&extraction,&config,false);
        assert_eq!((c.tp,c.fp,c.fn_,c.span_matched,c.span_gold,c.pair_covered),(1,0,0,2,3,1));
        assert_eq!((c.emitted_positive_slots,c.unscored_positive_slots),(3,1));
        let mut raw_extraction=extraction.clone();
        for slot in &mut raw_extraction.slots{
            slot.distribution=vec![0.1,0.9];slot.emitted=false;slot.fact_probability=0.0;slot.hard_constraint_repair=true;
        }
        let unchanged_slots=raw_extraction.slots.clone();let unchanged_output=serde_json::to_value(&raw_extraction.output).unwrap();
        let raw=super::super::slot_diagnostics::SlotDiagnostics::from_extraction(&example,&mut raw_extraction,&config);
        assert_eq!(raw.raw_counts,[1,0,0],"raw gate ignores Fact/hard rejection and deduplicates exact alternative mentions");
        assert_eq!((raw.total_slots,raw.eligible_slots,raw.raw_kept_slots,raw.unscored_slots),(4,3,3,1),
            "Boundary NONE stays in Fact distribution; unrated reverse output is not an FP");
        assert_eq!(raw.report()["fact_probability"]["fraction_above_0_5"],0.5,"strictly above, not >= 0.5");
        assert_eq!(raw_extraction.slots,unchanged_slots);assert_eq!(serde_json::to_value(&raw_extraction.output).unwrap(),unchanged_output);
        raw_extraction.slots[0].distribution=vec![0.9,0.1];raw_extraction.slots[1].distribution=vec![0.9,0.1];
        raw_extraction.terminal_fact_probabilities=extraction.terminal_fact_probabilities.clone();
        let raw=super::super::slot_diagnostics::SlotDiagnostics::from_extraction(&example,&mut raw_extraction,&config);
        assert_eq!(raw.raw_counts,[0,0,1]);assert_eq!((raw.raw_kept_slots,raw.unscored_slots),(1,1),
            "TP0/FP0 can mean an actual unscored output, not no outputs");
        raw_extraction.slots[2].distribution=vec![0.9,0.1];
        raw_extraction.terminal_fact_probabilities=extraction.terminal_fact_probabilities.clone();
        let raw=super::super::slot_diagnostics::SlotDiagnostics::from_extraction(&example,&mut raw_extraction,&config);
        assert_eq!(raw.raw_kept_slots,0,"raw argmax must include NO_RELATION, not positive-only winner");
        extraction.round_readouts=(1..=8).map(|round|crate::extract::RoundReadout{round,
            facts:extraction.slots.iter().map(|slot|crate::extract::RoundFact{query:0,subject_span:Some(slot.subject_span),
                object_span:Some(slot.object_span),predicate_id:slot.predicate_id.clone(),emitted:slot.emitted}).collect(),mentions:Vec::new()}).collect();
        assert_eq!(round_counts(&example,&extraction,&config),vec![[c.tp,c.fp,c.fn_];8],
            "round metrics must use the same rated exact selected-span triples as the primary score");
        extraction.round_readouts[0].facts.iter_mut().for_each(|fact|fact.emitted=false);
        assert_eq!(round_counts(&example,&extraction,&config)[0],[0,0,1]);
        assert_eq!(round_curve(&[[1,0,1]])[0]["f1"],2.0/3.0);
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
