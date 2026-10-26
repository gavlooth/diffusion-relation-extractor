//! Final-A4 validation diagnostics. None of these actions opens native test data.
use std::collections::{BTreeMap,BTreeSet};
use std::path::PathBuf;
use std::time::Instant;
use rand::{Rng,SeedableRng,rngs::StdRng,seq::SliceRandom};
use serde::Serialize;
use serde_json::{Value,json};
use crate::extract::{EntityMentions,Extraction,ExtractionMode,Extractor,SpanInput,ThresholdReplay};
use crate::train::production_data::ProductionExample;
use super::modes::{self,Counts,DocumentScore,EndpointCoverage,Options};

pub const FACT_THRESHOLDS:[f32;12]=[0.0,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95];
const FACT_REPLAY_TOLERANCE:f32=1e-6;
const FACT_THRESHOLD_HUNDREDTHS:[u8;12]=[0,5,10,20,30,40,50,60,70,80,90,95];
const DROP_RATES:[f64;5]=[0.0,0.10,0.25,0.50,0.75];
const GOLD_MATCH_PRECISIONS:[f64;3]=[1.0,0.75,0.50];
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Check {Coverage,Proposer,Thresholds}
#[derive(Clone,Debug)]
pub struct PrecheckOptions {
    pub check:Check,pub training_state:PathBuf,pub revision:String,pub seeds:usize,pub correlated_drop:bool,
}
#[derive(Clone,Debug,Default,Serialize)]
pub struct ProposerCounts {
    pub gold_mentions:u64,pub true_mentions:u64,pub fake_mentions:u64,pub entities:u64,pub relation_candidates:u64,
    pub near_boundary_fakes:u64,pub random_fakes:u64,pub other_fakes:u64,pub requested_fakes:u64,
    pub gold_entities:u64,pub covered_gold_entities:u64,
}
impl ProposerCounts {
    fn add(&mut self,other:&Self){
        self.gold_mentions+=other.gold_mentions;self.true_mentions+=other.true_mentions;self.fake_mentions+=other.fake_mentions;
        self.entities+=other.entities;self.relation_candidates+=other.relation_candidates;
        self.near_boundary_fakes+=other.near_boundary_fakes;self.random_fakes+=other.random_fakes;
        self.other_fakes+=other.other_fakes;self.requested_fakes+=other.requested_fakes;
        self.gold_entities+=other.gold_entities;self.covered_gold_entities+=other.covered_gold_entities;
    }
    fn report(&self)->Value{json!({"counts":self,"achieved_mention_recall":ratio(self.true_mentions,self.gold_mentions),
        "achieved_gold_match_precision":ratio(self.true_mentions,self.true_mentions+self.fake_mentions),
        "gold_entity_coverage":ratio(self.covered_gold_entities,self.gold_entities)})}
}
fn ratio(n:u64,d:u64)->f64{if d==0{0.0}else{n as f64/d as f64}}
fn gold_mentions(example:&ProductionExample)->BTreeSet<(usize,usize)>{
    example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end))).collect()
}
fn inventory(extraction:&Extraction)->BTreeSet<(usize,usize)>{
    extraction.output.entities.iter().flat_map(|entity|std::iter::once((entity.span.start(),entity.span.end()))
        .chain(entity.mentions.iter().flatten().map(|span|(span.start(),span.end())))).collect()
}
fn document_seed(example:&ProductionExample,seed:usize)->u64{
    let digest=dre_text::source::sha256(format!("a4-proposer-v1:{}:{seed}",modes::record_digest(example)).as_bytes());
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 has eight bytes"))
}
/// Independent dropout samples unique intervals, not alias rows. Correlated dropout removes complete entities.
/// Fakes are UTF-8 intervals: half requested from one-character endpoint shifts, half random starts with
/// a surviving gold mention's character length. Exhaustive UTF-8 intervals fill any remaining shortage.
pub fn simulated_bank(example:&ProductionExample,drop:f64,precision:f64,seed:u64,correlated:bool)
    ->(Vec<EntityMentions>,ProposerCounts){
    assert!((0.0..=1.0).contains(&drop)&&precision>0.0&&precision<=1.0);
    let gold=gold_mentions(example);let mut rng=StdRng::seed_from_u64(seed);
    let mut surviving=gold.clone();let target_drop=(gold.len() as f64*drop).round() as usize;
    if correlated&&target_drop>0{
        let mut entities:Vec<_>=example.record.entities.iter().collect();entities.shuffle(&mut rng);
        for entity in entities{
            if gold.len()-surviving.len()>=target_drop{break;}
            for mention in &entity.mentions{surviving.remove(&(mention.start,mention.end));}
        }
    }else{
        let mut spans:Vec<_>=gold.iter().copied().collect();spans.shuffle(&mut rng);
        for span in spans.into_iter().take(target_drop){surviving.remove(&span);}
    }
    let mut bank=Vec::new();
    for (index,entity) in example.record.entities.iter().enumerate(){
        let mentions:BTreeSet<_>=entity.mentions.iter().map(|mention|(mention.start,mention.end)).filter(|span|surviving.contains(span)).collect();
        if !mentions.is_empty(){bank.push(EntityMentions{id:format!("true_{index}"),mentions:mentions.into_iter()
            .map(|(start_byte,end_byte)|SpanInput{start_byte,end_byte}).collect()});}
    }
    let requested=(surviving.len() as f64*(1.0/precision-1.0)).round() as usize;
    let text=&example.record.text;
    let boundaries:Vec<_>=text.char_indices().map(|(index,_)|index).chain(std::iter::once(text.len())).collect();
    let mut endpoint_owners=vec![None;boundaries.len()];
    for (index,token) in example.tokenized.tokens().iter().enumerate(){
        let first=boundaries.partition_point(|&byte|byte<token.raw.start());
        let after=boundaries.partition_point(|&byte|byte<=token.raw.end());
        for owner in &mut endpoint_owners[first..after]{
            let owner=owner.get_or_insert((index,index));owner.1=index;
        }
    }
    let legal=|span:(usize,usize)|{
        if span.0>=span.1||gold.contains(&span){return false;}
        let start=boundaries.binary_search(&span.0).expect("generated UTF-8 start");
        let end=boundaries.binary_search(&span.1).expect("generated UTF-8 end");
        endpoint_owners[start].zip(endpoint_owners[end]).is_some_and(|(start,end)|start.0<=end.1)
            &&crate::text::raw_to_tokens(example.tokenized.tokens(),dre_text::ByteSpan::new(span.0,span.1).expect("nonempty UTF-8 span")).is_some()
    };
    let mut near=BTreeSet::new();let mut lengths=Vec::new();
    for &(start,end) in &surviving{
        let a=boundaries.binary_search(&start).expect("gold start is UTF-8");let b=boundaries.binary_search(&end).expect("gold end is UTF-8");
        lengths.push(b-a);
        for (left,right) in [(a.checked_sub(1),Some(b)),(a.checked_add(1),Some(b)),
            (Some(a),b.checked_sub(1)),(Some(a),b.checked_add(1))]{
            if let (Some(left),Some(right))=(left,right){if left<right&&right<boundaries.len(){
                let span=(boundaries[left],boundaries[right]);if legal(span){near.insert(span);}
            }}
        }
    }
    let mut near:Vec<_>=near.into_iter().collect();near.shuffle(&mut rng);
    let mut fake=BTreeSet::new();let mut counts=ProposerCounts{gold_mentions:gold.len() as u64,true_mentions:surviving.len() as u64,
        requested_fakes:requested as u64,gold_entities:example.record.entities.len() as u64,
        covered_gold_entities:bank.len() as u64,..Default::default()};
    for span in near.iter().copied().take(requested/2){if fake.insert(span){counts.near_boundary_fakes+=1;}}
    if !lengths.is_empty(){
        for _ in 0..requested.saturating_mul(64){
            if fake.len()>=requested{break;}
            let width=lengths[rng.random_range(0..lengths.len())];
            if width>=boundaries.len(){continue;}
            let start=rng.random_range(0..boundaries.len()-width);
            let span=(boundaries[start],boundaries[start+width]);
            if legal(span)&&fake.insert(span){counts.random_fakes+=1;}
        }
    }
    for span in near{if fake.len()>=requested{break;}if fake.insert(span){counts.near_boundary_fakes+=1;}}
    'widths:for width in 1..boundaries.len(){for start in 0..boundaries.len()-width{
        if fake.len()>=requested{break 'widths;}
        let span=(boundaries[start],boundaries[start+width]);if legal(span)&&fake.insert(span){counts.other_fakes+=1;}
    }}
    counts.fake_mentions=fake.len() as u64;
    for (index,(start_byte,end_byte)) in fake.into_iter().enumerate(){bank.push(EntityMentions{id:format!("fake_{index}"),
        mentions:vec![SpanInput{start_byte,end_byte}]});}
    counts.entities=bank.len() as u64;counts.relation_candidates=(bank.len()*bank.len().saturating_sub(1)) as u64;
    (bank,counts)
}

fn document(example:&ProductionExample,counts:Counts,seconds:f64)->DocumentScore{
    DocumentScore{id:example.record.id.clone(),source:example.record.source.clone(),language:example.record.language.clone(),
        record_sha256:modes::record_digest(example),counts,seconds,boundary_variants:BTreeMap::new(),missed_spans:Vec::new(),
        round_counts:Vec::new(),refinement:Default::default(),proposed_slot_diagnostics:Default::default(),mention_bank:None}
}
/// Apply only actual downstream replay decisions. There is no default probability for missing Fact rows.
fn apply_replay_and_score(example:&ProductionExample,extraction:&mut Extraction,replay:&ThresholdReplay,config:&crate::RelationExtractorConfig)->Result<(Counts,f32),String>{
    let diagnostic=extraction.diagnostics.as_ref().ok_or("threshold replay requires captured query identities")?;
    if diagnostic.report_slot_indices.len()!=extraction.slots.len(){return Err("captured report query identities differ from slots".into());}
    let by_query:BTreeMap<_,_>=replay.facts.iter().map(|fact|(fact.query,fact)).collect();
    if by_query.len()!=replay.facts.len(){return Err("duplicate query identity in threshold replay".into());}
    let mut max_probability_deviation=0.0f32;
    extraction.output_diagnostics.fact_rejected=0;extraction.output_diagnostics.duplicate_removed=0;extraction.output_diagnostics.hard_repaired=0;
    for (slot,query) in extraction.slots.iter_mut().zip(&diagnostic.report_slot_indices){
        let fact=by_query.get(query).ok_or("threshold replay omitted an actual Fact row")?;
        if fact.subject_span!=Some((slot.subject_span.start(),slot.subject_span.end()))||fact.object_span!=Some((slot.object_span.start(),slot.object_span.end())){
            return Err("threshold replay changed decoded endpoints".into());
        }
        if !fact.fact_probability.is_finite()||!(0.0..=1.0).contains(&fact.fact_probability){return Err("threshold replay contains invalid Fact probability".into());}
        let deviation=(fact.fact_probability-slot.fact_probability).abs();
        if !slot.fact_probability.is_finite()||deviation>FACT_REPLAY_TOLERANCE{
            return Err(format!("threshold replay changed a cached Fact probability by {deviation}, tolerance {FACT_REPLAY_TOLERANCE}"));
        }
        max_probability_deviation=max_probability_deviation.max(deviation);
        slot.predicate_id.clone_from(&fact.predicate_id);slot.emitted=fact.emitted;
        slot.duplicate_representative=fact.duplicate_representative;slot.hard_constraint_repair=fact.hard_constraint_repair;
        if fact.fact_probability<replay.threshold{extraction.output_diagnostics.fact_rejected+=1;}
        else if fact.duplicate_representative!=Some(*query){extraction.output_diagnostics.duplicate_removed+=1;}
        if fact.hard_constraint_repair{extraction.output_diagnostics.hard_repaired+=1;}
    }
    Ok((modes::score(example,extraction,config,false),max_probability_deviation))
}
/// Tiny numerical changes must not alter the existing half-threshold decisions.
fn check_baseline_replay(extraction:&Extraction,replay:&ThresholdReplay)->Result<(),String>{
    if replay.threshold!=0.5{return Err("baseline replay must use threshold0.5".into());}
    let diagnostic=extraction.diagnostics.as_ref().ok_or("threshold replay requires captured query identities")?;
    let by_query:BTreeMap<_,_>=replay.facts.iter().map(|fact|(fact.query,fact)).collect();
    for (slot,query) in extraction.slots.iter().zip(&diagnostic.report_slot_indices){
        let fact=by_query.get(query).ok_or("threshold replay omitted an actual Fact row")?;
        if (fact.fact_probability>=0.5)!=(slot.fact_probability>=0.5)||fact.emitted!=slot.emitted
            ||fact.predicate_id!=slot.predicate_id||fact.duplicate_representative!=slot.duplicate_representative
            ||fact.hard_constraint_repair!=slot.hard_constraint_repair{
            return Err("threshold0.5 replay changed a baseline output decision".into());
        }
    }
    Ok(())
}
fn aggregate(documents:&[DocumentScore],options:&Options)->Value{
    modes::aggregate(&documents.iter().collect::<Vec<_>>(),options.bootstrap_samples,options.bootstrap_seed,None)
}
fn paired(control:&[DocumentScore],treatment:&[DocumentScore],options:&Options)->Value{
    let keys:Vec<_>=control.iter().map(|document|document.record_sha256.as_str()).collect();
    let a:Vec<_>=control.iter().map(|document|document.counts.clone()).collect();
    let b:Vec<_>=treatment.iter().map(|document|document.counts.clone()).collect();
    super::comparison::paired_summary(&keys,&a,&b,options.bootstrap_samples,options.bootstrap_seed)
}
#[derive(Serialize)]
struct CoverageDocument {id:String,source:String,language:String,record_sha256:String,seconds:f64,
    query_endpoints:Vec<crate::learned_output::QueryEndpoint>,
    rounds:BTreeMap<usize,EndpointCoverage>,mention_token_length:BTreeMap<usize,BTreeMap<String,EndpointCoverage>>}
fn coverage_document(example:&ProductionExample,extraction:&Extraction,seconds:f64,nr:usize)->Result<CoverageDocument,String>{
    let endpoints=&extraction.diagnostics.as_ref().ok_or("all-query coverage requires endpoint capture")?.query_endpoints;
    let mut grouped=BTreeMap::<usize,Vec<_>>::new();for endpoint in endpoints{grouped.entry(endpoint.round).or_default().push(endpoint);}
    let mut rounds=BTreeMap::new();let mut mention_token_length=BTreeMap::new();
    let widths:BTreeSet<_>=gold_mentions(example).into_iter().map(|span|crate::text::raw_to_tokens(example.tokenized.tokens(),
        dre_text::ByteSpan::new(span.0,span.1).expect("gold span")).map(|tokens|tokens.end-tokens.start)).collect();
    let final_round=grouped.keys().next_back().copied();
    for (round,endpoints) in grouped{
        let inventory=if Some(round)==final_round{inventory(extraction)}else{
            extraction.round_readouts.iter().find(|readout|readout.round==round).ok_or("captured endpoint round has no actual inventory readout")?
                .mentions.iter().map(|span|(span.start(),span.end())).collect()
        };
        rounds.insert(round,modes::endpoint_coverage(example,&endpoints,&inventory,nr,None));
        mention_token_length.insert(round,widths.iter().map(|&width|(width.map_or_else(||"unavailable".into(),|width|width.to_string()),
            modes::endpoint_coverage(example,&endpoints,&inventory,nr,Some(width)))).collect());
    }
    Ok(CoverageDocument{id:example.record.id.clone(),source:example.record.source.clone(),language:example.record.language.clone(),
        record_sha256:modes::record_digest(example),seconds,query_endpoints:endpoints.clone(),rounds,mention_token_length})
}
fn coverage_summary(items:&[(&str,&EndpointCoverage)],options:&Options)->Value{
    let mut groups=BTreeMap::<&str,EndpointCoverage>::new();
    for &(key,counts) in items{groups.entry(key).or_default().add(counts);}
    let groups:Vec<_>=groups.into_values().collect();let mut total=EndpointCoverage::default();
    for counts in &groups{total.add(counts);}
    let metrics=|counts:&EndpointCoverage|{
        let mention=ratio(counts.all_query_mentions_matched,counts.gold_mentions);
        let inventory_mention=ratio(counts.inventory_mentions_matched,counts.gold_mentions);
        let entity=ratio(counts.all_query_entities_covered,counts.gold_entities);
        let inventory_entity=ratio(counts.inventory_entities_covered,counts.gold_entities);
        let pair=ratio(counts.all_query_pairs_covered,counts.gold_pairs);
        let inventory_pair=ratio(counts.inventory_pairs_covered,counts.gold_pairs);
        [mention,inventory_mention,entity,inventory_entity,pair,inventory_pair,ratio(counts.same_query_pairs_covered,counts.gold_pairs),
            mention-inventory_mention,entity-inventory_entity,pair-inventory_pair]
    };
    let mut rng=StdRng::seed_from_u64(options.bootstrap_seed);
    let mut draws:[Vec<f64>;10]=std::array::from_fn(|_|Vec::with_capacity(options.bootstrap_samples));
    for _ in 0..options.bootstrap_samples{
        let mut sampled=EndpointCoverage::default();
        for _ in 0..groups.len(){sampled.add(&groups[rng.random_range(0..groups.len())]);}
        for (draw,value) in draws.iter_mut().zip(metrics(&sampled)){draw.push(value);}
    }
    let names=["all_query_mention_recall","output_inventory_mention_recall","all_query_entity_coverage","output_inventory_entity_coverage",
        "all_query_ordered_pair_coverage","output_inventory_ordered_pair_coverage","same_query_ordered_pair_coverage",
        "all_query_minus_inventory_mention_recall","all_query_minus_inventory_entity_coverage","all_query_minus_inventory_pair_coverage"];
    let intervals:BTreeMap<_,_>=names.into_iter().zip(metrics(&total)).zip(draws).map(|((name,value),mut draws)|{
        draws.sort_by(f64::total_cmp);(name,json!({"value":value,"ci95":[modes::percentile(&draws,0.025),modes::percentile(&draws,0.975)]}))
    }).collect();
    let mut report=total.report();report["metrics"]=json!(intervals);
    report["canonical_document_clusters"]=json!(groups.len());report["document_rows"]=json!(items.len());report
}
fn coverage_report(documents:&[CoverageDocument],options:&Options)->Value{
    let mut overall=BTreeMap::<usize,Vec<(&str,&EndpointCoverage)>>::new();
    let mut sources=BTreeMap::<&str,BTreeMap<usize,Vec<(&str,&EndpointCoverage)>>>::new();
    let mut languages=BTreeMap::<&str,BTreeMap<usize,Vec<(&str,&EndpointCoverage)>>>::new();
    let mut widths=BTreeMap::<usize,BTreeMap<&str,Vec<(&str,&EndpointCoverage)>>>::new();
    for document in documents{
        for (&round,counts) in &document.rounds{
            let item=(document.record_sha256.as_str(),counts);
            overall.entry(round).or_default().push(item);
            sources.entry(&document.source).or_default().entry(round).or_default().push(item);
            languages.entry(&document.language).or_default().entry(round).or_default().push(item);
        }
        for (&round,slices) in &document.mention_token_length{for (width,counts) in slices{
            widths.entry(round).or_default().entry(width).or_default().push((document.record_sha256.as_str(),counts));
        }}
    }
    let report=|rounds:&BTreeMap<usize,Vec<(&str,&EndpointCoverage)>>|rounds.iter()
        .map(|(round,counts)|(round.to_string(),coverage_summary(counts,options))).collect::<BTreeMap<_,_>>();
    json!({"per_round":report(&overall),"by_source":sources.iter().map(|(key,value)|(key,report(value))).collect::<BTreeMap<_,_>>(),
        "by_language":languages.iter().map(|(key,value)|(key,report(value))).collect::<BTreeMap<_,_>>(),
        "by_mention_token_length":widths.iter().map(|(round,slices)|(round.to_string(),slices.iter()
            .map(|(width,counts)|(width,coverage_summary(counts,options))).collect::<BTreeMap<_,_>>())).collect::<BTreeMap<_,_>>(),
        "documents":documents,"semantics":{"endpoints":"all real BoundaryPair choices before retained-NO_RELATION / zero-mass exclusion; NONE is absent, counterpart may contribute",
        "exclusion_counts":"only means absent from output inventory; retained-NO_RELATION and zero-mass reasons may overlap",
        "width_slices":"source-token covering width over overlapping token covers; entity aliases restricted to that width; pair denominator requires both entities to have an alias of that width; query counters repeated, not additive across widths",
        "rounds":"actual cached A4 calls only; no denoiser rerun; final output inventory unchanged by Fact thresholds",
        "intervals":"paired canonical-record-cluster percentile bootstrap; each sampled cluster carries every repeated row; identical draws for all-query and inventory; zero denominators map to zero"}})
}

pub fn evaluate(options:&Options,precheck:&PrecheckOptions)->Result<Value,String>{
    if !matches!(options.documents,216|1000)||options.bootstrap_samples<100||options.threads==0{return Err("documents must be 216 or 1000; bootstrap >=100; threads positive".into());}
    if precheck.check==Check::Thresholds&&options.documents!=1000{return Err("threshold fitting requires native-1000 (784 fit records plus historical 216)".into());}
    if !matches!(precheck.seeds,1|3)||precheck.revision.is_empty(){return Err("proposer seeds must be 1 or 3 and evaluator revision is required".into());}
    let state:Value=serde_json::from_slice(&std::fs::read(&precheck.training_state).map_err(|error|format!("training state {}: {error}",precheck.training_state.display()))?).map_err(|error|error.to_string())?;
    let consumed_tokens=state["consumed_tokens"].as_u64().ok_or("training state lacks the actual consumed_tokens counter")?;
    let started=Instant::now();let mut extractor=Extractor::from_bundle(&options.bundle).map_err(|error|error.to_string())?;
    extractor.calibration=None;extractor.record_round_readouts=precheck.check==Check::Coverage;
    if extractor.config.denoiser.refinement_steps!=8||extractor.config.denoiser.max_refinement_steps!=8{return Err("final-A4 diagnostics require native eight-round checkpoints, without schedule emulation".into());}
    let (examples,cohort)=modes::cohort(options,&extractor)?;
    let pool=rayon::ThreadPoolBuilder::new().num_threads(options.threads).build().map_err(|error|error.to_string())?;
    let result=match precheck.check{
        Check::Coverage=>{
            let documents=modes::document_map(&pool,&examples,options.threads,&|example|{
                let now=Instant::now();let extraction=extractor.extract_mode_with_prechecks(&example.record.id,example.record.text.as_bytes(),None,
                    ExtractionMode::ProposedEntities,None,true,&[],&example.output_schema).map_err(|error|error.to_string())?;
                coverage_document(example,&extraction,now.elapsed().as_secs_f64(),extractor.config.no_relation_label())
            })?;
            coverage_report(&documents,options)
        },
        Check::Thresholds=>thresholds(&examples,&extractor,&pool,options)?,
        Check::Proposer=>proposer(&examples,&extractor,&pool,options,precheck)?,
    };
    Ok(json!({"version":1,"kind":format!("final_a4_{:?}",precheck.check).to_lowercase(),"bundle":options.bundle,
        "manifest":extractor.manifest,"config":extractor.config,"query_policy":extractor.config.denoiser.source_queries,
        "posterior_policy_sha256":super::calibration::posterior_policy_sha256(&extractor.config),"cohort":cohort,
        "actual_consumed_tokens":consumed_tokens,"training_state":precheck.training_state,
        "training_state_sha256":crate::train::checkpoint_bundle::checksum(&precheck.training_state).map_err(|error|error.to_string())?,
        "evaluator_revision":precheck.revision,"evaluator_sha256":crate::train::checkpoint_bundle::checksum(&std::env::current_exe().map_err(|error|error.to_string())?).map_err(|error|error.to_string())?,
        "inference":{"calibration":"not applied","schedule":"native_A4_eight_calls","threads":options.threads,"cold_jit":"included","test_opened":false},
        "bootstrap":{"unit":"canonical record hash clusters; identical draws across treatments","samples":options.bootstrap_samples,"seed":options.bootstrap_seed},
        "wall_seconds":started.elapsed().as_secs_f64(),"result":result}))
}

fn thresholds(examples:&[ProductionExample],extractor:&Extractor,pool:&rayon::ThreadPool,options:&Options)->Result<Value,String>{
    let rows=modes::document_map(pool,examples,options.threads,&|example|{
        let now=Instant::now();let mut extraction=extractor.extract_mode_with_prechecks(&example.record.id,example.record.text.as_bytes(),None,
            ExtractionMode::ProposedEntities,None,true,&FACT_THRESHOLDS,&example.output_schema).map_err(|error|error.to_string())?;
        let seconds=now.elapsed().as_secs_f64();let baseline=document(example,modes::score(example,&extraction,&extractor.config,false),seconds);
        let replays=std::mem::take(&mut extraction.diagnostics.as_mut().ok_or("missing threshold capture")?.threshold_replays);
        if replays.len()!=FACT_THRESHOLDS.len(){return Err("threshold capture did not replay every threshold".into());}
        let half=replays.iter().find(|replay|replay.threshold==0.5).ok_or("threshold capture omitted baseline0.5")?;
        check_baseline_replay(&extraction,half)?;
        let (replayed_baseline,_)=apply_replay_and_score(example,&mut extraction,half,&extractor.config)?;
        if replayed_baseline!=baseline.counts{return Err("threshold0.5 replay changed baseline score or counters".into());}
        let trials=replays.iter().map(|replay|{
            let (counts,max_probability_deviation)=apply_replay_and_score(example,&mut extraction,replay,&extractor.config)?;
            Ok((document(example,counts,replay.seconds),
                json!({"threshold":replay.threshold,"seconds":replay.seconds,"duplicate_pairs_scored":replay.duplicate_pairs_scored,
                    "energy_candidates":replay.energy_candidates,"max_fact_probability_deviation":max_probability_deviation})))
        }).collect::<Result<Vec<_>,String>>()?;
        Ok((baseline,trials))
    })?;
    threshold_report(&rows,options)
}
fn threshold_report(rows:&[(DocumentScore,Vec<(DocumentScore,Value)>)],options:&Options)->Result<Value,String>{
    if rows.len()!=1000||rows.iter().any(|row|row.1.len()!=FACT_THRESHOLDS.len()){
        return Err("threshold report requires1000 rows and the complete threshold grid".into());
    }
    let baseline:Vec<_>=rows.iter().map(|row|row.0.clone()).collect();
    let mut trials=Vec::new();let mut fit_f1=Vec::new();
    for (index,&threshold) in FACT_THRESHOLDS.iter().enumerate(){
        let documents:Vec<_>=rows.iter().map(|row|row.1[index].0.clone()).collect();
        let fit=aggregate(&documents[216..],options);fit_f1.push(fit["metrics"]["f1"]["value"].as_f64().expect("finite F1"));
        trials.push(json!({"threshold":threshold,"fit_784":fit,"historical_216":aggregate(&documents[..216],options),
            "validation_1000":aggregate(&documents,options),"documents":documents,
            "work":rows.iter().map(|row|&row.1[index].1).collect::<Vec<_>>() }));
    }
    let selected=select_threshold(&fit_f1)?;
    let treatment:Vec<_>=rows.iter().map(|row|row.1[selected].0.clone()).collect();
    Ok(json!({"thresholds":FACT_THRESHOLDS,"selected_threshold":FACT_THRESHOLDS[selected],"selected_index":selected,
        "selection":"maximize micro F1 on extension rows216..1000 only; ties choose closest to0.5 then lower threshold; 216 not fitted; full1000 includes fitting records",
        "fit_record_hashes":baseline[216..].iter().map(|document|&document.record_sha256).collect::<Vec<_>>(),
        "trials":trials,"baseline_0_5":aggregate(&baseline,options),"selected_historical_216":aggregate(&treatment[..216],options),
        "selected_validation_1000":aggregate(&treatment,options),
        "paired_selected_minus_baseline_216":paired(&baseline[..216],&treatment[..216],options),
        "paired_selected_minus_baseline_1000":paired(&baseline,&treatment,options),
        "work":"one encoder/proposed episode per document; full downstream Fact/link/duplicate/hard-rule/energy decisions recomputed per threshold from cached features; newly active duplicate edges really scored; probabilities for excluded rows never invented"}))
}
fn select_threshold(f1:&[f64])->Result<usize,String>{
    if f1.len()!=FACT_THRESHOLDS.len()||f1.iter().any(|value|!value.is_finite()){return Err("threshold F1 grid is incomplete or nonfinite".into());}
    Ok((0..f1.len()).max_by(|&a,&b|f1[a].total_cmp(&f1[b])
        .then_with(||FACT_THRESHOLD_HUNDREDTHS[b].abs_diff(50).cmp(&FACT_THRESHOLD_HUNDREDTHS[a].abs_diff(50)))
        .then_with(||FACT_THRESHOLD_HUNDREDTHS[b].cmp(&FACT_THRESHOLD_HUNDREDTHS[a]))).expect("nonempty thresholds"))
}
#[derive(Clone,Serialize)]
struct ProposerDocument {score:DocumentScore,proposer:ProposerCounts,seed:u64}
fn proposer(examples:&[ProductionExample],extractor:&Extractor,pool:&rayon::ThreadPool,options:&Options,precheck:&PrecheckOptions)->Result<Value,String>{
    let mut settings=Vec::new();
    for drop in DROP_RATES{for precision in GOLD_MATCH_PRECISIONS{for seed in 0..precheck.seeds{settings.push((drop,precision,seed,false));}}}
    if precheck.correlated_drop{for drop in DROP_RATES{for precision in GOLD_MATCH_PRECISIONS{for seed in 0..precheck.seeds{settings.push((drop,precision,seed,true));}}}}
    settings.push((1.0,1.0,0,false));
    let rows=modes::document_map(pool,examples,options.threads,&|example|{
        let now=Instant::now();let baseline=extractor.extract_mode_with_schema(&example.record.id,example.record.text.as_bytes(),None,ExtractionMode::ProposedEntities,None,&example.output_schema)
            .map_err(|error|error.to_string())?;
        let baseline=document(example,modes::score(example,&baseline,&extractor.config,false),now.elapsed().as_secs_f64());
        let mut trials=Vec::<ProposerDocument>::with_capacity(settings.len());
        for &(drop,precision,index,correlated) in &settings{
            if correlated&&drop==0.0{
                let independent=settings.iter().position(|&(other_drop,other_precision,other_seed,other_correlated)|
                    other_drop==drop&&other_precision==precision&&other_seed==index&&!other_correlated).expect("independent grid comes first");
                trials.push(trials[independent].clone());continue;
            }
            let seed=document_seed(example,index);let (bank,proposer)=simulated_bank(example,drop,precision,seed,correlated);
            let now=Instant::now();let extraction=extractor.extract_mode_with_schema(&example.record.id,example.record.text.as_bytes(),Some(&bank),ExtractionMode::ProvidedEntities,None,&example.output_schema)
                .map_err(|error|error.to_string())?;
            trials.push(ProposerDocument{score:document(example,modes::score(example,&extraction,&extractor.config,false),now.elapsed().as_secs_f64()),proposer,seed});
        }
        Ok((baseline,trials))
    })?;
    let baseline:Vec<_>=rows.iter().map(|row|row.0.clone()).collect();let mut grid=Vec::with_capacity(settings.len());
    for (index,&(drop,precision,seed,correlated)) in settings.iter().enumerate(){
        let documents:Vec<_>=rows.iter().map(|row|row.1[index].clone()).collect();
        let scores:Vec<_>=documents.iter().map(|document|document.score.clone()).collect();
        let mut achieved=ProposerCounts::default();let mut redocred=ProposerCounts::default();
        let mut slices=BTreeMap::<String,ProposerCounts>::new();
        for document in &documents{achieved.add(&document.proposer);if document.score.source=="redocred"{redocred.add(&document.proposer);}
            slices.entry(format!("{}/{}",document.score.source,document.score.language)).or_default().add(&document.proposer);}
        grid.push(json!({"drop_rate":drop,"target_gold_match_precision":precision,"seed_index":seed,
            "drop_kind":if drop==1.0{"empty_bank"}else if correlated{"entity_correlated"}else{"independent_unique_mentions"},
            "reused_independent_zero_drop":correlated&&drop==0.0,
            "achieved":achieved.report(),"redocred_annotation_relative_mentions":redocred.report(),
            "achieved_by_source_language":slices.iter().map(|(key,value)|(key,value.report())).collect::<BTreeMap<_,_>>(),
            "relation_metrics":aggregate(&scores,options),"paired_against_native_proposed":paired(&baseline,&scores,options),
            "by_source":modes::slices(&scores,options.bootstrap_samples,options.bootstrap_seed,true),
            "by_language":modes::slices(&scores,options.bootstrap_samples,options.bootstrap_seed,false),"documents":documents}));
    }
    Ok(json!({"independent_grid_first":true,"seeds":precheck.seeds,"correlated_drop_included":precheck.correlated_drop,"grid":grid,
        "native_proposed_baseline":aggregate(&baseline,options),"baseline_documents":baseline,
        "semantics":{"scoring":"native proposed-style exact selected raw spans, never supplied IDs; complete evaluation gold and rated-pair denominator unchanged; unknown pairs unscored",
        "bank":"surviving original clusters; absent entities removed; distinct fake intervals each singleton; ordinary provided all ordered pairs, including fake entities; no source-rated candidate restriction",
        "fake_mix":"half requested from legal one-character endpoint shifts, remainder length-matched random UTF-8 intervals; additional shifts / exhaustive intervals only to fill shortages; achieved generation counts recorded",
        "precision":"gold-match precision against released annotations, not real-world precision on partial sources; Re-DocRED reported separately; empty-denominator rate zero",
        "correlated_drop":"shuffle entities then remove their entire mention sets until requested unique-mention drop count reached; aliases shared across clusters removed together; achieved drop may overshoot",
        "cost":"each distinct trial uses the public provided computation and repeats tokenization/encoder; correlated zero-drop rows reuse the identical independent bank and extraction, including its measured latency; native eight calls, not A5 seven-call emulation"}}))
}
#[cfg(test)]
mod tests;
