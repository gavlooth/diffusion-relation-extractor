//! Registered H070 exception to the standard same-query-policy comparison. Reads referee
//! evidence only: never loads either decoder or infers the control policy from treatment data.
use std::{collections::BTreeMap,path::{Path,PathBuf}};
use rand::{SeedableRng,rngs::StdRng};
use serde::{Deserialize,Deserializer,Serialize};
use serde_json::{Value,json};
use super::{Cohort,Counts,Identity,Overall,COHORT_SEED,draw_clusters,f1_decision,percentile,read_json};
use crate::eval::{modes::digest,pressure::PressureScore};
use crate::extract::ExtractionExit;

const OFFSETS:[usize;3]=[24,48,72];
const SOURCES:[&str;5]=["redfm","sredfm","redocred","klue","webred"];
const SAMPLES:usize=2000;
const SEED:u64=20261124;
const CAP:usize=320; // Registered matched tier only; not an extractor default.
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct ArmPin {evaluator_sha256:String,posterior_policy_sha256:String,query_policy:Value}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Files {offset:usize,control:PathBuf,treatment:PathBuf}
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    cohort_sha256:String,trusted_inventory_sha256:String,trusted_count_by_record:BTreeMap<String,u64>,
    deadline_ns_by_record:BTreeMap<String,u64>,control:ArmPin,treatment:ArmPin,checkpoints:[Files;3],
}
fn hash(s:&str)->bool{s.len()==64&&s.bytes().all(|c|c.is_ascii_digit()||(b'a'..=b'f').contains(&c))}
impl Inputs {
    fn validate(&self)->Result<(),String>{
        let a=&self.control;let b=&self.treatment;
        if [&self.cohort_sha256,&self.trusted_inventory_sha256,&a.evaluator_sha256,&a.posterior_policy_sha256,&b.evaluator_sha256,&b.posterior_policy_sha256].iter().any(|x|!hash(x)){
            return Err("H070 admission needs pinned SHA-256 identities for both evaluators and posterior policies, cohort and trust inventory".into());
        }
        if a.posterior_policy_sha256==b.posterior_policy_sha256||a.query_policy["minimum_slots"]!=256||a.query_policy["long_document_slots"]!="next_power_of_two(max(256,ceil(tokens/2)))"{
            return Err("H070 control must be the pinned original fixed-slot decoder".into());
        }
        let slots=b.query_policy["max_slots"].as_u64().filter(|n|*n>0).ok_or("H070 treatment needs its positive operational slot limit")?;
        if b.query_policy!=json!({"canvas":"adaptive slot births from zero; local EMPTY","max_slots":slots,"max_calls":CAP}){return Err("unregistered H070 treatment query policy".into());}
        if self.checkpoints.each_ref().map(|f|f.offset)!=OFFSETS{return Err("H070 requires +24/+48/+72 once each, in order".into());}
        if self.deadline_ns_by_record.iter().any(|(k,n)|!hash(k)||*n==0)||self.trusted_count_by_record.keys().any(|k|!self.deadline_ns_by_record.contains_key(k)){
            return Err("invalid pinned deadlines or trusted intersection".into());
        }
        Ok(())
    }
}

// Only decode fields needed by the decision. In particular ignore candidate pools, tensors,
// source spans and raw pressure probabilities. Missing fields cannot default to a zero score.
#[derive(Deserialize)] struct Checkpoint{optimizer_steps:usize}
#[derive(Deserialize)] struct Evidence {
    version:u32,evaluator_sha256:String,posterior_policy_sha256:String,model_sha256:String,query_policy:Value,
    trusted_inventory_sha256:String,deadline_ns_by_record:BTreeMap<String,u64>,max_calls:usize,
    manifest:Checkpoint,cohort:Cohort,modes:ModeSet,
}
#[derive(Deserialize)] struct ModeSet{proposed_entities:Rows}
#[derive(Deserialize)] struct Rows{status:String,documents_total:usize,documents_skipped:usize,documents_evaluated:usize,overall:Overall,documents:Vec<Row>}
#[derive(Deserialize)] struct Row{id:String,source:String,language:String,record_sha256:String,counts:Counts,diffusion:Trace,refinement:Refinement}
#[derive(Deserialize)] struct Refinement{steps:Vec<Call>}
#[derive(Deserialize)] struct Call{step:usize,trajectories:usize,pressure:Option<Vec<StateId>>}
#[derive(Deserialize)] struct StateId{trajectory:usize}
fn nullable<'de,D:Deserializer<'de>,T:Deserialize<'de>>(d:D)->Result<Option<T>,D::Error>{Option::<T>::deserialize(d)}
#[derive(Deserialize)] struct Trace {
    id:String,source:String,record_sha256:String,termination:ExtractionExit,elapsed_ms:f64,exhaustive:bool,
    #[serde(deserialize_with="nullable")]trusted_count:Option<u64>,
    #[serde(deserialize_with="nullable")]missed_without_readout:Option<u64>,steps:Vec<Step>,pressure:Vec<PressureScore>,
}
#[derive(Deserialize)] struct Step {
    step:usize,counts:[u64;3],completed_ms:f64,reference_targets:u64,distinct_predicted_entity_facts:u64,
    labelled_facts:u64,#[serde(deserialize_with="nullable")]labelled_log_p_sum:Option<f64>,
    rematched_assigned:u64,#[serde(deserialize_with="nullable")]rematched_log_p_sum:Option<f64>,rematched_moved_targets:u64,
    gold_likelihood_unavailable_documents:u64,
}

const ROLE:[&str;8]=["recall","f1","trusted_exact_count_accuracy","trusted_absolute_count_error","fixed_assignment_coverage","rematched_assignment_coverage","fixed_assigned_mean_log_p","rematched_assigned_mean_log_p"];
const N:usize=2*ROLE.len()+4;
const TIME:usize=2*ROLE.len();const FAILED:usize=TIME+1;const PRIOR:usize=TIME+2;const TRAINED:usize=TIME+3;
#[derive(Clone,Copy,Default,Serialize)]struct Ratio{sum:f64,den:u64}
impl Ratio{
    fn new(sum:f64,den:u64)->Self{Self{sum,den}}
    fn point(self,empty_zero:bool)->Option<f64>{if self.den==0{return empty_zero.then_some(0.);}let v=self.sum/self.den as f64;v.is_finite().then_some(v)}
}
#[derive(Clone,Copy)]struct Scores([Ratio;N]);
impl Default for Scores{fn default()->Self{Self([Ratio::default();N])}}
impl Scores{
    fn add(&mut self,other:&Self){for (a,b) in self.0.iter_mut().zip(&other.0){a.sum+=b.sum;a.den+=b.den;}}
    fn role(&mut self,role:usize,step:Option<&Step>,refs:u64,trusted:Option<u64>)->Result<(),String>{
        let [tp,fp,missed]=step.map_or([0,0,refs],|s|s.counts);
        if tp+missed!=refs{return Err("endpoint misses do not retain all reference targets".into());}
        let mut r=[Ratio::default();8];
        r[0]=Ratio::new(tp as f64,refs);r[1]=Ratio::new((2*tp) as f64,2*tp+fp+missed);
        if let Some(gold)=trusted{r[2].den=1;if let Some(s)=step{
            r[2].sum=u64::from(gold==s.distinct_predicted_entity_facts) as f64;r[3]=Ratio::new(gold.abs_diff(s.distinct_predicted_entity_facts) as f64,1);
        }}
        r[4].den=refs;r[5].den=refs;
        if let Some(s)=step {
            if s.reference_targets!=refs||s.labelled_facts>refs||s.rematched_assigned>refs||s.rematched_moved_targets>s.rematched_assigned||s.gold_likelihood_unavailable_documents!=0{return Err("missing/inconsistent endpoint assignment measurements".into());}
            for (i,(n,log_sum)) in [(s.labelled_facts,s.labelled_log_p_sum),(s.rematched_assigned,s.rematched_log_p_sum)].into_iter().enumerate(){
                // serde_json serializes an actual negative-infinite sum as null. Its assigned
                // denominator is retained, unlike an unassigned event (zero sum and zero count).
                if n==0&&log_sum!=Some(0.){return Err("unassigned targets cannot have a log score".into());}
                r[4+i].sum=n as f64;r[6+i]=Ratio::new(log_sum.unwrap_or(f64::NEG_INFINITY),n);
            }
        }
        self.0[role*8..(role+1)*8].copy_from_slice(&r);Ok(())
    }
    fn value(&self,i:usize)->Option<f64>{if i==FAILED{Some(self.0[i].sum)}else{self.0[i].point(i<TIME&&i%8<2)}}
}
#[derive(Default,Serialize)]struct Accounting {
    document_rows:u64,trusted_rows:u64,no_readout:u64,exits:BTreeMap<ExtractionExit,u64>,
    pressure_states:u64,missing_zero:u64,missing_positive:u64,changed_executed_batch:u64,executed_multi_slot_birth:u64,
    natural_stop_while_missing:u64,changed_to_natural_stop_on_zero_missing:u64,first_moved_targets:u64,terminal_moved_targets:u64,
}
impl Accounting{
    fn add(&mut self,other:&Self){
        macro_rules! sum {($($field:ident),*)=>{$(self.$field+=other.$field;)*}}
        sum!(document_rows,trusted_rows,no_readout,pressure_states,missing_zero,missing_positive,changed_executed_batch,
            executed_multi_slot_birth,natural_stop_while_missing,changed_to_natural_stop_on_zero_missing,first_moved_targets,terminal_moved_targets);
        for (reason,n) in &other.exits{*self.exits.entry(reason.clone()).or_default()+=n;}
    }
}
#[derive(Serialize)]struct Readout {call:usize,completed_ms:f64,predicted_distinct:u64,counts:[u64;3]}
impl From<&Step> for Readout{fn from(s:&Step)->Self{Self{call:s.step,completed_ms:s.completed_ms,predicted_distinct:s.distinct_predicted_entity_facts,counts:s.counts}}}
#[derive(Serialize)]struct AuditRow {record_sha256:String,actual_ms:f64,termination:ExtractionExit,missed_without_readout:Option<u64>,trusted_count:Option<u64>,first:Option<Readout>,terminal:Option<Readout>}
struct Indexed{rows:Vec<Scores>,references:Vec<u64>,audit:Vec<AuditRow>,account:BTreeMap<String,Accounting>,model:String}
fn index(report:Evidence,pins:&Inputs,offset:usize,learned:bool)->Result<Indexed,String>{
    let pin=if learned{&pins.treatment}else{&pins.control};let c=&report.cohort;
    if report.version!=3||report.manifest.optimizer_steps!=8064+offset||!hash(&report.model_sha256){return Err("checkpoint step or report provenance mismatch".into());}
    if report.evaluator_sha256!=pin.evaluator_sha256||report.posterior_policy_sha256!=pin.posterior_policy_sha256||report.query_policy!=pin.query_policy{return Err("report does not use its arm's exact pinned evaluator and query/posterior policy".into());}
    if report.trusted_inventory_sha256!=pins.trusted_inventory_sha256||report.deadline_ns_by_record!=pins.deadline_ns_by_record||report.max_calls!=CAP{return Err("trusted manifest, per-document deadlines or call cap differ from registration".into());}
    let serialized=c.records.iter().map(|r|json!({"source":r.source,"language":r.language,"id":r.id,"record_sha256":r.record_sha256})).collect::<Vec<_>>();
    if c.name!="native-216-v1"||c.split!="validation"||c.seed!=COHORT_SEED||c.checked_diagnostics||c.test_splits_opened||c.records.len()!=216||c.sha256!=pins.cohort_sha256||digest(&serde_json::to_vec(&serialized).map_err(|e|e.to_string())?)!=c.sha256{return Err("frozen native216 inventory differs from its admission pin".into());}
    let mut keys=BTreeMap::new();
    for r in &c.records{if keys.insert(r.record_sha256.as_str(),r).is_some_and(|other|other!=r){return Err("conflicting canonical record identity".into());}}
    if keys.len()!=pins.deadline_ns_by_record.len()||keys.keys().any(|k|!pins.deadline_ns_by_record.contains_key(*k)){return Err("deadline inventory does not exactly cover the canonical documents".into());}
    let mode=report.modes.proposed_entities;
    if mode.status!="complete"||mode.documents_total!=216||mode.documents_evaluated!=216||mode.documents_skipped!=0||mode.documents.len()!=216{return Err("missing required proposed-mode row; forced exits must be explicit records".into());}
    let mut index=Indexed{rows:Vec::with_capacity(216),references:Vec::with_capacity(216),audit:Vec::with_capacity(216),account:BTreeMap::new(),model:report.model_sha256};
    let mut sum=Counts::default();
    for (r,id) in mode.documents.into_iter().zip(&c.records){
        let d=r.diffusion;
        if r.id!=id.id||r.source!=id.source||r.language!=id.language||r.record_sha256!=id.record_sha256||d.id!=id.id||d.source!=id.source||d.record_sha256!=id.record_sha256||!SOURCES.contains(&r.source.as_str()){return Err("misaligned canonical document row or source".into());}
        if d.trusted_count!=pins.trusted_count_by_record.get(&r.record_sha256).copied()||d.exhaustive!=d.trusted_count.is_some(){return Err(format!("{}: frozen trusted intersection/count mismatch",r.id));}
        if d.elapsed_ms<0.||d.steps.is_empty()!=d.missed_without_readout.is_some()||d.steps.is_empty()&&d.termination==ExtractionExit::NaturalStop{return Err("missing/inconsistent legal readout or termination".into());}
        let ceiling=pins.deadline_ns_by_record[&r.record_sha256] as f64/1e6;
        if d.steps.windows(2).any(|w|w[0].step>=w[1].step||w[0].completed_ms>w[1].completed_ms)||d.steps.iter().any(|s|s.step==0||s.step>CAP||s.completed_ms<0.||s.completed_ms>d.elapsed_ms||s.completed_ms>ceiling){return Err("invalid first/terminal readout order, call or completion time outside deadline".into());}
        let refs=r.counts.tp+r.counts.fn_;
        if d.trusted_count.is_some_and(|n|n!=refs)||d.missed_without_readout.is_some_and(|m|m!=refs)||d.steps.last().map_or([0,0,refs],|s|s.counts)!=[r.counts.tp,r.counts.fp,r.counts.fn_]{return Err("strict counts disagree with terminal readout/reference inventory".into());}
        sum.add(&r.counts);index.references.push(refs);
        index.audit.push(AuditRow{record_sha256:r.record_sha256,actual_ms:d.elapsed_ms,termination:d.termination,missed_without_readout:d.missed_without_readout,
            trusted_count:d.trusted_count,first:d.steps.first().map(Readout::from),terminal:d.steps.last().map(Readout::from)});
        let acc=index.account.entry(r.source).or_default();acc.document_rows+=1;acc.trusted_rows+=u64::from(d.exhaustive);acc.no_readout+=u64::from(d.steps.is_empty());*acc.exits.entry(d.termination).or_default()+=1;
        let mut scores=Scores::default();scores.role(0,d.steps.first(),refs,d.trusted_count)?;scores.role(1,d.steps.last(),refs,d.trusted_count)?;
        acc.first_moved_targets+=d.steps.first().map_or(0,|s|s.rematched_moved_targets);acc.terminal_moved_targets+=d.steps.last().map_or(0,|s|s.rematched_moved_targets);
        scores.0[TIME]=Ratio::new(d.elapsed_ms,1);scores.0[FAILED]=Ratio::new(u64::from(d.steps.is_empty()) as f64,1);
        if learned {
            if r.refinement.steps.iter().enumerate().any(|(i,s)|s.step!=i+1||s.step>CAP||s.pressure.as_ref().is_none_or(|v|v.len()!=s.trajectories))
                ||d.steps.iter().any(|s|r.refinement.steps.get(s.step-1).is_none_or(|c|c.trajectories==0)) {
                return Err("a treatment trajectory lacks its pre-opening trace".into());
            }
            let ids=r.refinement.steps.iter().flat_map(|s|s.pressure.iter().flatten().map(move |p|(s.step,p.trajectory)));
            let key=|p:&PressureScore|(p.call,p.trajectory);
            if ids.ne(d.pressure.iter().map(key))||d.pressure.windows(2).any(|w|key(&w[0])>=key(&w[1]))||!d.steps.is_empty()&&d.pressure.is_empty(){return Err("incomplete or duplicated pre-opening pressure evidence".into());}
            let mut sums=[0.;2];let mut n=0;
            for p in d.pressure {
                acc.pressure_states+=1;acc.changed_executed_batch+=u64::from(p.changed_batch);acc.executed_multi_slot_birth+=u64::from(p.multi_slot_birth);
                match (d.trusted_count,p.missing,p.prior_rps,p.trained_rps){
                    (Some(g),Some(m),Some(a),Some(b)) if m as u64<=g&&(0.0..=1.).contains(&a)&&(0.0..=1.).contains(&b)=>{
                        sums[0]+=a;sums[1]+=b;n+=1;acc.missing_zero+=u64::from(m==0);acc.missing_positive+=u64::from(m>0);
                        acc.natural_stop_while_missing+=u64::from(m>0&&p.natural_stop);acc.changed_to_natural_stop_on_zero_missing+=u64::from(m==0&&p.changed_natural_stop);
                    }
                    (Some(_),Some(_),None,None) if p.missing_beyond_capacity.is_some()=>
                        return Err("a pre-opening count target beyond the remaining slots fails H070 admission".into()),
                    (None,None,None,None)=>{},_=>return Err("missing/out-of-range trusted pressure target or RPS on unknown record".into()),
                }
            }
            if n>0{scores.0[PRIOR]=Ratio::new(sums[0]/n as f64,1);scores.0[TRAINED]=Ratio::new(sums[1]/n as f64,1);}
        }else if !d.pressure.is_empty(){return Err("control cannot contribute treatment pressure scores".into());}
        index.rows.push(scores);
    }
    if sum!=mode.overall.counts||index.account.len()!=SOURCES.len(){return Err("overall counts or required five-source inventory mismatch".into());}
    Ok(index)
}

// One cluster holds all row exposures, both arms and all three checkpoints. Pool counts
// first within checkpoint; only the three resulting metric estimates have equal weight.
type Cluster=[[Scores;2];3];
fn add_cluster(total:&mut Cluster,g:&Cluster){for (a,b) in total.iter_mut().flatten().zip(g.iter().flatten()){a.add(b);}}
fn mean(points:impl Iterator<Item=Option<f64>>)->Option<f64>{points.sum::<Option<f64>>().map(|x|x/3.)}
fn arm_value(total:&Cluster,arm:usize,metric:usize)->Option<f64>{mean(total.iter().map(|c|c[arm].value(metric)))}
const K:usize=TIME+2; // package metrics through failures, exclusive of prior/trained RPS
const OUTPUTS:usize=3*K+4+3;
fn values(total:&Cluster)->[Option<f64>;OUTPUTS]{
    let mut result=[None;OUTPUTS];
    for i in 0..K{let a=arm_value(total,0,i);let b=arm_value(total,1,i);result[3*i]=a;result[3*i+1]=b;result[3*i+2]=b.zip(a).map(|(b,a)|b-a);}
    for arm in 0..2{for metric in 0..2{result[3*K+2*arm+metric]=arm_value(total,arm,8+metric).zip(arm_value(total,arm,metric)).map(|(t,f)|t-f);}}
    let prior=arm_value(total,1,PRIOR);let trained=arm_value(total,1,TRAINED);
    result[OUTPUTS-3]=prior;result[OUTPUTS-2]=trained;result[OUTPUTS-1]=trained.zip(prior).map(|(t,p)|t-p);result
}
fn name(i:usize)->String{if i<TIME{format!("{}_{}",if i<8{"first"}else{"terminal"},ROLE[i%8])}else if i==TIME{"actual_end_to_end_extraction_ms_per_document".into()}else{"skipped_failed_or_unscorable_documents".into()}}
fn summarize(groups:&[Cluster],samples:usize,seed:u64,changed:u64,changed_stop:u64)->Value{
    let mut all=Cluster::default();for g in groups{add_cluster(&mut all,g);}
    let point=values(&all);let mut draws:[Vec<f64>;OUTPUTS]=std::array::from_fn(|_|Vec::with_capacity(samples));
    let mut rng=StdRng::seed_from_u64(seed);
    for _ in 0..samples{
        let total=draw_clusters(groups,&mut rng,add_cluster);
        for (v,x) in draws.iter_mut().zip(values(&total)){v.extend(x);}
    }
    let intervals:[Option<[f64;2]>;OUTPUTS]=std::array::from_fn(|i|{let v=&mut draws[i];v.sort_by(f64::total_cmp);(!v.is_empty()&&point[i].is_some()).then(||[percentile(v,0.025),percentile(v,0.975)])});
    let estimate=|i:usize|json!({"estimate":point[i],"ci95":intervals[i],"available_resamples":draws[i].len()});
    let mut package=serde_json::Map::new();
    for i in 0..K{package.insert(name(i),json!({"control":estimate(3*i),"treatment":estimate(3*i+1),"treatment_minus_control":estimate(3*i+2)}));}
    let pass_signature=[8,9,10].iter().all(|i|intervals[3*i+2].is_some_and(|[l,u]|f1_decision(l,u).0=="go"));
    let adverse=[TIME,FAILED].iter().any(|i|intervals[3*i+2].is_some_and(|[l,_]|l>0.));
    let improved=intervals[OUTPUTS-1].is_some_and(|[_,u]|u<0.);
    let by_checkpoint=all.iter().enumerate().map(|(c,arms)|{
        let arm=|a:&Scores|(0..K).map(|i|(name(i),json!({"numerator":a.0[i].sum,"denominator":a.0[i].den,"estimate":a.value(i),"negative_infinite_sum":a.0[i].sum==f64::NEG_INFINITY}))).collect::<BTreeMap<_,_>>();
        json!({"offset":OFFSETS[c],"control":arm(&arms[0]),"treatment":arm(&arms[1]),"treatment_pressure_document_means":{"q0":arms[1].0[PRIOR],"q_theta":arms[1].0[TRAINED]}})
    }).collect::<Vec<_>>();
    json!({"canonical_document_clusters":groups.len(),"checkpoints":by_checkpoint,"package_quality":package,
        "within_arm_terminal_minus_first":{"control":{"recall":estimate(3*K),"f1":estimate(3*K+1)},"treatment":{"recall":estimate(3*K+2),"f1":estimate(3*K+3)}},
        "package_decision":{"signature_passed":pass_signature,"adverse_time_or_failure_guardrail":adverse,"supported":pass_signature&&!adverse},
        "within_treatment_state_pressure":{"q0":estimate(OUTPUTS-3),"q_theta":estimate(OUTPUTS-2),"q_theta_minus_q0":estimate(OUTPUTS-1),
            "paired_rps_improves":improved,"changed_executed_batch_states":changed,"changed_to_natural_stop_on_zero_missing":changed_stop,
            "learned_batch_control_supported":improved&&changed>0,"learned_stopping_supported":improved&&changed_stop>0}})
}

pub fn compare(path:&Path)->Result<Value,String>{
    let pins:Inputs=read_json(path)?;pins.validate()?;let root=path.parent().unwrap_or(Path::new("."));
    let mut identities=Vec::<Identity>::new();let mut refs=None;let mut groups=BTreeMap::<String,(String,Cluster)>::new();let mut accounting=Vec::new();
    let mut changes=BTreeMap::<String,(u64,u64)>::new();
    for (c,files) in pins.checkpoints.iter().enumerate(){
        for (arm,file) in [&files.control,&files.treatment].into_iter().enumerate(){
            let report:Evidence=read_json(&root.join(file))?;
            if identities.is_empty(){identities=report.cohort.records.clone();}else if identities!=report.cohort.records{return Err("canonical documents differ across arms/checkpoints".into());}
            let index=index(report,&pins,files.offset,arm==1).map_err(|e|format!("{}: {e}",file.display()))?;
            if let Some(r)=&refs{if r!=&index.references{return Err("reference denominators differ across arms/checkpoints".into());}}else{refs=Some(index.references);}
            for (id,row) in identities.iter().zip(&index.rows){let group=groups.entry(id.record_sha256.clone()).or_insert_with(||(id.source.clone(),Cluster::default()));if group.0!=id.source{return Err("canonical hash has conflicting source identity".into());}group.1[c][arm].add(row);}
            if arm==1{for (source,a) in &index.account{let pair=changes.entry(source.clone()).or_default();pair.0+=a.changed_executed_batch;pair.1+=a.changed_to_natural_stop_on_zero_missing;}}
            let mut pooled=Accounting::default();for a in index.account.values(){pooled.add(a);}
            accounting.push(json!({"offset":files.offset,"arm":if arm==0{"control"}else{"treatment"},"model_sha256":index.model,"pooled":pooled,"by_source":index.account,"documents":index.audit}));
        }
    }
    let summarize_slice=|source:Option<&str>|{let clusters=groups.values().filter(|(s,_)|source.is_none_or(|v|v==s)).map(|(_,g)|*g).collect::<Vec<_>>();
        let (changed,stopped)=changes.iter().filter(|(s,_)|source.is_none_or(|v|v==s.as_str())).map(|(_,v)|*v).fold((0,0),|(a,b),(c,d)|(a+c,b+d));summarize(&clusters,SAMPLES,SEED,changed,stopped)};
    Ok(json!({"kind":"h070_paired_checkpoint_comparison","inputs":pins,"cohort_records":identities,"bootstrap":{"seed":SEED,"samples":SAMPLES,"unit":"same canonical document draw across all checkpoints, arms and endpoints; micro counts within checkpoint; 1/3 per checkpoint"},
        "pooled":summarize_slice(None),"by_source":SOURCES.iter().map(|s|(*s,summarize_slice(Some(s)))).collect::<BTreeMap<_,_>>(),"accounting":accounting,
        "scope":"Package quality is not a pressure mechanism claim. RPS is paired on actual treatment prestates only; states average within each document. Unavailable trusted denominators are null. Conditional logP excludes unassigned facts; assigned zero-probability events retain their denominator. This bootstrap measures document, not training-run, uncertainty."}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pins_and_report()->(Inputs,Value){
        let records=(0..216).map(|i|json!({"source":SOURCES[i%5],"language":"en","id":i.to_string(),"record_sha256":digest(i.to_string().as_bytes())})).collect::<Vec<_>>();
        let cohort_hash=digest(&serde_json::to_vec(&records).unwrap());
        let deadline=records.iter().map(|r|(r["record_sha256"].as_str().unwrap().to_owned(),1_000_000_u64)).collect::<BTreeMap<_,_>>();
        let trust=BTreeMap::from([(records[0]["record_sha256"].as_str().unwrap().to_owned(),0_u64)]);
        let control=ArmPin{evaluator_sha256:"a".repeat(64),posterior_policy_sha256:"b".repeat(64),query_policy:json!({"minimum_slots":256,"long_document_slots":"next_power_of_two(max(256,ceil(tokens/2)))"})};
        let treatment=ArmPin{evaluator_sha256:"c".repeat(64),posterior_policy_sha256:"d".repeat(64),query_policy:json!({"canvas":"adaptive slot births from zero; local EMPTY","max_slots":77,"max_calls":320})};
        let pins=Inputs{cohort_sha256:cohort_hash,trusted_inventory_sha256:"e".repeat(64),trusted_count_by_record:trust,deadline_ns_by_record:deadline,
            control,treatment,checkpoints:OFFSETS.map(|offset|Files{offset,control:format!("a-{offset}").into(),treatment:format!("b-{offset}").into()})};
        let docs=records.iter().enumerate().map(|(i,r)|{
            let mut doc=r.clone();
            doc["counts"]=json!(Counts::default());
            doc["diffusion"]=json!({"id":r["id"],"source":r["source"],"record_sha256":r["record_sha256"],"termination":"deadline","elapsed_ms":2.0,
                "exhaustive":i==0,"trusted_count":(i==0).then_some(0),"missed_without_readout":0,"steps":[],"pressure":[]});
            doc["refinement"]=json!({"steps":[]});doc
        }).collect::<Vec<_>>();
        let report=json!({"version":3,"model_sha256":"f".repeat(64),"manifest":{"optimizer_steps":8088},"evaluator_sha256":pins.treatment.evaluator_sha256,
            "posterior_policy_sha256":pins.treatment.posterior_policy_sha256,"query_policy":pins.treatment.query_policy,"trusted_inventory_sha256":pins.trusted_inventory_sha256,
            "deadline_ns_by_record":pins.deadline_ns_by_record,"max_calls":320,
            "cohort":{"name":"native-216-v1","seed":COHORT_SEED,"split":"validation","checked_diagnostics":false,"test_splits_opened":false,"sha256":pins.cohort_sha256,"records":records},
            "modes":{"proposed_entities":{"status":"complete","documents_total":216,"documents_skipped":0,"documents_evaluated":216,"overall":{"counts":Counts::default()},"documents":docs}}});
        (pins,report)
    }
    #[test]
    fn rejects_wrong_policy_checkpoint_deadline_trust_and_missing_rows_cpu(){
        let (mut pins,report)=pins_and_report();pins.validate().unwrap();
        let read=|r:Value|->Result<Indexed,String>{index(serde_json::from_value(r).map_err(|e|e.to_string())?,&pins,24,true)};
        let measured=read(report.clone()).unwrap();assert_eq!(measured.rows[0].value(10),Some(0.));assert_eq!(measured.rows[0].value(11),None);assert_eq!(measured.rows[1].value(10),None);
        for (pointer,replacement) in [("/manifest/optimizer_steps",json!(8112)),("/posterior_policy_sha256",json!(pins.control.posterior_policy_sha256)),
            ("/query_policy",pins.control.query_policy.clone()),("/modes/proposed_entities/documents/0/diffusion/trusted_count",Value::Null),
            ("/modes/proposed_entities/documents/1/id",json!("0")),("/cohort/records/0/source",json!("redocred"))]{
            let mut r=report.clone();*r.pointer_mut(pointer).unwrap()=replacement;assert!(read(r).is_err(),"{pointer}");
        }
        let mut r=report.clone();r["deadline_ns_by_record"][pins.deadline_ns_by_record.first_key_value().unwrap().0]=json!(1);assert!(read(r).is_err());
        let mut r=report.clone();r["modes"]["proposed_entities"]["documents"].as_array_mut().unwrap().pop();assert!(read(r).is_err());
        let mut r=report;r["modes"]["proposed_entities"]["documents"][0]["diffusion"].as_object_mut().unwrap().remove("trusted_count");assert!(read(r).is_err());
        pins.checkpoints.swap(1,2);assert!(pins.validate().is_err());pins.checkpoints.swap(1,2);
        pins.treatment.query_policy["canvas"]=json!("other");assert!(pins.validate().is_err());
    }
    #[test]
    fn checkpoints_weight_equally_and_each_draw_preserves_arm_endpoint_pairing_cpu(){
        let mut groups=[Cluster::default();2];
        for (doc,cluster) in groups.iter_mut().enumerate(){for (c,arms) in cluster.iter_mut().enumerate(){
            // Same one reference everywhere. At +24 there are many false positives; pooling
            // across checkpoints would give that one checkpoint nearly the entire weight.
            let den=if c==0{100}else{2};
            for a in arms{for i in [1,9]{a.0[i]=Ratio::new(if doc==0{2.}else{0.},den);}}
        }}
        let report=summarize(&groups,100,7,3,1);
        let m=&report["package_quality"]["terminal_f1"];
        assert!((m["control"]["estimate"].as_f64().unwrap()-(0.01+0.5+0.5)/3.).abs()<1e-12);
        assert_eq!(m["treatment_minus_control"]["ci95"],json!([0.,0.]));
        assert_eq!(report["within_arm_terminal_minus_first"]["treatment"]["f1"]["ci95"],json!([0.,0.]));
        assert_eq!(report["within_treatment_state_pressure"]["learned_batch_control_supported"],false);
        assert!(report["within_treatment_state_pressure"]["q_theta_minus_q0"]["estimate"].is_null());
    }
    #[test]
    fn real_empty_vs_no_output_denominators_and_missing_pressure_evidence_cpu(){
        let (pins,mut report)=pins_and_report();
        let doc=&mut report["modes"]["proposed_entities"]["documents"][0];
        let s=json!({"step":1,"counts":[0,0,0],"completed_ms":0.5,"reference_targets":0,"distinct_predicted_entity_facts":0,
            "labelled_facts":0,"labelled_log_p_sum":0,"rematched_assigned":0,"rematched_log_p_sum":0,"rematched_moved_targets":0,"gold_likelihood_unavailable_documents":0});
        doc["diffusion"]["steps"]=json!([s]);doc["diffusion"]["termination"]=json!("natural_stop");doc["diffusion"]["missed_without_readout"]=Value::Null;
        doc["refinement"]["steps"]=json!([{"step":1,"trajectories":1,"pressure":[{"trajectory":0}]}]);
        let read=|v:Value|index(serde_json::from_value(v).unwrap(),&pins,24,true);
        assert!(read(report.clone()).is_err());
        report["modes"]["proposed_entities"]["documents"][0]["diffusion"]["pressure"]=json!([{"call":1,"trajectory":0,"missing":0,"prior_rps":0.4,"trained_rps":0.2,
            "changed_batch":true,"multi_slot_birth":false,"natural_stop":true,"changed_natural_stop":true}]);
        let measured=read(report).unwrap();let first=measured.rows[0];
        assert_eq!(first.value(10),Some(1.));assert_eq!(first.value(11),Some(0.));assert_eq!(first.value(FAILED),Some(0.));
        assert_eq!(first.value(TRAINED),Some(0.2));assert_eq!(first.value(PRIOR),Some(0.4));
    }
}
