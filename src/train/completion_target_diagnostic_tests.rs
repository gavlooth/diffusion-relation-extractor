//! H042 read-only CUDA comparison. No optimizer, parameter update or production checkpoint write.
use super::*;
use dre_relations::triplet_head::{TripletStep,TripletSourceCache};
use dre_relations::pointer::PointerEndpoint;
use crate::train::checkpoint_bundle::{checksum,verified_bundle_manifest,verified_training_resume,load_bundle};
use crate::train::production_data::prepare_example;
use serde_json::{Value,json};
use std::path::{Path,PathBuf};
use std::time::Instant;
use sha2::{Digest,Sha256};

const POOLS:usize=4;
const CANDIDATES:usize=4;
const FRESH:usize=2;
const SEED:u64=20261117;
fn digest<T:Serialize>(value:&T)->String {format!("{:x}",Sha256::digest(serde_json::to_vec(value).unwrap()))}
fn read_json<T:serde::de::DeserializeOwned>(path:&Path)->Result<T,String>{serde_json::from_reader(std::fs::File::open(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())}
fn save(path:&Path,value:&Value)->Result<(),String>{use std::io::Write;let mut file=std::fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(|e|e.to_string())?;
    file.write_all(serde_json::to_string_pretty(value).map_err(|e|e.to_string())?.as_bytes()).and_then(|_|file.sync_all()).map_err(|e|e.to_string())}
fn env_path(name:&str)->Result<PathBuf,String>{std::env::var(format!("DRE_H042_{name}")).map(PathBuf::from).map_err(|e|e.to_string())}
const COHORT_SHA:&str="297a2f6ea1b6e63de9bf96932b135a249ce87cf51c1c32ffac9e4592eb131947";
fn journal(value:&Value)->Result<(),String>{use std::io::Write;let mut file=std::fs::OpenOptions::new().append(true).open(env_path("OUTPUT")?.with_extension("progress.jsonl")).map_err(|e|e.to_string())?;
    serde_json::to_writer(&mut file,value).map_err(|e|e.to_string())?;file.write_all(b"\n").and_then(|_|file.sync_data()).map_err(|e|e.to_string())}
fn lse(values:impl Iterator<Item=f64>+Clone)->f64 {host_log_union(values)}
fn stream(pool:usize,candidate:usize,phase:usize,replicate:usize,attempt:usize)->u64 {
    let mut hash=Sha256::new();for x in [SEED,pool as u64,candidate as u64,phase as u64,replicate as u64,attempt as u64]{hash.update(x.to_le_bytes());}
    u64::from_le_bytes(hash.finalize()[..8].try_into().unwrap())
}
fn time(seed:u64,key:u64)->usize {let range=1usize<<24;let limit=range-range%TRAINING_TIMES;let mut attempt=0;
    loop {let x=(dre_relations::triplet::indexed_uniform(seed,key,0,0,attempt,201)*range as f32) as usize;
        if x<limit{return 1+x%TRAINING_TIMES;}attempt+=1;}}
fn log_complement(x:f64)->Result<f64,String>{
    if x.is_nan()||x>dre_relations::joint_circuit::EVENT_NLL_ROUNDOFF_TOLERANCE{return Err("forbidden root probability exceeds one".into());}
    if x>=0.0{return Ok(f64::NEG_INFINITY);}if x==f64::NEG_INFINITY{return Ok(0.0);}
    Ok(if x> -std::f64::consts::LN_2 {(-x.exp_m1()).ln()}else{(-x.exp()).ln_1p()})
}

struct Prepared {
    plan:SlotPlan,documents:Vec<Document>,context:SourcePointerContext,reference:FieldReference,
    cache:TripletSourceCache,relations:Tensor<2>,domains:dre_relations::joint_circuit::RelationDomains,
    first:TripletStep,observed:RawEvents,gold:RawEvents,keys:Vec<Vec<u64>>,ids:Vec<usize>,
    forbidden:Vec<BTreeSet<[usize;5]>>,log_pb:Vec<f64>,log_z:Vec<f64>,evidence:Vec<Value>,
    matching:Vec<Vec<usize>>,
}

fn prepare(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],physical:&PlannedMicrobatch,
    batch:usize,pad:u32,inventory:&crate::model::PreparedRelationInventory,device:&Device)->Result<Prepared,String>{
    let (ids,layout,_)=physical_input_data(examples,physical,pad,true,device);
    let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[physical.placement.len(),physical.tokens]),device);
    let encoded=model.encode(&input,&layout);let relations=model.encode_prepared_relations(inventory);
    let counts=physical.placement.iter().map(|row|row.iter().map(|&index|triplet_slot_count(&examples[index])).collect()).collect::<Vec<Vec<_>>>();
    let plan=SlotPlan::queries(&layout.host,&counts).map_err(|e|e.to_string())?.with_slot_padding(physical.slots_per_row);
    let mut documents=Vec::new();
    for (row,indices) in physical.placement.iter().enumerate(){let(mut first_token,mut first_query)=(0,0);
        for (document,&example) in indices.iter().enumerate(){let count=counts[row][document];documents.push(Document{example,row,document,first_token,queries:first_query..first_query+count});
            first_token+=examples[example].tokenized.len();first_query+=count;}}
    let offsets=documents.iter().map(|d|examples[d.example].tokenized.tokens().iter().map(|t|(t.raw.start(),t.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let sources=documents.iter().zip(&offsets).map(|(d,offsets)|SourcePointerDocument{row:d.row,document:d.document,first_token:d.first_token,text:&examples[d.example].record.text,token_offsets:offsets}).collect::<Vec<_>>();
    let byte_classes=dre_relations::source_byte_bucket(offsets.iter().flatten().map(|&(a,b)|b-a+1).max().unwrap_or(1));
    let context=SourcePointerContext::new_padded(&plan,encoded.h_final.clone(),&sources,model.denoiser.pointer_head.none.val(),byte_classes)?;
    let reference=FieldReference::new(&plan,&context)?;
    let schemas=documents.iter().map(|d|(d.row,d.document,examples[d.example].output_schema.as_str())).collect::<Vec<_>>();
    let domains=crate::schema_domain::relation_domains(config,&plan,&schemas,device)?;
    let source_prior=model.prepare_source_prior(encoded.h_final.clone(),&layout);
    let mut cache=model.denoiser.prepare(encoded.h_early,encoded.h_final,&layout);
    cache.token_priors=Some(model.source_token_priors(&source_prior,&layout));
    cache.span_prior=Some((model.mention_head.clone(),dre_relations::span_prior::SpanPriorCache::from_source(source_prior.cache.source,&layout)));
    let hidden=FieldState::hidden(&plan,&domains,&reference,relations.dims()[0],config.no_relation_label())?;
    let first=model.denoiser.step(&plan,&plan.tensors(device),&cache,&context,&relations,&domains,&hidden,&reference,None)?;
    let mut keys=(0..plan.batch()).map(|row|vec![0;plan.documents_in_row(row)]).collect::<Vec<_>>();
    for d in &documents{keys[d.row][d.document]=source_key(&examples[d.example],8000+batch,d.example,SEED);}
    let ids=(0..plan.batch()*plan.slots_per_row()).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).map_or(0,|s|s.logical_id)).collect::<Vec<_>>();
    let mut pool=dre_relations::triplet_head::GpuCandidatePool::new(&plan,config.no_relation_label(),device);
    model.denoiser.propose_with_draws(&first,&context,&mut pool,&keys,&ids,SEED,0,false,40)?;
    let gold=documents.iter().map(|d|gold_triplets(&examples[d.example],config,&context,d)).collect::<Result<Vec<_>,_>>()?;
    let matching_inventory=matching_inventory(&context,&documents,&gold,plan.slots_per_row());
    let assignments=if gold.iter().all(Vec::is_empty){gold.iter().map(|_|Vec::new()).collect()}else{
        let roots=first.candidate_root_log_ratios(&pool,&matching_inventory.records);matching(&first,&documents,&gold,examples,&matching_inventory,&roots)?};
    let events=assigned_events(&documents,&gold,&assignments,examples,plan.slots_per_row(),config.no_relation_label());
    let observed=events.with_empty.as_ref().unwrap_or(&events.positive).clone();
    let truth=source_truth(&documents,examples,config,plan.slots_per_row(),device)?;
    let mut forbidden=Vec::new();let mut negative=RawEvents::default();let mut evidence=Vec::new();
    for (i,(d,truth)) in documents.iter().zip(&truth).enumerate(){let example=&examples[d.example];
        let values=truth.negative_values.iter().copied().collect::<BTreeSet<_>>();let mut facts=Vec::new();let mut alternatives=Vec::new();
        for tuple in &values{
            let provenance=if example.checked_negatives.as_ref().is_some_and(|xs|xs.contains(tuple)){"explicit_checked_negative"}else if matches!(example.record.source.as_str(),"klue"|"webred"){"source_rated_false"}else{return Err("forbidden fact lacks genuine checked/rated provenance".into());};
            facts.push(json!({"tuple":tuple,"provenance":provenance,"source":example.record.source,"native_predicate":crate::schema_domain::native_label(config,&example.output_schema,tuple[4])?}));
            let subjects=context.span_endpoints(d.row,d.document,tuple[0],tuple[1]);let objects=context.span_endpoints(d.row,d.document,tuple[2],tuple[3]);
            if subjects.is_empty()||objects.is_empty(){return Err("checked negative lacks source aliases".into());}
            for subject in &subjects{for object in &objects{let endpoints=[subject[0],subject[1],object[0],object[1]];
                alternatives.push(RawAlternative{tokens:[tuple[4],endpoints[0].token,endpoints[1].token,endpoints[2].token,endpoints[3].token],bytes:endpoints.map(|x|x.byte_offset)});}}
            for target in &gold[i]{if target.label==tuple[4]&&target.alternatives.iter().any(|a|{
                (0..4).all(|f|context.raw_offset(d.row,PointerEndpoint{token:a.tokens[f+1],byte_offset:a.bytes[f]})==Some(tuple[f]))}){
                return Err("checked negative contradicts fixed gold event".into());}}
        }
        if !alternatives.is_empty(){for query in d.queries.clone(){let owner=d.row*plan.slots_per_row()+query;
            // Fixed positive/EMPTY events are disjoint from the forbidden union, checked above.
            if !observed.owners.contains(&(owner as i64)){negative.push(owner,&alternatives,false);}}}
        evidence.push(json!({"forbidden_facts":facts,"forbidden_canonical_count":values.len(),"negative_alias_events":alternatives.len()}));forbidden.push(values);
    }
    let roots=first.prepared().root_log_posterior();let [_,capacity,branches]=roots.dims();let roots=host(roots);
    let observed_ratios=host(first.raw_event_root_log_ratios(&observed.tensors(device),&observed.bytes));
    let negative_ratios=host(first.raw_event_root_log_ratios(&negative.tensors(device),&negative.bytes));
    let observed_owners=observed.groups.iter().zip(&observed.owners).map(|(&g,&q)|(g as usize,q as usize)).collect::<BTreeMap<_,_>>();
    let negative_owners=negative.groups.iter().zip(&negative.owners).map(|(&g,&q)|(g as usize,q as usize)).collect::<BTreeMap<_,_>>();
    let pb=host(document_raw_nll(&first,&observed));let mut log_pb=Vec::new();let mut log_z=Vec::new();
    for (i,d) in documents.iter().enumerate(){let position=d.row*capacity+d.document;let mut scores=roots[position*branches..(position+1)*branches].iter().map(|&x|f64::from(x)).collect::<Vec<_>>();
        let belongs=|owner:usize|owner/plan.slots_per_row()==d.row&&d.queries.contains(&(owner%plan.slots_per_row()));
        for (&g,&owner) in &observed_owners{if belongs(owner){for z in 0..branches{scores[z]+=f64::from(observed_ratios[g*branches+z]);}}}
        for (&g,&owner) in &negative_owners{if belongs(owner){for z in 0..branches{scores[z]+=log_complement(f64::from(negative_ratios[g*branches+z]))?;}}}
        let z=lse(scores.iter().copied());let b= -f64::from(pb[position]);if !z.is_finite()||!b.is_finite()||z>b+dre_relations::joint_circuit::EVENT_NLL_ROUNDOFF_TOLERANCE{return Err("invalid checked-negative document normalizer".into());}
        evidence[i]["log_p_b"]=json!(b);evidence[i]["log_z_bn"]=json!(z);evidence[i]["predicted_acceptance"]=json!((z-b).exp());evidence[i]["expected_proposals_for_four"]=json!(4.0*(b-z).exp());
        log_pb.push(b);log_z.push(z);
    }
    Ok(Prepared{plan,documents,context,reference,cache,relations,domains,first,observed,gold:events.positive,keys,ids,forbidden,log_pb,log_z,evidence,matching:assignments})
}

fn complete_events(p:&Prepared,assignments:&[Option<FieldAssignment>],only_observed:bool,no_relation:usize)->Result<RawEvents,String>{
    let mut events=RawEvents::default();
    for (owner,assignment) in assignments.iter().enumerate(){let Some(a)=assignment else{continue};
        if only_observed&&!p.observed.owners.contains(&(owner as i64)){continue;}
        if a.relation==no_relation{events.push(owner,&[RawAlternative{tokens:[no_relation,0,0,0,0],bytes:[0;4]}],true);continue;}
        let indices=a.endpoints.iter().map(|&endpoint|p.reference.canonical_index(owner,endpoint).ok_or("missing canonical completion endpoint")).collect::<Result<Vec<_>,_>>()?;
        let aliases:[&[PointerEndpoint];4]=std::array::from_fn(|f|p.reference.aliases(owner,indices[f]));let mut alternatives=Vec::new();
        for &ss in aliases[0]{for &se in aliases[1]{for &os in aliases[2]{for &oe in aliases[3]{let e=[ss,se,os,oe];
            alternatives.push(RawAlternative{tokens:[a.relation,ss.token,se.token,os.token,oe.token],bytes:e.map(|x|x.byte_offset)});}}}}
        events.push(owner,&alternatives,false);
    }Ok(events)
}
struct Candidate {assignments:Vec<Option<FieldAssignment>>,events:RawEvents,log_q:Vec<f64>,latent:Vec<f64>,identity:Vec<Vec<usize>>,unknown_sha256:Vec<String>,positive:Vec<usize>}
#[derive(Serialize)]
struct DrawCost {pending_document_proposals:Vec<usize>,physical_microbatch_draws:usize,seconds:f64}
fn candidate(p:&Prepared,pool:usize,rank:usize,condition:bool,no_relation:usize)->Result<(Candidate,DrawCost),String>{
    let started=Instant::now();let mut assignments=vec![None;p.plan.batch()*p.plan.slots_per_row()];let mut pending=vec![true;p.documents.len()];let mut attempts=vec![0;p.documents.len()];let mut attempt=0;
    while pending.iter().any(|&x|x){let draw=p.first.complete_conditioned(&p.observed.tensors(&p.context.values.device()),&p.observed.bytes,&p.reference,&p.keys,&p.ids,
            stream(pool,rank,if condition{1}else{0},0,attempt),203)?;attempt+=1;
        for (i,d) in p.documents.iter().enumerate(){if !pending[i]{continue;}attempts[i]+=1;let mut allowed=true;
            if condition{for query in d.queries.clone(){let owner=d.row*p.plan.slots_per_row()+query;let a=draw.assignments[owner].as_ref().ok_or("missing sampled assignment")?;
                if a.relation!=no_relation {let raw=a.endpoints.map(|e|p.context.raw_offset(d.row,e));if raw.iter().all(Option::is_some){let tuple=[raw[0].unwrap(),raw[1].unwrap(),raw[2].unwrap(),raw[3].unwrap(),a.relation];if p.forbidden[i].contains(&tuple){allowed=false;break;}}}}}
            if allowed{for query in d.queries.clone(){let owner=d.row*p.plan.slots_per_row()+query;assignments[owner]=draw.assignments[owner].clone();}pending[i]=false;}
        }
        journal(&json!({"kind":"proposal","physical_sha256":digest(&p.keys),"pool":pool,"candidate":rank,"conditioned":condition,
            "physical_microbatch_draws":attempt,"pending_document_proposals":&attempts,"pending_documents":&pending}))?;
    }
    let events=complete_events(p,&assignments,false,no_relation)?;let gold=complete_events(p,&assignments,true,no_relation)?;
    let complete=host(document_raw_nll(&p.first,&events));let gold=host(document_raw_nll(&p.first,&gold));let capacity=p.first.circuit.documents();
    let mut log_q=Vec::new();let mut latent=Vec::new();let mut identity=Vec::new();let mut unknown_sha256=Vec::new();let mut positive=Vec::new();
    for (i,d) in p.documents.iter().enumerate(){let pos=d.row*capacity+d.document;let mut key=Vec::new();let mut unknown_key=Vec::new();let mut count=0;
        for query in d.queries.clone(){let owner=d.row*p.plan.slots_per_row()+query;let a=assignments[owner].as_ref().unwrap();let start=key.len();key.push(a.relation);
            if a.relation!=no_relation{for &endpoint in &a.endpoints{key.push(p.reference.canonical_index(owner,endpoint).ok_or("missing canonical key")?);}}
            if !p.observed.owners.contains(&(owner as i64)){unknown_key.extend_from_slice(&key[start..]);if a.relation!=no_relation{count+=1;}}}
        let q= -f64::from(complete[pos])-p.log_pb[i];let h=f64::from(complete[pos]-gold[pos]);
        if !q.is_finite()||!h.is_finite(){return Err("nonfinite canonical completion likelihood".into());}
        log_q.push(q);latent.push(h);identity.push(key);unknown_sha256.push(digest(&unknown_key));positive.push(count);
    }
    Ok((Candidate{assignments,events,log_q,latent,identity,unknown_sha256,positive},DrawCost{pending_document_proposals:attempts,physical_microbatch_draws:attempt,seconds:started.elapsed().as_secs_f64()}))
}
struct Score {complete:Vec<f64>,gold:Vec<f64>,streams:Vec<Value>,seconds:f64}
fn score(model:&RelationExtractor,config:&RelationExtractorConfig,p:&Prepared,c:&Candidate,pool:usize,rank:usize,phase:usize,replicate:usize)->Result<Score,String>{
    let start=Instant::now();let seed=stream(pool,rank,phase,replicate,0);let mut times=vec![TRAINING_TIMES;p.ids.len()];let mut streams=Vec::new();
    for d in &p.documents{let key=p.keys[d.row][d.document];let j=time(seed,key);let mut slots=Vec::new();for query in d.queries.clone(){let owner=d.row*p.plan.slots_per_row()+query;times[owner]=j;slots.push(p.ids[owner]);}
        streams.push(json!({"seed":seed.to_string(),"document_key":key.to_string(),"pool":pool,"candidate":rank,"phase":phase,"replicate":replicate,"branch":"direct","time_purpose":201,"gaussian_purpose":202,"j":j,"logical_slots":slots}));}
    let state=FieldState::corrupt(&p.plan,&p.domains,&p.reference,p.relations.dims()[0],config.no_relation_label(),&c.assignments,&times,&p.keys,seed,202)?;
    let step=model.denoiser.step(&p.plan,&p.plan.tensors(&p.context.values.device()),&p.cache,&p.context,&p.relations,&p.domains,&state,&p.reference,None)?;
    let complete=host(document_raw_nll(&step,&c.events));let gold=host(document_raw_nll(&step,&p.gold));let capacity=step.circuit.documents();
    let select=|values:Vec<f32>|p.documents.iter().map(|d|f64::from(values[d.row*capacity+d.document])).collect::<Vec<_>>();
    let complete=select(complete);let gold=select(gold);if complete.iter().chain(&gold).any(|x|!x.is_finite()){return Err("nonfinite fresh canonical score".into());}
    Ok(Score{complete,gold,streams,seconds:start.elapsed().as_secs_f64()})
}

fn unknown_disagreement(row:&Value)->Result<f64,String>{
    let mut identities:[Option<&str>;POOLS]=[None;POOLS];
    for replicate in row["replicates"].as_array().ok_or("missing document replicates")?{
        let pool=replicate["pool"].as_u64().ok_or("missing replicate pool")? as usize;
        let key=replicate["unknown_assignment_sha256"].as_str().ok_or("missing unknown assignment identity")?;
        let identity=identities.get_mut(pool).ok_or("unknown assignment pool outside registration")?;
        if identity.is_some_and(|previous|previous!=key){return Err("unknown assignment changed between fresh scores".into());}
        *identity=Some(key);
    }
    let mut different=0;
    for a in 0..POOLS{let left=identities[a].ok_or("missing independent unknown assignment")?;
        for right in identities.iter().skip(a+1){if left!=right.ok_or("missing independent unknown assignment")?{different+=1;}}}
    let diversity=different as f64/(POOLS*(POOLS-1)/2) as f64;
    if row["unknown_slots"].as_u64()==Some(0)&&diversity!=0.0{return Err("gold alternatives entered unknown assignment identity".into());}
    Ok(diversity)
}

fn evaluate(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],p:&Prepared,batch:usize,micro:usize)->Result<(Vec<Value>,Vec<Value>,Vec<Value>),String>{
    let mut control=Vec::new();let mut treatment=Vec::new();let mut timings=Vec::new();
    for (i,d) in p.documents.iter().enumerate(){let record=&examples[d.example].record;let unknown=d.queries.clone().filter(|query|!p.observed.owners.contains(&((d.row*p.plan.slots_per_row()+query) as i64))).count();
        let row=json!({"source":record.source,"language":record.language,"id":record.id,"record_sha256":record.sha256(),"occurrence":format!("{batch}:{micro}:{}",d.example),
            "matching_sha256":digest(&p.matching[i]),"gold_event_sha256":digest(&(p.gold.owners.clone(),p.gold.values.clone(),p.gold.groups.clone(),p.gold.bytes.clone())),
            "unknown_slots":unknown,"negative_evidence":p.evidence[i],"replicates":[]});control.push(row.clone());treatment.push(row);}
    for pool in 0..POOLS{
        let (original,control_draw_cost)=candidate(p,pool,CANDIDATES,false,config.no_relation_label())?;
        let mut candidates=Vec::new();let mut selecting=Vec::new();let mut proposal_counts=vec![0;p.documents.len()];let mut draw_costs=Vec::new();
        for rank in 0..CANDIDATES{let(c,cost)=candidate(p,pool,rank,true,config.no_relation_label())?;for(i,&n)in cost.pending_document_proposals.iter().enumerate(){proposal_counts[i]+=n;}draw_costs.push(cost);
            selecting.push(score(model,config,p,&c,pool,rank,2,0)?);candidates.push(c);}
        let mut weights=vec![vec![0.0;CANDIDATES];p.documents.len()];let mut logs=weights.clone();let mut uniform=weights.clone();let mut uniform_log=weights.clone();let mut counts=Vec::new();
        for i in 0..p.documents.len(){let mut groups=BTreeMap::<Vec<usize>,Vec<usize>>::new();for(rank,c)in candidates.iter().enumerate(){groups.entry(c.identity[i].clone()).or_default().push(rank);}
            let means=groups.values().map(|members|members.iter().map(|&r|TRAINING_TIMES as f64*selecting[r].complete[i]).sum::<f64>()/members.len() as f64).collect::<Vec<_>>();let z=lse(means.iter().map(|x|-x));let width=groups.len();
            for(members,mean)in groups.values().zip(means){let log= -mean-z;for &rank in members{weights[i][rank]=log.exp()/members.len() as f64;logs[i][rank]=log;uniform[i][rank]=1.0/(width*members.len()) as f64;uniform_log[i][rank]= -(width as f64).ln();}}
            counts.push(width);}
        let selected=(0..p.documents.len()).map(|i|{let d=&p.documents[i];let u=dre_relations::triplet::indexed_uniform(stream(pool,0,5,0,0),p.keys[d.row][d.document],0,0,0,204) as f64;
            let mut mass=0.0;let mut last=None;for rank in 0..CANDIDATES{if weights[i][rank]>0.0{last=Some(rank);}mass+=weights[i][rank];if u<mass{return rank;}}last.expect("normalized finite support has positive mass")}).collect::<Vec<_>>();
        let mut control_fresh_seconds=Vec::new();let mut treatment_fresh_seconds=Vec::new();
        for fresh in 0..FRESH{let baseline=score(model,config,p,&original,pool,CANDIDATES,3,fresh)?;let mut scores=Vec::new();for c in &candidates{scores.push(score(model,config,p,c,pool,CANDIDATES,3,fresh)?);}
            if scores.iter().any(|score|score.streams!=baseline.streams){return Err("paired direct/time/Gaussian evaluation streams differ".into());}
            control_fresh_seconds.push(baseline.seconds);treatment_fresh_seconds.push(scores.iter().map(|s|s.seconds).sum::<f64>());
            for i in 0..p.documents.len(){let bound=(0..CANDIDATES).map(|r|weights[i][r]*(TRAINING_TIMES as f64*scores[r].complete[i]+logs[i][r])).sum::<f64>();
                let gold=(0..CANDIDATES).map(|r|weights[i][r]*scores[r].gold[i]).sum::<f64>();let latent=(0..CANDIDATES).map(|r|weights[i][r]*candidates[r].latent[i]).sum::<f64>();
                let uniform_bound=(0..CANDIDATES).map(|r|uniform[i][r]*(TRAINING_TIMES as f64*scores[r].complete[i]+uniform_log[i][r])).sum::<f64>();
                let unknown_positive=(0..CANDIDATES).map(|r|weights[i][r]*candidates[r].positive[i] as f64).sum::<f64>();
                let select=(0..CANDIDATES).map(|r|weights[i][r]*(TRAINING_TIMES as f64*selecting[r].complete[i]+logs[i][r])).sum::<f64>();
                let entropy= -(0..CANDIDATES).map(|r|weights[i][r]*logs[i][r]).sum::<f64>();
                let baseline_row=json!({"pool":pool,"fresh":fresh,"measurements":{"direct_bound":TRAINING_TIMES as f64*baseline.complete[i]+original.log_q[i],"gold_ce":baseline.gold[i],"latent_surprisal":original.latent[i]},
                    "unknown_positive_slots":original.positive[i],"unknown_assignment_sha256":original.unknown_sha256[i],"stream":baseline.streams[i]});
                let row=json!({"pool":pool,"fresh":fresh,"measurements":{"direct_bound":bound,"gold_ce":gold,"latent_surprisal":latent},"same_pool_uniform_bound":uniform_bound,"selecting_expression":select,
                    "unknown_positive_slots":unknown_positive,"entropy":entropy,"distinct_candidates":counts[i],"duplicate_occurrences":CANDIDATES-counts[i],"pending_document_proposals":proposal_counts[i],"accepted_count":CANDIDATES,
                    "effective_sample_size":1.0/(0..CANDIDATES).map(|r|weights[i][r]*logs[i][r].exp()).sum::<f64>(),
                    "sampled_direct_bound":TRAINING_TIMES as f64*scores[selected[i]].complete[i]+logs[i][selected[i]],"selected_occurrence":selected[i],
                    "canonical_candidate_sha256":candidates.iter().map(|c|digest(&c.identity[i])).collect::<Vec<_>>(),"unknown_assignment_sha256":candidates[selected[i]].unknown_sha256[i],
                    "weights":weights[i],"canonical_log_r":logs[i],"candidate_q_log_probability":candidates.iter().map(|c|c.log_q[i]+p.log_pb[i]-p.log_z[i]).collect::<Vec<_>>(),
                    "selecting_streams":selecting.iter().map(|s|s.streams[i].clone()).collect::<Vec<_>>(),"fresh_streams":scores.iter().map(|s|s.streams[i].clone()).collect::<Vec<_>>()});
                control[i]["replicates"].as_array_mut().unwrap().push(baseline_row);treatment[i]["replicates"].as_array_mut().unwrap().push(row);
            }
            journal(&json!({"kind":"completed_fresh","physical_sha256":digest(&p.keys),"pool":pool,"fresh":fresh,
                "control":control.iter().map(|row|row["replicates"].as_array().unwrap().last().unwrap()).collect::<Vec<_>>(),
                "treatment":treatment.iter().map(|row|row["replicates"].as_array().unwrap().last().unwrap()).collect::<Vec<_>>()}))?;
        }
        let costs=json!({"kind":"pool_cost","batch":batch,"microbatch":micro,"pool":pool,"physical_sha256":digest(&p.keys),"documents":p.documents.len(),
            "scope":"Each timing is one whole physical-microbatch operation, recorded once; head scores include corruption, circuit and canonical CE readbacks. Draw work includes already accepted documents on later retries.",
            "control_completion":control_draw_cost,"treatment_completions":draw_costs,
            "selecting_head_seconds":selecting.iter().map(|s|s.seconds).collect::<Vec<_>>(),"control_fresh_head_seconds":control_fresh_seconds,"treatment_fresh_head_seconds":treatment_fresh_seconds});
        journal(&costs)?;timings.push(costs);
    }
    for row in control.iter_mut().chain(treatment.iter_mut()){let diversity=unknown_disagreement(row)?;
        for replicate in row["replicates"].as_array_mut().unwrap(){replicate["measurements"]["latent_disagreement"]=json!(diversity);}}
    Ok((control,treatment,timings))
}

#[test]
#[ignore="H042 read-only Spark CUDA; explicit DRE_H042_INPUT/COHORT/OUTPUT and approved lease required"]
fn native_surrogate_completion_diagnostic()->Result<(),String>{
    if std::env::var("DRE_H042_RUN").as_deref()!=Ok("1"){return Err("explicit H042 GPU admission required".into());}
    let input=env_path("INPUT")?;let cohort=env_path("COHORT")?;let output=env_path("OUTPUT")?;
    let manifest=verified_bundle_manifest(&input).map_err(|e|e.to_string())?;let resume=verified_training_resume(&input,&manifest).map_err(|e|e.to_string())?;
    if checksum(&cohort).map_err(|e|e.to_string())?!=COHORT_SHA{return Err("cohort differs from registered hash".into());}
    let role=std::env::var("DRE_H042_ROLE").map_err(|e|e.to_string())?;
    if !matches!(role.as_str(),"current"|"pre")||(role=="pre"&&resume.next_step!=7992){return Err("checkpoint role differs from frozen pre-onset7992".into());}
    std::fs::OpenOptions::new().write(true).create_new(true).open(output.with_extension("progress.jsonl")).map_err(|e|e.to_string())?;
    journal(&json!({"kind":"start","input":input,"checkpoint_step":resume.next_step,"cohort_sha256":COHORT_SHA,"role":role}))?;
    let before=checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?;let cohort_value:Value=read_json(&cohort)?;
    let mut indices=cohort_value["batches"].as_array().ok_or("missing fixed batches")?.iter().enumerate().map(|(i,b)|Ok((i,b["records"].as_array().ok_or("missing fixed records")?.len()))).collect::<Result<Vec<_>,String>>()?;
    indices.sort_by_key(|&(i,n)|(n,i));let maximum=indices.last().ok_or("empty cohort")?.1;
    let chosen=[indices.iter().find(|&&(_,n)|n==maximum).unwrap().0,indices[0].0];if chosen[0]==chosen[1]{return Err("two distinct fixed batches required".into());}
    let mut stream_seeds=BTreeSet::new();
    for pool in 0..POOLS{for rank in 0..CANDIDATES{if !stream_seeds.insert(stream(pool,rank,2,0,0)){return Err("selecting stream collision".into());}}
        for fresh in 0..FRESH{if !stream_seeds.insert(stream(pool,CANDIDATES,3,fresh,0)){return Err("paired evaluation stream collides with selecting or another fresh draw".into());}}}
    let device=dre_core::gpu_device();let bundle=load_bundle(&input,&device).map_err(|e|e.to_string())?;let model=bundle.model;let config=bundle.config;
    let options:ProductionOptions=serde_json::from_value(resume.recorded_options.clone()).map_err(|e|e.to_string())?;
    let mut checked=options.checked_training_negatives.as_ref().map(|x|super::super::checked_training_negatives::CheckedTrainingNegatives::load(x,&config)).transpose()?;
    let pad=bundle.tokenizer.special_id("<pad>").ok_or("missing pad")?;let inventory=model.prepare_relation_inventory(&bundle.tokenizer,&config.ontology.relations,&device)?;
    let(mut control,mut treatment,mut costs)=(Vec::new(),Vec::new(),Vec::new());let start=Instant::now();
    for batch in chosen{let records:Vec<crate::data::Record>=serde_json::from_value(cohort_value["batches"][batch]["records"].clone()).map_err(|e|e.to_string())?;
        let mut examples=Vec::new();for record in records{if record.split!="train"{return Err("H042 diagnostic requires training records".into());}
            let labels=crate::schema_domain::schema_label_indices(&config,&record.source)?;
            let mut example=prepare_example(record,&bundle.tokenizer,&labels,config.train.max_document_tokens)?.ok_or("fixed record exceeds native capacity")?;
            if let Some(checked)=&mut checked{checked.attach(&mut example,&config)?;}examples.push(example);}
        let plans=triplet_plans(&examples,&options.packing_limits(&config))?;
        for(micro,physical)in plans.iter().enumerate(){let prepared_at=Instant::now();let p=prepare(&model,&config,&examples,physical,batch,pad,&inventory,&device)?;
            let preparation=json!({"kind":"normalizers","batch":batch,"microbatch":micro,"physical_sha256":digest(&p.keys),"preparation_seconds":prepared_at.elapsed().as_secs_f64(),
                "scope":"source encoding, matching and exact B,N normalizers, before any rejection draw","evidence":p.evidence,
                "documents":p.documents.iter().map(|d|json!({"id":examples[d.example].record.id,"record_sha256":examples[d.example].record.sha256()})).collect::<Vec<_>>()});
            journal(&preparation)?;costs.push(preparation);let(a,b,pool_costs)=evaluate(&model,&config,&examples,&p,batch,micro)?;
            journal(&json!({"kind":"completed_microbatch","batch":batch,"microbatch":micro,"control":&a,"treatment":&b}))?;
            control.extend(a);treatment.extend(b);costs.extend(pool_costs);
            println!("H042_SCORED checkpoint={} batch={} micro={} documents={}",resume.next_step,batch,micro,p.documents.len());}
    }
    if checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?!=before{return Err("diagnostic input weights changed".into());}
    let header=json!({"format":"dre-completion-diagnostic-1","model_sha256":before,"evaluator_sha256":checksum(&std::env::current_exe().map_err(|e|e.to_string())?).map_err(|e|e.to_string())?,
        "cohort":{"sha256":checksum(&cohort).map_err(|e|e.to_string())?,"document_count":control.len(),"documents_without_unknown_slots":control.iter().filter(|row|row["unknown_slots"].as_u64()==Some(0)).count()},"completion_replicates":{"pools":POOLS,"fresh_scores":FRESH},
        "checkpoint_step":resume.next_step,"chosen_batches":chosen,"candidate_count":CANDIDATES,"seed":SEED,"stream_seed_inventory":stream_seeds.iter().map(u64::to_string).collect::<Vec<_>>(),
        "evaluation_coupling":"paired_direct_time_gaussian_v1",
        "cuda_memory":crate::train::production_memory::cuda_memory_snapshot(),"host_memory":crate::train::production_memory::memory_snapshot(),
        "memory_scope":"Global allocator peaks cover the complete combined diagnostic process, not treatment-only incremental memory",
        "checked_negative_input":options.checked_training_negatives,
        "no_optimizer_constructed":true,"input_weights_unchanged":true});
    for(law,rows)in [("original_hidden_conditioned_v1",control),("restricted_support_m4_checked_negative_v1",treatment)]{let mut report=header.clone();report["completion_law"]=json!(law);report["completion"]=json!({"documents":rows});report["timing"]=json!({"combined_diagnostic_seconds":start.elapsed().as_secs_f64(),"physical_operations":&costs});save(&output.with_extension(format!("{law}.json")),&report)?;}
    Ok(())
}
