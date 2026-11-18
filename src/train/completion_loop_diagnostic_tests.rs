//! Read-only production completion/gradient attribution and drift localisation.
//! DRE_COMPLETION_DIAGNOSTIC_MODE=prepare|measure, _INPUT, _COHORT, _OUTPUT.
//! Prepare selects six largest and four smallest batches by document count from
//! the next 32 native training batches of the input cursor, before model execution.
//! DRE_DRIFT_LOCALISATION_MODE=swap|update|clipnorm (see native_drift_localisation_diagnostic)
//! never writes a bundle; in-memory updates are measured and dropped.
use super::*;
use std::cell::{Cell,RefCell};
use std::path::{Path,PathBuf};
use burn::module::{Module,ModuleVisitor,Param};
use burn::optim::{GradientsAccumulator,GradientsParams};
use serde_json::{Value,json};
use crate::train::checkpoint_bundle::{checksum,verified_bundle_manifest,verified_training_resume,load_bundle};
use crate::train::production_data::{Loader,LoaderState,prepare_example};

/// `stop` turns the rollout into a forward-only measurement that ends after the completion hook:
/// rows describe the model's own all-hidden circuit conditioned on `fixed` (another model's matched
/// event) or, without it, on its own matched event, which is returned in `own`.
#[derive(Default)]
struct Capture { component:usize,gold:Option<RawEvents>,rows:Vec<Value>,stop:bool,fixed:Option<RawEvents>,own:Option<RawEvents> }
thread_local! {static CAPTURE:RefCell<Option<Capture>>=const{RefCell::new(None)};}
const FORWARD_ONLY:&str="drift localisation: forward-only measurement complete";

fn completed_partition(completion:&dre_relations::triplet_head::CleanCompletion,observed:&RawEvents,labelled:bool)->RawEvents {
    let known=observed.owners.iter().copied().collect::<BTreeSet<_>>();
    let events=&completion.complete_events;let mut result=if labelled {RawEvents::default()} else {observed.clone()};let mut groups=BTreeMap::new();
    for (index,&owner) in events.queries().iter().enumerate() {
        if known.contains(&owner)!=labelled {continue;}
        let old=events.alternative_groups()[index] as usize;
        let group=*groups.entry(old).or_insert_with(||{let id=result.group_count;result.group_count+=1;
            result.known.extend_from_slice(&events.known_fields()[old*5..old*5+5]);id});
        result.owners.push(owner);result.groups.push(group as i64);
        result.values.extend_from_slice(&events.coordinates()[index*5..index*5+5]);
        result.bytes.push(completion.byte_alternatives[index].clone());
    }
    result
}
fn lse(values:&[f64])->f64 {let max=values.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    if max==f64::NEG_INFINITY {return max;} max+values.iter().map(|x|(x-max).exp()).sum::<f64>().ln()}
fn sha256_json(value:&Value)->String {use sha2::{Digest,Sha256};
    format!("{:x}",Sha256::digest(serde_json::to_vec(value).expect("serializable digest input")))}

/// One document's unlabelled slots (no owner in the conditioning event).
struct EventDocument { position:usize,unknown:usize,labelled:usize,empty_mass:f64,prior_empty_mass:f64,
    gold_event_sha256:String,matching_sha256:String }

/// Exact EMPTY mass summed over each document's unlabelled slots: per-root EMPTY probabilities
/// mixed by the document root posterior after all of the document's observed events
/// (`empty_mass`) and by the root prior alone (`prior_empty_mass`, the event removed).
/// `gold_event_sha256` binds the observed fact identities (relation, known fields and source byte
/// alternatives) independent of slot positions; `matching_sha256` also binds which slot holds each.
fn event_documents(first:&dre_relations::triplet_head::TripletStep,observed:&RawEvents,documents:&[Document],
    plan:&SlotPlan,config:&RelationExtractorConfig)->Result<Vec<EventDocument>,String> {
    let device=first.hidden.device();
    let root=first.prepared().root_log_posterior();let [_,capacity,branches]=root.dims();let root=host(root);
    let ratios=host(first.raw_event_root_log_ratios(&observed.tensors(&device),&observed.bytes));
    let known=observed.owners.iter().copied().collect::<BTreeSet<_>>();
    let mut groups=BTreeMap::<i64,(i64,Vec<Value>)>::new();
    for (index,(&group,&owner)) in observed.groups.iter().zip(&observed.owners).enumerate() {
        let mut bytes=observed.bytes[index].clone();bytes.sort_unstable();
        groups.entry(group).or_insert_with(||(owner,Vec::new())).1.push(json!([observed.values[index*5],bytes]));
    }
    let mut empty=RawEvents::default();let mut unknown_owners=Vec::new();
    for document in documents {for query in document.queries.clone() {
        let owner=document.row*plan.slots_per_row()+query;
        if !known.contains(&(owner as i64)) {
            empty.push(owner,&[RawAlternative {tokens:[config.no_relation_label(),0,0,0,0],bytes:[0;4]}],true);
            unknown_owners.push(owner);
        }
    }}
    let empty_ratios=host(first.raw_event_root_log_ratios(&empty.tensors(&device),&empty.bytes));
    let empty_lookup=unknown_owners.iter().enumerate().map(|(i,&owner)|(owner,i)).collect::<BTreeMap<_,_>>();
    let normalized=|mut values:Vec<f64>|{let normalizer=lse(&values);for x in &mut values {*x-=normalizer;}values};
    let mut result=Vec::with_capacity(documents.len());
    for document in documents {
        let position=document.row*capacity+document.document;
        let prior=root[position*branches..(position+1)*branches].iter().map(|&x|f64::from(x)).collect::<Vec<_>>();
        let mut posterior=prior.clone();let (mut facts,mut slots)=(Vec::new(),Vec::new());
        for (&group,(owner,alternatives)) in &groups {
            let query=*owner as usize%plan.slots_per_row();
            if *owner as usize/plan.slots_per_row()!=document.row||!document.queries.contains(&query) {continue;}
            for z in 0..branches {posterior[z]+=f64::from(ratios[group as usize*branches+z]);}
            let mut alternatives=alternatives.clone();alternatives.sort_by_cached_key(Value::to_string);
            let fact=json!([&observed.known[group as usize*5..group as usize*5+5],alternatives]);
            slots.push(json!([query-document.queries.start,fact]));facts.push(fact);
        }
        let (posterior,prior)=(normalized(posterior),normalized(prior));
        let (mut unknown,mut empty_mass,mut prior_empty_mass)=(0usize,0.0,0.0);
        for query in document.queries.clone() {
            let Some(&index)=empty_lookup.get(&(document.row*plan.slots_per_row()+query)) else {continue;};
            let mass=|log:&[f64]|lse(&(0..branches).map(|z|log[z]+f64::from(empty_ratios[index*branches+z])).collect::<Vec<_>>()).exp();
            unknown+=1;empty_mass+=mass(&posterior);prior_empty_mass+=mass(&prior);
        }
        facts.sort_by_cached_key(Value::to_string);slots.sort_by_cached_key(Value::to_string);
        result.push(EventDocument {position,unknown,labelled:document.queries.len()-unknown,empty_mass,prior_empty_mass,
            gold_event_sha256:sha256_json(&json!(facts)),matching_sha256:sha256_json(&json!(slots))});
    }
    Ok(result)
}

pub(super) fn completion(first:&dre_relations::triplet_head::TripletStep,
    completion:&dre_relations::triplet_head::CleanCompletion,observed:&RawEvents,
    documents:&[Document],plan:&SlotPlan,config:&RelationExtractorConfig)->Result<(),String> {
    if !CAPTURE.with(|c|c.borrow().is_some()) {return Ok(());}
    if CAPTURE.with(|c|c.borrow().as_ref().is_some_and(|c|c.stop)) {
        let fixed=CAPTURE.with(|c|c.borrow_mut().as_mut().unwrap().fixed.take());
        let event=fixed.as_ref().unwrap_or(observed);
        let rows=documents.iter().zip(event_documents(first,event,documents,plan,config)?).map(|(document,event)|json!({
            "example":document.example,"unknown_slots":event.unknown,"gold_slots":event.labelled,
            "unknown_empty_mass":event.empty_mass,"unknown_prior_empty_mass":event.prior_empty_mass,
            "gold_event_sha256":event.gold_event_sha256,"matching_sha256":event.matching_sha256})).collect();
        CAPTURE.with(|slot|{let mut slot=slot.borrow_mut();let c=slot.as_mut().unwrap();c.rows=rows;c.own=Some(observed.clone());});
        return Err(FORWARD_ONLY.into());
    }
    let gold=completed_partition(completion,observed,true);
    let observed_nll=host(document_raw_nll(first,observed));let gold_nll=host(document_raw_nll(first,&gold));
    // Integrate the labelled-slot alternatives instead of conditioning on their
    // sampled completion when measuring the unlabelled distribution's own entropy.
    let unknown_marginal_nll=host(document_raw_nll(first,&completed_partition(completion,observed,false)));
    let log_q=host(completion.log_probability.clone());
    let known=observed.owners.iter().copied().collect::<BTreeSet<_>>();
    let mut rows=Vec::new();
    for (document,event) in documents.iter().zip(event_documents(first,observed,documents,plan,config)?) {
        let pos=event.position;let (mut gold_empty,mut sampled_empty)=(0usize,0usize);
        for query in document.queries.clone() {
            let owner=document.row*plan.slots_per_row()+query;
            let is_empty=completion.assignments[owner].as_ref().ok_or("missing completion assignment")?.relation==config.no_relation_label();
            if known.contains(&(owner as i64)) {gold_empty+=usize::from(is_empty);} else {sampled_empty+=usize::from(is_empty);}
        }
        let (unknown,labelled,empty_mass)=(event.unknown,event.labelled,event.empty_mass);
        let gold_entropy=f64::from(gold_nll[pos]-observed_nll[pos]);
        rows.push(json!({"example":document.example,"unknown_slots":unknown,"gold_slots":labelled,
            "gold_event_sha256":event.gold_event_sha256,"matching_sha256":event.matching_sha256,
            "unknown_prior_empty_mass":event.prior_empty_mass,
            "unknown_q_entropy_nats":-f64::from(log_q[pos])-gold_entropy,"gold_q_entropy_nats":gold_entropy,
            "unknown_q_marginal_entropy_nats":f64::from(unknown_marginal_nll[pos]-observed_nll[pos]),
            "whole_q_entropy_nats":-f64::from(log_q[pos]),"unknown_empty_mass":empty_mass,
            "unknown_relation_mass":unknown as f64-empty_mass,"unknown_sampled_empty":sampled_empty,
            "gold_empty_mass":gold_empty,"gold_relation_mass":labelled-gold_empty}));
    }
    CAPTURE.with(|slot|{let mut slot=slot.borrow_mut();let c=slot.as_mut().unwrap();c.gold=Some(gold);c.rows=rows;});
    Ok(())
}

pub(super) fn loss(step:&dre_relations::triplet_head::TripletStep,complete:Tensor<2>,observed:Tensor<2>,log_q:Tensor<2>,
    documents:&[Document],draws:&[TrainingDraw],normalization:usize)->Option<Tensor<1>> {
    CAPTURE.with(|slot| {
        let mut slot=slot.borrow_mut();let capture=slot.as_mut()?;
        let gold=document_raw_nll(step,capture.gold.as_ref().expect("completion captured"));
        let [batch,capacity]=complete.dims();let device=complete.device();
        let direct=branch_weights(documents,draws,batch,capacity,normalization,true,&device);
        let own=branch_weights(documents,draws,batch,capacity,normalization,false,&device);
        let unknown_ce=(complete-gold.clone())*dre_relations::triplet_head::TRIPLET_STEPS as f64*direct.clone();
        let gold_ce=gold*dre_relations::triplet_head::TRIPLET_STEPS as f64*direct.clone()+observed.clone()*own;
        let observed_ce=host(observed.clone().inner());
        let u=host(unknown_ce.clone().inner());let g=host(gold_ce.clone().inner());
        let entropy=log_q.detach()*direct;
        for (index,(document,draw)) in documents.iter().zip(draws).enumerate() {
            let position=document.row*capacity+document.document;let row=&mut capture.rows[index];
            row["direct"]=json!(draw.direct);row["target_time"]=json!(draw.target);row["seed_time"]=json!(draw.seed);
            row["unknown_ce_objective"]=json!(u[position]);row["gold_ce_objective"]=json!(g[position]);
            row["observed_ce_unweighted"]=json!(observed_ce[position]);
            let weight=if draw.direct {2.0/normalization as f64}else{0.0};
            for group in ["unknown","gold"] {row[format!("{group}_entropy_objective")]=json!(-row[format!("{group}_q_entropy_nats")].as_f64().unwrap()*weight);}
            row["entropy_is_tracked"]=json!(entropy.is_tracked());
        }
        Some(if capture.component==0 {unknown_ce.sum()} else {gold_ce.sum()})
    })
}

/// One part of the production objective with its own intrinsic flows: the direct branch (K12
/// complete CE and its flows), the own branch (observed CE and its flows), explicit negatives
/// (partial-negative and source-false complements and their flows) or the remaining auxiliaries
/// (coverage, entity, duplicate, evidence; no intrinsic flow). `All` is the production update.
#[derive(Clone,Copy,PartialEq,Eq,Debug)]
enum Part { All,Direct,Own,Negative,Auxiliary }
impl Part {
    const ALL:[Part;5]=[Part::All,Part::Direct,Part::Own,Part::Negative,Part::Auxiliary];
    fn name(self)->&'static str {match self {Part::All=>"all",Part::Direct=>"direct",Part::Own=>"own",Part::Negative=>"negative",Part::Auxiliary=>"auxiliary"}}
}
thread_local! {static PART:Cell<Option<Part>>=const{Cell::new(None)};}

pub(super) fn part_flows(complete:LogCircuitFlows,observed:LogCircuitFlows,zero:impl Fn()->LogCircuitFlows)
    ->(LogCircuitFlows,LogCircuitFlows) {
    match PART.with(Cell::get) {
        None|Some(Part::All)=>(complete,observed),
        Some(Part::Direct)=>(complete,zero()),
        Some(Part::Own)=>(zero(),observed),
        Some(Part::Negative|Part::Auxiliary)=>(zero(),zero()),
    }
}
/// Negative-loss evaluation adds its flows in place; parts without negatives restore the earlier flows.
pub(super) fn part_negative_flows(flows:&mut Option<LogCircuitFlows>,before:Option<LogCircuitFlows>) {
    if matches!(PART.with(Cell::get),Some(Part::Direct|Part::Own|Part::Auxiliary)) {*flows=before;}
}
pub(super) fn part_loss(direct:Tensor<1>,own:Tensor<1>,negative:Tensor<1>,auxiliary:Tensor<1>)->Option<Tensor<1>> {
    match PART.with(Cell::get)? {
        Part::All=>None,Part::Direct=>Some(direct),Part::Own=>Some(own),Part::Negative=>Some(negative),Part::Auxiliary=>Some(auxiliary),
    }
}

struct Norm<'a>{grads:&'a GradientsParams,seen:BTreeSet<u64>,present:usize}
impl ModuleVisitor for Norm<'_> {
    fn visit_float<const D:usize>(&mut self,p:&Param<Tensor<D>>) {
        if self.seen.insert(p.id.val())&&self.grads.get::<D>(p.id).is_some() {self.present+=1;}
    }
}
fn gradient_norm(model:&RelationExtractor,grads:&GradientsParams)->Value {
    let mut norm=Norm{grads,seen:BTreeSet::new(),present:0};model.denoiser.visit(&mut norm);
    let l2=crate::train::production_gradient::global_gradient_norm(&model.denoiser,grads);
    json!({"l2":l2,"parameters_with_adjoint":norm.present,"parameter_tensors":norm.seen.len(),
        "scope":"all model.denoiser parameters, including intrinsic circuit logits; excludes encoder, source prior and definition projection"})
}
fn path(key:&str)->Result<PathBuf,String>{std::env::var(format!("DRE_COMPLETION_DIAGNOSTIC_{key}")).map(PathBuf::from).map_err(|e|e.to_string())}
fn json_read<T:serde::de::DeserializeOwned>(path:&Path)->Result<T,String>{serde_json::from_reader(std::fs::File::open(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())}
fn json_write(path:&Path,value:&Value)->Result<(),String>{use std::io::Write;
    let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|e.to_string())?;
    f.write_all(serde_json::to_string_pretty(value).map_err(|e|e.to_string())?.as_bytes()).and_then(|_|f.sync_all()).map_err(|e|e.to_string())}

#[test]
#[ignore="Read-only native CUDA completion attribution; explicit prepare/measure environment required"]
fn native_completion_loop_diagnostic()->Result<(),String>{
    let input=path("INPUT")?;let cohort=path("COHORT")?;let output=path("OUTPUT")?;
    let manifest=verified_bundle_manifest(&input).map_err(|e|e.to_string())?;
    let resume=verified_training_resume(&input,&manifest).map_err(|e|e.to_string())?;
    let before=checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?;
    let config:RelationExtractorConfig=json_read(&input.join("config.json"))?;
    let mode=std::env::var("DRE_COMPLETION_DIAGNOSTIC_MODE").map_err(|e|e.to_string())?;
    if mode=="prepare" {
        let saved:LoaderState=serde_json::from_value(resume.loader.clone()).map_err(|e|e.to_string())?;
        let mut loader=Loader::restore(saved.config.clone(),&config.ontology,saved)?;let mut batches=Vec::new();
        for index in 0..32 {let examples=loader.next_batch()?;if examples.is_empty(){return Err("training stream exhausted".into());}
            batches.push((index,examples));}
        let mut order=(0..batches.len()).collect::<Vec<_>>();order.sort_by_key(|&i|(batches[i].1.len(),i));
        let mut selected=order[..4].iter().chain(order[order.len()-6..].iter()).copied().collect::<Vec<_>>();selected.sort_unstable();
        let rows=selected.into_iter().map(|i|json!({"native_batch_index":batches[i].0,"documents":batches[i].1.len(),
            "tokens":batches[i].1.iter().map(|x|x.tokenized.len()).sum::<usize>(),
            "records":batches[i].1.iter().map(|x|&x.record).collect::<Vec<_>>() })).collect::<Vec<_>>();
        json_write(&cohort,&json!({"format":"dre-completion-loop-cohort-1","input":input,"step":resume.next_step,
            "selection":"first32 native batches; six largest and four smallest document counts, index tie break, model outputs not inspected","batches":rows}))?;
        return Ok(());
    }
    if mode!="measure" {return Err("mode must be prepare or measure".into());}
    let mut config=config;config.train.freeze_encoder=true;
    let cohort_value:Value=json_read(&cohort)?;
    let device=dre_core::gpu_device().autodiff();let bundle=load_bundle(&input,&device).map_err(|e|e.to_string())?;
    let prior=crate::train::completion_prior::CompletionPrior::load(&input)?;
    let mut model=bundle.model;
    // These leaves are outside the requested relation-head norm. Detach only their
    // upstream graphs; their numerical forward outputs are unchanged.
    model.encoder=model.encoder.set_require_grad(false);model.encoder_bank_projection=model.encoder_bank_projection.set_require_grad(false);
    model.relation_definition_projection=model.relation_definition_projection.set_require_grad(false);
    let options:ProductionOptions=serde_json::from_value(resume.recorded_options.clone()).map_err(|e|e.to_string())?;
    let pad=bundle.tokenizer.special_id("<pad>").ok_or("missing pad")?;
    let labels=crate::schema_domain::native_label_indices(&config.ontology)?;
    let inventory=model.prepare_relation_inventory(&bundle.tokenizer,&config.ontology.relations,&device)?;
    let mut results=Vec::new();
    for (batch_index,batch) in cohort_value["batches"].as_array().ok_or("missing batches")?.iter().enumerate() {
        let records:Vec<crate::data::Record>=serde_json::from_value(batch["records"].clone()).map_err(|e|e.to_string())?;
        let examples=records.into_iter().map(|record|{if record.split!="train" {return Err("non-training diagnostic record".into());}
            prepare_example(record,&bundle.tokenizer,&labels,config.train.max_document_tokens)?.ok_or("overlength fixed record".into())}).collect::<Result<Vec<_>,String>>()?;
        let plans=triplet_plans(&examples,&options.packing_limits(&config))?;
        let mut components=Vec::new();
        for component in 0..2 {
            let mut accumulator=GradientsAccumulator::<RelationExtractor>::new();let mut rows=Vec::new();
            for (micro,physical) in plans.iter().enumerate() {
                CAPTURE.with(|slot|*slot.borrow_mut()=Some(Capture{component,..Default::default()}));
                device.seed(seed(resume.rng_seed,8000+batch_index,micro));
                let objective=objective(&model,&config,&examples,physical,8000+batch_index,resume.rng_seed,0,pad,&inventory,&prior,&device)?;
                let capture=CAPTURE.with(|slot|slot.borrow_mut().take().unwrap());rows.extend(capture.rows);
                accumulator.accumulate(&model,objective.gradients.ok_or("missing CE adjoints")?);
            }
            let grads=accumulator.grads();let norm=gradient_norm(&model,&grads);
            let value=json!({"component":if component==0{"unknown"}else{"gold"},"ce_gradient":norm,
                "entropy_gradient":{"l2":0.0,"parameters_with_adjoint":0,"reason":"production completion log_r is detached; tensor is untracked, no backward path exists"},"documents":rows});
            println!("COMPLETION_DIAGNOSTIC checkpoint={} batch={} component={} gradient={}",resume.next_step,batch_index,component,norm);
            components.push(value);
        }
        results.push(json!({"batch":batch_index,"native_batch_index":batch["native_batch_index"],"documents":examples.len(),
            "tokens":batch["tokens"],"batch_sha256":crate::train::production_recovery::batch_identity(&examples),"components":components}));
        json_write(&output.with_extension(format!("batch-{batch_index}.json")),results.last().unwrap())?;
    }
    let after=checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?;if before!=after{return Err("input weights changed".into());}
    json_write(&output,&json!({"format":"dre-completion-loop-attribution-1","input":input,"checkpoint_step":resume.next_step,
        "model_sha256":before,"manifest_sha256":checksum(&input.join("manifest.json")).map_err(|e|e.to_string())?,
        "cohort_sha256":checksum(&cohort).map_err(|e|e.to_string())?,"fixed_draw_steps":"8000 + batch index for both checkpoints",
        "no_optimizer_constructed":true,"input_weights_unchanged":true,"batches":results}))?;
    Ok(())
}

fn localisation_path(key:&str)->Result<PathBuf,String>{
    std::env::var(format!("DRE_DRIFT_LOCALISATION_{key}")).map(PathBuf::from).map_err(|e|format!("DRE_DRIFT_LOCALISATION_{key}: {e}"))}

struct Loaded { model:RelationExtractor,config:RelationExtractorConfig,resume:ResumeState,
    tokenizer:dre_text::SentencePieceTokenizer,options:ProductionOptions,identity:Value,
    prior:crate::train::completion_prior::CompletionPrior }
/// `trainable` follows production (encoder and projections train unless the bundle freezes them);
/// otherwise their upstream graphs are detached as in the measure mode, with unchanged forward values.
fn load_input(input:&Path,device:&Device,trainable:bool)->Result<Loaded,String>{
    let manifest=verified_bundle_manifest(input).map_err(|e|e.to_string())?;
    let resume=verified_training_resume(input,&manifest).map_err(|e|e.to_string())?;
    let bundle=load_bundle(input,device).map_err(|e|e.to_string())?;
    let (mut config,mut model)=(bundle.config,bundle.model);
    let train=trainable&&!config.train.freeze_encoder;config.train.freeze_encoder=!train;
    model.encoder=model.encoder.set_require_grad(train);model.encoder_bank_projection=model.encoder_bank_projection.set_require_grad(train);
    model.relation_definition_projection=model.relation_definition_projection.set_require_grad(train);
    let options:ProductionOptions=serde_json::from_value(resume.recorded_options.clone()).map_err(|e|e.to_string())?;
    let identity=json!({"bundle":input,"step":resume.next_step,"model_sha256":checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?,
        "manifest_sha256":checksum(&input.join("manifest.json")).map_err(|e|e.to_string())?});
    let prior=crate::train::completion_prior::CompletionPrior::load(input)?;
    Ok(Loaded{model,config,resume,tokenizer:bundle.tokenizer,options,identity,prior})
}
fn record_examples(records:&Value,loaded:&Loaded)->Result<Vec<ProductionExample>,String>{
    let labels=crate::schema_domain::native_label_indices(&loaded.config.ontology)?;
    let records:Vec<crate::data::Record>=serde_json::from_value(records.clone()).map_err(|e|e.to_string())?;
    records.into_iter().map(|record|{if record.split!="train" {return Err("non-training diagnostic record".into());}
        prepare_example(record,&loaded.tokenizer,&labels,loaded.config.train.max_document_tokens)?.ok_or("overlength fixed record".into())}).collect()
}
/// Cohort batches as (batch index, native index, examples, plans); measured at draw step 8000 + batch index.
fn cohort_batches(cohort:&Value,loaded:&Loaded)->Result<Vec<(usize,Value,Vec<ProductionExample>,Vec<PlannedMicrobatch>)>,String>{
    cohort["batches"].as_array().ok_or("missing batches")?.iter().enumerate().map(|(index,batch)|{
        let examples=record_examples(&batch["records"],loaded)?;let plans=triplet_plans(&examples,&loaded.options.packing_limits(&loaded.config))?;
        Ok((index,batch["native_batch_index"].clone(),examples,plans))}).collect()
}
/// Forward-only rows of `model`'s all-hidden circuit per document, conditioned on `fixed` (one
/// matched event per microbatch) or on the model's own matched event, which is returned.
fn forward_rows(model:&RelationExtractor,loaded:&Loaded,examples:&[ProductionExample],plans:&[PlannedMicrobatch],
    step:usize,device:&Device,fixed:Option<&[RawEvents]>)->Result<(Vec<Value>,Vec<RawEvents>),String>{
    let pad=loaded.tokenizer.special_id("<pad>").ok_or("missing pad")?;
    let inventory=model.prepare_relation_inventory(&loaded.tokenizer,&loaded.config.ontology.relations,device)?;
    let (mut rows,mut own)=(Vec::new(),Vec::new());
    for (micro,physical) in plans.iter().enumerate() {
        CAPTURE.with(|slot|*slot.borrow_mut()=Some(Capture{stop:true,fixed:fixed.map(|events|events[micro].clone()),..Default::default()}));
        device.seed(seed(loaded.resume.rng_seed,step,micro));
        let result=objective(model,&loaded.config,examples,physical,step,loaded.resume.rng_seed,0,pad,&inventory,&loaded.prior,device);
        let capture=CAPTURE.with(|slot|slot.borrow_mut().take()).ok_or("diagnostic capture lost")?;
        match result {Err(error) if error==FORWARD_ONLY=>{},Err(error)=>return Err(error),
            Ok(_)=>return Err("forward-only measurement did not stop at the completion hook".into())}
        rows.extend(capture.rows);own.push(capture.own.ok_or("missing matched event")?);
    }
    Ok((rows,own))
}
/// Production objective restricted to `part`, accumulated over microbatches like an update.
fn part_gradients(model:&RelationExtractor,loaded:&Loaded,examples:&[ProductionExample],plans:&[PlannedMicrobatch],
    step:usize,device:&Device,part:Part)->Result<(GradientsParams,Option<LogCircuitFlows>,f64),String>{
    let pad=loaded.tokenizer.special_id("<pad>").ok_or("missing pad")?;
    let inventory=model.prepare_relation_inventory(&loaded.tokenizer,&loaded.config.ontology.relations,device)?;
    let states=model.denoiser.joint_circuit.initial_log_weights.val().dims()[0];
    PART.with(|slot|slot.set(Some(part)));
    let result=(||{
        let mut accumulator=GradientsAccumulator::<RelationExtractor>::new();let (mut flows,mut loss)=(None,0.0);
        for (micro,physical) in plans.iter().enumerate() {
            device.seed(seed(loaded.resume.rng_seed,step,micro));
            let mut objective=objective(model,&loaded.config,examples,physical,step,loaded.resume.rng_seed,0,pad,&inventory,&loaded.prior,device)?;
            loss+=f64::from(host(objective.total.clone().inner())[0]);
            if let Some(next)=objective.circuit_flows.take() {accumulate_circuit_flows(&mut flows,next,states)?;}
            accumulator.accumulate(model,objective.gradients.take().ok_or("missing adjoints")?);
        }
        Ok::<_,String>((accumulator.grads(),flows,loss))
    })();
    PART.with(|slot|slot.set(None));
    result
}
/// Global clip norm as production computes it (all parameters, signed intrinsic adjoints included)
/// against the norm of the neural gradients alone; the gradients are returned unchanged.
fn clip_norms(model:&RelationExtractor,grads:&mut GradientsParams,clip:f64)->Value{
    use crate::train::production_gradient::global_gradient_norm;
    let circuit=&model.denoiser.joint_circuit;let (initial,transition)=(circuit.initial_log_weights.id,circuit.transition_log_weights.id);
    let global=global_gradient_norm(model,grads);
    let mut intrinsic=GradientsParams::new();
    if let Some(value)=grads.remove::<1>(initial) {intrinsic.register(initial,value);}
    if let Some(value)=grads.remove::<2>(transition) {intrinsic.register(transition,value);}
    let neural=global_gradient_norm(model,grads);let intrinsic_l2=global_gradient_norm(circuit,&intrinsic);
    if let Some(value)=intrinsic.remove::<1>(initial) {grads.register(initial,value);}
    if let Some(value)=intrinsic.remove::<2>(transition) {grads.register(transition,value);}
    json!({"global_l2":global,"neural_l2":neural,"intrinsic_l2":intrinsic_l2,"clip_norm":clip,"global_over_neural":global/neural,
        "neural_scale_production":(clip/global).min(1.0),"neural_scale_without_intrinsic":(clip/neural).min(1.0)})
}
fn flow_summary(flows:Option<&LogCircuitFlows>)->Value{
    let Some(flows)=flows else {return Value::Null;};
    let total=|values:Vec<f32>|lse(&values.into_iter().map(f64::from).collect::<Vec<_>>());
    json!({"log_total":{"initial_positive":total(host(flows.initial_positive.clone().inner())),"initial_negative":total(host(flows.initial_negative.clone().inner())),
        "transition_positive":total(host(flows.transition_positive.clone().inner())),"transition_negative":total(host(flows.transition_negative.clone().inner()))}})
}
fn with_tables(neural:&RelationExtractor,tables:&RelationExtractor)->RelationExtractor{
    let mut model=neural.clone();
    model.denoiser.joint_circuit.initial_log_weights=tables.denoiser.joint_circuit.initial_log_weights.clone();
    model.denoiser.joint_circuit.transition_log_weights=tables.denoiser.joint_circuit.transition_log_weights.clone();
    model
}
/// Probability-space movement of the intrinsic tables (total variation of the initial distribution
/// and of each transition row).
fn table_movement(before:&RelationExtractor,after:&RelationExtractor)->Value{
    let tv=|a:&[f32],b:&[f32]|0.5*a.iter().zip(b).map(|(x,y)|(f64::from(*x).exp()-f64::from(*y).exp()).abs()).sum::<f64>();
    let (old,new)=(&before.denoiser.joint_circuit,&after.denoiser.joint_circuit);
    let (i0,i1)=(host(old.initial_log_weights.val().inner()),host(new.initial_log_weights.val().inner()));
    let (t0,t1)=(host(old.transition_log_weights.val().inner()),host(new.transition_log_weights.val().inner()));
    let states=i0.len();let rows=(0..states).map(|r|tv(&t0[r*states..(r+1)*states],&t1[r*states..(r+1)*states])).collect::<Vec<_>>();
    json!({"initial_total_variation":tv(&i0,&i1),"transition_row_total_variation_max":rows.iter().copied().fold(0.0,f64::max),
        "transition_row_total_variation_mean":rows.iter().sum::<f64>()/states as f64})
}

/// Drift localisation (plan steps 2, 2b and 5). Never writes a bundle or optimizer state.
/// swap: early (INPUT) and late (LATE) checkpoints and both hybrids that exchange only the intrinsic
///   initial/transition log weights, measured forward-only on the COHORT, all conditioned on the
///   early model's own matched event per microbatch, with and without that event.
/// update-batch: CPU only; the next native batch from INPUT's loader cursor and its slot counts.
/// update: at INPUT, the production update on that batch split into parts; each part's neural-only
///   AdamW step (saved moments, production clip) and intrinsic-only Eq. 9 step are applied in
///   memory and measured forward-only with INPUT's matched event, on the batch and (part `all`) the cohort.
/// clipnorm: production-objective gradients on every cohort batch; clip norm with and without intrinsic adjoints.
#[test]
#[ignore="Read-only native CUDA drift localisation; explicit DRE_DRIFT_LOCALISATION_* environment required"]
fn native_drift_localisation_diagnostic()->Result<(),String>{
    let mode=std::env::var("DRE_DRIFT_LOCALISATION_MODE").map_err(|e|e.to_string())?;
    let input=localisation_path("INPUT")?;let output=localisation_path("OUTPUT")?;
    let started=Instant::now();
    if mode=="update-batch" {
        let manifest=verified_bundle_manifest(&input).map_err(|e|e.to_string())?;
        let resume=verified_training_resume(&input,&manifest).map_err(|e|e.to_string())?;
        let config:RelationExtractorConfig=json_read(&input.join("config.json"))?;
        let saved:LoaderState=serde_json::from_value(resume.loader.clone()).map_err(|e|e.to_string())?;
        let examples=Loader::restore(saved.config.clone(),&config.ontology,saved)?.next_batch()?;
        let counts=examples.iter().map(|example|{let gold=gold_identities(example,&config)?.len();let slots=triplet_slot_count(example);
            let unknown=if unmatched_empty_known(&example.record.source) {0} else {slots.saturating_sub(gold)};
            Ok(json!({"source":example.record.source,"slots":slots,"gold":gold,"expected_unknown_slots":unknown}))}).collect::<Result<Vec<_>,String>>()?;
        let documents=counts.iter().filter(|row|row["expected_unknown_slots"].as_u64()>Some(0)).count();
        return json_write(&output,&json!({"format":"dre-drift-localisation-update-batch-1","input":input,"step":resume.next_step,
            "batch_sha256":crate::train::production_recovery::batch_identity(&examples),"documents":examples.len(),
            "documents_with_unlabelled_slots":documents,"counts":counts,"records":examples.iter().map(|x|&x.record).collect::<Vec<_>>()}));
    }
    let cohort_path=localisation_path("COHORT")?;let cohort:Value=json_read(&cohort_path)?;
    let device=dre_core::gpu_device().autodiff();
    let before=checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?;
    let mut result=json!({"format":format!("dre-drift-localisation-{mode}-1"),"cohort_sha256":checksum(&cohort_path).map_err(|e|e.to_string())?,
        "cohort_draw_steps":"8000 + cohort batch index","bundles_written":false});
    match mode.as_str() {
        "swap"=>{
            let late_path=localisation_path("LATE")?;
            if json_read::<Value>(&input.join("config.json"))?!=json_read::<Value>(&late_path.join("config.json"))? {return Err("checkpoint configurations differ".into());}
            let early=load_input(&input,&device,false)?;let late=load_input(&late_path,&device,false)?;
            let circuit=&early.model.denoiser.joint_circuit;
            result["swapped"]=json!({"parameters":["denoiser.joint_circuit.initial_log_weights","denoiser.joint_circuit.transition_log_weights"],
                "floats":circuit.initial_log_weights.val().dims().iter().product::<usize>()+circuit.transition_log_weights.val().dims().iter().product::<usize>()});
            result["early"]=early.identity.clone();result["late"]=late.identity.clone();
            let models=[("late",late.model.clone()),("early-neural+late-tables",with_tables(&early.model,&late.model)),
                ("late-neural+early-tables",with_tables(&late.model,&early.model))];
            let mut batches=Vec::new();
            for (index,native,examples,plans) in cohort_batches(&cohort,&early)? {
                let batch_started=Instant::now();
                let (rows,fixed)=forward_rows(&early.model,&early,&examples,&plans,8000+index,&device,None)?;
                let mut arms=serde_json::Map::new();arms.insert("early".into(),json!(rows));
                for (name,model) in &models {arms.insert((*name).into(),json!(forward_rows(model,&early,&examples,&plans,8000+index,&device,Some(&fixed))?.0));}
                let batch=json!({"batch":index,"native_batch_index":native,"documents":examples.len(),
                    "batch_sha256":crate::train::production_recovery::batch_identity(&examples),"seconds":batch_started.elapsed().as_secs_f64(),"arms":arms});
                json_write(&output.with_extension(format!("batch-{index}.json")),&batch)?;
                println!("DRIFT_LOCALISATION swap batch={index} seconds={}",batch_started.elapsed().as_secs_f64());batches.push(batch);
            }
            result["fixed_event"]=json!("early model's own matched event per cohort microbatch; every arm is conditioned on it (unknown_empty_mass) and also scored with it removed (unknown_prior_empty_mass)");
            result["batches"]=json!(batches);
        },
        "update"=>{
            let loaded=load_input(&input,&device,true)?;result["input"]=loaded.identity.clone();
            if loaded.options.checked_training_negatives.is_some() {return Err("checked training negatives are not reproduced by this diagnostic".into());}
            let saved:LoaderState=serde_json::from_value(loaded.resume.loader.clone()).map_err(|e|e.to_string())?;
            let examples=Loader::restore(saved.config.clone(),&loaded.config.ontology,saved)?.next_batch()?;
            let expected:Value=json_read(&localisation_path("UPDATE_BATCH")?)?;
            if expected["batch_sha256"]!=json!(crate::train::production_recovery::batch_identity(&examples)) {return Err("update batch differs from the prepared update-batch file".into());}
            let plans=triplet_plans(&examples,&loaded.options.packing_limits(&loaded.config))?;
            let step=loaded.resume.next_step;let rate=loaded.resume.learning_rate(&loaded.config.train.optimizer,step);
            let clip=loaded.config.train.optimizer.gradient_clip_norm;let cohort=cohort_batches(&cohort,&loaded)?;
            result["update"]=json!({"step":step,"learning_rate":rate,"clip_norm":clip,"documents":examples.len(),"physical_microbatches":plans.len(),
                "batch_sha256":expected["batch_sha256"],"alpha":crate::config::CIRCUIT_DUAL_FLOW_ALPHA});
            let measure=|model:&RelationExtractor,fixed:&[RawEvents],cohort_fixed:Option<&[Vec<RawEvents>]>|->Result<Value,String>{
                let batch=forward_rows(model,&loaded,&examples,&plans,step,&device,Some(fixed))?.0;
                let Some(cohort_fixed)=cohort_fixed else {return Ok(json!({"update_batch":batch}));};
                let rows=cohort.iter().zip(cohort_fixed).map(|((index,_,examples,plans),fixed)|
                    Ok(json!(forward_rows(model,&loaded,examples,plans,8000+index,&device,Some(fixed))?.0))).collect::<Result<Vec<_>,String>>()?;
                Ok(json!({"update_batch":batch,"cohort":rows}))
            };
            let (batch_rows,fixed)=forward_rows(&loaded.model,&loaded,&examples,&plans,step,&device,None)?;
            let mut cohort_rows=Vec::new();let mut cohort_fixed=Vec::new();
            for (index,_,examples,plans) in &cohort {let (rows,own)=forward_rows(&loaded.model,&loaded,examples,plans,8000+index,&device,None)?;cohort_rows.push(json!(rows));cohort_fixed.push(own);}
            let baseline=json!({"update_batch":batch_rows,"cohort":cohort_rows});
            json_write(&output.with_extension("baseline.json"),&baseline)?;result["baseline"]=baseline;
            let mut parts=serde_json::Map::new();
            for part in Part::ALL {
                let part_started=Instant::now();
                let (mut grads,flows,loss)=part_gradients(&loaded.model,&loaded,&examples,&plans,step,&device,part)?;
                let norms=clip_norms(&loaded.model,&mut grads,clip);
                let (neural_grads,_)=clip_neural_gradients(&loaded.model,&loaded.model.denoiser.joint_circuit,grads,clip);
                let mut optimizer=production_optimizer(&loaded.config.train.optimizer).load(input.join(OPTIMIZER_FILE)).map_err(|e|format!("optimizer load: {e:?}"))?;
                let neural=optimizer.step(rate,loaded.model.clone(),neural_grads);drop(optimizer);
                let cohort_fixed=(part==Part::All).then_some(cohort_fixed.as_slice());
                let mut value=json!({"part":part.name(),"objective":loss,"norms":norms,"flows":flow_summary(flows.as_ref()),
                    "neural_only":measure(&neural,&fixed,cohort_fixed)?});
                drop(neural);
                if part!=Part::Auxiliary {
                    let update=prepare_circuit_update(&loaded.model.denoiser.joint_circuit,flows.as_ref(),crate::config::CIRCUIT_DUAL_FLOW_ALPHA)?;
                    let intrinsic=update.apply(loaded.model.clone());
                    value["intrinsic_only"]=measure(&intrinsic,&fixed,cohort_fixed)?;value["table_movement"]=table_movement(&loaded.model,&intrinsic);
                }
                value["seconds"]=json!(part_started.elapsed().as_secs_f64());
                json_write(&output.with_extension(format!("part-{}.json",part.name())),&value)?;
                println!("DRIFT_LOCALISATION update part={} seconds={} norms={}",part.name(),part_started.elapsed().as_secs_f64(),value["norms"]);
                parts.insert(part.name().into(),value);
            }
            result["parts"]=Value::Object(parts);
        },
        "clipnorm"=>{
            let loaded=load_input(&input,&device,true)?;result["input"]=loaded.identity.clone();
            let clip=loaded.config.train.optimizer.gradient_clip_norm;let mut batches=Vec::new();
            for (index,native,examples,plans) in cohort_batches(&cohort,&loaded)? {
                let batch_started=Instant::now();
                let (mut grads,_,loss)=part_gradients(&loaded.model,&loaded,&examples,&plans,8000+index,&device,Part::All)?;
                let batch=json!({"batch":index,"native_batch_index":native,"documents":examples.len(),"objective":loss,
                    "norms":clip_norms(&loaded.model,&mut grads,clip),"seconds":batch_started.elapsed().as_secs_f64()});
                json_write(&output.with_extension(format!("batch-{index}.json")),&batch)?;
                println!("DRIFT_LOCALISATION clipnorm batch={index} norms={}",batch["norms"]);batches.push(batch);
            }
            result["batches"]=json!(batches);
        },
        _=>return Err("DRE_DRIFT_LOCALISATION_MODE must be swap, update-batch, update or clipnorm".into()),
    }
    if checksum(&input.join("model.bpk")).map_err(|e|e.to_string())?!=before {return Err("input weights changed".into());}
    result["seconds"]=json!(started.elapsed().as_secs_f64());
    json_write(&output,&result)
}
