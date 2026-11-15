//! Frozen-source, frozen-neural-logit intervention gate for a trained current checkpoint.
use std::path::PathBuf;
use std::process::ExitCode;
use burn::prelude::*;
use diffusion_relation_extractor::{load_bundle,text::TokenizedSource,schema_domain};
use dre_core::{BatchLayout,DocumentLayout};
use dre_relations::{SlotPlan,SourcePointerContext,SourcePointerDocument};
use dre_relations::triplet_head::{TripletDenoiserConfig,TRIPLET_STEPS};
use dre_relations::field_state::{FieldReference,FieldState};
use dre_relations::triplet_influence::{evaluate_influence,MINIMUM_INFLUENCE};
use dre_text::SourceText;

fn run(args:&[String])->Result<bool,String> {
    let mut bundle=None;let mut input=None;let mut schema=None;let mut floor=MINIMUM_INFLUENCE;let mut source_slot=None;
    let mut intervention_strength=None;
    if args.len()%2!=0{return Err("every option needs a value".into());}
    for pair in args.chunks_exact(2) {match pair[0].as_str(){
        "--bundle"=>bundle=Some(PathBuf::from(&pair[1])),"--input"=>input=Some(PathBuf::from(&pair[1])),
        "--schema"=>schema=Some(pair[1].clone()),"--floor"=>floor=pair[1].parse::<f64>().map_err(|e|e.to_string())?,
        "--source-slot"=>source_slot=Some(pair[1].parse::<usize>().map_err(|e|e.to_string())?),
        "--strength-nats"=>intervention_strength=Some(pair[1].parse::<f32>().map_err(|e|e.to_string())?),
        flag=>return Err(format!("unknown option {flag}")),
    }}
    if !floor.is_finite()||floor<MINIMUM_INFLUENCE{return Err(format!("predeclared floor must be at least {MINIMUM_INFLUENCE}"));}
    let intervention_strength=intervention_strength.ok_or("--strength-nats is required")?;
    if !intervention_strength.is_finite()||intervention_strength<=0.0{return Err("--strength-nats must be finite and positive".into());}
    let input=input.ok_or("--input is required")?;
    let raw=std::fs::read(&input).map_err(|e|e.to_string())?;
    let source=SourceText::from_bytes(&raw).map_err(|e|format!("{e:?}"))?;
    let device=dre_core::gpu_device();
    let bundle=load_bundle(&bundle.ok_or("--bundle is required")?,&device).map_err(|e|e.to_string())?;
    let schema=schema_domain::schema_domain(&bundle.config,schema.as_deref())?;
    let tokenized=TokenizedSource::new(&bundle.tokenizer,source.clone()).map_err(|e|e.to_string())?;
    let tokens=tokenized.len();if tokens==0||tokens>bundle.config.encoder.max_tokens{return Err("source length is outside the current encoder domain".into());}
    let queries=TripletDenoiserConfig::query_count(tokens);let source_slot=source_slot.unwrap_or(queries/2);
    if source_slot>=queries{return Err("intervention slot is outside the document".into());}
    let ids=Tensor::<2,Int>::from_data(TensorData::new(tokenized.ids().iter().map(|&x|x as i32).collect::<Vec<_>>(),[1,tokens]),&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens],tokens),&device);
    let encoded=bundle.model.encode(&ids,&layout);let prior=bundle.model.prepare_source_prior(encoded.h_final.clone(),&layout);
    let relations=bundle.model.encode_relations(&bundle.tokenizer,&bundle.config.ontology.relations,&device)?;
    let plan=SlotPlan::queries(&layout.host,&[vec![queries]]).map_err(|e|e.to_string())?;let slots=plan.tensors(&device);
    let offsets:Vec<_>=tokenized.tokens().iter().map(|t|(t.raw.start(),t.raw.end())).collect();
    let context=SourcePointerContext::new(&plan,encoded.h_final.clone(),&[SourcePointerDocument {
        row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}],bundle.model.denoiser.pointer_head.none.val())?;
    let domains=schema_domain::relation_domains(&bundle.config,&plan,&[(0,0,schema.id())],&device)?;
    let mut cache=bundle.model.denoiser.prepare(encoded.h_early,encoded.h_final,&layout);
    cache.token_priors=Some(bundle.model.source_token_priors(&prior,&layout));cache.span_prior=Some((bundle.model.mention_head.clone(),prior.cache));
    let reference=FieldReference::new(&plan,&context)?;
    let mut state=FieldState::hidden(&plan,&domains,&reference,relations.dims()[0],bundle.config.no_relation_label())?;
    let identity=dre_text::source::sha256(&raw);
    let keys=vec![vec![u64::from_le_bytes(identity[..8].try_into().expect("eight hash bytes"))]];
    let logical_ids=(0..queries).collect::<Vec<_>>();
    let mut final_step=None;
    for index in 0..TRIPLET_STEPS {
        let step=bundle.model.denoiser.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,None)?;
        if index+1<TRIPLET_STEPS{
            bundle.model.denoiser.reverse_state(&step,&mut state,&reference,&vec![TRIPLET_STEPS-index-1;queries],
                &keys,&logical_ids,bundle.config.train.sampling_seed,index)?;
        }
        final_step=Some(step);
    }
    let step=final_step.expect("all denoising steps");let frozen=step.circuit.detach();let ablation=frozen.zero_coupling();
    // The intervention changes ONLY SS likelihood at one slot. All source tokens and NONE retain support.
    let (_,fields)=frozen.prepared(&step.supplied).conditional_log_marginals(false);
    let logs=fields[0].to_data().try_to_vec::<f32>().map_err(|e|format!("{e:?}"))?;
    let begin=source_slot*(tokens+1);
    let target=(0..tokens).filter(|&token|logs[begin+token].is_finite())
        .max_by(|&a,&b|logs[begin+a].total_cmp(&logs[begin+b])).ok_or("no source-valid intervention token")?;
    let mut weights=vec![0.0f32;queries*(tokens+1)];
    let model_feedback_strength=(step.evidence_strengths.clone()*step.visibility.clone()).inner().to_data()
        .try_to_vec_as::<f32>().map_err(|e|format!("{e:?}"))?[source_slot*5+1];
    let penalty=-intervention_strength;
    for token in 0..=tokens {if logs[begin+token].is_finite(){weights[begin+token]=if token==target{0.0}else{penalty};}}
    let mut intervention:[Option<Tensor<3>>;5]=std::array::from_fn(|_|None);
    intervention[1]=Some(Tensor::from_data(TensorData::new(weights,[1,queries,tokens+1]),&device));
    let report=evaluate_influence(&frozen,&ablation,&step.supplied,bundle.config.no_relation_label(),&intervention,&[vec![(0..queries).collect()]],floor)?;
    let distance:Vec<_>=report.slots.iter().map(|slot|serde_json::json!({"document":slot.document,"source_slot":slot.source_slot,
        "affected_slot":slot.affected_slot,"slot_distance":slot.source_slot.abs_diff(slot.affected_slot),"tv":slot.relation_tv,"kl":slot.relation_kl})).collect();
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"model":bundle.config.model,"source_sha256":dre_text::source::sha256_hex(&identity),
        "steps":TRIPLET_STEPS,"intervention":{"field":"subject_start","source_slot":source_slot,"source_token":target,"intervention_strength_nats":intervention_strength,"model_feedback_strength":model_feedback_strength,"other_log_likelihood":penalty},
        "source_and_neural_features_frozen":true,"gate":report,"by_slot_distance":distance,
        "quality_likelihood_tradeoff":"not measured by this source-only command; run source-rated native evaluation separately"})).map_err(|e|e.to_string())?);
    Ok(report.passed)
}
fn main()->ExitCode {
    let args:Vec<_>=std::env::args().skip(1).collect();
    match run(&args) {Ok(true)=>ExitCode::SUCCESS,Ok(false)=>ExitCode::FAILURE,Err(error)=>{
        eprintln!("triplet influence gate: {error}\nusage: triplet_influence --bundle DIR --input SOURCE.txt --strength-nats POSITIVE [--schema NAME] [--source-slot N] [--floor 0.00001]");ExitCode::from(2)}}
}
