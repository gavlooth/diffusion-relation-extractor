//! Ignored Spark regression: compare an uninterrupted native readout with staged probability readbacks.
//! The source encoder and learned refinement run once. No bundle or production record is written.
use super::*;
use crate::learned_output::{ProvidedEntity,prepare_head_batch,decide_outputs};
use crate::train::production_data::{LoaderConfig,fixed_native_validation};
use crate::text::raw_to_tokens;
use dre_relations::DocumentEntities;
use serde_json::{Value,json};

fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32>{
    tensor.to_data().try_to_vec_as::<f32>().expect("FP32 diagnostic tensor")
}
fn tensor_summary<const D:usize>(stage:&str,name:&str,tensor:&Tensor<D>)->Value{
    let values=host(tensor);let mut nan=0usize;let mut positive_infinity=0usize;let mut negative_infinity=0usize;
    let mut minimum=None::<f32>;let mut maximum=None::<f32>;let mut first_nonfinite=None;
    for (index,&value) in values.iter().enumerate(){
        if value.is_nan(){nan+=1;}else if value==f32::INFINITY{positive_infinity+=1;}
        else if value==f32::NEG_INFINITY{negative_infinity+=1;}
        else{minimum=Some(minimum.map_or(value,|minimum|minimum.min(value)));maximum=Some(maximum.map_or(value,|maximum|maximum.max(value)));}
        if !value.is_finite()&&first_nonfinite.is_none(){first_nonfinite=Some(json!({"index":index,"value":format!("{value:?}")}));}
    }
    json!({"kind":"native_head_tensor_integrity","stage":stage,"tensor":name,"shape":tensor.dims().to_vec(),"elements":values.len(),
        "nan":nan,"positive_infinity":positive_infinity,"negative_infinity":negative_infinity,"first_nonfinite":first_nonfinite,
        "minimum_finite":minimum,"maximum_finite":maximum})
}
fn summarize(stage:&str,values:&[f32],raw:&[f32],queries:&[usize],relations:usize)->Value{
    assert_eq!(values.len(),queries.len()*relations);
    let mut invalid=0usize;let mut first_invalid=None;let mut max_mass_error=0.0f64;
    let mut max_reference_error=0.0f64;let mut nonfinite_logits=0usize;
    let mut minimum=f32::INFINITY;let mut maximum=f32::NEG_INFINITY;
    for (row,&query) in queries.iter().enumerate(){
        let logits=&raw[query*relations..(query+1)*relations];
        let maximum_logit=logits.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max);
        let denominator: f64=logits.iter().map(|&value|(f64::from(value)-maximum_logit).exp()).sum();
        nonfinite_logits+=logits.iter().filter(|value|!value.is_finite()).count();
        let mut mass=0.0f64;
        for (label,&value) in values[row*relations..(row+1)*relations].iter().enumerate(){
            if !value.is_finite()||!(0.0..=1.0).contains(&value){
                invalid+=1;
                if first_invalid.is_none(){first_invalid=Some(json!({"query":query,"label":label,"value":format!("{value:?}")}));}
            }
            if value.is_finite(){minimum=minimum.min(value);maximum=maximum.max(value);}
            mass+=f64::from(value);
            let expected=(f64::from(logits[label])-maximum_logit).exp()/denominator;
            max_reference_error=max_reference_error.max((f64::from(value)-expected).abs());
        }
        if mass.is_finite(){max_mass_error=max_mass_error.max((mass-1.0).abs());}
        else{max_mass_error=f64::INFINITY;}
    }
    json!({"stage":stage,"rows":queries.len(),"relations":relations,"invalid_probability_values":invalid,
        "first_invalid":first_invalid,"nonfinite_logits":nonfinite_logits,"minimum":minimum,"maximum":maximum,
        "max_row_mass_error":max_mass_error,"max_f64_reference_error":max_reference_error})
}
fn healthy(summary:&Value)->bool{
    summary["invalid_probability_values"]==0&&summary["nonfinite_logits"]==0
        &&summary["max_row_mass_error"].as_f64().is_some_and(|value|value<1e-4)
        &&summary["max_f64_reference_error"].as_f64().is_some_and(|value|value<1e-4)
}

#[test]
#[ignore="Spark only: set DRE_TEST_GPU=1, DRE_PROBABILITY_BUNDLE and DRE_PREPARED_ROOT"]
fn exp004_native_relation_probability_integrity_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"),"explicit Spark GPU execution required");
    let bundle=std::path::PathBuf::from(std::env::var_os("DRE_PROBABILITY_BUNDLE").expect("DRE_PROBABILITY_BUNDLE"));
    let prepared_root=std::path::PathBuf::from(std::env::var_os("DRE_PREPARED_ROOT").expect("DRE_PREPARED_ROOT"));
    let document=std::env::var("DRE_PROBABILITY_DOCUMENT").unwrap_or_else(|_|"105654-0".into());
    let source_filter=std::env::var("DRE_PROBABILITY_SOURCE").ok();
    let language_filter=std::env::var("DRE_PROBABILITY_LANGUAGE").ok();
    let extractor=Extractor::from_bundle(&bundle).expect("native checkpoint bundle");
    let loader=LoaderConfig{prepared_root,checked_root:std::path::PathBuf::new(),
        tokenizer_config:bundle.join(crate::train::checkpoint_bundle::TOKENIZER_CONFIG_FILE),
        max_tokens:extractor.config.encoder.max_tokens,documents_per_batch:1,tokens_per_batch:0,
        workers:6,seed:crate::eval::modes::COHORT_SEED,warm_start_tokens:0,phase1_consolidation_tokens:0,
        phase2_consolidation_tokens:0,train_indefinitely:false,allocation_recovery:None};
    let validation=fixed_native_validation(&loader,&extractor.config.ontology,8).expect("fixed native validation");
    let example=validation.examples.iter().find(|example|example.record.id==document
        &&source_filter.as_ref().is_none_or(|source|example.record.source==*source)
        &&language_filter.as_ref().is_none_or(|language|example.record.language==*language)).expect("requested record in fixed native validation");
    assert_eq!(example.record.split,"validation");
    let text=&example.record.text;let t=example.tokenized.len();let device=&extractor.device;
    let frozen_ids=example.tokenized.ids().to_vec();
    let frozen_i64:Vec<_>=frozen_ids.iter().map(|&id|i64::from(id)).collect();
    let input=Tensor::<2,Int>::from_data(TensorData::new(frozen_ids.iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),device);
    let encoded=extractor.model.encode(&input,&layout);
    let entities=example.record.entities.iter().map(|entity|{
        let mentions=entity.mentions.iter().map(|span|raw_to_tokens(example.tokenized.tokens(),ByteSpan::new(span.start,span.end).unwrap())
            .expect("supplied raw mention covers source tokens")).collect();
        dre_relations::Entity::provided(mentions)
    }).collect();
    let plan=SlotPlan::new(&layout.host,&[vec![DocumentEntities{entities}]],&Candidates::AllOrderedPairs).unwrap();
    assert!(plan.slot_count()>0,"provided regression needs actual relation queries");
    let slots=plan.tensors(device);let pairs=extractor.model.pair_features(&encoded,&slots);
    let cache=extractor.model.denoiser.prepare(encoded.h_early.clone(),encoded.h_final.clone(),&layout);
    let offsets:Vec<_>=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
    let documents=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&offsets}];
    let context=SourcePointerContext::new(&plan,encoded.h_final.clone(),&documents,extractor.model.denoiser.pointer_head.none.val()).unwrap();
    let observed=plan.rows()[0].iter().map(|slot|{
        let endpoints=|entity:usize|example.record.entities[entity].mentions.iter().find_map(|mention|
            context.span_endpoints(0,0,mention.start,mention.end).into_iter().next()).expect("representable supplied mention");
        let subject=endpoints(slot.subject);let object=endpoints(slot.object);
        [Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])]
    }).collect::<Vec<_>>();
    let pointers=dre_relations::PointerState::initial(&context,&observed).unwrap();
    let domains=crate::schema_domain::relation_domains(&extractor.config,&plan,&[(0,0,example.output_schema.as_str())],device).unwrap();
    let uniforms=crate::proposal_identity::inference_proposal_uniforms(&plan,extractor.config.train.sampling_seed,
        &example.record.id,&sha256(text.as_bytes()),&example.output_schema,&context,&observed,0,extractor.config.schedule().steps,device);
    let actions=crate::proposal_identity::inference_action_uniforms(&plan,extractor.config.train.sampling_seed,
        &example.record.id,&sha256(text.as_bytes()),&example.output_schema,&context,&observed,0,extractor.config.schedule().steps,device);
    let episode=crate::guidance::run_pointer_episode(&extractor.model,&extractor.config,&plan,&slots,&pairs,&cache,&context,&domains,Some(&pointers),&uniforms,&actions,|_|{
        assert_eq!(read_ids(&input),frozen_i64,"same per-round source-id readback as ordinary extraction");
    });
    let last=episode.output.last.as_ref().expect("terminal raw step");
    let terminal=episode.rounds.last().expect("terminal circuit call");
    let facts=crate::guidance::record_facts(&example.record);
    let provided:Vec<_>=example.record.entities.iter().enumerate().map(|(entity,metadata)|ProvidedEntity{
        row:0,document:0,entity,id:format!("e{}",metadata.id),mentions:metadata.mentions.iter().map(|span|(span.start,span.end)).collect(),
        selected_alias:metadata.mentions.iter().find(|span|!context.span_endpoints(0,0,span.start,span.end).is_empty())
            .map(|span|(span.start,span.end)).expect("representable supplied alias"),
        facts:Some(facts[entity].clone()),
    }).collect();
    eprintln!("{}",json!({"kind":"native_relation_probability_integrity","bundle":bundle,
        "checkpoint_step":extractor.manifest.as_ref().map(|manifest|manifest.optimizer_steps),
        "source":example.record.source,"language":example.record.language,"id":example.record.id,
        "record_sha256":dre_text::source::sha256_hex(&sha256(&serde_json::to_vec(&example.record).unwrap())),
        "tokens":t,"queries":plan.slot_count(),"relations":extractor.config.ontology.labels.len(),
        "executed_rounds":episode.output.steps,"encoder_denoiser_passes":"one ordinary episode; both readout variants reuse its exact terminal tensors"}));
    let candidates=dre_relations::boundary_pair::BoundaryCandidates::fixed(&context,&episode.output.pointers,last);
    let boundary=candidates.fixed_output();
    eprintln!("{}",json!({"kind":"native_boundary_role_counts","mode":"provided_entities","preparation":"external_observation_bypass_matches_production",
        "full_roles":candidates.owners.len(),"scored_unobserved_roles":candidates.scored_roles.len(),
        "fixed_observed_roles":candidates.owners.len()-candidates.scored_roles.len(),
        "selected_none_roles":boundary.chosen.iter().filter(|span|span.is_none()).count(),
        "initial_observed_fields":observed.iter().flatten().filter(|endpoint|endpoint.is_some()).count(),
        "initial_unobserved_fields":observed.iter().flatten().filter(|endpoint|endpoint.is_none()).count()}));
    // Keep this path uninterrupted through Fact and the other terminal heads: an early readback
    // could hide a fusion, reduction, or input-ownership error.
    let prepared=prepare_head_batch(&extractor.model,&extractor.config,&plan,&domains,&pairs,&context,last,&terminal.circuit,&terminal.supplied,
        &candidates,&boundary,&documents,Some(&provided),None,Some(&episode.commit)).unwrap();
    let uninterrupted=decide_outputs(&extractor.model,&extractor.config,&plan,&context,&candidates,&prepared,false);
    let after_terminal=host(&prepared.fact.relation_probabilities);
    let terminal_raw=host(&terminal.circuit.relation_given_spans(&terminal.supplied));let relations=extractor.config.ontology.labels.len();
    let cached_relation_logits=host(&last.annotations.relation);
    let raw=terminal_raw.clone();
    if let Some(path)=std::env::var_os("DRE_PROBABILITY_REPLAY"){
        let path=std::path::PathBuf::from(path);
        assert!(path.starts_with("runs/exp/ptx-repair-5700"));
        let capture=json!({"shape":last.annotations.relation.dims().to_vec(),"logits":raw,
            "document":example.record.id,"source":example.record.source,"language":example.record.language,
            "record_sha256":dre_text::source::sha256_hex(&sha256(&serde_json::to_vec(&example.record).unwrap())),
            "bundle":bundle,"queries":prepared.query_indices,"actual":after_terminal});
        std::fs::write(path,serde_json::to_vec(&capture).unwrap()).unwrap();
    }
    // Inspect actual flags only after the uninterrupted pass, without introducing an early GPU barrier.
    let observed_flags=host(&episode.output.pointers.observed);
    assert_eq!(observed_flags.len(),4*plan.slot_count());
    let observed_roles=observed_flags.chunks_exact(2).filter(|role|role.iter().all(|&field|field>0.5)).count();
    eprintln!("{}",json!({"kind":"native_pointer_observation_counts","stage":"after_uninterrupted_heads",
        "observed_fields":observed_flags.iter().filter(|&&field|field>0.5).count(),
        "unobserved_fields":observed_flags.iter().filter(|&&field|field<=0.5).count(),
        "nonfinite_flags":observed_flags.iter().filter(|field|!field.is_finite()).count(),
        "observed_roles":observed_roles,"unobserved_or_partial_roles":observed_flags.len()/2-observed_roles}));
    let all_queries:Vec<_>=(0..plan.batch()*plan.slots_per_row()).collect();
    let mut summaries=Vec::new();
    summaries.push(summarize("uninterrupted_full_softmax_after_terminal_heads",&host(&prepared.full_relation_probabilities),&raw,&all_queries,relations));
    if let Ok(output)=&uninterrupted{
        summaries.push(summarize("uninterrupted_after_fact_host_capture",&output.relation_probabilities,&raw,&prepared.query_indices,relations));
    }
    summaries.push(summarize("uninterrupted_after_all_terminal_heads",&after_terminal,&raw,&prepared.query_indices,relations));
    // The staged variant deliberately adds barriers, but no encoder/denoiser replay or policy change.
    let immediate=host(&terminal.circuit.relation_given_spans(&terminal.supplied).exp());
    summaries.push(summarize("isolated_immediate_terminal_circuit",&immediate,&terminal_raw,&all_queries,relations));
    let candidates=dre_relations::boundary_pair::BoundaryCandidates::fixed(&context,&episode.output.pointers,last);
    let boundary=candidates.fixed_output();
    let staged=prepare_head_batch(&extractor.model,&extractor.config,&plan,&domains,&pairs,&context,last,&terminal.circuit,&terminal.supplied,
        &candidates,&boundary,&documents,Some(&provided),None,Some(&episode.commit)).unwrap();
    summaries.push(summarize("staged_full_softmax_before_fact",&host(&staged.full_relation_probabilities),&raw,&all_queries,relations));
    summaries.push(summarize("staged_before_fact",&host(&staged.fact.relation_probabilities),&raw,&staged.query_indices,relations));
    // These explicit readbacks are confined to this diagnostic variant and happen BEFORE any
    // terminal neural head. Do not add them to production: barriers could conceal a fusion fault.
    for (name,tensor) in [
        ("fact.query_hidden",&staged.fact.query_hidden),("fact.relation_probabilities",&staged.fact.relation_probabilities),
        ("fact.span_probabilities",&staged.fact.span_probabilities),("fact.none_probabilities",&staged.fact.none_probabilities),
        ("fact.byte_probabilities",&staged.fact.byte_probabilities),("fact.entropies",&staged.fact.entropies),
        ("fact.local_energy",&staged.fact.local_energy),("fact.energy_terms",&staged.fact.energy_terms),("fact.geometry",&staged.fact.geometry),
        ("duplicate.base",&staged.duplicate_base),
        ("boundary.selected_span_features",&boundary.selected_span_features),
    ]{eprintln!("{}",tensor_summary("staged_before_terminal_heads",name,tensor));}
    eprintln!("{}",tensor_summary("staged_before_terminal_heads","source.h_final",&context.h_final));
    eprintln!("{}",tensor_summary("staged_before_terminal_heads","terminal.hidden",&last.hidden));
    for (field,probabilities) in candidates.token_probabilities.iter().enumerate(){
        eprintln!("{}",tensor_summary("staged_before_terminal_heads",&format!("pointer.token_probabilities.{field}"),probabilities));
    }
    // Isolate the real Fact network from its sigmoid as an additional diagnostic forward.
    // Ordinary decide_outputs still runs unchanged below, including its own Fact forward.
    let fact_logits=extractor.model.fact_output_decider.forward(&staged.fact);
    eprintln!("{}",tensor_summary("staged_independent_fact_forward","fact.logits",&fact_logits));
    let fact_probabilities=burn::tensor::activation::sigmoid(fact_logits);
    eprintln!("{}",tensor_summary("staged_independent_fact_forward","fact.sigmoid",&fact_probabilities));
    let staged_result=decide_outputs(&extractor.model,&extractor.config,&plan,&context,&candidates,&staged,false);
    if let Ok(output)=&staged_result{
        summaries.push(summarize("staged_after_fact_host_capture",&output.relation_probabilities,&raw,&staged.query_indices,relations));
    }
    summaries.push(summarize("staged_after_all_terminal_heads",&host(&staged.fact.relation_probabilities),&raw,&staged.query_indices,relations));
    for summary in &summaries{eprintln!("{summary}");}
    eprintln!("{}",json!({"uninterrupted_error":uninterrupted.as_ref().err(),"staged_error":staged_result.as_ref().err()}));
    let raw_after=host(&last.annotations.relation);
    assert_eq!(cached_relation_logits.len(),raw_after.len());
    assert!(cached_relation_logits.iter().zip(&raw_after).all(|(before,after)|before.to_bits()==after.to_bits()),
        "terminal readouts must not mutate raw cached relation logits, including nonfinite bit patterns");
    assert!(uninterrupted.is_ok()&&staged_result.is_ok(),"terminal-head execution errors are printed above");
    assert!(summaries.iter().all(healthy),"relation distributions must agree with the current circuit conditional, regardless of the committed writing-call label");
}

#[test]
#[ignore="Spark only: exact captured logits, set DRE_TEST_GPU=1 and DRE_PROBABILITY_REPLAY"]
fn exp004_captured_relation_softmax_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let path=std::path::PathBuf::from(std::env::var_os("DRE_PROBABILITY_REPLAY").expect("captured logits"));
    assert!(path.starts_with("runs/exp/ptx-repair-5700"));
    let capture:Value=serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let shape:[usize;3]=std::array::from_fn(|axis|capture["shape"][axis].as_u64().unwrap() as usize);
    let raw:Vec<f32>=serde_json::from_value(capture["logits"].clone()).unwrap();
    let device=dre_core::gpu_device();
    let logits=Tensor::<3>::from_data(TensorData::new(raw.clone(),shape),&device);
    let values=host(&burn::tensor::activation::softmax(logits,2));
    let queries:Vec<_>=(0..shape[0]*shape[1]).collect();
    let summary=summarize("captured_logits_standalone_softmax",&values,&raw,&queries,shape[2]);
    eprintln!("{}",json!({"kind":"captured_relation_softmax","input":path,"shape":shape,"summary":summary}));
    if let Some(trace_path)=std::env::var_os("DRE_PROBABILITY_OPERATOR_TRACE"){
        let trace_path=std::path::PathBuf::from(trace_path);
        assert!(trace_path.starts_with("runs/exp/ptx-repair-5700"));
        let logits=Tensor::<3>::from_data(TensorData::new(raw.clone(),shape),&device);
        let maximum=logits.clone().max_dim(2);let maximum_values=host(&maximum);
        let shifted=logits-maximum;let shifted_values=host(&shifted);
        let exponential=shifted.exp();let exponential_values=host(&exponential);
        let sum=exponential.clone().sum_dim(2);let sum_values=host(&sum);
        let normalized=host(&(exponential/sum));
        let expected_maximum:Vec<f64>=raw.chunks_exact(shape[2]).map(|row|
            row.iter().copied().map(f64::from).fold(f64::NEG_INFINITY,f64::max)).collect();
        let expected_shifted:Vec<f64>=raw.chunks_exact(shape[2]).zip(&expected_maximum)
            .flat_map(|(row,&maximum)|row.iter().map(move |&value|f64::from(value)-maximum)).collect();
        let expected_exponential:Vec<f64>=expected_shifted.iter().map(|value|value.exp()).collect();
        let expected_sum:Vec<f64>=expected_exponential.chunks_exact(shape[2]).map(|row|row.iter().sum()).collect();
        let expected_normalized:Vec<f64>=expected_exponential.chunks_exact(shape[2]).zip(&expected_sum)
            .flat_map(|(row,&sum)|row.iter().map(move |value|value/sum)).collect();
        let mut traces=Vec::new();
        for (name,actual,expected) in [("maximum",maximum_values,expected_maximum),
            ("shifted",shifted_values,expected_shifted),("exponential",exponential_values,expected_exponential),
            ("sum",sum_values,expected_sum),("normalized",normalized,expected_normalized)]{
            let (index,error)=actual.iter().zip(&expected).enumerate().map(|(index,(&actual,&expected))|
                (index,(f64::from(actual)-expected).abs())).max_by(|a,b|a.1.total_cmp(&b.1)).unwrap();
            let summary=json!({"operator":name,"maximum_absolute_error":error,
                "index":index,"actual":actual[index],"expected":expected[index]});
            eprintln!("{}",json!({"kind":"captured_softmax_operator","summary":summary}));
            traces.push(json!({"summary":summary,"actual":actual,"expected":expected}));
        }
        std::fs::write(trace_path,serde_json::to_vec(&traces).unwrap()).unwrap();
    }
    assert!(healthy(&summary),"exact captured-logit softmax must match CPU f64 reference");
}
