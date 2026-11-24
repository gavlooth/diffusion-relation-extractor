use super::*;

fn labels()->Vec<String>{vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()]}
fn fact(query:usize,subject:(usize,usize),object:(usize,usize),relation:usize,probability:f32)->FinalFact{
    FinalFact{query,subject,object,relation,probability}
}

fn request()->ExtractionRequest<'static>{
    ExtractionRequest{source:"redfm",language:"en",limits:ExtractionLimits{max_slots:8,max_calls:4,deadline:None}}
}

#[test]
fn production_tokenizer_covers_are_monotone_and_can_overlap_cpu() {
    let tokenizer=SentencePieceTokenizer::from_model_bytes(include_bytes!("../../models/tokenizer/tokenizer.model")).unwrap();
    for text in ["ab","e\u{301}","\u{fb2a}","\u{344}","\u{f73}","a\u{301}\u{323}"] {
        let tokenized=TokenizedSource::new(&tokenizer,SourceText::new(text)).unwrap();
        let covers=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        assert!(covers.windows(2).all(|pair|pair[0].0<=pair[1].0&&pair[0].1<=pair[1].1),
            "production source preparation preserves monotone starts and ends: {text:?}: {covers:?}");
    }
}

/// Invalid pooled facts (EMPTY relation, a relation outside the schema, an empty or out-of-source
/// span) are refused; valid ones keep their exact bytes and their trajectory frequency.
#[test]
fn terminal_output_keeps_exact_bytes_and_refuses_invalid_facts_cpu(){
    let source=SourceText::new("Ada met Bob. Ada left.");
    let labels=labels();
    let valid=fact(3,(0,3),(8,11),1,0.75);
    assert!(terminal::valid_fact(&source,&valid,&labels,&[1,2],0));
    for invalid in [fact(0,(0,3),(8,11),0,0.5),fact(0,(0,3),(8,11),2,0.5),fact(0,(3,3),(8,11),1,0.5),fact(0,(0,3),(8,99),1,0.5)] {
        assert!(!terminal::valid_fact(&source,&invalid,&labels,&[1],0));
    }
    let inventory=terminal::inventory(vec![valid.clone(),fact(5,(13,16),(8,11),1,0.25)],OutputDiagnostics::default());
    let groups=vec![0,1,0];
    let (output,reports)=terminal::output("fixture",&source,&labels,&inventory,&groups,&[true,false],None).unwrap();
    assert_eq!(output.relations.len(),1);
    assert_eq!((output.relations[0].subject_span.start(),output.relations[0].subject_span.end()),(0,3));
    assert_eq!(output.relations[0].raw_score,Some(0.75));
    assert_eq!(reports.iter().map(|report|(report.query,report.emitted,report.fact_probability)).collect::<Vec<_>>(),
        vec![(3,true,0.75),(5,false,0.25)]);
    // Both mentions of group 0 are listed under the emitted fact's entity.
    let ada=output.entities.iter().find(|entity|entity.id==output.relations[0].subject_entity_id).unwrap();
    assert_eq!(ada.mentions.as_ref().unwrap().len(),2);
    verify_grounding(&output,&source).unwrap();
}

/// A tiny model of the fixture tokenizer with a small chain, one trajectory; on the GPU device
/// (the encoder's Lngram routing is a GPU kernel).
fn tiny_extractor()->Extractor {
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=1;
    let device=dre_core::gpu_device();
    let model=config.init(&device).unwrap();
    Extractor::new(config,model,tokenizer,device).unwrap()
}

/// The provided-entity mode runs adaptive calls end to end: every emitted endpoint is supplied.
#[test]
fn provided_and_proposed_modes_run_the_reverse_process_gpu(){
    let extractor=tiny_extractor();
    let text="Ada Lovelace worked with Charles Babbage in London.";
    let entities=vec![
        EntityMentions{id:"ada".into(),mentions:vec![SpanInput{start_byte:0,end_byte:12}]},
        EntityMentions{id:"charles".into(),mentions:vec![SpanInput{start_byte:25,end_byte:40}]},
        EntityMentions{id:"london".into(),mentions:vec![SpanInput{start_byte:44,end_byte:50}]}];
    let provided=extractor.extract("doc",text.as_bytes(),&entities,request()).unwrap();
    assert!(!provided.step_checks.is_empty());
    assert!(provided.step_checks.iter().all(|check|check.source_unchanged&&check.input_ids_unchanged));
    assert!(provided.output.source_text_unchanged);
    let supplied=entities.iter().flat_map(|entity|entity.mentions.iter().map(|span|(span.start_byte,span.end_byte))).collect::<BTreeSet<_>>();
    for relation in &provided.output.relations {
        for span in [relation.subject_span,relation.object_span] {assert!(supplied.contains(&(span.start(),span.end())));}
    }
    assert!(provided.output.entities.iter().all(|entity|entities.iter().any(|supplied|supplied.id==entity.id)));
    assert_eq!(provided.refinement.steps.len(),provided.step_checks.len());
    let last=provided.refinement.steps.last().unwrap();
    assert!(last.committed<=last.hidden+last.revealed,"refinement stays on materialized fields");
    let proposed=extractor.extract_mode("doc",text.as_bytes(),None,ExtractionMode::ProposedEntities,request()).unwrap();
    verify_grounding(&proposed.output,&SourceText::new(text)).unwrap();
}

/// Per-call wall time of a proposed-mode extraction with the tiny random model, random banks
/// standing in for the encoder; prints one JSON line per call (with the tensor operations the
/// fusion server registered and the blocks it ran) and a digest of everything the extraction
/// decided (timings left out), so two builds can be compared for equal outputs.
/// `DRE_SPEED_SENTENCES`, `DRE_SPEED_MAX_SLOTS`, `DRE_SPEED_MAX_CALLS`, `DRE_SPEED_TRAJECTORIES`
/// size the run; `DRE_SPEED_DEVICE=vulkan` runs on the GPU; `DRE_COMPONENT_PROFILE=1` adds
/// per-part timings and counts.
#[test]
#[ignore="speed measurement; run explicitly"]
fn extraction_speed_per_call_cpu(){
    use dre_core::profile::fusion_counts;
    let variable=|name:&str,default:usize|std::env::var(name).ok().map_or(default,|value|value.parse().unwrap());
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=variable("DRE_SPEED_TRAJECTORIES",1);
    let device=if std::env::var("DRE_SPEED_DEVICE").as_deref()==Ok("vulkan") {dre_core::gpu_device()} else {Device::cpu()};
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let schema=crate::schema_domain::schema_domain(&extractor.config,None).unwrap();
    let text=(0..variable("DRE_SPEED_SENTENCES",2))
        .map(|index|format!("Ada Lovelace {index} worked with Charles Babbage in London. "))
        .collect::<String>();
    let limits=ExtractionLimits{max_slots:variable("DRE_SPEED_MAX_SLOTS",8),max_calls:variable("DRE_SPEED_MAX_CALLS",4),deadline:None};
    let request=ExtractionRequest{source:"redfm",language:"en",limits};
    // `DRE_SPEED_RUNS` > 1 repeats the same extraction in one process: later runs meet every
    // shape already traced and compiled, which separates that cost from the steady state.
    for run in 0..variable("DRE_SPEED_RUNS",1) {
        let marks=std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        {
            let (device,marks)=(extractor.device.clone(),marks.clone());
            BEFORE_CALL.with(|hook|*hook.borrow_mut()=Some(Box::new(move |_|{
                device.sync().unwrap();
                marks.borrow_mut().push(fusion_counts());
            })));
        }
        STAND_IN_ENCODER.with(|cell|cell.set(true));
        extractor.device.seed(11);
        extractor.device.sync().unwrap();
        let (reads,first)=(dre_core::profile::host_readback_counts(),fusion_counts());
        let started=std::time::Instant::now();
        let proposed=extractor.extract_mode_with_schema_and_relations("doc",text.as_bytes(),None,ExtractionMode::ProposedEntities,
            None,schema.id(),&relations,request).unwrap();
        extractor.device.sync().unwrap();
        let total=started.elapsed().as_secs_f64();
        STAND_IN_ENCODER.with(|cell|cell.set(false));
        BEFORE_CALL.with(|hook|*hook.borrow_mut()=None);
        let (reads,fusion)=(dre_core::profile::host_readback_counts().since(reads),fusion_counts());
        let mut marks=marks.borrow().clone();marks.push(fusion);
        for (step,pair) in proposed.refinement.steps.iter().zip(marks.windows(2)) {
            let counts=pair[1].since(pair[0]);
            eprintln!("{}",serde_json::json!({"kind":"speed_call","run":run,"call":step.step,"preopening_slots":step.preopening_slots,
                "openings":step.openings,"slot_calls":step.slot_calls,"trajectories":step.trajectories,
                "remasked":step.remasked,"committed":step.committed,"candidates":step.candidates,
                "operations":counts.operations,"blocks":counts.blocks,"call_ms":step.call_ms,"readout_ms":step.readout_ms}));
        }
        let mut steps=proposed.refinement.steps.clone();
        for step in &mut steps {
            step.call_ms=0.0;step.readout_ms=0.0;
            for trace in &mut step.pressure {trace.elapsed_ms=0.0;}
        }
        let decided=serde_json::to_vec(&serde_json::json!({"steps":steps,"relations":proposed.output.relations,
            "readouts":proposed.step_readouts.iter().map(|readout|(&readout.facts,&readout.predictions)).collect::<Vec<_>>()})).unwrap();
        let counts=fusion.since(first);
        eprintln!("{}",serde_json::json!({"kind":"speed_total","run":run,"seconds":total,"calls":proposed.refinement.steps.len(),
            "bytes":text.len(),"tokens":proposed.input_ids.len(),"host_reads":reads.calls,"host_read_seconds":reads.seconds,
            "slot_calls":proposed.refinement.steps.iter().map(|step|step.slot_calls).sum::<u64>(),
            "operations":counts.operations,"blocks":counts.blocks,
            "call_ms":proposed.refinement.steps.iter().map(|step|step.call_ms).sum::<f64>(),
            "readout_ms":proposed.refinement.steps.iter().map(|step|step.readout_ms).sum::<f64>(),
            "digest":dre_text::source::sha256_hex(&sha256(&decided))}));
    }
}

/// The soft mask a state gets in extraction equals what training's first pass gives the same
/// state (production_triplet: `detached_step` at temperature 1, marginals of the state's evidence,
/// `soft_mask`), whatever the decoding temperature γ: γ acts on the draw, the scores and δ only.
/// The extraction side runs the recording path of a call with no re-masked field.
#[test]
fn extraction_soft_mask_is_the_training_first_pass_soft_mask_gpu(){
    let extractor=tiny_extractor();
    let source=SourceText::new("Ada Lovelace worked with Charles Babbage in London.");
    let schema=crate::schema_domain::schema_domain(&extractor.config,None).unwrap();
    let ontology=PreparedExtractionOntology::native(&extractor.config,schema.id()).unwrap();
    let relations=extractor.model.encode_relations(&extractor.tokenizer,ontology.definitions,&extractor.device).unwrap();
    let frame=extractor.document_frame(&source).unwrap();
    let SlotFrame{plan,context,domains,slots,reference}=extractor.slot_frame(&frame,&ontology,2).unwrap();
    let DocumentFrame{cache,..}=frame;
    let queries=2;
    let state=MaskedState::hidden(&plan,&domains,&reference,ontology.labels.len(),ontology.no_relation).unwrap();
    let step=|temperature:f32|extractor.model.denoiser.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,temperature).unwrap();
    let (decoding,first)=(step(0.1),step(1.0));
    // Training: the first pass's marginals of the state's own evidence.
    let condition=state.to_chain_evidence(first.call.documents());
    let training=first.soft_mask(&first.call.canonical_field_marginals(&condition,&reference).unwrap(),&reference);
    // Extraction: the γ call, the extraction form of the same state (nothing revealed), recorded
    // as a call that re-masks nothing.
    assert_eq!(condition,vec![ChainEvidence::hidden(queries)]);
    let evidence=ChainEvidence::hidden(queries);
    let held=state.held_rows(&decoding);
    let left_out=remasked_marginals(&decoding,&evidence,&[],&held,&decoding.call.documents()[0].slots,&reference).unwrap();
    assert!(left_out.is_empty());
    let mut recorded=state.clone();
    recorded.record_call(&decoding,&soft_mask_marginals(&decoding,&evidence,&reference).unwrap(),&left_out);
    let extraction=recorded.soft_mask().expect("a recorded call leaves a soft mask").clone();
    let gap=|a:Tensor<3>,b:Tensor<3>|f64::from((a-b).abs().max().into_scalar::<f32>());
    for (a,b) in [(extraction.relation.clone(),training.relation.clone()),(extraction.inactive.clone(),training.inactive.clone()),
        (extraction.entropy.clone(),training.entropy.clone())]
        .into_iter().chain((0..4).map(|field|(extraction.token[field].clone(),training.token[field].clone()))) {
        assert!(gap(a,b)<1e-5,"the extraction soft mask differs from the first pass's");
    }
    assert!(f64::from((extraction.byte-training.byte.clone()).abs().max().into_scalar::<f32>())<1e-5);
    // The comparison has power: the marginals at γ = 0.1 give another soft mask.
    let tempered=decoding.soft_mask(&decoding.call.canonical_field_marginals(&[ChainEvidence::hidden(queries)],&reference).unwrap(),&reference);
    assert!(gap(tempered.entropy,training.entropy)>1e-3);
}

thread_local! {
    /// Test-only: every call reveals by the schedule's random marks instead of confidence and δ.
    pub(super) static RANDOM_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: fixed random banks stand in for the encoder, whose CPU kernels take tens of minutes.
    pub(super) static STAND_IN_ENCODER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: run before each reverse call with its zero-based index (speed measurement).
    pub(super) static BEFORE_CALL: std::cell::RefCell<Option<Box<dyn FnMut(usize)>>> = const { std::cell::RefCell::new(None) };
}
/// Banks of the mapped encoder width for `tokens` positions of one row.
pub(super) fn stand_in_encoding(config:&RelationExtractorConfig,tokens:usize,device:&Device)->dre_encoder::EncoderOutput {
    let hidden=config.denoiser.hidden;
    let bank=||Tensor::<3>::random([1,tokens,hidden],burn::tensor::Distribution::Normal(0.0,0.02),device);
    dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:Tensor::zeros([1,16,4,hidden],device)}
}
/// The reveal by the schedule's random marks on this call's circuit (T15's random selection): the
/// same joint draw and width w_k, uniform random confidences for the hidden fields, every revealed
/// field kept (no re-masking), equal δ (no deferral), so w_k uniformly chosen hidden fields commit.
pub(super) struct RandomMarks<'a,'b>(pub(super) &'a mut ChainLaw<'b>);
impl CallLaw for RandomMarks<'_,'_> {
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String> {self.0.draw(condition)}
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue {self.0.value(draw,field)}
    fn scores(&mut self,_:&Condition,_:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])->Result<(Vec<f64>,Vec<f64>),String> {
        Ok((hidden.iter().map(|_|self.0.rng.random::<f64>()).collect(),vec![f64::INFINITY;revealed.len()]))
    }
    fn dependence(&mut self,_:&Condition,_:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String> {Ok(vec![0.0;candidates.len()])}
}

/// Decision 8's comparison on a real checkpoint (plan §A4 step 7; T15 measured total variation
/// 0.005 for random marks against 0.27 for confidence with δ ranking from the joint law of an exact
/// denoiser): the same documents, R trajectories each, revealed by confidence with held-row
/// re-masking and δ ranking (the extraction) and by the schedule's random marks. Both read the
/// final documents pooled over the trajectories. At matched volume V (per document the smaller of
/// the two emitted sizes) each keeps its V most frequent pooled facts; recall counts gold facts
/// recovered over every document, precision only over the exhaustively judged ones. Inputs:
/// DRE_REVEAL_BUNDLE, DRE_REVEAL_RECORDS, DRE_REVEAL_DOCUMENTS, DRE_REVEAL_TRUSTED_INVENTORY,
/// DRE_REVEAL_MAX_SLOTS and DRE_REVEAL_MAX_CALLS (explicit operational limits).
#[test]
#[ignore="reads a real bundle and prepared records (DRE_REVEAL_*) on the GPU"]
fn random_marks_against_confidence_and_dependence_at_matched_volume_gpu(){
    use std::io::BufRead;
    let variable=|name:&str|std::env::var(name).unwrap_or_else(|_|panic!("{name} names the measured input"));
    let extractor=Extractor::from_bundle(Path::new(&variable("DRE_REVEAL_BUNDLE"))).unwrap();
    let config=extractor.config.clone();
    let labels=crate::schema_domain::native_label_indices(&config.ontology).unwrap();
    let documents:usize=variable("DRE_REVEAL_DOCUMENTS").parse().unwrap();
    let file=std::fs::File::open(variable("DRE_REVEAL_RECORDS")).unwrap();
    let mut examples=std::io::BufReader::new(file).lines().map(|line|line.unwrap()).filter(|line|!line.trim().is_empty())
        .filter_map(|line|crate::train::production_data::prepare_example(serde_json::from_str(&line).unwrap(),&extractor.tokenizer,
            &labels,config.encoder.max_tokens).unwrap()).take(documents).collect::<Vec<_>>();
    let trusted=crate::train::production_data::TrustedFactInventory::load(
        Path::new(&variable("DRE_REVEAL_TRUSTED_INVENTORY")),&config.ontology).unwrap();
    for example in &mut examples {trusted.apply(example,crate::train::production_data::TrustedFactSplit::Scoring).unwrap();}
    let limits=ExtractionLimits{max_slots:variable("DRE_REVEAL_MAX_SLOTS").parse().unwrap(),
        max_calls:variable("DRE_REVEAL_MAX_CALLS").parse().unwrap(),deadline:None};
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&config.ontology.relations,&extractor.device).unwrap();
    let no_relation=config.no_relation_label();
    // [mode][document]: (exhaustive, gold triples, pooled facts by frequency with the gold triple each recovers, emitted size)
    let mut runs:[Vec<(bool,usize,Vec<(f64,Option<[usize;3]>,bool)>)>;2]=[Vec::new(),Vec::new()];
    // [mode][document]: emitted facts and distinct gold triples they recover, at the first and the last call.
    let mut readouts:[Vec<[(usize,usize);2]>;2]=[Vec::new(),Vec::new()];
    let mut per_call=[Vec::new(),Vec::new()];
    for example in &examples {
        let record=&example.record;
        let gold=example.gold.iter().filter(|g|g.label!=no_relation).map(|g|[g.subject,g.object,g.label]).collect::<BTreeSet<_>>();
        for (mode,marks) in [false,true].into_iter().enumerate() {
            RANDOM_MARKS.with(|cell|cell.set(marks));
            let extraction=extractor.extract_mode_with_schema_and_relations(&record.id,record.text.as_bytes(),None,
                ExtractionMode::ProposedEntities,None,&example.output_schema,&relations,
                ExtractionRequest{source:&record.source,language:&record.language,limits}).unwrap();
            RANDOM_MARKS.with(|cell|cell.set(false));
            let judge=|readout:&crate::extract::StepReadout|readout.facts.iter().map(|fact|{
                let label=crate::schema_domain::native_label_index(&config,&example.output_schema,&fact.predicate_id).unwrap();
                let recovered=fact.subject_span.zip(fact.object_span).and_then(|(s,o)|{
                    let subjects=crate::eval::modes::exact_entity_matches(record,std::iter::once((s.start(),s.end())));
                    let objects=crate::eval::modes::exact_entity_matches(record,std::iter::once((o.start(),o.end())));
                    subjects.iter().flat_map(|&s|objects.iter().map(move |&o|[s,o,label])).find(|triple|gold.contains(triple))
                });
                (fact.fact_probability,recovered,fact.emitted)
            }).collect::<Vec<_>>();
            let emitted=|facts:&[(f64,Option<[usize;3]>,bool)]|{
                let chosen=facts.iter().filter(|fact|fact.2).collect::<Vec<_>>();
                (chosen.len(),chosen.iter().filter_map(|fact|fact.1).collect::<BTreeSet<_>>().len())
            };
            let first=judge(extraction.step_readouts.first().expect("the first readout"));
            let mut facts=judge(extraction.step_readouts.last().expect("the final readout"));
            readouts[mode].push([emitted(&first),emitted(&facts)]);
            facts.sort_by(|a,b|b.0.total_cmp(&a.0));
            runs[mode].push((example.trusted_facts.is_some(),gold.len(),facts));
            let document=serde_json::json!({"id":record.id,"gold":gold.len(),"calls":extraction.refinement.report()});
            // Each document as it finishes, so a stopped run still reports the finished ones.
            let [first_call,last_call]=readouts[mode][readouts[mode].len()-1];
            let name=["confidence_and_dependence","random_marks"][mode];
            eprintln!("REVEAL_DOCUMENT {}",serde_json::json!({"mode":name,
                "emitted_recovered":{"first_call":first_call,"last_call":last_call},"document":document}));
            per_call[mode].push(document);
        }
    }
    let report=|mode:usize|{
        let (mut volume,mut recovered,mut gold_total,mut exhaustive_volume,mut exhaustive_recovered)=(0usize,0usize,0usize,0usize,0usize);
        let (mut emitted,mut emitted_recovered)=(0usize,0usize);
        for (index,(exhaustive,gold,facts)) in runs[mode].iter().enumerate() {
            let sizes=[0,1].map(|other|runs[other][index].2.iter().filter(|fact|fact.2).count());
            let v=sizes[0].min(sizes[1]);
            let found=|facts:&[(f64,Option<[usize;3]>,bool)]|facts.iter().filter_map(|fact|fact.1).collect::<BTreeSet<_>>().len();
            let top=found(&facts[..v.min(facts.len())]);
            volume+=v;recovered+=top;gold_total+=gold;
            if *exhaustive {exhaustive_volume+=v;exhaustive_recovered+=top;}
            let chosen=facts.iter().filter(|fact|fact.2).copied().collect::<Vec<_>>();
            emitted+=chosen.len();emitted_recovered+=found(&chosen);
        }
        let ratio=|n:usize,d:usize|if d==0 {0.0} else {n as f64/d as f64};
        let (recall,precision)=(ratio(recovered,gold_total),ratio(exhaustive_recovered,exhaustive_volume));
        let call=|index:usize|{
            let (mut emitted,mut recovered,mut exhaustive_emitted,mut exhaustive_recovered)=(0,0,0,0);
            for ((exhaustive,_,_),readout) in runs[mode].iter().zip(&readouts[mode]) {
                let (count,found)=readout[index];
                emitted+=count;recovered+=found;
                if *exhaustive {exhaustive_emitted+=count;exhaustive_recovered+=found;}
            }
            let (recall,precision)=(ratio(recovered,gold_total),ratio(exhaustive_recovered,exhaustive_emitted));
            serde_json::json!({"emitted":emitted,"gold_recovered":recovered,"recall":recall,"exhaustive_emitted":exhaustive_emitted,
                "exhaustive_precision":precision,"f1":if recall+precision>0.0 {2.0*recall*precision/(recall+precision)} else {0.0}})
        };
        serde_json::json!({"matched_volume":{"facts":volume,"gold_recovered":recovered,"recall":recall,
            "exhaustive_facts":exhaustive_volume,"exhaustive_gold_recovered":exhaustive_recovered,"exhaustive_precision":precision,
            "f1":if recall+precision>0.0 {2.0*recall*precision/(recall+precision)} else {0.0}},
            "emitted":{"facts":emitted,"gold_recovered":emitted_recovered,"recall":ratio(emitted_recovered,gold_total)},
            "first_call":call(0),"last_call":call(1),"gold_facts":gold_total,"per_document_calls":per_call[mode]})
    };
    let summary=serde_json::json!({"kind":"reveal_comparison","documents":examples.iter().map(|example|&example.record.id).collect::<Vec<_>>(),
        "trajectories":config.guidance.readout_trajectories,"decoding_temperature":config.guidance.decoding_temperature,
        "confidence_and_dependence":report(0),"random_marks":report(1),
        "semantics":"same checkpoint and documents; final documents pooled over the trajectories; matched volume per document = the smaller emitted size of the two; recall over every document, precision over the exhaustively judged documents only"});
    eprintln!("{summary}");
    assert_eq!(runs[0].len(),documents);
}
