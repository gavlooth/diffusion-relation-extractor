use super::*;

#[test]
fn h153_three_mention_bridge_respects_negative_edge() {
    let [a, b, c] = [(0, 3), (4, 7), (8, 11)];
    let cache = EntityLinkCache {
        probabilities: [((a, b), 0.95), ((a, c), 0.01), ((b, c), 0.70)].into(),
        ..Default::default()
    };
    let (groups, links) = Extractor::link_final(&[a, b, c], None, &cache, true).unwrap();
    assert_eq!(groups, [0, 0, 1]);
    assert_eq!(links, [(0, 1, 0.95), (0, 2, 0.01), (1, 2, 0.70)]);
    // At equal gains the earliest pair wins. The negative edge then stops a second merge.
    let tied = EntityLinkCache {
        probabilities: [((a, b), 0.75), ((a, c), 0.75), ((b, c), 0.00)].into(),
        ..Default::default()
    };
    assert_eq!(Extractor::link_final(&[a, b, c], None, &tied, false).unwrap().0, [0, 0, 1]);
    let span_input = |(start_byte, end_byte)| SpanInput { start_byte, end_byte };
    let supplied = [
        EntityMentions { id: "ac".into(), mentions: vec![span_input(a), span_input(c)] },
        EntityMentions { id: "b".into(), mentions: vec![span_input(b)] },
    ];
    let empty_cache = EntityLinkCache::default();
    assert_eq!(
        Extractor::link_final(&[a, b, c], Some(&supplied), &empty_cache, true).unwrap(),
        (vec![0, 1, 0], Vec::new()),
    );
}

#[test]
fn h153_induced_graph_legality_is_not_inherited_by_subsets() {
    use dre_relations::factor_constraints::{
        ConstraintRule, ConstraintSlot, EntityFacts, OntologyConstraints, Rule, Scope,
        SolverLimits, TypeProvenance,
    };
    let spans = [(0, 3), (4, 7), (8, 11)];
    let [a, b, c] = spans;
    let cache = EntityLinkCache {
        probabilities: [((a, b), 0.95), ((a, c), 0.70), ((b, c), 0.01)].into(),
        ..Default::default()
    };
    let labels = ["EMPTY", "toy:R", "toy:S", "toy:T"].map(str::to_owned);
    let solver = OntologyConstraints {
        version: 1,
        namespace: "toy".into(),
        rules: vec![ConstraintRule {
            id: "exclusive".into(),
            hard: true,
            source: "fixture".into(),
            exceptions: Vec::new(),
            rule: Rule::MutualExclusion {
                labels: vec![labels[1].clone(), labels[2].clone()],
                scope: Scope::DirectedPair,
            },
        }],
        candidates: Vec::new(),
        notes: Vec::new(),
    }.compile(&labels, 0).unwrap();
    let facts = [(0, 2, 1), (2, 0, 2), (0, 1, 3), (1, 2, 2)];
    let feasible = |members: &[usize]| {
        let active = members.iter().flat_map(|&i| [facts[i].0, facts[i].1]).collect::<BTreeSet<_>>();
        let local = active.iter().enumerate().map(|(i, &j)| (j, i)).collect::<BTreeMap<_, _>>();
        let selected_spans = active.iter().map(|&i| spans[i]).collect::<Vec<_>>();
        let (groups, _) = Extractor::link_final(&selected_spans, None, &cache, false)?;
        let entities = active.iter().map(|&i| EntityFacts {
            id: i.to_string(),
            canonical_id: None,
            types: Vec::new(),
            provenance: TypeProvenance::Unknown,
            types_complete: false,
        }).collect::<Vec<_>>();
        let slots = members.iter().map(|&i| ConstraintSlot {
            subject: local[&facts[i].0],
            object: local[&facts[i].1],
        }).collect::<Vec<_>>();
        let relations = members.iter().map(|&i| facts[i].2).collect::<Vec<_>>();
        solver.validate_assignments(&slots, &entities, &groups, &relations).map_err(ExtractError::Output)
    };
    assert!(!feasible(&[0, 1]).unwrap());
    assert!(feasible(&[0, 1, 2]).unwrap());
    assert!(!feasible(&[0, 1, 2, 3]).unwrap());
    let law = decision::SizeJoint::from_samples(&[vec![0, 1, 2, 3]], 4);
    let keys = vec![vec![0]; 4];
    let selected = selection::select(&law, &[true; 4], &keys, SolverLimits::default(), &feasible).unwrap();
    assert_eq!(selected.chosen, [true, true, true, false]);
    assert_eq!(selected.components[0].assignments, 16);
    let fallback = SolverLimits { max_component_slots: 0, ..SolverLimits::default() };
    let selected = selection::select(&law, &[true; 4], &keys, fallback, &feasible).unwrap();
    assert_eq!(selected.chosen, [true, false, true, false]);
    assert!(feasible(&[0, 2]).unwrap());
    assert_eq!(Extractor::link_final(&spans, None, &cache, true).unwrap().0, [0, 0, 1]);
}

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

#[test]
fn wave4b_gfm_disjoint_trajectories_keep_the_sampled_size_and_empty_tie() {
    let samples = (0..4).map(|row| vec![(2 * row, 0.25), (2 * row + 1, 0.25)]).collect::<Vec<_>>();
    let law = decision::SizeJoint::from_scored_samples(&samples, 8);
    assert_eq!(law.probability(0), 0.0625);
    assert_eq!(decision::decide(&law, &[true; 8]).chosen, [0, 1]);
    let samples = [vec![(0, 1.0)], vec![(1, 1.0)], vec![(2, 1.0)], vec![]];
    let law = decision::SizeJoint::from_scored_samples(&samples, 3);
    let best = decision::decide(&law, &[true; 3]);
    assert_eq!(law.empty, 0.25);
    assert_eq!(best.expected_f1, 0.25);
    assert!(best.chosen.is_empty());
}

#[test]
fn wave4b_linked_pool_collapses_aliases_before_counting_size() {
    let [a, b, alias_a] = [(0, 3), (8, 11), (13, 16)];
    let source = SourceText::new("Ada met Bob. Ada left.");
    let labels = labels();
    let cache = EntityLinkCache {
        probabilities: [((a, b), 0.01), ((a, alias_a), 0.99), ((b, alias_a), 0.01)].into(),
        ..Default::default()
    };
    let mentions = [a, b, alias_a];
    let (groups, _) = Extractor::link_final(&mentions, None, &cache, false).unwrap();
    let (pooled, law) = terminal::pool_linked(vec![
        vec![fact(0, a, b, 1, 0.25), fact(1, alias_a, b, 1, 0.5)],
        vec![fact(2, alias_a, b, 1, 0.25)],
    ], &mentions, &groups, OutputDiagnostics::default());
    assert_eq!(groups, [0, 1, 0]);
    assert_eq!(pooled.facts.len(), 1);
    assert_eq!(pooled.facts[0].query, 0);
    assert_eq!(pooled.facts[0].probability, 1.0);
    assert_eq!(law.joint, [vec![0.0, 0.375]]);
    assert_eq!(law.max_output_size, 1);

    // Terminal projection may merge representatives again after the legality trials.
    let chosen = terminal::inventory(vec![
        fact(0, a, b, 1, 1.0), fact(1, alias_a, b, 1, 0.5), fact(2, b, a, 1, 0.25),
        fact(3, a, b, 2, 0.25),
    ], OutputDiagnostics::default());
    let (output, reports) = terminal::output("fixture", &source, &labels, &chosen,
        &groups, &[true; 4], None).unwrap();
    assert_eq!(output.relations.len(), 3);
    assert_eq!(reports.iter().map(|report| report.emitted).collect::<Vec<_>>(), [true, false, true, true]);
    assert_eq!(output.relations[0].subject_span.start(), a.0);
    verify_grounding(&output, &source).unwrap();
}

#[test]
fn wave4b_gfm_score_matches_untempered_canonical_tuple_probability_cpu() {
    use dre_relations::chain_circuit::{ByteConditionals, ChainCircuitConfig, HeadOutputs};
    use dre_relations::pointer::SourcePointerDocument;

    let device = Device::cpu();
    let layout = DocumentLayout::one_document_per_row(&[2], 2);
    let plan = SlotPlan::queries(&layout, &[vec![1]]).unwrap();
    let context = SourcePointerContext::new(&plan, Tensor::zeros([1, 2, 1], &device), &[
        SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "abc",
            token_offsets: &[(0, 2), (1, 3)] },
    ], Tensor::zeros([1], &device)).unwrap();
    let reference = FieldReference::new(&plan, &context).unwrap();
    let (tokens, bytes) = (context.none + 1, context.byte_classes);
    let heads = HeadOutputs {
        relations: Tensor::zeros([3, 1], &device),
        no_relation: 0,
        relation_log_potential: Tensor::from_floats([[[0.0, 2.0, -0.5]]], &device),
        endpoint_log_potential: std::array::from_fn(|_| Tensor::zeros([1, 1, tokens], &device)),
        byte_conditionals: ByteConditionals {
            queries: Tensor::zeros([4, 1, bytes], &device),
            source: Tensor::zeros([1, tokens, bytes], &device),
        },
        initial_log_gates: Tensor::zeros([1, 1, 1], &device),
        transition_log_gates: Tensor::zeros([1, 1, 1, 1], &device),
        virtual_evidence: None,
    };
    let circuit = ChainCircuitConfig::new(1).with_states(1).with_gate_groups(1).init(&device);
    let call = circuit.call(&context, &heads, 0.4);
    let canonical = |raw| reference.boundary_index(0, raw).unwrap();
    let values = [[1, canonical(1), canonical(2), canonical(0), canonical(3)]];
    let mut condition = ChainEvidence::hidden(1);
    let aliases = |raw| reference.aliases(0, canonical(raw));
    assert_eq!(aliases(1).len(), 2);
    condition.supplied_endpoint_mentions = Some(vec![[aliases(1)[1], aliases(2)[0]],
        [aliases(0)[0], aliases(3)[0]]]);
    let mut target = ChainEvidence::hidden(1);
    target.fields[0][RELATION] = FieldEvidence::Values(vec![1]);
    for (field, &value) in values[0].iter().enumerate().skip(1) {
        target.fields[0][field] = FieldEvidence::EndpointValues(reference.aliases(0, value).to_vec());
    }
    let expected = call.untempered().event_nll(&[target], std::slice::from_ref(&condition))
        .neg().exp().to_data().try_to_vec_as::<f32>().unwrap()[0];
    let actual = decision::score_draws(&call, &[condition], &[(0, &values)], &reference, 0).unwrap();
    assert!(expected > 0.0 && expected < 1.0);
    assert_eq!(actual[0].0, 0);
    assert!((actual[0].1[0] - expected).abs() < 3e-6);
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

/// Per-call wall time of a proposed-mode extraction of `DRE_SPEED_DOCUMENTS` documents (default
/// one) in one batch with the tiny random model, stand-in banks for the encoder; prints one JSON
/// line per call (the tensor operations the fusion server registered and the blocks it ran, the
/// documents' summed statistics) and per document a digest of everything it decided (timings left
/// out), so two builds can be compared for equal outputs. Document d differs from document 0 only
/// in its city name. `DRE_SPEED_SENTENCES`, `DRE_SPEED_MAX_SLOTS`, `DRE_SPEED_MAX_CALLS`,
/// `DRE_SPEED_TRAJECTORIES` size the run; `DRE_SPEED_DEVICE=vulkan` runs on the GPU;
/// `DRE_COMPONENT_PROFILE=1` adds per-part timings and counts; `DRE_SPEED_DECIDED=FILE` writes
/// each document's digested decisions to FILE.RUN.DOCUMENT (a comparison at f32 tolerance).
#[test]
#[ignore="speed measurement; run explicitly"]
fn extraction_speed_per_call_cpu(){
    use dre_core::profile::fusion_counts;
    let variable=|name:&str,default:usize|std::env::var(name).ok().map_or(default,|value|value.parse().unwrap());
    // `DRE_SPEED_BUNDLE=DIR`: the bundle's model and tokenizer on the GPU (production sizes).
    let mut extractor=if let Ok(bundle)=std::env::var("DRE_SPEED_BUNDLE") {Extractor::from_bundle(Path::new(&bundle)).unwrap()} else {
        let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
            tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
        config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
        let device=if std::env::var("DRE_SPEED_DEVICE").as_deref()==Ok("vulkan") {dre_core::gpu_device()} else {Device::cpu()};
        device.seed(7);
        let model=config.init(&device).unwrap();
        Extractor::new(config,model,tokenizer,device).unwrap()
    };
    extractor.config.guidance.readout_trajectories=variable("DRE_SPEED_TRAJECTORIES",1);
    let relations=Tensor::<2>::random([extractor.config.ontology.labels.len(),extractor.config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&extractor.device);
    // `DRE_SPEED_SCHEMA`: the output schema (a bundle has no default; the eval path uses the record's).
    let schema=crate::schema_domain::schema_domain(&extractor.config,std::env::var("DRE_SPEED_SCHEMA").ok().as_deref()).unwrap();
    const CITIES:[&str;8]=["London","Paris","Berlin","Vienna","Madrid","Prague","Dublin","Oslo"];
    let count=variable("DRE_SPEED_DOCUMENTS",1);
    let texts=(0..count).map(|document|(0..variable("DRE_SPEED_SENTENCES",2))
        .map(|index|format!("Ada Lovelace {index} worked with Charles Babbage in {}. ",CITIES[document%CITIES.len()]))
        .collect::<String>()).collect::<Vec<_>>();
    let ids=(0..count).map(|document|format!("doc{document}")).collect::<Vec<_>>();
    let limits=ExtractionLimits{max_slots:variable("DRE_SPEED_MAX_SLOTS",8),max_calls:variable("DRE_SPEED_MAX_CALLS",4),deadline:None};
    let documents=texts.iter().zip(&ids).map(|(text,id)|DocumentRequest{id,raw:text.as_bytes(),provided:None,
        mode:ExtractionMode::ProposedEntities,facts:None,request:ExtractionRequest{source:"redfm",language:"en",limits},gold:None})
        .collect::<Vec<_>>();
    let ontologies=(0..count).map(|_|PreparedExtractionOntology::native(&extractor.config,schema.id()).unwrap()).collect::<Vec<_>>();
    // `DRE_SPEED_RUNS` > 1 repeats the same extraction in one process: later runs meet every
    // shape already traced and compiled, which separates that cost from the steady state.
    for run in 0..variable("DRE_SPEED_RUNS",1) {
        let marks=std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        {
            let (device,marks)=(extractor.device.clone(),marks.clone());
            let mut last=std::time::Instant::now();
            BEFORE_CALL.with(|hook|*hook.borrow_mut()=Some(Box::new(move |call|{
                device.sync().unwrap();
                let now=fusion_counts();
                // Live, so a stopped run still shows the calls it finished.
                eprintln!("{}",serde_json::json!({"kind":"speed_mark","call":call,"seconds_since_previous":last.elapsed().as_secs_f64(),
                    "operations_since_previous":marks.borrow().last().map(|previous:&dre_core::profile::FusionCounts|now.since(*previous).operations)}));
                last=std::time::Instant::now();
                marks.borrow_mut().push(now);
            })));
        }
        // The call's shape, live: slots per chain document, program slots (a slot any document
        // has supplied mentions or excluded tuples at), alias entries and points, re-masked rows
        // per field, and the groups all held rows are taken in as one-slot documents (chunks of
        // 2^26/S² rows, padded to a power of two).
        let states=extractor.config.denoiser.circuit_states;
        CALL_SHAPE.with(|hook|*hook.borrow_mut()=Some(Box::new(move |evidence,remasked|{
            let slots=evidence.iter().map(|evidence|evidence.fields.len()).collect::<Vec<_>>();
            let program=(0..slots.iter().copied().max().unwrap_or(0)).filter(|&slot|evidence.iter().any(|evidence|slot<evidence.fields.len()
                &&(evidence.supplied_endpoint_mentions.is_some()||evidence.absent_at(slot).next().is_some()))).count();
            let aliases=evidence.iter().flat_map(|evidence|evidence.fields.iter().flatten())
                .filter_map(|field|match field {FieldEvidence::EndpointValues(points)=>Some(points.len()),_=>None}).collect::<Vec<_>>();
            let per_field=(0..CHAIN_FIELDS).map(|field|remasked.iter().flatten().filter(|at|at.field==field).count()).collect::<Vec<_>>();
            let cap=((1usize<<26)/(states*states)).max(1);let cap=1<<cap.ilog2();
            let rows=per_field.iter().sum::<usize>();
            let groups=(0..rows).step_by(cap).map(|start|(rows-start).min(cap).next_power_of_two()).collect::<Vec<_>>();
            eprintln!("{}",serde_json::json!({"kind":"speed_shape","slots":slots,"program_slots":program,"alias_entries":aliases.len(),
                "alias_points":aliases.iter().sum::<usize>(),"remasked_per_field":per_field,"held_row_groups":groups}));
        })));
        STAND_IN_ENCODER.with(|cell|cell.set(true));
        extractor.device.sync().unwrap();
        let (reads,first)=(dre_core::profile::host_readback_counts(),fusion_counts());
        let started=std::time::Instant::now();
        let extractions=extractor.extract_documents(&documents,&ontologies,&relations).into_iter()
            .map(|result|result.unwrap().0).collect::<Vec<_>>();
        extractor.device.sync().unwrap();
        let total=started.elapsed().as_secs_f64();
        STAND_IN_ENCODER.with(|cell|cell.set(false));
        BEFORE_CALL.with(|hook|*hook.borrow_mut()=None);CALL_SHAPE.with(|hook|*hook.borrow_mut()=None);
        let (reads,fusion)=(dre_core::profile::host_readback_counts().since(reads),fusion_counts());
        let mut marks=marks.borrow().clone();marks.push(fusion);
        for (call,pair) in marks.windows(2).enumerate() {
            let counts=pair[1].since(pair[0]);
            let steps=extractions.iter().filter_map(|extraction|extraction.refinement.steps.get(call)).collect::<Vec<_>>();
            let sum=|value:fn(&StepStatistics)->u64|steps.iter().map(|step|value(step)).sum::<u64>();
            eprintln!("{}",serde_json::json!({"kind":"speed_call","run":run,"call":call+1,"documents":steps.len(),
                "preopening_slots":sum(|step|step.preopening_slots),"openings":sum(|step|step.openings),
                "slot_calls":sum(|step|step.slot_calls),"trajectories":sum(|step|step.trajectories),
                "remasked":sum(|step|step.remasked),"committed":sum(|step|step.committed),"candidates":sum(|step|step.candidates),
                "operations":counts.operations,"blocks":counts.blocks,
                "call_ms":steps.first().map_or(0.0,|step|step.call_ms),"readout_ms":steps.iter().map(|step|step.readout_ms).sum::<f64>()}));
        }
        let digests=extractions.iter().enumerate().map(|(document,extraction)|{
            let mut steps=extraction.refinement.steps.clone();
            for step in &mut steps {
                step.call_ms=0.0;step.readout_ms=0.0;
                for trace in &mut step.pressure {trace.elapsed_ms=0.0;}
            }
            let decided=serde_json::to_vec(&serde_json::json!({"steps":steps,"relations":extraction.output.relations,
                "readouts":extraction.step_readouts.iter().map(|readout|(&readout.facts,&readout.predictions)).collect::<Vec<_>>()})).unwrap();
            if let Ok(path)=std::env::var("DRE_SPEED_DECIDED") {std::fs::write(format!("{path}.{run}.{document}"),&decided).unwrap();}
            dre_text::source::sha256_hex(&sha256(&decided))
        }).collect::<Vec<_>>();
        let counts=fusion.since(first);
        let all_steps=||extractions.iter().flat_map(|extraction|&extraction.refinement.steps);
        eprintln!("{}",serde_json::json!({"kind":"speed_total","run":run,"seconds":total,"documents":count,
            "trajectories":extractor.config.guidance.readout_trajectories,"calls":marks.len()-1,
            "bytes":texts.iter().map(String::len).collect::<Vec<_>>(),
            "tokens":extractions.iter().map(|extraction|extraction.input_ids.len()).collect::<Vec<_>>(),
            "host_reads":reads.calls,"host_read_seconds":reads.seconds,
            "slot_calls":all_steps().map(|step|step.slot_calls).sum::<u64>(),
            "operations":counts.operations,"blocks":counts.blocks,
            "readout_ms":all_steps().map(|step|step.readout_ms).sum::<f64>(),"digests":digests}));
    }
}

/// Every timing in a report set to zero.
fn untimed(value:&mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map)=>for (key,value) in map.iter_mut() {
            if key.ends_with("_ms")||key=="seconds" {*value=serde_json::json!(0);} else {untimed(value);}
        },
        serde_json::Value::Array(values)=>values.iter_mut().for_each(untimed),
        _=>{},
    }
}
/// An extraction's report with every timing set to zero.
fn report(extraction:&Extraction)->serde_json::Value {
    let mut value=serde_json::json!({"output":extraction.output,"slots":extraction.slots,"step_checks":extraction.step_checks,
        "refinement":extraction.refinement,"step_readouts":extraction.step_readouts,"settled":extraction.settled_readout,
        "termination":extraction.termination,"output_diagnostics":extraction.output_diagnostics,"input_ids":extraction.input_ids});
    untimed(&mut value);value
}
/// The decisions of a report: every value but its real numbers.
fn decision_digest(report:&serde_json::Value)->String {
    fn decisions(value:&serde_json::Value)->serde_json::Value {
        match value {
            serde_json::Value::Object(map)=>map.iter().map(|(key,value)|(key.clone(),decisions(value))).collect::<serde_json::Map<_,_>>().into(),
            serde_json::Value::Array(values)=>values.iter().map(decisions).collect(),
            serde_json::Value::Number(number) if number.is_f64()=>serde_json::Value::Null,
            other=>other.clone(),
        }
    }
    dre_text::source::sha256_hex(&sha256(&serde_json::to_vec(&decisions(report)).unwrap()))
}
/// Two reports with the same decisions and real numbers equal at f32 tolerance.
fn assert_reports_close(a:&serde_json::Value,b:&serde_json::Value,path:&str) {
    use serde_json::Value;
    match (a,b) {
        (Value::Object(a),Value::Object(b))=>{
            assert_eq!(a.keys().collect::<Vec<_>>(),b.keys().collect::<Vec<_>>(),"{path}");
            for (key,value) in a {assert_reports_close(value,&b[key],&format!("{path}.{key}"));}
        },
        (Value::Array(a),Value::Array(b))=>{
            assert_eq!(a.len(),b.len(),"{path}");
            for (index,(a,b)) in a.iter().zip(b).enumerate() {assert_reports_close(a,b,&format!("{path}[{index}]"));}
        },
        (Value::Number(x),Value::Number(y)) if x.is_f64()||y.is_f64()=>{
            let (x,y)=(x.as_f64().unwrap(),y.as_f64().unwrap());
            assert!((x-y).abs()<=1e-5*x.abs().max(y.abs()).max(1.0),"{path}: {x} against {y}");
        },
        _=>assert_eq!(a,b,"{path}"),
    }
}

/// Documents extracted together equal each document extracted alone: three different documents,
/// two trajectories each, as one batch (six rows of every call) against each document as a batch
/// of one, on the CPU with stand-in banks. One document reaches its call cap while the others
/// continue (its rows stay in the batch unread), one meets the slot ceiling (capacity) and one is
/// in provided mode. Decision digests are identical and every report row agrees at f32 tolerance.
#[test]
fn batched_documents_equal_each_document_alone_cpu(){
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=2;
    // In this untrained model the δ of one slot's fields agree to about 1e-7, so the lowest-δ
    // choice would rest on f32 rounding, which differs between batch shapes; above every δ the
    // threshold commits all candidates and no decision rests on a near tie.
    config.guidance.dependence_threshold=1e3;
    let device=Device::cpu();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let schema=crate::schema_domain::schema_domain(&extractor.config,None).unwrap();
    let texts=["Ada Lovelace worked with Charles Babbage in London.",
        "Marie Curie met Pierre Curie in Paris.",
        "Alan Turing studied in Cambridge. Turing then moved to Manchester."];
    let entities=vec![
        EntityMentions{id:"marie".into(),mentions:vec![SpanInput{start_byte:0,end_byte:11}]},
        EntityMentions{id:"pierre".into(),mentions:vec![SpanInput{start_byte:16,end_byte:28}]},
        EntityMentions{id:"paris".into(),mentions:vec![SpanInput{start_byte:32,end_byte:37}]}];
    // Early call cap; slot ceiling of one; neither.
    let limits=[(3,2),(1,3),(3,3)].map(|(max_slots,max_calls)|ExtractionLimits{max_slots,max_calls,deadline:None});
    let ids=["early","capacity","open"];
    let documents=(0..3).map(|index|DocumentRequest{id:ids[index],raw:texts[index].as_bytes(),
        provided:(index==1).then_some(entities.as_slice()),
        mode:if index==1 {ExtractionMode::ProvidedEntities} else {ExtractionMode::ProposedEntities},facts:None,
        request:ExtractionRequest{source:"redfm",language:"en",limits:limits[index]},gold:None}).collect::<Vec<_>>();
    let ontologies=(0..3).map(|_|PreparedExtractionOntology::native(&extractor.config,schema.id()).unwrap()).collect::<Vec<_>>();
    STAND_IN_ENCODER.with(|cell|cell.set(true));
    let together=extractor.extract_documents(&documents,&ontologies,&relations).into_iter()
        .map(|result|result.unwrap().0).collect::<Vec<_>>();
    let alone=(0..3).map(|index|extractor.extract_documents(&documents[index..index+1],&ontologies[index..index+1],&relations)
        .pop().unwrap().unwrap().0).collect::<Vec<_>>();
    STAND_IN_ENCODER.with(|cell|cell.set(false));
    let calls=together.iter().map(|extraction|extraction.refinement.steps.len()).collect::<Vec<_>>();
    assert_eq!(together[0].termination,ExtractionExit::CallCap);
    assert!(calls[0]<calls[1].max(calls[2]),"the call-capped document stops while the batch continues: {calls:?}");
    assert_eq!(together[1].termination,ExtractionExit::Capacity);
    for (index,(together,alone)) in together.iter().zip(&alone).enumerate() {
        let (together,alone)=(report(together),report(alone));
        assert_eq!(decision_digest(&together),decision_digest(&alone),"document {index}: decisions");
        assert_reports_close(&together,&alone,&format!("document {index}"));
    }
}

/// The refinement call on its listed documents (`ChainCall::documents_subset`) extracts what the
/// whole call it replaced did (`EVERY_DOCUMENT`): three documents, two trajectories each, as one
/// batch, one reaching its call cap while the others continue and one at the slot ceiling, so
/// stopped rows sit unlisted beside listed ones. Same seeds: identical decisions (every draw), and
/// every report row at 1e-5.
fn listed_documents_extraction_equals_the_whole_call(device:Device,compare_stopped_rows:bool){
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=2;
    // Above every δ of this untrained model: no decision rests on a near tie (as the batched test).
    config.guidance.dependence_threshold=1e3;
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let schema=crate::schema_domain::schema_domain(&extractor.config,None).unwrap();
    let texts=["Ada Lovelace worked with Charles Babbage in London.",
        "Marie Curie met Pierre Curie in Paris.",
        "Alan Turing studied in Cambridge. Turing then moved to Manchester."];
    let limits=[(3,2),(1,3),(3,4)].map(|(max_slots,max_calls)|ExtractionLimits{max_slots,max_calls,deadline:None});
    let ids=["early","capacity","open"];
    let documents=(0..3).map(|index|DocumentRequest{id:ids[index],raw:texts[index].as_bytes(),provided:None,
        mode:ExtractionMode::ProposedEntities,facts:None,
        request:ExtractionRequest{source:"redfm",language:"en",limits:limits[index]},gold:None}).collect::<Vec<_>>();
    let ontologies=(0..3).map(|_|PreparedExtractionOntology::native(&extractor.config,schema.id()).unwrap()).collect::<Vec<_>>();
    STAND_IN_ENCODER.with(|cell|cell.set(true));
    let run=|every:bool|{
        crate::extract::EVERY_DOCUMENT.with(|cell|cell.set(every&&!compare_stopped_rows));
        crate::extract::KEEP_STOPPED_ROWS.with(|cell|cell.set(every&&compare_stopped_rows));
        let extractions=extractor.extract_documents(&documents,&ontologies,&relations).into_iter()
            .map(|result|result.unwrap().0).collect::<Vec<_>>();
        crate::extract::EVERY_DOCUMENT.with(|cell|cell.set(false));
        crate::extract::KEEP_STOPPED_ROWS.with(|cell|cell.set(false));
        extractions
    };
    let (whole,listed)=(run(true),run(false));
    STAND_IN_ENCODER.with(|cell|cell.set(false));
    let calls=whole.iter().map(|extraction|extraction.refinement.steps.len()).collect::<Vec<_>>();
    assert!(calls[0]<calls[1].max(calls[2]),"a document stops while the batch continues: {calls:?}");
    for (index,(whole,listed)) in whole.iter().zip(&listed).enumerate() {
        let (whole,listed)=(report(whole),report(listed));
        assert_eq!(decision_digest(&whole),decision_digest(&listed),"document {index}: decisions");
        assert_reports_close(&whole,&listed,&format!("document {index}"));
    }
}

#[test]
fn listed_documents_extraction_equals_the_whole_call_cpu(){listed_documents_extraction_equals_the_whole_call(Device::cpu(),false);}

#[test]
fn listed_documents_extraction_equals_the_whole_call_gpu(){listed_documents_extraction_equals_the_whole_call(dre_core::gpu_device(),false);}

#[test]
fn wave4b_compacted_trajectories_keep_the_same_draws_and_readouts_cpu(){
    listed_documents_extraction_equals_the_whole_call(Device::cpu(),true);
}

/// H099: eval_modes' `--gold-likelihood off` changes nothing but the gold block. One labelled
/// document on a tiny CPU model (stand-in banks), extracted in one batch with the gold measurement
/// on and off: the extractions have the same decisions and numbers; the rows eval_modes builds
/// from them (document row, one-document report, loss stages) are the same once the gold keys are
/// omitted; omission leaves no gold key; the run with the measurement on has a finite fixed-target
/// log probability and the run without it has none (null, never a number).
#[test]
fn gold_likelihood_off_changes_only_the_gold_block_cpu(){
    use serde_json::Value;
    let (example,mut config)=crate::train::production_loop::exp004_tests::example();
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=2;
    config.guidance.dependence_threshold=1e3;
    let device=Device::cpu();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let mut extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    // As eval_modes: the loss-stage rows read the captured candidate pool.
    extractor.capture_diagnostics=true;
    let request=[ExampleRequest{example:&example,provided:None,mode:ExtractionMode::ProposedEntities,facts:None,
        limits:ExtractionLimits{max_slots:4,max_calls:4,deadline:None}}];
    STAND_IN_ENCODER.with(|cell|cell.set(true));
    let [on,off]=[true,false].map(|measure|extractor.extract_examples(&request,&relations,measure).pop().unwrap().unwrap());
    STAND_IN_ENCODER.with(|cell|cell.set(false));
    let (on_report,off_report)=(report(&on.0),report(&off.0));
    assert_eq!(decision_digest(&on_report),decision_digest(&off_report),"decisions");
    assert_reports_close(&on_report,&off_report,"extraction");
    assert!(on.1.as_ref().is_some_and(|likelihood|!likelihood.calls.is_empty()),"the measurement ran");
    assert!(off.1.is_none(),"no measurement");
    let rows=|(extraction,likelihood):(Extraction,Option<_>)|{
        let mut value=crate::eval::modes::document_reports(&example,&extraction,&extractor.config,likelihood);untimed(&mut value);value
    };
    let (mut on_rows,mut off_rows)=(rows(on),rows(off));
    fn values<'a>(value:&'a Value,key:&str,found:&mut Vec<&'a Value>){
        match value {
            Value::Object(map)=>for (name,inner) in map {if name==key {found.push(inner);} values(inner,key,found);},
            Value::Array(items)=>items.iter().for_each(|inner|values(inner,key,found)),
            _=>{},
        }
    }
    let find=|value:&Value,key:&str|{let mut found=Vec::new();values(value,key,&mut found);found.into_iter().cloned().collect::<Vec<_>>()};
    assert!(find(&on_rows,"fixed_target_gold_log_p").iter().any(|value|value.as_f64().is_some_and(f64::is_finite)),"measured on");
    let unmeasured=find(&off_rows,"fixed_target_gold_log_p");
    assert!(!unmeasured.is_empty()&&unmeasured.iter().all(|value|!value.is_number()),"no number without the measurement: {unmeasured:?}");
    crate::eval::modes::omit_gold_likelihood(&mut on_rows);crate::eval::modes::omit_gold_likelihood(&mut off_rows);
    for key in ["fixed_target_gold_log_p","rematched_gold_log_p","cost_matched_gold_log_p","cost_matched_log_p_sum","labelled_log_p_sum","gold_likelihood","fixed_hidden_relation_probe","fixed_target_gold_log_p_ci95"] {
        assert!(find(&on_rows,key).is_empty(),"{key} omitted");
    }
    assert_eq!(decision_digest(&on_rows),decision_digest(&off_rows),"report decisions");
    assert_reports_close(&on_rows,&off_rows,"report");
}

/// The gold measurement's slot queries (`ChainCall::slot_queries`, every query of a call
/// together) equal the same measurement one query at a time on the whole circuit
/// (`production_gold_likelihood::tests::one_at_a_time`: an event NLL per alias, a marginal per
/// reveal point). One labelled document whose facts have several mentions (so several aliases),
/// a tiny CPU model, two trajectories, extracted with each measurement: the extractions are the
/// same, and every gold number (per call and fact the fixed-target, re-matched and decoding log
/// probabilities, slots, EMPTY probabilities, reveal curves; per call the assigned counts, sums
/// and moved targets; the growth-free calls) and the document's D9 report rows agree at 1e-5.
#[test]
fn gold_measurement_equals_one_query_at_a_time_cpu(){
    use crate::train::production_loop::gold_likelihood::tests::ONE_AT_A_TIME;
    let text="Alice founded Acme in Paris. Alice left Acme. Bob joined Acme in Paris.";
    let mention=|start:usize,end:usize|serde_json::json!({"start":start,"end":end,"text":&text[start..end]});
    let record:crate::data::Record=serde_json::from_value(serde_json::json!({"id":"gold-queries","text":text,
        "entities":[{"id":0,"mentions":[mention(0,5),mention(29,34)],"entity_type":"PER","source_id":null},
            {"id":1,"mentions":[mention(14,18),mention(40,44),mention(57,61)],"entity_type":"ORG","source_id":null},
            {"id":2,"mentions":[mention(22,27),mention(65,70)],"entity_type":"LOC","source_id":null},
            {"id":3,"mentions":[mention(46,49)],"entity_type":"PER","source_id":null}],
        "relations":[{"subject":0,"object":1,"label":"redocred:founded","evidence":[],"evidence_granularity":null,"metadata":null},
            {"subject":3,"object":1,"label":"redocred:joined","evidence":[],"evidence_granularity":null,"metadata":null},
            {"subject":1,"object":2,"label":"redocred:located","evidence":[],"evidence_granularity":null,"metadata":null}],
        "language":"en","source":"redocred","split":"train","licence":"fixture","annotation_quality":"human",
        "text_origin":"released_raw_text","source_id":null,"source_title":null,"converter_version":"gold-queries-test"})).unwrap();
    let (files,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let definition=|id:&str,name:&str|crate::ontology::RelationDefinition::new(id.into(),name.into(),format!("The subject {name} the object."));
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        crate::config::OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:founded".into(),"redocred:joined".into(),"redocred:located".into()],
            "NO_RELATION".into(),vec![crate::ontology::empty_definition(),definition("redocred:founded","founded"),
                definition("redocred:joined","joined"),definition("redocred:located","is located in")]));
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let mut longer=record.clone();
    longer.id.push_str("-longer");
    longer.text.push_str(" The people mentioned above later met in the city where Alice grew up.");
    let longer=crate::train::production_data::prepare_example(longer,&tokenizer,&labels,4096).unwrap().unwrap();
    let example=crate::train::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap();
    assert!(example.tokenized.len()<longer.tokenized.len());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=2;
    config.guidance.dependence_threshold=1e3;
    let device=Device::cpu();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let mut extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    extractor.capture_diagnostics=true;
    // The reported document begins in a nonzero row with padding from the longer document.
    let request=[ExampleRequest{example:&longer,provided:None,mode:ExtractionMode::ProposedEntities,facts:None,
        limits:ExtractionLimits{max_slots:1,max_calls:1,deadline:None}},
        ExampleRequest{example:&example,provided:None,mode:ExtractionMode::ProposedEntities,facts:None,
        limits:ExtractionLimits{max_slots:4,max_calls:6,deadline:None}}];
    STAND_IN_ENCODER.with(|cell|cell.set(true));
    let [batched,reference]=[false,true].map(|one|{
        ONE_AT_A_TIME.with(|cell|cell.set(one));
        let result=extractor.extract_examples(&request,&relations,true).pop().unwrap().unwrap();
        ONE_AT_A_TIME.with(|cell|cell.set(false));
        result
    });
    STAND_IN_ENCODER.with(|cell|cell.set(false));
    let (a,b)=(report(&batched.0),report(&reference.0));
    assert_eq!(decision_digest(&a),decision_digest(&b),"decisions");
    let gold=|likelihood:&Option<crate::train::production_loop::gold_likelihood::DocumentGoldLikelihood>|{
        let mut value=serde_json::to_value(likelihood.as_ref().expect("the measurement ran")).unwrap();untimed(&mut value);value
    };
    let (gold_batched,gold_reference)=(gold(&batched.1),gold(&reference.1));
    let likelihood=batched.1.as_ref().unwrap();
    let calls=likelihood.calls.iter().chain(&likelihood.settled_calls).collect::<Vec<_>>();
    let targets=calls.iter().flat_map(|call|&call.targets).collect::<Vec<_>>();
    // The largest difference of a real number between the two measurements, relative above one.
    fn largest_gap(a:&serde_json::Value,b:&serde_json::Value)->f64 {
        use serde_json::Value;
        match (a,b) {
            (Value::Object(a),Value::Object(b))=>a.iter().filter_map(|(key,value)|b.get(key).map(|other|largest_gap(value,other))).fold(0.0,f64::max),
            (Value::Array(a),Value::Array(b))=>a.iter().zip(b).map(|(a,b)|largest_gap(a,b)).fold(0.0,f64::max),
            (Value::Number(x),Value::Number(y))=>{let (x,y)=(x.as_f64().unwrap(),y.as_f64().unwrap());(x-y).abs()/x.abs().max(y.abs()).max(1.0)},
            _=>0.0,
        }
    }
    eprintln!("{}",serde_json::json!({"kind":"gold_equality","calls":likelihood.calls.len(),"settled_calls":likelihood.settled_calls.len(),
        "largest_gap":largest_gap(&gold_batched,&gold_reference),
        "targets":targets.len(),"fixed":targets.iter().filter(|t|t.fixed.is_some()).count(),
        "rematched":targets.iter().filter(|t|t.rematched.is_some()).count(),
        "cost_matched":targets.iter().filter(|t|t.cost_matched.is_some()).count(),
        "moved":calls.iter().map(|call|call.rematched_moved_targets).sum::<usize>(),
        "reveals":targets.iter().filter(|t|t.relation_reveal.is_some()).count(),
        "facts":likelihood.labelled_facts}));
    assert!(targets.iter().any(|target|target.fixed.as_ref().is_some_and(|score|score.log_p.is_finite())),"a finite fixed-target score");
    assert!(targets.iter().any(|target|target.cost_matched.is_some()),"the cost-matched score beside the re-matched one");
    assert!(likelihood.calls.first().is_some_and(|call|call.rematched_moved_targets==0),"the first frame's placement is the fixed one");
    assert!(targets.iter().any(|target|target.relation_reveal.is_some()),"a reveal curve");
    assert!(calls.iter().all(|call|call.first_slot_relation_law.len()==if call.slots>0 {extractor.config.ontology.labels.len()} else {0}),
        "the first slot's whole relation law on every call that has a slot");
    assert_reports_close(&gold_batched,&gold_reference,"gold");
    let rows=|(extraction,likelihood):(Extraction,Option<_>)|{
        let mut value=crate::eval::modes::document_reports(&example,&extraction,&extractor.config,likelihood);untimed(&mut value);value
    };
    let (rows_batched,rows_reference)=(rows(batched),rows(reference));
    assert_eq!(decision_digest(&rows_batched),decision_digest(&rows_reference),"report decisions");
    assert_reports_close(&rows_batched,&rows_reference,"report");
}

#[test]
fn settled_terminal_pair_keeps_both_roles_when_the_calls_are_the_same_cpu(){
    let mut anchor=None;
    growth_free(&mut anchor,Some(false),||3);
    growth_free(&mut anchor,Some(true),||4);
    let frame=GoldCall{call:anchor.unwrap(),slots:2,fixed_assigned:1,fixed_log_p_sum:-2.0,..Default::default()};
    let pair=paired_gold_calls(vec![frame]);
    assert_eq!(pair.len(),2);
    assert_eq!((pair[0].call,pair[1].call),(4,4));
    assert_eq!((pair[0].fixed_assigned,pair[1].fixed_assigned),(1,1));
    assert_eq!((pair[0].fixed_log_p_sum,pair[1].fixed_log_p_sum),(-2.0,-2.0));
}

#[test]
fn h154_prepass_content_gets_frozen_leave_one_out_and_keeps_supplied_fields_cpu() {
    use dre_relations::chain_circuit::{ByteConditionals,ChainCircuitConfig,HeadOutputs};
    use dre_relations::field_state::{FieldAssignment,FieldConstraint};
    use dre_relations::pointer::SourcePointerDocument;
    use dre_relations::slot_born::OpeningKind;
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::ndarray();
    let layout=DocumentLayout::one_document_per_row(&[1],1);
    let plan=SlotPlan::logical(&layout,&[vec![vec![0,1]]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,1,1],&device),&[
        SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2)]}
    ],Tensor::zeros([1],&device)).unwrap();
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1,2])],3,0,&device).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    let endpoint=PointerEndpoint{token:0,byte_offset:0};
    let start=FieldRef{slot:0,field:1};
    let relation=FieldRef{slot:0,field:RELATION};
    let supplied=FieldRef{slot:1,field:1};
    let boundary=reference.canonical_index(0,endpoint).unwrap();
    let supplied_boundary=reference.canonical_index(1,endpoint).unwrap();
    let mut rng=StdRng::seed_from_u64(49);
    let mut host=TrajectoryState::new(BTreeMap::from([(supplied,FieldValue::Value(supplied_boundary))]),&mut rng).unwrap();
    let mut state=MaskedState::hidden(&plan,&domains,&reference,3,0).unwrap().with_supplied(&[None,Some(FieldConstraint{
        values:FieldAssignment{relation:1,endpoints:[endpoint;4]},known:[false,true,false,false,false]
    })],&reference,&domains).unwrap();
    let circuit=ChainCircuitConfig::new(1).with_states(1).with_gate_groups(1).init(&device);
    let step=|relation:[f32;3]|{
        let t=context.none+1;
        let c=context.byte_classes;
        let heads=HeadOutputs{
            relations:Tensor::zeros([3,1],&device),no_relation:0,
            relation_log_potential:Tensor::from_data(TensorData::new(
                relation.into_iter().chain([-30.0,0.0,-30.0]).collect::<Vec<_>>(),[1,2,3]),&device),
            endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([1,2,t],&device)),
            byte_conditionals:ByteConditionals{queries:Tensor::zeros([4,2,c],&device),source:Tensor::zeros([1,t,c],&device)},
            initial_log_gates:Tensor::zeros([1,2,1],&device),transition_log_gates:Tensor::zeros([1,2,1,1],&device),
            virtual_evidence:None,
        };
        let call=circuit.call(&context,&heads,1.0);
        TripletStep{heads,call,hidden:Tensor::zeros([1,2,2],&device),revealed:Tensor::zeros([1,2,CHAIN_FIELDS],&device),
            soft_mask_strength:None,missing_count_laws:None,own_posterior:None,remask_logits:None,
            doc_relays:None,doc_offsets:vec![0],context:context.clone(),no_relation:0,document_legal_labels:vec![vec![3]]}
    };
    let pre=step([0.0,-20.0,-5.0]);
    let initial=pre.own_canonical_marginals(&state,&reference).unwrap();
    state.record_call(&pre,&initial,&[],&[0]);
    for (field,value) in [(relation,1),(start,boundary)] {
        host.reveal(field,FieldValue::Value(value)).unwrap();
        state.reveal(0,field.field,value).unwrap();
    }
    let frozen=pre.own_canonical_marginals(&state,&reference).unwrap();
    let births=SlotBirthPlan{first_newborn_id:2,newborn_count:0,birth_level:1.0,next_level:1e-12,
        kind:OpeningKind::Continue,terminal:false,cap_terminal:false};
    let mut denoiser=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(2).with_circuit_states(1).with_gate_groups(1).init(&device);
    denoiser.remask_out.weight=denoiser.remask_out.weight.map(|w|w.zeros_like());
    let read=|value:&Tensor<3>|value.to_data().try_to_vec_as::<f32>().unwrap();
    let mut no_action=state.clone();
    let mut no_action_host=host.clone();
    let [report]:[CallReport;1]=apply_prepass_revisions(&denoiser,&pre,&mut no_action,&reference,&mut [
        PrepassRow{document:0,host:&mut no_action_host,births:&births}
    ],Some(&frozen),None).unwrap().try_into().unwrap();
    assert_eq!(report.held_remask_logits,[(relation,0.0),(start,0.0)]);
    assert_eq!(host.condition(),no_action_host.condition());
    assert_eq!(no_action.revealed_indices(),state.revealed_indices());
    assert_eq!(read(&no_action.soft_mask().unwrap().relation),read(&pre.soft_mask(&frozen,&reference).relation));
    let mut baseline=state.clone().with_soft_mask(pre.soft_mask(&frozen,&reference));
    let mut baseline_host=host.clone();
    let mut no_action_rng=rng.clone();
    let mut baseline_rng=rng.clone();
    let post=step([-30.0,-30.0,0.0]);
    let reference_draw=refinement_calls(&post,&mut baseline,&reference,&mut [RowCall{
        document:0,trajectory:0,host:&mut baseline_host,births:&births,rng:&mut baseline_rng,revisions:CallReport::default(),
    }],0.05).unwrap().remove(0);
    let no_action_draw=refinement_calls(&post,&mut no_action,&reference,&mut [RowCall{
        document:0,trajectory:0,host:&mut no_action_host,births:&births,rng:&mut no_action_rng,revisions:report,
    }],0.05).unwrap().remove(0);
    assert_eq!(no_action_draw.1,reference_draw.1);
    assert_eq!(no_action_draw.0.committed,reference_draw.0.committed);
    assert_eq!(no_action_rng.random::<u64>(),baseline_rng.random::<u64>());

    denoiser.remask_out.bias=Some(burn::module::Param::from_tensor(
        Tensor::from_floats([2.0,3.0,0.0,0.0,0.0],&device)));
    let pass=soft_mask_pass(&pre,&state.to_chain_evidence(pre.call.documents()));
    let attached=TripletStep{
        remask_logits:Some(denoiser.remask_logits(&pre,&state,&pass,&state.held_rows(&pre)).unwrap()),
        ..pre.clone()
    };
    let mut attached_state=state.clone();
    let mut attached_host=host.clone();
    let attached_report=apply_prepass_revisions(&denoiser,&attached,&mut attached_state,&reference,&mut [
        PrepassRow{document:0,host:&mut attached_host,births:&births}
    ],Some(&frozen),Some(&pass)).unwrap().remove(0);
    let mut reports=apply_prepass_revisions(&denoiser,&pre,&mut state,&reference,&mut [
        PrepassRow{document:0,host:&mut host,births:&births}
    ],Some(&frozen),Some(&pass)).unwrap();
    assert_eq!(reports[0].held_remask_logits,[(relation,2.0),(start,3.0)]);
    assert_eq!(reports[0].remasked,[relation,start]);
    assert_eq!(attached_report.held_remask_logits,reports[0].held_remask_logits);
    assert_eq!(attached_report.remasked,reports[0].remasked);
    assert_eq!(state.supplied_indices()[1][1],Some(supplied_boundary));
    assert_eq!(host.condition().values,BTreeMap::from([(supplied,supplied_boundary)]));

    // Dropping either field kept the other positive: neither independent law can be EMPTY.
    let mask=state.soft_mask().unwrap();
    let attached_mask=attached_state.soft_mask().unwrap();
    for (cached,queried) in [(&mask.relation,&attached_mask.relation),(&mask.evidence_relation,&attached_mask.evidence_relation),
        (&mask.inactive,&attached_mask.inactive),(&mask.entropy,&attached_mask.entropy)]
        .into_iter().chain(mask.token.iter().zip(&attached_mask.token))
        .chain(mask.evidence_canonical.iter().zip(&attached_mask.evidence_canonical)) {
        for (cached,queried) in read(cached).into_iter().zip(read(queried)) {
            assert!(cached==queried||(cached-queried).abs()<=1e-5,"retained law {cached} differs from reopened query {queried}");
        }
    }
    assert!((mask.byte.clone()-attached_mask.byte.clone()).abs().max().into_scalar::<f32>()<=1e-5);
    let law=read(&mask.relation);
    assert_eq!(law[0],0.0);
    assert!(law[2]>0.999);
    assert_eq!(read(&mask.inactive)[0],0.0);
    // After both removals the same circuit's new joint can draw EMPTY.
    let joint=pre.own_canonical_marginals(&state,&reference).unwrap();
    assert!(read(&pre.soft_mask(&joint,&reference).relation)[0]>0.95);
    let (report,draw)=refinement_calls(&post,&mut state,&reference,&mut [RowCall{
        document:0,trajectory:0,host:&mut host,births:&births,rng:&mut rng,revisions:reports.remove(0),
    }],0.05).unwrap().remove(0);
    assert_eq!(draw[0][RELATION],2);
    assert_eq!(draw[1][1],supplied_boundary);
    assert_eq!(report.returned_changed,1);
    assert_eq!(state.revealed_indices()[0][RELATION],Some(2));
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
    let batch=extractor.batch_source(&[(&frame,source.as_str())]).unwrap();
    let SlotFrame{plan,context,domains,slots,reference}=extractor.slot_frame(&batch,&[ontology.allowed.clone()],
        ontology.labels.len(),ontology.no_relation,&[2]).unwrap();
    let queries=2;
    let state=MaskedState::hidden(&plan,&domains,&reference,ontology.labels.len(),ontology.no_relation).unwrap();
    let step=|temperature:f32|extractor.model.denoiser.step(&plan,&slots,&batch.cache,&context,&relations,&domains,&state,&reference,temperature).unwrap();
    let (decoding,first)=(step(0.1),step(1.0));
    // Training: the first pass's marginals of the state's own evidence.
    let condition=state.to_chain_evidence(first.call.documents());
    let training=first.soft_mask(&first.call.canonical_field_marginals(&condition,&reference).unwrap(),&reference);
    // Extraction: the γ call, the extraction form of the same state (nothing revealed), recorded
    // as a call that re-masks nothing.
    assert_eq!(condition,vec![ChainEvidence::hidden(queries)]);
    let evidence=vec![ChainEvidence::hidden(queries)];
    let held=state.held_rows(&decoding);
    let owners=vec![decoding.call.documents()[0].slots.clone()];
    let untempered=soft_mask_pass(&decoding,&evidence);
    let left_out=remasked_marginals(&untempered,&[],&held,&owners,&reference,None).unwrap();
    assert!(left_out.is_empty());
    let mut recorded=state.clone();
    recorded.record_call(&decoding,&untempered.canonical_marginals(&reference).unwrap(),&left_out,&[0]);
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

/// H095: extraction gives the count law the trainer's context at every decision: the call index,
/// the row's noise level, and as previous the measures of the row's own previous decision (none at
/// its first), so the shared function (`count_features`) computes the trainer's scalars for the
/// same state. The measures count the row's slots.
#[test]
fn extraction_count_context_follows_the_trainer_rule_cpu(){
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=2;
    config.guidance.dependence_threshold=1e3;
    let device=Device::cpu();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let relations=Tensor::<2>::random([config.ontology.labels.len(),config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let schema=crate::schema_domain::schema_domain(&extractor.config,None).unwrap();
    let texts=["Ada Lovelace worked with Charles Babbage in London.","Alan Turing studied in Cambridge. Turing then moved to Manchester."];
    let documents=(0..2).map(|index|DocumentRequest{id:["first","second"][index],raw:texts[index].as_bytes(),provided:None,
        mode:ExtractionMode::ProposedEntities,facts:None,
        request:ExtractionRequest{source:"redfm",language:"en",limits:ExtractionLimits{max_slots:3,max_calls:3,deadline:None}},gold:None}).collect::<Vec<_>>();
    let ontologies=(0..2).map(|_|PreparedExtractionOntology::native(&extractor.config,schema.id()).unwrap()).collect::<Vec<_>>();
    let seen=std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink=seen.clone();
    COUNT_CONTEXT.with(|hook|*hook.borrow_mut()=Some(Box::new(move |row,call,level,slots,context,measures|
        sink.borrow_mut().push((row,call,level,slots,context,measures)))));
    STAND_IN_ENCODER.with(|cell|cell.set(true));
    let results=extractor.extract_documents(&documents,&ontologies,&relations);
    STAND_IN_ENCODER.with(|cell|cell.set(false));
    COUNT_CONTEXT.with(|hook|*hook.borrow_mut()=None);
    for result in results {result.unwrap();}
    let seen=seen.borrow();
    let rows=seen.iter().map(|entry|entry.0).collect::<BTreeSet<_>>();
    assert_eq!(rows.len(),4,"two documents, two trajectories each");
    let mut later=0;
    for row in rows {
        let passes=seen.iter().filter(|entry|entry.0==row).collect::<Vec<_>>();
        for (index,(_,call,level,slots,context,measures)) in passes.iter().enumerate() {
            assert_eq!((context.call,context.level),(*call,*level),"row {row}: the law reads the pass's call and level");
            assert_eq!(measures.slots,*slots as f64);
            assert_eq!(context.previous,index.checked_sub(1).map(|previous|passes[previous].5),"row {row}: previous is the row's last decision");
        }
        later+=passes.len().saturating_sub(1);
    }
    assert!(later>0,"some row decides more than once");
}

thread_local! {
    /// Test-only: every call reveals by the schedule's random marks instead of confidence and δ.
    pub(super) static RANDOM_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: fixed random banks stand in for the encoder, whose CPU kernels take tens of minutes.
    pub(super) static STAND_IN_ENCODER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: run before each reverse call with its zero-based index (speed measurement).
    pub(super) static BEFORE_CALL: std::cell::RefCell<Option<Box<dyn FnMut(usize)>>> = const { std::cell::RefCell::new(None) };
    /// Test-only: run at each reverse call's soft mask with the call's evidence (one per chain
    /// document) and each document's re-masked fields (speed measurement).
    pub(super) static CALL_SHAPE: std::cell::RefCell<Option<Box<dyn FnMut(&[ChainEvidence],&[Vec<FieldRef>])>>> = const { std::cell::RefCell::new(None) };
    /// Test-only: run at each active row's pre-opening decision with (row, call, level, slots, the
    /// count context the law read, the state measures it computed).
    pub(super) static COUNT_CONTEXT: std::cell::RefCell<Option<Box<dyn FnMut(usize,usize,f64,usize,
        dre_relations::count_features::CountContext,dre_relations::count_features::StateMeasures)>>> = const { std::cell::RefCell::new(None) };
}
/// Banks of the mapped encoder width for one row, a function of its token ids only (so a
/// document gets the same banks alone or in a batch).
pub(super) fn stand_in_encoding(config:&RelationExtractorConfig,ids:&[u32],device:&Device)->dre_encoder::EncoderOutput {
    let hidden=config.denoiser.hidden;
    let bytes=ids.iter().flat_map(|id|id.to_le_bytes()).collect::<Vec<_>>();
    let mut rng=StdRng::seed_from_u64(u64::from_le_bytes(sha256(&bytes)[..8].try_into().unwrap()));
    let mut bank=||Tensor::<3>::from_data(TensorData::new((0..ids.len()*hidden)
        .map(|_|(rng.random::<f32>()-0.5)*0.07).collect::<Vec<_>>(),[1,ids.len(),hidden]),device);
    dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),
        relays_final:Tensor::zeros([1,16,4,config.encoder.embedding.d_model],device)}
}
/// The reveal by the schedule's random marks on this call's circuit (T15's random selection): the
/// same joint draw and width w_k, uniform random confidences for the hidden fields, every revealed
/// field kept (no re-masking), equal δ (no deferral), so w_k uniformly chosen hidden fields commit.
pub(super) struct RandomMarks<'a,'b>(pub(super) &'a mut RowLaw<'b>);
impl CallLaw for RandomMarks<'_,'_> {
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String> {self.0.draw(condition)}
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue {self.0.value(draw,field)}
    fn scores(&mut self,_:&Condition,_:&DocumentSample,hidden:&[FieldRef])->Result<Vec<f64>,String> {
        Ok(hidden.iter().map(|_|self.0.rng.random::<f64>()).collect())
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
