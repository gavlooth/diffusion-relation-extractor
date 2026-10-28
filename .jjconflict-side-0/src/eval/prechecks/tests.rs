use super::*;
use burn::prelude::*;
use burn::module::Param;
use crate::extract::{ExtractionDiagnostics,OutputDiagnostics,SlotReport,ThresholdReplayFact};
use crate::learned_output::QueryEndpoint;
use dre_text::{ByteSpan,EntityOutput,ExtractionOutput,SentencePieceTokenizer};

fn fixture()->(ProductionExample,crate::RelationExtractorConfig){
    let (tokenizer,_)=SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let config=crate::RelationExtractorConfig::for_tokenizer(
        crate::TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        crate::OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into()],"NO_RELATION".into()));
    let record=serde_json::from_value(json!({"id":"a4-fixture","text":"A met B. A met C. é 🦀","source":"redfm","language":"en","split":"validation",
        "licence":"fixture","annotation_quality":"gold","text_origin":"publisher","source_id":null,"source_title":null,"converter_version":"fixture",
        "entities":[{"id":0,"mentions":[{"start":0,"end":1,"text":"A"},{"start":9,"end":10,"text":"A"}],"entity_type":"unknown","source_id":null},
        {"id":1,"mentions":[{"start":6,"end":7,"text":"B"}],"entity_type":"unknown","source_id":null},
        {"id":2,"mentions":[{"start":15,"end":16,"text":"C"}],"entity_type":"unknown","source_id":null},
        {"id":3,"mentions":[{"start":18,"end":20,"text":"é"}],"entity_type":"unknown","source_id":null},
        {"id":4,"mentions":[{"start":21,"end":25,"text":"🦀"}],"entity_type":"unknown","source_id":null}],
        "relations":[{"subject":0,"object":1,"label":"redfm:R","evidence":[],"evidence_granularity":null,"metadata":{}},
        {"subject":2,"object":3,"label":"redfm:R","evidence":[],"evidence_granularity":null,"metadata":{}}]})).unwrap();
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    (crate::train::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap(),config)
}
fn endpoint(query:usize,subject:Option<(usize,usize)>,object:Option<(usize,usize)>)->QueryEndpoint{
    QueryEndpoint{row:0,document:0,query,round:8,source_query_plan:false,subject_span:subject,object_span:object,retained_relation:None,
        retained_no_relation:false,zero_mass:false,subject_none:subject.is_none(),object_none:object.is_none()}
}
fn slot(subject:(usize,usize),object:(usize,usize))->SlotReport{
    SlotReport{subject_entity_id:"true_0".into(),object_entity_id:"true_1".into(),subject_span:ByteSpan::new(subject.0,subject.1).unwrap(),
        object_span:ByteSpan::new(object.0,object.1).unwrap(),predicate_id:"redfm:R".into(),emitted:false,fact_probability:0.25,
        duplicate_representative:None,hard_constraint_repair:false,calibrated_relation_probability:None,raw_score:0.8,distribution:vec![0.2,0.8],
        calibrated_distribution:None,boundary_probabilities:[1.0;2],boundary_none_probabilities:[0.0;2],boundary_selected_options:[Some(0);2],
        pointer_distributions:std::array::from_fn(|_|Vec::new()),byte_offsets:[0;4]}
}
fn extraction(spans:&[(usize,usize)],slots:Vec<SlotReport>)->Extraction{
    Extraction{output:ExtractionOutput{source_id:"a4-fixture".into(),source_text_unchanged:true,calibration_status:"uncalibrated".into(),
        entities:spans.iter().enumerate().map(|(index,&(start,end))|EntityOutput{id:format!("true_{index}"),span:ByteSpan::new(start,end).unwrap(),
            mentions:None,confidence:None,raw_score:None}).collect(),relations:Vec::new(),constraints:Vec::new()},
        step_checks:Vec::new(),slots,terminal_fact_probabilities:Vec::new(),input_ids:Vec::new(),mode:ExtractionMode::ProposedEntities,
        average_refinement_steps:8.0,slot_steps:Vec::new(),output_diagnostics:OutputDiagnostics{queries:5,..Default::default()},
        diagnostics:None,refinement:Default::default(),round_readouts:Vec::new(),mention_bank:None,mention_union:Vec::new()}
}
#[test]
fn all_query_coverage_includes_retained_nr_zero_mass_one_none_fact_and_duplicate_rows_cpu(){
    let (example,config)=fixture();
    let mut endpoints=vec![endpoint(0,Some((0,1)),Some((6,7))),endpoint(1,Some((15,16)),Some((18,20))),
        endpoint(2,Some((9,10)),None),endpoint(3,Some((6,7)),Some((21,25))),endpoint(4,Some((6,7)),Some((21,25)))];
    endpoints[0].retained_no_relation=true;endpoints[0].retained_relation=Some(config.no_relation_label());endpoints[1].zero_mass=true;
    let output_inventory=BTreeSet::from([(9,10),(6,7),(21,25)]);
    let counts=modes::endpoint_coverage(&example,&endpoints.iter().collect::<Vec<_>>(),&output_inventory,config.no_relation_label(),None);
    assert_eq!((counts.gold_mentions,counts.all_query_mentions_matched,counts.inventory_mentions_matched),(6,6,3));
    assert_eq!((counts.excluded_only_mentions,counts.retained_no_relation_only_mentions,counts.zero_mass_only_mentions),(3,1,2));
    assert_eq!((counts.one_none_role_mentions,counts.subject_none,counts.object_none),(1,0,1));
    assert_eq!((counts.gold_entities,counts.all_query_entities_covered,counts.inventory_entities_covered),(5,5,3));
    assert_eq!((counts.gold_pairs,counts.all_query_pairs_covered,counts.inventory_pairs_covered,counts.same_query_pairs_covered),(2,2,1,2));
    assert_eq!((counts.queries,counts.retained_no_relation_rows,counts.zero_mass_rows),(5,1,1));
    let mut output=extraction(&[(9,10),(6,7),(21,25)],vec![slot((6,7),(21,25)),slot((6,7),(21,25))]);
    let before=modes::score(&example,&output,&config,false);
    output.slots[0].emitted=true;output.slots[1].duplicate_representative=Some(3);
    let after=modes::score(&example,&output,&config,false);
    assert_eq!((before.span_matched,before.span_gold),(after.span_matched,after.span_gold),"Fact/duplicate emission does not change inventory recall");
    for counts in [before,after]{assert_eq!(counts.missing_span+counts.wrong_boundary_or_no_answer+counts.wrong_relation,counts.fn_);}
}

#[test]
fn width_slice_pair_coverage_uses_only_width_eligible_aliases_cpu(){
    let (mut example,config)=fixture();
    let alias=&mut example.record.entities[0].mentions[1];
    alias.start=0;alias.end=7;alias.text="A met B".into();
    let width=|start,end|crate::text::raw_to_tokens(example.tokenized.tokens(),ByteSpan::new(start,end).unwrap()).unwrap().len();
    let narrow=width(0,1);assert_eq!(narrow,width(6,7));assert!(width(0,7)>narrow);
    let mut endpoints=vec![endpoint(0,Some((0,7)),Some((6,7)))];
    let inventory=BTreeSet::new();
    let full=modes::endpoint_coverage(&example,&endpoints.iter().collect::<Vec<_>>(),&inventory,config.no_relation_label(),None);
    assert_eq!(full.same_query_pairs_covered,1);
    let sliced=modes::endpoint_coverage(&example,&endpoints.iter().collect::<Vec<_>>(),&inventory,config.no_relation_label(),Some(Some(narrow)));
    assert!(sliced.gold_pairs>=1);
    assert_eq!((sliced.all_query_pairs_covered,sliced.same_query_pairs_covered),(0,0),
        "an ineligible alias must not make same-query coverage exceed all-query coverage");
    endpoints.push(endpoint(1,Some((0,1)),Some((6,7))));
    let covered=modes::endpoint_coverage(&example,&endpoints.iter().collect::<Vec<_>>(),&inventory,config.no_relation_label(),Some(Some(narrow)));
    assert_eq!((covered.all_query_pairs_covered,covered.same_query_pairs_covered),(1,1));
}

#[test]
fn linked_bank_coverage_measures_output_primary_and_alias_spans_not_the_union_cpu(){
    let (example,config)=fixture();let mut output=extraction(&[(0,1),(6,7)],Vec::new());
    output.output.entities[0].mentions=Some(vec![ByteSpan::new(9,10).unwrap()]);
    output.mention_bank=Some(crate::mentions_first::MentionBankCounts{linked_entities:2,..Default::default()});
    output.mention_union=[(0,1),(6,7),(15,16),(18,20)].into_iter().map(|(start,end)|crate::mentions_first::UnionMention{
        row:0,document:0,raw_start:start,raw_end:end,token_start:0,token_end:1,head_score:Some(1.0),retained:Vec::new(),kept:true}).collect();
    let counts=super::super::mention_bank::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
    assert_eq!((counts.union.mentions,counts.union.gold_matched),(4,4));
    assert_eq!((counts.linked_bank.mentions,counts.linked_bank.gold_matched),(3,3));
    output.output.entities[1].span=ByteSpan::new(6,8).unwrap();
    let changed=super::super::mention_bank::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
    assert_eq!((changed.union.gold_matched,changed.linked_bank.gold_matched),(4,2));
}

#[test]
fn entity_cap_coverage_keeps_full_union_separates_gold_cap_losses_and_aggregates_cpu(){
    let (example,config)=fixture();let mut output=extraction(&[(0,1),(6,7)],Vec::new());
    output.mention_bank=Some(crate::mentions_first::MentionBankCounts {
        head_only:4,union:4,linked_entities:4,capped_documents:1,dropped_entities:2,dropped_mentions:2,..Default::default()
    });
    output.mention_union=[(0,1),(6,7),(15,16),(18,20)].into_iter().enumerate().map(|(index,(start,end))|
        crate::mentions_first::UnionMention {row:0,document:0,raw_start:start,raw_end:end,token_start:0,token_end:1,
            head_score:Some(1.0),retained:Vec::new(),kept:index<2}).collect();
    let counts=super::super::mention_bank::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
    assert_eq!((counts.union.mentions,counts.union.gold_matched),(4,4));
    assert_eq!((counts.kept_union.mentions,counts.kept_union.gold_matched),(2,2));
    assert_eq!((counts.linked_entities,counts.kept_linked_entities),(4,2));
    assert_eq!((counts.capped_documents,counts.dropped_entities,counts.dropped_mentions,counts.gold_mentions_lost_to_cap),(1,2,2,2));
    assert_eq!((counts.head_only.gold_matched,counts.kept_head_only.gold_matched),(4,2));
    let mut total=super::super::mention_bank::MentionBankCoverage::default();
    total.add(&counts);total.add(&counts);
    let restored:super::super::mention_bank::MentionBankCoverage=serde_json::from_value(serde_json::to_value(&total).unwrap()).unwrap();
    assert_eq!((restored.capped_documents,restored.dropped_entities,restored.dropped_mentions,restored.gold_mentions_lost_to_cap),(2,4,4,4));
    let report=restored.report();
    assert_eq!(report["counts"]["gold_mentions_lost_to_cap"],4);
    assert_eq!(report["union"]["gold_matched"],8);assert_eq!(report["kept_union"]["gold_matched"],4);
    assert_eq!(report["union"]["gold_mentions"],report["kept_union"]["gold_mentions"]);
}
#[test]
fn simulated_proposer_preserves_gold_clusters_utf8_denominator_and_achieved_rates_cpu(){
    let (example,_)=fixture();let original=example.record.clone();
    for drop in DROP_RATES{for precision in GOLD_MATCH_PRECISIONS{
        let seed=document_seed(&example,1);let (bank,counts)=simulated_bank(&example,drop,precision,seed,false);
        assert_eq!(bank,simulated_bank(&example,drop,precision,seed,false).0);
        assert_eq!(counts.gold_mentions,6);assert_eq!(counts.true_mentions,6-(6.0*drop).round() as u64);
        let unique:BTreeSet<_>=bank.iter().flat_map(|entity|entity.mentions.iter().map(|span|(span.start_byte,span.end_byte))).collect();
        assert_eq!(unique.len() as u64,counts.true_mentions+counts.fake_mentions);
        assert_eq!(counts.fake_mentions,counts.requested_fakes);
        assert_eq!(counts.near_boundary_fakes+counts.random_fakes+counts.other_fakes,counts.fake_mentions);
        assert!(counts.near_boundary_fakes>=counts.requested_fakes/2,"fixture has enough legal shifted endpoints");
        for entity in &bank{for span in &entity.mentions{
            assert!(example.record.text.get(span.start_byte..span.end_byte).is_some());
            let start=example.tokenized.tokens().iter().position(|token|token.raw.start()<=span.start_byte&&span.start_byte<=token.raw.end());
            let end=example.tokenized.tokens().iter().rposition(|token|token.raw.start()<=span.end_byte&&span.end_byte<=token.raw.end());
            assert!(start.zip(end).is_some_and(|(start,end)|start<=end),"input spans must have coherent legal provided-mode endpoint representations");
            if let Some(id)=entity.id.strip_prefix("true_"){
                let id:usize=id.parse().unwrap();assert!(example.record.entities[id].mentions.iter().any(|mention|(mention.start,mention.end)==(span.start_byte,span.end_byte)));
            }else{assert_eq!(entity.mentions.len(),1);assert!(!gold_mentions(&example).contains(&(span.start_byte,span.end_byte)));}
        }}
        if drop==0.0{
            let expected_fakes=if precision==1.0{0}else if precision==0.75{2}else{6};
            let true_spans=unique.intersection(&gold_mentions(&example)).count();
            assert_eq!(true_spans,6);assert_eq!(unique.len()-true_spans,expected_fakes);
            assert!((true_spans as f64/unique.len() as f64-precision).abs()<1e-12);
            assert_eq!(counts.near_boundary_fakes,expected_fakes as u64/2);
            assert_eq!(counts.random_fakes,expected_fakes as u64-expected_fakes as u64/2);
            assert_eq!(counts.other_fakes,0);
            let gold=gold_mentions(&example);
            let boundaries:Vec<_>=example.record.text.char_indices().map(|(byte,_)|byte)
                .chain(std::iter::once(example.record.text.len())).collect();
            let position=|byte|boundaries.binary_search(&byte).unwrap();
            let actual_near=unique.difference(&gold).filter(|&&(start,end)|gold.iter().any(|&(left,right)|
                (start==left&&position(end).abs_diff(position(right))==1)
                    ||(end==right&&position(start).abs_diff(position(left))==1))).count();
            assert!(actual_near>=expected_fakes/2,"at least half the actual fake spans must shift one gold endpoint by one character");
            assert_eq!(bank,simulated_bank(&example,drop,precision,seed,true).0,
                "zero-drop correlated trials reuse the same bank, including fake spans");
        }
    }}
    assert_eq!(original,example.record);
    let (empty,counts)=simulated_bank(&example,1.0,0.5,19,false);
    assert!(empty.is_empty());assert_eq!((counts.true_mentions,counts.fake_mentions,counts.relation_candidates),(0,0,0));
    assert_eq!(counts.report()["achieved_gold_match_precision"],0.0);
}
#[test]
fn correlated_proposer_drops_entire_alias_clusters_cpu(){
    let (example,_)=fixture();
    for seed in 0..20{let (bank,counts)=simulated_bank(&example,0.5,1.0,seed,true);
        assert!(counts.true_mentions<=3);
        for entity in bank{let id:usize=entity.id.strip_prefix("true_").unwrap().parse().unwrap();
            assert_eq!(entity.mentions.len(),example.record.entities[id].mentions.len());}
    }
}
#[test]
fn threshold_score_requires_real_fact_probability_and_keeps_fn_partition_cpu(){
    let (example,config)=fixture();let mut output=extraction(&[(0,1),(6,7)],vec![slot((0,1),(6,7))]);
    output.diagnostics=Some(ExtractionDiagnostics{fact_probabilities:vec![0.25],duplicate_links:Vec::new(),same_entity_links:Vec::new(),mention_groups:Vec::new(),
        duplicate_representatives:vec![None],hard_repaired_queries:Vec::new(),limited_search_conflicts:Vec::new(),report_slot_indices:vec![3],
        query_endpoints:vec![endpoint(0,Some((15,16)),None)],threshold_replays:Vec::new()});
    let mut replay=ThresholdReplay{threshold:0.2,seconds:0.0,duplicate_pairs_scored:0,facts:vec![ThresholdReplayFact{query:3,
        subject_span:Some((0,1)),object_span:Some((6,7)),predicate_id:"redfm:R".into(),emitted:true,fact_probability:0.25,
        duplicate_representative:Some(3),hard_constraint_repair:false}]};
    let (counts,deviation)=apply_replay_and_score(&example,&mut output,&replay,&config).unwrap();
    assert_eq!(deviation,0.0);
    assert_eq!((counts.tp,counts.fn_),(1,1));assert_eq!(counts.missing_span+counts.wrong_boundary_or_no_answer+counts.wrong_relation,counts.fn_);
    replay.facts[0].fact_probability=0.25+0.5e-6;
    let (_,deviation)=apply_replay_and_score(&example,&mut output,&replay,&config).unwrap();
    assert!(deviation>0.0&&deviation<=FACT_REPLAY_TOLERANCE);
    replay.facts[0].fact_probability=0.0;assert!(apply_replay_and_score(&example,&mut output,&replay,&config).unwrap_err().contains("changed a cached Fact probability"));
    replay.facts.clear();assert!(apply_replay_and_score(&example,&mut output,&replay,&config).unwrap_err().contains("omitted an actual Fact row"));
    assert_eq!(select_threshold(&[0.0;12]).unwrap(),6,"ties choose existing0.5 rather than inflate emission");
    let mut scores=[0.0;12];scores[1]=0.8;scores[11]=0.9;assert_eq!(select_threshold(&scores).unwrap(),11);
}

#[test]
fn threshold_ties_use_decimal_distance_then_lower_threshold_cpu(){
    for (lower,higher) in [(1,11),(2,10),(3,9),(4,8),(5,7)]{
        let mut scores=[0.0;12];scores[lower]=1.0;scores[higher]=1.0;
        assert_eq!(select_threshold(&scores).unwrap(),lower);
    }
}

#[test]
fn half_threshold_replay_rejects_decision_drift_even_within_probability_tolerance_cpu(){
    let (example,config)=fixture();let mut output=extraction(&[(0,1),(6,7)],vec![slot((0,1),(6,7))]);
    output.slots[0].fact_probability=0.5-0.25e-6;
    output.diagnostics=Some(ExtractionDiagnostics{fact_probabilities:vec![output.slots[0].fact_probability],
        duplicate_links:Vec::new(),same_entity_links:Vec::new(),mention_groups:Vec::new(),duplicate_representatives:vec![None],
        hard_repaired_queries:Vec::new(),limited_search_conflicts:Vec::new(),report_slot_indices:vec![3],
        query_endpoints:Vec::new(),threshold_replays:Vec::new()});
    let mut replay=ThresholdReplay{threshold:0.5,seconds:0.0,duplicate_pairs_scored:0,
        facts:vec![ThresholdReplayFact{query:3,subject_span:Some((0,1)),object_span:Some((6,7)),predicate_id:"redfm:R".into(),
            emitted:false,fact_probability:0.5-0.25e-6,duplicate_representative:None,hard_constraint_repair:false}]};
    check_baseline_replay(&output,&replay).unwrap();
    replay.facts[0].fact_probability=0.5+0.25e-6;
    assert!(check_baseline_replay(&output,&replay).unwrap_err().contains("changed a baseline output decision"));
    replay.facts[0].fact_probability=output.slots[0].fact_probability;replay.facts[0].emitted=true;
    assert!(check_baseline_replay(&output,&replay).is_err());
    replay.facts[0].emitted=false;replay.facts[0].fact_probability=f32::NAN;
    assert!(apply_replay_and_score(&example,&mut output,&replay,&config).unwrap_err().contains("invalid Fact probability"));
}

#[test]
fn diagnostic_extractor_replays_thresholds_and_each_actual_round_inventory_cpu(){
    let (example,mut config)=fixture();let device=Device::ndarray();device.seed(20261026);
    let (tokenizer,_)=SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;
    config.encoder.backbone.lngram.memory_dim=2;
    config.denoiser.source_queries.minimum=3;config.denoiser.source_queries.density_numerator=1;
    config.denoiser.source_queries.density_denominator=1024;
    config.guidance.energy_enabled=false;
    config.guidance.constraint_specs=vec![serde_json::from_value(json!({"version":1,"namespace":"redfm","rules":[
        {"id":"none-allowed","hard":true,"source":"fixture","kind":"cardinality","label":"redfm:R","anchor":"subject","maximum":0}]})).unwrap()];
    let mut model=config.init(&device).unwrap().valid();
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros([512,2],&device));
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_data([-1000.0f32,1000.0],&device)));
    let pointer=&mut model.denoiser.pointer_head;
    for projection in [&mut pointer.subject_start_query,&mut pointer.subject_end_query,
        &mut pointer.object_start_query,&mut pointer.object_end_query,&mut pointer.subject_start_byte_query,
        &mut pointer.subject_end_byte_query,&mut pointer.object_start_byte_query,&mut pointer.object_end_byte_query]{
        projection.weight=Param::from_tensor(Tensor::zeros(projection.weight.dims(),&device));
        if let Some(bias)=&mut projection.bias{*bias=Param::from_tensor(Tensor::zeros(bias.dims(),&device));}
    }
    model.boundary_pair_scorer.score_projection.weight=Param::from_tensor(Tensor::zeros(
        model.boundary_pair_scorer.score_projection.weight.dims(),&device));
    if let Some(bias)=&mut model.boundary_pair_scorer.score_projection.bias{
        *bias=Param::from_tensor(Tensor::zeros(bias.dims(),&device));
    }
    for (head,bias) in [(&mut model.same_entity_linker.output,-1000.0),(&mut model.duplicate_fact_detector.output,1000.0)]{
        head.weight=Param::from_tensor(Tensor::zeros(head.weight.dims(),&device));
        head.bias=Some(Param::from_tensor(Tensor::full([1],bias,&device)));
    }
    let mut extractor=Extractor::new(config,model,tokenizer,device.clone()).unwrap();
    extractor.record_round_readouts=true;
    let horizon=extractor.config.schedule().steps;
    let query_count=extractor.config.denoiser.source_queries.count(example.tokenized.len());
    for early_commit in [false,true] {
    // Control the learned action, not the denoising schedule: continue reaches
    // the forced cap, while commit ends this document after its first call.
    let action=&mut extractor.model.denoiser.refinement_actions.relation;
    action.weight=Param::from_tensor(Tensor::zeros(action.weight.dims(),&device));
    action.bias=Some(Param::from_tensor(Tensor::from_data(
        if early_commit {[-1000.0f32,1000.0]}else{[1000.0f32,-1000.0]},&device)));
    for fact_bias in [-1000.0,1000.0]{
        let head=&mut extractor.model.fact_output_decider.output;
        head.weight=Param::from_tensor(Tensor::zeros(head.weight.dims(),&device));
        head.bias=Some(Param::from_tensor(Tensor::full([1],fact_bias,&device)));
        let mut output=extractor.extract_mode_with_prechecks(&example.record.id,example.record.text.as_bytes(),None,
            ExtractionMode::ProposedEntities,None,true,&FACT_THRESHOLDS,&example.output_schema).unwrap();
        let baseline=modes::score(&example,&output,&extractor.config,false);
        if fact_bias<0.0 {assert_eq!(baseline.fact_rejected,output.slots.len() as u64);}
        let diagnostics=output.diagnostics.as_ref().unwrap();
        assert_eq!(diagnostics.threshold_replays.len(),FACT_THRESHOLDS.len());
        assert_eq!(diagnostics.report_slot_indices.len(),output.slots.len());
        let executed=output.step_checks.len();
        assert_eq!(executed,if early_commit {1}else{horizon},
            "the controlled learned action must determine the actual executed horizon");
        let queries:Vec<_>=diagnostics.query_endpoints.iter().filter(|endpoint|endpoint.round==executed)
            .map(|endpoint|endpoint.query).collect();
        assert_eq!(queries,(0..query_count).collect::<Vec<_>>());
        let terminal_start=(executed-1)*query_count;
        assert!(diagnostics.report_slot_indices.iter().all(|&query|
            query>=terminal_start&&query<terminal_start+query_count),
            "terminal reports must retain their actual batched flat query identities");
        let replays=diagnostics.threshold_replays.clone();
        let half=replays.iter().find(|replay|replay.threshold==0.5).unwrap();
        assert_eq!(half.facts.len(),output.terminal_fact_probabilities.len(),"replay excludes every earlier row");
        let grounded=half.facts.iter().filter(|fact|fact.subject_span.is_some()&&fact.object_span.is_some())
            .map(|fact|fact.query).collect::<Vec<_>>();
        assert_eq!(diagnostics.report_slot_indices,grounded,
            "slot reports include exactly grounded terminal facts, not NONE-boundary Fact rows");
        check_baseline_replay(&output,half).unwrap();
        let (replayed,deviation)=apply_replay_and_score(&example,&mut output,half,&extractor.config).unwrap();
        assert_eq!(replayed,baseline,"all native scores and Fact/duplicate/hard-rule counters must replay exactly");
        assert!(deviation<=FACT_REPLAY_TOLERANCE);
        let actual_rounds=(1..=executed).collect::<Vec<_>>();
        assert_eq!(output.round_readouts.iter().map(|readout|readout.round).collect::<Vec<_>>(),actual_rounds);
        let coverage=coverage_document(&example,&output,0.0,extractor.config.no_relation_label()).unwrap();
        assert_eq!(coverage.rounds.keys().copied().collect::<Vec<_>>(),actual_rounds);
        for (&round,counts) in &coverage.rounds{
            let endpoints:Vec<_>=coverage.query_endpoints.iter().filter(|endpoint|endpoint.round==round).collect();
            assert_eq!(endpoints.iter().map(|endpoint|endpoint.query).collect::<Vec<_>>(),
                (0..query_count).collect::<Vec<_>>());
            assert!(endpoints.iter().all(|endpoint|endpoint.row+1==round));
            let inventory=if round==executed{inventory(&output)}else{
                output.round_readouts.iter().find(|readout|readout.round==round).unwrap().mentions.iter()
                    .map(|span|(span.start(),span.end())).collect()
            };
            let expected=modes::endpoint_coverage(&example,&endpoints,&inventory,extractor.config.no_relation_label(),None);
            assert_eq!(serde_json::to_value(counts).unwrap(),serde_json::to_value(expected).unwrap());
            assert!(coverage.mention_token_length.contains_key(&round));
        }
    }
    }
}
#[test]
fn actual_endpoint_capture_precedes_exclusions_and_threshold_replays_duplicate_and_hard_rules_cpu(){
    use dre_relations::{SlotPlan,StepOutput,SourcePointerContext};
    use dre_relations::pointer::{PointerState,PointerStepOutput,SourcePointerDocument};
    use dre_relations::boundary_pair::BoundaryCandidates;
    use dre_relations::commitment::CommitState;
    use crate::learned_output::{prepare_head_batch_observed,decide_outputs_at_threshold};
    let device=Device::ndarray();
    let mut config=crate::RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
        crate::OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into()],"NO_RELATION".into()));
    config.guidance.energy_enabled=false;config.guidance.constraint_specs.clear();
    let mut model=config.init(&device).unwrap().valid();
    for (head,bias) in [(&mut model.fact_output_decider.output,0.0),(&mut model.duplicate_fact_detector.output,100.0),(&mut model.same_entity_linker.output,-100.0)]{
        head.weight=Param::from_tensor(Tensor::zeros(head.weight.val().dims(),&device));
        head.bias=Some(Param::from_tensor(Tensor::full([1],bias,&device)));
    }
    let layout=dre_core::DocumentLayout::one_document_per_row(&[2],2);let plan=SlotPlan::queries(&layout,&[vec![5]]).unwrap();
    let source=Tensor::ones([1,2,512],&device);let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text:"A B",token_offsets:&[(0,1),(2,3)]}];
    let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
    let subject=context.span_endpoints(0,0,0,1)[0];let object=context.span_endpoints(0,0,2,3)[0];
    let observed=vec![[Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])];5];
    let state=PointerState::initial(&context,&observed).unwrap();let hidden=Tensor::zeros([1,5,512],&device);
    let mut pointers=model.denoiser.pointer_head.logits(hidden.clone(),&context,0..5);
    let mut impossible=vec![false;15];impossible[3]=true;
    pointers.token[0]=pointers.token[0].clone().mask_fill(Tensor::<3,Bool>::from_data(TensorData::new(impossible,[1,5,3]),&device),f32::NEG_INFINITY);
    let last=PointerStepOutput{annotations:StepOutput{relation:Tensor::from_data(TensorData::new(vec![-4.0f32,4.0].repeat(5),[1,5,2]),&device),
        evidence_start:Tensor::zeros([1,5,2],&device),evidence_end:Tensor::zeros([1,5,2],&device)},pointers,hidden};
    let valid=plan.tensors(&device).slot_valid;let supplied=state.circuit_evidence(&valid);
    let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
    let circuit=model.denoiser.joint_circuit.call(last.hidden.clone(),last.annotations.relation.clone(),&last.pointers.token,&tables,&valid,&supplied);
    let candidates=BoundaryCandidates::fixed(&context,&state,&last);let mut boundary=candidates.fixed_output();
    boundary.chosen[5]=None;boundary.chosen_tokens[5]=[context.none;2];
    let mut retained=CommitState::empty(1,5,&device);let mut values=vec![0i32;25];for row in 1..5{values[row*5]=1;}
    retained.values=Tensor::from_data(TensorData::new(values,[1,5,5]),&device);
    retained.known=Tensor::from_data(TensorData::new(vec![true,false,false,false,false].repeat(5),[1,5,5]),&device);
    let pairs=model.denoiser.source_pairs(&plan);let mut endpoints=Vec::new();
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
    let prepared=prepare_head_batch_observed(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied,&candidates,&boundary,&docs,None,None,Some(&retained),Some(&mut endpoints)).unwrap();
    assert_eq!(endpoints.len(),5);assert!(endpoints[0].retained_no_relation);assert!(endpoints[1].zero_mass);
    assert!(endpoints[2].object_none);assert_eq!(endpoints[2].subject_span,Some((0,1)));
    assert_eq!(prepared.fact_rows.iter().map(|row|row.query).collect::<Vec<_>>(),vec![2,3,4]);
    let ordinary=crate::learned_output::prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied,
        &candidates,&boundary,&docs,None,None,Some(&retained)).unwrap();
    assert_eq!(ordinary.query_indices,prepared.query_indices);
    assert_eq!(ordinary.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap(),
        prepared.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap(),"capture must not change ordinary head inputs");
    let high=decide_outputs_at_threshold(&model,&config,&context,&candidates,&prepared,false,0.6).unwrap();
    let low=decide_outputs_at_threshold(&model,&config,&context,&candidates,&prepared,false,0.0).unwrap();
    assert_eq!(high.fact_probabilities,vec![0.5;3]);assert_eq!(high.fact_probabilities,low.fact_probabilities);
    assert_eq!(high.duplicate_pairs_scored,0);assert_eq!(low.duplicate_pairs_scored,1,"newly active duplicate edges must really be scored");
    assert_eq!(high.emitted,vec![false;3]);assert_eq!(low.emitted.iter().filter(|&&emitted|emitted).count(),1);
    assert_eq!(low.duplicate_representative_for,vec![None,Some(1),Some(1)]);
    config.guidance.constraint_specs.push(serde_json::from_value(json!({"version":1,"namespace":"redfm","rules":[
        {"id":"none-allowed","hard":true,"source":"fixture","kind":"cardinality","label":"redfm:R","anchor":"subject","maximum":0}]})).unwrap());
    let repaired=decide_outputs_at_threshold(&model,&config,&context,&candidates,&prepared,false,0.0).unwrap();
    assert!(!repaired.emitted.iter().any(|&emitted|emitted));assert!(repaired.hard_repaired.iter().any(|&repaired|repaired));
    assert_eq!(repaired.fact_probabilities,vec![0.5;3],"retained NR and zero-mass rows never receive synthetic Fact probabilities");
}

#[test]
fn threshold_selection_uses_only_extension_even_when_referee_prefers_another_threshold_cpu(){
    let (example,_)=fixture();
    let options=Options{bundle:PathBuf::new(),prepared_root:PathBuf::new(),documents:1000,bootstrap_samples:100,bootstrap_seed:17,threads:1};
    let rows:Vec<_>=(0..1000).map(|row|{
        let mut baseline=document(&example,Counts{fn_:1,..Default::default()},0.0);
        baseline.record_sha256=format!("record-{row}");
        let trials=FACT_THRESHOLDS.iter().enumerate().map(|(index,_)|{
            let counts=if index==0&&row<216{Counts{tp:1000,..Default::default()}}
                else if index==1&&row>=216{Counts{tp:1,..Default::default()}}
                else{Counts{fn_:1,..Default::default()}};
            let mut trial=baseline.clone();trial.counts=counts;(trial,Value::Null)
        }).collect();
        (baseline,trials)
    }).collect();
    let report=threshold_report(&rows,&options).unwrap();
    assert_eq!(report["selected_index"],1);
    assert_eq!(report["trials"][0]["historical_216"]["metrics"]["f1"]["value"],1.0);
    assert_eq!(report["trials"][1]["fit_784"]["metrics"]["f1"]["value"],1.0);
    assert_eq!(report["selected_historical_216"]["counts"]["tp"],0);
    assert_eq!(report["selected_validation_1000"]["counts"]["tp"],784);
    assert_eq!(report["fit_record_hashes"].as_array().unwrap().len(),784);
}
#[test]
fn simulated_provided_banks_do_not_get_a_gold_id_scoring_advantage_cpu(){
    let (example,config)=fixture();
    let mut output=extraction(&[(0,2),(6,8)],vec![slot((0,2),(6,8))]);
    output.mode=ExtractionMode::ProvidedEntities;
    output.output.entities[0].id="e0".into();output.output.entities[1].id="e1".into();
    output.slots[0].subject_entity_id="e0".into();output.slots[0].object_entity_id="e1".into();output.slots[0].emitted=true;
    let counts=modes::score(&example,&output,&config,false);
    assert_eq!((counts.tp,counts.fp,counts.fn_,counts.unscored_positive_slots),(0,0,2,1));
    assert_eq!(counts.missing_span+counts.wrong_boundary_or_no_answer+counts.wrong_relation,counts.fn_);
}

#[test]
fn coverage_bootstrap_keeps_repeated_document_exposures_paired_cpu(){
    let options=Options{bundle:PathBuf::new(),prepared_root:PathBuf::new(),documents:216,bootstrap_samples:1000,bootstrap_seed:17,threads:1};
    let a=EndpointCoverage{gold_mentions:1,all_query_mentions_matched:1,..Default::default()};
    let b=EndpointCoverage{gold_mentions:2,all_query_mentions_matched:0,..Default::default()};
    let report=coverage_summary(&[("a",&a),("a",&a),("b",&b)],&options);
    assert_eq!(report["canonical_document_clusters"],2);assert_eq!(report["document_rows"],3);
    assert_eq!(report["counts"]["gold_mentions"],4);assert_eq!(report["all_query_mention_recall"],0.5);
    assert_eq!(report["metrics"]["all_query_minus_inventory_mention_recall"]["ci95"],json!([0.0,1.0]));
}
