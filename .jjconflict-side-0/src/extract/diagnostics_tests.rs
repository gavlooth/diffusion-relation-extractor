use super::*;
use burn::prelude::*;
use burn::module::Param;
use std::collections::{BTreeMap,BTreeSet};
use crate::eval::modes::{self,Counts};
use crate::train::production_data::ProductionExample;
use crate::learned_output::QueryEndpoint;
use dre_text::{ByteSpan,EntityOutput,ExtractionOutput,SentencePieceTokenizer};
use serde_json::json;

const FACT_THRESHOLDS:[f32;12]=[0.0,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95];
const FACT_REPLAY_TOLERANCE:f32=1e-6;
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

fn fixture()->(ProductionExample,crate::RelationExtractorConfig){
    let (tokenizer,_)=SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let config=crate::RelationExtractorConfig::for_tokenizer(
        crate::TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        crate::OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into()],"NO_RELATION".into()));
    let record=serde_json::from_value(json!({"id":"native-fixture","text":"A met B. A met C. é 🦀","source":"redfm","language":"en","split":"validation",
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
    Extraction{output:ExtractionOutput{source_id:"native-fixture".into(),source_text_unchanged:true,calibration_status:"uncalibrated".into(),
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
    let counts=crate::eval::modes::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
    assert_eq!((counts.union.mentions,counts.union.gold_matched),(4,4));
    assert_eq!((counts.linked_bank.mentions,counts.linked_bank.gold_matched),(3,3));
    output.output.entities[1].span=ByteSpan::new(6,8).unwrap();
    let changed=crate::eval::modes::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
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
    let counts=crate::eval::modes::MentionBankCoverage::from_extraction(&example,&output,config.no_relation_label()).unwrap();
    assert_eq!((counts.union.mentions,counts.union.gold_matched),(4,4));
    assert_eq!((counts.kept_union.mentions,counts.kept_union.gold_matched),(2,2));
    assert_eq!((counts.linked_entities,counts.kept_linked_entities),(4,2));
    assert_eq!((counts.capped_documents,counts.dropped_entities,counts.dropped_mentions,counts.gold_mentions_lost_to_cap),(1,2,2,2));
    assert_eq!((counts.head_only.gold_matched,counts.kept_head_only.gold_matched),(4,2));
    let mut total=crate::eval::modes::MentionBankCoverage::default();
    total.add(&counts);total.add(&counts);
    let restored:crate::eval::modes::MentionBankCoverage=serde_json::from_value(serde_json::to_value(&total).unwrap()).unwrap();
    assert_eq!((restored.capped_documents,restored.dropped_entities,restored.dropped_mentions,restored.gold_mentions_lost_to_cap),(2,4,4,4));
    let report=restored.report();
    assert_eq!(report["counts"]["gold_mentions_lost_to_cap"],4);
    assert_eq!(report["union"]["gold_matched"],8);assert_eq!(report["kept_union"]["gold_matched"],4);
    assert_eq!(report["union"]["gold_mentions"],report["kept_union"]["gold_mentions"]);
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
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;
    config.encoder.backbone.lngram.memory_dim=2;config.encoder.backbone.swiglu.d_ff=8;
    config.encoder.backbone=config.encoder.backbone.clone().with_shared_operator_settings();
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
fn provided_banks_do_not_get_a_gold_id_scoring_advantage_cpu(){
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
fn native_extractor_replays_cached_fact_decisions_and_actual_rounds_cpu(){
    let (_,mut config)=fixture();let device=Device::ndarray();device.seed(20261028);
    let (tokenizer,_)=SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;
    config.encoder.backbone.lngram.memory_dim=2;config.encoder.backbone.swiglu.d_ff=8;
    config.encoder.backbone=config.encoder.backbone.clone().with_shared_operator_settings();
    config.denoiser.source_queries.minimum=2;config.denoiser.source_queries.density_numerator=1;
    config.denoiser.source_queries.density_denominator=1024;
    config.mention_head.as_mut().unwrap().max_width=1;
    config.guidance.energy_enabled=false;
    config.guidance.constraint_specs=vec![serde_json::from_value(json!({"version":1,"namespace":"redfm","rules":[
        {"id":"none-allowed","hard":true,"source":"fixture","kind":"cardinality","label":"redfm:R","anchor":"subject","maximum":0}]})).unwrap()];
    let mut model=config.init(&device).unwrap().valid();
    for (head,bias) in [(&mut model.mention_head.as_mut().unwrap().output,1000.0),
        (&mut model.same_entity_linker.output,-1000.0),(&mut model.duplicate_fact_detector.output,1000.0)]{
        head.weight=Param::from_tensor(Tensor::zeros(head.weight.dims(),&device));
        head.bias=Some(Param::from_tensor(Tensor::full([1],bias,&device)));
    }
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros([512,2],&device));
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_data([-1000.0f32,1000.0],&device)));
    let mut extractor=Extractor::new(config,model,tokenizer,device.clone()).unwrap();
    extractor.record_round_readouts=true;
    let text=b"A B";let source=SourceText::from_bytes(text).unwrap();
    let provided=[EntityMentions{id:"a".into(),mentions:vec![SpanInput{start_byte:0,end_byte:1}]},
        EntityMentions{id:"b".into(),mentions:vec![SpanInput{start_byte:2,end_byte:3}]}];
    for early_commit in [false,true] {
        for action in [&mut extractor.model.denoiser.refinement_actions.span,
            &mut extractor.model.denoiser.refinement_actions.relation]{
            action.weight=Param::from_tensor(Tensor::zeros(action.weight.dims(),&device));
            action.bias=Some(Param::from_tensor(Tensor::from_data(
                if early_commit {[-1000.0f32,1000.0]}else{[1000.0f32,-1000.0]},&device)));
        }
        for fact_bias in [-1000.0,1000.0]{
            let head=&mut extractor.model.fact_output_decider.output;
            head.weight=Param::from_tensor(Tensor::zeros(head.weight.dims(),&device));
            head.bias=Some(Param::from_tensor(Tensor::full([1],fact_bias,&device)));
            for mode in [ExtractionMode::ProvidedEntities,ExtractionMode::ProposedEntities] {
                let output=extractor.extract_mode_with_threshold_replay("native-replay",text,
                    (mode==ExtractionMode::ProvidedEntities).then_some(provided.as_slice()),mode,None,true,
                    &FACT_THRESHOLDS,"redfm").unwrap();
                verify_grounding(&output.output,&source).unwrap();
                assert!(output.step_checks.iter().all(|check|check.source_unchanged&&check.input_ids_unchanged));
                let executed=output.step_checks.len();
                assert_eq!(executed,if early_commit {if mode==ExtractionMode::ProvidedEntities {1}else{2}}
                    else{extractor.config.schedule().steps});
                assert_eq!(output.round_readouts.iter().map(|readout|readout.round).collect::<Vec<_>>(),(1..=executed).collect::<Vec<_>>());
                let diagnostic=output.diagnostics.as_ref().unwrap();
                assert_eq!(diagnostic.threshold_replays.len(),FACT_THRESHOLDS.len());
                let half=diagnostic.threshold_replays.iter().find(|replay|replay.threshold==0.5).unwrap();
                check_baseline_replay(&output,half).unwrap();
                if mode==ExtractionMode::ProposedEntities {
                    assert_eq!(half.facts.len(),output.terminal_fact_probabilities.len());
                }
                assert!(!output.slots.is_empty(),"native replay must exercise actual fixed-pair Fact rows");
                assert_eq!(diagnostic.report_slot_indices,half.facts.iter()
                    .filter(|fact|fact.subject_span.is_some()&&fact.object_span.is_some()).map(|fact|fact.query).collect::<Vec<_>>());
                for (slot,query) in output.slots.iter().zip(&diagnostic.report_slot_indices){
                    let fact=half.facts.iter().find(|fact|fact.query==*query).unwrap();
                    assert_eq!(fact.subject_span,Some((slot.subject_span.start(),slot.subject_span.end())));
                    assert_eq!(fact.object_span,Some((slot.object_span.start(),slot.object_span.end())));
                    assert_eq!(fact.fact_probability,slot.fact_probability);
                    if fact_bias<0.0 {assert!(!slot.emitted);}
                }
                for replay in &diagnostic.threshold_replays {
                    assert_eq!(replay.facts.iter().map(|fact|fact.fact_probability).collect::<Vec<_>>(),
                        half.facts.iter().map(|fact|fact.fact_probability).collect::<Vec<_>>(),
                        "threshold replay must not rescore or invent Fact probabilities");
                }
                let terminal=diagnostic.query_endpoints.iter().filter(|endpoint|endpoint.round==executed).collect::<Vec<_>>();
                assert_eq!(terminal.len(),output.output_diagnostics.queries as usize);
                assert_eq!(terminal.iter().map(|endpoint|endpoint.query).collect::<Vec<_>>(),
                    (0..terminal.len()).collect::<Vec<_>>(),"current fixed-pair query IDs are local, never batched round rows");
                assert!(diagnostic.query_endpoints.iter().all(|endpoint|endpoint.row==0&&endpoint.document==0));
                for endpoint in &diagnostic.query_endpoints {
                    for span in [endpoint.subject_span,endpoint.object_span].into_iter().flatten() {
                        assert!(source.as_str().get(span.0..span.1).is_some(),"all captured endpoints belong to this immutable document");
                    }
                }
            }
        }
    }
}
