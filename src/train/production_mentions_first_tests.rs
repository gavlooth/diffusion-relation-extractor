//! CPU acceptance of the actual A5 objective, discrete bank substitution, and replayable streams.
use super::*;
use crate::mentions_first::{PredictedEntity,PredictedEntityBank,MentionBankCounts};
use dre_relations::same_entity::LinkBatch;

fn host_bank(example:&ProductionExample,device:&Device)->(Vec<PackedDocument>,SourcePointerContext,PredictedEntityBank) {
    let tokens=example.tokenized.len();let layout=DocumentLayout::one_document_per_row(&[tokens],tokens);
    let spans=[(1,4),(14,18)];
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let source=SlotPlan::queries(&layout,&[vec![2]]).unwrap();
    let context=SourcePointerContext::new_padded(&source,Tensor::zeros([1,tokens,4],device),
        &[SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],Tensor::zeros([4],device),32).unwrap();
    let entities=spans.iter().map(|&(start,end)| {
        let [start,end]=context.span_endpoints(0,0,start,end)[0];Entity::provided(vec![dre_relations::TokenSpan::new(start.token,end.token+1)])
    }).collect();
    let documents=vec![vec![DocumentEntities {entities}]];
    let bank=PredictedEntityBank {documents,entities:spans.iter().enumerate().map(|(entity,&span)|PredictedEntity {
        row:0,document:0,entity,id:format!("predicted_{entity}"),mentions:vec![span]}).collect(),mentions:Vec::new(),
        linked_entities_before_cap:vec![vec![2]],
        link_batch:LinkBatch::within_documents(Vec::new()).unwrap(),link_logits:Tensor::zeros([0],device),counts:MentionBankCounts::default()};
    (vec![PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}],context,bank)
}

#[test]
fn bank_endpoints_reuse_first_exact_representative_across_documents_cpu(){
    let device=Device::ndarray();
    let lengths=vec![vec![14];191];
    let layout=DocumentLayout::packed(lengths,14);
    let entities=DocumentEntities{entities:(0..14).map(|i|Entity::provided(vec![dre_relations::TokenSpan::new(i,i+1)])).collect()};
    let start=std::time::Instant::now();
    let plan=SlotPlan::new(&layout,&vec![vec![entities];191],&Candidates::AllOrderedPairs).unwrap().with_slot_padding(192);
    let plan_time=start.elapsed();
    let text=(0..14).map(|_|"é").collect::<Vec<_>>().join(" ");
    let offsets=(0..14).map(|i|(3*i,3*i+2)).collect::<Vec<_>>();
    let documents=(0..191).map(|row|SourcePointerDocument{row,document:0,first_token:0,text:&text,token_offsets:&offsets}).collect::<Vec<_>>();
    let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([191,14,2],&device),&documents,Tensor::zeros([2],&device),4).unwrap();
    let supplied=(0..191).flat_map(|row|(0..14).map(move|entity|ProvidedEntity{row,document:0,entity,id:format!("r{row}e{entity}"),
        mentions:vec![(1,2),(3*entity,3*entity+2),(0,2)],facts:None})).collect::<Vec<_>>();
    let start=std::time::Instant::now();
    let mut expected=vec![[None;4];191*192];
    for (row,slots) in plan.rows().iter().enumerate(){for (query,slot) in slots.iter().enumerate(){
        let endpoints=|entity|supplied.iter().find(|entry|entry.row==row&&entry.document==slot.document&&entry.entity==entity)
            .and_then(|entry|entry.mentions.iter().find_map(|&(start,end)|context.span_endpoints(row,slot.document,start,end).into_iter().next())).unwrap();
        let [ss,se]=endpoints(slot.subject);let [os,oe]=endpoints(slot.object);
        expected[row*192+query]=[Some(ss),Some(se),Some(os),Some(oe)];
    }}
    let before=start.elapsed();let start=std::time::Instant::now();
    let actual=bank_observations(&plan,&context,&supplied).unwrap();let after=start.elapsed();
    assert_eq!(actual,expected,"representative order, UTF-8 rejection, document separation and padding must be unchanged");
    eprintln!("bank host fixture: docs=191 entities=14 queries={} endpoint_resolutions={}->{} before={before:?} after={after:?} unused_predicted_plan={plan_time:?}",
        plan.slot_count(),2*plan.slot_count(),supplied.len());
}

#[test]
fn exp004_a5_predicted_bank_inputs_never_include_missing_gold_or_gold_metadata_cpu() {
    let (example,_)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let step=(0..100).find(|&step|!refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let mut result=JointObjective::zero(&device,0);
    let (inputs,supplied)=mixed_bank(std::slice::from_ref(&example),&documents,&context,&bank,17,step,0,0,&mut result);
    assert_eq!(result.proposed_documents,1);assert_eq!(result.provided_documents,0);
    assert_eq!(inputs[0][0].entities.len(),2,"the missing gold Bob is not inserted into predicted episodes");
    assert!(supplied.iter().all(|entity|entity.facts.is_none()&&entity.id.starts_with("predicted_")));
    let signature=supplied.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>();
    let mut changed=example.clone();changed.record.entities.reverse();changed.record.relations.clear();changed.gold.clear();
    let (_,replayed)=mixed_bank(&[changed],&documents,&context,&bank,17,step,0,0,&mut JointObjective::zero(&device,0));
    assert_eq!(signature,replayed.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>(),
        "released annotations may change loss labels, never predicted bank features");
    let gold_step=(0..100).find(|&step|refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let (gold,_)=mixed_bank(&[example],&documents,&context,&bank,17,gold_step,0,0,&mut JointObjective::zero(&device,0));
    assert_eq!(gold[0][0].entities.len(),3,"only designated episodes substitute the legal gold bank");
}

#[test]
fn exp004_a5_partial_pairs_and_proposal_failures_remain_unknown_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();example.record.source="klue".into();
    example.gold.retain(|gold|gold.label!=config.no_relation_label());let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
    let plan=bank.plan(&layout).unwrap();
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    let documents=pair_documents(&documents,&plan);
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&plan,&supplied,
        &mut JointObjective::zero(&device,0));
    assert_eq!(targets.labels(0),&[1]);assert_eq!(targets.relation_weight(1),0.0,"unrated reverse pair is not NO_RELATION");
    let mut shifted=supplied.clone();shifted[0].mentions.insert(0,(0,5));
    let observed=bank_observations(&plan,&context,&shifted).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&plan,&shifted,
        &mut JointObjective::zero(&device,0));
    assert_eq!(targets.labels(0),&[1],"a linked bank entity still contains a legitimate gold alias");
    let mut gold=JointGoldHost::default();
    joint_gold(&context,&targets,&JointSpans::new(),&documents[0],&observed,&mut gold);
    assert_eq!(gold.weight.len(),1,"legal selected bank endpoints condition every known relation, including unannotated aliases");
    assert_eq!(gold.known,vec![true,false,false,false,false]);
    let mut missed=supplied;missed[1].mentions=vec![(0,5)];
    let mut result=JointObjective::zero(&device,0);
    let targets=pair_targets(&config,&[example],&documents,&plan,&missed,&mut result);
    assert!((0..2).all(|query|targets.relation_weight(query)==0.0));assert_eq!(result.unavailable,1);
}

#[test]
fn exp004_a5_dropped_entity_makes_gold_unavailable_even_when_no_pair_survives_cpu() {
    let (example,config)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (documents,context,mut bank)=host_bank(&example,&device);
    bank.documents[0][0].entities.truncate(1);bank.entities.truncate(1);
    let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
    let plan=SlotPlan::new(&layout,&bank.documents,&Candidates::AllOrderedPairs).unwrap();
    let documents=pair_documents(&documents,&plan);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),
        mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    let mut result=JointObjective::zero(&device,0);
    let targets=pair_targets(&config,&[example.clone()],&documents,&plan,&supplied,&mut result);
    assert_eq!(plan.slot_count(),0);assert_eq!(targets.tensors(&device).weights.dims(),[1,0]);
    assert_eq!(result.unavailable,example.record.relations.len());
    assert_eq!(result.supervised,0,"dropping a gold endpoint must not generate a negative relation target");
}

#[test]
fn exp004_a5_pair_padding_is_independent_for_unequal_rows_and_reuses_128_slot_shapes_cpu() {
    let device=Device::ndarray();
    let layout=DocumentLayout::packed(vec![vec![3],vec![3],vec![]],3);
    let document=|count|DocumentEntities {entities:(0..count).map(|_|Entity::provided(vec![dre_relations::TokenSpan::new(0,1)])).collect()};
    let banks=vec![vec![document(32)],vec![document(2)],vec![]];
    let plans=(0..2).map(|row|pair_group_plan(&layout,&banks,&[row]).unwrap()).collect::<Vec<_>>();
    assert_eq!(plans.iter().map(SlotPlan::slots_per_row).collect::<Vec<_>>(),vec![1024,128]);
    let real=plans.iter().map(SlotPlan::slot_count).sum::<usize>();
    let padded=plans.iter().map(SlotPlan::slots_per_row).sum::<usize>();
    assert_eq!(real,994);assert!(padded<real+2*dre_relations::PAIR_SLOT_GRANULE);
    assert_eq!(dre_relations::pair_axis_bucket(0),0);
    assert_eq!(dre_relations::pair_axis_bucket(128),128);
    assert_eq!(dre_relations::pair_axis_bucket(129),256);
    assert_eq!(plans[1].tensors(&device).slot_valid.dims()[1],128);
    assert_eq!(pair_group_plan(&layout,&banks,&[2]).unwrap().slots_per_row(),0,"empty execution rows allocate no pair slots");
}

#[test]
fn exp004_a5_pair_groups_limit_padding_without_capping_supplied_banks_cpu() {
    let document=|count|DocumentEntities {entities:(0..count)
        .map(|_|Entity::provided(vec![dre_relations::TokenSpan::new(0,1)])).collect()};
    let banks=[vec![document(32)],vec![document(2)],vec![document(31)],vec![document(33)],vec![document(1)],vec![]];
    let layout=DocumentLayout::packed(banks.iter().map(|documents|vec![1;documents.len()]).collect(),1);
    let groups=pair_row_groups(&banks);
    assert_eq!(groups,vec![vec![4],vec![1],vec![0,2,3]]);
    let mut seen=Vec::new();
    let mut total_real=0;let mut total_padded=0;
    for rows in groups {
        let plan=pair_group_plan(&layout,&banks,&rows).unwrap();
        let real=plan.slot_count();let padded=plan.batch()*plan.slots_per_row();
        assert!(padded<=real+128*rows.len()||padded*4<=real*5);
        total_real+=real;total_padded+=padded;
        for (row,&original) in rows.iter().enumerate() {
            let entities=banks[original][0].entities.len();
            assert_eq!(plan.rows()[row].len(),entities*entities.saturating_sub(1));
            seen.push(original);
        }
    }
    seen.sort_unstable();assert_eq!(seen,vec![0,1,2,3,4],"physical padding rows create no pair chain");
    assert!(total_padded<=total_real+128*4||total_padded*4<=total_real*5);
    assert!(pair_row_groups(&[]).is_empty());
    // Small-row granules and a larger group's 25% allowance must not add beyond the microbatch limit.
    let mixed=[vec![document(2)],vec![document(29)],vec![document(30)],vec![document(34)]];
    assert_eq!(pair_row_groups(&mixed),vec![vec![0],vec![1,2],vec![3]]);
}

#[test]
fn exp004_a5_grouped_pair_rows_source_views_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_grouped_pair_rows_source_views_cpu")) {return;}
    let device=Device::ndarray().autodiff();device.seed(8117);
    let denoiser=dre_relations::AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(2).with_circuit_states(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2;5],2),&device);
    let plan=SlotPlan::queries(&layout.host,&vec![vec![2];5]).unwrap();
    let docs=(0..5).map(|row|SourcePointerDocument {row,document:0,first_token:0,text:"ab",
        token_offsets:&[(0,1),(1,2)]}).collect::<Vec<_>>();
    let source=Tensor::<3>::from_data(TensorData::new((0..40).map(|index|index as f32/41.0).collect::<Vec<_>>(),[5,2,4]),&device).require_grad();
    let context=SourcePointerContext::new(&plan,source.clone(),&docs,denoiser.pointer_head.none.val()).unwrap();
    let cache=denoiser.prepare(source.clone()*0.7,source.clone(),&layout);
    let mut counts=[0.0f32;5];let mut loss=Tensor::zeros([1],&device);
    for rows in [vec![0,1,2,3,4],vec![1,2,3],vec![4],vec![0,2,4],vec![4,1]] {
        let selected_layout=DocumentLayout::one_document_per_row(&vec![2;rows.len()],2);
        let plan=SlotPlan::queries(&selected_layout,&vec![vec![2];rows.len()]).unwrap();
        let selected=context.for_rows_plan(&rows,&plan).unwrap();let banks=cache.rows_view(&rows);
        let expected=|value:Tensor<3>|Tensor::cat(rows.iter().map(|&row|value.clone().slice([row..row+1])).collect(),0);
        for (actual,original) in [(selected.h_final.clone(),context.h_final.clone()),(selected.values.clone(),context.values.clone()),
            (banks.evidence_values,cache.evidence_values.clone()),(banks.evidence_start_keys,cache.evidence_start_keys.clone()),
            (banks.evidence_end_keys,cache.evidence_end_keys.clone())] {
            assert_eq!(host(actual),host(expected(original)));
        }
        for (actual,original) in [(banks.early_bank.key,cache.early_bank.key.clone()),(banks.early_bank.value,cache.early_bank.value.clone()),
            (banks.final_bank.key,cache.final_bank.key.clone()),(banks.final_bank.value,cache.final_bank.value.clone())] {
            let expected=Tensor::cat(rows.iter().map(|&row|original.clone().slice([row..row+1])).collect(),0);
            assert_eq!(host(actual),host(expected));
        }
        let expected_bytes=Tensor::cat(rows.iter().map(|&row|context.byte_outside.clone().slice([row..row+1])).collect(),0);
        assert_eq!(selected.byte_outside.to_data().try_to_vec::<bool>().unwrap(),expected_bytes.to_data().try_to_vec::<bool>().unwrap());
        for (row,&original) in rows.iter().enumerate() {
            assert_eq!(selected.token_offsets[row],context.token_offsets[original]);counts[original]+=1.0;
            assert_eq!(selected.span_endpoints(row,0,0,2),context.span_endpoints(original,0,0,2));
        }
        let bytes=denoiser.pointer_head.byte_logits(Tensor::ones([rows.len(),2,4],&device),&selected,
            Tensor::<2,Int>::zeros([rows.len(),2],&device));
        let expected=Tensor::cat(rows.iter().map(|&row|denoiser.pointer_head.byte_logits(Tensor::ones([1,2,4],&device),
            &context.slot_view(row,0..2),Tensor::<2,Int>::zeros([1,2],&device))).collect(),0);
        for (actual,expected) in host(bytes).into_iter().zip(host(expected)) {
            assert!(actual==expected||(actual-expected).abs()<1e-6);
        }
        loss=loss+selected.h_final.sum();
    }
    let gradients=loss.backward();let gradient=host(source.grad(&gradients).unwrap());
    for (row,&count) in counts.iter().enumerate() {assert_eq!(&gradient[row*8..(row+1)*8],&[count;8]);}
}

#[test]
fn exp004_a5_grouped_pair_rows_match_values_decisions_rng_and_gradients_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_grouped_pair_rows_match_values_decisions_rng_and_gradients_cpu")) {return;}
    pair_rows_case(false);
}

#[test]
fn exp004_a5_grouped_pair_rows_active_dropout_replays_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_grouped_pair_rows_active_dropout_replays_cpu")) {return;}
    pair_rows_case(true);
}

fn pair_rows_case(replay:bool) {
    use burn::tensor::Distribution;
    use rand::Rng;
    let device=Device::ndarray().autodiff();device.seed(20261024);
    let (mut example,mut config)=super::super::exp004_tests::example();
    config.guidance.energy_enabled=true;config.train.energy_rank_weight=0.1;
    config.guidance.energy_rerank_candidates=4;
    let config=config.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(2),0).unwrap();
    // Two evidence alternatives exercise the same document-local draws after rows are grouped.
    let mut alternative=example.gold.iter().find(|gold|gold.label==1).unwrap().clone();
    for gold in &mut example.gold {if gold.label==1 {gold.evidence=Some(dre_relations::TokenSpan::new(0,1));}}
    alternative.evidence=Some(dre_relations::TokenSpan::new(1,2));example.gold.push(alternative);
    let examples=(0..4).map(|index| {let mut example=example.clone();example.record.id=format!("pair-group-{index}");example}).collect::<Vec<_>>();
    let mut model=config.init(&device).unwrap();model.pairs=pair_parameters_for_phase(model.pairs,2);
    model.visit(&mut InitializeParameters);
    let length=example.tokenized.len();let tokens=2*length;let hidden=config.denoiser.hidden;
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![length,length],vec![length],vec![length],vec![]],tokens),&device);
    let counts=[vec![2,2],vec![2],vec![2],vec![]];
    let source_plan=SlotPlan::queries(&layout.host,&counts).unwrap();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let source_documents=[(0,0,0),(0,1,1),(1,0,2),(2,0,3)].map(|(row,document,index)|SourcePointerDocument {
        row,document,first_token:document*length,text:&examples[index].record.text,token_offsets:&offsets,
    });
    let documents=[(0,0,0),(0,1,1),(1,0,2),(2,0,3)].map(|(row,document,example)|PackedDocument {
        example,row,document,first_token:document*length,queries:document*2..document*2+2,provided:true,
    });
    let source_values=(0..4*tokens*hidden).map(|index|((index*17%101) as f32-50.0)/97.0).collect::<Vec<_>>();
    let run=|grouped:bool,dropout:bool| {
        let mut model=model.clone();
        for mlp in [&mut model.fact_output_decider.mlp,&mut model.duplicate_fact_detector.mlp] {
            assert_eq!(mlp.first_dropout.prob,0.1);assert_eq!(mlp.second_dropout.prob,0.1);
            // Layout equivalence uses identical (all-kept) masks; the separate replay case retains p=0.1.
            if !dropout {mlp.first_dropout.prob=0.0;mlp.second_dropout.prob=0.0;}
        }
        device.seed(8117);
        let source=Tensor::<3>::from_data(TensorData::new(source_values.clone(),[4,tokens,hidden]),&device).require_grad();
        let early=(source.clone()*0.7+0.1).detach().require_grad();
        let context=SourcePointerContext::new_padded(&source_plan,source.clone(),&source_documents,
            model.denoiser.pointer_head.none.val(),32).unwrap();
        let cache=model.denoiser.prepare(early.clone(),source.clone(),&layout);
        let bank_counts=[vec![3,2],vec![2],vec![3],vec![]];
        let banks=bank_counts.iter().enumerate().map(|(row,counts)|counts.iter().enumerate().map(|(document,&count)| {
            DocumentEntities {entities:example.record.entities[..count].iter().map(|entity| {
                let mention=&entity.mentions[0];let [start,end]=context.span_endpoints(row,document,mention.start,mention.end)[0];
                Entity::provided(vec![dre_relations::TokenSpan::new(start.token-document*length,end.token+1-document*length)])
            }).collect()}
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        let supplied=documents.iter().flat_map(|document| {
            example.record.entities[..bank_counts[document.row][document.document]].iter().enumerate().map(move |(entity,record)|
                ProvidedEntity {row:document.row,document:document.document,entity,id:format!("e{entity}"),
                    mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),facts:None})
        }).collect::<Vec<_>>();
        let groups=if grouped {pair_row_groups(&banks)}else{vec![vec![0],vec![1],vec![2]]};
        if grouped {assert_eq!(groups,vec![vec![0,1,2]],"unequal pair counts [8,2,6] share one chain in original source order");}
        let mut values=BTreeMap::<usize,Vec<Vec<f32>>>::new();let mut decisions=BTreeMap::<usize,Vec<Vec<i32>>>::new();
        let mut rng_states=BTreeMap::new();let mut losses=vec![Tensor::zeros([1],&device);5];
        let mut head_counts=[0;8];let mut calls=0;
        for rows in groups {
            let plan=pair_group_plan(&layout.host,&banks,&rows).unwrap();
            let context=context.for_rows_plan(&rows,&plan).unwrap();let cache=cache.rows_view(&rows);
            let docs=rows.iter().enumerate().flat_map(|(row,&original)|documents.iter().filter(move |document|document.row==original)
                .map(move |document|PackedDocument {example:document.example,row,document:document.document,
                    first_token:document.first_token,queries:document.queries.clone(),provided:true})).collect::<Vec<_>>();
            let docs=pair_documents(&docs,&plan);
            let supplied=rows.iter().enumerate().flat_map(|(row,&original)|supplied.iter().filter(move |entity|entity.row==original)
                .cloned().map(move |mut entity| {entity.row=row;entity})).collect::<Vec<_>>();
            let source_docs=rows.iter().enumerate().flat_map(|(row,&original)|source_documents.iter().filter(move |document|document.row==original)
                .map(move |document|SourcePointerDocument {row,..*document})).collect::<Vec<_>>();
            let observed=bank_observations(&plan,&context,&supplied).unwrap();
            let targets=pair_targets(&config,&examples,&docs,&plan,&supplied,
                &mut JointObjective::zero(&device,0));
            let slots=plan.tensors(&device);let pairs=model.pairs.forward(context.h_final.clone(),&slots);
            let uniforms=refinement_rng::proposal_uniforms(&examples,&docs,&plan,None,23,19,7,3,10,&device);
            let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,
                context:&context,observed:&observed,proposal_uniforms:&uniforms},&config.schedule(),&config.train.denoiser,
                config.no_relation_label(),RefinementWindow {first_round:3,end_round:10,spans_only:false},None).unwrap();
            calls+=refinement.rounds.len();
            for (row,&original) in rows.iter().enumerate() {
                let count=plan.rows()[row].len();let row_values=values.entry(original).or_default();
                for uniform in &uniforms {row_values.push(host(uniform.clone().slice([row..row+1,0..count,0..5])));}
                for round in &refinement.rounds {
                    let view=round.slot_view(row,0..count);
                    for tensor in [&view.output.hidden,&view.output.annotations.relation,&view.output.annotations.evidence_start,
                        &view.output.annotations.evidence_end,view.conditional_relation(),&view.dependence] {
                        row_values.push(host(tensor.clone()));
                    }
                    for tensor in view.conditional_tokens() {row_values.push(host(tensor.clone()));}
                    let row_decisions=decisions.entry(original).or_default();
                    for tensor in [&view.committed,&view.candidates,&view.commit.known] {
                        row_decisions.push(tensor.to_data().try_to_vec::<bool>().unwrap().into_iter().map(i32::from).collect());
                    }
                    row_decisions.push(view.proposals.to_data().try_to_vec_as::<i32>().unwrap());
                    row_decisions.push(view.commit.values.to_data().try_to_vec_as::<i32>().unwrap());
                }
            }
            let boundary=learned_heads::BoundaryGoldSpans::new();let omitted=learned_heads::OmittedGold::new();
            let heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model:&model,config:&config,plan:&plan,pairs:&pairs,
                context:&context,refinement:&refinement,examples:&examples,documents:&docs,source_documents:&source_docs,
                boundary_gold:&boundary,omitted_gold:&omitted,provided:true,profile_context:profile::Context::default()},Some(&supplied)).unwrap();
            losses[0]=losses[0].clone()+heads.fact;losses[1]=losses[1].clone()+heads.duplicate;
            for index in 0..4 {head_counts[index]+=heads.known[index];head_counts[4+index]+=heads.positive[index];}
            let rank=heads.rank_cache.unwrap();
            let mut rank_rngs=document_rngs(&examples,&docs,23,19,7,7);
            losses[2]=losses[2].clone()+crate::guidance::energy_training_losses(&model.energy,&config,rank.local_energy,
                &plan,&targets,rank.proposal,&mut rank_rngs).unwrap().sum();
            let mut merged=JointGoldHost::default();
            for document in &docs {joint_gold(&context,&targets,&JointSpans::new(),document,&observed,&mut merged);}
            assert!(!merged.weight.is_empty(),"known pair labels exercise the conditional joint objective");
            let groups=merged.weight.len();let gold=joint_events(merged,&device);
            for round in &refinement.rounds {
                let (loss,count)=round.circuit.joint_nll_from_call(&gold,&round.supplied);assert_eq!(count,groups);
                losses[4]=losses[4].clone()+loss/10.0;
            }
            let loss_documents=docs.iter().map(|document|QueryLossDocument {row:document.row,queries:document.queries.clone(),
                pointer_alternatives:vec![std::array::from_fn(|_|Vec::new());document.queries.len()],
                pointer_weights:vec![[0.0;4];document.queries.len()],mentions:Vec::new()}).collect::<Vec<_>>();
            let mut rngs=document_rngs(&examples,&docs,23,19,7,6);
            let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&targets,&loss_documents,
                &config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
            losses[3]=losses[3].clone()+loss.evidence;
            for ((document,rng),rank_rng) in docs.iter().zip(&mut rngs).zip(&mut rank_rngs) {
                rng_states.insert(document.example,(rng.random::<u64>(),rank_rng.random::<u64>()));
            }
        }
        let loss_values=host(Tensor::cat(losses.clone(),0)/4.0);
        let next_device_rng=host(Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
        let gradients=(Tensor::cat(losses,0).sum()/4.0).backward();
        let mut gradient_values=vec![host(source.grad(&gradients).unwrap()),host(early.grad(&gradients).unwrap())];
        struct Collect<'a> {gradients:&'a GradientsParams,values:&'a mut Vec<Vec<f32>>}
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                self.values.push(self.gradients.get::<D>(param.id).map(host).unwrap_or_default());
            }
        }
        let parameters=GradientsParams::from_grads(gradients,&model);
        model.visit(&mut Collect {gradients:&parameters,values:&mut gradient_values});
        (values,decisions,rng_states,loss_values,next_device_rng,gradient_values,head_counts,calls)
    };
    if replay {
        assert_eq!(run(true,true),run(true,true),"active p=0.1 dropout reproduces values, decisions, RNG and gradients from the step seed");
        return;
    }
    let (old_values,old_decisions,old_rngs,old_losses,old_device_rng,old_gradients,old_counts,old_calls)=run(false,false);
    let (new_values,new_decisions,new_rngs,new_losses,new_device_rng,new_gradients,new_counts,new_calls)=run(true,false);
    assert_eq!((old_calls,new_calls),(21,7));
    for (row,old) in &old_decisions {
        let new=&new_decisions[row];assert_eq!(old.len(),new.len());
        for (index,(old,new)) in old.iter().zip(new).enumerate() {
            let differences=old.iter().zip(new).enumerate().filter(|(_,pair)|pair.0!=pair.1).collect::<Vec<_>>();
            assert!(differences.is_empty(),"row {row}, round {}, decision {}: {differences:?}",index/8,index%8);
        }
    }
    assert_eq!(old_counts,new_counts);
    assert_eq!(old_rngs,new_rngs,"ranking and multi-alternative evidence draws stay document-local");
    assert_eq!(old_device_rng,new_device_rng,"grouping consumes no additional device RNG");
    let close=|old:&[f32],new:&[f32],name:&str| {
        assert_eq!(old.len(),new.len(),"{name}");
        for (&old,&new) in old.iter().zip(new) {
            assert!(old==new||old.is_finite()&&new.is_finite()&&(old-new).abs()<=2e-5+2e-4*old.abs(),"{name}: {old} != {new}");
        }
    };
    assert_eq!(old_values.keys().collect::<Vec<_>>(),new_values.keys().collect::<Vec<_>>());
    for (row,old) in old_values {let new=&new_values[&row];assert_eq!(old.len(),new.len());
        for (old,new) in old.iter().zip(new) {close(old,new,"round values");}}
    close(&old_losses,&new_losses,"document-normalized losses");
    assert_eq!(old_gradients.len(),new_gradients.len());
    for (old,new) in old_gradients.iter().zip(&new_gradients) {close(old,new,"source/model gradients");}
    assert!(old_gradients[0].iter().any(|value|value.abs()>1e-8));
    assert!(old_gradients[1].iter().any(|value|value.abs()>1e-8));
}

#[test]
fn a5_bank_mix_and_global_proposal_streams_replay_across_retry_resume_cpu() {
    let (example,_)=super::super::exp004_tests::example();
    let device=Device::ndarray();let (documents,_,bank)=host_bank(&example,&device);
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len()),&[vec![2]]).unwrap();
    let pair_plan=bank.plan(&DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len())).unwrap();
    let before=refinement_rng::proposal_uniforms(std::slice::from_ref(&example),&documents,&plan,None,17,23,7,0,3,&device);
    let after=refinement_rng::proposal_uniforms(std::slice::from_ref(&example),&documents,&pair_plan,None,17,23,7,3,10,&device);
    let mut unrelated=StdRng::seed_from_u64(123);
    for _ in 0..100 {let _:u64=rand::Rng::random(&mut unrelated);}
    let host_draws=|draws:Vec<Tensor<3>>|draws.into_iter().map(host).collect::<Vec<_>>();
    assert_eq!(host_draws(before.clone()),host_draws(refinement_rng::proposal_uniforms(std::slice::from_ref(&example),&documents,&plan,None,17,23,7,0,3,&device)));
    assert_eq!(host_draws(after),host_draws(refinement_rng::proposal_uniforms(std::slice::from_ref(&example),&documents,&pair_plan,None,17,23,7,3,10,&device)));
    assert_eq!(before.len(),3,"every call gets indexed field draws, including the span cap");
    let mut counts=[0;2];
    for occurrence in 0..4096 {
        let early=refinement_rng::gold_bank(&example,17,23,occurrence,999_999);
        let late=refinement_rng::gold_bank(&example,17,23,occurrence,1_000_000);
        assert!(!late||early);counts[0]+=usize::from(early);counts[1]+=usize::from(late);
        assert_eq!(early,refinement_rng::gold_bank(&example,17,23,occurrence,999_999));
    }
    assert!((1900..2200).contains(&counts[0]));assert!((900..1150).contains(&counts[1]));
}

fn any_gradient(module:&impl Module,gradients:&GradientsParams)->bool {
    struct Visitor<'a> {gradients:&'a GradientsParams,nonzero:bool}
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(gradient)=self.gradients.get::<D>(param.id) {
                let values=host(gradient);assert!(values.iter().all(|value|value.is_finite()));
                self.nonzero|=values.iter().any(|&value|value!=0.0);
            }
        }
    }
    let mut visitor=Visitor {gradients,nonzero:false};module.visit(&mut visitor);visitor.nonzero
}

fn full_fixture(device:&Device)->(ProductionExample,RelationExtractorConfig,RelationExtractor,PlannedMicrobatch) {
    device.seed(9401);let (mut example,mut old)=super::super::exp004_tests::example();
    old.encoder.backbone.lngram.routes=1;old.encoder.backbone.lngram.bits_per_route=2;old.encoder.backbone.lngram.memory_dim=4;
    old.denoiser.source_queries.minimum=2;old.denoiser.source_queries.density_numerator=1;old.denoiser.source_queries.density_denominator=4096;
    old.guidance.energy_enabled=false;old.train.energy_rank_weight=0.0;
    // The same three committed updates all exercise the seven-call supplied relation layout.
    example.record.id=(0..10000).map(|index|format!("a5-cpu-updates-{index}")).find(|id| {
        let mut candidate=example.clone();candidate.record.id=id.clone();(0..3).all(|step|refinement_rng::gold_bank(&candidate,17,step,0,0))
    }).unwrap();
    let mention=dre_relations::mention_head::MentionHeadConfig::new(2).with_score_threshold(1e9);
    let config=old.grow_a4(mention,0).unwrap();
    let encoder=old.encoder.init(device).unwrap();let (encoder,_)=encoder.grow_a4(&old.encoder,device).unwrap();
    let mut model=config.init(device).unwrap();model.encoder=encoder;
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    model.visit(&mut InitializeParameters);
    let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:example.tokenized.len(),slots_per_row:2,oversized_document:false};
    (example,config,model,physical)
}

fn forward(model:&RelationExtractor,config:&RelationExtractorConfig,example:&ProductionExample,physical:&PlannedMicrobatch,
    step:usize,consumed:u64,device:&Device)->JointObjective {
    device.seed(seed(17,step,0));
    phase2_objective(model,config,std::slice::from_ref(example),physical,step,17,consumed,0,3,1,device).unwrap()
}

#[test]
fn exp004_a5_pair_rollouts_keep_second_source_row_documents_and_gradients_cpu() {
    let device=Device::ndarray().autodiff();let (first,config,model,mut physical)=full_fixture(&device);
    let mut second=first.clone();
    second.record.id=(0..10000).map(|index|format!("a5-second-row-{index}")).find(|id| {
        let mut candidate=second.clone();candidate.record.id=id.clone();
        refinement_rng::gold_bank(&candidate,17,0,1,0)
    }).unwrap();
    physical.placement=vec![vec![0],vec![1],vec![],vec![]];
    let objective=phase2_objective(&model,&config,&[first,second],&physical,0,17,0,0,3,2,&device).unwrap();
    assert_eq!(objective.provided_documents,2);assert_eq!(objective.proposed_documents,0);
    assert_eq!(objective.slots,16,"four source queries plus two independent six-pair gold rows");
    assert_eq!(objective.unavailable,0);
    assert!(host(objective.total.clone())[0].is_finite());
    let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
    assert!(any_gradient(&model.encoder,&gradients));
    assert!(any_gradient(&model.denoiser,&gradients));
    assert!(any_gradient(&model.fact_output_decider,&gradients));
}

#[test]
fn exp004_a5_training_updates_are_finite_replay_and_train_new_blocks_cpu() {
    let device=Device::ndarray().autodiff();let (example,config,mut model,physical)=full_fixture(&device);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();let mut consumed=0;
    for step in 0..2 {
        let objective=forward(&model,&config,&example,&physical,step,consumed,&device);
        let losses=host(Tensor::cat(vec![objective.total.clone(),objective.joint_nll.clone(),objective.pointer.clone(),objective.mention.clone()],0));
        assert!(losses.iter().all(|value|value.is_finite())&&losses.iter().all(|&value|value>0.0),"{losses:?}");
        assert!(objective.joint_known_queries>0);
        let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
        assert!(any_gradient(model.mention_head.as_ref().unwrap(),&gradients));assert!(any_gradient(&model.denoiser,&gradients));
        for index in dre_encoder::A5_NEW_BLOCKS {
            let block=&model.encoder.backbone.stages[index];
            assert!(any_gradient(&block.ohc,&gradients),"new wrapper {} learns on the first call",index+1);
            if step>0 {assert!(any_gradient(&block.operator,&gradients),"new operator {} learns after its first update",index+1);}
        }
        let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite()&&norm>0.0);
        consumed+=objective.tokens as u64;
        model=optimizer.step(1e-4,model,gradients);
    }
    // Reconstruct the module from its saved record, rather than sharing the uninterrupted module's tensors.
    let record=model.clone().into_record();let mut resumed=config.init(&device).unwrap().load_record(record);
    resumed.pairs=pair_parameters_for_phase(resumed.pairs,2);
    let path=std::env::temp_dir().join(format!("dre-a5-training-optimizer-{}.burnpack",std::process::id()));
    optimizer.save(&path).unwrap();
    let restored_optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();
    let mut restored_optimizer=restored_optimizer.load(&path).unwrap();
    let first=forward(&model,&config,&example,&physical,2,consumed,&device);
    let expected=host(first.total.clone());
    let replay=forward(&model,&config,&example,&physical,2,consumed,&device);
    assert_eq!(expected,host(replay.total),"a discarded nonfinite attempt must not advance any objective RNG stream");
    let restored=forward(&resumed,&config,&example,&physical,2,consumed,&device);
    assert_eq!(expected,host(restored.total.clone()),"resumed model and committed token clock reproduce the next objective");
    let gradients=GradientsParams::from_grads(first.total.backward(),&model);
    let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite());
    model=optimizer.step(1e-4,model,gradients);
    let restored_gradients=GradientsParams::from_grads(restored.total.backward(),&resumed);
    let (restored_gradients,_,norm)=clip_and_split(&resumed,restored_gradients,&HashSet::new(),1.0);assert!(norm.is_finite());
    resumed=restored_optimizer.step(1e-4,resumed,restored_gradients);
    assert_eq!(fingerprint(&model),fingerprint(&resumed),"restored Adam moments and RNG streams reproduce every updated tensor");
    // Burn reads saved optimizer tensors lazily; retain the backing file through the replayed update.
    std::fs::remove_file(path).unwrap();
    model.mention_head.as_mut().unwrap().output.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    let invalid=forward(&model,&config,&example,&physical,3,consumed,&device);
    assert!(host(invalid.total)[0].is_nan(),"nonfinite mention decoding reaches the existing objective recovery rather than returning an unrelated decode error");
    assert_eq!(invalid.supervised,0);
}

fn fingerprint(model:&RelationExtractor)->Vec<u8> {
    use sha2::{Digest,Sha256};
    struct Visitor(Sha256);
    impl ModuleVisitor for Visitor {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            for value in host(param.val()) {self.0.update(value.to_le_bytes());}
        }
    }
    let mut visitor=Visitor(Sha256::new());model.visit(&mut visitor);visitor.0.finalize().to_vec()
}

/// Independent leaves make the production event/reduction expectations a hand calculation.
fn uniform_training_fixture(device:&Device)->(dre_relations::AnnotationDenoiser,SlotPlan,SourcePointerContext,Vec<PackedDocument>) {
    let mut model=dre_relations::AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).with_circuit_states(1).with_refinement_steps(10).with_max_refinement_steps(10).init(device);
    model.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,1],device));
    for endpoint in &mut model.joint_circuit.endpoints {
        endpoint.weight=Param::from_tensor(Tensor::zeros([4,1],device));
        endpoint.bias=Some(Param::from_tensor(Tensor::zeros([1],device)));
    }
    let layout=DocumentLayout::packed(vec![vec![2,2,1]],5);
    let plan=SlotPlan::queries(&layout,&[vec![2,1,0]]).unwrap().with_slot_padding(4);
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,5,4],device),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument {row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument {row:0,document:2,first_token:4,text:"e",token_offsets:&[(0,1)]},
    ],model.pointer_head.none.val()).unwrap();
    let documents=(0..3).map(|document|PackedDocument {example:document,row:0,document,first_token:[0,2,4][document],
        queries:[0..2,2..3,3..3][document].clone(),provided:false}).collect();
    (model,plan,context,documents)
}

fn uniform_training_rounds(model:&dre_relations::AnnotationDenoiser,plan:&SlotPlan,context:&SourcePointerContext,
    observed:&[[Option<PointerEndpoint>;4]],window:RefinementWindow)
    ->(QueryRefinement,Vec<Tensor<3>>,Vec<[Tensor<3>;4]>) {
    use dre_relations::pointer::{PointerState,PointerStepOutput,PointerLogits};
    use dre_relations::commitment::CommitState;
    let device=context.values.device();let slots=plan.tensors(&device);
    let initial_pointers=PointerState::initial(context,observed).unwrap();let mut pointers=initial_pointers.clone();
    let mut annotations=dre_relations::SoftState::initial(plan,&slots,3,None,&device);
    let mut commit=CommitState::empty(1,4,&device);let tables=model.joint_circuit.endpoint_tables(context);
    let supplied=initial_pointers.circuit_evidence(&slots.slot_valid);
    let schedule=dre_relations::DenoiseSchedule {steps:10,eta:0.5,temperature:1.0,slot_chunk:4};
    let mut rounds=Vec::new();let mut relations=Vec::new();let mut tokens=Vec::new();
    for round in window.first_round..window.end_round {
        let relation=Tensor::<3>::zeros([1,4,3],&device).require_grad();
        let token:[Tensor<3>;4]=std::array::from_fn(|_|Tensor::zeros([1,4,6],&device).require_grad());
        let mut logits=PointerLogits::empty(1,4,context);
        logits.token=std::array::from_fn(|field|token[field].clone().mask_fill(context.outside.clone(),f32::NEG_INFINITY));
        logits.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,4,4],&device).require_grad());
        let output=PointerStepOutput {hidden:Tensor::zeros([1,4,4],&device),
            annotations:dre_relations::StepOutput {relation:relation.clone(),evidence_start:Tensor::zeros([1,4,5],&device),
                evidence_end:Tensor::zeros([1,4,5],&device)},pointers:logits};
        let output=dre_relations::diffusion_scheduler::refinement_transition_window(&annotations,&pointers,output,&mut commit,
            context,model,&tables,&supplied,&schedule,0,&slots.slot_valid,round,&Tensor::full([1,4,5],0.5,&device),true,window);
        annotations=output.annotations.clone();pointers=output.pointers.clone();rounds.push(output);
        relations.push(relation);tokens.push(token);
    }
    (QueryRefinement {rounds,initial_pointers,commit},relations,tokens)
}

#[test]
fn a5_joint_rounds_use_ten_logical_document_reduction_and_supplied_only_gradients_cpu() {
    let device=Device::ndarray().autodiff();let (model,plan,context,documents)=uniform_training_fixture(&device);
    let point=|token,end|PointerEndpoint {token,byte_offset:usize::from(end)};
    let span=|token|SpanTarget {start:point(token,false),end:point(token,true)};
    let mut supervision=vec![QuerySupervision::default();4];
    supervision[0]=QuerySupervision {labels:vec![1],relation_weight:1.0,..Default::default()};
    let span_targets=RelationTargets::from_queries(&plan,&supervision,3,0);
    let span_choices=JointSpans::from([((0,0,0),vec![span(0)]),((0,0,1),vec![span(1)]),((0,1,0),vec![span(0)])]);
    let observed=vec![[None;4];4];
    let (span_rounds,span_relations,span_tokens)=uniform_training_rounds(&model,&plan,&context,&observed,
        RefinementWindow {first_round:0,end_round:3,spans_only:true});
    let mut result=JointObjective::zero(&device,0);let mut gold=JointGoldHost::default();
    for document in &documents {joint_gold(&context,&span_targets,&span_choices,document,&observed,&mut gold);}
    assert_eq!(gold.weight,vec![0.5,0.5],"ordinary partial events share the document mean without invented labels");
    add_joint_rounds(&mut result,&span_rounds,gold,3,10,0);
    let observed=vec![
        [Some(point(0,false)),Some(point(0,true)),Some(point(1,false)),Some(point(1,true))],
        [Some(point(0,false)),Some(point(0,true)),Some(point(1,false)),Some(point(1,true))],
        [Some(point(2,false)),Some(point(2,true)),Some(point(3,false)),Some(point(3,true))],[None;4]];
    supervision[0]=QuerySupervision {labels:vec![1,2,1],relation_weight:1.0,..Default::default()};
    supervision[1]=QuerySupervision {labels:vec![0],relation_weight:0.25,..Default::default()};
    supervision[2]=QuerySupervision {labels:vec![1],relation_weight:1.0,..Default::default()};
    let pair_targets=RelationTargets::from_queries(&plan,&supervision,3,0);
    let (pair_rounds,pair_relations,pair_tokens)=uniform_training_rounds(&model,&plan,&context,&observed,
        RefinementWindow {first_round:3,end_round:10,spans_only:false});
    let mut gold=JointGoldHost::default();
    for document in &documents {joint_gold(&context,&pair_targets,&JointSpans::new(),document,&observed,&mut gold);}
    assert_eq!(gold.weight,vec![0.8,0.2,1.0],"class balance normalizes independently inside each document");
    add_joint_rounds(&mut result,&pair_rounds,gold,3,10,3);
    let expected=(3.0*3.5*3.0f64.ln()+7.0*(0.8*1.5f64.ln()+0.2*3.0f64.ln()+3.0f64.ln()))/30.0;
    assert!((f64::from(host(result.joint_nll.clone())[0])-expected).abs()<2e-6);
    assert_eq!(result.joint_known_queries,5,"eligible events count once, not once per alternative or call");
    let round_values=host(result.joint_round_metrics.clone().reshape([JOINT_METRIC_VALUES]));
    let round_values=std::array::from_fn(|index|f64::from(round_values[index]));
    let report=joint_round_report(&round_values);
    let metrics=report["rounds"].as_array().unwrap();
    assert_eq!(metrics.len(),10);
    let summed=metrics.iter().map(|round|round["joint_nll"].as_f64().unwrap()).sum::<f64>();
    assert!((summed-f64::from(host(result.joint_nll.clone())[0])).abs()<2e-6);
    assert_eq!(metrics[0]["candidates"],12,"padding never adds candidates");
    assert_eq!(metrics[3]["committed"],3,"all real pair queries commit singleton relation immediately");
    for (index,round) in metrics.iter().enumerate() {
        assert_eq!(round["round"],index+1);
        let committed=round["committed"].as_u64().unwrap();
        assert_eq!(round["candidates"].as_u64().unwrap(),committed+round["deferred"].as_u64().unwrap());
        assert_eq!(round["forced_by_cap"].as_u64().unwrap(),if index==2||index==9 {committed}else{0});
        assert!(round["cap_queries"].as_u64().unwrap()<=committed);
    }
    let no_gold=JointGoldHost::default();let mut unknown=JointObjective::zero(&device,0);
    add_joint_rounds(&mut unknown,&span_rounds,no_gold,3,10,0);
    let unknown_values=host(unknown.joint_round_metrics.reshape([JOINT_METRIC_VALUES]));
    assert_eq!(unknown_values[1],12.0,"unsupervised real queries retain commitment monitoring");
    assert_eq!(unknown_values[0],0.0);
    for (index,round) in pair_rounds.rounds.iter().enumerate() {
        let selected=round.committed.to_data().try_to_vec::<bool>().unwrap();
        assert_eq!(selected.iter().filter(|&&value|value).count(),if index==0 {3}else{0});
    }
    let gradients=result.joint_nll.backward();
    for relation in span_relations.iter().chain(&pair_relations) {
        assert!(host(relation.grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-7),"each supervised call trains relation potentials");
    }
    for fields in span_tokens {for field in fields {
        assert!(host(field.grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-7),"span calls train all endpoint potentials");
    }}
    for fields in pair_tokens {for field in fields {
        assert!(field.grad(&gradients).is_none_or(|gradient|host(gradient).iter().all(|&value|value==0.0)),
            "supplied endpoint neural potentials have exactly zero joint gradient");
    }}
}

#[test]
fn a5_joint_round_metrics_include_unsupervised_cap_counts_cpu() {
    let device=Device::ndarray().autodiff();
    let (model,plan,context,_)=uniform_training_fixture(&device);
    let (rounds,_,_)=uniform_training_rounds(&model,&plan,&context,&vec![[None;4];4],
        RefinementWindow {first_round:2,end_round:3,spans_only:true});
    let mut result=JointObjective::zero(&device,0);
    add_joint_rounds(&mut result,&rounds,JointGoldHost::default(),3,10,2);
    let values=host(result.joint_round_metrics.reshape([JOINT_METRIC_VALUES]));
    let report=joint_round_report(&std::array::from_fn(|index|f64::from(values[index])));
    let cap=&report["rounds"][2];
    assert_eq!(cap["joint_nll"],0.0);
    assert_eq!(cap["candidates"],12);
    assert_eq!(cap["committed"],12);
    assert_eq!(cap["deferred"],0);
    assert_eq!(cap["forced_by_cap"],12);
    assert_eq!(cap["cap_queries"],3);
}

#[test]
fn production_mention_coverage_uses_partial_joint_events_and_only_conditional_bytes_cpu() {
    let device=Device::ndarray().autodiff();let (model,plan,context,_)=uniform_training_fixture(&device);
    let (rounds,relations,tokens)=uniform_training_rounds(&model,&plan,&context,&vec![[None;4];4],
        RefinementWindow {first_round:0,end_round:3,spans_only:true});
    let mention=|token|vec![SpanTarget {start:PointerEndpoint {token,byte_offset:0},end:PointerEndpoint {token,byte_offset:1}}];
    let documents=[QueryLossDocument {row:0,queries:0..2,pointer_alternatives:vec![std::array::from_fn(|_|Vec::new());2],
        pointer_weights:vec![[0.0;4];2],mentions:vec![mention(0)]},
        QueryLossDocument {row:0,queries:2..3,pointer_alternatives:vec![std::array::from_fn(|_|Vec::new())],
        pointer_weights:vec![[0.0;4]],mentions:vec![mention(2)]}];
    let targets=RelationTargets::from_queries(&plan,&vec![QuerySupervision::default();4],3,0);
    let schedule=dre_relations::DenoiseSchedule {steps:10,eta:0.5,temperature:1.0,slot_chunk:4};
    let loss=model.joint_query_batch_loss(rounds,&context,&targets,&documents,&schedule,&mut [StdRng::seed_from_u64(1),StdRng::seed_from_u64(2)],64);
    assert!((host(loss.mention.clone())[0]-2.0*36.0f32.ln()).abs()<2e-5);
    assert_eq!(host(loss.pointer),vec![0.0]);assert_eq!(host(loss.evidence),vec![0.0]);
    let gradients=loss.mention.backward();
    for relation in relations {
        assert!(relation.grad(&gradients).is_none_or(|gradient|host(gradient).iter().all(|value|value.abs()<1e-7)),
            "an unknown relation is integrated, never turned into relation CE");
    }
    for fields in tokens {for field in fields {
        assert!(host(field.grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-7));
    }}
}
