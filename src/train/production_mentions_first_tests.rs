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
    let plan=SlotPlan::new(&layout,&documents,&Candidates::AllOrderedPairs).unwrap();
    let bank=PredictedEntityBank {documents,entities:spans.iter().enumerate().map(|(entity,&span)|PredictedEntity {
        row:0,document:0,entity,id:format!("predicted_{entity}"),mentions:vec![span]}).collect(),mentions:Vec::new(),
        linked_entities_before_cap:vec![vec![2]],
        link_batch:LinkBatch::within_documents(Vec::new()).unwrap(),link_logits:Tensor::zeros([0],device),plan,counts:MentionBankCounts::default()};
    (vec![PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}],context,bank)
}

#[test]
fn exp004_a5_predicted_bank_inputs_never_include_missing_gold_or_gold_metadata_cpu() {
    let (example,_)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let step=(0..100).find(|&step|!refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let (inputs,supplied)=mixed_bank(std::slice::from_ref(&example),&documents,&context,&bank,17,step,0,0,&mut result);
    assert_eq!(result.proposed_documents,1);assert_eq!(result.provided_documents,0);
    assert_eq!(inputs[0][0].entities.len(),2,"the missing gold Bob is not inserted into predicted episodes");
    assert!(supplied.iter().all(|entity|entity.facts.is_none()&&entity.id.starts_with("predicted_")));
    let signature=supplied.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>();
    let mut changed=example.clone();changed.record.entities.reverse();changed.record.relations.clear();changed.gold.clear();
    let (_,replayed)=mixed_bank(&[changed],&documents,&context,&bank,17,step,0,0,&mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(signature,replayed.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>(),
        "released annotations may change loss labels, never predicted bank features");
    let gold_step=(0..100).find(|&step|refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let (gold,_)=mixed_bank(&[example],&documents,&context,&bank,17,gold_step,0,0,&mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(gold[0][0].entities.len(),3,"only designated episodes substitute the legal gold bank");
}

#[test]
fn exp004_a5_partial_pairs_and_proposal_failures_remain_unknown_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();example.record.source="klue".into();
    example.gold.retain(|gold|gold.label!=config.no_relation_label());let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    let documents=pair_documents(&documents,&bank.plan);
    let observed=bank_observations(&bank.plan,&context,&supplied).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&context,&supplied,&observed,
        &mut JointObjective::zero_rounds(&device,0,10)).annotations;
    assert_eq!(targets.labels(0),&[1]);assert_eq!(targets.relation_weight(1),0.0,"unrated reverse pair is not NO_RELATION");
    let mut shifted=supplied.clone();shifted[0].mentions.insert(0,(0,5));
    let observed=bank_observations(&bank.plan,&context,&shifted).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&context,&shifted,&observed,
        &mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(targets.annotations.labels(0),&[1],"a linked bank entity still contains a legitimate gold alias");
    assert_eq!(targets.coupling.relation_weight(0),0.0,"an unannotated supplied byte span is not a gold coupling target, even inside the same token interval");
    let mut missed=supplied;missed[1].mentions=vec![(0,5)];
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let observed=bank_observations(&bank.plan,&context,&missed).unwrap();
    let targets=pair_targets(&config,&[example],&documents,&bank.plan,&context,&missed,&observed,&mut result).annotations;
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
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let targets=pair_targets(&config,&[example.clone()],&documents,&plan,&context,&supplied,&[],&mut result).annotations;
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
    config.denoiser.circuit_states=2;
    config.train.refinement_exploration_probability=0.5;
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
        for mlp in [&mut model.refinement_decider.mlp,&mut model.fact_output_decider.mlp,&mut model.duplicate_fact_detector.mlp] {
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
        let mut rng_states=BTreeMap::new();let mut losses=vec![Tensor::zeros([1],&device);10];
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
            let targets=pair_targets(&config,&examples,&docs,&plan,&context,&supplied,&observed,
                &mut JointObjective::zero_rounds(&device,0,10));
            let slots=plan.tensors(&device);let pairs=model.pairs.forward(context.h_final.clone(),&slots);
            let flips=refinement_rng::window_flips(&config,&examples,&docs,&plan,19,7,3,10,&device);
            let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,
                context:&context,observed:&observed,exploration_flips:Some(&flips)},&config.schedule(),&config.train.denoiser,
                &model.refinement_decider,config.no_relation_label(),RefinementWindow {first_round:3,end_round:10,spans_only:false},None).unwrap();
            calls+=refinement.rounds.len();
            for (row,&original) in rows.iter().enumerate() {
                let count=plan.rows()[row].len();let row_values=values.entry(original).or_default();
                row_values.push(host(flips.clone().slice([0..6,row..row+1,0..count])));
                for round in &refinement.rounds {
                    let view=round.slot_view(row,0..count);
                    for tensor in [&view.output.hidden,&view.output.annotations.relation,&view.output.annotations.evidence_start,
                        &view.output.annotations.evidence_end,&view.conditional_relation,&view.acceptance_logits,
                        &view.acceptance_features,view.outcome_logits.as_ref().unwrap_or(&view.acceptance_logits)] {
                        row_values.push(host(tensor.clone()));
                    }
                    for tensor in &view.conditional_tokens {row_values.push(host(tensor.clone()));}
                    let row_decisions=decisions.entry(original).or_default();
                    for tensor in [&view.accepted,&view.replaced,&view.remasked,&view.policy_remasked,&view.exploration_flipped] {
                        row_decisions.push(host(tensor.clone()).into_iter().map(|value|value as i32).collect());
                    }
                    row_decisions.push(view.argmaxes.to_data().try_to_vec_as::<i32>().unwrap());
                    row_decisions.push(view.retained.value.to_data().try_to_vec_as::<i32>().unwrap());
                    row_decisions.push(view.retained.filled.to_data().try_to_vec::<bool>().unwrap().into_iter().map(i32::from).collect());
                }
            }
            let indices=(0..docs.len()).collect::<Vec<_>>();
            let mut gold=remask_targets::gold_fields(&context,&targets.annotations,&remask_targets::PolicySpans::new(),
                &indices,&docs,&examples,&observed,plan.slots_per_row());
            for gold in &mut gold {gold.relations_only();}
            let policy=remask_targets::document_objective(&refinement,&context,&slots,&gold,profile::Context::default()).unwrap();
            losses[0]=losses[0].clone()+policy.acceptance;losses[1]=losses[1].clone()+policy.replacement;
            losses[2]=losses[2].clone()+policy.keep_outcome;losses[3]=losses[3].clone()+policy.remask_outcome;
            let boundary=learned_heads::BoundaryGoldSpans::new();let omitted=learned_heads::OmittedGold::new();
            let heads=learned_heads::mentions_first_objective(learned_heads::LearnedHeadInputs {model:&model,config:&config,plan:&plan,pairs:&pairs,
                context:&context,refinement:&refinement,examples:&examples,documents:&docs,source_documents:&source_docs,
                boundary_gold:&boundary,omitted_gold:&omitted,provided:true,profile_context:profile::Context::default()},Some(&supplied)).unwrap();
            losses[4]=losses[4].clone()+heads.fact;losses[5]=losses[5].clone()+heads.duplicate;
            for index in 0..4 {head_counts[index]+=heads.known[index];head_counts[4+index]+=heads.positive[index];}
            let rank=heads.rank_cache.unwrap();
            let mut rank_rngs=document_rngs(&examples,&docs,23,19,7,7);
            losses[6]=losses[6].clone()+crate::guidance::energy_training_losses(&model.energy,&config,rank.local_energy,
                &plan,&targets.annotations,rank.proposal,&mut rank_rngs).unwrap().sum();
            let mut merged=CouplingGoldHost::default();
            for document in &docs {coupling_gold(&context,&targets.coupling,&targets.spans,document,&observed,&mut merged);}
            assert!(!merged.weight.is_empty(),"known supplied spans exercise the coupling objective");
            let groups=merged.weight.len();
            let gold=GoldCombinations::from_host_weighted(merged.owners,merged.values,merged.group,groups,merged.weight,&device);
            for round in &refinement.rounds {
                let (loss,count)=round.circuit.coupling_loss_from_call(&gold,&round.supplied);assert_eq!(count,groups);
                losses[9]=losses[9].clone()+loss/7.0;
            }
            let loss_documents=docs.iter().map(|document|QueryLossDocument {row:document.row,queries:document.queries.clone(),
                pointer_alternatives:vec![std::array::from_fn(|_|Vec::new());document.queries.len()],
                pointer_weights:vec![[0.0;4];document.queries.len()],mentions:Vec::new()}).collect::<Vec<_>>();
            let mut rngs=document_rngs(&examples,&docs,23,19,7,6);
            let loss=model.denoiser.joint_query_batch_loss(refinement,&context,&targets.annotations,&loss_documents,
                &config.schedule(),&mut rngs,SOURCE_BOUNDARY_LOSS_CHUNK);
            losses[7]=losses[7].clone()+loss.relation;losses[8]=losses[8].clone()+loss.evidence;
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
fn exp004_a5_bank_mix_and_global_action_streams_replay_across_retry_resume_cpu() {
    let (example,mut config)=super::super::exp004_tests::example();config.denoiser.refinement_steps=10;
    config.train.refinement_exploration_probability=0.5;
    let device=Device::ndarray();let (documents,_,bank)=host_bank(&example,&device);
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len()),&[vec![2]]).unwrap();
    let before=refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&plan,23,7,0,3,&device);
    let after=refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&bank.plan,23,7,3,10,&device);
    let mut unrelated=StdRng::seed_from_u64(123);
    for _ in 0..100 {let _:u64=rand::Rng::random(&mut unrelated);}
    assert_eq!(host(before.clone()),host(refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&plan,23,7,0,3,&device)));
    assert_eq!(host(after),host(refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&bank.plan,23,7,3,10,&device)));
    assert_eq!(before.dims()[0],2,"no outcome stream crosses the layout change");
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
    old.denoiser.circuit_states=2;old.guidance.energy_enabled=false;old.train.energy_rank_weight=0.0;
    // The same three committed updates all exercise the seven-call supplied relation layout.
    example.record.id=(0..10000).map(|index|format!("a5-cpu-updates-{index}")).find(|id| {
        let mut candidate=example.clone();candidate.record.id=id.clone();(0..3).all(|step|refinement_rng::gold_bank(&candidate,17,step,0,0))
    }).unwrap();
    let mention=dre_relations::mention_head::MentionHeadConfig::new(2).with_score_threshold(1e9);
    let config=old.grow_a4(mention,0).unwrap();
    let encoder=old.encoder.init(device).unwrap();let (encoder,_)=encoder.grow_a4(&old.encoder,device).unwrap();
    let mut model=config.init(device).unwrap();model.encoder=encoder;
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    // Retained spans are absent in this fixture, so the predicted bank cannot accidentally grow pair count.
    model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::full([8],-1000.0,device)));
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
        let losses=host(Tensor::cat(vec![objective.total.clone(),objective.relation.clone(),objective.pointer.clone(),objective.mention.clone()],0));
        assert!(losses.iter().all(|value|value.is_finite())&&losses.iter().all(|&value|value>0.0),"{losses:?}");
        assert_eq!(objective.acceptance_known.len(),10);assert_eq!(objective.outcome_known[2],[[0;6];2]);
        assert!((0..3).all(|round|objective.acceptance_known[round][0]==0&&objective.acceptance_known[round][3]==0));
        assert!((3..10).all(|round|objective.acceptance_known[round][1..3]==[0;2]));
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
