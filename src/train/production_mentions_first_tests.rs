//! CPU checks of predicted layouts, source-rated returns, cached rows and joint losses.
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
        row:0,document:0,entity,id:format!("predicted_{entity}"),mentions:vec![span],selected_alias:span,component:entity,component_utility:0.0,alias_utility:0.0}).collect(),mentions:Vec::new(),
        linked_entities_before_cap:vec![vec![2]],
        selection:crate::mention_selection::MentionSelectionOutput {component_logits:Tensor::zeros([0],device),alias_logits:Tensor::zeros([0],device),
            components:Vec::new(),component_owners:Vec::new(),alias_owners:Vec::new()},
        link_batch:LinkBatch::within_documents(Vec::new()).unwrap(),link_logits:Tensor::zeros([0],device),plan,counts:MentionBankCounts::default()};
    (vec![PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}],context,bank)
}


#[test]
fn exp004_a5_partial_pairs_and_proposal_failures_remain_unknown_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();example.record.source="klue".into();
    example.gold.retain(|gold|gold.label!=config.no_relation_label());let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),mentions:entity.mentions.clone(),selected_alias:entity.selected_alias,facts:None}).collect::<Vec<_>>();
    let documents=pair_documents(&documents,&bank.plan);
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&supplied,
        &mut JointObjective::zero(&device,0));
    assert_eq!(targets.labels(0),&[1]);assert_eq!(targets.relation_weight(1),0.0,"unrated reverse pair is not NO_RELATION");
    let mut shifted=supplied.clone();shifted[0].mentions.insert(0,(0,5));
    let observed=bank_observations(&bank.plan,&context,&shifted).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&shifted,
        &mut JointObjective::zero(&device,0));
    assert_eq!(targets.labels(0),&[1],"adding unselected metadata does not change the selected gold alias");
    let mut gold=JointGoldHost::default();
    joint_gold(&context,&targets,&JointSpans::new(),&documents[0],&observed,&mut gold);
    assert_eq!(gold.weight.len(),1,"the unchanged selected gold aliases condition the known relation");
    assert_eq!(gold.known,vec![true,false,false,false,false]);
    let mut missed=supplied;missed[1].selected_alias=(0,5);
    let mut result=JointObjective::zero(&device,0);
    let targets=pair_targets(&config,&[example],&documents,&bank.plan,&missed,&mut result);
    assert!((0..2).all(|query|targets.relation_weight(query)==0.0));assert_eq!(result.unavailable_predicted_bank_gold,1);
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
        mentions:entity.mentions.clone(),selected_alias:entity.selected_alias,facts:None}).collect::<Vec<_>>();
    let mut result=JointObjective::zero(&device,0);
    let targets=pair_targets(&config,&[example.clone()],&documents,&plan,&supplied,&mut result);
    assert_eq!(plan.slot_count(),0);assert_eq!(targets.tensors(&device).weights.dims(),[1,0]);
    assert_eq!(result.unavailable_predicted_bank_gold,example.record.relations.len());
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
    assert_eq!(groups,vec![vec![1],vec![0,2,3]]);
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
    seen.sort_unstable();assert_eq!(seen,vec![0,1,2,3],"rows with no ordered pairs create no chain");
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
    let config=config.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(2),0).unwrap();
    // Two evidence alternatives exercise the same document-local draws after rows are grouped.
    let mut alternative=example.gold.iter().find(|gold|gold.label==1).unwrap().clone();
    for gold in &mut example.gold {if gold.label==1 {gold.evidence=Some(dre_relations::TokenSpan::new(0,1));}}
    alternative.evidence=Some(dre_relations::TokenSpan::new(1,2));example.gold.push(alternative);
    let examples=(0..4).map(|index| {let mut example=example.clone();example.record.id=format!("pair-group-{index}");example}).collect::<Vec<_>>();
    let mut model=config.init(&device).unwrap();model.pairs=pair_parameters_for_phase(model.pairs,2);
    model.visit(&mut InitializeParameters);
    for head in [&mut model.denoiser.refinement_actions.span,&mut model.denoiser.refinement_actions.relation] {
        head.weight=Param::from_tensor(Tensor::zeros([32,2],&device));
        head.bias=Some(Param::from_tensor(Tensor::from_floats([100.0f32,0.0],&device)));
    }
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
                    mentions:record.mentions.iter().map(|mention|(mention.start,mention.end)).collect(),
                    selected_alias:(record.mentions[0].start,record.mentions[0].end),facts:None})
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
            let uniforms=refinement_rng::proposal_uniforms(&examples,&docs,&plan,None,23,19,7,3,10,Some((&context,&observed)),&device);
            let action_uniforms=refinement_rng::action_uniforms(&examples,&docs,&plan,None,23,19,7,3,10,Some((&context,&observed)),&device);
            let schemas=docs.iter().map(|document|(document.row,document.document,examples[document.example].output_schema.as_str())).collect::<Vec<_>>();
            let domains=crate::schema_domain::relation_domains(&config,&plan,&schemas,&device).unwrap();
            let refinement=model.denoiser.joint_query_forward_window(QueryForwardInputs {plan:&plan,slots:&slots,pairs:&pairs,cache:&cache,
                context:&context,relation_domains:&domains,observed:&observed,proposal_uniforms:&uniforms,action_uniforms:&action_uniforms},&config.schedule(),&config.train.denoiser,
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
                &plan,&domains,&targets,rank.proposal,&mut rank_rngs).unwrap().sum();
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
    assert!(new_calls<=old_calls,"compatible pair rows share denoiser calls");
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
    example.record.id="learned-policy-cpu-updates".into();
    let mention=dre_relations::mention_head::MentionHeadConfig::new(2);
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
    let device=Device::ndarray().autodiff();let (mut first,config,model,mut physical)=full_fixture(&device);
    let mut second=first.clone();
    for (index,example) in [&mut first,&mut second].into_iter().enumerate() {
        for attempt in 0..100 {
            example.record.id=format!("learned-policy-row-{index}-{attempt}");
            if !gold_bank_episode(example,0,17) {break;}
        }
        assert!(!gold_bank_episode(example,0,17),"fixture exercises predicted source-row rollouts");
    }
    physical.placement=vec![vec![0],vec![1],vec![],vec![]];
    let objective=phase2_objective(&model,&config,&[first,second],&physical,0,17,0,0,3,2,&device).unwrap();
    assert_eq!(objective.provided_documents,0);assert_eq!(objective.proposed_documents,2);
    assert!(objective.slots>=4,"both source documents execute independently");
    assert!(host(objective.total.clone())[0].is_finite());
    let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
    assert!(any_gradient(&model.encoder,&gradients));
    assert!(any_gradient(&model.denoiser,&gradients));
    assert!(any_gradient(&model.denoiser.refinement_actions,&gradients));
}

#[test]
fn exp004_a5_gold_episode_trains_missing_predicted_pair_from_call_zero_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_gold_episode_trains_missing_predicted_pair_from_call_zero_cpu")) {return;}
    let device=Device::ndarray().autodiff();let (example,mut config,mut model,physical)=full_fixture(&device);
    // Both training's sampled policy and inference's argmax choose continue in this controlled
    // mechanism fixture, so their available pair-call windows can be compared independently.
    let action=&mut model.denoiser.refinement_actions.relation;
    action.weight=Param::from_tensor(Tensor::zeros(action.weight.val().dims(),&device));
    action.bias=Some(Param::from_tensor(Tensor::from_floats([100.0f32,0.0],&device)));
    // A one-entity resource bank cannot contain any ordered pair, regardless of mention proposals.
    config.mentions_first.max_predicted_entities=Some(1);
    let gold_step=(0..2).find(|&step|gold_bank_episode(&example,step,17)).unwrap();
    let predicted=forward(&model,&config,&example,&physical,gold_step^1,0,&device);
    assert_eq!((predicted.provided_documents,predicted.proposed_documents),(0,1));
    assert_eq!(predicted.refinement_return_documents,vec![(0,0,example.record.source.clone(),example.record.id.clone(),false)]);
    assert_eq!(predicted.unavailable_predicted_bank_gold,example.record.relations.len());
    let gold=forward(&model,&config,&example,&physical,gold_step,0,&device);
    assert_eq!((gold.provided_documents,gold.proposed_documents),(1,0));
    assert_eq!(gold.refinement_return_documents,vec![(0,0,example.record.source.clone(),example.record.id.clone(),true)],
        "return provenance follows the selected episode even when its source identity is unchanged");
    assert_eq!(gold.unavailable_provided_bank_gold,0);
    assert!(gold.joint_known_queries>0&&host(gold.joint_nll.clone())[0]>0.0);
    let rounds=host(gold.joint_round_metrics.clone());
    assert!(rounds[0]>0.0,"provided gold relations train on call zero, not after a span-bank transition");
    let gradients=GradientsParams::from_grads(gold.joint_nll.backward(),&model);
    assert!(any_gradient(&model.denoiser.relation_head,&gradients),"a missing predicted-bank pair still trains the actual relation head");
    assert!(any_gradient(&model.denoiser.joint_circuit,&gradients),"gold bank pairs train the joint relation circuit");
    let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut extractor=crate::extract::Extractor::new(config.clone(),model.valid(),tokenizer,device.clone()).unwrap();
    extractor.record_round_readouts=true;extractor.output_schema=Some(example.output_schema.clone());
    let entities=example.record.entities.iter().map(|entity|crate::extract::EntityMentions {
        id:format!("e{}",entity.id),mentions:entity.mentions.iter().map(|mention|crate::extract::SpanInput {
            start_byte:mention.start,end_byte:mention.end,
        }).collect(),
    }).collect::<Vec<_>>();
    let facts=crate::guidance::record_facts(&example.record);
    let inferred=extractor.extract_mode_with_facts(&example.record.id,example.record.text.as_bytes(),Some(&entities),
        crate::extract::ExtractionMode::ProvidedEntities,Some(&facts)).unwrap();
    assert_eq!(inferred.refinement.rounds.first().unwrap().round,1,"provided inference also starts at zero-based pair call zero");
    assert_eq!(inferred.refinement.rounds.len(),config.denoiser.refinement_steps);
    assert_eq!(inferred.round_readouts.len(),config.denoiser.refinement_steps);
    for (round,summary) in inferred.refinement.rounds.iter().enumerate() {
        assert_eq!(rounds[round*JOINT_METRIC_WIDTH+9] as u64,summary.executed_slots,
            "provided gold training and actual provided inference execute the same pair-call window");
    }
}

#[test]
fn exp004_a5_document_mix_replays_identity_and_alternates_without_duplicate_episodes_cpu() {
    let (mut example,_)=super::super::exp004_tests::example();
    for index in 0..16 {
        example.record.id=format!("stable-bank-mix-{index}");
        let selected=gold_bank_episode(&example,73,17);
        assert_eq!(selected,gold_bank_episode(&example.clone(),73,17));
        assert_ne!(selected,gold_bank_episode(&example,74,17),"each logical input contributes one bank mode per step and alternates modes");
    }
}

#[test]
fn exp004_a5_gold_metadata_keeps_native_canonical_facts_and_plans_all_pairs_cpu() {
    let (mut example,old)=super::super::exp004_tests::example();
    example.record.entities[0].source_id=Some("native-canonical-subject".into());
    let supplied=gold_entity_metadata(&example,2,3);
    let facts=crate::guidance::record_facts(&example.record);
    for (entity,expected) in supplied.iter().zip(&facts) {
        let actual=entity.facts.as_ref().expect("gold supplied inference features require native facts");
        assert_eq!(entity.id,expected.id);assert_eq!(actual.id,expected.id);
        assert_eq!(actual.canonical_id,expected.canonical_id);
        assert!(actual.types.is_empty()&&!actual.types_complete,"native coarse types stay unknown");
    }
    assert_eq!(supplied[0].facts.as_ref().unwrap().canonical_id.as_deref(),Some("native-canonical-subject"));
    let mut config=old.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(2),0).unwrap();
    config.denoiser.source_queries.minimum=2;config.denoiser.source_queries.density_numerator=1;
    config.denoiser.source_queries.density_denominator=4096;
    let entity=example.record.entities[0].clone();
    example.record.entities=(0..20).map(|id|{let mut entity=entity.clone();entity.id=id;entity}).collect();
    let gold_step=(0..2).find(|&step|gold_bank_episode(&example,step,17)).unwrap();
    assert_eq!(phase2_slot_count(&example,&config,gold_step,17),380,"gold planning includes all supplied ordered pairs");
    assert_eq!(phase2_slot_count(&example,&config,gold_step^1,17),2,"predicted source-query planning remains unchanged");
    let limits=MicrobatchLimits {row_tokens:512,row_slots:128,max_padded_tokens:4096,max_padded_slots:128,
        length_bucket:32,max_document_tokens:4096};
    let plans=phase2_plans(&[example],&config,&limits,gold_step,17).unwrap();
    assert_eq!(plans.len(),1);assert_eq!(plans[0].placement.iter().flatten().count(),1);
    assert!(plans[0].slots_per_row>=380&&plans[0].oversized_document,
        "an individually large gold bank is isolated, never silently capped or omitted");
}

#[test]
fn exp004_a5_nonfinite_gold_alias_utility_uses_existing_objective_recovery_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_nonfinite_gold_alias_utility_uses_existing_objective_recovery_cpu")) {return;}
    let device=Device::ndarray().autodiff();let (example,config,mut model,physical)=full_fixture(&device);
    model.mention_selection.alias.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    let gold_step=(0..2).find(|&step|gold_bank_episode(&example,step,17)).unwrap();
    let objective=phase2_objective(&model,&config,&[example],&physical,gold_step,17,0,0,3,1,&device)
        .expect("nonfinite gold utility must reach the established nonfinite objective retry path");
    assert!(host(objective.total)[0].is_nan());
}

#[test]
fn exp004_a5_readout_detach_preserves_complete_training_update_bitwise_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::exp004_a5_readout_detach_preserves_complete_training_update_bitwise_cpu")) {return;}
    use burn::tensor::Distribution;
    use std::time::Instant;
    let device=Device::ndarray().autodiff();
    let (example,mut config,mut baseline,physical)=full_fixture(&device);
    config.guidance.energy_enabled=true;
    config.train.energy_rank_weight=0.2;
    // Cover every available per-round head readout, rather than an early-stop-only path.
    let action=&mut baseline.denoiser.refinement_actions.relation;
    action.weight=Param::from_tensor(Tensor::zeros(action.weight.val().dims(),&device));
    action.bias=Some(Param::from_tensor(Tensor::from_floats([100.0f32,0.0],&device)));
    let mut candidate=config.init(&device).unwrap().load_record(baseline.clone().into_record());
    candidate.pairs=pair_parameters_for_phase(candidate.pairs,2);
    let step=(0..2).find(|&step|gold_bank_episode(&example,step,17)).unwrap();
    let run=|model:RelationExtractor,attached:bool| {
        let start=Instant::now();
        let (objective,calls)=learned_heads::with_head_posterior_reference(attached,||
            forward(&model,&config,&example,&physical,step,0,&device));
        let forward_seconds=start.elapsed().as_secs_f64();
        assert_eq!(objective.provided_documents,1);
        assert!(calls>=2,"the production fixture must prepare at least two refinement rounds");
        assert!(objective.head_known[1]>0&&objective.joint_known_queries>0);
        let counts=(objective.head_known,objective.head_positive,objective.joint_known_queries,calls);
        let loss=host(Tensor::cat(vec![objective.total.clone(),objective.joint_nll.clone(),objective.evidence.clone(),
            objective.pointer.clone(),objective.mention.clone(),objective.energy.clone(),objective.boundary_pair.clone(),
            objective.fact_output.clone(),objective.duplicate_fact.clone(),objective.same_entity.clone(),
            objective.refinement_action.clone(),objective.refinement_baseline.clone()],0));
        assert!(loss.iter().all(|value|value.is_finite()));
        let loss_bits=loss.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let next_rng=host(Tensor::<1>::random([13],Distribution::Uniform(0.0,1.0),&device))
            .into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let start=Instant::now();
        let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
        let backward_seconds=start.elapsed().as_secs_f64();
        struct Collect<'a> {gradients:&'a GradientsParams,values:Vec<Option<Vec<u32>>>}
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                self.values.push(self.gradients.get::<D>(param.id).map(|gradient| {
                    let values=host(gradient);
                    assert!(values.iter().all(|value|value.is_finite()));
                    values.into_iter().map(f32::to_bits).collect()
                }));
            }
        }
        let mut collected=Collect {gradients:&gradients,values:Vec::new()};
        model.visit(&mut collected);
        let gradient_values=collected.values;
        let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);
        assert!(norm.is_finite()&&norm>0.0);
        let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();
        let updated=optimizer.step(1e-4,model,gradients);
        println!("readout_training_update attached={attached} rounds={calls} parameters={} forward_seconds={forward_seconds:.6} backward_seconds={backward_seconds:.6}",
            gradient_values.len());
        // Stable byte fingerprints also compare this exact update across
        // separately compiled source-statistics variants.
        use sha2::{Digest,Sha256};
        let mut gradient_fingerprint=Sha256::new();
        for entry in &gradient_values {
            gradient_fingerprint.update([u8::from(entry.is_some())]);
            if let Some(values)=entry {
                for value in values {gradient_fingerprint.update(value.to_le_bytes());}
            }
        }
        let parameter_fingerprint=fingerprint(&updated);
        println!("{}",serde_json::json!({"kind":"readout_training_update_fingerprint","attached":attached,
            "parameters":gradient_values.len(),"loss_bits":loss_bits,"gradient_fingerprint":gradient_fingerprint.finalize().to_vec(),
            "gradient_norm_bits":norm.to_bits().to_string(),"parameter_fingerprint":parameter_fingerprint,"rng_bits":next_rng}));
        (loss_bits,gradient_values,norm.to_bits(),parameter_fingerprint,counts,next_rng)
    };
    let before=run(baseline,true);
    let after=run(candidate,false);
    assert_eq!(before.0,after.0,"every loss component must be bitwise unchanged");
    assert_eq!(before.1,after.1,"every parameter gradient, including absent entries and signed zero, must be bitwise unchanged");
    assert_eq!(before.2,after.2,"global clipping norm must be bitwise unchanged");
    assert_eq!(before.3,after.3,"all parameter bytes after the AdamW step must be unchanged");
    assert_eq!(before.4,after.4,"supervision and executed head-round counts must be unchanged");
    assert_eq!(before.5,after.5,"detached readouts must not consume RNG");
}

#[test]
fn exp004_a5_training_updates_are_finite_replay_and_train_new_blocks_cpu() {
    let device=Device::ndarray().autodiff();let (example,config,mut model,physical)=full_fixture(&device);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();let mut consumed=0;
    for step in 0..2 {
        let objective=forward(&model,&config,&example,&physical,step,consumed,&device);
        let losses=host(Tensor::cat(vec![objective.total.clone(),objective.joint_nll.clone(),objective.pointer.clone(),objective.mention.clone()],0));
        assert!(losses.iter().all(|value|value.is_finite()),"{losses:?}");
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
    for head in [&mut model.refinement_actions.span,&mut model.refinement_actions.relation] {
        head.weight=Param::from_tensor(Tensor::zeros([32,2],device));
        head.bias=Some(Param::from_tensor(Tensor::from_floats([100.0f32,0.0],device)));
    }
    model.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,1],device));
    for endpoint in &mut model.joint_circuit.endpoints {
        endpoint.weight=Param::from_tensor(Tensor::zeros([4,1],device));
        endpoint.bias=None;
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
    let domains=dre_relations::joint_circuit::RelationDomains::all(plan,3,0,&device);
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
            context,&domains,model,&tables,&supplied,&schedule,0,&slots.slot_valid,round,&Tensor::full([1,4,5],0.5,&device),
            &Tensor::full([1,4,2],0.5,&device),true,window);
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
    for (index,round) in metrics.iter().enumerate() {
        assert_eq!(round["round"],index+1);
        let committed=round["committed"].as_u64().unwrap();
        assert_eq!(round["candidates"].as_u64().unwrap(),committed+round["deferred"].as_u64().unwrap());
        assert!(round["forced_by_cap"].as_u64().unwrap()<=committed);
        assert!(round["cap_queries"].as_u64().unwrap()<=committed);
    }
    let no_gold=JointGoldHost::default();let mut unknown=JointObjective::zero(&device,0);
    add_joint_rounds(&mut unknown,&span_rounds,no_gold,3,10,0);
    let unknown_values=host(unknown.joint_round_metrics.reshape([JOINT_METRIC_VALUES]));
    assert_eq!(unknown_values[1],12.0,"unsupervised real queries retain commitment monitoring");
    assert_eq!(unknown_values[0],0.0);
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
    assert!((host(loss.mention.clone())[0]-0.6*36.0f32.ln()).abs()<2e-5);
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

#[test]
fn learned_endpoint_utility_keeps_partial_unused_entities_unknown_cpu() {
    let (mut example,_)=super::super::exp004_tests::example();
    example.record.source="redfm".into();
    assert_eq!(mention_endpoint_target(&example,(1,4)),Some(true));
    assert_eq!(mention_endpoint_target(&example,(20,23)),None,"known mention existence does not rate endpoint usefulness");
    assert_eq!(mention_endpoint_target(&example,(0,5)),None);
    example.record.source="redocred".into();
    assert_eq!(mention_endpoint_target(&example,(20,23)),Some(false));
    let mut ambiguous=example.record.entities[2].clone();ambiguous.id=7;example.record.entities.push(ambiguous);
    assert_eq!(mention_endpoint_target(&example,(20,23)),None,"exhaustive coverage cannot disambiguate shared aliases");
}

#[test]
fn learned_trajectory_return_counts_missing_gold_and_ignores_unknown_predictions_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (source,context,bank)=host_bank(&example,&device);
    let documents=pair_documents(&source,&bank.plan);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:entity.row,document:entity.document,entity:entity.entity,
        id:entity.id.clone(),mentions:entity.mentions.clone(),selected_alias:entity.selected_alias,facts:None}).collect::<Vec<_>>();
    let observed=bank_observations(&bank.plan,&context,&supplied).unwrap();
    let mut commit=dre_relations::commitment::CommitState::empty(1,2,&device);
    let proposed=Tensor::<3,Int>::from_data([[[1,0,0,0,0],[1,0,0,0,0]]],&device);
    let selected=Tensor::<3,Bool>::from_data([[[true,false,false,false,false],[true,false,false,false,false]]],&device);
    commit.write(&proposed,&Tensor::zeros([1,2,4],&device),&Tensor::zeros([1,2,28],&device),&selected,1);
    let refs=documents.iter().collect::<Vec<_>>();
    let returns=source_trajectory_returns(&config,std::slice::from_ref(&example),&refs,&bank.plan,&context,&observed,&commit);
    assert!((returns[&(0,0)]-2.0/3.0).abs()<1e-12,"exhaustive reverse-pair false positive is rated");
    example.record.source="redfm".into();
    let returns=source_trajectory_returns(&config,std::slice::from_ref(&example),&refs,&bank.plan,&context,&observed,&commit);
    assert_eq!(returns[&(0,0)],1.0,"unrated reverse pair is not a negative");
    let mut missing=example.record.relations[0].clone();missing.subject=2;example.record.relations.push(missing);
    let returns=source_trajectory_returns(&config,std::slice::from_ref(&example),&refs,&bank.plan,&context,&observed,&commit);
    assert!((returns[&(0,0)]-2.0/3.0).abs()<1e-12,"a gold endpoint absent from the bank remains in the F1 denominator");
    let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
    let empty=SlotPlan::new(&layout,&[vec![DocumentEntities::default()]],&Candidates::AllOrderedPairs).unwrap();
    let empty_context=context.for_plan(&empty).unwrap();let documents=pair_documents(&source,&empty);let refs=documents.iter().collect::<Vec<_>>();
    let returns=source_trajectory_returns(&config,std::slice::from_ref(&example),&refs,&empty,&empty_context,&[],
        &dre_relations::commitment::CommitState::empty(1,0,&device));
    assert_eq!(returns[&(0,0)],0.0,"forming an empty bank cannot avoid missing-positive cost");
}

fn candidate_quality(example:&ProductionExample,config:&RelationExtractorConfig,spans:&[(usize,usize)],
    pairs:Vec<(usize,usize)>,labels:&[usize],provided:bool)->Option<f64> {
    let device=Device::ndarray();let tokens=example.tokenized.len();
    let layout=DocumentLayout::one_document_per_row(&[tokens],tokens);
    let source=SlotPlan::queries(&layout,&[vec![1]]).unwrap();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let context=SourcePointerContext::new_padded(&source,Tensor::zeros([1,tokens,4],&device),
        &[SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],
        Tensor::zeros([4],&device),32).unwrap();
    let entities=spans.iter().map(|&(start,end)| {
        let [start,end]=context.span_endpoints(0,0,start,end)[0];
        Entity::provided(vec![dre_relations::TokenSpan::new(start.token,end.token+1)])
    }).collect();
    let plan=SlotPlan::new(&layout,&[vec![DocumentEntities {entities}]],&Candidates::Supplied(vec![vec![pairs]])).unwrap();
    let context=context.for_plan(&plan).unwrap();let count=plan.slots_per_row();assert_eq!(labels.len(),count);
    let supplied=spans.iter().enumerate().map(|(entity,&span)|ProvidedEntity {row:0,document:0,entity,
        id:format!("e{entity}"),mentions:vec![span],selected_alias:span,facts:None}).collect::<Vec<_>>();
    let observed=bank_observations(&plan,&context,&supplied).unwrap();
    let mut commit=dre_relations::commitment::CommitState::empty(1,count,&device);
    let proposed=labels.iter().flat_map(|&label|[label as i32,0,0,0,0]).collect::<Vec<_>>();
    let selected=(0..count).flat_map(|_|[true,false,false,false,false]).collect::<Vec<_>>();
    commit.write(&Tensor::<3,Int>::from_data(TensorData::new(proposed,[1,count,5]),&device),
        &Tensor::zeros([1,count,4],&device),&Tensor::zeros([1,count,28],&device),
        &Tensor::<3,Bool>::from_data(TensorData::new(selected,[1,count,5]),&device),1);
    let document=PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..count,provided};
    source_trajectory_returns(config,std::slice::from_ref(example),&[&document],&plan,&context,&observed,&commit).get(&(0,0)).copied()
}


#[test]
fn learned_trajectory_return_preserves_supplied_ids_that_share_exact_aliases_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();
    example.record.entities[2].mentions=example.record.entities[0].mentions.clone();
    example.record.validate().unwrap();
    let spans=[(1,4),(14,18),(1,4)];let pairs=vec![(0,1),(2,1)];
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,0],true),Some(1.0),
        "provided e0 remains known even though e2 has the same raw alias");
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,0],false),Some(0.0),
        "predicted shared aliases remain ambiguous rather than inheriting bank ordinals");
    let quality=candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1],true).unwrap();
    assert!((quality-2.0/3.0).abs()<1e-12,"distinct supplied IDs do not collapse an incorrect triple into the correct one");
    example.record.source="redfm".into();
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1],true),Some(1.0),
        "an unrated supplied pair in a partial source is still unknown");
    let mut rated=example.record.relations[0].clone();rated.subject=2;rated.label="NO_RELATION".into();
    example.record.relations.push(rated);
    let quality=candidate_quality(&example,&config,&spans,pairs,&[1,1],true).unwrap();
    assert!((quality-2.0/3.0).abs()<1e-12,"an explicitly rated supplied pair establishes the wrong triple");
}

#[test]
fn learned_trajectory_return_deduplicates_known_wrong_triples_across_aliases_and_respects_schema_cpu() {
    let (mut example,mut config)=super::super::exp004_tests::example();
    let mut alias=example.record.entities[0].mentions[0].clone();alias.start=0;alias.end=5;alias.text="Alice".into();
    example.record.entities[0].mentions.push(alias);
    let spans=[(1,4),(0,5),(14,18)];let pairs=vec![(0,2),(1,2),(2,0),(2,1)];
    let quality=candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1,1,1],false).unwrap();
    assert!((quality-2.0/3.0).abs()<1e-12,"both TP and FP are sets of semantic triples, not raw aliases");
    example.record.source="redfm".into();
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1,1,1],false),Some(1.0),
        "unrated reverse assertions stay unknown");
    let mut rated=example.record.relations[0].clone();rated.subject=1;rated.object=0;rated.label="NO_RELATION".into();
    example.record.relations.push(rated);
    let quality=candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1,1,1],false).unwrap();
    assert!((quality-2.0/3.0).abs()<1e-12,"rated wrong triples deduplicate in partial sources too");
    config.ontology.labels.push("sredfm:foreign".into());
    config.output_schemas=crate::schema_domain::schemas_for_ontology(&config.ontology).unwrap().0;
    assert_eq!(candidate_quality(&example,&config,&spans,pairs,&[1,1,2,2],false),Some(1.0),
        "foreign-schema labels cannot become known negatives even on rated pairs");
}

#[test]
fn learned_trajectory_return_keeps_exhaustive_unmatched_penalties_separate_from_unknown_aliases_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();
    let spans=[(1,4),(0,5),(14,18)];let pairs=vec![(0,2),(1,2)];
    let quality=candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1],false).unwrap();
    assert!((quality-2.0/3.0).abs()<1e-12,"exhaustive unmatched source spans retain their additional quality penalty");
    example.record.source="redfm".into();
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1],false),Some(1.0));
    example.record.relations.clear();
    assert_eq!(candidate_quality(&example,&config,&spans,pairs.clone(),&[1,1],false),None,
        "a wholly unrated partial document has no invented quality target");
    example.record.source="redocred".into();
    assert_eq!(candidate_quality(&example,&config,&spans,pairs,&[1,1],false),Some(0.0));
}

#[test]
fn action_losses_isolate_actual_encoder_denoiser_and_circuit_parameter_inventory_cpu() {
    use dre_relations::refinement_action::diagnostic_action_graph;
    struct Ids(HashSet<String>);
    impl ModuleVisitor for Ids {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {self.0.insert(param.id.val().to_string());}
    }
    struct Inventory<'a> {
        gradients:&'a GradientsParams,allowed:&'a HashSet<String>,path:Vec<String>,seen:HashSet<String>,
        encoder:usize,denoiser:usize,circuit:usize,action:usize,
        nonzero_encoder:usize,nonzero_denoiser:usize,nonzero_circuit:usize,nonzero_action:usize,
        production:bool,policy:bool,
    }
    impl ModuleVisitor for Inventory<'_> {
        fn enter_module(&mut self,name:&str,_container:&str){self.path.push(name.into());}
        fn exit_module(&mut self,_name:&str,_container:&str){self.path.pop();}
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            let name=self.path.join(".");let id=param.id.val().to_string();
            assert!(self.seen.insert(format!("{name}/{id}")),"named parameter visited twice: {name}/{id}");
            let action=self.allowed.contains(&id);
            assert_eq!(action,name.starts_with("denoiser.refinement_actions."),
                "the ID allowlist must match the actual nested module path: {name}/{id}");
            let encoder=name.starts_with("encoder.");
            let denoiser=name.starts_with("denoiser.")&&!action;
            let circuit=name.starts_with("denoiser.joint_circuit.");
            self.encoder+=usize::from(encoder);self.denoiser+=usize::from(denoiser);
            self.circuit+=usize::from(circuit);self.action+=usize::from(action);
            let nonzero=self.gradients.get::<D>(param.id).is_some_and(|gradient| {
                let values=host(gradient);
                assert!(values.iter().all(|value|value.is_finite()),"nonfinite gradient: {name}/{id}");
                values.iter().any(|&value|value!=0.0)
            });
            self.nonzero_encoder+=usize::from(encoder&&nonzero);
            self.nonzero_denoiser+=usize::from(denoiser&&nonzero);
            self.nonzero_circuit+=usize::from(circuit&&nonzero);
            self.nonzero_action+=usize::from(action&&nonzero);
            if self.production {
                assert!(!nonzero||action,"action loss trained an outside parameter: {name}/{id}");
                if self.policy&&name.contains("_baseline.") {
                    assert!(!nonzero,"policy advantage must detach the learned baseline: {name}/{id}");
                }
            }
        }
    }
    let device=Device::ndarray().autodiff();let (example,config,mut model,physical)=full_fixture(&device);
    // Nonconstant fixture heads read every extractor feature; zeroing the input
    // columns would hide the exact upstream-gradient regression being tested.
    let actions=&mut model.denoiser.refinement_actions;
    let shape=actions.projection.weight.dims();
    actions.projection.weight=Param::from_tensor(Tensor::from_data(
        burn::tensor::TensorData::new((0..shape[0]*shape[1]).map(|index|
            ((index*7%19) as f32-9.0)/500.0).collect::<Vec<_>>(),shape),&device));
    actions.projection.bias=Some(Param::from_tensor(Tensor::full([32],10.0,&device)));
    for head in [&mut actions.span,&mut actions.relation] {
        head.weight=Param::from_tensor(Tensor::from_data(
            burn::tensor::TensorData::new((0..64).map(|index|if index%2==0 {0.01f32}else{0.02}).collect::<Vec<_>>(),[32,2]),&device));
        head.bias=Some(Param::from_tensor(Tensor::zeros([2],&device)));
    }
    for head in [&mut actions.span_baseline,&mut actions.relation_baseline] {
        head.weight=Param::from_tensor(Tensor::full([32,1],0.03,&device));
        head.bias=Some(Param::from_tensor(Tensor::full([1],0.2,&device)));
    }
    let mut allowed=Ids(HashSet::new());model.denoiser.refinement_actions.visit(&mut allowed);
    assert!(!allowed.0.is_empty());
    let mut expected_trajectory=None;let mut expected_returns=None;
    for (production,policy) in [(true,true),(true,false),(false,false)] {
        let (objective,trajectory)=diagnostic_action_graph(!production,||
            forward(&model,&config,&example,&physical,0,0,&device));
        assert!(!trajectory.is_empty(),"the real production objective must execute sampled actions");
        assert!(objective.refinement_returns.iter().any(|value|value.eligible_decision_count>0));
        if let Some(expected)=&expected_trajectory {assert_eq!(&trajectory,expected);}else{expected_trajectory=Some(trajectory);}
        if let Some(expected)=&expected_returns {assert_eq!(&objective.refinement_returns,expected);}
        else {expected_returns=Some(objective.refinement_returns.clone());}
        let loss=if !production {objective.refinement_action+objective.refinement_baseline}
            else if policy {objective.refinement_action}else{objective.refinement_baseline};
        let gradients=GradientsParams::from_grads(loss.backward(),&model);
        let mut inventory=Inventory {gradients:&gradients,allowed:&allowed.0,path:Vec::new(),seen:HashSet::new(),
            encoder:0,denoiser:0,circuit:0,action:0,nonzero_encoder:0,nonzero_denoiser:0,
            nonzero_circuit:0,nonzero_action:0,production,policy};
        model.visit(&mut inventory);
        assert!(inventory.encoder>0&&inventory.denoiser>0&&inventory.circuit>0);
        assert_eq!(inventory.action,allowed.0.len(),"no action parameter may escape the inventory");
        assert!(inventory.nonzero_action>0,"the loss must train actual refinement action parameters");
        if !production {
            assert!(inventory.nonzero_encoder+inventory.nonzero_denoiser+inventory.nonzero_circuit>0,
                "the same-weight historical graph must expose a genuine upstream action-loss gradient");
        }
    }
}

#[test]
fn reward_only_forward_preserves_sampled_training_without_parameter_graphs_cpu() {
    use dre_relations::refinement_action::diagnostic_action_graph;
    struct Untracked;
    impl ModuleVisitor for Untracked {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            assert!(!param.val().is_require_grad());
        }
    }
    for step in [0,1] {
        let device=Device::ndarray().autodiff();
        let (example,config,model,physical)=full_fixture(&device);
        let (tracked,trajectory)=diagnostic_action_graph(false,||
            forward(&model,&config,&example,&physical,step,0,&device));
        let tracked_loss=host(tracked.total);
        let returns=tracked.refinement_returns;
        let model=model.no_grad();model.visit(&mut Untracked);
        assert!(model.denoiser.refinement_actions.projection.weight.val().device().is_autodiff());
        let (observed,actual)=diagnostic_action_graph(false,||
            forward(&model,&config,&example,&physical,step,0,&device));
        assert!(!observed.total.is_require_grad());
        assert_eq!(actual,trajectory);
        assert_eq!(observed.refinement_returns,returns);
        for (actual,expected) in host(observed.total).into_iter().zip(tracked_loss) {
            assert!((actual-expected).abs()<=1e-6*expected.abs().max(1.0));
        }
    }
}

fn cleanup_gradient_fingerprint(model: &RelationExtractor, gradients: &GradientsParams) -> (Vec<u8>, usize) {
    use sha2::{Digest, Sha256};
    struct Visitor<'a> { hash: Sha256, gradients: &'a GradientsParams, parameters: usize }
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.parameters += 1;
            match self.gradients.get::<D>(param.id) {
                Some(gradient) => {
                    self.hash.update([1]);
                    for value in host(gradient) { self.hash.update(value.to_bits().to_le_bytes()); }
                }
                None => self.hash.update([0]),
            }
        }
    }
    let mut visitor = Visitor { hash: Sha256::new(), gradients, parameters: 0 };
    model.visit(&mut visitor);
    (visitor.hash.finalize().to_vec(), visitor.parameters)
}

/// Opt-in native-depth host profiling: shrink sequence length, not the graph's
/// twenty encoder blocks, ten refinement rounds, source slots or document loops.
#[test]
#[ignore = "explicit CPU host profiling; DRE_CLEANUP_DOCUMENTS selects 1 or 4"]
fn autodiff_cleanup_production_scaling_cpu() {
    let documents: usize = std::env::var("DRE_CLEANUP_DOCUMENTS")
        .unwrap_or_else(|_| "1".into()).parse().unwrap();
    assert!([1, 4].contains(&documents));
    let device = Device::ndarray().autodiff();
    let (example, mut config, mut model, _) = full_fixture(&device);
    config.denoiser.source_queries.minimum = 64;
    assert_eq!(config.encoder.backbone.schedule.len(), 20);
    assert_eq!(config.denoiser.refinement_steps, 10);
    assert_eq!(config.denoiser.circuit_states, 64);
    // Source-independent scores expose a substantial predicted bank without
    // inserting gold identities or pairs into the learned proposal path.
    model.mention_head.as_mut().unwrap().output.bias =
        Some(Param::from_tensor(Tensor::full([1], 20.0, &device)));
    model.same_entity_linker.output.bias =
        Some(Param::from_tensor(Tensor::full([1], -10.0, &device)));
    let (_, tokenizer) = TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let labels = config.ontology.labels.iter().cloned().enumerate()
        .map(|(index, label)| (label, index)).collect();
    let mut record = example.record;
    record.text = "A B C D E F G H I J K L".into();
    let prototype = record.entities[0].clone();
    record.entities = (0..12).map(|id| {
        let mut entity = prototype.clone();
        entity.id = id;
        entity.mentions.truncate(1);
        entity.mentions[0].start = id * 2;
        entity.mentions[0].end = id * 2 + 1;
        entity.mentions[0].text = record.text[id * 2..id * 2 + 1].into();
        entity
    }).collect();
    let examples: Vec<_> = (0..documents).map(|index| {
        let mut record = record.clone();
        record.id = format!("autodiff-cleanup-cpu-{index}");
        crate::train::production_data::prepare_example(record, &tokenizer, &labels, 4096)
            .unwrap().unwrap()
    }).collect();
    let physical = PlannedMicrobatch {
        placement: (0..documents).map(|index| vec![index]).collect(),
        tokens: examples[0].tokenized.len(),
        slots_per_row: 64,
        oversized_document: false,
    };
    let mut optimizer: ModuleOptimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let mut stable_snapshot = None;
    let mut stable_backward = None;
    for step in 0..3 {
        // Repeat one episode while AdamW evolves the weights, so bookkeeping
        // stability is not confounded by alternating provided/proposed graphs.
        device.seed(seed(17, 0, 0));
        let before = burn::backend::autodiff::profile::registration_counts().0;
        let started = Instant::now();
        let (loss, slots, gradients) = {
            let objective = phase2_objective(&model, &config, &examples, &physical,
                0, 17, 0, 0, 3, documents, &device).unwrap();
            let loss = host(objective.total.clone())[0];
            assert!(loss.is_finite());
            let slots = objective.slots;
            (loss, slots, GradientsParams::from_grads(objective.total.backward(), &model))
        };
        device.memory_cleanup();
        let backward_snapshot = burn::backend::autodiff::profile::graph_snapshot();
        assert_eq!(backward_snapshot.busy_graphs, 0);
        assert_eq!(backward_snapshot.statuses, 0);
        if step == 1 {
            stable_backward = Some(backward_snapshot.clone());
        } else if step > 1 {
            assert_eq!(Some(&backward_snapshot), stable_backward.as_ref(),
                "all graph maps must return to stable size after warm backwards");
        }
        let (gradient_fingerprint, parameters) = cleanup_gradient_fingerprint(&model, &gradients);
        let (gradients, _, norm) = clip_and_split(&model, gradients, &HashSet::new(), 1.0);
        assert!(norm.is_finite() && norm > 0.0);
        if documents == 1 {
            model = optimizer.step(1e-4, model, gradients);
        } else {
            // The B4 leak case repeats a genuinely fixed graph: moving weights
            // legitimately change sampled action paths and live-root counts.
            drop(gradients);
        }
        let parameter_fingerprint = fingerprint(&model);
        let rng: Vec<_> = host(Tensor::<1>::random([16],
            burn::tensor::Distribution::Uniform(0.0, 1.0), &device))
            .into_iter().map(f32::to_bits).collect();
        device.memory_cleanup();
        let snapshot = burn::backend::autodiff::profile::graph_snapshot();
        assert_eq!(snapshot.busy_graphs, 0);
        assert_eq!(snapshot.statuses, 0);
        if step == 1 {
            stable_snapshot = Some(snapshot.clone());
        } else if step > 1 {
            assert_eq!(Some(&snapshot), stable_snapshot.as_ref(),
                "all graph maps must return to stable size after warm updates");
        }
        burn::backend::autodiff::profile::report_unused_operations();
        eprintln!("{}", json!({"kind":"autodiff_cleanup_cpu_update","step":step,"documents":documents,
            "optimizer_step":documents==1,"objective_step":0,"tokens_per_row":physical.tokens,"source_queries_per_document":64,
            "entities_per_document":12,"encoder_blocks":20,"refinement_rounds":10,
            "hidden":config.encoder.backbone.d_model,"labels":config.ontology.labels.len(),
            "slots":slots,"loss_bits":loss.to_bits(),"gradient_norm_bits":norm.to_bits().to_string(),
            "parameters":parameters,"gradient_fingerprint":gradient_fingerprint,
            "parameter_fingerprint":parameter_fingerprint,"rng_bits":rng,
            "graph_maps":format!("{snapshot:?}"),
            "backward_graph_maps":format!("{backward_snapshot:?}"),
            "registrations":burn::backend::autodiff::profile::registration_counts().0-before,
            "seconds":started.elapsed().as_secs_f64()}));
    }
}

#[test]
fn autodiff_untracked_constants_preserve_new_roots_and_checkpointed_gradients_cpu() {
    for checkpointed in [false, true] {
        let device = Device::ndarray().autodiff();
        let device = if checkpointed { device.gradient_checkpointing() } else { device };
        let before = burn::backend::autodiff::profile::registration_counts().0;
        let constant = (Tensor::<1>::from_floats([2.0, 3.0], &device) * 2.0).powf_scalar(2.0);
        if !checkpointed {
            assert_eq!(burn::backend::autodiff::profile::registration_counts().0, before,
                "non-recomputable untracked arithmetic must not allocate tape entries");
        }
        let x = Tensor::<1>::from_floats([1.0, 2.0], &device).require_grad();
        let gradients = (x.clone() * constant.clone()).sum().backward();
        assert_eq!(host(x.grad(&gradients).unwrap()), vec![16.0, 36.0]);
        let new_root = constant.require_grad();
        let gradients = (new_root.clone() * 2.0).sum().backward();
        assert_eq!(host(new_root.grad(&gradients).unwrap()), vec![2.0, 2.0]);
        drop(new_root);
        drop(x);
        device.memory_cleanup();
    }
}
