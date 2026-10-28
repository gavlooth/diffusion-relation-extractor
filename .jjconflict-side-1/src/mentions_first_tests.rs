use super::*;
use burn::module::Param;
use dre_relations::mention_head::MentionSpan;

fn context(device:&Device)->(SourcePointerContext,CommitState) {
    let layout=dre_core::DocumentLayout::one_document_per_row(&[3],3);
    let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,2],device),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}
    ],Tensor::zeros([2],device)).unwrap();
    let mut retained=CommitState::empty(1,2,device);
    retained.known=Tensor::from_data(TensorData::new(vec![true,true,true,true,true,false,true,true,false,false],[1,2,5]),device);
    retained.values=Tensor::from_data(TensorData::new(vec![0i32,0,0,1,1,0,0,0,3,3],[1,2,5]),device);
    retained.bytes=Tensor::from_data(TensorData::new(vec![0i32,2,0,3,0,2,0,0],[1,2,4]),device);
    retained.rounds=Tensor::from_data(TensorData::new(vec![0i32,1,1,1,2,0,2,3,0,0],[1,2,5]),device);
    retained.statistics=Tensor::from_data(TensorData::new((0..2*COMMIT_STATISTICS).map(|index|index as f32).collect::<Vec<_>>(),
        [1,2,COMMIT_STATISTICS]),device);
    (context,retained)
}

#[test]
fn a5_exact_union_keeps_retained_only_spans_all_writing_records_and_utf8_bytes_cpu() {
    let device=Device::ndarray();let (context,retained)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let head=[ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:1},raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:2.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:1},raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:3.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:1,token_end:3},raw_start:2,raw_end:6,start_byte:0,end_byte:1,score:1.0}];
    let union=mention_union(&context,&documents,&head,&retained,10,3).unwrap();
    assert_eq!(union.iter().map(|mention|(mention.raw_start,mention.raw_end)).collect::<Vec<_>>(),vec![(0,2),(2,5),(2,6)]);
    assert_eq!(union[0].head_score,Some(3.0));assert_eq!(union[0].retained.len(),2);
    assert_eq!((union[0].retained[0].query,union[0].retained[0].role,union[0].retained[0].writing_round),(0,0,1));
    assert_eq!((union[0].retained[1].query,union[0].retained[1].writing_round),(1,3));
    assert_eq!(union[0].retained[0].writing_statistics,std::array::from_fn(|index|index as f32));
    assert!(union[1].head_score.is_none(),"a head omission must remain in the uncapped retained stream");
    assert_eq!(union[1].retained[0].role,1);assert_eq!(union[1].retained[0].writing_round,2);
    assert_eq!(union[1].retained[0].endpoint_rounds,[1,2]);
    assert_eq!(union[1].retained[0].age,0.1);
    assert!(union[2].retained.is_empty(),"overlapping head-only spans are not suppressed");
    let invalid=[ScoredMention {raw_start:1,raw_end:2,..head[0].clone()}];
    assert!(mention_union(&context,&documents,&invalid,&retained,10,3).is_err(),"never repair a mid-codepoint prediction");
}

#[test]
fn a5_predicted_bank_links_once_and_never_receives_gold_ids_or_types_cpu() {
    let device=Device::ndarray();device.seed(20261023);
    let mut config=crate::RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),16),crate::OntologyConfig::synthetic());
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;config.encoder.backbone.lngram.memory_dim=2;
    config.encoder.backbone.swiglu.d_ff=8;
    config.encoder.backbone=config.encoder.backbone.clone().with_shared_operator_settings();
    let mut model=config.init(&device).unwrap().valid();
    model.same_entity_linker.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],-1000.0,&device)));
    model.mention_selection.projection.weight=Param::from_tensor(Tensor::zeros(model.mention_selection.projection.weight.val().dims(),&device));
    model.mention_selection.projection.bias=Some(Param::from_tensor(Tensor::zeros([crate::mention_selection::MENTION_SELECTION_WIDTH],&device)));
    let layout=BatchLayout::new(dre_core::DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,512],&device),&documents,model.denoiser.pointer_head.none.val()).unwrap();
    let retained=CommitState::empty(1,1,&device);
    let head=[ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:1},raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:1.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:1,token_end:2},raw_start:2,raw_end:5,start_byte:0,end_byte:3,score:1.0}];
    let formation_rounds=BTreeMap::from([((0,0),3)]);
    let bank=predicted_bank(&model,&layout,&context,&documents,&head,&retained,10,&formation_rounds,Some(32)).unwrap();
    assert_eq!(bank.counts.union,2);assert_eq!(bank.counts.linked_entities,2);assert_eq!(bank.plan.slot_count(),2);
    assert!(bank.entities.iter().all(|entity|entity.id.starts_with("predicted_entity_")));
    assert!(bank.documents[0][0].entities.iter().all(|entity|entity.entity_type.is_none()));
    let pair_context=context.for_plan(&bank.plan).unwrap();assert!(bank.observed(&pair_context).unwrap().iter().all(|fields|fields.iter().all(Option::is_some)));
    let capped=predicted_bank(&model,&layout,&context,&documents,&head,&retained,10,&formation_rounds,Some(1)).unwrap();
    assert_eq!(capped.entities[0].mentions,vec![(0,2)],"equal trained utilities use exact bytes only to break ties");
    assert_eq!(capped.mentions.len(),2);assert_eq!(capped.mentions.iter().filter(|mention|mention.kept).count(),1);
    assert!(capped.mentions[0].kept);assert!(!capped.mentions[1].kept);assert_eq!(capped.plan.slot_count(),0);
    assert_eq!(capped.linked_entities_before_cap,vec![vec![2]]);
    assert_eq!((capped.counts.capped_documents,capped.counts.dropped_entities,capped.counts.dropped_mentions),(1,1,1));
    assert_eq!(capped.link_batch.mentions().len(),2);assert_eq!(capped.link_logits.dims(),[1],
        "linker supervision still includes mentions removed from the relation bank");
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],1000.0,&device)));
    let merged=predicted_bank(&model,&layout,&context,&documents,&head,&retained,10,&formation_rounds,Some(32)).unwrap();
    assert_eq!(merged.entities.len(),1);assert_eq!(merged.entities[0].mentions,vec![(0,2),(2,5)]);assert_eq!(merged.plan.slot_count(),0);
    let empty=predicted_bank(&model,&layout,&context,&documents,&[],&retained,10,&formation_rounds,Some(32)).unwrap();
    assert!(empty.entities.is_empty());assert_eq!(empty.plan.slot_count(),0,"no missing-gold fallback");
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    assert!(matches!(predicted_bank(&model,&layout,&context,&documents,&head,&retained,10,&formation_rounds,Some(32)),Err(MentionBankError::NonfiniteLinks)),
        "invalid linker output must not become an invented singleton bank");
}

#[test]
fn a5_unknown_relation_and_missing_mentions_do_not_create_extra_union_entries_cpu() {
    let device=Device::ndarray();let (context,mut retained)=context(&device);
    retained.known=Tensor::from_data(TensorData::new(vec![true,true,false,false,true,true,false,true,true,false],[1,2,5]),&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    assert!(mention_union(&context,&documents,&[],&retained,10,3).unwrap().is_empty());
}

#[test]
fn incomplete_or_incoherent_committed_roles_never_become_repaired_mentions_cpu() {
    let device=Device::ndarray();let (context,mut commit)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    commit.values=Tensor::from_data(TensorData::new(vec![0i32,1,0,3,3,0,0,0,3,3],[1,2,5]),&device);
    commit.known=Tensor::from_data(TensorData::new(vec![false,true,true,true,true,false,true,false,false,false],[1,2,5]),&device);
    assert!(mention_union(&context,&documents,&[],&commit,10,3).unwrap().is_empty());
}

#[test]
fn learned_component_utility_is_the_only_resource_order_and_aliases_stay_together_cpu() {
    let device=Device::ndarray();let (context,retained)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let record=mention_union(&context,&documents,&[],&retained,10,3).unwrap()[0].retained[0].clone();
    let mut mentions=Vec::new();
    for (start,end,retained) in [(0,2,false),(10,11,true),(20,21,true),(21,22,false),(30,32,false),(30,31,false)] {
        mentions.push(UnionMention {row:0,document:0,raw_start:start,raw_end:end,token_start:0,token_end:1,head_score:Some(1.0),
            retained:if retained {vec![record.clone()]}else{Vec::new()},kept:true});
    }
    mentions.push(UnionMention {row:1,document:0,..mentions[0].clone()});
    let group=|row,indices:Vec<usize>|LinkedEntity {row,document:0,
        byte_spans:indices.iter().map(|&index|(mentions[index].raw_start,mentions[index].raw_end)).collect(),mentions:indices};
    let groups=vec![group(0,vec![0]),group(0,vec![1]),group(0,vec![2,3]),group(0,vec![4]),group(0,vec![5]),group(1,vec![6])];
    let utilities=[9.0,1.0,7.0,5.0,5.0,0.0];
    let (selected,documents,entities,dropped)=cap_entity_groups(&groups,&mentions,&utilities,Some(4));
    assert_eq!(selected,vec![0,2,4,3,5]);
    assert_eq!((documents,entities,dropped),(1,1,1),"document caps do not separate a component's aliases");
    assert_eq!(cap_entity_groups(&groups,&mentions,&utilities,Some(1)).0,vec![0,5],
        "head-only utility outranks retained provenance");
}

#[test]
fn a5_entity_cap_keeps_32_per_document_and_preserves_every_selected_alias_cpu() {
    let mentions=(0..40).map(|index|UnionMention {row:0,document:0,raw_start:index*2,raw_end:index*2+1,
        token_start:index,token_end:index+1,head_score:Some(index as f32),retained:Vec::new(),kept:true}).collect::<Vec<_>>();
    let groups=(0..40).map(|index|LinkedEntity {row:0,document:0,mentions:vec![index],
        byte_spans:vec![(mentions[index].raw_start,mentions[index].raw_end)]}).collect::<Vec<_>>();
    let utilities=(0..40).map(|index|index as f32).collect::<Vec<_>>();
    let (selected,documents,entities,dropped)=cap_entity_groups(&groups,&mentions,&utilities,Some(32));
    assert_eq!((selected.len(),documents,entities,dropped),(32,1,8,8));
    assert_eq!(selected.first(),Some(&39));assert_eq!(selected.last(),Some(&8));
    assert_eq!(cap_entity_groups(&groups,&mentions,&utilities,None).0.len(),32,"an absent optional cap cannot enlarge the resource budget");
    let device=Device::ndarray();
    let layout=BatchLayout::new(dre_core::DocumentLayout::one_document_per_row(&[40],40),&device);
    let offsets=(0..40).map(|token|(2*token,2*token+1)).collect::<Vec<_>>();let text="x".repeat(80);
    let source=[SourcePointerDocument {row:0,document:0,first_token:0,text:&text,token_offsets:&offsets}];
    let links=LinkBatch::within_documents(mentions.iter().map(|mention|LinkMention {row:0,document:0,
        token_start:mention.token_start,token_end:mention.token_end,byte_start:mention.raw_start,byte_end:mention.raw_end,text:"x".into()}).collect()).unwrap();
    let selection=MentionSelectionOutput {component_logits:Tensor::from_data(TensorData::new(utilities.clone(),[40]),&device),
        alias_logits:Tensor::from_data(TensorData::new(utilities,[40]),&device),components:groups,
        component_owners:vec![(0,0);40],alias_owners:vec![(0,0);40]};
    let bank=selected_bank(&layout,&source,mentions,links,Tensor::zeros([780],&device),selection,Some(32)).unwrap();
    assert_eq!(bank.entities.len(),32);assert_eq!(bank.plan.slot_count(),992);
}

fn utility_fixture(device:&Device)->(BatchLayout,SourcePointerContext,Vec<UnionMention>,LinkBatch,Tensor<3>) {
    let layout=BatchLayout::new(dre_core::DocumentLayout::one_document_per_row(&[3],3),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"AlAlice B",token_offsets:&[(0,2),(2,7),(8,9)]}];
    let source=Tensor::from_data(TensorData::new((0..12).map(|value|value as f32/10.0).collect::<Vec<_>>(),[1,3,4]),device).require_grad();
    let context=SourcePointerContext::new(&plan,source.clone(),&documents,Tensor::zeros([4],device)).unwrap();
    let head=[
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:1},raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:0.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:2},raw_start:0,raw_end:7,start_byte:0,end_byte:5,score:4.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:2,token_end:3},raw_start:8,raw_end:9,start_byte:0,end_byte:1,score:1.0},
    ];
    let mentions=mention_union(&context,&documents,&head,&CommitState::empty(1,1,device),10,7).unwrap();
    let links=LinkBatch::within_documents(mentions.iter().map(|mention|LinkMention {row:0,document:0,
        token_start:mention.token_start,token_end:mention.token_end,byte_start:mention.raw_start,byte_end:mention.raw_end,
        text:documents[0].text[mention.raw_start..mention.raw_end].into()}).collect()).unwrap();
    (layout,context,mentions,links,source)
}

fn evidence_scorer(device:&Device)->crate::mention_selection::MentionSelection {
    let mut scorer=crate::mention_selection::MentionSelection::new(4,device);
    let width=crate::mention_selection::MENTION_SELECTION_WIDTH;
    let input=12+crate::mention_selection::MENTION_EVIDENCE;
    let mut weights=vec![0.0;input*width];weights[(12+1)*width]=1.0;
    scorer.projection.weight=Param::from_tensor(Tensor::from_data(TensorData::new(weights,[input,width]),device));
    scorer.projection.bias=Some(Param::from_tensor(Tensor::zeros([width],device)));
    for output in [&mut scorer.component,&mut scorer.alias] {
        output.weight=Param::from_tensor(Tensor::zeros([width,1],device));
        output.bias=Some(Param::from_tensor(Tensor::zeros([1],device)));
    }
    scorer
}

#[test]
fn trained_head_only_component_displaces_retained_component_before_resource_top_k_cpu() {
    let device=Device::ndarray().autodiff();let (layout,source,mut mentions,links,_)=utility_fixture(&device);
    let (_,retained)=context(&device);
    let retained_documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    mentions[0].retained=mention_union(&context(&device).0,&retained_documents,&[],&retained,10,3).unwrap()[0].retained.clone();
    let groups=link_groups(&links,&[0.0,0.0,0.0]).entities;
    let mut scorer=evidence_scorer(&device);
    let output=scorer.forward(source.h_final.clone(),&mentions,groups.clone());
    let loss=crate::mention_selection::selection_loss(&output,&[None,Some(0),None],&[Some(false),Some(true),None]);
    assert_eq!(loss.known,[2,2]);
    let gradients=loss.component.backward();
    let gradient=scorer.component.weight.val().grad(&gradients).unwrap();
    assert!(gradient.clone().abs().sum().into_scalar::<f32>()>0.0);
    scorer.component.weight=Param::from_tensor((scorer.component.weight.val()-gradient*0.5).detach());
    let output=scorer.forward(source.h_final.clone(),&mentions,groups);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"AlAlice B",token_offsets:&[(0,2),(2,7),(8,9)]}];
    let bank=selected_bank(&layout,&documents,mentions,links,Tensor::zeros([3],&device),output,Some(1)).unwrap();
    assert_eq!(bank.entities[0].selected_alias,(0,7));
    assert!(bank.mentions[1].retained.is_empty());assert!(bank.mentions[1].kept);assert!(!bank.mentions[0].kept);
    assert_eq!(bank.selection.component_logits.dims(),[3],"capped-out candidates still have training scores");
}

#[test]
fn trained_longer_alias_supplies_pair_endpoints_without_alias_cartesian_rows_cpu() {
    let device=Device::ndarray().autodiff();let (layout,context,mentions,links,_)=utility_fixture(&device);
    let groups=link_groups(&links,&[1.0,0.0,0.0]).entities;
    let mut scorer=evidence_scorer(&device);
    let output=scorer.forward(context.h_final.clone(),&mentions,groups.clone());
    let losses=crate::mention_selection::selection_loss(&output,&[None,Some(0),Some(1)],&[Some(false),Some(true),Some(true)]);
    let gradients=losses.alias.backward();
    let gradient=scorer.alias.weight.val().grad(&gradients).unwrap();
    assert!(gradient.clone().abs().sum().into_scalar::<f32>()>0.0);
    scorer.alias.weight=Param::from_tensor((scorer.alias.weight.val()-gradient*0.5).detach());
    let output=scorer.forward(context.h_final.clone(),&mentions,groups);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"AlAlice B",token_offsets:&[(0,2),(2,7),(8,9)]}];
    let bank=selected_bank(&layout,&documents,mentions,links,Tensor::zeros([3],&device),output,Some(32)).unwrap();
    assert_eq!(bank.entities[0].mentions,vec![(0,2),(0,7)],"other aliases remain in the entity inventory");
    assert_eq!(bank.entities[0].selected_alias,(0,7),"utility beats the earlier shorter legal alias");
    assert_eq!(bank.documents[0][0].entities[0].mentions,vec![TokenSpan::new(0,2)]);
    assert_eq!(bank.plan.slot_count(),2,"two entities still produce exactly two ordered non-self rows");
    let context=context.for_plan(&bank.plan).unwrap();let observed=bank.observed(&context).unwrap();
    assert_eq!(context.coherent_span(0,0,observed[0][0].unwrap(),observed[0][1].unwrap()),Some((0,7)));
    assert_eq!(context.coherent_span(0,1,observed[1][2].unwrap(),observed[1][3].unwrap()),Some((0,7)));
}

#[test]
fn provided_training_and_inference_use_learned_alias_and_one_alias_pool_cpu() {
    let device=Device::ndarray().autodiff();device.seed(20261028);
    let mut config=crate::RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),16),
        crate::OntologyConfig::synthetic());
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;
    config.encoder.backbone.lngram.memory_dim=2;config.encoder.backbone.swiglu.d_ff=8;
    config.encoder.backbone=config.encoder.backbone.clone().with_shared_operator_settings();
    let mut model=config.init(&device).unwrap();let hidden=config.denoiser.hidden;
    let width=crate::mention_selection::MENTION_SELECTION_WIDTH;
    let input=3*hidden+crate::mention_selection::MENTION_EVIDENCE;
    let mut projection=vec![0.0f32;input*width];projection[0]=1.0;
    model.mention_selection.projection.weight=Param::from_tensor(Tensor::from_data(TensorData::new(projection,[input,width]),&device));
    model.mention_selection.projection.bias=Some(Param::from_tensor(Tensor::zeros([width],&device)));
    let mut utility=vec![0.0f32;width];utility[0]=1.0;
    model.mention_selection.alias.weight=Param::from_tensor(Tensor::from_data(TensorData::new(utility,[width,1]),&device));
    model.mention_selection.alias.bias=Some(Param::from_tensor(Tensor::zeros([1],&device)));
    let layout=BatchLayout::new(dre_core::DocumentLayout::one_document_per_row(&[3],3),&device);
    let bootstrap=SlotPlan::queries(&layout.host,&[vec![0]]).unwrap();
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"Al Alice B",token_offsets:&[(0,2),(3,8),(9,10)]}];
    let mut values=vec![0.0;3*hidden];values[hidden]=2.0;values[2*hidden]=-2.0;
    let source=Tensor::from_data(TensorData::new(values,[1,3,hidden]),&device);
    let context=SourcePointerContext::new(&bootstrap,source.clone(),&documents,model.denoiser.pointer_head.none.val()).unwrap();
    let metadata=vec![
        crate::learned_output::ProvidedEntity {row:0,document:0,entity:0,id:"native-subject".into(),
            mentions:vec![(0,2),(3,8)],selected_alias:(0,0),facts:None},
        crate::learned_output::ProvidedEntity {row:0,document:0,entity:1,id:"native-object".into(),
            mentions:vec![(9,10)],selected_alias:(0,0),facts:None},
    ];
    let training=provided_bank(&model,&layout,&context,&documents,metadata.clone()).unwrap();
    let inference=provided_bank(&model.valid(),&layout,&context,&documents,metadata.clone()).unwrap();
    for bank in [&training,&inference] {
        assert_eq!(bank.entities[0].id,"native-subject");
        assert_eq!(bank.entities[0].mentions,vec![(0,2),(3,8)]);
        assert_eq!(bank.entities[0].selected_alias,(3,8),"learned utility must beat the first legal alias");
        assert_eq!(bank.documents[0][0].entities[0].mentions,vec![TokenSpan::new(1,2)],
            "pair pooling excludes every unselected alias without deleting the supplied inventory");
    }
    let train_plan=SlotPlan::new(&layout.host,&training.documents,&Candidates::AllOrderedPairs).unwrap();
    let infer_plan=SlotPlan::new(&layout.host,&inference.documents,&Candidates::AllOrderedPairs).unwrap();
    assert_eq!(train_plan.slot_count(),2);assert_eq!(infer_plan.slot_count(),2);
    let train_context=context.for_plan(&train_plan).unwrap();let infer_context=context.for_plan(&infer_plan).unwrap();
    let train_observed=bank_observations(&train_plan,&train_context,&training.entities).unwrap();
    let infer_observed=bank_observations(&infer_plan,&infer_context,&inference.entities).unwrap();
    assert_eq!(train_observed,infer_observed);
    assert_eq!(train_context.coherent_span(0,0,train_observed[0][0].unwrap(),train_observed[0][1].unwrap()),Some((3,8)));
    let train_features=model.pairs.forward(source.clone(),&train_plan.tensors(&device));
    let infer_features=model.valid().pairs.forward(source.clone(),&infer_plan.tensors(&device));
    assert_eq!(train_features.entities.to_data(),infer_features.entities.to_data());
    assert_eq!(train_features.pairs.to_data(),infer_features.pairs.to_data());
    let mut all_aliases=training.documents.clone();
    all_aliases[0][0].entities[0]=Entity::provided(vec![TokenSpan::new(0,1),TokenSpan::new(1,2)]);
    let all_plan=SlotPlan::new(&layout.host,&all_aliases,&Candidates::AllOrderedPairs).unwrap();
    let all_features=model.valid().pairs.forward(source,&all_plan.tensors(&device));
    assert_ne!(train_features.entities.to_data(),all_features.entities.to_data(),
        "the downstream pair encoder must actually consume the single-selected-alias pool");
    let mut partial=metadata.clone();partial[0].mentions.insert(0,(100,101));
    let usable=provided_bank(&model,&layout,&context,&documents,partial.clone()).unwrap();
    assert_eq!(usable.entities[0].selected_alias,(3,8),
        "unrepresentable aliases do not replace learned ranking of the remaining legal aliases");
    assert_eq!(usable.entities[0].mentions,vec![(0,2),(3,8)],"every usable supplied alias survives in the internal bank");
    assert_eq!(usable.selection.components[0].mentions.len(),2);
    assert_eq!(usable.selection.alias_logits.dims(),[3]);
    partial[0].mentions=vec![(100,101)];
    assert!(provided_bank(&model,&layout,&context,&documents,partial).is_err(),"only an entity with no usable alias is unavailable");
    model.mention_selection.alias.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    assert!(matches!(provided_bank(&model,&layout,&context,&documents,metadata),
        Err(MentionBankError::NonfiniteUtilities)),"nonfinite utility is not converted into an alias fallback");
}

#[test]
fn selection_scores_receive_source_gradients_and_dirty_unknown_scores_are_excluded_cpu() {
    let device=Device::ndarray().autodiff();let (_,context,mentions,links,source)=utility_fixture(&device);
    let groups=link_groups(&links,&[0.0,0.0,0.0]).entities;
    let scorer=crate::mention_selection::MentionSelection::new(4,&device);
    let output=scorer.forward(context.h_final.clone(),&mentions,groups.clone());
    let losses=crate::mention_selection::selection_loss(&output,&[Some(0),None,None],&[Some(true),Some(false),None]);
    let gradients=losses.total.backward();
    for tensor in [scorer.projection.weight.val().grad(&gradients),scorer.component.weight.val().grad(&gradients),
        scorer.alias.weight.val().grad(&gradients)] {
        assert!(tensor.unwrap().abs().sum().into_scalar::<f32>()>0.0);
    }
    assert!(source.grad(&gradients).unwrap().abs().sum().into_scalar::<f32>()>0.0);
    let component=Tensor::from_data([0.0f32,0.0,f32::NAN],&device).require_grad();
    let alias=Tensor::from_data([0.0f32,0.0,f32::NAN],&device).require_grad();
    let output=crate::mention_selection::MentionSelectionOutput {component_logits:component.clone(),alias_logits:alias.clone(),
        components:groups,component_owners:vec![(0,0);3],alias_owners:vec![(0,0);3]};
    let losses=crate::mention_selection::selection_loss(&output,&[Some(0),None,None],&[Some(true),Some(false),None]);
    assert!(losses.total.clone().into_scalar::<f32>().is_finite());let gradients=losses.total.backward();
    for tensor in [component,alias] {
        let gradient=tensor.grad(&gradients).unwrap().to_data().try_to_vec::<f32>().unwrap();
        assert!(gradient[0]<0.0&&gradient[1]>0.0);assert_eq!(gradient[2],0.0);
    }
    let all_unknown=crate::mention_selection::selection_loss(&output,&[None;3],&[None;3]);
    assert_eq!(all_unknown.known,[0,0]);assert_eq!(all_unknown.total.into_scalar::<f32>(),0.0);
}

#[test]
fn false_same_entity_merge_is_a_different_link_and_negative_component_not_an_alias_fix_cpu() {
    use dre_relations::same_entity::{SameEntityLinkerConfig,LinkTarget,link_targets};
    let device=Device::ndarray().autodiff();let (_,context,mentions,links,_)=utility_fixture(&device);
    let identities=[Some(0),Some(0),Some(1)];
    assert_eq!(link_targets(&links,&identities),vec![LinkTarget::Same,LinkTarget::Different,LinkTarget::Different]);
    let mut linker=SameEntityLinkerConfig::new().with_source_hidden(4).init(&device);
    linker.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    linker.output.bias=Some(Param::from_tensor(Tensor::full([1],2.0,&device)));
    let targets=[LinkTarget::Unknown,LinkTarget::Different,LinkTarget::Unknown];
    let link_loss=linker.training_loss(context.h_final.clone(),&links,None,&targets).loss;
    let groups=link_groups(&links,&[1.0,1.0,1.0]).entities;
    let scorer=evidence_scorer(&device);
    let output=scorer.forward(context.h_final.clone(),&mentions,groups);
    let losses=crate::mention_selection::selection_loss(&output,&identities,&[Some(true);3]);
    assert_eq!(losses.known,[1,3]);assert_eq!(losses.positive,[0,3]);
    let gradients=(link_loss+losses.component).backward();
    assert!(linker.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap().into_scalar::<f32>()>0.0,
        "the falsely merged positive endpoints push the link logit downward");
    assert!(scorer.component.bias.as_ref().unwrap().val().grad(&gradients).unwrap().into_scalar::<f32>()>0.0);
}

#[test]
fn retained_age_uses_actual_document_transition_and_declared_horizon_cpu() {
    let device=Device::ndarray();let (context,retained)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let union=mention_union(&context,&documents,&[],&retained,12,7).unwrap();
    assert_eq!(union[0].retained[0].age,0.5);
    assert!(mention_union(&context,&documents,&[],&retained,0,0).is_err());
}

#[test]
fn partial_source_known_unused_entities_are_unknown_admission_but_positive_grounding_cpu() {
    let device=Device::ndarray().autodiff();let (_,context,mentions,links,_)=utility_fixture(&device);
    let groups=link_groups(&links,&[0.0,0.0,0.0]).entities;
    let scorer=evidence_scorer(&device);let output=scorer.forward(context.h_final.clone(),&mentions,groups);
    // The caller supplies None for unannotated relation use in REDFM/SREDFM, even when entity identity is known.
    let losses=crate::mention_selection::selection_loss(&output,&[Some(0),Some(0),None],&[None;3]);
    assert_eq!(losses.known,[0,2]);assert_eq!(losses.positive,[0,2]);
    assert_eq!(losses.component.into_scalar::<f32>(),0.0);
    let gradients=losses.alias.backward();
    assert!(scorer.alias.bias.as_ref().unwrap().val().grad(&gradients).unwrap().into_scalar::<f32>()<0.0,
        "known exact aliases receive positive grounding gradients, never invented relation negatives");
}

#[test]
fn bank_utility_uses_document_formation_call_not_a_slower_packed_document_cpu() {
    let device=Device::ndarray();let (alone_context,retained)=context(&device);
    let first=SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]};
    let alone=bank_mentions(&alone_context,&[first],&[],&retained,12,&BTreeMap::from([((0,0),7)])).unwrap();
    let layout=dre_core::DocumentLayout::packed(vec![vec![3,3]],6);
    let plan=SlotPlan::queries(&layout,&[vec![2,1]]).unwrap();
    let second=SourcePointerDocument {row:0,document:1,first_token:3,text:"abc",token_offsets:&[(0,1),(1,2),(2,3)]};
    let packed_context=SourcePointerContext::new(&plan,Tensor::zeros([1,6,2],&device),&[first,second],Tensor::zeros([2],&device)).unwrap();
    let empty=CommitState::empty(1,1,&device);
    let packed_retained=CommitState {
        known:Tensor::cat(vec![retained.known.clone(),empty.known],1),
        values:Tensor::cat(vec![retained.values.clone(),empty.values],1),
        bytes:Tensor::cat(vec![retained.bytes.clone(),empty.bytes],1),
        rounds:Tensor::cat(vec![retained.rounds.clone(),empty.rounds],1),
        statistics:Tensor::cat(vec![retained.statistics.clone(),empty.statistics],1),
    };
    let packed=bank_mentions(&packed_context,&[first,second],&[],&packed_retained,12,
        &BTreeMap::from([((0,0),7),((0,1),9)])).unwrap();
    let ages=|mentions:&[UnionMention]|mentions.iter().flat_map(|mention|mention.retained.iter().map(|record|record.age)).collect::<Vec<_>>();
    assert_eq!(ages(&alone),ages(&packed));assert_eq!(alone[0].retained[0].age,0.5);
    let components=alone.iter().enumerate().map(|(index,mention)|LinkedEntity {row:0,document:0,
        mentions:vec![index],byte_spans:vec![(mention.raw_start,mention.raw_end)]}).collect::<Vec<_>>();
    let scorer=crate::mention_selection::MentionSelection::new(2,&device);
    let alone=scorer.forward(alone_context.h_final.clone(),&alone,components.clone());
    let packed=scorer.forward(packed_context.h_final.clone(),&packed,components);
    assert_eq!(alone.component_logits.to_data().try_to_vec::<f32>().unwrap(),packed.component_logits.to_data().try_to_vec::<f32>().unwrap());
    assert_eq!(alone.alias_logits.to_data().try_to_vec::<f32>().unwrap(),packed.alias_logits.to_data().try_to_vec::<f32>().unwrap());
}
