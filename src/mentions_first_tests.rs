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
    let union=mention_union(&context,&documents,&head,&retained,10,3,None).unwrap();
    let snapshot=BoundaryCommitSnapshot{
        known:retained.known.clone().int().to_data().try_to_vec_as::<i32>().unwrap(),
        values:retained.values.to_data().try_to_vec_as::<i32>().unwrap(),
        bytes:retained.bytes.to_data().try_to_vec_as::<i32>().unwrap(),
        statistics:retained.statistics.to_data().try_to_vec_as::<f32>().unwrap(),
    };
    let reused=mention_union(&context,&documents,&head,&retained,10,3,Some(&snapshot)).unwrap();
    assert_eq!(serde_json::to_value(&union).unwrap(),serde_json::to_value(&reused).unwrap(),
        "host snapshot reuse must preserve exact intervals, writing rounds, ages, scores and FP32 statistics");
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
    assert!(mention_union(&context,&documents,&invalid,&retained,10,3,None).is_err(),"never repair a mid-codepoint prediction");
}

#[test]
fn a5_predicted_bank_links_once_and_never_receives_gold_ids_or_types_cpu() {
    let device=Device::ndarray();device.seed(20261023);
    let mut config=crate::RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),16),crate::OntologyConfig::synthetic());
    config.encoder.backbone.lngram.routes=1;config.encoder.backbone.lngram.bits_per_route=2;config.encoder.backbone.lngram.memory_dim=2;
    config.encoder.backbone.swiglu.d_ff=8;
    let mut model=config.init(&device).unwrap().valid();
    model.same_entity_linker.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],-1000.0,&device)));
    let layout=BatchLayout::new(dre_core::DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,512],&device),&documents,model.denoiser.pointer_head.none.val()).unwrap();
    let retained=CommitState::empty(1,1,&device);
    let head=[ScoredMention {span:MentionSpan {row:0,document:0,token_start:0,token_end:1},raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:1.0},
        ScoredMention {span:MentionSpan {row:0,document:0,token_start:1,token_end:2},raw_start:2,raw_end:5,start_byte:0,end_byte:3,score:1.0}];
    let bank=predicted_bank(&model,&layout,&context,&documents,&head,&retained,Some(32),None).unwrap();
    let plan=bank.plan(&layout.host).unwrap();
    assert_eq!(bank.counts.union,2);assert_eq!(bank.counts.linked_entities,2);assert_eq!(plan.slot_count(),2);
    assert!(bank.entities.iter().all(|entity|entity.id.starts_with("predicted_entity_")));
    assert!(bank.documents[0][0].entities.iter().all(|entity|entity.entity_type.is_none()));
    let pair_context=context.for_plan(&plan).unwrap();assert!(bank.observed(&plan,&pair_context).unwrap().iter().all(|fields|fields.iter().all(Option::is_some)));
    let capped=predicted_bank(&model,&layout,&context,&documents,&head,&retained,Some(1),None).unwrap();
    assert_eq!(capped.entities[0].mentions,vec![(0,2)],"equal head scores prefer the earliest exact byte span");
    assert_eq!(capped.mentions.len(),2);assert_eq!(capped.mentions.iter().filter(|mention|mention.kept).count(),1);
    assert!(capped.mentions[0].kept);assert!(!capped.mentions[1].kept);assert_eq!(capped.plan(&layout.host).unwrap().slot_count(),0);
    assert_eq!(capped.linked_entities_before_cap,vec![vec![2]]);
    assert_eq!((capped.counts.capped_documents,capped.counts.dropped_entities,capped.counts.dropped_mentions),(1,1,1));
    assert_eq!(capped.link_batch.mentions().len(),2);assert_eq!(capped.link_logits.dims(),[1],
        "linker supervision still includes mentions removed from the relation bank");
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],1000.0,&device)));
    let merged=predicted_bank(&model,&layout,&context,&documents,&head,&retained,Some(32),None).unwrap();
    assert_eq!(merged.entities.len(),1);assert_eq!(merged.entities[0].mentions,vec![(0,2),(2,5)]);assert_eq!(merged.plan(&layout.host).unwrap().slot_count(),0);
    let empty=predicted_bank(&model,&layout,&context,&documents,&[],&retained,Some(32),None).unwrap();
    assert!(empty.entities.is_empty());assert_eq!(empty.plan(&layout.host).unwrap().slot_count(),0,"no missing-gold fallback");
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    assert!(matches!(predicted_bank(&model,&layout,&context,&documents,&head,&retained,Some(32),None),Err(MentionBankError::NonfiniteLinks)),
        "invalid linker output must not become an invented singleton bank");
}

#[test]
fn a5_unknown_relation_and_missing_mentions_do_not_create_extra_union_entries_cpu() {
    let device=Device::ndarray();let (context,mut retained)=context(&device);
    retained.known=Tensor::from_data(TensorData::new(vec![true,true,false,false,true,true,false,true,true,false],[1,2,5]),&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    assert!(mention_union(&context,&documents,&[],&retained,10,3,None).unwrap().is_empty());
}

#[test]
fn incomplete_or_incoherent_committed_roles_never_become_repaired_mentions_cpu() {
    let device=Device::ndarray();let (context,mut commit)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    commit.values=Tensor::from_data(TensorData::new(vec![0i32,1,0,3,3,0,0,0,3,3],[1,2,5]),&device);
    commit.known=Tensor::from_data(TensorData::new(vec![false,true,true,true,true,false,true,false,false,false],[1,2,5]),&device);
    assert!(mention_union(&context,&documents,&[],&commit,10,3,None).unwrap().is_empty());
}

#[test]
fn a5_entity_cap_prioritizes_retained_then_maximum_score_then_exact_offsets_deterministically_cpu() {
    let device=Device::ndarray();let (context,retained)=context(&device);
    let documents=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éBob!",token_offsets:&[(0,2),(2,5),(5,6)]}];
    let record=mention_union(&context,&documents,&[],&retained,10,3,None).unwrap()[0].retained[0].clone();
    let mut mentions=Vec::new();
    for (start,end,score,kept) in [(0,2,Some(100.0),false),(10,11,None,true),(20,21,Some(2.0),true),
        (21,22,Some(7.0),false),(30,32,Some(5.0),false),(30,31,Some(5.0),false)] {
        mentions.push(UnionMention {row:0,document:0,raw_start:start,raw_end:end,token_start:0,token_end:1,head_score:score,
            retained:if kept {vec![record.clone()]}else{Vec::new()},kept:true});
    }
    mentions.push(UnionMention {row:1,document:0,..mentions[0].clone()});
    let group=|row,indices:Vec<usize>|LinkedEntity {row,document:0,
        byte_spans:indices.iter().map(|&index|(mentions[index].raw_start,mentions[index].raw_end)).collect(),mentions:indices};
    let groups=vec![group(0,vec![0]),group(0,vec![1]),group(0,vec![2,3]),group(0,vec![4]),group(0,vec![5]),group(1,vec![6])];
    let (selected,documents,entities,dropped)=cap_entity_groups(groups.clone(),&mentions,Some(4));
    assert_eq!(selected.iter().map(|group|group.mentions.clone()).collect::<Vec<_>>(),vec![vec![2,3],vec![1],vec![0],vec![5],vec![6]]);
    assert_eq!((documents,entities,dropped),(1,1,1),"each document has its own cap; linked aliases stay together");
    let mut reversed=groups.clone();reversed.reverse();
    assert_eq!(selected,cap_entity_groups(reversed,&mentions,Some(4)).0);
    assert_eq!(cap_entity_groups(groups.clone(),&mentions,None).0,groups,"uncapped banks keep all entities");
    let (selected,_,_,dropped)=cap_entity_groups(groups,&mentions,Some(1));
    assert_eq!(selected[0].mentions,vec![2,3]);assert_eq!(dropped,4,"removed entities lose all their mentions");
}

#[test]
fn a5_entity_cap_keeps_32_per_document_and_preserves_every_selected_alias_cpu() {
    let mentions=(0..40).map(|index|UnionMention {row:0,document:0,raw_start:index*2,raw_end:index*2+1,
        token_start:index,token_end:index+1,head_score:Some(index as f32),retained:Vec::new(),kept:true}).collect::<Vec<_>>();
    let groups=(0..40).map(|index|LinkedEntity {row:0,document:0,mentions:vec![index],
        byte_spans:vec![(mentions[index].raw_start,mentions[index].raw_end)]}).collect();
    let (selected,documents,entities,dropped)=cap_entity_groups(groups,&mentions,Some(32));
    assert_eq!((selected.len(),documents,entities,dropped),(32,1,8,8));
    assert_eq!(selected.first().unwrap().mentions,vec![39]);assert_eq!(selected.last().unwrap().mentions,vec![8]);
}
