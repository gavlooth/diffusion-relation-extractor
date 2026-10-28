//! Learned component admission and exact-alias utility on the uncapped model-produced mention union.
use std::collections::{BTreeMap,BTreeSet};

use burn::nn::{Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{IndexingUpdateOp,activation::{gelu,softplus}};
use dre_relations::commitment::ENDPOINT_STATISTICS;
use dre_relations::same_entity::LinkedEntity;

use crate::mentions_first::UnionMention;

pub const MENTION_EVIDENCE:usize=6+2*ENDPOINT_STATISTICS;
pub const MENTION_SELECTION_WIDTH:usize=64;

#[derive(Module,Debug)]
pub struct MentionSelection {
    pub projection:Linear,
    pub component:Linear,
    pub alias:Linear,
    source_hidden:usize,
}

#[derive(Debug,Clone)]
pub struct MentionSelectionOutput {
    /// Scores retain their graph before resource top-K or alias argmax.
    pub component_logits:Tensor<1>,
    pub alias_logits:Tensor<1>,
    /// Indices into the full mention union, including components not admitted to the relation layout.
    pub components:Vec<LinkedEntity>,
    pub component_owners:Vec<(usize,usize)>,
    pub alias_owners:Vec<(usize,usize)>,
}

impl MentionSelection {
    pub fn new(source_hidden:usize,device:&Device)->Self {
        Self {projection:LinearConfig::new(3*source_hidden+MENTION_EVIDENCE,MENTION_SELECTION_WIDTH).init(device),
            component:LinearConfig::new(MENTION_SELECTION_WIDTH,1).init(device),
            alias:LinearConfig::new(MENTION_SELECTION_WIDTH,1).init(device),source_hidden}
    }

    pub fn forward(&self,source:Tensor<3>,mentions:&[UnionMention],components:Vec<LinkedEntity>)->MentionSelectionOutput {
        let [rows,tokens,hidden]=source.dims();assert_eq!(hidden,self.source_hidden);
        let device=source.device();let count=mentions.len();let groups=components.len();
        let component_owners=components.iter().map(|group|(group.row,group.document)).collect();
        let alias_owners=mentions.iter().map(|mention|(mention.row,mention.document)).collect();
        if count==0 {
            assert_eq!(groups,0);
            return MentionSelectionOutput {component_logits:Tensor::zeros([0],&device),alias_logits:Tensor::zeros([0],&device),
                components,component_owners,alias_owners};
        }
        let index=|values:Vec<i32>| {let n=values.len();Tensor::<1,Int>::from_data(TensorData::new(values,[n]),&device)};
        let mut difference=vec![0isize;rows*(tokens+1)];
        let mut starts=Vec::with_capacity(count);let mut ends=Vec::with_capacity(count);
        let mut lower=Vec::with_capacity(count);let mut upper=Vec::with_capacity(count);
        let mut widths=Vec::with_capacity(count);let mut evidence=Vec::with_capacity(count*MENTION_EVIDENCE);
        for mention in mentions {
            assert!(mention.row<rows&&mention.token_start<mention.token_end&&mention.token_end<=tokens);
            let first=mention.row*(tokens+1)+mention.token_start;let last=mention.row*(tokens+1)+mention.token_end;
            difference[first]+=1;difference[last]-=1;
            starts.push((mention.row*tokens+mention.token_start) as i32);
            ends.push((mention.row*tokens+mention.token_end-1) as i32);
            lower.push(first as i32);upper.push(last as i32);widths.push((mention.token_end-mention.token_start) as f32);
            let retained=mention.retained.len();let scale=retained.max(1) as f32;
            let age=mention.retained.iter().map(|record|record.age).sum::<f32>()/scale;
            evidence.extend([f32::from(mention.head_score.is_some()),mention.head_score.unwrap_or(0.0),
                (retained as f32).ln_1p(),age,((mention.token_end-mention.token_start) as f32).ln_1p(),
                ((mention.raw_end-mention.raw_start) as f32).ln_1p()]);
            for statistic in 0..2*ENDPOINT_STATISTICS {
                evidence.push(mention.retained.iter().map(|record|record.writing_statistics[statistic]).sum::<f32>()/scale);
            }
        }
        let mut missing=Vec::with_capacity(rows*tokens);
        for row in 0..rows {let mut active=0isize;for token in 0..tokens {
            active+=difference[row*(tokens+1)+token];missing.push(active==0);
        }}
        let missing=Tensor::<3,Bool>::from_data(TensorData::new(missing,[rows,tokens,1]),&device);
        let prefix=Tensor::cat(vec![Tensor::zeros([rows,1,hidden],&device),source.clone().mask_fill(missing,0.0).cumsum(1)],1)
            .reshape([rows*(tokens+1),hidden]);
        let mean=(prefix.clone().select(0,index(upper))-prefix.select(0,index(lower)))
            /Tensor::<2>::from_data(TensorData::new(widths,[count,1]),&device);
        let source=source.reshape([rows*tokens,hidden]);
        let features=Tensor::cat(vec![source.clone().select(0,index(starts)),source.select(0,index(ends)),mean,
            Tensor::from_data(TensorData::new(evidence,[count,MENTION_EVIDENCE]),&device)],1);
        let representation=gelu(self.projection.forward(features));
        let alias_logits=self.alias.forward(representation.clone()).reshape([count]);
        let mut mention_groups=vec![usize::MAX;count];
        for (group,component) in components.iter().enumerate() {for &mention in &component.mentions {
            assert_eq!(mention_groups[mention],usize::MAX,"one component per union mention");mention_groups[mention]=group;
        }}
        assert!(mention_groups.iter().all(|&group|group<groups));
        let pooled=Tensor::<2>::zeros([groups,MENTION_SELECTION_WIDTH],&device).select_assign(0,
            index(mention_groups.into_iter().map(|group|group as i32).collect()),representation,IndexingUpdateOp::Add)
            /Tensor::<2>::from_data(TensorData::new(components.iter().map(|group|group.mentions.len() as f32).collect::<Vec<_>>(),[groups,1]),&device);
        let component_logits=self.component.forward(pooled).reshape([groups]);
        MentionSelectionOutput {component_logits,alias_logits,components,component_owners,alias_owners}
    }
}

#[derive(Debug,Clone)]
pub struct MentionSelectionLoss {
    /// Sum of document means, for the same logical-document normalization as the extraction objective.
    pub total:Tensor<1>,
    pub component:Tensor<1>,
    pub alias:Tensor<1>,
    /// Component and alias counts, respectively.
    pub known:[usize;2],
    pub positive:[usize;2],
}

/// `labels` rate admission as a native positive-relation endpoint, not generic entity existence. A known
/// entity unused by partial relation annotations is None; a negative requires declared annotation coverage.
/// Alias grounding is positive for every unambiguous source identity, negative only for a covered unmatched
/// mention. Ambiguous source matches must remain None in both inputs, including exhaustive sources.
/// A component with two known different entities is a known false merge, not a positive admission example.
/// Same-entity link targets remain `link_targets(..., identities)` and train the link that created that merge.
pub fn selection_loss(output:&MentionSelectionOutput,identities:&[Option<usize>],labels:&[Option<bool>])->MentionSelectionLoss {
    assert_eq!(identities.len(),output.alias_owners.len());assert_eq!(labels.len(),identities.len());
    assert!(labels.iter().zip(identities).all(|(label,identity)|*label!=Some(true)||identity.is_some()),
        "positive mention utility requires a source-valid identity");
    let device=output.alias_logits.device();
    // Admission predicts useful relation inventory; alias choice predicts exact source grounding.
    // An annotated entity with no positive rated relation is still a positive grounding example.
    let alias_labels=identities.iter().zip(labels).map(|(identity,label)| {
        if identity.is_some() {Some(true)}else if *label==Some(false) {Some(false)}else{None}
    }).collect::<Vec<_>>();
    let component_labels=output.components.iter().map(|group| {
        let known=group.mentions.iter().filter_map(|&mention|identities[mention]).collect::<BTreeSet<_>>();
        if known.len()>1 {Some(false)}
        else if group.mentions.iter().any(|&mention|labels[mention]==Some(true)) {Some(true)}
        else if group.mentions.iter().all(|&mention|labels[mention]==Some(false)) {Some(false)}else{None}
    }).collect::<Vec<_>>();
    let documents=|owners:&[(usize,usize)]| {
        let mut result=BTreeMap::<(usize,usize),Vec<usize>>::new();
        for (index,&owner) in owners.iter().enumerate() {result.entry(owner).or_default().push(index);}result
    };
    let mut component=Tensor::zeros([1],&device);let mut alias=Tensor::zeros([1],&device);
    for indices in documents(&output.component_owners).values() {
        component=component+known_loss(output.component_logits.clone(),indices,&component_labels,true);
    }
    for indices in documents(&output.alias_owners).values() {
        alias=alias+known_loss(output.alias_logits.clone(),indices,&alias_labels,false);
    }
    // Ranking is within predicted components. It never introduces alias Cartesian relation rows.
    let mut ranked=BTreeMap::<(usize,usize),Vec<Tensor<1>>>::new();
    for group in &output.components {
        let positive=group.mentions.iter().copied().filter(|&index|alias_labels[index]==Some(true)).collect::<Vec<_>>();
        let negative=group.mentions.iter().copied().filter(|&index|alias_labels[index]==Some(false)).collect::<Vec<_>>();
        if !positive.is_empty()&&!negative.is_empty() {
            ranked.entry((group.row,group.document)).or_default().push(ranking_loss(output.alias_logits.clone(),&positive,&negative));
        }
    }
    for losses in ranked.into_values() {alias=alias+Tensor::cat(losses,0).mean();}
    let count=|values:&[Option<bool>]|[values.iter().filter(|value|value.is_some()).count(),values.iter().filter(|&&value|value==Some(true)).count()];
    let components=count(&component_labels);let aliases=count(&alias_labels);
    MentionSelectionLoss {total:component.clone()+alias.clone(),component,alias,
        known:[components[0],aliases[0]],positive:[components[1],aliases[1]]}
}

fn select(logits:Tensor<1>,indices:&[usize])->Tensor<1> {
    let device=logits.device();logits.select(0,Tensor::<1,Int>::from_data(
        TensorData::new(indices.iter().map(|&index|index as i32).collect::<Vec<_>>(),[indices.len()]),&device))
}
fn ranking_loss(logits:Tensor<1>,positive:&[usize],negative:&[usize])->Tensor<1> {
    let rivals=select(logits.clone(),negative);let mut losses=Vec::with_capacity(positive.len());
    for &index in positive {losses.push(softplus(rivals.clone()-select(logits.clone(),&[index]),1.0).mean());}
    Tensor::cat(losses,0).mean()
}
fn known_loss(logits:Tensor<1>,indices:&[usize],labels:&[Option<bool>],rank:bool)->Tensor<1> {
    let positive=indices.iter().copied().filter(|&index|labels[index]==Some(true)).collect::<Vec<_>>();
    let negative=indices.iter().copied().filter(|&index|labels[index]==Some(false)).collect::<Vec<_>>();
    let class=|indices:&[usize],positive|softplus(if positive {select(logits.clone(),indices).neg()}else{select(logits.clone(),indices)},1.0).mean();
    match (positive.is_empty(),negative.is_empty()) {
        (false,false)=>{let bce=(class(&positive,true)+class(&negative,false))/2.0;
            if rank {bce+ranking_loss(logits,&positive,&negative)}else{bce}},
        (false,true)=>class(&positive,true),(true,false)=>class(&negative,false),
        (true,true)=>Tensor::zeros([1],&logits.device()),
    }
}
