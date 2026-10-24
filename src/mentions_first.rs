//! Exact-offset mention union and one learned grouping at the round-three layout transition.
use std::collections::BTreeMap;

use burn::prelude::*;
use dre_core::BatchLayout;
use dre_relations::{Candidates,DocumentEntities,Entity,SlotPlan,TokenSpan};
use dre_relations::mention_head::ScoredMention;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::commitment::{CommitState,ENDPOINT_STATISTICS,COMMIT_STATISTICS};
use dre_relations::boundary_pair::BoundaryCommitSnapshot;
use dre_relations::same_entity::{LinkBatch,LinkMention,LinkedEntity,link_groups};
use serde::Serialize;
use crate::RelationExtractor;
#[derive(Debug)]
pub enum MentionBankError {
    NonfiniteLinks,
    InvalidSource(String),
}
impl std::fmt::Display for MentionBankError {
    fn fmt(&self,formatter:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        match self {
            Self::NonfiniteLinks=>formatter.write_str("nonfinite same-entity probabilities at the mention-bank transition"),
            Self::InvalidSource(message)=>formatter.write_str(message),
        }
    }
}
impl std::error::Error for MentionBankError {}
impl From<String> for MentionBankError {fn from(message:String)->Self {Self::InvalidSource(message)}}


#[derive(Clone,Debug,Serialize)]
pub struct RetainedMentionRecord {
    pub query:usize,
    /// Subject is zero; object is one.
    pub role:usize,
    pub writing_round:usize,
    pub endpoint_rounds:[usize;2],
    pub age:f32,
    pub token_start:usize,
    pub token_end:usize,
    pub start_byte:usize,
    pub end_byte:usize,
    pub writing_statistics:[f32;2*ENDPOINT_STATISTICS],
}

#[derive(Clone,Debug,Serialize)]
pub struct UnionMention {
    pub row:usize,pub document:usize,
    pub raw_start:usize,pub raw_end:usize,
    pub token_start:usize,pub token_end:usize,
    pub head_score:Option<f32>,
    pub retained:Vec<RetainedMentionRecord>,
    /// Whether this full-union mention belongs to an entity selected for relation rounds and output.
    pub kept:bool,
}

#[derive(Clone,Debug,Default,Serialize)]
pub struct MentionBankCounts {
    pub head_only:usize,pub retained_only:usize,pub overlap:usize,
    pub union:usize,pub linked_entities:usize,
    pub capped_documents:usize,pub dropped_entities:usize,pub dropped_mentions:usize,
}

#[derive(Clone,Debug,Serialize)]
pub struct PredictedEntity {
    pub row:usize,pub document:usize,pub entity:usize,pub id:String,
    pub mentions:Vec<(usize,usize)>,
}

pub struct PredictedEntityBank {
    pub documents:Vec<Vec<DocumentEntities>>,
    pub entities:Vec<PredictedEntity>,
    pub linked_entities_before_cap:Vec<Vec<usize>>,
    pub mentions:Vec<UnionMention>,
    pub link_batch:LinkBatch,
    pub link_logits:Tensor<1>,
    pub counts:MentionBankCounts,
}
impl PredictedEntityBank {
    /// Materialize pair rows only for consumers that execute the predicted bank unchanged.
    /// Training first mixes gold/predicted documents and constructs its grouped plans instead.
    pub fn plan(&self,layout:&dre_core::DocumentLayout)->Result<SlotPlan,String>{
        SlotPlan::new(layout,&self.documents,&Candidates::AllOrderedPairs).map_err(|error|error.to_string())
    }
    /// Fixed supplied endpoints for the new pair rows. No old query row supplies relation state.
    pub fn observed(&self,plan:&SlotPlan,context:&SourcePointerContext)->Result<Vec<[Option<PointerEndpoint>;4]>,String> {
        let mut endpoints=BTreeMap::new();
        for entry in &self.entities{
            endpoints.entry((entry.row,entry.document,entry.entity)).or_insert_with(||
                entry.mentions.iter().find_map(|&(start,end)|context.span_endpoints(entry.row,entry.document,start,end).into_iter().next()));
        }
        let mut values=vec![[None;4];plan.batch()*plan.slots_per_row()];
        for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
            let endpoint=|entity|endpoints.get(&(row,slot.document,entity))
                .ok_or_else(||"predicted pair entity is missing from its immutable bank".to_string())?
                .ok_or_else(||"predicted entity has no legal exact source representation".to_string());
            let subject=endpoint(slot.subject)?;let object=endpoint(slot.object)?;
            values[row*plan.slots_per_row()+query]=[Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])];
        }}
        Ok(values)
    }
}

/// Deduplicate exact document-local byte intervals; only complete coherent commitments enter.
/// A supplied snapshot must come from this same commitment state and writing round.
pub fn mention_union(context:&SourcePointerContext,documents:&[SourcePointerDocument<'_>],head:&[ScoredMention],
    commit:&CommitState,horizon:usize,current_round:usize,snapshot:Option<&BoundaryCommitSnapshot>)->Result<Vec<UnionMention>,String> {
    let [batch,queries,_]=commit.known.dims();
    let snapshot=match snapshot{
        Some(snapshot)=>std::borrow::Cow::Borrowed(snapshot),
        None=>std::borrow::Cow::Owned(BoundaryCommitSnapshot{
            known:commit.known.clone().int().to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?,
            values:commit.values.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?,
            bytes:commit.bytes.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?,
            statistics:commit.statistics.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?,
        }),
    };
    let (known,values,bytes,stats)=(&snapshot.known,&snapshot.values,&snapshot.bytes,&snapshot.statistics);
    let rounds=commit.rounds.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
    let mut merged=BTreeMap::<(usize,usize,usize,usize),UnionMention>::new();
    let canonical=|row,document,start,end|->Result<(usize,usize),String> {
        context.span_endpoints(row,document,start,end).into_iter().map(|[start,end]|(start.token,end.token+1)).min()
            .ok_or_else(||"mention union interval has no legal exact source representation".to_string())
    };
    for candidate in head {
        let span=candidate.span;let key=(span.row,span.document,candidate.raw_start,candidate.raw_end);
        let (token_start,token_end)=canonical(key.0,key.1,key.2,key.3)?;
        let entry=merged.entry(key).or_insert_with(||UnionMention {row:key.0,document:key.1,raw_start:key.2,raw_end:key.3,
            token_start,token_end,head_score:None,retained:Vec::new(),kept:true});
        let score=candidate.score as f32;
        if entry.head_score.is_none_or(|old|score>old) {entry.head_score=Some(score);}
    }
    for row in 0..batch {for query in 0..queries {
        let flat=row*queries+query;
        let Some(document)=context.slot_documents[row][query] else {continue;};
        let source=documents.iter().find(|source|source.row==row&&source.document==document)
            .ok_or_else(||"retained mention source document is missing".to_string())?;
        for role in 0..2 {
            let field=1+2*role;
            if known[flat*5+field]==0||known[flat*5+field+1]==0 {continue;}
            let start_token=usize::try_from(values[flat*5+field]).map_err(|_|"negative committed start token")?;
            let start_byte=usize::try_from(bytes[flat*4+2*role]).map_err(|_|"negative committed start byte")?;
            let end_token=usize::try_from(values[flat*5+field+1]).map_err(|_|"negative committed end token")?;
            let end_byte=usize::try_from(bytes[flat*4+2*role+1]).map_err(|_|"negative committed end byte")?;
            if start_token==context.none||end_token==context.none {continue;}
            let start=context.token_offsets[row].get(start_token).and_then(Option::as_ref)
                .ok_or_else(||"retained start token is outside source".to_string())?;
            let end=context.token_offsets[row].get(end_token).and_then(Option::as_ref)
                .ok_or_else(||"retained end token is outside source".to_string())?;
            if start.document!=document||end.document!=document||!start.valid_offsets.contains(&start_byte)||!end.valid_offsets.contains(&end_byte) {
                return Err("retained mention contains an illegal source boundary".into());
            }
            let Some((raw_start,raw_end))=context.coherent_span(row,query,
                PointerEndpoint {token:start_token,byte_offset:start_byte},PointerEndpoint {token:end_token,byte_offset:end_byte}) else {continue;};
            if source.text.get(raw_start..raw_end).is_none() {continue;}
            let (token_start,token_end)=canonical(row,document,raw_start,raw_end)?;
            let entry=merged.entry((row,document,raw_start,raw_end)).or_insert_with(||UnionMention {row,document,raw_start,raw_end,
                token_start,token_end,head_score:None,retained:Vec::new(),kept:true});
            let endpoint_rounds=[rounds[flat*5+field] as usize,rounds[flat*5+field+1] as usize];
            let writing_round=endpoint_rounds[0].max(endpoint_rounds[1]);
            let age=current_round.saturating_sub(writing_round) as f32/horizon as f32;
            let statistic_start=flat*COMMIT_STATISTICS+2*role*ENDPOINT_STATISTICS;
            entry.retained.push(RetainedMentionRecord {query,role,writing_round,endpoint_rounds,
                age,token_start:start_token,token_end:end_token+1,start_byte,end_byte,
                writing_statistics:stats[statistic_start..statistic_start+2*ENDPOINT_STATISTICS].try_into().expect("two endpoint writing summaries")});
        }
    }}
    Ok(merged.into_values().collect())
}

/// Select linked entities independently per document, without changing the full-union linker loss.
fn cap_entity_groups(mut groups:Vec<LinkedEntity>,mentions:&[UnionMention],limit:Option<usize>)
    ->(Vec<LinkedEntity>,usize,usize,usize) {
    let Some(limit)=limit else {return (groups,0,0,0);};
    let priority=|group:&LinkedEntity| {
        let retained=group.mentions.iter().any(|&index|!mentions[index].retained.is_empty());
        let score=group.mentions.iter().filter_map(|&index|mentions[index].head_score).max_by(f32::total_cmp);
        let earliest=group.mentions.iter().map(|&index|(mentions[index].raw_start,mentions[index].raw_end)).min().unwrap();
        (retained,score.unwrap_or(f32::NEG_INFINITY),earliest)
    };
    groups.sort_by(|left,right| {
        let a=priority(left);let b=priority(right);
        (left.row,left.document).cmp(&(right.row,right.document))
            .then_with(||b.0.cmp(&a.0)).then_with(||b.1.total_cmp(&a.1)).then_with(||a.2.cmp(&b.2))
    });
    let mut counts=BTreeMap::<(usize,usize),usize>::new();
    let mut capped_documents=0;let mut dropped_entities=0;let mut dropped_mentions=0;
    groups.retain(|group| {
        let count=counts.entry((group.row,group.document)).or_default();*count+=1;
        if *count<=limit {return true;}
        capped_documents+=usize::from(*count==limit+1);
        dropped_entities+=1;dropped_mentions+=group.mentions.len();false
    });
    (groups,capped_documents,dropped_entities,dropped_mentions)
}

/// Freeze the round-three union into immutable linked entity membership, with no gold input.
pub fn predicted_bank(model:&RelationExtractor,layout:&BatchLayout,context:&SourcePointerContext,
    documents:&[SourcePointerDocument<'_>],head:&[ScoredMention],commit:&CommitState,
    max_predicted_entities:Option<usize>,snapshot:Option<&BoundaryCommitSnapshot>)->Result<PredictedEntityBank,MentionBankError> {
    let mut mentions=mention_union(context,documents,head,commit,10,3,snapshot)?;
    let links=mentions.iter().map(|mention| {
        let source=documents.iter().find(|source|source.row==mention.row&&source.document==mention.document)
            .ok_or_else(||"head mention source document is missing".to_string())?;
        let text=source.text.get(mention.raw_start..mention.raw_end).ok_or_else(||"head mention does not slice source UTF-8".to_string())?;
        Ok(LinkMention {row:mention.row,document:mention.document,token_start:mention.token_start,token_end:mention.token_end,
            byte_start:mention.raw_start,byte_end:mention.raw_end,text:text.into()})
    }).collect::<Result<Vec<_>,String>>()?;
    let link_batch=LinkBatch::within_documents(links).map_err(|error|error.to_string())?;
    let link_logits=model.same_entity_linker.forward(context.h_final.clone(),&link_batch,None);
    let probabilities=burn::tensor::activation::sigmoid(link_logits.clone()).to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
    if probabilities.iter().any(|value|!value.is_finite()) {return Err(MentionBankError::NonfiniteLinks);}
    let groups=link_groups(&link_batch,&probabilities);
    let linked_entities=groups.entities.len();
    let mut linked_entities_before_cap=layout.host.documents_per_row().iter().map(|documents|vec![0;documents.len()]).collect::<Vec<_>>();
    for group in &groups.entities {linked_entities_before_cap[group.row][group.document]+=1;}
    let (groups,capped_documents,dropped_entities,dropped_mentions)=cap_entity_groups(groups.entities,&mentions,max_predicted_entities);
    for mention in &mut mentions {mention.kept=false;}
    let mut bank_documents=layout.host.documents_per_row().iter().map(|documents|vec![DocumentEntities::default();documents.len()]).collect::<Vec<_>>();
    let mut entities=Vec::with_capacity(groups.len());
    for group in groups {
        for &index in &group.mentions {mentions[index].kept=true;}
        let first=documents.iter().find(|document|document.row==group.row&&document.document==group.document)
            .ok_or_else(||"linked entity document is missing".to_string())?.first_token;
        let entity=bank_documents[group.row][group.document].entities.len();
        let spans=group.mentions.iter().map(|&index|TokenSpan::new(mentions[index].token_start-first,mentions[index].token_end-first)).collect();
        bank_documents[group.row][group.document].entities.push(Entity::provided(spans));
        entities.push(PredictedEntity {row:group.row,document:group.document,entity,id:format!("predicted_entity_{entity}"),mentions:group.byte_spans});
    }
    let counts=MentionBankCounts {head_only:mentions.iter().filter(|mention|mention.head_score.is_some()&&mention.retained.is_empty()).count(),
        retained_only:mentions.iter().filter(|mention|mention.head_score.is_none()).count(),
        overlap:mentions.iter().filter(|mention|mention.head_score.is_some()&&!mention.retained.is_empty()).count(),
        union:mentions.len(),linked_entities,capped_documents,dropped_entities,dropped_mentions};
    Ok(PredictedEntityBank {documents:bank_documents,entities,linked_entities_before_cap,mentions,link_batch,link_logits,counts})
}

#[cfg(test)]
#[path="mentions_first_tests.rs"]
mod tests;
