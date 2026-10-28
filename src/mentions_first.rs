//! Exact-offset mention union, trained component admission and exact-alias choice at the learned layout change.
use std::collections::BTreeMap;

use burn::prelude::*;
use dre_core::BatchLayout;
use dre_relations::{Candidates,DocumentEntities,Entity,SlotPlan,TokenSpan};
use dre_relations::mention_head::ScoredMention;
use dre_relations::pointer::{PointerEndpoint,SourcePointerContext,SourcePointerDocument};
use dre_relations::commitment::{CommitState,ENDPOINT_STATISTICS,COMMIT_STATISTICS};
use dre_relations::same_entity::{LinkBatch,LinkMention,LinkedEntity,link_groups};
use serde::Serialize;
use crate::RelationExtractor;
use crate::mention_selection::{MentionSelectionOutput,MentionSelectionLoss};
#[derive(Debug)]
pub enum MentionBankError {
    NonfiniteLinks,
    NonfiniteUtilities,
    InvalidSource(String),
}
impl std::fmt::Display for MentionBankError {
    fn fmt(&self,formatter:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        match self {
            Self::NonfiniteLinks=>formatter.write_str("nonfinite same-entity probabilities at the mention-bank transition"),
            Self::NonfiniteUtilities=>formatter.write_str("nonfinite component or alias utility at the mention-bank transition"),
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
    /// The only exact raw grounding used by this entity's ordered-pair rows; other mentions remain aliases.
    pub selected_alias:(usize,usize),
    pub component:usize,
    pub component_utility:f32,
    pub alias_utility:f32,
}

pub struct PredictedEntityBank {
    pub documents:Vec<Vec<DocumentEntities>>,
    pub entities:Vec<PredictedEntity>,
    pub linked_entities_before_cap:Vec<Vec<usize>>,
    pub mentions:Vec<UnionMention>,
    pub link_batch:LinkBatch,
    pub link_logits:Tensor<1>,
    pub selection:MentionSelectionOutput,
    pub plan:SlotPlan,
    pub counts:MentionBankCounts,
}
impl PredictedEntityBank {
    /// Fixed supplied endpoints for the new pair rows. No old query row supplies relation state.
    pub fn observed(&self,context:&SourcePointerContext)->Result<Vec<[Option<PointerEndpoint>;4]>,String> {
        let mut values=vec![[None;4];self.plan.batch()*self.plan.slots_per_row()];
        for (row,slots) in self.plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
            let endpoints=|entity:usize|->Result<[PointerEndpoint;2],String> {
                let metadata=self.entities.iter().find(|entry|entry.row==row&&entry.document==slot.document&&entry.entity==entity)
                    .ok_or_else(||"predicted pair entity is missing from its immutable bank".to_string())?;
                context.span_endpoints(row,slot.document,metadata.selected_alias.0,metadata.selected_alias.1).into_iter().next()
                    .ok_or_else(||"predicted entity's selected alias has no legal exact source representation".to_string())
            };
            let subject=endpoints(slot.subject)?;let object=endpoints(slot.object)?;
            values[row*self.plan.slots_per_row()+query]=[Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])];
        }}
        Ok(values)
    }
}

/// Supplied identities keep every usable alias and input order. Only exact alias choice is learned:
/// the same utility, tie break, single-alias pooling and endpoints as a predicted bank.
pub(crate) struct ProvidedEntityBank {
    pub documents:Vec<Vec<DocumentEntities>>,
    pub entities:Vec<crate::learned_output::ProvidedEntity>,
    pub selection:MentionSelectionOutput,
}

pub(crate) fn provided_bank(model:&RelationExtractor,layout:&BatchLayout,context:&SourcePointerContext,
    documents:&[SourcePointerDocument<'_>],mut entities:Vec<crate::learned_output::ProvidedEntity>)
    ->Result<ProvidedEntityBank,MentionBankError> {
    let mut mentions=Vec::new();let mut components=Vec::with_capacity(entities.len());
    for entity in &entities {
        let mut indices=Vec::new();
        for &(raw_start,raw_end) in &entity.mentions {
            let Some([start,end])=context.span_endpoints(entity.row,entity.document,raw_start,raw_end).into_iter().next()
                else {continue;};
            indices.push(mentions.len());
            mentions.push(UnionMention {row:entity.row,document:entity.document,raw_start,raw_end,
                token_start:start.token,token_end:end.token+1,head_score:None,retained:Vec::new(),kept:true});
        }
        if indices.is_empty() {return Err("provided entity has no representable source aliases".to_string().into());}
        let byte_spans=indices.iter().map(|&index|(mentions[index].raw_start,mentions[index].raw_end)).collect();
        components.push(LinkedEntity {row:entity.row,document:entity.document,mentions:indices,byte_spans});
    }
    let selection=model.mention_selection.forward(context.h_final.clone(),&mentions,components);
    let utilities=selection.alias_logits.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
    if utilities.iter().any(|value|!value.is_finite()) {return Err(MentionBankError::NonfiniteUtilities);}
    let mut bank_documents=layout.host.documents_per_row().iter()
        .map(|documents|vec![DocumentEntities::default();documents.len()]).collect::<Vec<_>>();
    for (entity,group) in entities.iter_mut().zip(&selection.components) {
        let selected=select_alias(&group.mentions,&mentions,&utilities);
        let chosen=&mentions[selected];entity.selected_alias=(chosen.raw_start,chosen.raw_end);
        entity.mentions.clone_from(&group.byte_spans);
        let first=documents.iter().find(|source|source.row==entity.row&&source.document==entity.document)
            .ok_or_else(||"provided entity source document is missing".to_string())?.first_token;
        let inventory=&mut bank_documents[entity.row][entity.document].entities;
        assert_eq!(inventory.len(),entity.entity,"provided identities preserve input order");
        inventory.push(Entity::provided(vec![TokenSpan::new(chosen.token_start-first,chosen.token_end-first)]));
    }
    Ok(ProvidedEntityBank {documents:bank_documents,entities,selection})
}

fn select_alias(indices:&[usize],mentions:&[UnionMention],utilities:&[f32])->usize {
    *indices.iter().max_by(|&&left,&&right|utilities[left].total_cmp(&utilities[right])
        .then_with(||(mentions[right].raw_start,mentions[right].raw_end).cmp(&(mentions[left].raw_start,mentions[left].raw_end))))
        .expect("entity component has a mention")
}

pub(crate) fn bank_observations(plan:&SlotPlan,context:&SourcePointerContext,supplied:&[crate::learned_output::ProvidedEntity])
    ->Result<Vec<[Option<PointerEndpoint>;4]>,String> {
    let mut observed=vec![[None;4];plan.batch()*plan.slots_per_row()];
    for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
        let endpoints=|entity|supplied.iter().find(|entry|entry.row==row&&entry.document==slot.document&&entry.entity==entity)
            .and_then(|entry|context.span_endpoints(row,slot.document,entry.selected_alias.0,entry.selected_alias.1).into_iter().next())
            .ok_or_else(||"fixed bank entity has no legal exact source mention".to_string());
        let [ss,se]=endpoints(slot.subject)?;let [os,oe]=endpoints(slot.object)?;
        observed[row*plan.slots_per_row()+query]=[Some(ss),Some(se),Some(os),Some(oe)];
    }}
    Ok(observed)
}

/// Deduplicate exact document-local byte intervals; only complete coherent commitments enter.
pub fn mention_union(context:&SourcePointerContext,documents:&[SourcePointerDocument<'_>],head:&[ScoredMention],
    commit:&CommitState,horizon:usize,current_round:usize)->Result<Vec<UnionMention>,String> {
    if horizon==0||current_round>horizon {return Err("mention-bank round must lie within a positive compute horizon".into());}
    let [batch,queries,_]=commit.known.dims();
    let known=commit.known.clone().int().to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
    let values=commit.values.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
    let bytes=commit.bytes.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
    let rounds=commit.rounds.to_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
    let stats=commit.statistics.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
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

/// Resource top-K uses one trained utility per component; provenance never creates a separate priority.
fn cap_entity_groups(groups:&[LinkedEntity],mentions:&[UnionMention],utilities:&[f32],limit:Option<usize>)
    ->(Vec<usize>,usize,usize,usize) {
    assert_eq!(groups.len(),utilities.len());
    let limit=limit.unwrap_or(32).min(32);
    let earliest=|group:&LinkedEntity|group.mentions.iter().map(|&index|(mentions[index].raw_start,mentions[index].raw_end)).min().unwrap();
    let mut order=(0..groups.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&left,&right| {
        let a=&groups[left];let b=&groups[right];
        (a.row,a.document).cmp(&(b.row,b.document))
            .then_with(||utilities[right].total_cmp(&utilities[left])).then_with(||earliest(a).cmp(&earliest(b)))
    });
    let mut counts=BTreeMap::<(usize,usize),usize>::new();
    let mut capped_documents=0;let mut dropped_entities=0;let mut dropped_mentions=0;
    order.retain(|&index| {
        let group=&groups[index];let count=counts.entry((group.row,group.document)).or_default();*count+=1;
        if *count<=limit {return true;}
        capped_documents+=usize::from(*count==limit+1);
        dropped_entities+=1;dropped_mentions+=group.mentions.len();false
    });
    (order,capped_documents,dropped_entities,dropped_mentions)
}

/// Form a distinct ordered-pair plan from the current learned span trajectory, without gold inputs.
pub fn predicted_bank(model:&RelationExtractor,layout:&BatchLayout,context:&SourcePointerContext,
    documents:&[SourcePointerDocument<'_>],head:&[ScoredMention],commit:&CommitState,horizon:usize,
    formation_rounds:&BTreeMap<(usize,usize),usize>,max_predicted_entities:Option<usize>)->Result<PredictedEntityBank,MentionBankError> {
    let mentions=bank_mentions(context,documents,head,commit,horizon,formation_rounds)?;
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
    let selection=model.mention_selection.forward(context.h_final.clone(),&mentions,groups.entities);
    selected_bank(layout,documents,mentions,link_batch,link_logits,selection,max_predicted_entities)
}

/// Finished documents retain their own formation call even while another packed document keeps refining.
fn bank_mentions(context:&SourcePointerContext,documents:&[SourcePointerDocument<'_>],head:&[ScoredMention],
    commit:&CommitState,horizon:usize,formation_rounds:&BTreeMap<(usize,usize),usize>)->Result<Vec<UnionMention>,String> {
    for document in documents {
        let round=formation_rounds.get(&(document.row,document.document)).copied()
            .ok_or_else(||"mention-bank document is missing its formation call".to_string())?;
        if round==0||round>horizon {return Err("mention-bank formation call lies outside its declared compute horizon".into());}
    }
    let mut mentions=mention_union(context,documents,head,commit,horizon,0)?;
    for mention in &mut mentions {
        let round=formation_rounds[&(mention.row,mention.document)];
        for record in &mut mention.retained {
            if record.writing_round>round {return Err("retained mention was written after its document formed the bank".into());}
            record.age=(round-record.writing_round) as f32/horizon as f32;
        }
    }
    Ok(mentions)
}

fn selected_bank(layout:&BatchLayout,documents:&[SourcePointerDocument<'_>],mut mentions:Vec<UnionMention>,
    link_batch:LinkBatch,link_logits:Tensor<1>,selection:MentionSelectionOutput,max_predicted_entities:Option<usize>)
    ->Result<PredictedEntityBank,MentionBankError> {
    let linked_entities=selection.components.len();
    let mut linked_entities_before_cap=layout.host.documents_per_row().iter().map(|documents|vec![0;documents.len()]).collect::<Vec<_>>();
    for group in &selection.components {linked_entities_before_cap[group.row][group.document]+=1;}
    let component_utilities=selection.component_logits.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
    let alias_utilities=selection.alias_logits.to_data().try_to_vec::<f32>().map_err(|error|error.to_string())?;
    if component_utilities.iter().chain(&alias_utilities).any(|value|!value.is_finite()) {return Err(MentionBankError::NonfiniteUtilities);}
    let (groups,capped_documents,dropped_entities,dropped_mentions)=cap_entity_groups(&selection.components,&mentions,&component_utilities,max_predicted_entities);
    for mention in &mut mentions {mention.kept=false;}
    let mut bank_documents=layout.host.documents_per_row().iter().map(|documents|vec![DocumentEntities::default();documents.len()]).collect::<Vec<_>>();
    let mut entities=Vec::with_capacity(groups.len());
    for component in groups {
        let group=&selection.components[component];
        for &index in &group.mentions {mentions[index].kept=true;}
        let first=documents.iter().find(|document|document.row==group.row&&document.document==group.document)
            .ok_or_else(||"linked entity document is missing".to_string())?.first_token;
        let entity=bank_documents[group.row][group.document].entities.len();
        let selected=select_alias(&group.mentions,&mentions,&alias_utilities);
        let chosen=&mentions[selected];let selected_alias=(chosen.raw_start,chosen.raw_end);
        // Pair representations and supplied endpoints both use the selected alias, not a different inventory member.
        bank_documents[group.row][group.document].entities.push(Entity::provided(vec![TokenSpan::new(chosen.token_start-first,chosen.token_end-first)]));
        entities.push(PredictedEntity {row:group.row,document:group.document,entity,id:format!("predicted_entity_{entity}"),
            mentions:group.byte_spans.clone(),selected_alias,component,component_utility:component_utilities[component],alias_utility:alias_utilities[selected]});
    }
    let counts=MentionBankCounts {head_only:mentions.iter().filter(|mention|mention.head_score.is_some()&&mention.retained.is_empty()).count(),
        retained_only:mentions.iter().filter(|mention|mention.head_score.is_none()).count(),
        overlap:mentions.iter().filter(|mention|mention.head_score.is_some()&&!mention.retained.is_empty()).count(),
        union:mentions.len(),linked_entities,capped_documents,dropped_entities,dropped_mentions};
    let plan=SlotPlan::new(&layout.host,&bank_documents,&Candidates::AllOrderedPairs).map_err(|error|error.to_string())?;
    Ok(PredictedEntityBank {documents:bank_documents,entities,linked_entities_before_cap,mentions,link_batch,link_logits,selection,plan,counts})
}

/// Train all union candidates before the bank's discrete selection, with explicit source-coverage masks.
pub fn selection_loss(bank:&PredictedEntityBank,identities:&[Option<usize>],mention_targets:&[Option<bool>])->MentionSelectionLoss {
    crate::mention_selection::selection_loss(&bank.selection,identities,mention_targets)
}

#[cfg(test)]
#[path="mentions_first_tests.rs"]
mod tests;
