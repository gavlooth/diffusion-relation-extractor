//! Mention-origin coverage over one exact raw-gold inventory, separate from relation scoring.
use std::collections::{BTreeMap,BTreeSet};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::extract::Extraction;
use crate::mentions_first::UnionMention;
use crate::train::production_data::ProductionExample;

#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct StreamCoverage {pub mentions:u64,pub gold_matched:u64}
impl StreamCoverage {
    fn add(&mut self,other:&Self){self.mentions+=other.mentions;self.gold_matched+=other.gold_matched;}
    fn report(&self,gold:u64)->Value{json!({"mentions":self.mentions,"gold_matched":self.gold_matched,
        "gold_mentions":gold,"exact_mention_recall":if gold==0{0.0}else{self.gold_matched as f64/gold as f64}})}
}
#[derive(Clone,Debug,Default,Serialize,Deserialize)]
pub struct MentionBankCoverage {
    pub documents:u64,pub gold_mentions:u64,pub linked_entities:u64,pub positive_gold_pairs:u64,pub merge_lost_gold_pairs:u64,
    pub head_only:StreamCoverage,pub retained_only:StreamCoverage,pub overlap:StreamCoverage,
    pub union:StreamCoverage,pub linked_bank:StreamCoverage,
}
impl MentionBankCoverage {
    pub(super) fn from_extraction(example:&ProductionExample,extraction:&Extraction,no_relation:usize)->Option<Self>{
        let counts=extraction.mention_bank.as_ref()?;
        let gold=example.record.entities.iter().flat_map(|entity|entity.mentions.iter().map(|mention|(mention.start,mention.end))).collect();
        let pairs=example.gold.iter().filter(|gold|gold.label!=no_relation).map(|gold|(gold.subject,gold.object)).collect();
        let groups=extraction.output.entities.iter().map(|entity|super::modes::exact_entity_matches(&example.record,
            std::iter::once((entity.span.start(),entity.span.end())).chain(entity.mentions.iter().flatten().map(|span|(span.start(),span.end()))))).collect::<Vec<_>>();
        let linked=extraction.output.entities.iter().flat_map(|entity|std::iter::once((entity.span.start(),entity.span.end()))
            .chain(entity.mentions.iter().flatten().map(|span|(span.start(),span.end())))).collect();
        Some(Self::from_data(&gold,&extraction.mention_union,counts.linked_entities,&linked,&groups,&pairs))
    }
    fn from_data(gold:&BTreeSet<(usize,usize)>,mentions:&[UnionMention],linked_entities:usize,
        linked:&BTreeSet<(usize,usize)>,groups:&[Vec<usize>],pairs:&BTreeSet<(usize,usize)>)->Self{
        let mut head_only=BTreeSet::new();let mut retained_only=BTreeSet::new();let mut overlap=BTreeSet::new();let mut union=BTreeSet::new();
        for mention in mentions.iter().filter(|mention|mention.row==0&&mention.document==0){
            let span=(mention.raw_start,mention.raw_end);union.insert(span);
            match (mention.head_score.is_some(),!mention.retained.is_empty()){
                (true,false)=>{head_only.insert(span);},(false,true)=>{retained_only.insert(span);},
                (true,true)=>{overlap.insert(span);},(false,false)=>{},
            }
        }
        let coverage=|spans:&BTreeSet<_>|StreamCoverage{mentions:spans.len() as u64,gold_matched:spans.intersection(gold).count() as u64};
        let mut gold_groups=BTreeMap::<usize,BTreeSet<usize>>::new();
        for (group,matches) in groups.iter().enumerate(){for &entity in matches{gold_groups.entry(entity).or_default().insert(group);}}
        let merged=pairs.iter().filter(|&&(subject,object)|subject!=object&&gold_groups.get(&subject).zip(gold_groups.get(&object))
            .is_some_and(|(subjects,objects)|subjects.len()==1&&objects.len()==1&&subjects==objects)).count() as u64;
        Self{documents:1,gold_mentions:gold.len() as u64,linked_entities:linked_entities as u64,positive_gold_pairs:pairs.len() as u64,
            merge_lost_gold_pairs:merged,head_only:coverage(&head_only),retained_only:coverage(&retained_only),overlap:coverage(&overlap),
            union:coverage(&union),linked_bank:coverage(linked)}
    }
    pub(super) fn add(&mut self,other:&Self){
        self.documents+=other.documents;self.gold_mentions+=other.gold_mentions;self.linked_entities+=other.linked_entities;
        self.positive_gold_pairs+=other.positive_gold_pairs;self.merge_lost_gold_pairs+=other.merge_lost_gold_pairs;
        self.head_only.add(&other.head_only);self.retained_only.add(&other.retained_only);self.overlap.add(&other.overlap);
        self.union.add(&other.union);self.linked_bank.add(&other.linked_bank);
    }
    pub(super) fn report(&self)->Value{
        json!({"counts":self,"head_only":self.head_only.report(self.gold_mentions),"retained_only":self.retained_only.report(self.gold_mentions),
            "overlap":self.overlap.report(self.gold_mentions),"union":self.union.report(self.gold_mentions),"linked_bank":self.linked_bank.report(self.gold_mentions),
            "semantics":"all five streams use the same unique raw-gold mention denominator; origin-only streams are disjoint; linked-bank offsets come from actual output entities and their aliases; merge-lost pairs are distinct positive gold endpoints covered only by the same single predicted group, with no distinct-group alias alternative; missing endpoints are not merge losses"})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::mentions_first::RetainedMentionRecord;
    #[test]
    fn origin_coverage_deduplicates_exact_spans_and_merge_losses_require_no_distinct_group_alternative_cpu(){
        let retained=||RetainedMentionRecord{query:0,role:0,writing_round:3,age:0.0,token_start:0,token_end:1,start_byte:0,end_byte:1,writing_statistics:[0.0;24]};
        let mention=|start,end,head,retained:Vec<RetainedMentionRecord>|UnionMention{row:0,document:0,raw_start:start,raw_end:end,
            token_start:0,token_end:1,head_score:head,retained};
        let mentions=vec![mention(0,1,Some(1.0),Vec::new()),mention(2,3,None,vec![retained()]),
            mention(4,5,Some(2.0),vec![retained()]),mention(4,5,Some(2.0),vec![retained()]),mention(6,7,Some(0.1),Vec::new())];
        let gold=BTreeSet::from([(0,1),(2,3),(4,5),(8,9)]);let pairs=BTreeSet::from([(0,1),(1,2),(2,3)]);
        let linked=BTreeSet::from([(0,1),(2,3),(8,9)]);
        let counts=MentionBankCoverage::from_data(&gold,&mentions,2,&linked,&[vec![0,1],vec![2]],&pairs);
        assert_eq!((counts.gold_mentions,counts.head_only.mentions,counts.retained_only.mentions,counts.overlap.mentions),(4,2,1,1));
        assert_eq!((counts.union.mentions,counts.union.gold_matched,counts.linked_bank.gold_matched),(4,3,3));
        assert_eq!(counts.linked_bank.mentions,3,"link output is measured independently of union offsets");
        assert_eq!(counts.merge_lost_gold_pairs,1,"uncovered endpoint3 is not a merge loss");
        assert_eq!(counts.report()["union"]["exact_mention_recall"],0.75);
        let split=MentionBankCoverage::from_data(&gold,&mentions,3,&BTreeSet::from([(0,1),(4,5)]),&[vec![0,1],vec![1],vec![2]],&pairs);
        assert_eq!(split.linked_bank.gold_matched,2,"dropped and changed linked mentions must change coverage");
        assert_eq!(split.merge_lost_gold_pairs,0,"a surviving distinct-group alias pair still has a candidate");
    }
}
