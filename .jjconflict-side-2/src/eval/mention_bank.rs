//! Mention-origin coverage over one exact raw-gold inventory, separate from relation scoring.
use std::collections::{BTreeMap,BTreeSet};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use crate::extract::Extraction;
use crate::mentions_first::{MentionBankCounts,UnionMention};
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
    pub documents:u64,pub gold_mentions:u64,pub linked_entities:u64,pub kept_linked_entities:u64,
    pub positive_gold_pairs:u64,pub merge_lost_gold_pairs:u64,
    pub capped_documents:u64,pub dropped_entities:u64,pub dropped_mentions:u64,pub gold_mentions_lost_to_cap:u64,
    /// Origin streams describe the complete union before entity selection.
    pub head_only:StreamCoverage,pub retained_only:StreamCoverage,pub overlap:StreamCoverage,pub union:StreamCoverage,
    pub kept_head_only:StreamCoverage,pub kept_retained_only:StreamCoverage,pub kept_overlap:StreamCoverage,pub kept_union:StreamCoverage,
    pub linked_bank:StreamCoverage,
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
        Some(Self::from_data(&gold,&extraction.mention_union,counts,&linked,&groups,&pairs))
    }
    fn from_data(gold:&BTreeSet<(usize,usize)>,mentions:&[UnionMention],counts:&MentionBankCounts,
        linked:&BTreeSet<(usize,usize)>,groups:&[Vec<usize>],pairs:&BTreeSet<(usize,usize)>)->Self{
        let mut streams:[BTreeSet<_>;4]=std::array::from_fn(|_|BTreeSet::new());
        let mut kept_streams:[BTreeSet<_>;4]=std::array::from_fn(|_|BTreeSet::new());
        for mention in mentions.iter().filter(|mention|mention.row==0&&mention.document==0){
            let span=(mention.raw_start,mention.raw_end);
            let origin=match (mention.head_score.is_some(),!mention.retained.is_empty()){
                (true,false)=>Some(0),(false,true)=>Some(1),(true,true)=>Some(2),(false,false)=>None,
            };
            let insert=|streams:&mut [BTreeSet<_>;4]|{
                streams[3].insert(span);if let Some(origin)=origin {streams[origin].insert(span);}
            };
            insert(&mut streams);if mention.kept {insert(&mut kept_streams);}
        }
        let coverage=|spans:&BTreeSet<_>|StreamCoverage{mentions:spans.len() as u64,gold_matched:spans.intersection(gold).count() as u64};
        let mut gold_groups=BTreeMap::<usize,BTreeSet<usize>>::new();
        for (group,matches) in groups.iter().enumerate(){for &entity in matches{gold_groups.entry(entity).or_default().insert(group);}}
        let merged=pairs.iter().filter(|&&(subject,object)|subject!=object&&gold_groups.get(&subject).zip(gold_groups.get(&object))
            .is_some_and(|(subjects,objects)|subjects.len()==1&&objects.len()==1&&subjects==objects)).count() as u64;
        let [head_only,retained_only,overlap,union]=streams.each_ref().map(coverage);
        let [kept_head_only,kept_retained_only,kept_overlap,kept_union]=kept_streams.each_ref().map(coverage);
        let gold_mentions_lost_to_cap=union.gold_matched-kept_union.gold_matched;
        Self{documents:1,gold_mentions:gold.len() as u64,linked_entities:counts.linked_entities as u64,
            kept_linked_entities:(counts.linked_entities-counts.dropped_entities) as u64,
            capped_documents:counts.capped_documents as u64,dropped_entities:counts.dropped_entities as u64,
            dropped_mentions:counts.dropped_mentions as u64,gold_mentions_lost_to_cap,
            positive_gold_pairs:pairs.len() as u64,merge_lost_gold_pairs:merged,
            head_only,retained_only,overlap,union,kept_head_only,kept_retained_only,kept_overlap,kept_union,
            linked_bank:coverage(linked)}
    }
    pub(super) fn add(&mut self,other:&Self){
        self.documents+=other.documents;self.gold_mentions+=other.gold_mentions;self.linked_entities+=other.linked_entities;
        self.kept_linked_entities+=other.kept_linked_entities;self.capped_documents+=other.capped_documents;
        self.dropped_entities+=other.dropped_entities;self.dropped_mentions+=other.dropped_mentions;
        self.gold_mentions_lost_to_cap+=other.gold_mentions_lost_to_cap;
        self.positive_gold_pairs+=other.positive_gold_pairs;self.merge_lost_gold_pairs+=other.merge_lost_gold_pairs;
        self.head_only.add(&other.head_only);self.retained_only.add(&other.retained_only);self.overlap.add(&other.overlap);
        self.union.add(&other.union);self.linked_bank.add(&other.linked_bank);
        self.kept_head_only.add(&other.kept_head_only);self.kept_retained_only.add(&other.kept_retained_only);
        self.kept_overlap.add(&other.kept_overlap);self.kept_union.add(&other.kept_union);
    }
    pub(super) fn report(&self)->Value{
        json!({"counts":self,"head_only":self.head_only.report(self.gold_mentions),"retained_only":self.retained_only.report(self.gold_mentions),
            "overlap":self.overlap.report(self.gold_mentions),"union":self.union.report(self.gold_mentions),"linked_bank":self.linked_bank.report(self.gold_mentions),
            "kept_head_only":self.kept_head_only.report(self.gold_mentions),"kept_retained_only":self.kept_retained_only.report(self.gold_mentions),
            "kept_overlap":self.kept_overlap.report(self.gold_mentions),"kept_union":self.kept_union.report(self.gold_mentions),
            "semantics":"all streams use the same unique raw-gold mention denominator; head_only/retained_only/overlap/union and linked_entities are before the cap; kept_* streams and kept_linked_entities are after the cap; gold_mentions_lost_to_cap counts gold spans in the union but absent from kept_union, excluding proposer omissions; origin-only streams are disjoint; linked-bank offsets come from actual output entities and their aliases; merge-lost pairs are distinct positive gold endpoints covered only by the same single predicted group, with no distinct-group alias alternative; missing endpoints are not merge losses"})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::mentions_first::RetainedMentionRecord;
    #[test]
    fn origin_coverage_deduplicates_exact_spans_and_merge_losses_require_no_distinct_group_alternative_cpu(){
        let retained=||RetainedMentionRecord{query:0,role:0,writing_round:3,endpoint_rounds:[2,3],age:0.0,
            token_start:0,token_end:1,start_byte:0,end_byte:1,writing_statistics:[0.0;14]};
        let mention=|start,end,head,retained:Vec<RetainedMentionRecord>|UnionMention{row:0,document:0,raw_start:start,raw_end:end,
            token_start:0,token_end:1,head_score:head,retained,kept:true};
        let mentions=vec![mention(0,1,Some(1.0),Vec::new()),mention(2,3,None,vec![retained()]),
            mention(4,5,Some(2.0),vec![retained()]),mention(4,5,Some(2.0),vec![retained()]),mention(6,7,Some(0.1),Vec::new())];
        let gold=BTreeSet::from([(0,1),(2,3),(4,5),(8,9)]);let pairs=BTreeSet::from([(0,1),(1,2),(2,3)]);
        let linked=BTreeSet::from([(0,1),(2,3),(8,9)]);
        let counts=MentionBankCoverage::from_data(&gold,&mentions,&MentionBankCounts {linked_entities:2,..Default::default()},
            &linked,&[vec![0,1],vec![2]],&pairs);
        assert_eq!((counts.gold_mentions,counts.head_only.mentions,counts.retained_only.mentions,counts.overlap.mentions),(4,2,1,1));
        assert_eq!((counts.union.mentions,counts.union.gold_matched,counts.linked_bank.gold_matched),(4,3,3));
        assert_eq!(counts.linked_bank.mentions,3,"link output is measured independently of union offsets");
        assert_eq!(counts.merge_lost_gold_pairs,1,"uncovered endpoint3 is not a merge loss");
        assert_eq!(counts.report()["union"]["exact_mention_recall"],0.75);
        let split=MentionBankCoverage::from_data(&gold,&mentions,&MentionBankCounts {linked_entities:3,..Default::default()},
            &BTreeSet::from([(0,1),(4,5)]),&[vec![0,1],vec![1],vec![2]],&pairs);
        assert_eq!(split.linked_bank.gold_matched,2,"dropped and changed linked mentions must change coverage");
        assert_eq!(split.merge_lost_gold_pairs,0,"a surviving distinct-group alias pair still has a candidate");
        assert_eq!(counts.kept_union.gold_matched,counts.union.gold_matched);
        assert_eq!(counts.gold_mentions_lost_to_cap,0);
    }
}
