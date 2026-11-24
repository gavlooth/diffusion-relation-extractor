//! Explicitly non-primary boundary diagnostics. None changes extraction or strict scoring.
use std::collections::{BTreeMap,BTreeSet,HashMap,HashSet};
use serde_json::{Value,json};
use crate::{RelationExtractorConfig,extract::Extraction,train::production_data::ProductionExample};
use super::modes::Counts;

type Span=(usize,usize);
#[derive(Clone,Copy)]
enum Rule { Iou,Contained,Trimmed }
fn overlap(a:Span,b:Span)->usize {a.1.min(b.1).saturating_sub(a.0.max(b.0))}
fn iou(a:Span,b:Span)->f64 {
    let intersection=overlap(a,b);let union=(a.1-a.0)+(b.1-b.0)-intersection;
    if union==0 {0.0}else{intersection as f64/union as f64}
}
fn normalized_edge_text(text:&str)->&str {
    // Explicit closed diagnostic convention: English articles; Unicode non-alphanumeric edges.
    let mut text=text.trim_matches(|c:char|!c.is_alphanumeric());
    loop {
        let old=text;
        if let Some((first,rest))=text.split_once(char::is_whitespace) {
            if ["a","an","the"].iter().any(|a|first.eq_ignore_ascii_case(a)) {
                text=rest.trim_matches(|c:char|!c.is_alphanumeric());
            }
        }
        if let Some((rest,last))=text.rsplit_once(char::is_whitespace) {
            if ["a","an","the"].iter().any(|a|last.eq_ignore_ascii_case(a)) {
                text=rest.trim_matches(|c:char|!c.is_alphanumeric());
            }
        }
        if text==old {return text;}
    }
}
fn matches(text:&str,a:Span,b:Span,rule:Rule)->bool {
    match rule {
        Rule::Iou=>iou(a,b)>=0.5,
        Rule::Contained=>(a.0<=b.0&&a.1>=b.1)||(b.0<=a.0&&b.1>=a.1),
        Rule::Trimmed=>{
            // Normalization is boundary relaxation, not same-string identity across the document.
            let x=normalized_edge_text(&text[a.0..a.1]);let y=normalized_edge_text(&text[b.0..b.1]);
            overlap(a,b)>0&&!x.is_empty()&&x==y
        },
    }
}
fn entity_spans(e:&dre_text::output::EntityOutput)->impl Iterator<Item=Span>+'_ {
    std::iter::once((e.span.start(),e.span.end())).chain(e.mentions.iter().flatten().map(|m|(m.start(),m.end())))
}
fn relaxed(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig,rule:Rule)->Counts {
    let text=&example.record.text;
    let gold_spans:BTreeSet<_>=example.record.entities.iter().flat_map(|e|e.mentions.iter().map(|m|(m.start,m.end))).collect();
    let spans:BTreeSet<_>=extraction.output.entities.iter().flat_map(entity_spans).collect();
    let bank:HashMap<_,Vec<usize>>=extraction.output.entities.iter().map(|e| {
        let mapped=example.record.entities.iter().enumerate().filter(|(_,g)|g.mentions.iter().any(|m|
            entity_spans(e).any(|p|matches(text,(m.start,m.end),p,rule)))).map(|(i,_)|i).collect();
        (e.id.as_str(),mapped)
    }).collect();
    let nr=config.no_relation_label();
    let gold=super::modes::reference_facts(example,config);
    let pairs:HashSet<_>=gold.iter().map(|&[s,o,_]|(s,o)).collect();
    let present:HashSet<_>=bank.values().flatten().copied().collect();
    let rated:HashSet<_>=example.candidate_pairs.iter().copied().collect();
    let labels=crate::schema_domain::schema_label_indices(config,&example.output_schema).expect("validated native output schema");
    let mut predicted=BTreeSet::new();
    let mut linked_mapped=BTreeMap::new();
    for slot in &extraction.slots {
        if !slot.emitted{continue;}
        let label=labels[slot.predicate_id.as_str()];if label==nr{continue;}
        let endpoints=[(slot.subject_span.start(),slot.subject_span.end()),(slot.object_span.start(),slot.object_span.end())];
        let mapped=endpoints.map(|span|example.record.entities.iter().enumerate().filter(|(_,entity)|
            entity.mentions.iter().any(|mention|matches(text,(mention.start,mention.end),span,rule)))
            .map(|(index,_)|index).collect::<Vec<_>>());
        if example.trusted_facts.is_some(){*linked_mapped.entry([&slot.subject_entity_id,&slot.predicate_id,&slot.object_entity_id]).or_insert(false)|=
            !mapped[0].is_empty()&&!mapped[1].is_empty();}
        for &subject in &mapped[0]{for &object in &mapped[1]{
            if example.trusted_facts.is_some()||(rated.contains(&(subject,object))&&example.record.relation_judgement(subject,object,&slot.predicate_id).is_some()){
                predicted.insert([subject,object,label]);
            }
        }}
    }
    let tp=predicted.intersection(&gold).count() as u64;
    Counts {tp,fp:predicted.len() as u64-tp+linked_mapped.values().filter(|mapped|!**mapped).count() as u64,fn_:gold.len() as u64-tp,
        span_matched:gold_spans.iter().filter(|&&g|spans.iter().any(|&p|matches(text,g,p,rule))).count() as u64,
        span_gold:gold_spans.len() as u64,decoded_spans:spans.len() as u64,pair_gold:pairs.len() as u64,
        pair_covered:pairs.iter().filter(|&&(s,o)|present.contains(&s)&&present.contains(&o)).count() as u64,
        ..Default::default()}
}

/// Categories partition strict missed unique mentions; overlapping causes also remain explicit flags.
pub fn diagnostics(example:&ProductionExample,extraction:&Extraction,config:&RelationExtractorConfig)->(BTreeMap<String,Counts>,Vec<Value>) {
    let variants=[("iou_ge_0_5",Rule::Iou),("containment",Rule::Contained),("trim_punctuation_quotes_english_articles",Rule::Trimmed)]
        .into_iter().map(|(name,rule)|(name.into(),relaxed(example,extraction,config,rule))).collect();
    let text=&example.record.text;
    let spans:BTreeSet<_>=extraction.output.entities.iter().flat_map(entity_spans).collect();
    let gold:BTreeSet<_>=example.record.entities.iter().flat_map(|e|e.mentions.iter().map(|m|(m.start,m.end))).collect();
    let pieces:Vec<_>=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
    let mut missed=Vec::new();
    for &g in gold.difference(&spans) {
        let inside=pieces.iter().any(|&(s,e)|(s<g.0&&g.0<e)||(s<g.1&&g.1<e));
        let has_overlap=spans.iter().any(|&p|overlap(g,p)>0);
        let same_elsewhere=spans.iter().find(|&&p|overlap(g,p)==0&&!gold.contains(&p)&&text[p.0..p.1]==text[g.0..g.1]);
        let category=if inside {"gold_endpoint_inside_token_piece"}
            else if same_elsewhere.is_some() {"same_entity_text_at_unannotated_occurrence"}
            else if has_overlap {"boundary_near_miss"} else {"no_overlapping_decoded_span"};
        let mut nearest:Vec<_>=spans.iter().copied().collect();
        nearest.sort_by(|&a,&b|iou(g,b).total_cmp(&iou(g,a)).then_with(||{
            let distance=|p:Span|g.0.saturating_sub(p.1)+p.0.saturating_sub(g.1);
            distance(a).cmp(&distance(b))
        }).then(a.cmp(&b)));
        let view=|p:Span|json!({"start":p.0,"end":p.1,"text":&text[p.0..p.1],"iou":iou(g,p),
            "contains_or_contained":matches(text,g,p,Rule::Contained),"edge_trim_equal":matches(text,g,p,Rule::Trimmed)});
        missed.push(json!({"id":example.record.id,"source":example.record.source,"language":example.record.language,
            "gold":{"start":g.0,"end":g.1,"text":&text[g.0..g.1]},"category":category,
            "has_overlapping_decoded_span":has_overlap,"inside_token_piece":inside,
            "same_text_unannotated_decoded_span":same_elsewhere.map(|&p|view(p)),
            "nearest_decoded_spans":nearest.into_iter().take(3).map(view).collect::<Vec<_>>()}));
    }
    (variants,missed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relaxed_rules_are_distinct_and_do_not_merge_repeated_text() {
        let text="the Acme, Acme";
        assert!(matches(text,(4,8),(0,9),Rule::Trimmed));
        assert!(!matches(text,(4,8),(0,9),Rule::Iou));
        assert!(matches(text,(4,8),(0,9),Rule::Contained));
        assert!(!matches(text,(4,8),(10,14),Rule::Trimmed));
        assert_eq!(normalized_edge_text("\"the Acme,\""),"Acme");
        assert_eq!(iou((0,4),(2,6)),1.0/3.0);
        assert!(!matches("甲乙丙",(0,3),(6,9),Rule::Contained));
    }
}
