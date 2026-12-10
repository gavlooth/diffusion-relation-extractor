//! Released relation datasets -> immutable UTF-8 JSONL with half-open byte spans.
//! Raw code-point spans are never repaired by searching for another occurrence.
pub mod decontamination;
pub mod tfrecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Span {
    pub start: usize, pub end: usize, pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation_surfaceform: Option<String>,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Entity { pub id: usize, pub mentions: Vec<Span>, pub entity_type: String, pub source_id: Option<String> }
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Relation {
    pub subject: usize, pub object: usize, pub label: String,
    pub evidence: Vec<Span>, pub evidence_granularity: Option<String>,
    pub metadata: Value,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Record {
    pub id: String, pub text: String, pub entities: Vec<Entity>, pub relations: Vec<Relation>,
    pub language: String, pub source: String, pub split: String, pub licence: String,
    pub annotation_quality: String, pub text_origin: String, pub source_id: Option<String>,
    pub source_title: Option<String>,
    pub converter_version: String,
}

pub type Result<T, E = String> = std::result::Result<T, E>;
fn field<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key).and_then(Value::as_str).ok_or_else(|| format!("missing string {key}"))
}
fn index(v: &Value) -> Result<usize> { v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| "invalid index".into()) }
fn array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v.get(key).and_then(Value::as_array).ok_or_else(|| format!("missing array {key}"))
}
fn check_span(text: &str, start: usize, end: usize, expected: &str) -> Result<()> {
    if start >= end || text.get(start..end) != Some(expected) { return Err(format!("span mismatch [{start},{end}) expected {expected:?}")); }
    Ok(())
}
fn span(text: &str, start: usize, end: usize, expected: &str) -> Result<Span> {
    check_span(text,start,end,expected)?;
    Ok(Span { start, end, text: expected.into(), annotation_surfaceform: None })
}
fn character_map(text: &str) -> Vec<usize> { text.char_indices().map(|(i, _)| i).chain(std::iter::once(text.len())).collect() }
fn character_span(text: &str, map: &[usize], start: usize, end: usize, expected: &str) -> Result<Span> {
    let a = *map.get(start).ok_or("character start outside text")?;
    let b = *map.get(end).ok_or("character end outside text")?;
    span(text, a, b, expected)
}
fn base(text: String, source: &str, language: &str, split: &str, id: String) -> Record {
    Record { id, text, entities: vec![], relations: vec![], language: language.into(), source: source.into(), split: split.into(),
        licence: match source { "webred" => "CC-BY-4.0", "redocred" => "MIT; Wikipedia underlying text rights", _ => "CC-BY-SA-4.0" }.into(),
        annotation_quality: match source { "sredfm" => "silver", "redfm" => "human_filtered", _ => "human" }.into(),
        text_origin: "released_raw_text".into(), source_id: None, source_title: None, converter_version: "relations-1".into() }
}
fn relation(subject: usize, object: usize, label: String) -> Relation {
    Relation { subject, object, label, evidence: vec![], evidence_granularity: None, metadata: Value::Null }
}
impl Record {
    pub fn sha256(&self) -> String {
        let bytes = serde_json::to_vec(self).expect("record serializes");
        dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))
    }

    /// Judge one directed positive assertion, not every label on an annotated pair.
    /// WebRED stores the already-namespaced rated predicate in `candidate_label`.
    pub(crate) fn relation_judgement(&self, subject: usize, object: usize, label: &str) -> Option<bool> {
        // Simplification X12 (task adaptation): negative judgments are dataset-specific—closed-world Re-DocRED labels, KLUE's annotated pair, and WebRED's explicit NO_RELATION vote; absence elsewhere remains unknown.
        let mut negative = self.source == "redocred";
        for relation in self.relations.iter().filter(|relation| relation.subject == subject && relation.object == object) {
            if label != "NO_RELATION" && relation.label == label { return Some(true); }
            negative |= match self.source.as_str() {
                "klue" => true,
                "webred" => relation.label == "NO_RELATION"
                    && relation.metadata.get("candidate_label").and_then(Value::as_str) == Some(label),
                _ => false,
            };
        }
        negative.then_some(false)
    }

    /// Check all offsets and entity references against the authoritative source.
    pub fn validate(&self) -> Result<()> {
        for (i, entity) in self.entities.iter().enumerate() {
            if entity.id != i || entity.mentions.is_empty() { return Err("invalid entity IDs/empty mentions".into()); }
            for mention in &entity.mentions { check_span(&self.text, mention.start, mention.end, &mention.text)?; }
        }
        for r in &self.relations {
            if r.subject >= self.entities.len() || r.object >= self.entities.len() { return Err("relation entity outside entity list".into()); }
            if r.label != "NO_RELATION" && !r.label.strip_prefix(self.source.as_str()).is_some_and(|rest|rest.starts_with(':')) { return Err("unnamespaced label".into()); }
            for evidence in &r.evidence { check_span(&self.text, evidence.start, evidence.end, &evidence.text)?; }
        }
        Ok(())
    }
}
fn fm_entity(v: &Value, text: &str, map: &[usize], id: usize) -> Result<Entity> {
    let bounds = array(v, "boundaries")?;
    if bounds.len() != 2 { return Err("invalid boundaries".into()); }
    Ok(Entity { id, mentions: vec![character_span(text, map, index(&bounds[0])?, index(&bounds[1])?, field(v, "surfaceform")?)?],
        entity_type: field(v, "type")?.into(), source_id: v.get("uri").and_then(Value::as_str).map(String::from) })
}

/// Convert a native JSON record. SREDFM follows the pinned publisher's >0.75
/// confidence and 400-predicate filter; REDFM retains all released relations.
pub fn convert(v: &Value, source: &str, language: &str, split: &str, names: &BTreeMap<String, String>) -> Result<Record> {
    let record = match source {
        "redfm" | "sredfm" => {
            let text = field(v, "text")?.to_owned(); let map = character_map(&text);
            let mut r = base(text, source, language, split, field(v, "docid")?.into());
            r.source_id = v.get("uri").and_then(Value::as_str).map(String::from);
            r.source_title = v.get("title").and_then(Value::as_str).map(String::from);
            for e in array(v, "entities")? { r.entities.push(fm_entity(e, &r.text, &map, r.entities.len())?); }
            for raw in array(v, "relations")? {
                let predicate = &raw["predicate"]; let code = field(predicate, "uri")?;
                // Simplification X08 (task adaptation): SREDFM supervision keeps only publisher-approved >0.75 annotations with a mapped predicate; REDFM keeps its full released relation inventory.
                if source == "sredfm" && (raw["confidence"].as_f64().ok_or("missing confidence")? <= 0.75 || !names.contains_key(code)) { continue; }
                let mut ids = [0; 2];
                for (i, key) in ["subject", "object"].iter().enumerate() {
                    let endpoint=&raw[*key];let bounds=array(endpoint,"boundaries")?;
                    if bounds.len()!=2 {return Err("invalid boundaries".into());}
                    let start=*map.get(index(&bounds[0])?).ok_or("character start outside text")?;
                    let end=*map.get(index(&bounds[1])?).ok_or("character end outside text")?;
                    let expected=field(endpoint,"surfaceform")?;let kind=field(endpoint,"type")?;
                    check_span(&r.text,start,end,expected)?;
                    let uri=endpoint.get("uri").and_then(Value::as_str);
                    ids[i]=r.entities.iter().position(|entity|entity.source_id.as_deref()==uri && entity.entity_type==kind &&
                        entity.mentions.len()==1 && entity.mentions[0].start==start && entity.mentions[0].end==end && entity.mentions[0].text==expected)
                        .ok_or("relation mention missing from entities")?;
                }
                let name = if source == "sredfm" { names.get(code).ok_or("unmapped predicate")?.as_str() } else { field(predicate, "surfaceform")? };
                let mut rel = relation(ids[0], ids[1], format!("{source}:{name}"));
                rel.metadata = json!({"predicate_id":code,"confidence":raw.get("confidence"),"answer_true":raw.get("answer_true"),"answer_false":raw.get("answer_false")});
                r.relations.push(rel);
            }
            r
        }
        "klue" => {
            let text = field(v, "sentence")?.to_owned(); let map = character_map(&text);
            let mut r = base(text, source, language, split, field(v, "guid")?.into());
            for key in ["subject_entity", "object_entity"] {
                let e = &v[key]; let end = index(&e["end_idx"])?.checked_add(1).ok_or("end overflow")?;
                r.entities.push(Entity { id:r.entities.len(), mentions:vec![character_span(&r.text,&map,index(&e["start_idx"])?,end,field(e,"word")?)?], entity_type:field(e,"type")?.into(),source_id:None });
            }
            let label=field(v,"label")?;
            r.relations.push(relation(0,1,if label=="no_relation" {"NO_RELATION".into()} else {format!("klue:{label}")}));r
        }
        "redocred" => convert_docred(v, language, split)?,
        "webred" => convert_webred(v, language, split)?,
        _ => return Err(format!("unsupported source {source}")),
    };
    if let Some(lan)=v.get("lan").and_then(Value::as_str) { if lan != language { return Err("source language mismatch".into()); } }
    // A document with no accepted silver relations is not a negative example.
    record.validate()?; Ok(record)
}
fn convert_docred(v: &Value, language: &str, split: &str) -> Result<Record> {
    let mut text=String::new(); let mut tokens=Vec::new(); let mut sentences=Vec::new();
    for sentence in array(v,"sents")? {
        if !text.is_empty() { text.push('\n'); } let start=text.len(); let mut bounds=Vec::new();
        for token in sentence.as_array().ok_or("invalid sentence")? {
            if !bounds.is_empty() { text.push(' '); } let start=text.len();
            text.push_str(token.as_str().ok_or("invalid token")?); bounds.push((start,text.len()));
        }
        sentences.push((start,text.len()));tokens.push(bounds);
    }
    let mut r=base(text,"redocred",language,split,field(v,"title")?.into());r.text_origin="released_tokens_joined_with_spaces_sentences_with_newlines".into();
    r.source_title=Some(r.id.clone());
    for cluster in array(v,"vertexSet")? {
        let mut mentions=Vec::new(); let mut kind=String::new();
        for mention in cluster.as_array().ok_or("invalid cluster")? {
            let sentence=index(&mention["sent_id"])?;let positions=array(mention,"pos")?;
            if positions.len()!=2 {return Err("invalid token span".into());}
            let begin=index(&positions[0])?;let end=index(&positions[1])?;
            if begin>=end { return Err("empty token span".into()); }
            let bounds=tokens.get(sentence).ok_or("sentence outside text")?;
            let a=bounds.get(begin).ok_or("token start outside sentence")?.0;
            let b=bounds.get(end-1).ok_or("token end outside sentence")?.1;
            let name=field(mention,"name")?;let reconstructed=&r.text[a..b];
            // Simplification X10 (task adaptation/data limitation): DocRED supplies token arrays, not original spacing; text is reconstructed with spaces/newlines and mention checks ignore whitespace, while reconstructed bytes are the grounded source.
            // Token arrays do not retain original punctuation spacing. Compare
            // characters without whitespace, never change authoritative text.
            if !name.chars().filter(|c|!c.is_whitespace()).eq(reconstructed.chars().filter(|c|!c.is_whitespace())) {
                return Err(format!("token mention content mismatch: {name:?} versus {reconstructed:?}"));
            }
            let mut grounded=span(&r.text,a,b,reconstructed)?;
            if name!=reconstructed {grounded.annotation_surfaceform=Some(name.into());}
            mentions.push(grounded);kind=field(mention,"type")?.into();
        }
        r.entities.push(Entity{id:r.entities.len(),mentions,entity_type:kind,source_id:None});
    }
    for label in array(v,"labels")? {
        let mut rel=relation(index(&label["h"])?,index(&label["t"])?,format!("redocred:{}",field(label,"r")?));
        for evidence in array(label,"evidence")? {
            let (a,b)=*sentences.get(index(evidence)?).ok_or("invalid evidence sentence")?;
            rel.evidence.push(span(&r.text,a,b,&r.text[a..b])?);
        }
        if !rel.evidence.is_empty() {rel.evidence_granularity=Some("sentence".into());}r.relations.push(rel);
    }Ok(r)
}
fn webred_text(marked:&str,mut visit:impl FnMut(usize,usize,usize,&str)->Result<()>,mut removed:impl FnMut(usize,usize))->Result<String> {
    let mut text=String::with_capacity(marked.len());let mut cursor=0;let mut stack=Vec::new();
    while cursor<marked.len() {
        let rest=&marked[cursor..];
        if rest.starts_with("SUBJ{") {stack.push((0,text.len()));removed(cursor,cursor+5);cursor+=5;continue;}
        if rest.starts_with("OBJ{") {stack.push((1,text.len()));removed(cursor,cursor+4);cursor+=4;continue;}
        let character=rest.chars().next().ok_or("invalid marker cursor")?;
        if character=='}' && !stack.is_empty() {
            let (role,start)=stack.pop().ok_or("invalid marker stack")?;
            visit(role,start,text.len(),&text[start..])?;
            removed(cursor,cursor+1);
        } else {text.push(character);}
        cursor+=character.len_utf8();
    }
    if !stack.is_empty() {return Err("unclosed WebRED marker".into());}
    Ok(text)
}
fn convert_webred(v:&Value,language:&str,split:&str)->Result<Record> {
    let marked=field(v,"sentence")?;let mut mentions:[Vec<Span>;2]=[vec![],vec![]];let mut removed=Vec::new();
    let text=webred_text(marked,|role,start,end,name| {
        if start==end {return Err("empty WebRED role mention".into());}
        mentions[role].push(Span {start,end,text:name.into(),annotation_surfaceform:None});Ok(())
    },|start,end|removed.push([start,end]))?;
    let mut r=base(text,"webred",language,split,format!("{split}:{}",field(v,"id")?));r.text_origin="released_sentence_annotation_markers_removed".into();r.source_id=v.get("url").and_then(Value::as_str).map(String::from);
    for mut mentions in mentions {
        if mentions.is_empty() {return Err("missing WebRED role marker".into());}
        mentions.sort_by_key(|span|(span.start,span.end));
        r.entities.push(Entity{id:r.entities.len(),mentions,entity_type:"unknown".into(),source_id:None});
    }
    let positive=index(&v["num_pos_raters"])?;let total=index(&v["num_raters"])?;
    if total==0 || positive>total {return Err("invalid human votes".into());}
    // Simplification X11 (task adaptation): WebRED's majority vote is collapsed to one binary positive/NO_RELATION label; the vote fraction survives only as metadata.
    let code=field(v,"relation_id")?;let mut rel=relation(0,1,if positive>total/2 {format!("webred:{code}")} else {"NO_RELATION".into()});
    rel.metadata=json!({"candidate_label":format!("webred:{code}"),"candidate_name":v.get("relation_name"),"positive_votes":positive,"total_votes":total,"positive_probability":positive as f64/total as f64,
        "marked_sentence":marked,"removed_annotation_byte_spans":removed,"annotation_transformation":"delete_markup_only-v1",
        "source_name":v.get("source_name"),"target_name":v.get("target_name"),"source_frame_index":v.get("id")});r.relations.push(rel);Ok(r)
}

/// Every released heldout document is indexed, including rejected annotations
/// and documents removed by the publisher's relation-quality filter.
pub fn source_identity(v: &Value, source: &str, language: &str, split: &str) -> Result<Value> {
    let (id, text) = match source {
        "sredfm" | "redfm" => (field(v,"docid")?.to_owned(),field(v,"text")?.to_owned()),
        "klue" => (field(v,"guid")?.to_owned(),field(v,"sentence")?.to_owned()),
        "redocred" => {
            let mut text=String::new();
            for (sentence_index,sentence) in array(v,"sents")?.iter().enumerate() {
                if sentence_index>0 {text.push('\n');}
                for (token_index,token) in sentence.as_array().ok_or("invalid sentence")?.iter().enumerate() {
                    if token_index>0 {text.push(' ');}
                    text.push_str(token.as_str().ok_or("invalid token")?);
                }
            }
            (field(v,"title")?.to_owned(),text)
        },
        "webred" => {
            let text=webred_text(field(v,"sentence")?,|_,_,_,_|Ok(()),|_,_|{})?;
            (format!("{split}:{}",field(v,"id")?),text)
        },
        _ => return Err("unknown source".into()),
    };
    Ok(json!({"id":id,"text":text,"language":language,"source":source,"split":split,
        "source_id":if source=="webred" {v.get("url")} else {v.get("uri")},
        "source_title":v.get("title")}))
}
