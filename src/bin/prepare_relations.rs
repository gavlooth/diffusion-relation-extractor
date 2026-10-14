//! CPU-only preparation of released RE datasets, with per-shard rejection reports.
use diffusion_relation_extractor::data::{convert, source_identity, tfrecord};
use diffusion_relation_extractor::data::decontamination::HeldoutIndex;
use serde::de::{DeserializeSeed, SeqAccess, Visitor};
use serde::Serialize;
use serde_json::Value;
use std::{collections::BTreeMap, env, fmt, fs::File, io::{BufRead, BufReader, BufWriter, Write}, path::PathBuf};

#[derive(Default, Serialize)]
struct Counts { source:String, language:String, split:String, input:usize, accepted:usize, rejected:usize,
    empty_after_publisher_filter:usize, relations:usize, mentions:usize, evidence_spans:usize,
    rejection_rate:f64, failures:BTreeMap<String,usize>, decontaminated:usize, exclusions:BTreeMap<String,usize> }
struct ArrayStream<F>(F);
impl<'de,F:FnMut(Value)> DeserializeSeed<'de> for ArrayStream<F> {
    type Value=();
    fn deserialize<D:serde::Deserializer<'de>>(self,de:D)->Result<(),D::Error> {de.deserialize_seq(self)}
}
impl<'de,F:FnMut(Value)> Visitor<'de> for ArrayStream<F> {
    type Value=();
    fn expecting(&self,f:&mut fmt::Formatter)->fmt::Result {f.write_str("native record array")}
    fn visit_seq<A:SeqAccess<'de>>(mut self,mut seq:A)->Result<(),A::Error> {while let Some(v)=seq.next_element::<Value>()? {(self.0)(v);}Ok(())}
}
fn main()->Result<(),Box<dyn std::error::Error>> {
    let mut args=env::args().skip(1);let mut options=BTreeMap::new();
    while let Some(key)=args.next() {let value=args.next().ok_or("expected value after option")?;options.insert(key,value);}
    let required=|key:&str|options.get(key).cloned().ok_or_else(||format!("missing {key}; usage: prepare_relations --source SOURCE --language LANG --split SPLIT --input PATH --output PATH --report PATH [--relations PATH]"));
    let source=required("--source")?;let language=required("--language")?;let split=required("--split")?;
    if !["train","validation","test"].contains(&split.as_str()) {return Err("split must be train, validation or test".into());}
    let input=PathBuf::from(required("--input")?);let output=PathBuf::from(required("--output")?);let report=PathBuf::from(required("--report")?);
    if input==output || input==report || output==report {return Err("input/output/report paths must differ".into());}
    let mut names=BTreeMap::new();
    if let Some(path)=options.get("--relations") {for line in BufReader::new(File::open(path)?).lines() {
        let line=line?;let mut columns=line.split('\t');let code=columns.next().ok_or("missing relation ID")?;let name=columns.next().ok_or("missing relation name")?;
        names.insert(code.to_owned(),name.to_owned());
    }}
    if source=="sredfm" && names.is_empty() {return Err("SREDFM requires --relations pinned relations.tsv".into());}
    let mut heldout=if split=="train" {
        if let Some(path)=options.get("--exclude-heldouts") {Some(HeldoutIndex::from_reader(BufReader::new(File::open(path)?))?)} else {None}
    } else {None};
    if split=="train" {
        if let Some(path)=options.get("--exclude-families") {
            heldout.as_mut().ok_or("--exclude-families requires --exclude-heldouts")?
                .add_family_links(BufReader::new(File::open(path)?))?;
        }
    }
    if let Some(parent)=output.parent() {std::fs::create_dir_all(parent)?;}
    if let Some(parent)=report.parent() {std::fs::create_dir_all(parent)?;}
    let temporary=output.with_extension("jsonl.part");let mut writer=BufWriter::new(File::create(&temporary)?);
    let mut index_writer=if let Some(path)=options.get("--heldout-index") {
        let path=PathBuf::from(path);if let Some(parent)=path.parent() {std::fs::create_dir_all(parent)?;}
        Some(BufWriter::new(File::create(path)?))
    } else {None};
    let mut counts=Counts {source:source.clone(),language:language.clone(),split:split.clone(),..Default::default()};
    let mut write_error=None;
    let mut consume=|v:Value| {
        counts.input+=1;
        if let Some(index)=index_writer.as_mut() {
            let result=source_identity(&v,&source,&language,&split).map_err(std::io::Error::other)
                .and_then(|identity|serde_json::to_writer(&mut *index,&identity).map_err(std::io::Error::other))
                .and_then(|()|index.write_all(b"\n"));
            if let Err(e)=result {write_error=Some(e);}
        }
        match convert(&v,&source,&language,&split,&names) {
            Ok(r)=>{
                if source=="sredfm" && r.relations.is_empty() {counts.empty_after_publisher_filter+=1;return;}
                if let Some(index)=heldout.as_mut() {
                    if let Some(reason)=index.exclusion(&r) {
                        counts.decontaminated+=1;*counts.exclusions.entry(reason.into()).or_default()+=1;return;
                    }
                }
                counts.accepted+=1;counts.relations+=r.relations.len();counts.mentions+=r.entities.iter().map(|e|e.mentions.len()).sum::<usize>();
                counts.evidence_spans+=r.relations.iter().map(|r|r.evidence.len()).sum::<usize>();
                if write_error.is_none() {let result=serde_json::to_writer(&mut writer,&r).map_err(std::io::Error::other).and_then(|()|writer.write_all(b"\n"));if let Err(e)=result {write_error=Some(e);}}
            },
            Err(e)=>{counts.rejected+=1;let category=if e.starts_with("span mismatch") {"span mismatch".to_owned()} else {e};*counts.failures.entry(category).or_default()+=1;}
        }
    };
    let mut reader=BufReader::new(File::open(input)?);
    if source=="webred" {
        let mut buffer=Vec::new();let mut id=0;while tfrecord::read_frame(&mut reader,&mut buffer)? {consume(tfrecord::decode_example(&buffer,id)?);id+=1;}
    } else if source=="redocred" || source=="klue" {
        let mut de=serde_json::Deserializer::from_reader(reader);ArrayStream(&mut consume).deserialize(&mut de)?;de.end()?;
    } else {
        let mut line=String::new();while reader.read_line(&mut line)?!=0 {consume(serde_json::from_str(&line)?);line.clear();}
    }
    drop(consume);if let Some(e)=write_error {return Err(e.into());}writer.flush()?;drop(writer);std::fs::rename(temporary,&output)?;
    if let Some(index)=index_writer.as_mut() {index.flush()?;}
    counts.rejection_rate=if counts.input==0 {0.0} else {counts.rejected as f64/counts.input as f64};
    let mut summary=BufWriter::new(File::create(report)?);serde_json::to_writer_pretty(&mut summary,&counts)?;summary.write_all(b"\n")?;summary.flush()?;
    println!("{}",serde_json::to_string(&counts)?);Ok(())
}
