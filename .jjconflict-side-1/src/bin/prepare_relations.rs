//! CPU-only preparation of released RE datasets, with per-shard rejection reports.
use diffusion_relation_extractor::data::{convert, source_identity, tfrecord};
use diffusion_relation_extractor::data::decontamination::HeldoutIndex;
use serde::de::{DeserializeSeed, SeqAccess, Visitor};
use serde::Serialize;
use serde_json::Value;
use std::{collections::BTreeMap, env, fmt, fs::File, io::{self, BufRead, BufReader, BufWriter, Write}, path::{Component, Path, PathBuf}};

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
// Resolve existing ancestors as well as nonexistent output leaves. Canonicalizing
// only the full output would miss symlinked parents and lexical `..` aliases.
fn resolved_path(path:&Path)->io::Result<PathBuf> {
    let absolute=env::current_dir()?.join(path);
    let mut resolved=PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir=>continue,
            Component::ParentDir=>{resolved.pop();},
            _=>{
                resolved.push(component.as_os_str());
                match std::fs::canonicalize(&resolved) {
                    Ok(canonical)=>resolved=canonical,
                    Err(e) if e.kind()==io::ErrorKind::NotFound=>{
                        // Refuse dangling symlinks rather than treating their
                        // target as an unrelated, safe-to-create destination.
                        if std::fs::symlink_metadata(&resolved).is_ok() {return Err(e);}
                    },
                    Err(e)=>return Err(e),
                }
            },
        }
    }
    Ok(resolved)
}

fn check_paths(paths:&[(&str,&Path,bool)])->io::Result<()> {
    let mut resolved:Vec<(&str,PathBuf,bool,Option<std::fs::Metadata>)>=Vec::with_capacity(paths.len());
    for &(name,path,write) in paths {
        let canonical=resolved_path(path)?;
        let metadata=match std::fs::metadata(&canonical) {
            Ok(metadata)=>Some(metadata),
            Err(e) if e.kind()==io::ErrorKind::NotFound=>None,
            Err(e)=>return Err(e),
        };
        for (other_name,other_path,other_write,other_metadata) in &resolved {
            if !write && !*other_write {continue;}
            let mut aliases=canonical==*other_path;
            #[cfg(unix)]
            if let (Some(a),Some(b))=(&metadata,other_metadata) {
                use std::os::unix::fs::MetadataExt;
                aliases|=a.dev()==b.dev() && a.ino()==b.ino();
            }
            if aliases {return Err(io::Error::other(format!("path collision: {name} and {other_name} ({})",path.display())));}
        }
        resolved.push((name,canonical,write,metadata));
    }
    Ok(())
}

fn main()->Result<(),Box<dyn std::error::Error>> {
    let mut args=env::args().skip(1);let mut options=BTreeMap::new();
    while let Some(key)=args.next() {let value=args.next().ok_or("expected value after option")?;options.insert(key,value);}
    let required=|key:&str|options.get(key).cloned().ok_or_else(||format!("missing {key}; usage: prepare_relations --source SOURCE --language LANG --split SPLIT --input PATH --output PATH --report PATH [--relations PATH]"));
    let source=required("--source")?;let language=required("--language")?;let split=required("--split")?;
    if !["train","validation","test"].contains(&split.as_str()) {return Err("split must be train, validation or test".into());}
    let input=PathBuf::from(required("--input")?);let output=PathBuf::from(required("--output")?);let report=PathBuf::from(required("--report")?);
    let temporary=output.with_extension("jsonl.part");
    let index_path=options.get("--heldout-index").map(PathBuf::from);
    let mut paths=vec![("--input",input.as_path(),false),("--output",output.as_path(),true),
        ("--report",report.as_path(),true),("temporary output",temporary.as_path(),true)];
    if let Some(path)=index_path.as_deref() {paths.push(("--heldout-index",path,true));}
    for key in ["--relations","--exclude-heldouts","--exclude-families"] {
        if let Some(path)=options.get(key) {paths.push((key,Path::new(path),false));}
    }
    check_paths(&paths)?;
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
    let mut writer=BufWriter::new(File::create(&temporary)?);
    let mut index_writer=if let Some(path)=index_path {
        if let Some(parent)=path.parent() {std::fs::create_dir_all(parent)?;}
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64,Ordering};

    struct Directory(PathBuf);
    impl Directory {
        fn new()->Self {
            static NEXT:AtomicU64=AtomicU64::new(0);
            let path=env::temp_dir().join(format!("dre-prepare-paths-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
            std::fs::create_dir(&path).unwrap();Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {std::fs::remove_dir_all(&self.0).unwrap();}
    }

    #[test]
    fn all_read_write_and_output_collisions_are_rejected_without_truncation() {
        let directory=Directory::new();let raw=directory.0.join("raw.jsonl");
        std::fs::write(&raw,b"immutable source\n").unwrap();
        for read in ["--input","--relations","--exclude-heldouts","--exclude-families"] {
            for write in ["--output","--report","temporary output","--heldout-index"] {
                assert!(check_paths(&[(read,&raw,false),(write,&raw,true)]).is_err());
            }
        }
        let output=directory.0.join("prepared.jsonl");let temporary=output.with_extension("jsonl.part");
        assert!(check_paths(&[("--input",&temporary,false),("temporary output",&temporary,true)]).is_err());
        assert!(check_paths(&[("--output",&output,true),("--heldout-index",&output,true)]).is_err());
        assert!(check_paths(&[("--input",&raw,false),("--relations",&raw,false),("--output",&output,true)]).is_ok());
        assert_eq!(std::fs::read(&raw).unwrap(),b"immutable source\n");
        assert!(!output.exists());assert!(!temporary.exists());
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_and_nonexistent_leaf_aliases_are_rejected() {
        use std::os::unix::fs::symlink;
        let directory=Directory::new();let raw=directory.0.join("raw.jsonl");
        std::fs::write(&raw,b"immutable source\n").unwrap();
        let hard=directory.0.join("hard.jsonl");std::fs::hard_link(&raw,&hard).unwrap();
        let soft=directory.0.join("soft.jsonl");symlink(&raw,&soft).unwrap();
        for alias in [hard,soft,directory.0.join("./raw.jsonl"),directory.0.join("child/../raw.jsonl")] {
            assert!(check_paths(&[("--input",&raw,false),("--heldout-index",&alias,true)]).is_err());
        }
        let link=directory.0.join("parent");symlink(&directory.0,&link).unwrap();
        let output=directory.0.join("not-created/out.jsonl");
        let alias=link.join("not-created/out.jsonl");
        assert!(check_paths(&[("--output",&output,true),("--report",&alias,true)]).is_err());
        let dangling=directory.0.join("dangling");symlink(directory.0.join("missing"),&dangling).unwrap();
        assert!(check_paths(&[("--output",&dangling,true)]).is_err());
        assert_eq!(std::fs::read(&raw).unwrap(),b"immutable source\n");
    }
}
