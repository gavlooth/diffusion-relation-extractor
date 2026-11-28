//! Evaluation isolation using NFC text, source-family identity and bottom-k MinHash.
//! Shingles are 13 Unicode scalars, so the policy also applies to unspaced scripts.
use super::{Record, Result};
use serde_json::Value;
use std::{borrow::Cow, collections::{HashMap, HashSet}, io::BufRead};
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

const SHINGLE: usize = 13;
const SAMPLES: usize = 128;
const BASE: u64 = 0x100000001b3;
fn nfc(text: &str) -> Cow<'_, str> {
    if is_nfc_quick(text.chars()) == IsNormalized::Yes { Cow::Borrowed(text) }
    else { Cow::Owned(text.nfc().collect()) }
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn signature(text: &str, hashes: &mut Vec<u64>) {
    hashes.clear();
    let mut ring = [0u64; SHINGLE];
    let mut position = 0;
    let mut hash = 0u64;
    let factor = BASE.wrapping_pow((SHINGLE - 1) as u32);
    for scalar in text.chars() {
        if position >= SHINGLE {
            hash = hash.wrapping_sub(ring[position % SHINGLE].wrapping_mul(factor));
        }
        let scalar = u64::from(u32::from(scalar)) + 1;
        ring[position % SHINGLE] = scalar;
        hash = hash.wrapping_mul(BASE).wrapping_add(scalar);
        position += 1;
        if position >= SHINGLE { hashes.push(mix(hash)); }
    }
    hashes.sort_unstable();
    hashes.dedup();
    hashes.truncate(SAMPLES);
}
/// Jaccard estimator over the smallest 128 hashes in the union. This is bottom-k
/// MinHash, not intersection / min(size) or plain overlap of two truncated sets.
fn jaccard(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut union, mut shared) = (0, 0, 0, 0);
    while union < SAMPLES && (i < a.len() || j < b.len()) {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x == y => { shared += 1; i += 1; j += 1; }
            (Some(x), Some(y)) if x < y => i += 1,
            (Some(_), Some(_)) => j += 1,
            (Some(_), None) => i += 1,
            (None, Some(_)) => j += 1,
            (None, None) => break,
        }
        union += 1;
    }
    if union == 0 { 0.0 } else { shared as f64 / union as f64 }
}
fn title_key(title: &str) -> Cow<'_, str> {
    let normalized=nfc(title);
    if normalized.contains('_') {Cow::Owned(normalized.replace('_'," "))} else {normalized}
}

fn wikipedia_title(url:&str)->Option<(&str,Cow<'_,str>)> {
    let rest=url.strip_prefix("https://").or_else(||url.strip_prefix("http://"))?;
    let (host,path)=rest.split_once('/')?;
    let language=host.strip_suffix(".wikipedia.org")?;
    let language=language.strip_suffix(".m").unwrap_or(language);
    if language.is_empty() || !language.bytes().all(|b|b.is_ascii_alphabetic() || b==b'-') {return None;}
    let path=path.strip_prefix("wiki/")?.split(['?','#']).next()?;
    if path.is_empty() {return None;}
    if !path.contains('%') {return Some((language,Cow::Borrowed(path)));}
    let raw=path.as_bytes();let mut bytes=Vec::with_capacity(raw.len());let mut cursor=0;
    let hex=|b:u8|char::from(b).to_digit(16).map(|n|n as u8);
    while cursor<raw.len() {
        if raw[cursor]==b'%' {
            bytes.push((hex(*raw.get(cursor+1)?)?<<4)|hex(*raw.get(cursor+2)?)?);cursor+=3;
        } else {bytes.push(raw[cursor]);cursor+=1;}
    }
    Some((language,Cow::Owned(String::from_utf8(bytes).ok()?)))
}

#[derive(Default)]
struct Identities {
    native: HashMap<String, HashMap<String, HashSet<String>>>,
    qids: HashSet<String>,
    urls: HashSet<String>,
    pages: HashMap<String, HashSet<String>>,
    titles: HashMap<String, HashSet<String>>,
}
impl Identities {
    fn insert_url(&mut self,url:&str) {
        self.urls.insert(url.into());
        if let Some((language,title))=wikipedia_title(url) {
            self.titles.entry(language.into()).or_default().insert(title_key(&title).into_owned());
        }
    }
    fn insert(&mut self, language:&str, source:&str, id:&str, source_id:Option<&str>, title:Option<&str>) {
        self.native.entry(source.into()).or_default().entry(language.into()).or_default().insert(id.into());
        if let Some(source_id)=source_id {
            if source_id.starts_with('Q') {self.qids.insert(source_id.into());}
            if source_id.starts_with("https://") || source_id.starts_with("http://") {
                self.insert_url(source_id);
            }
        }
        if ["sredfm","redfm"].contains(&source) {
            self.pages.entry(language.into()).or_default().insert(id.split('-').next().unwrap_or(id).into());
        }
        if ["sredfm","redfm","redocred"].contains(&source) {
            if let Some(title)=title {self.titles.entry(language.into()).or_default().insert(title_key(title).into_owned());}
        }
    }
    fn contains(&self, record:&Record)->bool {
        if self.native.get(&record.source).and_then(|languages|languages.get(&record.language))
            .is_some_and(|ids|ids.contains(record.id.as_str())) {return true;}
        if let Some(source_id)=record.source_id.as_deref() {
            if self.qids.contains(source_id) || self.urls.contains(source_id) {return true;}
            if let Some((language,title))=wikipedia_title(source_id) {
                if self.titles.get(language).is_some_and(|titles|titles.contains(title_key(&title).as_ref())) {return true;}
            }
        }
        if ["sredfm","redfm"].contains(&record.source.as_str()) {
            let page=record.id.split('-').next().unwrap_or(&record.id);
            if self.pages.get(&record.language).is_some_and(|pages|pages.contains(page)) {return true;}
        }
        if ["sredfm","redfm","redocred"].contains(&record.source.as_str()) {
            if let Some(title)=record.source_title.as_deref() {
                if self.titles.get(&record.language).is_some_and(|titles|titles.contains(title_key(title).as_ref())) {return true;}
            }
        }
        false
    }
}

pub struct HeldoutIndex {
    texts: HashSet<String>,
    identities: Identities,
    signatures: Vec<Vec<u64>>,
    postings: HashMap<u64, Vec<u32>>,
    scratch: Vec<u64>,
    candidates: HashMap<u32, usize>,
}
impl HeldoutIndex {
    pub fn from_reader(mut reader: impl BufRead) -> Result<Self> {
        let mut index = Self { texts: HashSet::new(), identities: Identities::default(), signatures: vec![],
            postings: HashMap::new(), scratch: vec![], candidates: HashMap::new() };
        let mut line=String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).map_err(|e|e.to_string())?==0 {break;}
            let row: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            let string = |key: &str| row[key].as_str().ok_or_else(|| format!("heldout missing {key}"));
            index.identities.insert(string("language")?,string("source")?,string("id")?,
                row["source_id"].as_str(),row["source_title"].as_str());
            if let Some(url)=row["url"].as_str() {
                if row["source_id"].as_str()!=Some(url) {index.identities.insert_url(url);}
            }
            let text = nfc(string("text")?);
            if index.texts.contains(text.as_ref()) { continue; }
            signature(&text, &mut index.scratch);
            let id = u32::try_from(index.signatures.len()).map_err(|_| "too many heldout signatures")?;
            for &hash in &index.scratch { index.postings.entry(hash).or_default().push(id); }
            index.signatures.push(index.scratch.clone());
            index.texts.insert(text.into_owned());
        }
        Ok(index)
    }

    /// Supplement published IDs with pinned/cached Wikidata page-family links.
    /// JSONL: source_id (QID), source_url, urls, optional stable page_refs.
    pub fn add_family_links(&mut self,mut reader:impl BufRead)->Result<()> {
        let mut line=String::new();
        loop {
            line.clear();if reader.read_line(&mut line).map_err(|e|e.to_string())?==0 {break;}
            let row:Value=serde_json::from_str(&line).map_err(|e|e.to_string())?;
            if let Some(qid)=row["source_id"].as_str() {
                if !qid.starts_with('Q') {return Err("family link source_id is not a Wikidata QID".into());}
                self.identities.qids.insert(qid.into());
            }
            if let Some(url)=row["source_url"].as_str() {self.identities.insert_url(url);}
            for url in row["urls"].as_array().ok_or("family link missing urls array")? {
                let url=url.as_str().ok_or("family link URL is not a string")?;
                self.identities.insert_url(url);
            }
            if let Some(references)=row["page_refs"].as_array() {
                for reference in references {
                    let partition=reference["partition"].as_str().ok_or("page reference missing partition")?;
                    let language=partition.split_once('.').ok_or("page reference invalid partition")?.1;
                    let page=reference["page_id"].as_str().ok_or("page reference missing page_id")?;
                    if !page.bytes().all(|b|b.is_ascii_digit()) || page.is_empty() {return Err("page reference invalid page_id".into());}
                    self.identities.pages.entry(language.into()).or_default().insert(page.into());
                }
            }
        }
        Ok(())
    }
    /// First matching reason; candidate generation is exhaustive over shared
    /// sampled hashes, rather than a probabilistic LSH band prefilter.
    pub fn exclusion(&mut self, record: &Record) -> Option<&'static str> {
        let text = nfc(&record.text);
        if self.texts.contains(text.as_ref()) { return Some("exact_nfc_text"); }
        if self.identities.contains(record) {return Some("source_family_identity");}
        signature(&text, &mut self.scratch);
        self.candidates.clear();
        for hash in &self.scratch {
            if let Some(ids) = self.postings.get(hash) {
                for &id in ids { *self.candidates.entry(id).or_default() += 1; }
            }
        }
        for (&id, &shared) in &self.candidates {
            let other = &self.signatures[id as usize];
            // Necessary bound, not an approximate prefilter: a >=0.8 union
            // estimate must share >=0.8 * min(sample cardinalities).
            // Simplification X19 (design choice): this 13-scalar-shingle / bottom-128 MinHash ≥0.8 rule is a near-duplicate heuristic, not exhaustive semantic decontamination; exact text and source-family identities were checked first.
            if shared * 5 >= self.scratch.len().min(other.len()) * 4 && jaccard(&self.scratch, other) >= 0.8 {
                return Some("minhash_13gram_jaccard_ge_0_8");
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bottom_k_union_similarity_is_not_plain_overlap() {
        assert_eq!(jaccard(&[1,2,3], &[2,3,4]), 0.5);
        assert_eq!(jaccard(&[1,2,3], &[1,2,3]), 1.0);
        assert_eq!(jaccard(&[], &[]), 0.0);
    }
    #[test]
    fn wikipedia_url_identity_preserves_language_and_decodes_utf8() {
        let (language,title)=wikipedia_title("https://en.wikipedia.org/wiki/Metropolitan_Atlanta_Rapid_Transit_Authority#History").unwrap();
        assert_eq!(language,"en");
        assert_eq!(title_key(&title),"Metropolitan Atlanta Rapid Transit Authority");
        let (language,title)=wikipedia_title("https://en.wikipedia.org/wiki/Media%C8%99").unwrap();
        assert_eq!(language,"en");assert_eq!(title,"Mediaș");
        assert!(wikipedia_title("https://en.wikipedia.org.evil.example/wiki/Media%C8%99").is_none());
    }
    #[test]
    fn unicode_shingles_ignore_utf8_byte_width() {
        let mut a=vec![];signature("一二三四五六七八九十甲乙丙", &mut a);assert_eq!(a.len(),1);
        let mut b=vec![];signature("abcdefghijklm", &mut b);assert_eq!(b.len(),1);
    }
}
