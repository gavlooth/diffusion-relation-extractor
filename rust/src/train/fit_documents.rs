//! The trusted training documents of an auxiliary fit (`keep_fit`): the inventory's training rows, their
//! pinned split into fit, stopping and reporting parts, the parts' documents prepared as the trainer's
//! examples, and the fit's JSON-lines log.
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::path::Path;
use serde_json::Value;
use dre_text::source::{sha256, sha256_hex};
use crate::data::Record;
use super::production_data::{ProductionExample, TrustedFactInventory, TrustedFactSplit, prepare_example};

/// The trusted training documents of the fit, split by document in a pinned order.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection { pub fit: Vec<String>, pub stopping: Vec<String>, pub reporting: Vec<String> }

/// One inventory row of the training split: canonical record hash (the hash the trainer matches), identity, and the raw record when the inventory carries it.
#[derive(Debug, Clone)]
pub struct TrustedRow { pub hash: String, pub listed_hash: String, pub source: String, pub language: String, pub id: String, pub record_json: Option<String> }

/// The inventory's training rows. Scoring rows are never returned.
pub fn training_rows(inventory: &Value) -> Result<Vec<TrustedRow>, String> {
    let rows = inventory["records"].as_array().ok_or("trusted inventory lacks records")?;
    let mut out = Vec::new();
    for row in rows {
        let text = |key: &str| row[key].as_str().map(str::to_string).ok_or_else(|| format!("trusted inventory row lacks {key}"));
        match row["split"].as_str() {
            Some("training") => {}
            Some("scoring") => continue,
            other => return Err(format!("trusted inventory row has split {other:?}")),
        }
        let listed_hash = text("record_sha256")?;
        let record_json = row["record_json"].as_str().map(str::to_string);
        let hash = match &record_json {
            Some(raw) => serde_json::from_str::<Record>(raw).map_err(|e| format!("trusted original record: {e}"))?.sha256(),
            None => listed_hash.clone(),
        };
        out.push(TrustedRow { hash, listed_hash, source: text("source")?, language: text("language")?, id: text("id")?, record_json });
    }
    Ok(out)
}

/// The pinned order (sha256 of `seed:hash`), split into parts of `sizes` = [fit, stopping, reporting].
/// Refuses any document whose listed or canonical hash is in `refused` (the validation cohort).
// Simplification T13 (design choice): the fit uses a seeded hash order of trusted training documents to make disjoint fit, stopping, and reporting sets; it refuses either validation-cohort hash.
pub fn select(rows: &[TrustedRow], seed: &str, sizes: [usize; 3], refused: &BTreeSet<String>) -> Result<Selection, String> {
    if let Some(row) = rows.iter().find(|row| refused.contains(&row.hash) || refused.contains(&row.listed_hash)) {
        return Err(format!("{} ({}) is a refused document in the training split", row.id, row.hash));
    }
    let mut ordered = rows.iter().map(|row| (sha256_hex(&sha256(format!("{seed}:{}", row.hash).as_bytes())), row.hash.clone())).collect::<Vec<_>>();
    ordered.sort();
    ordered.dedup_by(|a, b| a.1 == b.1);
    let total = sizes.iter().sum::<usize>();
    if ordered.len() < total { return Err(format!("{} training documents, {total} asked", ordered.len())); }
    let mut hashes = ordered.into_iter().map(|(_, hash)| hash);
    let mut take = |count: usize| hashes.by_ref().take(count).collect::<Vec<_>>();
    Ok(Selection { fit: take(sizes[0]), stopping: take(sizes[1]), reporting: take(sizes[2]) })
}

/// The selected documents as the trainer's examples (prepared as the loader prepares them, trusted
/// facts attached from the inventory), in the order of `hashes`; documents over the encoder's
/// token limit are returned by hash beside them.
pub fn load_examples(inventory_path: &Path, rows: &[TrustedRow], hashes: &[String], prepared_root: &Path,
    tokenizer: &dre_text::SentencePieceTokenizer, config: &crate::RelationExtractorConfig) -> Result<(Vec<ProductionExample>, Vec<String>), String> {
    let inventory = TrustedFactInventory::load(inventory_path, &config.ontology)?;
    let labels = crate::schema_domain::native_label_indices(&config.ontology)?;
    let by_hash = rows.iter().map(|row| (row.hash.as_str(), row)).collect::<BTreeMap<_, _>>();
    let mut records = BTreeMap::<String, Record>::new();
    let mut wanted = BTreeMap::<(String, String), BTreeSet<String>>::new();
    for hash in hashes {
        let row = by_hash.get(hash.as_str()).ok_or_else(|| format!("{hash} is not a trusted training document"))?;
        match &row.record_json {
            Some(raw) => { records.insert(hash.clone(), serde_json::from_str(raw).map_err(|e| format!("{}: {e}", row.id))?); }
            None => { wanted.entry((row.source.clone(), row.language.clone())).or_default().insert(hash.clone()); }
        }
    }
    for ((source, language), needed) in &wanted {
        let path = prepared_root.join(source).join(language).join("train.jsonl");
        let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        for line in std::io::BufReader::new(file).lines() {
            let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
            let record: Record = serde_json::from_str(&line).map_err(|e| format!("{}: {e}", path.display()))?;
            let hash = record.sha256();
            if needed.contains(&hash) { records.insert(hash, record); }
        }
    }
    let mut examples = Vec::with_capacity(hashes.len());
    let mut over_length = Vec::new();
    for hash in hashes {
        let record = records.remove(hash).ok_or_else(|| format!("trusted training document {hash} is in no prepared shard"))?;
        match prepare_example(record, tokenizer, &labels, config.train.max_document_tokens)? {
            Some(mut example) => {
                inventory.apply(&mut example, TrustedFactSplit::Training)?;
                if example.trusted_facts.is_none() { return Err(format!("{hash}: no trusted facts attached")); }
                examples.push(example);
            }
            None => over_length.push(hash.clone()),
        }
    }
    Ok((examples, over_length))
}

/// `(part, hash)` of the split's documents in `parts` (comma-separated), each part cut to its first
/// `first` documents when given (`fit=80,stopping=30`): a prefix of the pinned order, never crossing parts.
pub fn part_hashes(split: &Value, parts: &str, first: Option<&str>) -> Result<Vec<(String, String)>, String> {
    let mut limits = BTreeMap::new();
    for item in first.into_iter().flat_map(|first| first.split(',')) {
        let (part, count) = item.split_once('=').ok_or_else(|| format!("--first item {item} is not part=N"))?;
        limits.insert(part.to_string(), count.parse::<usize>().map_err(|e| format!("--first {item}: {e}"))?);
    }
    let mut out = Vec::new();
    for part in parts.split(',') {
        let entries = split[part].as_array().ok_or_else(|| format!("split lacks part {part}"))?;
        let take = limits.get(part).copied().unwrap_or(entries.len());
        if take > entries.len() { return Err(format!("part {part} holds {} documents, {take} asked", entries.len())); }
        for entry in &entries[..take] {
            out.push((part.to_string(), entry["hash"].as_str().ok_or("split entry lacks hash")?.to_string()));
        }
    }
    Ok(out)
}

/// Appends one JSON line and flushes.
pub fn append(file: &mut std::fs::File, value: &Value) -> Result<(), String> {
    writeln!(file, "{value}").and_then(|()| file.flush()).map_err(|e| e.to_string())
}

pub fn read_json(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

/// A new file for `append`: an existing output is an error.
pub fn fresh(path: &Path) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new().create_new(true).append(true).open(path).map_err(|e| format!("{}: {e} (outputs must be fresh)", path.display()))
}

#[cfg(test)]
#[path = "fit_documents_tests.rs"]
mod tests;
