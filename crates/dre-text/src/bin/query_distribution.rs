//! Training-only query counts using the production NFC/SentencePiece tokenizer.
//! The empirical 99.9th percentile of targets/tokens defines a rational linear
//! query rule with floor64. Evidence alternatives never multiply target counts.
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use dre_text::{SentencePieceTokenizer, SourceText, normalize_nfc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T, E = String> = std::result::Result<T, E>;
#[derive(Deserialize)]
struct Relation { subject: usize, object: usize, label: String }
#[derive(Deserialize)]
struct Record { id: String, source: String, language: String, split: String, text: String, relations: Vec<Relation> }
#[derive(Clone, Serialize)]
struct Shard { path: PathBuf, source: String, language: String }
#[derive(Serialize)]
struct Document { shard: usize, line: u64, id: String, source: String, language: String, tokens: usize, targets: usize, positive_targets: usize }
struct Job { shard: usize, first_line: u64, lines: Vec<String> }
#[derive(Default)]
struct Summary { joint: BTreeMap<(usize, usize, usize), u64>, exceptional: Vec<Document> }

fn targets(record: &Record) -> (usize, usize) {
    let unique: HashSet<_> = record.relations.iter().map(|r| (r.subject, r.object, r.label.as_str())).collect();
    (unique.len(), unique.iter().filter(|(_, _, label)| *label != "NO_RELATION").count())
}
fn shards(root: &Path) -> Result<Vec<Shard>> {
    let mut paths = Vec::new();
    for source in ["sredfm", "redfm", "redocred", "klue", "webred"] {
        let directory = root.join(source);
        if !directory.is_dir() { continue; }
        for language in fs::read_dir(&directory).map_err(|e| e.to_string())? {
            let language = language.map_err(|e| e.to_string())?;
            if !language.file_type().map_err(|e| e.to_string())?.is_dir() { continue; }
            let path = language.path().join("train.jsonl");
            if path.is_file() { paths.push(Shard {path, source: source.into(), language: language.file_name().into_string().map_err(|_| "non-UTF8 language")?}); }
        }
    }
    paths.sort_by(|a, b| a.path.cmp(&b.path));
    if paths.is_empty() { return Err("no native train shards found".into()); }
    Ok(paths)
}
fn hex(bytes: impl AsRef<[u8]>) -> String { dre_text::source::sha256_hex(bytes.as_ref().try_into().expect("SHA256 length")) }
fn checksum(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Ok(hex(hash.finalize()))
}
fn queries(tokens: usize, numerator: usize, denominator: usize) -> usize {
    64.max(((tokens as u128 * numerator as u128).div_ceil(denominator as u128)) as usize)
}
fn percentile_rule(joint: &BTreeMap<(usize, usize, usize), u64>, max_tokens: usize) -> Result<(usize, usize, u64)> {
    let mut densities: Vec<_> = joint.iter().filter(|((tokens, _, _), _)| *tokens > 0 && *tokens <= max_tokens)
        .map(|(&(tokens, targets, _), &count)| (targets, tokens, count)).collect();
    densities.sort_unstable_by(|a, b| ((a.0 as u128) * b.1 as u128).cmp(&((b.0 as u128) * a.1 as u128)));
    let total: u64 = densities.iter().map(|row| row.2).sum();
    if total == 0 { return Err("no nonempty encoder-eligible training rows".into()); }
    let rank = (u128::from(total) * 999).div_ceil(1000) as u64;
    let mut seen = 0;
    for (numerator, denominator, count) in densities {
        seen += count;
        if seen >= rank {
            if numerator == 0 { return Err("99.9th density percentile is zero; a nonzero measured slope needs an explicit design decision".into()); }
            return Ok((numerator, denominator, total));
        }
    }
    unreachable!()
}
fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut root, mut bundle, mut output) = (None, None, None);
    let mut workers = 12usize;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--prepared-root" => root = Some(PathBuf::from(value)),
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--workers" => workers = value.parse().map_err(|_| "invalid worker count")?,
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if workers == 0 { return Err("workers must be positive".into()); }
    let root = root.ok_or("--prepared-root is required")?;
    let bundle = bundle.ok_or("--bundle is required")?;
    let output = output.ok_or("--output is required")?;
    let config: Value = serde_json::from_slice(&fs::read(bundle.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let max_tokens = config["encoder"]["max_tokens"].as_u64().ok_or("missing encoder.max_tokens")? as usize;
    let tokenizer_config = bundle.join("tokenizer.json");
    let started = Instant::now();
    let executable_sha256 = checksum(&std::env::current_exe().map_err(|e| e.to_string())?)?;
    let inventory = Arc::new(shards(&root)?);
    let (sender, receiver) = mpsc::sync_channel::<Job>(workers * 2);
    let receiver = Arc::new(Mutex::new(receiver));
    let mut handles = Vec::new();
    for _ in 0..workers {
        let receiver = Arc::clone(&receiver);
        let inventory = Arc::clone(&inventory);
        let tokenizer_config = tokenizer_config.clone();
        handles.push(std::thread::spawn(move || -> Result<Summary> {
            let (tokenizer, _) = SentencePieceTokenizer::load(&tokenizer_config).map_err(|e| format!("{e:?}"))?;
            let mut result = Summary::default();
            loop {
                let job = match receiver.lock().map_err(|_| "input mutex failed")?.recv() { Ok(job) => job, Err(_) => break };
                let shard = &inventory[job.shard];
                for (index, line) in job.lines.into_iter().enumerate() {
                    let record: Record = serde_json::from_str(&line).map_err(|e| format!("{}:{}: {e}", shard.path.display(), job.first_line + index as u64))?;
                    if record.split != "train" || record.source != shard.source || record.language != shard.language {
                        return Err(format!("non-training or wrong source/language metadata in {}", shard.path.display()));
                    }
                    let (targets, positive_targets) = targets(&record);
                    let normalized = normalize_nfc(&SourceText::new(&record.text));
                    let tokens = tokenizer.encode(&normalized).map_err(|e| format!("{e:?}"))?.len();
                    *result.joint.entry((tokens, targets, positive_targets)).or_default() += 1;
                    if targets > 64 || tokens > max_tokens || tokens == 0 {
                        result.exceptional.push(Document {shard: job.shard, line: job.first_line + index as u64,
                            id: record.id, source: record.source, language: record.language, tokens, targets, positive_targets});
                    }
                }
            }
            Ok(result)
        }));
    }
    drop(receiver);
    let produced = (|| -> Result<Vec<Value>> {
        let mut provenance = Vec::new();
        for (index, shard) in inventory.iter().enumerate() {
            let mut reader = BufReader::new(File::open(&shard.path).map_err(|e| e.to_string())?);
            let mut sha = Sha256::new();
            let mut lines = Vec::with_capacity(64);
            let mut count = 0u64;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
                sha.update(line.as_bytes());
                lines.push(line);
                count += 1;
                if lines.len() == 64 {
                    sender.send(Job {shard: index, first_line: count - 63, lines: std::mem::replace(&mut lines, Vec::with_capacity(64))}).map_err(|_| "tokenizer workers stopped")?;
                }
            }
            if !lines.is_empty() { sender.send(Job {shard: index, first_line: count - lines.len() as u64 + 1, lines}).map_err(|_| "tokenizer workers stopped")?; }
            provenance.push(json!({"path":shard.path,"source":shard.source,"language":shard.language,"rows":count,"sha256":hex(sha.finalize())}));
            eprintln!("scanned {} training rows from {}", count, shard.path.display());
        }
        Ok(provenance)
    })();
    drop(sender);
    let mut summary = Summary::default();
    let mut worker_error = None;
    for handle in handles {
        let result = match handle.join() {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => {
                worker_error.get_or_insert(error);
                continue;
            }
            Err(_) => {
                worker_error.get_or_insert_with(|| "measurement worker panicked".into());
                continue;
            }
        };
        for (key, count) in result.joint { *summary.joint.entry(key).or_default() += count; }
        summary.exceptional.extend(result.exceptional);
    }
    if let Some(error) = worker_error { return Err(error); }
    let provenance = produced?;
    summary.exceptional.sort_unstable_by_key(|row| (row.shard, row.line));
    let (numerator, denominator, eligible) = percentile_rule(&summary.joint, max_tokens)?;
    let mut exceedances = Vec::new();
    let mut overlength = Vec::new();
    let mut empty = Vec::new();
    for row in summary.exceptional {
        if row.tokens > max_tokens { overlength.push(row); }
        else if row.tokens == 0 { empty.push(row); }
        else if row.targets > queries(row.tokens, numerator, denominator) {
            exceedances.push(json!({"shard":row.shard,"line":row.line,"id":row.id,"source":row.source,"language":row.language,
                "tokens":row.tokens,"targets":row.targets,"positive_targets":row.positive_targets,
                "queries":queries(row.tokens,numerator,denominator),"targets_without_loss":row.targets-queries(row.tokens,numerator,denominator)}));
        }
    }
    let total: u64 = summary.joint.values().sum();
    let covered = eligible - exceedances.len() as u64;
    if u128::from(covered) * 1000 < u128::from(eligible) * 999 { return Err("derived rule does not cover 99.9% of eligible rows".into()); }
    let joint: Vec<_> = summary.joint.into_iter().map(|((tokens,targets,positive_targets),documents)| json!({"tokens":tokens,"targets":targets,"positive_targets":positive_targets,"documents":documents})).collect();
    let report = json!({"version":1,"split":"train","tokenizer_config":tokenizer_config,
        "tokenizer_config_sha256":checksum(&tokenizer_config)?,"tokenizer_model_sha256":config["text"]["tokenizer_model_sha256"],
        "executable_sha256":executable_sha256,"max_tokens":max_tokens,"shards":provenance,
        "semantics":{"targets":"unique released (subject entity id,object entity id,native label), including explicit NO_RELATION on partial sources; evidence alternatives do not multiply targets; no synthesized absent ReDocRED pairs",
            "positive_targets":"same unique triples excluding NO_RELATION","token_length":"production normalize_nfc(SourceText), then SentencePieceTokenizer::encode; no approximation",
            "excluded_targets":"targets beyond query count receive zero loss, never negative labels"},
        "formula":{"expression":"max(64, ceil(tokens * numerator / denominator))","floor":64,"numerator":numerator,"denominator":denominator,
            "selection":"nearest-rank empirical99.9 percentile of targets/tokens over every nonempty encoder-eligible training row; exact rational comparisons; floor64 only improves coverage",
            "eligible_documents":eligible,"covered_documents":covered,"coverage":covered as f64/eligible as f64,
            "exceeding_documents":exceedances.len(),"maximum_query_count_within_encoder":queries(max_tokens,numerator,denominator)},
        "documents":total,"overlength_documents":overlength.len(),"empty_documents":empty.len(),
        "exact_joint_distribution":joint,"exceedances":exceedances,"overlength":overlength,"empty":empty,
        "workers":workers,"wall_seconds":started.elapsed().as_secs_f64()});
    if let Some(parent) = output.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    fs::write(&output, serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    println!("{}", output.display());
    Ok(())
}
fn main() -> std::process::ExitCode {
    match run() {Ok(()) => std::process::ExitCode::SUCCESS, Err(error) => {eprintln!("query distribution failed: {error}"); std::process::ExitCode::FAILURE}}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exp004_evidence_duplicates_and_partial_source_explicit_negative_counts() {
        let record: Record = serde_json::from_value(json!({"id":"x","source":"webred","language":"en","split":"train","text":"x",
            "relations":[{"subject":0,"object":1,"label":"webred:P1"},{"subject":0,"object":1,"label":"webred:P1"},
                {"subject":0,"object":1,"label":"webred:P2"},{"subject":1,"object":0,"label":"NO_RELATION"}]})).unwrap();
        assert_eq!(targets(&record), (3, 2));
    }
    #[test]
    fn exp004_rational_percentile_rule_scales_without_a_fixed_maximum() {
        let joint = BTreeMap::from([((100, 10, 10), 999), ((200, 100, 100), 1), ((5000, 5000, 5000), 1)]);
        let (numerator, denominator, count) = percentile_rule(&joint, 4096).unwrap();
        assert_eq!((numerator, denominator, count), (10, 100, 1000));
        assert_eq!(queries(100, numerator, denominator), 64);
        assert_eq!(queries(1000, numerator, denominator), 100);
        assert_eq!(queries(10000, numerator, denominator), 1000);
    }
}
