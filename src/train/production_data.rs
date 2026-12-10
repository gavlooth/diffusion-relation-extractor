//! Deterministic input for the prepared relation corpus using fixed-capacity CPU queues.
//!
//! Checkpoints describe committed records only. Speculative CPU work is discarded on restore,
//! then reproduced from byte/line offsets; thread scheduling never determines output order.
//! Opened training shards are freshly byte-hashed before saved positions are used; ordinary
//! inventory and ontology discovery retain their metadata-keyed cache.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use dre_relations::{GoldRelation, TokenSpan};
use dre_text::{ByteSpan, SentencePieceTokenizer, SourceText};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::OntologyConfig;
use crate::data::Record;
use crate::text::{TokenizedSource, raw_to_tokens};
use super::production_recovery::RecoveryJournal;

pub type Result<T, E = String> = std::result::Result<T, E>;
const SOURCES: [(&str, f64); 5] = [("sredfm", 0.35), ("redfm", 0.20), ("redocred", 0.20), ("klue", 0.15), ("webred", 0.10)];
const INVENTORY_CACHE_VERSION: u32 = 2;

#[derive(Debug, Clone)]
pub struct ProductionExample {
    pub record: Record,
    /// Native source task declaration, separate from document and calibration identities.
    pub output_schema: String,
    pub tokenized: TokenizedSource,
    pub entities: Vec<Vec<TokenSpan>>,
    /// Canonical model indices for every directed native assertion, including co-labels.
    /// Native strings and judgments remain in `record`, unchanged. Row/document are relocated by batching.
    pub gold: Vec<GoldRelation>,
    /// Complete distinct native triples; None is unknown, Some(empty) is trusted zero.
    pub trusted_facts: Option<Vec<[usize; 3]>>,
    pub candidate_pairs: Vec<(usize, usize)>,
    pub(crate) checked_negatives: Option<Arc<[[usize; 5]]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LoaderConfig {
    /// The `prepared/` directory, not the relation corpus parent.
    pub prepared_root: PathBuf,
    pub checked_root: PathBuf,
    /// dre-text tokenizer JSON config; production `models/tokenizer/*.json` or fixture config.
    pub tokenizer_config: PathBuf,
    pub max_tokens: usize,
    pub documents_per_batch: usize,
    /// Zero retains document-count batches. Otherwise whole documents fill this token ceiling.
    #[serde(default)]
    pub tokens_per_batch: usize,
    pub workers: usize,
    pub seed: u64,
    /// Whole-source-token budget; the final document is never truncated to fit it.
    pub training_tokens: u64,
    /// Repeat usable sources without a token or pass endpoint.
    #[serde(default)]
    pub train_indefinitely: bool,
    /// Durable allocation-recovery sidecar; known irreducible inputs are excluded like overlength inputs.
    #[serde(default)]
    pub allocation_recovery: Option<PathBuf>,
    /// Explicit record inventory and training/scoring partition; source names never grant trust.
    #[serde(default)]
    pub trusted_inventory: Option<PathBuf>,
    #[serde(default)]
    pub trusted_inventory_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Shard {
    pub path: PathBuf,
    pub source: String,
    pub language: String,
    pub records: u64,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardPosition {
    pub shard_index: usize,
    /// Number of consumed JSONL lines in the current pass.
    pub line_offset: u64,
    /// Byte offset of the next committed line (no record replay on restore).
    pub byte_offset: u64,
    pub completed_passes: u32,
    pub documents: u64,
    pub tokens: u64,
    pub exhausted: bool,
    /// Whether the current pass has produced any usable training document.
    pub pass_had_usable_data: bool,
    /// EOF has already contributed to completed_passes.
    pub pass_complete: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MixCount {
    pub documents: u64,
    pub tokens: u64,
    pub candidate_pairs: u64,
    pub multilabel_pairs: u64,
    pub multilabel_documents: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RealizedMix {
    /// Keys `source/language`; licence remains in each unchanged Record.
    pub strata: BTreeMap<String, MixCount>,
    /// Explicit reasons, rather than silently truncating or repairing annotations.
    pub skipped: BTreeMap<String, u64>,
    /// Canonical excluded record hashes and exposure counts, including text aliases.
    #[serde(default)]
    pub excluded_scoring_records: BTreeMap<String, u64>,
    /// Small fixtures/subsets can make the 15% language ceiling mathematically infeasible.
    pub language_cap_infeasible: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LoaderState {
    pub version: u32,
    pub config: LoaderConfig,
    pub labels: Vec<String>,
    #[serde(default)]
    pub trusted_inventory_sha256: Option<String>,
    pub shards: Vec<Shard>,
    pub positions: Vec<ShardPosition>,
    /// Explicit SplitMix64 state; not a non-serializable thread-local RNG.
    pub rng_state: u64,
    /// Includes source draws retained in the pending bucket.
    pub sampled_documents: u64,
    pub sampled_tokens: u64,
    pub realized: RealizedMix,
    /// Bucket members are immutable source references, not duplicated JSON/text/token arrays.
    pub pending: Vec<BufferedPosition>,
    pub next_sequence: u64,
    pub emitted_documents: u64,
    pub emitted_tokens: u64,
    #[serde(default)]
    pub allocation_recovery: RecoveryJournal,
}


#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BufferedPosition {
    pub shard_index: usize,
    pub byte_offset: u64,
    pub sequence: u64,
}

struct BufferedExample {
    position: BufferedPosition,
    example: ProductionExample,
}

struct Job {
    line: String,
    reply: mpsc::SyncSender<Result<Option<ProductionExample>>>,
}

struct TokenizerPool {
    sender: Option<mpsc::SyncSender<Job>>,
    handles: Vec<JoinHandle<()>>,
    trusted: Option<Arc<TrustedFactInventory>>,
}

impl TokenizerPool {
    fn new(config: &LoaderConfig, ontology: &OntologyConfig, split: TrustedFactSplit) -> Result<Self> {
        let labels: Arc<BTreeMap<String, usize>> = Arc::new(crate::schema_domain::native_label_indices(ontology)?);
        let trusted = config.trusted_inventory.as_deref().map(|path| TrustedFactInventory::load(path, ontology).map(Arc::new)).transpose()?;
        if config.trusted_inventory_sha256.as_deref() != trusted.as_ref().map(|inventory|inventory.sha256.as_str()) {
            return Err("trusted inventory differs from its caller-provided sha256".into());
        }
        // Load before spawning so tokenizer/config failures cannot leave half-initialized workers.
        let mut tokenizers = Vec::with_capacity(config.workers);
        for _ in 0..config.workers {
            tokenizers.push(SentencePieceTokenizer::load(&config.tokenizer_config).map_err(|e| e.to_string())?.0);
        }
        let (sender, receiver) = mpsc::sync_channel::<Job>(config.workers * 2);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::with_capacity(config.workers);
        for tokenizer in tokenizers {
            let receiver = Arc::clone(&receiver);
            let labels = Arc::clone(&labels);
            let trusted = trusted.clone();
            let max_tokens = config.max_tokens;
            handles.push(thread::spawn(move || loop {
                let job = match receiver.lock() {
                    Ok(receiver) => receiver.recv(),
                    Err(_) => return,
                };
                let Ok(job) = job else { return };
                let result = serde_json::from_str::<Record>(&job.line)
                    .map_err(|e| format!("invalid prepared record: {e}"))
                    .and_then(|record| prepare_example(record, &tokenizer, &labels, max_tokens))
                    .and_then(|mut example| {
                        if let (Some(inventory), Some(example)) = (&trusted, &mut example) { inventory.apply(example, split)?; }
                        Ok(example)
                    });
                // A dropped loader/restore abandons speculative output, not committed input.
                let _ = job.reply.send(result);
            }));
        }
        Ok(Self { sender: Some(sender), handles, trusted })
    }

    fn submit(&self, line: String) -> Result<mpsc::Receiver<Result<Option<ProductionExample>>>> {
        let (reply, receiver) = mpsc::sync_channel(1);
        self.sender.as_ref().ok_or("tokenizer pool closed")?.send(Job { line, reply }).map_err(|_| "tokenizer workers stopped")?;
        Ok(receiver)
    }
}

impl Drop for TokenizerPool {
    fn drop(&mut self) {
        self.sender.take();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Map annotations only through raw-byte tokenizer offsets. None means over encoder capacity.
pub fn prepare_example(
    record: Record,
    tokenizer: &SentencePieceTokenizer,
    labels: &BTreeMap<String, usize>,
    max_tokens: usize,
) -> Result<Option<ProductionExample>> {
    record.validate().map_err(|e| format!("{}: {e}", record.id))?;
    if !SOURCES.iter().any(|(source, _)| *source == record.source) {
        return Err(format!("unsupported annotation semantics: {}", record.source));
    }
    let output_schema = record.source.clone();
    let tokenized = TokenizedSource::new(tokenizer, SourceText::new(&record.text)).map_err(|e| e.to_string())?;
    if tokenized.len() > max_tokens {
        return Ok(None);
    }
    let map_span = |start, end| {
        let span = ByteSpan::new(start, end).map_err(|e| e.to_string())?;
        raw_to_tokens(tokenized.tokens(), span).ok_or_else(|| format!("{}: annotation [{start},{end}) has no tokenizer coverage", record.id))
    };
    let entities = record.entities.iter().map(|entity| entity.mentions.iter().map(|span| map_span(span.start, span.end)).collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
    let mut pairs = BTreeSet::new();
    let mut gold = Vec::new();
    for relation in &record.relations {
        pairs.insert((relation.subject, relation.object));
        let label = *labels.get(&relation.label).ok_or_else(|| format!("ontology lacks {}", relation.label))?;
        if relation.evidence.is_empty() {
            gold.push(GoldRelation { row: 0, document: 0, subject: relation.subject, object: relation.object, label, evidence: None });
        } else {
            // Do not merge disjoint evidence into a fabricated contiguous gold sentence.
            for span in &relation.evidence {
                gold.push(GoldRelation { row: 0, document: 0, subject: relation.subject, object: relation.object, label, evidence: Some(map_span(span.start, span.end)?) });
            }
        }
    }
    // Stable grouping also lets realized multi-label counts avoid a per-record map allocation.
    gold.sort_unstable_by_key(|gold| (gold.subject, gold.object, gold.label, gold.evidence.map(|span| (span.start, span.end))));
    // Distinct raw annotations can widen to the same token span after normalization.
    // Coalesce only identical mapped supervision; the original record remains unchanged.
    gold.dedup();
    // Preparation exposes released annotations only; manifest trust controls completeness.
    Ok(Some(ProductionExample { record, output_schema, tokenized, entities, gold, trusted_facts:None, candidate_pairs: pairs.into_iter().collect(), checked_negatives:None }))
}

fn children(path: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?.map(|entry| entry.map(|entry| entry.path()).map_err(|e| e.to_string())).collect::<Result<Vec<_>>>()?;
    paths.sort();
    Ok(paths)
}

pub(super) fn prepared_paths(root: &Path, split: &str) -> Result<Vec<(PathBuf, String, String)>> {
    let mut paths = Vec::new();
    for (source, _) in SOURCES {
        let source_root = root.join(source);
        if !source_root.is_dir() { continue; }
        for language_root in children(&source_root)? {
            if !language_root.is_dir() { continue; }
            let language = language_root.file_name().and_then(|s| s.to_str()).ok_or("non-UTF8 language directory")?.to_string();
            let path = language_root.join(format!("{split}.jsonl"));
            if path.is_file() { paths.push((path, source.into(), language)); }
        }
    }
    paths.sort();
    Ok(paths)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrustedFactSplit { Training, Scoring }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustedFactRecord {
    record_sha256: String, text_sha256: String, source: String, language: String, id: String,
    split: TrustedFactSplit, facts: Vec<(usize, usize, String)>,
    /// Original audited bytes bridge raw-line hashes and Rust's canonical float spelling.
    #[serde(default)]
    record_json: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrustedFactManifest {
    version: u32, inputs: BTreeMap<String, String>, records: Vec<TrustedFactRecord>,
}

struct TrustedFacts {
    text_sha256: String, source: String, language: String, id: String,
    split: TrustedFactSplit, facts: Vec<[usize; 3]>,
}

/// Hash-listed complete inventories in native entity units, not a source completeness rule.
/// Every scoring text is excluded from training, including other records aliasing that text.
pub struct TrustedFactInventory {
    pub sha256: String,
    records: BTreeMap<String, TrustedFacts>,
    scoring_texts: BTreeSet<String>,
}

impl TrustedFactInventory {
    pub fn load(path: &Path, ontology: &OntologyConfig) -> Result<Self> {
        let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let manifest: TrustedFactManifest = serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()))?;
        if manifest.version != 1 || manifest.inputs.is_empty() { return Err("unsupported trusted inventory or missing input provenance".into()); }
        let labels = crate::schema_domain::native_label_indices(ontology)?;
        let mut records = BTreeMap::new();
        let mut scoring_texts = BTreeSet::new();
        let mut training_texts = BTreeSet::new();
        for row in manifest.records {
            let valid_hash = |hash: &str| hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase());
            if !valid_hash(&row.record_sha256) || !valid_hash(&row.text_sha256)
                || !["redocred", "redfm", "sredfm"].contains(&row.source.as_str()) {
                return Err("invalid trusted inventory identity or unsupported completeness source".into());
            }
            let canonical_hash = if let Some(raw) = &row.record_json {
                if format!("{:x}",Sha256::digest(raw.as_bytes())) != row.record_sha256 { return Err("trusted original row hash differs".into()); }
                let record:Record = serde_json::from_str(raw).map_err(|error|format!("trusted original record: {error}"))?;
                if record.source != row.source || record.language != row.language || record.id != row.id
                    || format!("{:x}",Sha256::digest(record.text.as_bytes())) != row.text_sha256 {
                    return Err("trusted original row metadata differs".into());
                }
                record.sha256()
            } else {row.record_sha256.clone()};
            let prefix = format!("{}:", row.source);
            let mut native_facts = row.facts;
            native_facts.sort_unstable();
            native_facts.dedup();
            let native_count = native_facts.len();
            let mut facts = Vec::with_capacity(native_count);
            for (subject, object, label) in native_facts {
                if !label.starts_with(&prefix) { return Err(format!("invalid trusted native label {label}")); }
                let index = *labels.get(&label).ok_or_else(|| format!("ontology lacks trusted label {label}"))?;
                facts.push([subject,object,index]);
            }
            facts.sort_unstable();
            facts.dedup();
            if facts.len()!=native_count {return Err("distinct trusted native facts collapse under the model ontology".into());}
            match row.split {
                TrustedFactSplit::Training => { training_texts.insert(row.text_sha256.clone()); }
                TrustedFactSplit::Scoring => { scoring_texts.insert(row.text_sha256.clone()); }
            }
            if records.insert(canonical_hash, TrustedFacts {text_sha256:row.text_sha256, source:row.source,
                language:row.language, id:row.id, split:row.split, facts}).is_some() {
                return Err("duplicate hash in trusted inventory".into());
            }
        }
        if !training_texts.is_disjoint(&scoring_texts) { return Err("trusted training and scoring texts overlap".into()); }
        Ok(Self {sha256:format!("{:x}", Sha256::digest(&bytes)), records, scoring_texts})
    }

    pub fn excludes_training(&self, record: &Record) -> bool {
        self.scoring_texts.contains(&format!("{:x}", Sha256::digest(record.text.as_bytes())))
    }

    pub fn apply(&self, example: &mut ProductionExample, split: TrustedFactSplit) -> Result<()> {
        example.trusted_facts = None;
        let Some(row) = self.records.get(&example.record.sha256()) else { return Ok(()); };
        let record = &example.record;
        if row.source != record.source || row.language != record.language || row.id != record.id
            || row.text_sha256 != format!("{:x}", Sha256::digest(record.text.as_bytes())) {
            return Err("trusted inventory record metadata differs from its hash".into());
        }
        if row.split != split { return Ok(()); }
        if row.facts.iter().any(|fact| fact[0] >= example.entities.len() || fact[1] >= example.entities.len()) {
            return Err(format!("{}: trusted fact entity outside native inventory", record.id));
        }
        example.trusted_facts = Some(row.facts.clone());
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FileIdentity {
    path: PathBuf,
    bytes: u64,
    modified_seconds: u64,
    modified_nanos: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedContent {
    records: u64,
    labels: BTreeSet<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct InventoryCache {
    version: u32,
    files: Vec<(FileIdentity, String)>,
    by_checksum: BTreeMap<String, CachedContent>,
}

#[derive(Deserialize)]
struct LabelRecord<'a> {
    source: &'a str,
    #[serde(borrow)]
    relations: Vec<LabelOnly<'a>>,
}
#[derive(Deserialize)]
struct LabelOnly<'a> {
    label: String,
    #[serde(borrow)]
    metadata: Option<LabelMetadata<'a>>,
}
#[derive(Deserialize)]
struct LabelMetadata<'a> { candidate_label: Option<&'a str> }

fn file_identity(path: &Path) -> Result<FileIdentity> {
    let path = fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = fs::metadata(&path).map_err(|e| e.to_string())?;
    let modified = metadata.modified().map_err(|e| e.to_string())?.duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?;
    Ok(FileIdentity { path, bytes: metadata.len(), modified_seconds: modified.as_secs(), modified_nanos: modified.subsec_nanos() })
}

/// SHA-keyed content metadata, indexed by canonical path/size/mtime for immutable prepared files.
/// A changed file is rehashed/reparsed; tuning trials do not repeatedly scan 12M records.
fn cached_inventory(config: &LoaderConfig) -> Result<(Vec<Shard>, Vec<String>)> {
    let train = prepared_paths(&config.prepared_root, "train")?;
    let mut paths: Vec<_> = train.iter().map(|(path, _, _)| path.clone()).collect();
    paths.extend(validation_paths(config)?);
    paths.sort();
    paths.dedup();
    let root = fs::canonicalize(&config.prepared_root).map_err(|e| e.to_string())?;
    let mut key = Sha256::new();
    key.update(root.as_os_str().as_encoded_bytes());
    key.update([0]);
    key.update(config.checked_root.as_os_str().as_encoded_bytes());
    let cache_root = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache"))).ok_or("HOME or XDG_CACHE_HOME is required for the production inventory cache")?.join("dre/production-data");
    fs::create_dir_all(&cache_root).map_err(|e| format!("{}: {e}", cache_root.display()))?;
    let cache_path = cache_root.join(format!("{:x}.json", key.finalize()));
    let mut cache = match fs::read(&cache_path) {
        Ok(bytes) => serde_json::from_slice::<InventoryCache>(&bytes).map_err(|e| format!("{}: {e}", cache_path.display()))?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => InventoryCache::default(),
        Err(error) => return Err(error.to_string()),
    };
    if cache.version != INVENTORY_CACHE_VERSION { cache = InventoryCache::default(); }
    let mut files = Vec::with_capacity(paths.len());
    let mut labels = BTreeSet::new();
    let mut content_by_path = BTreeMap::new();
    let mut changed = cache.version != INVENTORY_CACHE_VERSION;
    for path in paths {
        let identity = file_identity(&path)?;
        let checksum = cache.files.iter().find(|(old, checksum)| old == &identity && cache.by_checksum.contains_key(checksum)).map(|(_, checksum)| checksum.clone());
        let checksum = if let Some(checksum) = checksum { checksum } else {
            changed = true;
            let mut hash = Sha256::new();
            let mut reader = BufReader::new(File::open(&path).map_err(|e| e.to_string())?);
            let mut line = String::new();
            let mut content = CachedContent { records: 0, labels: BTreeSet::new() };
            loop {
                line.clear();
                if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
                hash.update(line.as_bytes());
                let record: LabelRecord = serde_json::from_str(&line).map_err(|e| format!("{}: {e}", path.display()))?;
                content.records += 1;
                for relation in record.relations {
                    let rated_negative = record.source == "webred" && relation.label == "NO_RELATION";
                    content.labels.insert(relation.label);
                    if rated_negative {
                        if let Some(candidate) = relation.metadata.and_then(|metadata| metadata.candidate_label) {
                            content.labels.insert(candidate.to_owned());
                        }
                    }
                }
            }
            if file_identity(&path)? != identity { return Err(format!("shard changed during inventory: {}", path.display())); }
            let checksum = format!("{:x}", hash.finalize());
            cache.by_checksum.insert(checksum.clone(), content);
            checksum
        };
        let content = cache.by_checksum.get(&checksum).ok_or("missing checksum cache entry")?;
        labels.extend(content.labels.iter().cloned());
        content_by_path.insert(path, (identity.bytes, checksum.clone(), content.records));
        files.push((identity, checksum));
    }
    if changed || cache.files != files {
        cache.version = INVENTORY_CACHE_VERSION;
        cache.files = files;
        // Atomic publication: different processes never read a partially written cache.
        let temporary = cache_path.with_extension(format!("{}.part", std::process::id()));
        let bytes = serde_json::to_vec(&cache).map_err(|e| e.to_string())?;
        fs::write(&temporary, bytes).map_err(|e| e.to_string())?;
        fs::rename(&temporary, &cache_path).map_err(|e| e.to_string())?;
    }
    let mut shards = Vec::new();
    for (path, source, language) in train {
        let (bytes, sha256, records) = content_by_path.remove(&path).ok_or("missing training content inventory")?;
        if records > 0 { shards.push(Shard { path, source, language, records, bytes, sha256 }); }
    }
    labels.remove("NO_RELATION");
    Ok((shards, std::iter::once("NO_RELATION".into()).chain(labels).collect()))
}

fn validation_paths(config: &LoaderConfig) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<_> = prepared_paths(&config.prepared_root, "validation")?.into_iter().map(|(path, _, _)| path).collect();
    if config.checked_root.is_dir() {
        paths.extend(children(&config.checked_root)?.into_iter().filter(|path| path.extension().is_some_and(|extension| extension == "jsonl")));
    }
    paths.sort();
    Ok(paths)
}

fn check_config(config: &LoaderConfig) -> Result<()> {
    if config.workers == 0 || config.documents_per_batch == 0 || config.max_tokens == 0 || config.workers > usize::MAX / 2 || config.documents_per_batch > usize::MAX / 16 {
        return Err("workers, documents_per_batch and max_tokens must be positive and fit bounded channel/pool capacities".into());
    }
    Ok(())
}

struct Pending {
    byte_offset: u64,
    line_offset: u64,
    result: mpsc::Receiver<Result<Option<ProductionExample>>>,
}

type BatchMessage = Result<(Vec<ProductionExample>, LoaderState)>;

/// Background CPU producer with one ready batch, one in flight and a 16-batch bucket.
/// Only delivered batch snapshots become visible to the training/checkpoint caller.
pub struct Loader {
    state: LoaderState,
    core: Option<LoaderCore>,
    receiver: Option<mpsc::Receiver<BatchMessage>>,
    handle: Option<JoinHandle<()>>,
    cancelled: Option<Arc<AtomicBool>>,
    exhausted: bool,
    failure: Option<String>,
}

impl Loader {
    pub fn discover(config: &LoaderConfig) -> Result<Vec<String>> { LoaderCore::discover(config) }

    pub fn new(config: LoaderConfig, ontology: &OntologyConfig) -> Result<Self> {
        Ok(Self::from_core(LoaderCore::new(config, ontology)?))
    }

    pub fn restore(config: LoaderConfig, ontology: &OntologyConfig, state: LoaderState) -> Result<Self> {
        Ok(Self::from_core(LoaderCore::restore(config, ontology, state)?))
    }

    fn from_core(core: LoaderCore) -> Self {
        let state = core.snapshot();
        Self { state, core: Some(core), receiver: None, handle: None, cancelled: None, exhausted: false, failure: None }
    }

    pub fn snapshot(&self) -> LoaderState { self.state.clone() }
    pub fn realized_mix(&self) -> &RealizedMix { &self.state.realized }
    pub fn allocation_recovery(&self) -> &RecoveryJournal { &self.state.allocation_recovery }


    pub fn next_batch(&mut self) -> Result<Vec<ProductionExample>> {
        if let Some(error) = &self.failure { return Err(error.clone()); }
        if self.exhausted { return Ok(Vec::new()); }
        if self.receiver.is_none() {
            let mut core = self.core.take().ok_or("missing loader producer state")?;
            let cancelled = Arc::clone(&core.cancelled);
            let (sender, receiver) = mpsc::sync_channel(1);
            let handle = thread::spawn(move || loop {
                if core.cancelled.load(Ordering::Relaxed) { return; }
                let result = core.next_batch();
                let finished = match &result { Ok(batch) => batch.is_empty(), Err(_) => true };
                let message = result.map(|batch| (batch, core.snapshot()));
                if sender.send(message).is_err() || finished { return; }
            });
            self.receiver = Some(receiver);
            self.handle = Some(handle);
            self.cancelled = Some(cancelled);
        }
        let message = self.receiver.as_ref().ok_or("missing loader producer")?.recv().map_err(|_| "loader producer stopped before result")?;
        match message {
            Ok((batch, mut state)) => {
                self.exhausted = batch.is_empty();
                // Producer snapshots may predate an in-process training replan.
                state.allocation_recovery.merge(std::mem::take(&mut self.state.allocation_recovery))?;
                self.state = state;
                Ok(batch)
            }
            Err(error) => { self.failure = Some(error.clone()); Err(error) }
        }
    }

    fn stop_producer(&mut self) {
        if let Some(cancelled) = self.cancelled.take() { cancelled.store(true, Ordering::Relaxed); }
        self.receiver.take();
        if let Some(handle) = self.handle.take() { let _ = handle.join(); }
    }
}

impl Drop for Loader {
    fn drop(&mut self) { self.stop_producer(); }
}

struct LoaderCore {
    state: LoaderState,
    readers: Vec<BufReader<File>>,
    queues: Vec<VecDeque<Pending>>,
    pool: TokenizerPool,
    language_weights: Vec<f64>,
    failed: bool,
    bucket: Vec<BufferedExample>,
    cancelled: Arc<AtomicBool>,
}

impl LoaderCore {
    /// Streaming ontology discovery over train/native validation/checked diagnostics, never test.
    /// Call before model initialization; canonicalization occurs explicitly after discovery.
    fn discover(config: &LoaderConfig) -> Result<Vec<String>> {
        check_config(config)?;
        Ok(cached_inventory(config)?.1)
    }

    pub fn new(config: LoaderConfig, ontology: &OntologyConfig) -> Result<Self> {
        check_config(&config)?;
        let shards = cached_inventory(&config)?.0;
        if shards.is_empty() {
            return Err(if config.train_indefinitely { "no usable training data: no nonempty prepared training shards" } else { "no prepared training shards" }.into());
        }
        let positions = (0..shards.len()).map(|shard_index| ShardPosition { shard_index, ..Default::default() }).collect();
        let trusted_inventory_sha256 = config.trusted_inventory_sha256.clone();
        let state = LoaderState { version: 4, rng_state: config.seed, config, labels: ontology.labels.clone(), shards, positions,
            trusted_inventory_sha256, sampled_documents: 0, sampled_tokens: 0, realized: RealizedMix::default(), pending: Vec::new(),
            next_sequence: 0, emitted_documents: 0, emitted_tokens: 0, allocation_recovery: RecoveryJournal::default() };
        Self::restore_state(state, ontology)
    }

    pub fn restore(config: LoaderConfig, ontology: &OntologyConfig, state: LoaderState) -> Result<Self> {
        if config != state.config { return Err("loader configuration differs from checkpoint".into()); }
        Self::restore_state(state, ontology)
    }

    fn restore_state(mut state: LoaderState, ontology: &OntologyConfig) -> Result<Self> {
        check_config(&state.config)?;
        if state.version != 4 || state.labels != ontology.labels || state.positions.len() != state.shards.len() {
            return Err("incompatible loader checkpoint/ontology".into());
        }
        // The loader's positions are byte offsets into the exact shard files the checkpoint recorded.
        let changed = |path: &std::path::Path, what: String, bytes: u64, sha256: &str| format!(
            "prepared shard {} {what} since the checkpoint recorded it ({bytes} bytes, sha256 {sha256}); the loader resumes at byte \
            offsets into that exact file, so restore it (a copy with that sha256, or rerun the preparation that wrote it) \
            or start from a new conversion that records the current shards", path.display());
        let inventory = cached_inventory(&state.config)?.0;
        if inventory != state.shards {
            let recorded = state.shards.iter().zip(&inventory).find(|(recorded, current)| recorded != current).map(|(recorded, _)| recorded)
                .or_else(|| state.shards.get(inventory.len())).or_else(|| state.shards.last());
            return Err(match recorded {
                Some(shard) => changed(&shard.path, "is missing or changed".into(), shard.bytes, &shard.sha256),
                None => format!("the prepared root now has {} shards where the checkpoint recorded none; start from a new conversion", inventory.len()),
            });
        }
        let recovered = RecoveryJournal::read(state.config.allocation_recovery.as_deref())?;
        state.allocation_recovery.merge(recovered)?;
        if !state.allocation_recovery.skipped_documents.is_empty() {
            return Err(format!(
                "refusing to silently drop {} document(s) recorded in allocation_recovery.skipped_documents; fix the OOM cause and clear skipped_documents before resuming",
                state.allocation_recovery.skipped_documents.len()
            ));
        }
        // `cached_inventory` above already verified every shard's (canonical path, size, mtime) -> sha256
        // against `state.shards`, avoiding a redundant single-threaded multi-GB re-hash on restart.
        let mut readers = Vec::new();
        for (i, (shard, position)) in state.shards.iter().zip(&state.positions).enumerate() {
            if position.shard_index != i || position.byte_offset > shard.bytes || position.line_offset > shard.records {
                return Err("invalid committed shard position".into());
            }
            let file = File::open(&shard.path).map_err(|e| format!("{}: {e}", shard.path.display()))?;
            let length = file.metadata().map_err(|e| e.to_string())?.len();
            if length != shard.bytes { return Err(changed(&shard.path, format!("now has {length} bytes"), shard.bytes, &shard.sha256)); }
            readers.push(BufReader::new(file));
        }
        let mut language_weights = vec![0.0; state.shards.len()];
        for (source, _) in SOURCES {
            let indices: Vec<_> = state.shards.iter().enumerate().filter(|(_, shard)| shard.source == source).map(|(i, _)| i).collect();
            if indices.is_empty() { continue; }
            let capacities: Vec<_> = indices.iter().map(|&i| state.shards[i].records as f64).collect();
            let silver = source == "sredfm";
            let capped = silver && indices.len() >= 7;
            if silver && !capped { state.realized.language_cap_infeasible = true; }
            let weights = temperature_weights(&capacities, if capped { 0.15 } else { 1.0 });
            for (j, &index) in indices.iter().enumerate() {
                language_weights[index] = weights[j];
            }
        }
        let queues = (0..state.shards.len()).map(|_| VecDeque::new()).collect();
        let pool = TokenizerPool::new(&state.config, ontology, TrustedFactSplit::Training)?;
        if state.trusted_inventory_sha256.as_deref() != pool.trusted.as_ref().map(|inventory| inventory.sha256.as_str()) {
            return Err("trusted inventory differs from checkpoint".into());
        }
        let mut bucket = Vec::with_capacity(state.config.documents_per_batch * 16);
        let mut replies = VecDeque::new();
        for position in std::mem::take(&mut state.pending) {
            let reader = readers.get_mut(position.shard_index).ok_or("bucket shard outside inventory")?;
            reader.seek(SeekFrom::Start(position.byte_offset)).map_err(|e| e.to_string())?;
            let mut line = String::new();
            if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 { return Err("bucket reference past shard EOF".into()); }
            replies.push_back((position, pool.submit(line)?));
            if replies.len() >= state.config.workers * 2 {
                let (position, reply) = replies.pop_front().expect("nonempty restore window");
                let example = reply.recv().map_err(|_| "bucket restore worker stopped")??.ok_or("buffered document became overlong")?;
                bucket.push(BufferedExample { position, example });
            }
        }
        for (position, reply) in replies {
            let example = reply.recv().map_err(|_| "bucket restore worker stopped")??.ok_or("buffered document became overlong")?;
            bucket.push(BufferedExample { position, example });
        }
        // Pending records use the verified handles too; return each to its committed cursor.
        for (reader, position) in readers.iter_mut().zip(&state.positions) {
            reader.seek(SeekFrom::Start(position.byte_offset)).map_err(|e| e.to_string())?;
        }
        if pool.trusted.is_some() {
            let mut retained = Vec::with_capacity(bucket.len());
            for item in bucket {
                if !record_partition_skip(&mut state,&item.example,pool.trusted.as_deref()) {
                    retained.push(item);
                    continue;
                }
                let tokens = item.example.tokenized.len() as u64;
                state.sampled_documents = state.sampled_documents.checked_sub(1).ok_or("invalid pending document count")?;
                state.sampled_tokens = state.sampled_tokens.checked_sub(tokens).ok_or("invalid pending token count")?;
                let position = &mut state.positions[item.position.shard_index];
                position.documents = position.documents.checked_sub(1).ok_or("invalid pending shard document count")?;
                position.tokens = position.tokens.checked_sub(tokens).ok_or("invalid pending shard token count")?;
            }
            bucket = retained;
        }
        Ok(Self { state, readers, queues, pool, language_weights, failed: false, bucket, cancelled: Arc::new(AtomicBool::new(false)) })
    }

    fn snapshot(&self) -> LoaderState {
        let mut state = self.state.clone();
        state.pending = self.bucket.iter().map(|item| item.position.clone()).collect();
        state
    }

    /// Draw from the one current source mixture; preserve committed pending draws on resume.
    fn next_batch(&mut self) -> Result<Vec<ProductionExample>> {
        if self.failed { return Err("loader stopped after previous input error".into()); }
        let capacity = (self.state.config.documents_per_batch * 16).max(self.state.config.tokens_per_batch / 16);
        // A deliberate batching restart can lower the target below the saved pool size.
        // Preserve those committed draws and drain them before replenishing the pool.
        let sampled = self.draw_samples(capacity.saturating_sub(self.bucket.len()));
        let sampled = match sampled {
            Ok(sampled) => sampled,
            Err(error) => { self.failed = true; return Err(error); }
        };
        self.bucket.extend(sampled);
        let Some(anchor) = self.bucket.iter().min_by_key(|item| item.position.sequence) else { return Ok(Vec::new()); };
        let length = anchor.example.tokenized.len().div_ceil(64);
        let candidates = anchor.example.candidate_pairs.len().div_ceil(16);
        // Anchor the oldest draw so a short-document tail cannot starve long documents.
        self.bucket.sort_unstable_by_key(|item| (
            item.example.tokenized.len().div_ceil(64).abs_diff(length),
            item.example.candidate_pairs.len().div_ceil(16).abs_diff(candidates),
            item.position.sequence,
        ));
        let count = if self.state.config.tokens_per_batch == 0 {
            self.state.config.documents_per_batch.min(self.bucket.len())
        } else {
            let mut tokens = 0usize;
            let mut count = 0;
            for item in &self.bucket {
                let length = item.example.tokenized.len();
                if count > 0 && length > self.state.config.tokens_per_batch.saturating_sub(tokens) { break; }
                tokens += length;
                count += 1;
                if tokens >= self.state.config.tokens_per_batch { break; }
            }
            count
        };
        let mut batch = Vec::with_capacity(count);
        for item in self.bucket.drain(..count) {
            let example = item.example;
            let tokens = example.tokenized.len() as u64;
            self.state.emitted_documents += 1;
            self.state.emitted_tokens += tokens;
            let key = format!("{}/{}", example.record.source, example.record.language);
            let count = self.state.realized.strata.entry(key).or_default();
            count.documents += 1;
            count.tokens += tokens;
            count.candidate_pairs += example.candidate_pairs.len() as u64;
            let mut last_pair = None;
            let mut first_label = 0;
            let mut pair_is_multi = false;
            for gold in &example.gold {
                let pair = (gold.subject, gold.object);
                if last_pair != Some(pair) {
                    last_pair = Some(pair);
                    first_label = gold.label;
                    pair_is_multi = false;
                } else if gold.label != first_label && !pair_is_multi {
                    count.multilabel_pairs += 1;
                    pair_is_multi = true;
                }
            }
            count.multilabel_documents += u64::from(example.gold.windows(2).any(|pair| (pair[0].subject, pair[0].object) == (pair[1].subject, pair[1].object) && pair[0].label != pair[1].label));
            batch.push(example);
        }
        Ok(batch)
    }

    fn draw_samples(&mut self, limit: usize) -> Result<Vec<BufferedExample>> {
        let mut batch = Vec::with_capacity(limit);
        while batch.len() < limit {
            if self.cancelled.load(Ordering::Relaxed) { return Err("loader producer cancelled".into()); }
            if !self.state.config.train_indefinitely && self.state.sampled_tokens >= self.state.config.training_tokens { break; }
            let Some(index) = self.select_shard() else {
                if self.state.config.train_indefinitely {
                    return Err("no usable training data: every shard completed a full pass without usable documents".into());
                }
                break;
            };
            if self.queues[index].is_empty() { self.prefetch(index)?; }
            let Some(pending) = self.queues[index].pop_front() else {
                let indefinite = self.state.config.train_indefinitely;
                let position = &mut self.state.positions[index];
                if !position.pass_complete {
                    position.completed_passes = position.completed_passes.saturating_add(1);
                    position.pass_complete = true;
                    if indefinite && !position.pass_had_usable_data {
                        position.exhausted = true;
                    }
                }
                let max_passes = if self.state.shards[index].source == "sredfm" { 1 } else { 20 };
                if !indefinite && position.completed_passes >= max_passes {
                    position.exhausted = true;
                }
                if !position.exhausted {
                    position.line_offset = 0;
                    position.byte_offset = 0;
                    position.pass_had_usable_data = false;
                    position.pass_complete = false;
                    self.readers[index].seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
                }
                continue;
            };
            let example = pending.result.recv().map_err(|_| "tokenizer worker stopped before ordered result")??;
            let position = &mut self.state.positions[index];
            let start_byte = position.byte_offset;
            position.byte_offset = pending.byte_offset;
            position.line_offset = pending.line_offset;
            let Some(example) = example else {
                *self.state.realized.skipped.entry("over_encoder_max_tokens".into()).or_default() += 1;
                continue;
            };
            if example.record.source != self.state.shards[index].source || example.record.language != self.state.shards[index].language || example.record.split != "train" {
                return Err("record source/language/split does not match training shard".into());
            }
            if record_partition_skip(&mut self.state,&example,self.pool.trusted.as_deref()) {
                continue;
            }
            if example.candidate_pairs.is_empty() && example.trusted_facts.is_none() {
                *self.state.realized.skipped.entry("no_annotated_candidates_unknown_not_negative".into()).or_default() += 1;
                continue;
            }
            let tokens = example.tokenized.len() as u64;
            self.state.positions[index].documents += 1;
            self.state.positions[index].tokens += tokens;
            self.state.positions[index].pass_had_usable_data = true;
            self.state.sampled_documents += 1;
            self.state.sampled_tokens += tokens;
            let position = BufferedPosition { shard_index: index, byte_offset: start_byte, sequence: self.state.next_sequence };
            self.state.next_sequence += 1;
            batch.push(BufferedExample { position, example });
        }
        Ok(batch)
    }

    fn prefetch(&mut self, index: usize) -> Result<()> {
        let reader = &mut self.readers[index];
        let mut offset = self.state.positions[index].byte_offset;
        let mut line_offset = self.state.positions[index].line_offset;
        for _ in 0..self.state.config.workers * 2 {
            let mut line = String::new();
            let bytes = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if bytes == 0 { break; }
            offset += bytes as u64;
            line_offset += 1;
            let result = self.pool.submit(line)?;
            self.queues[index].push_back(Pending { byte_offset: offset, line_offset, result });
        }
        Ok(())
    }

    fn active(&self, i: usize) -> bool { !self.state.positions[i].exhausted }

    fn select_shard(&mut self) -> Option<usize> {
        let has_source = |source: &str| self.state.shards.iter().enumerate().any(|(i, shard)| shard.source == source && self.active(i));
        let missing: f64 = if self.state.config.train_indefinitely {
            0.0
        } else {
            SOURCES.iter().filter(|(source, _)| *source != "sredfm" && !has_source(source)).map(|(source, weight)| {
                let spent: u64 = self.state.positions.iter().zip(&self.state.shards)
                    .filter(|(_, shard)| shard.source == *source).map(|(position, _)| position.tokens).sum();
                (weight - spent as f64 / self.state.config.training_tokens as f64).max(0.0)
            }).sum()
        };
        let mut best = f64::INFINITY;
        let mut selected = None;
        for (source, weight) in SOURCES {
            if !has_source(source) { continue; }
            let tokens: u64 = self.state.positions.iter().zip(&self.state.shards)
                .filter(|(_, shard)| shard.source == source).map(|(position, _)| position.tokens).sum();
            let score = tokens as f64 / (weight + if source == "sredfm" { missing } else { 0.0 });
            if score < best { best = score; selected = Some(source); }
        }
        let source = selected?;
        self.state.rng_state = self.state.rng_state.wrapping_add(0x9e3779b97f4a7c15);
        let mut selected = None;
        let mut best = (f64::INFINITY, u64::MAX);
        for (index, shard) in self.state.shards.iter().enumerate() {
            if shard.source != source || !self.active(index) { continue; }
            let weight = self.language_weights[index];
            let score = (self.state.positions[index].documents as f64 / weight, mix64(self.state.rng_state ^ index as u64));
            if score < best { best = score; selected = Some(index); }
        }
        selected
    }
}

fn record_partition_skip(state:&mut LoaderState,example:&ProductionExample,inventory:Option<&TrustedFactInventory>)->bool {
    if !inventory.is_some_and(|inventory|inventory.excludes_training(&example.record)) {return false;}
    *state.realized.skipped.entry("held_out_trusted_scoring_text".into()).or_default() += 1;
    *state.realized.excluded_scoring_records.entry(example.record.sha256()).or_default() += 1;
    true
}

/// Water filling at n^0.3, retaining the current source-specific language ceiling.
fn temperature_weights(capacities: &[f64], cap: f64) -> Vec<f64> {
    let mut quotas = vec![0.0; capacities.len()];
    let mut active: Vec<_> = (0..capacities.len()).collect();
    let mut remaining = 1.0;
    while !active.is_empty() && remaining > 1e-9 {
        let weight: f64 = active.iter().map(|&i| capacities[i].powf(0.3)).sum();
        let available = remaining;
        let mut saturated = Vec::new();
        for &i in &active {
            let limit = cap;
            let proposed = available * capacities[i].powf(0.3) / weight;
            if proposed >= limit {
                quotas[i] = limit;
                remaining -= limit;
                saturated.push(i);
            }
        }
        if saturated.is_empty() {
            for &i in &active { quotas[i] = remaining * capacities[i].powf(0.3) / weight; }
            break;
        }
        active.retain(|i| !saturated.contains(i));
    }
    quotas
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn validation_rank(seed: u64, record: &Record) -> u64 {
    let mut hash = 0xcbf29ce484222325u64 ^ seed;
    for field in ["dre-fixed-validation-v1", &record.source, &record.language, &record.id] {
        for byte in field.bytes().chain(std::iter::once(0)) { hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3); }
    }
    mix64(hash)
}

#[derive(Debug, Default)]
pub struct ValidationSet {
    pub examples: Vec<ProductionExample>,
    pub skipped: BTreeMap<String, u64>,
}

/// Where one training document's line starts in its shard, and its record id.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocumentPlace {
    pub path: PathBuf,
    pub byte_offset: u64,
    pub id: String,
}

/// One training document and the sizes that drive an update's time and memory.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DocumentSize {
    #[serde(flatten)]
    pub place: DocumentPlace,
    pub tokens: usize,
    /// Distinct labelled (subject, object, label) triples.
    pub facts: usize,
    pub candidate_pairs: usize,
    /// No trusted complete inventory: the document is partly labelled (H173).
    pub partial: bool,
}

/// Documents of one shard the loader never draws, by reason.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScanSkips {
    pub over_encoder_max_tokens: u64,
    pub held_out_trusted_scoring_text: u64,
    pub no_annotated_candidates: u64,
}

/// The loader's training shards (the inventory `Loader::new` draws from).
pub fn training_shards(config: &LoaderConfig) -> Result<Vec<Shard>> {
    check_config(config)?;
    Ok(cached_inventory(config)?.0)
}

/// Every document of one training shard the loader can draw, in shard order: the loader's own pool,
/// tokenizer, length limit and filters (allocation-recovery exclusions aside, which a scan must not
/// apply). Returns the documents the filters drop, by reason.
pub fn scan_shard(config: &LoaderConfig, ontology: &OntologyConfig, path: &Path, mut visit: impl FnMut(DocumentSize)) -> Result<ScanSkips> {
    let no_relation=ontology.no_relation_index().ok_or("training scan requires NO_RELATION")?;
    let pool = TokenizerPool::new(config, ontology, TrustedFactSplit::Training)?;
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut skips = ScanSkips::default();
    let mut replies = VecDeque::new();
    let mut take = |(byte_offset, reply): (u64, mpsc::Receiver<Result<Option<ProductionExample>>>), skips: &mut ScanSkips| -> Result<()> {
        let Some(example) = reply.recv().map_err(|_| "tokenizer worker stopped before its result")?? else {
            skips.over_encoder_max_tokens += 1;
            return Ok(());
        };
        if example.record.split != "train" { return Err(format!("{}: record {} is not a training record", path.display(), example.record.id)); }
        if pool.trusted.as_deref().is_some_and(|inventory| inventory.excludes_training(&example.record)) {
            skips.held_out_trusted_scoring_text += 1;
        } else if example.candidate_pairs.is_empty() && example.trusted_facts.is_none() {
            skips.no_annotated_candidates += 1;
        } else {
            let facts = positive_fact_count(&example.gold,no_relation);
            visit(DocumentSize { place: DocumentPlace { path: path.to_owned(), byte_offset, id: example.record.id },
                tokens: example.tokenized.len(), facts, candidate_pairs: example.candidate_pairs.len(), partial: example.trusted_facts.is_none() });
        }
        Ok(())
    };
    let mut byte_offset = 0;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|e| format!("{}: {e}", path.display()))?;
        if read == 0 { break; }
        replies.push_back((byte_offset, pool.submit(line)?));
        byte_offset += read as u64;
        if replies.len() >= config.workers * 4 { take(replies.pop_front().expect("nonempty window"), &mut skips)?; }
    }
    for reply in replies { take(reply, &mut skips)?; }
    Ok(skips)
}

fn positive_fact_count(gold:&[GoldRelation],no_relation:usize)->usize {
    gold.chunk_by(|a,b|(a.subject,a.object,a.label)==(b.subject,b.object,b.label))
        .filter(|rows|rows[0].label!=no_relation).count()
}

#[cfg(test)]
#[test]
fn wave4b_scan_shard_excludes_no_relation_and_counts_colabels_once() {
    let gold=|subject,object,label,evidence|GoldRelation{row:0,document:0,subject,object,label,evidence};
    let rows=[
        gold(0,1,0,None),
        gold(0,1,1,None),
        gold(0,1,1,Some(TokenSpan::new(0,1))),
        gold(0,1,2,None),
        gold(1,0,1,None),
        gold(1,2,0,None),
    ];
    assert_eq!(positive_fact_count(&rows,0),3);
    assert_eq!(positive_fact_count(&rows[..1],0),0);
}

/// The listed documents, in list order, read from their shards and prepared by the loader's own pool.
pub fn read_documents(config: &LoaderConfig, ontology: &OntologyConfig, places: &[DocumentPlace]) -> Result<Vec<ProductionExample>> {
    let pool = TokenizerPool::new(config, ontology, TrustedFactSplit::Training)?;
    let replies = places.iter().map(|place| {
        let mut reader = BufReader::new(File::open(&place.path).map_err(|e| format!("{}: {e}", place.path.display()))?);
        reader.seek(SeekFrom::Start(place.byte_offset)).map_err(|e| e.to_string())?;
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 { return Err(format!("{}: no line at byte {}", place.path.display(), place.byte_offset)); }
        pool.submit(line)
    }).collect::<Result<Vec<_>>>()?;
    places.iter().zip(replies).map(|(place, reply)| {
        let example = reply.recv().map_err(|_| "tokenizer worker stopped before its result")??
            .ok_or_else(|| format!("{} is over the encoder's token limit", place.id))?;
        if example.record.id != place.id { return Err(format!("{} byte {}: record {} is not {}", place.path.display(), place.byte_offset, example.record.id, place.id)); }
        Ok(example)
    }).collect()
}

/// Exact ordered record identity used by native training resume. Callers choose
/// the cohort/order explicitly; checked rows may identify a run without being evaluated.
pub fn validation_identity<'a>(examples:impl IntoIterator<Item=&'a ProductionExample>)->Result<String> {
    let records=examples.into_iter().map(|example|&example.record).collect::<Vec<_>>();
    Ok(dre_text::source::sha256_hex(&dre_text::source::sha256(
        &serde_json::to_vec(&records).map_err(|error|error.to_string())?)))
}

/// Fixed bottom-hash subset *per native validation or checked-language shard*, independent of
/// line ordering and training RNG. Tests are deliberately never opened. `per_shard == 0` is empty.
pub fn fixed_validation(config: &LoaderConfig, ontology: &OntologyConfig, per_shard: usize) -> Result<ValidationSet> {
    fixed_validation_impl(config, ontology, per_shard, true)
}

/// Native validation only: checked diagnostics and test paths are never opened.
/// Every parsed row must carry `split: validation`, even if it is not selected by the sample.
pub fn fixed_native_validation(config: &LoaderConfig, ontology: &OntologyConfig, per_shard: usize) -> Result<ValidationSet> {
    fixed_validation_impl(config, ontology, per_shard, false)
}

fn fixed_validation_impl(config: &LoaderConfig, ontology: &OntologyConfig, per_shard: usize, include_checked: bool) -> Result<ValidationSet> {
    check_config(config)?;
    if per_shard == 0 { return Ok(ValidationSet::default()); }
    let pool = TokenizerPool::new(config, ontology, TrustedFactSplit::Scoring)?;
    let mut examples = Vec::new();
    let mut skipped = BTreeMap::new();
    let paths = if include_checked { validation_paths(config)? }
        else { prepared_paths(&config.prepared_root, "validation")?.into_iter().map(|(path, _, _)| path).collect() };
    for path in paths {
        let checked = include_checked && path.parent() == Some(config.checked_root.as_path());
        let mut heap = BinaryHeap::new();
        let mut reader = BufReader::new(File::open(&path).map_err(|e| e.to_string())?);
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
            let record: Record = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if !checked && record.split != "validation" { return Err("non-validation record in native validation shard".into()); }
            let key = (validation_rank(config.seed, &record), record.id.clone(), line.clone());
            if heap.len() < per_shard { heap.push(key); }
            else if heap.peek().is_some_and(|largest| &key < largest) { heap.pop(); heap.push(key); }
        }
        let mut pending = VecDeque::new();
        for (_, _, line) in heap.into_sorted_vec() {
            pending.push_back(pool.submit(line)?);
            if pending.len() >= config.workers * 2 {
                match pending.pop_front().expect("nonempty pending").recv().map_err(|_| "validation tokenizer stopped")?? {
                    Some(example) => examples.push(example),
                    None => *skipped.entry("over_encoder_max_tokens".into()).or_default() += 1,
                }
            }
        }
        for result in pending {
            match result.recv().map_err(|_| "validation tokenizer stopped")?? {
                Some(example) => examples.push(example),
                None => *skipped.entry("over_encoder_max_tokens".into()).or_default() += 1,
            }
        }
    }
    Ok(ValidationSet { examples, skipped })
}

/// Native-test sampling is explicit and isolated from every training/validation loader.
/// Rank canonical records before tokenization; overlength rows are not replaced.
#[derive(Debug)]
pub struct NativeTestShard {
    pub path: PathBuf,
    pub source: String,
    pub language: String,
    pub selected_hashes: Vec<String>,
    pub examples: Vec<ProductionExample>,
}

pub fn fixed_native_test(config: &LoaderConfig, ontology: &OntologyConfig, per_shard: usize) -> Result<Vec<NativeTestShard>> {
    check_config(config)?;
    if per_shard == 0 { return Err("test sample per shard must be positive".into()); }
    let (tokenizer, _) = SentencePieceTokenizer::load(&config.tokenizer_config).map_err(|e| format!("{e:?}"))?;
    let labels = crate::schema_domain::native_label_indices(ontology)?;
    let trusted = config.trusted_inventory.as_deref().map(|path| TrustedFactInventory::load(path, ontology)).transpose()?;
    if config.trusted_inventory_sha256.as_deref()!=trusted.as_ref().map(|inventory|inventory.sha256.as_str()) {
        return Err("trusted inventory differs from its caller-provided sha256".into());
    }
    let mut shards = Vec::new();
    for (path, source, language) in prepared_paths(&config.prepared_root, "test")? {
        let mut ranked = BTreeMap::new();
        for line in BufReader::new(File::open(&path).map_err(|e| e.to_string())?).lines() {
            let line = line.map_err(|e| e.to_string())?;
            let record: Record = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if record.split != "test" || record.source != source || record.language != language {
                return Err("native test shard metadata differs from its source/language/test path".into());
            }
            let hash = record.sha256();
            if ranked.contains_key(&hash) { continue; }
            if ranked.len() < per_shard || ranked.last_key_value().is_some_and(|(largest, _)| &hash < largest) {
                ranked.insert(hash, line);
                if ranked.len() > per_shard { ranked.pop_last(); }
            }
        }
        let mut selected_hashes = Vec::new();
        let mut examples = Vec::new();
        for (hash, line) in ranked {
            selected_hashes.push(hash);
            let record = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if let Some(mut example) = prepare_example(record, &tokenizer, &labels, config.max_tokens)? {
                if let Some(inventory) = &trusted { inventory.apply(&mut example, TrustedFactSplit::Scoring)?; }
                examples.push(example);
            }
        }
        shards.push(NativeTestShard {path, source, language, selected_hashes, examples});
    }
    if shards.is_empty() { return Err("no native test shards found".into()); }
    Ok(shards)
}
