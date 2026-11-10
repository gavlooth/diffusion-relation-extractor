//! Export frozen final-encoder features of gold entities for the body probe.
//!
//! Only the source encoder runs, exactly as extraction prepares a source: NFC view, SentencePiece tokens with
//! raw byte offsets, one document per row, and the same `config.encoder.max_tokens` refusal (src/extract.rs:267-276).
//! Each gold entity's row is the mean of `h_final` over the union of tokens that overlap any of its mentions.
//! A token overlaps a mention `[start,end)` when its raw bytes `[a,b)` satisfy `a<end && b>start`; an empty
//! byte-fallback piece at `a` counts when `start<=a<end` (dre_relations::plan::raw_covers_to_tokens, the map
//! extraction uses for supplied mentions through src/text.rs:raw_to_tokens).
//!
//! Output: `PREFIX.f32` holds little-endian f32 rows of width `config.encoder.backbone.d_model`, entities in
//! document order; `PREFIX.json` lists documents, entity rows, mention spans and gold relations.
use burn::prelude::*;
use diffusion_relation_extractor::{data::Record, load_bundle, text::TokenizedSource};
use diffusion_relation_extractor::train::checkpoint_bundle::{WEIGHTS_FILE, checksum};
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::plan::raw_covers_to_tokens;
use dre_text::SourceText;
use dre_text::source::{sha256, sha256_hex};
use serde::Serialize;
use std::{collections::{BTreeMap, BTreeSet}, env, fs, io::{BufWriter, Write}, path::PathBuf, process::ExitCode, time::Instant};

#[derive(Serialize)]
struct MentionSpan { start: usize, end: usize }
#[derive(Serialize)]
struct EntityRow { id: usize, row: usize, entity_type: String, tokens: usize, mentions: Vec<MentionSpan> }
#[derive(Serialize)]
struct GoldRelation { subject: usize, object: usize, label: String }
#[derive(Serialize)]
struct DocumentRows {
    source: String, language: String, id: String, split: String, record_sha256: String, token_count: usize,
    entities: Vec<EntityRow>, relations: Vec<GoldRelation>,
}
#[derive(Serialize)]
struct SkippedDocument { source: String, language: String, id: String, record_sha256: String, reason: &'static str, token_count: usize }
#[derive(Serialize, Default)]
struct Counts { records: usize, skipped_by_option: usize, exported: usize, too_long: usize, empty_source: usize, mention_without_token: usize }
#[derive(Serialize)]
struct Output {
    format: &'static str, hidden: usize, rows: usize, max_tokens: usize, pooling: &'static str,
    model_sha256: String, bundle_manifest_sha256: String, exporter_sha256: String,
    records_path: String, records_sha256: String, skip_documents: usize, max_documents: Option<usize>,
    counts: Counts, elapsed_seconds: f64, skipped: Vec<SkippedDocument>, documents: Vec<DocumentRows>,
}
const POOLING: &str = "mean of final encoder hidden states (h_final) over the union of tokens overlapping any mention; \
    token [a,b) overlaps mention [s,e) when a<e && b>s, empty byte-fallback piece at a when s<=a<e (raw_covers_to_tokens)";

struct Options { bundle: PathBuf, records: PathBuf, output: PathBuf, max_documents: Option<usize>, skip_documents: usize }
fn parse() -> Result<Options, String> {
    let mut values = BTreeMap::new();
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or_else(|| format!("{key} needs a value"))?;
        if !matches!(key.as_str(), "--bundle" | "--records" | "--output" | "--max-documents" | "--skip-documents") {
            return Err(format!("unknown option {key}"));
        }
        if values.insert(key.clone(), value).is_some() { return Err(format!("duplicate option {key}")); }
    }
    let required = |key: &str| values.get(key).map(PathBuf::from).ok_or_else(|| format!("{key} is required"));
    let count = |key: &str| values.get(key).map(|value| value.parse::<usize>().map_err(|e| format!("{key}: {e}"))).transpose();
    Ok(Options { bundle: required("--bundle")?, records: required("--records")?, output: required("--output")?,
        max_documents: count("--max-documents")?, skip_documents: count("--skip-documents")?.unwrap_or(0) })
}

/// Sorted token indices overlapping any mention, or `None` when some mention reaches no token.
fn entity_tokens(offsets: &[(usize, usize)], mentions: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut tokens = BTreeSet::new();
    for &(start, end) in mentions {
        let span = raw_covers_to_tokens(offsets.iter().copied(), start, end)?;
        tokens.extend(span.start..span.end);
    }
    Some(tokens.into_iter().collect())
}

/// Mean of `hidden` rows (row-major `[tokens, width]`) at `tokens`, appended to `output`.
fn mean_rows(hidden: &[f32], width: usize, tokens: &[usize], output: &mut Vec<f32>) {
    let start = output.len();
    output.resize(start + width, 0.0);
    let row = &mut output[start..];
    for &token in tokens {
        for (sum, value) in row.iter_mut().zip(&hidden[token * width..(token + 1) * width]) { *sum += value; }
    }
    let scale = 1.0 / tokens.len() as f32;
    for value in row { *value *= scale; }
}

fn execute(options: Options) -> Result<(), String> {
    let started = Instant::now();
    let features_path = PathBuf::from(format!("{}.f32", options.output.display()));
    let metadata_path = PathBuf::from(format!("{}.json", options.output.display()));
    for path in [&features_path, &metadata_path] {
        if fs::symlink_metadata(path).is_ok() { return Err(format!("{} already exists; refusing to replace it", path.display())); }
    }
    let input_bytes = fs::read(&options.records).map_err(|e| format!("{}: {e}", options.records.display()))?;
    let records_path = fs::canonicalize(&options.records).map_err(|e| format!("{}: {e}", options.records.display()))?;
    let bundle_path = fs::canonicalize(&options.bundle).map_err(|e| format!("{}: {e}", options.bundle.display()))?;
    let device = dre_core::gpu_device();
    let bundle = load_bundle(&bundle_path, &device).map_err(|e| e.to_string())?;
    let model = bundle.model.valid();
    let tokenizer = bundle.tokenizer;
    let max_tokens = bundle.config.encoder.max_tokens;
    let hidden = bundle.config.encoder.backbone.d_model;
    let model_sha256 = bundle.manifest.files.iter().find(|file| file.file == WEIGHTS_FILE)
        .map(|file| file.sha256.clone()).ok_or("bundle manifest has no model.bpk entry")?;
    let manifest_bytes = fs::read(bundle_path.join("manifest.json")).map_err(|e| e.to_string())?;
    let exporter_sha256 = checksum(&env::current_exe().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    if let Some(parent) = options.output.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut features = BufWriter::new(fs::OpenOptions::new().write(true).create_new(true).open(&features_path)
        .map_err(|e| format!("{}: {e}", features_path.display()))?);
    let mut counts = Counts::default();
    let (mut documents, mut skipped, mut rows, mut pooled) = (Vec::new(), Vec::new(), 0usize, Vec::<f32>::new());
    for (index, line) in input_bytes.split(|byte| *byte == b'\n').enumerate() {
        if line.iter().all(u8::is_ascii_whitespace) { continue; }
        counts.records += 1;
        if counts.records <= options.skip_documents { counts.skipped_by_option += 1; continue; }
        if options.max_documents.is_some_and(|limit| documents.len() + skipped.len() >= limit) { counts.skipped_by_option += 1; continue; }
        let record: Record = serde_json::from_slice(line).map_err(|e| format!("record line {}: {e}", index + 1))?;
        record.validate().map_err(|e| format!("record line {}: {e}", index + 1))?;
        let record_sha256 = record.sha256();
        let skip = |reason, token_count| SkippedDocument { source: record.source.clone(), language: record.language.clone(),
            id: record.id.clone(), record_sha256: record_sha256.clone(), reason, token_count };
        let tokenized = TokenizedSource::new(&tokenizer, SourceText::new(&record.text)).map_err(|e| format!("{}: tokenizer {e:?}", record.id))?;
        let t = tokenized.len();
        if t == 0 { counts.empty_source += 1; skipped.push(skip("empty_source", t)); continue; }
        if t > max_tokens { counts.too_long += 1; skipped.push(skip("too_long", t)); continue; }
        let offsets: Vec<(usize, usize)> = tokenized.tokens().iter().map(|token| (token.raw.start(), token.raw.end())).collect();
        let Some(token_sets) = record.entities.iter()
            .map(|entity| entity_tokens(&offsets, &entity.mentions.iter().map(|m| (m.start, m.end)).collect::<Vec<_>>()))
            .collect::<Option<Vec<_>>>()
        else { counts.mention_without_token += 1; skipped.push(skip("mention_without_token", t)); continue; };

        let ids = tokenized.ids().iter().map(|&id| id as i32).collect::<Vec<_>>();
        let input_ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, t]), &device);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[t], t), &device);
        let h_final = model.encode(&input_ids, &layout).h_final;
        if h_final.dims() != [1, t, hidden] { return Err(format!("h_final has shape {:?}; expected [1,{t},{hidden}]", h_final.dims())); }
        let states = h_final.into_data().try_to_vec_as::<f32>().map_err(|e| e.to_string())?;
        if states.iter().any(|value| !value.is_finite()) { return Err(format!("{}: nonfinite encoder state", record.id)); }

        pooled.clear();
        let mut entities = Vec::with_capacity(record.entities.len());
        for (entity, tokens) in record.entities.iter().zip(&token_sets) {
            mean_rows(&states, hidden, tokens, &mut pooled);
            entities.push(EntityRow { id: entity.id, row: rows, entity_type: entity.entity_type.clone(), tokens: tokens.len(),
                mentions: entity.mentions.iter().map(|m| MentionSpan { start: m.start, end: m.end }).collect() });
            rows += 1;
        }
        for value in &pooled { features.write_all(&value.to_le_bytes()).map_err(|e| e.to_string())?; }
        documents.push(DocumentRows { source: record.source, language: record.language, id: record.id, split: record.split,
            record_sha256, token_count: t, entities,
            relations: record.relations.into_iter().map(|r| GoldRelation { subject: r.subject, object: r.object, label: r.label }).collect() });
        counts.exported += 1;
        if counts.exported % 50 == 0 {
            eprintln!("exported {} documents ({} skipped, {} rows) after {:.1}s", counts.exported, skipped.len(), rows, started.elapsed().as_secs_f64());
        }
    }
    features.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())?;
    let elapsed_seconds = started.elapsed().as_secs_f64();
    let output = Output { format: "entity-features-v1", hidden, rows, max_tokens, pooling: POOLING, model_sha256,
        bundle_manifest_sha256: sha256_hex(&sha256(&manifest_bytes)), exporter_sha256,
        records_path: records_path.display().to_string(), records_sha256: sha256_hex(&sha256(&input_bytes)),
        skip_documents: options.skip_documents, max_documents: options.max_documents, counts, elapsed_seconds, skipped, documents };
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&metadata_path).map_err(|e| format!("{}: {e}", metadata_path.display()))?;
    file.write_all(&serde_json::to_vec_pretty(&output).map_err(|e| e.to_string())?).and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all()).map_err(|e| e.to_string())?;
    println!("exported {} documents, {} entity rows of width {hidden}; skipped too_long={} empty={} mention_without_token={}; {:.1}s",
        output.counts.exported, rows, output.counts.too_long, output.counts.empty_source, output.counts.mention_without_token, elapsed_seconds);
    Ok(())
}
fn main() -> ExitCode {
    match parse().and_then(execute) { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("export_entity_features: {e}"); ExitCode::FAILURE } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn entity_tokens_join_every_mention_and_count_byte_fallback_pieces() {
        // "Acme, Bob Acme": tokens [0,4) [4,5) [5,9) [9,14); byte-fallback pieces (14,14),(14,14),(14,17).
        let offsets = [(0, 4), (4, 5), (5, 9), (9, 14), (14, 14), (14, 14), (14, 17)];
        assert_eq!(entity_tokens(&offsets, &[(0, 4), (10, 14)]), Some(vec![0, 3]));
        assert_eq!(entity_tokens(&offsets, &[(1, 2), (0, 4)]), Some(vec![0]));
        assert_eq!(entity_tokens(&offsets, &[(3, 6)]), Some(vec![0, 1, 2]));
        assert_eq!(entity_tokens(&offsets, &[(14, 17)]), Some(vec![4, 5, 6]));
        assert_eq!(entity_tokens(&offsets, &[(0, 4), (17, 20)]), None);
    }
    #[test]
    fn mean_rows_average_the_selected_token_states() {
        let hidden = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut output = vec![9.0];
        mean_rows(&hidden, 2, &[0, 2], &mut output);
        assert_eq!(output, vec![9.0, 3.0, 4.0]);
    }
}
