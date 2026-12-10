//! Reference material the PyTorch port is compared with (`docs/pytorch_port_plan.md`, step 0).
//!
//! ```text
//! reference_encoder weights <snapshot> <out>           <out>/weights.safetensors + weights.json, bytes of model.bpk
//! reference_encoder record  <snapshot> <cohort> <out> [case...]  <out>/cases/encoder/<case>.{safetensors,json}, CPU (CubeCL CPU runtime) fp32
//! reference_encoder allowed <snapshot> <out>           adds `<name>.allowed` to every encoder case from a CUDA fp32 run
//! reference_encoder tokens  <snapshot> <prepared> <out> <out>/cases/data/tokens.{safetensors,json}
//! ```
//!
//! Recording runs on CubeCL's CPU runtime (`--features cpu`): the ndarray backend has no n-gram routing or attention
//! kernels. The encoder cannot run in 64-bit (its oHC read and readout cast the streams to F32), so each recorded encoder
//! output `x` gets `x.allowed`: the largest difference between the CPU recording and the CUDA build computing the
//! same step from the CPU-recorded inputs of that step. Only `h_early`, `h_final` and `relays_final` compare two
//! whole encoder runs from the token ids.
//!
//! Run from `rust/` (where `burn.toml` and `cubecl.toml` live).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::TensorData;
use diffusion_relation_extractor::RelationExtractor;
use diffusion_relation_extractor::data::Record;
use diffusion_relation_extractor::text::TokenizedSource;
use diffusion_relation_extractor::train::checkpoint_bundle::load_bundle;
use dre_core::{BatchLayout, DocumentLayout};
use dre_encoder::{EARLY_BANK_STAGE, EncoderOutput, StageOperator};
use dre_text::source::{sha256, sha256_hex};
use dre_text::{SentencePieceTokenizer, SourceText};
use serde_json::{Value, json};

type Result<T, E = String> = std::result::Result<T, E>;

/// One tensor of a safetensors file: dtype name as the format spells it, shape, little-endian bytes.
struct Stored {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

type Store = BTreeMap<String, Stored>;

fn write_safetensors<'a>(path: &Path, entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize], &'a [u8])>,
    metadata: &BTreeMap<String, String>) -> Result<()> {
    let entries: Vec<_> = entries.into_iter().collect();
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, dtype, shape, bytes) in &entries {
        header.insert(name.to_owned(), json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}));
        offset += bytes.len();
    }
    if !metadata.is_empty() {
        header.insert("__metadata__".into(), json!(metadata));
    }
    let mut text = serde_json::to_vec(&Value::Object(header)).expect("header serializes");
    while text.len() % 8 != 0 { text.push(b' '); }
    let mut file = BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    file.write_all(&(text.len() as u64).to_le_bytes()).map_err(io)?;
    file.write_all(&text).map_err(io)?;
    for (_, _, _, bytes) in entries { file.write_all(bytes).map_err(io)?; }
    file.flush().map_err(io)
}

fn write_store(path: &Path, store: &Store, metadata: &BTreeMap<String, String>) -> Result<()> {
    write_safetensors(path, store.iter().map(|(name, s)| (name.as_str(), s.dtype.as_str(), s.shape.as_slice(), s.bytes.as_slice())), metadata)
}

fn read_store(path: &Path) -> Result<Store> {
    let mut bytes = Vec::new();
    File::open(path).and_then(|mut file| file.read_to_end(&mut bytes)).map_err(|e| format!("{}: {e}", path.display()))?;
    let length = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes")) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&bytes[8..8 + length]).map_err(|e| e.to_string())?;
    let data = &bytes[8 + length..];
    Ok(header.into_iter().filter(|(name, _)| name != "__metadata__").map(|(name, entry)| {
        let offsets: Vec<usize> = serde_json::from_value(entry["data_offsets"].clone()).expect("offsets");
        let stored = Stored {
            dtype: entry["dtype"].as_str().expect("dtype").to_owned(),
            shape: serde_json::from_value(entry["shape"].clone()).expect("shape"),
            bytes: data[offsets[0]..offsets[1]].to_vec(),
        };
        (name, stored)
    }).collect())
}

fn host_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_into_vec::<f32>().expect("an F32 tensor")
}

fn stored_f32<const D: usize>(tensor: &Tensor<D>) -> Stored {
    let shape = tensor.dims().to_vec();
    let bytes = host_f32(tensor.clone()).iter().flat_map(|value| value.to_le_bytes()).collect();
    Stored { dtype: "F32".into(), shape, bytes }
}

fn stored_values(stored: &Stored) -> Vec<f32> {
    assert_eq!(stored.dtype, "F32");
    stored.bytes.chunks_exact(4).map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes"))).collect()
}

fn device_tensor<const D: usize>(stored: &Stored, device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(stored_values(stored), stored.shape.clone()), device)
}

/// Largest |a - b| between a tensor and the recording of the same output, computed in f64.
fn largest_difference<const D: usize>(tensor: Tensor<D>, recorded: &Stored) -> f64 {
    assert_eq!(tensor.dims().as_slice(), recorded.shape.as_slice());
    host_f32(tensor).iter().zip(stored_values(recorded))
        .map(|(&a, b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0, |largest, difference| if difference.is_nan() || difference > largest { difference } else { largest })
}

fn commit() -> String {
    std::process::Command::new("git").args(["rev-parse", "HEAD"]).output().ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|text| text.trim().to_owned()).filter(|text| !text.is_empty())
        .unwrap_or_else(|| "unknown (no git checkout)".into())
}

// ---------------------------------------------------------------- weights

fn write_weights(snapshot: &Path, out: &Path) -> Result<()> {
    use burn::store::burn_pack::Reader;
    let started = Instant::now();
    let source = snapshot.join("model.bpk");
    let tensors = Reader::from_file_exact(&source).and_then(Reader::into_tensors).map_err(|e| e.to_string())?;
    let mut parts = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let (name, dtype, shape, _, bytes) = tensor.into_parts().map_err(|e| e.to_string())?;
        let dtype = match format!("{dtype:?}").as_str() {
            name @ ("F64" | "F32" | "F16" | "BF16" | "I64" | "I32" | "I16" | "I8" | "U64" | "U32" | "U16" | "U8") => name.to_owned(),
            other => return Err(format!("{name}: dtype {other} has no safetensors name")),
        };
        parts.push((name, dtype, shape.to_vec(), bytes));
    }
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let metadata = BTreeMap::from([
        ("source".to_owned(), source.display().to_string()),
        ("source_sha256".to_owned(), diffusion_relation_extractor::train::checkpoint_bundle::checksum(&source).map_err(|e| e.to_string())?),
        ("commit".to_owned(), commit()),
    ]);
    write_safetensors(&out.join("weights.safetensors"),
        parts.iter().map(|(name, dtype, shape, bytes)| (name.as_str(), dtype.as_str(), shape.as_slice(), &bytes[..])), &metadata)?;
    let listing: Vec<Value> = parts.iter().map(|(name, dtype, shape, _)| json!({"path": name, "shape": shape, "dtype": dtype})).collect();
    let json = json!({"source": metadata["source"], "source_sha256": metadata["source_sha256"], "commit": metadata["commit"],
        "tensors": listing.len(), "parameters": listing});
    std::fs::write(out.join("weights.json"), serde_json::to_string_pretty(&json).expect("json")).map_err(|e| e.to_string())?;
    eprintln!("weights: {} tensors in {:.1} s", parts.len(), started.elapsed().as_secs_f64());
    Ok(())
}

// ---------------------------------------------------------------- tokens

fn train_files(root: &Path, found: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(root).map_err(|e| format!("{}: {e}", root.display()))?
        .map(|entry| entry.map(|entry| entry.path())).collect::<std::result::Result<_, _>>().map_err(|e| e.to_string())?;
    entries.sort();
    for path in entries {
        if path.is_dir() { train_files(&path, found)?; }
        else if path.file_name().is_some_and(|name| name == "train.jsonl") { found.push(path); }
    }
    Ok(())
}

/// The first `per_file` documents of every `train.jsonl` under `prepared`, tokenised as training and extraction do.
fn write_tokens(snapshot: &Path, prepared: &Path, out: &Path, per_file: usize) -> Result<()> {
    let started = Instant::now();
    let (tokenizer, config) = SentencePieceTokenizer::load(&snapshot.join("tokenizer.json")).map_err(|e| format!("{e:?}"))?;
    let mut files = Vec::new();
    train_files(prepared, &mut files)?;
    let mut ids: Vec<i64> = Vec::new();
    let mut starts: Vec<i64> = vec![0];
    let mut documents = Vec::new();
    for path in &files {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for (line_index, line) in BufReader::new(file).lines().take(per_file).enumerate() {
            let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
            let record: Record = serde_json::from_str(&line).map_err(|e| format!("{}:{}: {e}", path.display(), line_index + 1))?;
            let tokenized = TokenizedSource::new(&tokenizer, SourceText::new(&record.text)).map_err(|e| format!("{e:?}"))?;
            ids.extend(tokenized.ids().iter().map(|&id| i64::from(id)));
            documents.push(json!({
                "file": path.strip_prefix(prepared).unwrap_or(path).display().to_string(),
                "line": line_index + 1, "id": record.id, "start": *starts.last().expect("start"), "tokens": tokenized.len(),
                "text_sha256": sha256_hex(&sha256(record.text.as_bytes())),
            }));
            starts.push(ids.len() as i64);
        }
    }
    let directory = out.join("cases/data");
    std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let as_bytes = |values: &[i64]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
    let (id_bytes, start_bytes) = (as_bytes(&ids), as_bytes(&starts));
    let (id_shape, start_shape) = ([ids.len()], [starts.len()]);
    write_safetensors(&directory.join("tokens.safetensors"), [
        ("ids", "I64", &id_shape[..], &id_bytes[..]),
        ("starts", "I64", &start_shape[..], &start_bytes[..]),
    ], &BTreeMap::new())?;
    let json = json!({
        "about": "token ids of the Rust tokenizer (TokenizedSource::new on the record text, as training and extraction do); document n has ids[starts[n]..starts[n+1]]",
        "prepared": prepared.display().to_string(), "per_file": per_file, "files": files.len(), "documents_total": documents.len(),
        "tokenizer": {"config": snapshot.join("tokenizer.json").display().to_string(), "model_sha256": config.model_sha256, "vocab_size": tokenizer.vocab_size()},
        "commit": commit(), "documents": documents,
    });
    std::fs::write(directory.join("tokens.json"), serde_json::to_string_pretty(&json).expect("json")).map_err(|e| e.to_string())?;
    eprintln!("tokens: {} documents from {} files in {:.1} s", starts.len() - 1, files.len(), started.elapsed().as_secs_f64());
    Ok(())
}

// ---------------------------------------------------------------- encoder cases

fn mask_source_streams(streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
    let shape = streams.dims();
    streams.mask_fill(layout.invalid.clone().unsqueeze_dim::<4>(3).expand(shape), 0.0)
}

fn mask_source_work(work: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
    let shape = work.dims();
    work.mask_fill(layout.invalid.clone().expand(shape), 0.0)
}

fn mask_relay_streams(streams: Tensor<4>, layout: &BatchLayout) -> Tensor<4> {
    if layout.host.document_count() == layout.host.document_capacity() { return streams; }
    let shape = streams.dims();
    streams.mask_fill(layout.document_valid.clone().equal_elem(0.0).unsqueeze_dim::<4>(3).expand(shape), 0.0)
}

fn operator_name(operator: &StageOperator) -> &'static str {
    match operator {
        StageOperator::LocalAttention(_) => "LocalAttention",
        StageOperator::LocalGlobalRelaySparse(_) => "LocalGlobalRelaySparse",
        StageOperator::Wavelet(_) => "Wavelet",
        StageOperator::Lngram(_) => "Lngram",
        StageOperator::KronHolaBidir(_) => "KronHolaBidir",
        StageOperator::SwiGlu(_) => "SwiGlu",
    }
}

struct CaseInput {
    name: &'static str,
    about: String,
    documents_per_row: Vec<Vec<usize>>,
    tokens: usize,
    /// `[B * T]`, 0 at padding as extraction pads.
    ids: Vec<i64>,
    document_ids: Vec<String>,
}

impl CaseInput {
    fn new(name: &'static str, about: String, rows: Vec<Vec<(&str, &[u32])>>, tokens: usize) -> Self {
        let mut ids = vec![0i64; rows.len() * tokens];
        for (row, documents) in rows.iter().enumerate() {
            let mut column = row * tokens;
            for (_, document) in documents {
                for &id in *document { ids[column] = i64::from(id); column += 1; }
            }
        }
        Self {
            name, about, tokens, ids,
            documents_per_row: rows.iter().map(|documents| documents.iter().map(|(_, ids)| ids.len()).collect()).collect(),
            document_ids: rows.iter().flatten().map(|(id, _)| (*id).to_owned()).collect(),
        }
    }

    fn layout(&self, device: &Device) -> BatchLayout {
        BatchLayout::new(DocumentLayout::packed(self.documents_per_row.clone(), self.tokens), device)
    }

    fn input_ids(&self, device: &Device) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(self.ids.clone(), [self.documents_per_row.len(), self.tokens]), device)
    }
}

/// The three documents of the cohort, in its order, tokenised as extraction does.
fn cohort_documents(cohort: &Path, tokenizer: &SentencePieceTokenizer) -> Result<Vec<(String, Vec<u32>)>> {
    let manifest: Value = serde_json::from_slice(&std::fs::read(cohort).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let source = manifest["source_file"].as_str().ok_or("cohort lacks source_file")?;
    let bytes = std::fs::read(source).map_err(|e| format!("{source}: {e}"))?;
    if Some(sha256_hex(&sha256(&bytes)).as_str()) != manifest["source_sha256"].as_str() { return Err("cohort source bytes changed".into()); }
    let mut lines = BTreeMap::new();
    for line in bytes.split(|&byte| byte == b'\n').filter(|line| !line.is_empty()) {
        let record: Record = serde_json::from_slice(line).map_err(|e| e.to_string())?;
        lines.insert(record.id.clone(), (record, sha256_hex(&sha256(line))));
    }
    manifest["records"].as_array().ok_or("cohort lacks records")?.iter().map(|row| {
        let id = row["id"].as_str().ok_or("record lacks id")?;
        let (record, line_sha256) = lines.get(id).ok_or_else(|| format!("{id} is not in the source"))?;
        if Some(line_sha256.as_str()) != row["line_sha256"].as_str() { return Err(format!("{id}: line changed")); }
        let tokenized = TokenizedSource::new(tokenizer, SourceText::new(&record.text)).map_err(|e| format!("{e:?}"))?;
        Ok((id.to_owned(), tokenized.ids().to_vec()))
    }).collect()
}

fn cases(documents: &[(String, Vec<u32>)], cohort: &Path) -> Vec<CaseInput> {
    let [a, b, c] = documents else { panic!("the cohort holds three documents") };
    fn document((id, ids): &(String, Vec<u32>)) -> (&str, &[u32]) { (id.as_str(), ids.as_slice()) }
    let longest = documents.iter().map(|(_, ids)| ids.len()).max().expect("documents");
    let (short_a, short_b, short_tokens) = (24, 40, 96);
    vec![
        CaseInput::new("three-documents", format!("the three documents of {}, one per row, padded to the longest", cohort.display()),
            vec![vec![document(a)], vec![document(b)], vec![document(c)]], longest),
        CaseInput::new("packed", "the first two cohort documents packed in row 0, the third in row 1, both rows padded to the longer".into(),
            vec![vec![document(a), document(b)], vec![document(c)]], (a.1.len() + b.1.len()).max(c.1.len())),
        CaseInput::new("short", format!("the first {short_a} tokens of cohort document 1 and the first {short_b} of document 2 in one row of {short_tokens}"),
            vec![vec![(a.0.as_str(), &a.1[..short_a]), (b.0.as_str(), &b.1[..short_b])]], short_tokens),
    ]
}

/// Valid length of each row of a layout.
fn row_lengths(layout: &BatchLayout) -> Vec<usize> {
    layout.host.documents_per_row().iter().map(|documents| documents.iter().sum()).collect()
}

fn nonzero_at_padding(tensor: &Stored, rows: &[usize]) -> bool {
    let [batch, tokens, width] = tensor.shape[..] else { panic!("[B, T, d]") };
    let values = stored_values(tensor);
    (0..batch).any(|row| (rows[row]..tokens).any(|t| values[(row * tokens + t) * width..(row * tokens + t + 1) * width].iter().any(|&v| v != 0.0)))
}

/// Runs the encoder stage by stage, as `Backbone15::run_blocks` does, keeping every step's inputs and outputs.
fn record_case(model: &RelationExtractor, case: &CaseInput, device: &Device) -> (Store, Value) {
    let started = Instant::now();
    let encoder = &model.encoder;
    let backbone = &encoder.backbone;
    let layout = case.layout(device);
    let input_ids = case.input_ids(device);
    let mut store = Store::new();
    let mut keep = |name: String, stored: Stored| { assert!(store.insert(name, stored).is_none()); };
    keep("input_ids".into(), Stored {
        dtype: "I64".into(), shape: vec![case.documents_per_row.len(), case.tokens],
        bytes: case.ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
    });
    let streams_init = encoder.stream_init.forward(encoder.embedding.forward(&input_ids, &layout), &layout);
    keep("streams_init".into(), stored_f32(&streams_init));
    let mut streams = mask_source_streams(streams_init, &layout);
    let mut relays = mask_relay_streams(backbone.relay_init.forward(layout.host.document_capacity()), &layout);
    let mut h_early = None;
    let mut stages = Vec::new();
    for (index, stage) in backbone.stages.iter().enumerate() {
        let name = |tap: &str| format!("stage{index}.{tap}");
        keep(name("streams_in"), stored_f32(&streams));
        let mut updates_relays = false;
        match &stage.operator {
            StageOperator::LocalGlobalRelaySparse(operator) => {
                keep(name("relays_in"), stored_f32(&relays));
                updates_relays = operator.updates_relays();
                let source_read = stage.ohc.read(streams);
                keep(name("read"), stored_f32(&source_read.work));
                let relay_ohc = stage.relay_ohc.as_ref().expect("hybrid block requires a relay mixer");
                let relay_read = operator.updates_relays().then(|| relay_ohc.read(relays.clone()));
                let relay_work = relay_read.as_ref().map_or_else(|| relay_ohc.read_work(relays.clone()), |read| read.work.clone());
                keep(name("relay_read"), stored_f32(&relay_work));
                let mut written = None;
                let (source_result, updated_relays) = operator.forward_with_relay_write(
                    source_read.work.clone(), relay_work, &layout, |update| {
                        let read = relay_read.expect("relay update requires outgoing write weights");
                        let update_stored = stored_f32(&update);
                        let fresh = mask_relay_streams(relay_ohc.write(read, update), &layout);
                        let fresh_read = relay_ohc.read_work(fresh.clone());
                        written = Some((update_stored, stored_f32(&fresh_read)));
                        (fresh_read, fresh)
                    });
                if let Some((update, fresh_read)) = written {
                    keep(name("relay_update"), update);
                    keep(name("relay_fresh_read"), fresh_read);
                }
                keep(name("operator_out"), stored_f32(&source_result));
                let source = stage.ohc.write(source_read, mask_source_work(source_result, &layout));
                streams = mask_source_streams(source, &layout);
                relays = updated_relays.unwrap_or(relays);
                keep(name("relays_out"), stored_f32(&relays));
            }
            operator => {
                let read = stage.ohc.read(streams);
                keep(name("read"), stored_f32(&read.work));
                let output = operator.forward(read.work.clone(), &layout);
                keep(name("operator_out"), stored_f32(&output));
                streams = mask_source_streams(stage.ohc.write(read, mask_source_work(output, &layout)), &layout);
            }
        }
        keep(name("streams_out"), stored_f32(&streams));
        if index + 1 == EARLY_BANK_STAGE {
            h_early = Some(mask_source_work(backbone.early_readout.readout(streams.clone()), &layout));
        }
        stages.push(json!({"stage": index, "operator": operator_name(&stage.operator),
            "relays": matches!(stage.operator, StageOperator::LocalGlobalRelaySparse(_)), "updates_relays": updates_relays}));
    }
    let h_final = mask_source_work(backbone.final_readout.readout(streams), &layout);
    let raw = EncoderOutput { h_early: h_early.expect("early bank"), h_final, relays_final: relays };
    keep("h_early".into(), stored_f32(&raw.h_early));
    keep("h_final".into(), stored_f32(&raw.h_final));
    keep("relays_final".into(), stored_f32(&raw.relays_final));
    let projected = model.encoder_bank_projection.forward(raw);
    keep("projected.h_early".into(), stored_f32(&projected.h_early));
    keep("projected.h_final".into(), stored_f32(&projected.h_final));
    keep("projected.relays_final".into(), stored_f32(&projected.relays_final));
    let recorded_seconds = started.elapsed().as_secs_f64();

    // The production forward, without any of the steps above, must give the same bytes.
    let untapped_started = Instant::now();
    let untapped = encoder.forward(&input_ids, &layout);
    let same = |name: &str, tensor: Tensor<3>| stored_f32(&tensor).bytes == store[name].bytes;
    let same_relays = stored_f32(&untapped.relays_final).bytes == store["relays_final"].bytes;
    let taps_equal = json!({"h_early": same("h_early", untapped.h_early), "h_final": same("h_final", untapped.h_final), "relays_final": same_relays});
    let untapped_seconds = untapped_started.elapsed().as_secs_f64();

    let rows = row_lengths(&layout);
    let padding_nonzero: Vec<usize> = (0..stages.len()).filter(|index| nonzero_at_padding(&store[&format!("stage{index}.operator_out")], &rows)).collect();
    let settings = json!({
        "case": case.name, "about": case.about,
        "documents_per_row": case.documents_per_row, "tokens": case.tokens,
        "documents": layout.host.document_capacity(), "document_ids": case.document_ids,
        "stages": stages, "early_bank_after_stage": EARLY_BANK_STAGE - 1,
        "recorded_with": format!("reference_encoder record, CPU backend (CubeCL CPU runtime, Device::cpu), fp32, commit {}", commit()),
        "padding": "input_ids are 0 at padding. Every tensor is the full [B, T, ...] batch; the backbone zeroes padding positions of streams, but operator_out (and relay_update) is the operator's raw return, before the backbone zeroes padding",
        "operator_out_nonzero_at_padding": padding_nonzero,
        "taps_equal_untapped_forward": taps_equal,
        "seconds": {"recorded_run": recorded_seconds, "untapped_forward": untapped_seconds},
    });
    (store, settings)
}

fn record(snapshot: &Path, cohort: &Path, out: &Path, only: &[String]) -> Result<()> {
    // CubeCL's CPU runtime: the ndarray backend lacks the n-gram routing and attention kernels.
    let device = Device::cpu();
    let started = Instant::now();
    let bundle = load_bundle(snapshot, &device).map_err(|e| e.to_string())?;
    let model = bundle.model.valid();
    eprintln!("loaded the snapshot on CPU in {:.1} s", started.elapsed().as_secs_f64());
    let documents = cohort_documents(cohort, &bundle.tokenizer)?;
    let directory = out.join("cases/encoder");
    std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    for case in cases(&documents, cohort).into_iter().filter(|case| only.is_empty() || only.iter().any(|name| name == case.name)) {
        let (store, settings) = record_case(&model, &case, &device);
        write_store(&directory.join(format!("{}.safetensors", case.name)), &store, &BTreeMap::new())?;
        std::fs::write(directory.join(format!("{}.json", case.name)), serde_json::to_string_pretty(&settings).expect("json")).map_err(|e| e.to_string())?;
        eprintln!("{}: {} tensors, {}", case.name, store.len(), settings["seconds"]);
    }
    Ok(())
}

// ---------------------------------------------------------------- allowed differences

/// For every recorded output, the largest difference to the CUDA build computing the same step from the
/// CPU-recorded inputs of that step.
fn allowed_differences(model: &RelationExtractor, store: &Store, settings: &Value, device: &Device) -> BTreeMap<String, f64> {
    let encoder = &model.encoder;
    let backbone = &encoder.backbone;
    let documents_per_row: Vec<Vec<usize>> = serde_json::from_value(settings["documents_per_row"].clone()).expect("layout");
    let tokens = settings["tokens"].as_u64().expect("tokens") as usize;
    let layout = BatchLayout::new(DocumentLayout::packed(documents_per_row.clone(), tokens), device);
    let ids: Vec<i64> = store["input_ids"].bytes.chunks_exact(8).map(|chunk| i64::from_le_bytes(chunk.try_into().expect("eight bytes"))).collect();
    let input_ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [documents_per_row.len(), tokens]), device);
    let recorded = |name: &str| store.get(name).unwrap_or_else(|| panic!("{name} is not recorded"));
    let get3 = |name: &str| device_tensor::<3>(recorded(name), device);
    let get4 = |name: &str| device_tensor::<4>(recorded(name), device);
    let mut allowed = BTreeMap::new();
    let set3 = |allowed: &mut BTreeMap<String, f64>, name: String, tensor: Tensor<3>| { let d = largest_difference(tensor, recorded(&name)); allowed.insert(name, d); };
    let set4 = |allowed: &mut BTreeMap<String, f64>, name: String, tensor: Tensor<4>| { let d = largest_difference(tensor, recorded(&name)); allowed.insert(name, d); };

    let streams_init = encoder.stream_init.forward(encoder.embedding.forward(&input_ids, &layout), &layout);
    set4(&mut allowed, "streams_init".into(), streams_init);
    let relay_init = mask_relay_streams(backbone.relay_init.forward(layout.host.document_capacity()), &layout);
    let mut previous_streams = "streams_init".to_owned();
    let mut previous_relays: Option<String> = None;
    for (index, stage) in backbone.stages.iter().enumerate() {
        let name = |tap: &str| format!("stage{index}.{tap}");
        allowed.insert(name("streams_in"), allowed[&previous_streams]);
        let streams_in = get4(&name("streams_in"));
        set3(&mut allowed, name("read"), stage.ohc.read(streams_in.clone()).work);
        match &stage.operator {
            StageOperator::LocalGlobalRelaySparse(operator) => {
                let relays_in = get4(&name("relays_in"));
                match &previous_relays {
                    Some(previous) => { allowed.insert(name("relays_in"), allowed[previous]); }
                    None => set4(&mut allowed, name("relays_in"), relay_init.clone()),
                }
                let relay_ohc = stage.relay_ohc.as_ref().expect("hybrid block requires a relay mixer");
                let relay_read = if operator.updates_relays() { relay_ohc.read(relays_in.clone()).work } else { relay_ohc.read_work(relays_in.clone()) };
                set3(&mut allowed, name("relay_read"), relay_read);
                let mut update = None;
                let (source_result, _) = operator.forward_with_relay_write(get3(&name("read")), get3(&name("relay_read")), &layout, |fresh_update| {
                    update = Some(fresh_update);
                    (get3(&name("relay_fresh_read")), ())
                });
                set3(&mut allowed, name("operator_out"), source_result);
                if operator.updates_relays() {
                    set3(&mut allowed, name("relay_update"), update.expect("the relay update was written"));
                    let fresh = mask_relay_streams(relay_ohc.write(relay_ohc.read(relays_in), get3(&name("relay_update"))), &layout);
                    set3(&mut allowed, name("relay_fresh_read"), relay_ohc.read_work(fresh.clone()));
                    set4(&mut allowed, name("relays_out"), fresh);
                } else {
                    set4(&mut allowed, name("relays_out"), relays_in);
                }
                previous_relays = Some(name("relays_out"));
            }
            operator => set3(&mut allowed, name("operator_out"), operator.forward(get3(&name("read")), &layout)),
        }
        let written = stage.ohc.write(stage.ohc.read(streams_in), mask_source_work(get3(&name("operator_out")), &layout));
        set4(&mut allowed, name("streams_out"), mask_source_streams(written, &layout));
        previous_streams = name("streams_out");
    }
    // The banks the head reads: two whole encoder runs from the token ids.
    let whole = encoder.forward(&input_ids, &layout);
    set3(&mut allowed, "h_early".into(), whole.h_early);
    set3(&mut allowed, "h_final".into(), whole.h_final);
    set4(&mut allowed, "relays_final".into(), whole.relays_final);
    let projected = model.encoder_bank_projection.forward(EncoderOutput {
        h_early: get3("h_early"), h_final: get3("h_final"), relays_final: get4("relays_final"),
    });
    set3(&mut allowed, "projected.h_early".into(), projected.h_early);
    set3(&mut allowed, "projected.h_final".into(), projected.h_final);
    set4(&mut allowed, "projected.relays_final".into(), projected.relays_final);
    allowed
}

fn allowed(snapshot: &Path, out: &Path) -> Result<()> {
    let device = dre_core::gpu_device();
    let started = Instant::now();
    let bundle = load_bundle(snapshot, &device).map_err(|e| e.to_string())?;
    let model = bundle.model.valid();
    eprintln!("loaded the snapshot on CUDA in {:.1} s", started.elapsed().as_secs_f64());
    let directory = out.join("cases/encoder");
    let mut names: Vec<_> = std::fs::read_dir(&directory).map_err(|e| e.to_string())?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "json")).collect();
    names.sort();
    for settings_path in names {
        let case_started = Instant::now();
        let tensors_path = settings_path.with_extension("safetensors");
        let mut store = read_store(&tensors_path)?;
        store.retain(|name, _| !name.ends_with(".allowed"));
        let mut settings: Value = serde_json::from_slice(&std::fs::read(&settings_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let differences = allowed_differences(&model, &store, &settings, &device);
        let outputs: Vec<&String> = store.keys().filter(|name| *name != "input_ids").collect();
        let missing: Vec<&&String> = outputs.iter().filter(|name| !differences.contains_key(name.as_str())).collect();
        if !missing.is_empty() { return Err(format!("{}: no allowed difference for {missing:?}", settings_path.display())); }
        let zero: Vec<&String> = differences.iter().filter(|(_, d)| **d == 0.0).map(|(name, _)| name).collect();
        let not_finite: Vec<&String> = differences.iter().filter(|(_, d)| !d.is_finite()).map(|(name, _)| name).collect();
        for (name, difference) in &differences {
            store.insert(format!("{name}.allowed"), Stored { dtype: "F64".into(), shape: vec![], bytes: difference.to_le_bytes().to_vec() });
        }
        write_store(&tensors_path, &store, &BTreeMap::new())?;
        let seconds = case_started.elapsed().as_secs_f64();
        settings["precise"] = json!("allowed");
        settings["allowed"] = json!({
            "first": settings["recorded_with"],
            "second": format!("reference_encoder allowed, CUDA build (--features cuda, dre_core::gpu_device), fp32, commit {}", commit()),
            "rule": "x.allowed = largest |first - second| over all elements of x, in f64. For every stage tap and streams_init, the second computation runs that one step on CUDA from the CPU-recorded inputs of the step (streams_in -> read; read [+ relay_read, relay_fresh_read] -> operator_out [+ relay_update]; relays_in -> relay_read; relays_in + relay_update -> relay_fresh_read, relays_out; streams_in + operator_out -> streams_out; input_ids -> streams_init). streams_in and relays_in copy the allowed of the output they equal. h_early, h_final and relays_final compare two whole encoder runs from input_ids. projected.* run EncoderBankProjection on the CPU-recorded h_early, h_final, relays_final.",
            "zero": zero, "not_finite": not_finite, "seconds": seconds,
            "largest": differences.iter().map(|(name, d)| (name.clone(), json!(d))).collect::<serde_json::Map<_, _>>(),
        });
        std::fs::write(&settings_path, serde_json::to_string_pretty(&settings).expect("json")).map_err(|e| e.to_string())?;
        eprintln!("{}: {} allowed differences in {seconds:.1} s; zero: {zero:?}; not finite: {not_finite:?}", settings_path.display(), differences.len());
    }
    Ok(())
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let path = |index: usize| PathBuf::from(arguments.get(index).unwrap_or_else(|| panic!("missing argument {index}; see the file's header")));
    let result = match arguments.first().map(String::as_str) {
        Some("weights") => write_weights(&path(1), &path(2)),
        Some("record") => record(&path(1), &path(2), &path(3), arguments.get(4..).unwrap_or_default()),
        Some("allowed") => allowed(&path(1), &path(2)),
        Some("tokens") => write_tokens(&path(1), &path(2), &path(3), 40),
        _ => Err("usage: reference_encoder weights|record|allowed|tokens ...; see src/bin/reference_encoder.rs".into()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
