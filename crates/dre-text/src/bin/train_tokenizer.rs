//! Trains a SentencePiece Unigram tokenizer with the exact spec §1.1 flags and writes its config with checksums.
//!
//! ```text
//! train_tokenizer --spm-train <path/to/spm_train> --input <corpus.txt> --output-dir <dir> --name <name>
//!                 --vocab-size <N>
//! ```
//!
//! The corpus is NFC-normalized first (spec §1.1 `externally_normalize_to: NFC`) into `<dir>/<name>.nfc.txt`,
//! which is removed afterwards. Outputs: `<dir>/<name>.model` and `<dir>/<name>.json` (a `TokenizerConfig` with
//! the model sha256, the vocabulary sha256 and the flags used). The model is loaded through the same contract
//! check as at runtime before the config is written. `spm_train` built from the SentencePiece sources vendored
//! by `sentencepiece-sys` links `libsentencepiece_train.so`; run it with `LD_LIBRARY_PATH` set to that build's
//! `lib` directory (see `docs/references/tokenizer.md`).

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use dre_text::SentencePieceTokenizer;
use dre_text::tokenizer_sentencepiece::train_flags;
use unicode_normalization::UnicodeNormalization;

struct Args {
    spm_train: PathBuf,
    input: PathBuf,
    output_dir: PathBuf,
    name: String,
    vocab_size: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut spm_train = None;
    let mut input = None;
    let mut output_dir = None;
    let mut name = None;
    let mut vocab_size = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--spm-train" => spm_train = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--output-dir" => output_dir = Some(PathBuf::from(value)),
            "--name" => name = Some(value),
            "--vocab-size" => vocab_size = Some(value.parse::<usize>().map_err(|e| format!("--vocab-size: {e}"))?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        spm_train: spm_train.ok_or("--spm-train is required")?,
        input: input.ok_or("--input is required")?,
        output_dir: output_dir.ok_or("--output-dir is required")?,
        name: name.ok_or("--name is required")?,
        vocab_size: vocab_size.ok_or("--vocab-size is required")?,
    })
}

fn run(args: &Args) -> Result<(), String> {
    let corpus = std::fs::read_to_string(&args.input).map_err(|e| format!("{}: {e}", args.input.display()))?;
    let nfc: String = corpus.nfc().collect();
    let nfc_path = args.output_dir.join(format!("{}.nfc.txt", args.name));
    std::fs::write(&nfc_path, nfc).map_err(|e| format!("{}: {e}", nfc_path.display()))?;
    let prefix = args.output_dir.join(&args.name);
    let flags = train_flags(args.vocab_size);
    let status = Command::new(&args.spm_train)
        .arg(format!("--input={}", nfc_path.display()))
        .arg(format!("--model_prefix={}", prefix.display()))
        .args(&flags)
        .status();
    let vocab_path = prefix.with_extension("vocab");
    for path in [&nfc_path, &vocab_path] {
        remove_if_present(path)?;
    }
    let status = status.map_err(|e| format!("{}: {e}", args.spm_train.display()))?;
    if !status.success() {
        return Err(format!("spm_train failed with {status}"));
    }
    let model_file = format!("{}.model", args.name);
    let tokenizer =
        SentencePieceTokenizer::open(&args.output_dir.join(&model_file)).map_err(|e| e.to_string())?;
    let mut recorded = flags;
    recorded.insert(0, format!("--input={}", args.input.display()));
    let config = tokenizer.describe(&model_file, recorded);
    let config_path = args.output_dir.join(format!("{}.json", args.name));
    std::fs::write(&config_path, config.to_json() + "\n").map_err(|e| format!("{}: {e}", config_path.display()))?;
    println!("wrote {} and {}", model_file, config_path.display());
    println!("model sha256 {}", config.model_sha256);
    println!("vocab sha256 {}", config.vocab_sha256);
    Ok(())
}

fn remove_if_present(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn main() -> ExitCode {
    match parse_args().and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("train_tokenizer: {e}");
            ExitCode::FAILURE
        }
    }
}
