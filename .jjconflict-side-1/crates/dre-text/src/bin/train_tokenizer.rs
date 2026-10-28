//! Trains a SentencePiece Unigram tokenizer with the exact spec §1.1 flags and writes its config with checksums.
//!
//! ```text
//! train_tokenizer --spm-train <path/to/spm_train> --input <corpus.txt> --output-dir <dir> --name <name>
//!                 --vocab-size <N> [--threads <1..12>]
//! ```
//!
//! The corpus is NFC-normalized first (spec §1.1 `externally_normalize_to: NFC`) into `<dir>/<name>.nfc.txt`,
//! which is removed afterwards. Outputs: `<dir>/<name>.model`, `<dir>/<name>.vocab`, and
//! `<dir>/<name>.json` (a `TokenizerConfig` with model/vocabulary checksums and flags).
//! The model passes the runtime contract check before config emission. `spm_train` built from the sources vendored
//! by `sentencepiece-sys` links `libsentencepiece_train.so`; run it with `LD_LIBRARY_PATH` set to that build's
//! `lib` directory (see `docs/references/tokenizer.md`).

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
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
    threads: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut spm_train = None;
    let mut input = None;
    let mut output_dir = None;
    let mut name = None;
    let mut vocab_size = None;
    let mut threads = 12;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--spm-train" => spm_train = Some(PathBuf::from(value)),
            "--input" => input = Some(PathBuf::from(value)),
            "--output-dir" => output_dir = Some(PathBuf::from(value)),
            "--name" => name = Some(value),
            "--vocab-size" => vocab_size = Some(value.parse::<usize>().map_err(|e| format!("--vocab-size: {e}"))?),
            "--threads" => {
                threads = value.parse::<usize>().map_err(|e| format!("--threads: {e}"))?;
                if !(1..=12).contains(&threads) {
                    return Err("--threads must be between 1 and 12".to_owned());
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        spm_train: spm_train.ok_or("--spm-train is required")?,
        input: input.ok_or("--input is required")?,
        output_dir: output_dir.ok_or("--output-dir is required")?,
        name: name.ok_or("--name is required")?,
        vocab_size: vocab_size.ok_or("--vocab-size is required")?,
        threads,
    })
}

fn run(args: &Args) -> Result<(), String> {
    std::fs::create_dir_all(&args.output_dir).map_err(|e| e.to_string())?;
    let input = std::fs::File::open(&args.input).map_err(|e| format!("{}: {e}", args.input.display()))?;
    let nfc_path = args.output_dir.join(format!("{}.nfc.txt", args.name));
    let output = std::fs::File::create(&nfc_path).map_err(|e| format!("{}: {e}", nfc_path.display()))?;
    let mut output = BufWriter::new(output);
    let mut input = BufReader::new(input);
    let mut line = String::new();
    while input.read_line(&mut line).map_err(|e| e.to_string())? != 0 {
        for ch in line.nfc() {
            let mut bytes = [0; 4];
            output.write_all(ch.encode_utf8(&mut bytes).as_bytes()).map_err(|e| e.to_string())?;
        }
        line.clear();
    }
    output.flush().map_err(|e| e.to_string())?;
    drop(output);
    let prefix = args.output_dir.join(&args.name);
    let mut flags = train_flags(args.vocab_size);
    flags.extend([
        "--hard_vocab_limit=true".to_owned(),
        "--allow_whitespace_only_pieces=true".to_owned(),
        "--split_by_unicode_script=true".to_owned(),
        "--split_by_whitespace=true".to_owned(),
        "--input_sentence_size=0".to_owned(),
        "--shuffle_input_sentence=false".to_owned(),
        "--seed_sentencepiece_size=4000000".to_owned(),
        "--max_sentence_length=16384".to_owned(),
        format!("--num_threads={}", args.threads),
    ]);
    let status = Command::new(&args.spm_train)
        .arg(format!("--input={}", nfc_path.display()))
        .arg(format!("--model_prefix={}", prefix.display()))
        .args(&flags)
        .status();
    std::fs::remove_file(&nfc_path).map_err(|e| format!("{}: {e}", nfc_path.display()))?;
    let status = status.map_err(|e| format!("{}: {e}", args.spm_train.display()))?;
    if !status.success() {
        return Err(format!("spm_train failed with {status}"));
    }
    let model_file = format!("{}.model", args.name);
    let tokenizer =
        SentencePieceTokenizer::open(&args.output_dir.join(&model_file)).map_err(|e| e.to_string())?;
    if tokenizer.vocab_size() != args.vocab_size {
        return Err(format!("requested {} pieces, got {}", args.vocab_size, tokenizer.vocab_size()));
    }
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


fn main() -> ExitCode {
    match parse_args().and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("train_tokenizer: {e}");
            ExitCode::FAILURE
        }
    }
}
