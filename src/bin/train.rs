//! Trains one phase on the synthetic multilingual task and writes a checkpoint bundle.
//!
//! ```sh
//! cargo run --release --bin train -- --phase 1 --steps 300 --batch 4 --max-tokens 128 --output runs/p1
//! cargo run --release --bin train -- --phase 2 --steps 200 --batch 4 --max-tokens 128 --init runs/p1 --output runs/p2
//! ```
//!
//! Options: `--warmup N` (default steps/10), `--eval-interval N` (default 100, 0 = only at the end),
//! `--train-documents N`, `--heldout-documents N`, `--lr X` (default spec 2e-4), `--tokenizer <config.json>`
//! (default: the dre-text fixture model), `--lngram-tables-reference-rule` (official Lngram table group:
//! learning rate × 5, decay 0; off by default), `--export-heldout N` (write the first N held-out documents with
//! entity mentions and gold relations to `<output>/heldout/`), `--no-packing` (one document per row; packing
//! is on by default), `--packed-row-tokens N` (packed row capacity, default 256), `--quiet`.

use std::path::PathBuf;
use std::process::ExitCode;

use diffusion_relation_extractor::{Phase, TrainOptions, TrainReport, fixture_tokenizer_config, train};

fn usage() -> &'static str {
    "usage: train --phase 1|2 --steps N --batch B --max-tokens T --output DIR [--init BUNDLE] [--warmup N] \
     [--eval-interval N] [--train-documents N] [--heldout-documents N] [--lr X] [--tokenizer CONFIG] \
     [--lngram-tables-reference-rule] [--export-heldout N] [--no-packing] [--packed-row-tokens N] [--quiet]"
}

fn parse() -> Result<TrainOptions, String> {
    let mut args = std::env::args().skip(1);
    let (mut phase, mut steps, mut batch, mut max_tokens, mut output) = (None, None, None, None, None);
    let mut options = TrainOptions {
        phase: Phase::Baseline,
        steps: 0,
        batch: 0,
        max_tokens: 0,
        pack_documents: None,
        packed_row_tokens: None,
        output: PathBuf::new(),
        init: None,
        tokenizer: fixture_tokenizer_config(),
        warmup_steps: 0,
        eval_interval: 100,
        train_documents: None,
        heldout_documents: None,
        learning_rate: None,
        lngram_tables_reference_rule: false,
        verbose: true,
        export_heldout: 0,
    };
    let mut warmup = None;
    while let Some(flag) = args.next() {
        if flag == "--quiet" {
            options.verbose = false;
            continue;
        }
        if flag == "--lngram-tables-reference-rule" {
            options.lngram_tables_reference_rule = true;
            continue;
        }
        if flag == "--no-packing" {
            options.pack_documents = Some(false);
            continue;
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let number = |value: &str| value.parse::<usize>().map_err(|_| format!("{flag}: {value} is not a number"));
        match flag.as_str() {
            "--phase" => {
                phase = Some(
                    value
                        .parse::<u8>()
                        .ok()
                        .and_then(Phase::from_number)
                        .ok_or_else(|| format!("--phase: {value} is not 1 or 2"))?,
                )
            }
            "--steps" => steps = Some(number(&value)?),
            "--batch" => batch = Some(number(&value)?),
            "--max-tokens" => max_tokens = Some(number(&value)?),
            "--output" => output = Some(PathBuf::from(value)),
            "--init" => options.init = Some(PathBuf::from(value)),
            "--warmup" => warmup = Some(number(&value)?),
            "--eval-interval" => options.eval_interval = number(&value)?,
            "--train-documents" => options.train_documents = Some(number(&value)?),
            "--heldout-documents" => options.heldout_documents = Some(number(&value)?),
            "--lr" => options.learning_rate = Some(value.parse().map_err(|_| format!("--lr: {value} is not a number"))?),
            "--tokenizer" => options.tokenizer = PathBuf::from(value),
            "--export-heldout" => options.export_heldout = number(&value)?,
            "--packed-row-tokens" => options.packed_row_tokens = Some(number(&value)?),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    options.phase = phase.ok_or("--phase is required")?;
    options.steps = steps.ok_or("--steps is required")?;
    options.batch = batch.ok_or("--batch is required")?;
    options.max_tokens = max_tokens.ok_or("--max-tokens is required")?;
    options.output = output.ok_or("--output is required")?;
    options.warmup_steps = warmup.unwrap_or((options.steps / 10).max(1));
    Ok(options)
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * fraction).round() as usize]
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), v| (sum + v, count + 1));
    if count == 0 { f64::NAN } else { sum / count as f64 }
}

fn summarize(report: &TrainReport) {
    let steps = &report.steps;
    let window = (steps.len() / 10).max(1);
    let first = mean(steps.iter().take(window).map(|s| s.loss));
    let last = mean(steps.iter().rev().take(window).map(|s| s.loss));
    println!("--- summary ---");
    println!(
        "documents: {} train, {} held-out; language sampling target: {}",
        report.train_documents,
        report.heldout_documents,
        report.language_target.iter().map(|(l, q)| format!("{l}={q:.3}")).collect::<Vec<_>>().join(" ")
    );
    println!("loss: mean of first {window} steps {first:.4}, mean of last {window} steps {last:.4}");
    let quarter = (steps.len() / 4).max(1);
    for (index, chunk) in steps.chunks(quarter).enumerate() {
        println!(
            "  steps {:>4}-{:>4}: mean loss {:.4}, mean grad norm {:.3}",
            index * quarter,
            index * quarter + chunk.len() - 1,
            mean(chunk.iter().map(|s| s.loss)),
            mean(chunk.iter().map(|s| s.gradient_norm))
        );
    }
    println!("first step: {:.2}s", steps[0].seconds);
    if steps.len() > 1 {
        let mut warm: Vec<f64> = steps[1..].iter().map(|s| s.seconds).collect();
        warm.sort_by(f64::total_cmp);
        println!(
            "step time after the first step: median {:.3}s, p10 {:.3}s, p90 {:.3}s ({} steps)",
            percentile(&warm, 0.5),
            percentile(&warm, 0.1),
            percentile(&warm, 0.9),
            warm.len()
        );
    }
    let resident: Vec<u64> = steps.iter().filter_map(|s| s.driver_memory.map(|m| m.resident_bytes)).collect();
    match resident.iter().max() {
        Some(peak) => println!(
            "driver-resident memory, post-step snapshots: last {:.0} MiB, largest {:.0} MiB",
            *resident.last().unwrap() as f64 / 1048576.0,
            *peak as f64 / 1048576.0
        ),
        None => println!("driver-resident memory: no DRM fdinfo memory keys readable"),
    }
    for evaluation in &report.evaluations {
        println!("held-out after step {}: {}", evaluation.step, evaluation.metrics.summary());
    }
    println!(
        "bundle: {} (phase {}, self-conditioning converged at {:?})",
        report.bundle.display(),
        report.manifest.phase,
        report.manifest.self_conditioning_converged_at
    );
}

fn main() -> ExitCode {
    let options = match parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}\n{}", usage());
            return ExitCode::from(2);
        }
    };
    match train(&options) {
        Ok(report) => {
            summarize(&report);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("training failed: {error}");
            ExitCode::FAILURE
        }
    }
}
