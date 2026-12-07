use std::collections::BTreeMap;
use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::{
    CheckedTrainingNegatives, Loader, LoaderState, ProductionExample, ProductionOptions,
    RelationExtractorConfig, TOKENIZER_CONFIG_FILE, apply_denoiser_precision, phase_gates,
    plan_query_microbatches, seed, source_training, triplet_plans,
};
use super::{Archive, ArchivedCase, TEMPLATE, assemble, require};
use crate::data::Record;
use crate::train::production_packing::PlannedMicrobatch;
use crate::train::{
    checkpoint_bundle, production_checkpoint, production_data, production_hardest,
    production_recovery,
};
use burn::prelude::*;
use dre_core::{Precision, gpu_device};
use dre_text::SentencePieceTokenizer;

const EVIDENCE_SHA256: &str = "5722a0df3c0ea61bee23350b871a05e4d38745e71b24eadc74aae1eab931bd9e";

const REPLAYS: [(&str, Option<&str>, &[&str]); 4] = [
    (
        "d32-exclusions",
        None,
        &["d32-exclusions", "d32-exclusions-1"],
    ),
    (
        "fp32-facts-v2",
        Some("b82fbaec915ef21d50c05d83430c37a78aedf707322a4fc91c95ccc8edc091c7"),
        &["facts", "facts-1", "facts-2"],
    ),
    (
        "fp32-tokens-v2",
        Some("1ebf0a4ef7320b8ffcb71aeb134849ea098915018cbb8645c09b8ff24bc95831"),
        &["tokens"],
    ),
    (
        "fp32-spans",
        Some("bce4ac1e3c3db7004393e87c6e4a1fc451a732660d65a8f83f8db34cd2a2cf8c"),
        &["spans", "spans-1"],
    ),
];

const BUNDLES: [(&str, &str, &str); 2] = [
    (
        "d32",
        "slot-born-v24-wave5/start-11180",
        "4682d07adf60315411724183e13ffa9362bb8621c40d52242491a7a84b5932d8",
    ),
    (
        "hardest",
        "work/v24-migrated-smoke/latest",
        "d0f89306656ce0510d05889faf27393568024569897651075f3141ee8ff6e4c3",
    ),
];

#[derive(Deserialize, Serialize)]
struct ExampleInput {
    record: Record,
    output_schema: String,
    trusted_facts: Option<Vec<[usize; 3]>>,
    checked_negatives: Option<Vec<[usize; 5]>>,
}

#[derive(Deserialize, Serialize)]
struct PackedInput {
    id: String,
    placement: Vec<Vec<usize>>,
    tokens: usize,
    queries: usize,
    oversized_document: bool,
}

impl PackedInput {
    fn plan(&self) -> PlannedMicrobatch {
        PlannedMicrobatch {
            placement: self.placement.clone(),
            tokens: self.tokens,
            slots_per_row: self.queries,
            oversized_document: self.oversized_document,
        }
    }
}

#[derive(Deserialize, Serialize)]
struct ReplayInput {
    archive: String,
    bundle: String,
    step: usize,
    rng_seed: u64,
    options: ProductionOptions,
    options_sha256: String,
    recovery_sha256: String,
    cases: Vec<PackedInput>,
    examples: Vec<ExampleInput>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let file = fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut buffer = BufWriter::new(file);
    serde_json::to_writer(&mut buffer, value).map_err(|error| error.to_string())?;
    buffer
        .write_all(b"\n")
        .and_then(|_| buffer.flush())
        .map_err(|error| error.to_string())
}

fn checksum(path: &Path) -> Result<String, String> {
    checkpoint_bundle::checksum(path).map_err(|error| error.to_string())
}

fn verify_digest(path: &Path, expected: &str) -> Result<(), String> {
    require(
        &path.display().to_string(),
        "SHA-256",
        checksum(path)?.as_str(),
        expected,
    )
}

fn archive(path: &Path) -> Result<Archive, String> {
    verify_digest(path, EVIDENCE_SHA256)?;
    let archive: Archive = read_json(path)?;
    require(
        "roster",
        "archive microbatches",
        archive.cases.len(),
        REPLAYS.iter().map(|(_, _, cases)| cases.len()).sum(),
    )?;
    Ok(archive)
}

fn archive_case<'a>(archive: &'a Archive, id: &str) -> Result<&'a ArchivedCase, String> {
    archive
        .cases
        .iter()
        .find(|case| case.id == id)
        .ok_or_else(|| format!("unknown microbatch {id}"))
}

fn read_prepared_replays(capture: &Path) -> Result<(Vec<ReplayInput>, Value), String> {
    let prepared = capture.join("prepared.json");
    let provenance: Value = read_json(&capture.join("provenance.json"))?;
    verify_digest(
        &prepared,
        provenance["prepared_sha256"]
            .as_str()
            .ok_or("missing prepared input checksum")?,
    )?;
    let replays: Vec<ReplayInput> = read_json(&prepared)?;
    require("roster", "replay count", replays.len(), REPLAYS.len())?;
    Ok((replays, provenance))
}

fn prepare_cases(
    replay: &ReplayInput,
    archive: &Archive,
    tokenizer: &SentencePieceTokenizer,
    config: &RelationExtractorConfig,
) -> Result<(Vec<ProductionExample>, Vec<PlannedMicrobatch>), String> {
    let labels = crate::schema_domain::native_label_indices(&config.ontology)?;
    let max_tokens = replay.options.loader_config().max_tokens;
    let examples = replay
        .examples
        .iter()
        .map(|input| {
            let mut example = production_data::prepare_example(
                input.record.clone(),
                tokenizer,
                &labels,
                max_tokens,
            )
            .map_err(|error| format!("{}: {error}", input.record.id))?
            .ok_or_else(|| format!("{} exceeds encoder capacity", input.record.id))?;
            example.output_schema.clone_from(&input.output_schema);
            example.trusted_facts.clone_from(&input.trusted_facts);
            example.checked_negatives = input.checked_negatives.clone().map(Into::into);
            crate::schema_domain::example_domain(config, &example)
                .map_err(|error| format!("{}: {error}", input.record.id))?;
            Ok::<_, String>(example)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let identity = production_recovery::batch_identity(&examples);
    let plans = replay
        .cases
        .iter()
        .map(|packed| {
            let saved = archive_case(archive, &packed.id)?;
            let plan = packed.plan();
            validate_plan(saved, &plan, &examples)?;
            require(
                &packed.id,
                "replay step",
                replay.step,
                saved.pre_update_step,
            )?;
            require(
                &packed.id,
                "reconstructed batch SHA-256",
                identity.as_str(),
                saved.batch_sha256.as_str(),
            )?;
            Ok::<_, String>(plan)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((examples, plans))
}

fn validate_plan(
    case: &ArchivedCase,
    plan: &PlannedMicrobatch,
    examples: &[ProductionExample],
) -> Result<(), String> {
    let id = &case.id;
    require(
        id,
        "packed rows",
        plan.placement.len(),
        case.physical_shape.batch,
    )?;
    require(id, "packed tokens", plan.tokens, case.physical_shape.tokens)?;
    require(
        id,
        "packed queries",
        plan.slots_per_row,
        case.physical_shape.queries,
    )?;
    require(
        id,
        "packed documents",
        plan.placement.iter().flatten().count(),
        case.documents.len(),
    )?;
    let mut saved = case.documents.iter();
    for (row, placement) in plan.placement.iter().enumerate() {
        let mut first_token = 0;
        for &index in placement {
            let actual = examples
                .get(index)
                .ok_or_else(|| format!("{id}: invalid example index {index}"))?;
            let expected = saved.next().unwrap();
            let tokens = actual.tokenized.len();
            require(
                id,
                "packed row and token offset",
                (row, first_token, tokens),
                (expected.row, expected.first_token, expected.tokens),
            )?;
            require(id, "record ID", &actual.record.id, &expected.id)?;
            require(
                id,
                "record SHA-256",
                actual.record.sha256(),
                expected.record_sha256.clone(),
            )?;
            first_token += tokens;
        }
    }
    Ok(())
}

fn prepare_bundle(
    source: &Path,
    destination: &Path,
    manifest_sha256: &str,
) -> Result<Value, String> {
    let manifest_file = source.join(checkpoint_bundle::MANIFEST_FILE);
    verify_digest(&manifest_file, manifest_sha256)?;
    let mut manifest: checkpoint_bundle::BundleManifest = read_json(&manifest_file)?;
    let files = [
        "config.json",
        "model.bpk",
        "tokenizer.json",
        "tokenizer.model",
    ];
    manifest
        .files
        .retain(|entry| files.contains(&entry.file.as_str()));
    require("bundle", "forward files", manifest.files.len(), files.len())?;
    let original: checkpoint_bundle::BundleManifest = read_json(&manifest_file)?;
    let resume = original
        .files
        .iter()
        .find(|entry| entry.file == "resume.json")
        .ok_or("missing resume checksum")?;
    verify_digest(&source.join(&resume.file), &resume.sha256)?;
    fs::create_dir(destination).map_err(|error| error.to_string())?;
    for entry in &manifest.files {
        let target = destination.join(&entry.file);
        fs::copy(source.join(&entry.file), &target)
            .map_err(|error| format!("{}: {error}", target.display()))?;
        verify_digest(&target, &entry.sha256)?;
    }
    write_json(
        &destination.join(checkpoint_bundle::MANIFEST_FILE),
        &manifest,
    )?;
    Ok(json!({"original_manifest_sha256": manifest_sha256, "resume_sha256": resume.sha256}))
}

fn prepare_replay(
    experiments: &Path,
    capture: &Path,
    archive: &Archive,
    replay: &str,
    batch_digest: Option<&str>,
    ids: &[&str],
    bundle: (&str, &str, &str),
) -> Result<ReplayInput, String> {
    let original_bundle = experiments.join(bundle.1);
    let source_case = experiments.join("work/v24-b682-gate/cases").join(replay);
    let recovery_path = source_case
        .join("train")
        .join(production_recovery::JOURNAL_FILE);
    let options_file = source_case.join("options.json");
    let options: ProductionOptions = read_json(&options_file)?;
    let copy = &capture.join(bundle.0);
    let config = RelationExtractorConfig::from_bundle_value(read_json(&copy.join("config.json"))?)?;
    require(replay, "precision", options.precision, Precision::Fp32)?;
    require(
        replay,
        "encoder freeze setting",
        config.train.freeze_encoder,
        options.freeze_encoder,
    )?;
    let resume =
        production_checkpoint::read_resume(&original_bundle).map_err(|error| error.to_string())?;
    let mut loader_config = options.loader_config();
    loader_config.tokenizer_config = copy.join(TOKENIZER_CONFIG_FILE);
    loader_config.allocation_recovery = Some(recovery_path.clone());
    let mut examples = if let Some(expected) = batch_digest {
        let batch = experiments
            .join("work/v24-final-gate/cases")
            .join(replay)
            .join("batch.json");
        verify_digest(&batch, expected)?;
        verify_digest(&source_case.join("batch.json"), expected)?;
        production_hardest::replay_batch(&batch, &loader_config, &config.ontology)?
    } else {
        let mut state: LoaderState =
            serde_json::from_value(resume.loader).map_err(|error| error.to_string())?;
        let mut saved_config = state.config.clone();
        saved_config.tokenizer_config = loader_config.tokenizer_config.clone();
        saved_config.allocation_recovery = loader_config.allocation_recovery.clone();
        require(
            replay,
            "loader data and sampling settings",
            &saved_config,
            &loader_config,
        )?;
        state.config = saved_config;
        let mut loader = Loader::restore(loader_config.clone(), &config.ontology, state)?;
        let mut batch = Vec::new();
        for _ in 0..options.accumulation {
            batch.extend(loader.next_batch()?);
        }
        batch
    };
    if let Some(input) = &options.checked_training_negatives {
        let mut negatives = CheckedTrainingNegatives::load(input, &config)?;
        for example in &mut examples {
            negatives.attach(example, &config)?;
        }
    }
    let identity = production_recovery::batch_identity(&examples);
    let max_slots = options.slot_limit()?;
    let limits = options.packing_limits(&config);
    let recovery = production_recovery::RecoveryJournal::read(Some(&recovery_path))?;
    let plans = production_recovery::constrain_plans(
        triplet_plans(&examples, &limits, max_slots)?,
        &examples,
        &limits,
        recovery.batches.get(&identity),
        |_| max_slots,
        plan_query_microbatches,
    )?;
    require(replay, "microbatches", plans.len(), ids.len())?;
    let mut cases = Vec::new();
    for (&id, plan) in ids.iter().zip(plans) {
        let saved = archive_case(archive, id)?;
        require(id, "replay identity", saved.archive.as_str(), replay)?;
        require(
            id,
            "pre-update step",
            resume.next_step,
            saved.pre_update_step,
        )?;
        require(
            id,
            "batch SHA-256",
            identity.as_str(),
            saved.batch_sha256.as_str(),
        )?;
        validate_plan(saved, &plan, &examples)?;
        cases.push(PackedInput {
            id: id.into(),
            placement: plan.placement,
            tokens: plan.tokens,
            queries: plan.slots_per_row,
            oversized_document: plan.oversized_document,
        });
    }
    Ok(ReplayInput {
        archive: replay.into(),
        bundle: bundle.0.into(),
        step: resume.next_step,
        rng_seed: resume.rng_seed,
        options,
        options_sha256: checksum(&options_file)?,
        recovery_sha256: checksum(&recovery_path)?,
        cases,
        examples: examples
            .into_iter()
            .map(|example| ExampleInput {
                record: example.record,
                output_schema: example.output_schema,
                trusted_facts: example.trusted_facts,
                checked_negatives: example.checked_negatives.map(|tuples| tuples.to_vec()),
            })
            .collect(),
    })
}

#[test]
#[ignore = "prepares pinned checkpoint and batch copies on CPU"]
fn prepare_h162_roster_cpu() {
    fn run() -> Result<(), String> {
        require(
            "CPU preparation",
            "CUDA visibility",
            std::env::var("CUDA_VISIBLE_DEVICES").as_deref().ok(),
            Some(""),
        )?;
        let experiments =
            PathBuf::from(std::env::var("DRE_H162_EXPERIMENTS").map_err(|e| e.to_string())?);
        let work = PathBuf::from(std::env::var("DRE_H162_WORK").map_err(|e| e.to_string())?);
        let capture = work.join("roster-capture");
        let archive = archive(&work.join("recovered-roster-evidence.json"))?;
        fs::create_dir(&capture).map_err(|error| format!("{}: {error}", capture.display()))?;
        let mut bundle_evidence = BTreeMap::new();
        for (name, original, digest) in BUNDLES {
            bundle_evidence.insert(
                name,
                prepare_bundle(&experiments.join(original), &capture.join(name), digest)?,
            );
        }
        let mut replays = Vec::new();
        for (replay, batch, ids) in REPLAYS {
            let bundle = if batch.is_none() {
                BUNDLES[0]
            } else {
                BUNDLES[1]
            };
            replays.push(prepare_replay(
                &experiments,
                &capture,
                &archive,
                replay,
                batch,
                ids,
                bundle,
            )?);
            println!("{replay} verified with {} microbatches", ids.len());
        }
        write_json(&capture.join("prepared.json"), &replays)?;
        write_json(
            &capture.join("provenance.json"),
            &json!({
                "archive_sha256": EVIDENCE_SHA256, "bundles": bundle_evidence,
                "prepared_sha256": checksum(&capture.join("prepared.json"))?,
            }),
        )
    }
    run().unwrap();
}

#[test]
#[ignore = "checks the prepared H162 replay inputs with CUDA hidden"]
fn verify_h162_prepared_records_cpu() {
    fn run() -> Result<(), String> {
        require(
            "CPU replay verification",
            "CUDA visibility",
            std::env::var("CUDA_VISIBLE_DEVICES").as_deref().ok(),
            Some(""),
        )?;
        let work = PathBuf::from(std::env::var("DRE_H162_WORK").map_err(|e| e.to_string())?);
        let archive = archive(&work.join("recovered-roster-evidence.json"))?;
        let capture = work.join("roster-capture");
        let (replays, _) = read_prepared_replays(&capture)?;
        let mut documents = 0;
        let mut cases = 0;
        let mut gold_facts = 0;
        let mut absent_sets = 0;
        let mut checked_tuples = 0;
        for (name, _, _) in BUNDLES {
            let bundle = capture.join(name);
            let config = RelationExtractorConfig::from_bundle_value(read_json(
                &bundle.join("config.json"),
            )?)?;
            config.validate().map_err(|error| error.to_string())?;
            let manifest = read_json(&bundle.join(checkpoint_bundle::MANIFEST_FILE))?;
            let (_, tokenizer) =
                checkpoint_bundle::load_bundle_tokenizer(&bundle, &config, &manifest)
                    .map_err(|error| error.to_string())?;
            for replay in replays.iter().filter(|replay| replay.bundle == name) {
                let (mut examples, plans) = prepare_cases(replay, &archive, &tokenizer, &config)?;
                let mut negatives = replay
                    .options
                    .checked_training_negatives
                    .as_ref()
                    .map(|input| CheckedTrainingNegatives::load(input, &config))
                    .transpose()?;
                for example in &mut examples {
                    let saved = example.checked_negatives.take();
                    if let Some(negatives) = &mut negatives {
                        negatives.attach(example, &config)?;
                    }
                    require(
                        &example.record.id,
                        "checked negative attachment",
                        example.checked_negatives.as_deref(),
                        saved.as_deref(),
                    )?;
                }
                for (packed, plan) in replay.cases.iter().zip(&plans) {
                    let saved = archive_case(&archive, &packed.id)?;
                    for (&index, expected) in plan.placement.iter().flatten().zip(&saved.documents)
                    {
                        let example = &examples[index];
                        let scope = format!("{}/{}", packed.id, example.record.id);
                        let (gold, absent) =
                            source_training::roster_reference_counts(example, &config)
                                .map_err(|error| format!("{scope}: {error}"))?;
                        require(&scope, "gold facts", gold, expected.gold_count)?;
                        require(
                            &scope,
                            "document absent sets",
                            absent,
                            expected.document_absent_sets,
                        )?;
                        documents += 1;
                        gold_facts += gold;
                        absent_sets += absent;
                        checked_tuples +=
                            example.checked_negatives.as_deref().map_or(0, <[_]>::len);
                    }
                    cases += 1;
                    println!("{} validated {} records", packed.id, saved.documents.len());
                }
            }
        }
        require(
            "roster",
            "validated microbatches",
            cases,
            archive.cases.len(),
        )?;
        require("roster", "validated documents", documents, 52)?;
        println!(
            "{documents} occurrences, {gold_facts} gold facts, {absent_sets} document absent sets, {checked_tuples} explicitly attached checked negative tuples"
        );
        Ok(())
    }
    run().unwrap();
}

#[test]
#[ignore = "H162 roster capture requires the exclusive CUDA window"]
fn capture_h162_roster_gpu() {
    fn run() -> Result<(), String> {
        require(
            "roster capture",
            "GPU test selection",
            std::env::var("DRE_TEST_GPU").as_deref().ok(),
            Some("1"),
        )?;
        require(
            "roster capture",
            "backend selection",
            std::env::var("BURN_DEVICE").as_deref().ok(),
            Some("cuda"),
        )?;
        if std::env::var("CUDA_VISIBLE_DEVICES")
            .is_ok_and(|value| value.is_empty() || value == "-1")
        {
            return Err("CUDA is hidden".into());
        }
        let work = PathBuf::from(std::env::var("DRE_H162_WORK").map_err(|e| e.to_string())?);
        let output = PathBuf::from(
            std::env::var("DRE_H162_EXACT_ROSTER_OUTPUT").map_err(|e| e.to_string())?,
        );
        let archive = archive(&work.join("recovered-roster-evidence.json"))?;
        let capture = work.join("roster-capture");
        let (replays, provenance) = read_prepared_replays(&capture)?;

        let start = Instant::now();
        let device = gpu_device();
        let mut observations = BTreeMap::new();
        for (name, _, _) in BUNDLES {
            let bundle = checkpoint_bundle::load_bundle(&capture.join(name), &device)
                .map_err(|error| error.to_string())?;
            let mut config = bundle.config;
            let mut model = bundle.model;
            let tokenizer = bundle.tokenizer;
            let inputs = replays
                .iter()
                .filter(|r| r.bundle == name)
                .map(|replay| {
                    let (examples, plans) = prepare_cases(replay, &archive, &tokenizer, &config)?;
                    Ok::<_, String>((replay, examples, plans))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let first = inputs
                .first()
                .ok_or_else(|| format!("no replay for {name}"))?
                .0;
            let options = &first.options;
            apply_denoiser_precision(&mut config, &mut model, options.precision, &device);
            config.span_prior.precision = options.precision;
            model.mention_head.set_precision(options.precision);
            model = phase_gates(model, options.phase);
            let pad = tokenizer.special_id("<pad>").ok_or("no pad token")?;
            let inventory = model.prepare_relation_inventory(
                &tokenizer,
                &config.ontology.relations,
                &device,
            )?;
            let relations = source_training::relation_embeddings(&model, &inventory, None);
            for (replay, examples, plans) in inputs {
                let options = &replay.options;
                require(
                    &replay.archive,
                    "replay precision",
                    options.precision,
                    first.options.precision,
                )?;
                require(
                    &replay.archive,
                    "replay phase",
                    options.phase,
                    first.options.phase,
                )?;
                require(
                    &replay.archive,
                    "encoder freeze setting",
                    options.freeze_encoder,
                    first.options.freeze_encoder,
                )?;
                let identity = production_recovery::batch_identity(&examples);
                for (micro, (packed, plan)) in replay.cases.iter().zip(&plans).enumerate() {
                    let started = Instant::now();
                    println!(
                        "{} start at {:.3} s",
                        packed.id,
                        start.elapsed().as_secs_f64()
                    );
                    device.seed(seed(replay.rng_seed, replay.step, micro));
                    let observation = source_training::observe_roster(
                        &model,
                        &config,
                        &examples,
                        plan,
                        options.slot_limit()?,
                        options.call_limit()?,
                        options.own_trajectory_probability(replay.step),
                        replay.step,
                        replay.rng_seed,
                        pad,
                        &relations,
                        &device,
                    )?;
                    device.sync().map_err(|error| format!("{error:?}"))?;
                    println!(
                        "{}",
                        json!({
                            "case": packed.id, "seconds": started.elapsed().as_secs_f64(),
                            "batch_sha256": identity, "observation": observation,
                        })
                    );
                    require(
                        &packed.id,
                        "unique replay",
                        observations
                            .insert(packed.id.clone(), observation)
                            .is_none(),
                        true,
                    )?;
                }
            }
        }
        let mut exact = assemble(
            &archive,
            &observations,
            serde_json::from_str(TEMPLATE).map_err(|error| error.to_string())?,
        )?;
        exact["roster_capture"] = json!({
            "provenance": provenance, "capture_seconds": start.elapsed().as_secs_f64(),
        });
        write_json(&output, &exact)
    }
    run().unwrap();
}
