//! Fixed-weight replay for H162 Test 1. The action and penalty probe lives with extraction.
use std::io::{BufWriter, Write};

use burn::prelude::Tensor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    Counts, Options, PathBuf, ProductionExample, cohort, digest, extract_batch,
    process_memory_report, score, write_atomic,
};
use crate::eval::diffusion::{DiffusionDocument, OutputStep};
use crate::extract::h162_test1::{ReplayVariant, with_replay};
use crate::extract::{ExtractionExit, ExtractionMode, Extractor};
use crate::train::checkpoint_bundle::{MANIFEST_FILE, checksum};

const STEP: usize = 11232;
const MANIFEST_SHA256: &str = "fd5c6cc3a875273ee9f7b0fd3efddddb6f6387ac22d20f9e08e0effe3739e211";
const NATIVE54_SHA256: &str = "cfebfaef3b4dd45c42a6c5b5feb0f6cd06fd7fdc905d85fe2e842f14a097476f";
const SCHEMA_PIN_SHA256: &str = "cc1031e85f43dc327d436326c0a2342f351b89ff85e4d5a4c52b807010083644";
const DOCUMENTS: [usize; 11] = [2, 3, 4, 5, 6, 14, 16, 17, 18, 29, 34];
// The two shortest archived complete documents, selected before the candidate runs.
const ATTRIBUTION_DOCUMENTS: [usize; 2] = [14, 2];
const THREADS: usize = 1;
const TRAJECTORIES: usize = 4;
const MAX_CALLS: usize = 320;
const MAX_SLOTS: usize = 256;
const RELEASE: &str = "step-11232-window-approved";

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RecordIdentity {
    id: String,
    language: String,
    record_sha256: String,
    source: String,
}

impl RecordIdentity {
    fn from_example(example: &ProductionExample) -> Self {
        Self {
            id: example.record.id.clone(),
            language: example.record.language.clone(),
            record_sha256: example.record.sha256(),
            source: example.record.source.clone(),
        }
    }

    fn with(&self, additions: Value) -> Value {
        let mut row = json!(self);
        row.as_object_mut()
            .unwrap()
            .extend(additions.as_object().unwrap().clone());
        row
    }
}

#[derive(Deserialize)]
struct PinnedDocument {
    document_index: usize,
    #[serde(flatten)]
    identity: RecordIdentity,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Settings {
    #[serde(rename = "DRE_COMPONENT_PROFILE")]
    component_profile: String,
    threads: usize,
    trajectories: usize,
    max_calls: usize,
    max_slots: usize,
}

#[derive(Deserialize)]
struct SchemaPin {
    model_sha256: String,
    cohort_sha256: String,
    baseline_sha256: String,
    document_count: usize,
    document_identity_fields: Vec<String>,
    settings: Settings,
    documents: Vec<PinnedDocument>,
}

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .into()
}

fn settings() -> Settings {
    Settings {
        component_profile: "1".into(),
        threads: THREADS,
        trajectories: TRAJECTORIES,
        max_calls: MAX_CALLS,
        max_slots: MAX_SLOTS,
    }
}

fn read_pin() -> SchemaPin {
    let path = env_path("DRE_H162_TEST1_SCHEMA_PIN");
    let bytes = std::fs::read(path).expect("frozen Test 1 identity manifest");
    assert_eq!(
        digest(&bytes),
        SCHEMA_PIN_SHA256,
        "identity manifest changed"
    );
    let pin: SchemaPin = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(pin.model_sha256, MANIFEST_SHA256);
    assert_eq!(pin.document_count, DOCUMENTS.len());
    assert_eq!(
        pin.document_identity_fields,
        ["id", "source", "language", "record_sha256"]
    );
    assert_eq!(pin.settings, settings());
    assert!(
        pin.documents
            .iter()
            .map(|row| row.document_index)
            .eq(DOCUMENTS)
    );
    let identities: Vec<_> = pin.documents.iter().map(|row| &row.identity).collect();
    assert_eq!(
        digest(&serde_json::to_vec(&identities).unwrap()),
        pin.cohort_sha256
    );
    assert_eq!(
        checksum(&env_path("DRE_H162_TEST1_BASELINE")).unwrap(),
        pin.baseline_sha256,
        "registered baseline report changed"
    );
    pin
}

fn write_line(writer: &mut impl Write, row: &Value) {
    serde_json::to_writer(&mut *writer, row).expect("serialize Test 1 evidence");
    writer.write_all(b"\n").expect("write Test 1 evidence");
    writer.flush().expect("retain Test 1 evidence");
}

fn d9_row(step: &OutputStep) -> Value {
    let nll = |log_mass: f64, assigned| {
        (assigned > 0 && log_mass.is_finite()).then(|| -log_mass / assigned as f64)
    };
    let coverage = |assigned| {
        (step.reference_targets > 0).then(|| assigned as f64 / step.reference_targets as f64)
    };
    json!({
        "call": step.gold_call,
        "readout_call": step.step,
        "counts": {"tp": step.counts[0], "fp": step.counts[1], "fn_": step.counts[2]},
        "judged_f1": step.realised_f1_sum,
        "gold_targets": step.reference_targets,
        "fixed_gold_nll": nll(step.labelled_log_p_sum, step.labelled_facts),
        "fixed_log_p_sum": step.labelled_log_p_sum,
        "fixed_assigned": step.labelled_facts,
        "fixed_coverage": coverage(step.labelled_facts),
        "rematched_gold_nll": nll(step.rematched_log_p_sum, step.rematched_assigned),
        "rematched_log_p_sum": step.rematched_log_p_sum,
        "rematched_assigned": step.rematched_assigned,
        "rematched_coverage": coverage(step.rematched_assigned),
        "rematched_moved_targets": step.rematched_moved_targets,
        "cost_matched_gold_nll": nll(step.cost_matched_log_p_sum, step.cost_matched_assigned),
        "cost_matched_log_p_sum": step.cost_matched_log_p_sum,
        "cost_matched_assigned": step.cost_matched_assigned,
        "cost_matched_coverage": coverage(step.cost_matched_assigned),
        "emitted": step.emitted_slots,
        "unjudged": step.unjudged_slots,
        "drawn": step.drawn_facts,
        "pooled": step.pooled_facts,
        "chosen": step.chosen_size_sum
    })
}

fn emitted_facts(readout: &crate::extract::StepReadout) -> Vec<Value> {
    readout
        .facts
        .iter()
        .filter(|fact| fact.emitted)
        .map(|fact| {
            let subject = fact
                .subject_span
                .expect("an emitted fact has a subject span");
            let object = fact
                .object_span
                .expect("an emitted fact has an object span");
            json!([
                [subject.start(), subject.end()],
                fact.predicate_id,
                [object.start(), object.end()]
            ])
        })
        .collect()
}

fn named_exit(exit: &Value) -> Value {
    match exit.as_str() {
        Some("natural_stop") => json!("NaturalStop"),
        Some("capacity") => json!("Capacity"),
        Some("call_cap") => json!("CallCap"),
        Some("deadline") => json!("Deadline"),
        _ => exit.clone(),
    }
}

struct DocumentReplay {
    counts: Counts,
    calls: usize,
    seconds: f64,
    failures: usize,
    receipt: Value,
}

fn replay_document(
    extractor: &Extractor,
    relations: &Tensor<2>,
    options: &Options,
    example: &ProductionExample,
    pin: &PinnedDocument,
    variant: ReplayVariant,
) -> DocumentReplay {
    let started = std::time::Instant::now();
    let (outputs, events) = with_replay(variant, || {
        extract_batch(
            extractor,
            relations,
            std::slice::from_ref(example),
            ExtractionMode::ProposedEntities,
            true,
            &|example| options.limits(None, example),
        )
    });
    let [output] = <[_; 1]>::try_from(outputs)
        .ok()
        .expect("one extraction result");
    let (extraction, gold) =
        output.unwrap_or_else(|error| panic!("document {}: {error}", pin.document_index));
    let gold = gold.expect("gold likelihood on every completed document");
    dre_core::gpu_device()
        .sync()
        .expect("document synchronization");
    let wall_seconds = started.elapsed().as_secs_f64();

    let counts = score(example, &extraction, &extractor.config, false);
    let diffusion =
        DiffusionDocument::from_extraction(example, &extraction, &extractor.config, Some(&gold))
            .unwrap();
    let first = diffusion.steps.first().expect("first legal output");
    let last = diffusion.steps.last().expect("terminal legal output");
    let calls = extraction.refinement.steps.len();
    let seconds = extraction.elapsed_ms / 1000.0;
    assert_eq!(first.step, 1);
    assert_eq!(last.step, calls);
    assert_eq!(last.counts, [counts.tp, counts.fp, counts.fn_]);
    assert!(seconds.is_finite() && seconds > 0.0);

    let natural_stops = extraction
        .refinement
        .steps
        .iter()
        .map(|call| call.natural_stops)
        .sum::<u64>();
    let call_caps = extraction
        .refinement
        .steps
        .iter()
        .map(|call| call.call_caps)
        .sum::<u64>();
    let capacity_exits = extraction
        .refinement
        .steps
        .iter()
        .map(|call| call.capacity_exits)
        .sum::<u64>();
    let deadline_exits = extraction
        .refinement
        .steps
        .iter()
        .map(|call| call.deadline_exits)
        .sum::<u64>();
    let source_changes = extraction
        .step_checks
        .iter()
        .filter(|call| !call.source_unchanged || !call.input_ids_unchanged)
        .count();
    let rows = |kind: &str| {
        events
            .iter()
            .filter(|event| event["kind"] == kind)
            .collect::<Vec<_>>()
    };
    let trajectory_calls = rows("h162_trajectory");
    let revision_continued_calls = trajectory_calls
        .iter()
        .filter(|event| event["revision_continued"] == true)
        .count();
    let mut trace_failures = trajectory_calls
        .iter()
        .filter(|event| {
            event["document"] != pin.identity.id || !event["revision_continued"].is_boolean()
        })
        .count();
    let mut terminal_draws = Vec::with_capacity(TRAJECTORIES);
    for trajectory in 0..TRAJECTORIES {
        let calls: Vec<_> = trajectory_calls
            .iter()
            .copied()
            .filter(|event| event["trajectory"].as_u64() == Some(trajectory as u64))
            .collect();
        let valid_calls = calls.iter().enumerate().all(|(index, event)| {
            event["call"].as_u64() == Some((index + 1) as u64)
                && event["exit"].is_null() == (index + 1 < calls.len())
        });
        trace_failures += usize::from(calls.is_empty() || !valid_calls);
        terminal_draws.extend(calls.last().copied());
    }
    let readouts = rows("h162_readout");
    let terminal_readout = extraction.step_readouts.last().unwrap();
    if pin.document_index == 17 {
        let valid_readouts = readouts.len() == calls
            && readouts.iter().enumerate().all(|(index, row)| {
                row["call"].as_u64() == Some((index + 1) as u64)
                    && row["terminal"].as_bool() == Some(index + 1 == calls)
                    && row["emitted"].is_array()
            });
        trace_failures += usize::from(!valid_readouts);
        trace_failures += usize::from(
            readouts
                .last()
                .is_none_or(|row| row["emitted"] != json!(emitted_facts(terminal_readout))),
        );
    }
    let field_trace: Vec<_> = rows("h162_field_trace")
        .into_iter()
        .filter(|event| event["trajectory"] == 0 && event["slot"] == 9 && event["field"] == 4)
        .collect();
    let call_rows: Vec<_> = (1..=calls)
        .map(|call| {
            let trajectories: Vec<_> = trajectory_calls.iter().filter(|event| event["call"] == call)
            .map(|event| {
                let exit = named_exit(&event["exit"]);
                let mut row = json!({
                    "trajectory": event["trajectory"],
                    "decision": event["decision"],
                    "newborns": event["newborns"],
                    "revision_continued": event["revision_continued"],
                    "cap_terminal": event["cap_terminal"].as_bool().unwrap_or(exit == "CallCap"),
                    "terminal_draw": !exit.is_null(),
                    "exit_kind": exit
                });
                if pin.document_index == 3 && event["trajectory"] == 0 {
                    let trace = field_trace.iter().find(|field| field["call"] == call);
                    let slot_count = event["first_newborn_id"].as_u64().unwrap_or_default()
                        + event["newborns"].as_u64().unwrap_or_default();
                    trace_failures += usize::from(slot_count > 9 && trace.is_none());
                    row["slot_9_field_4"] = json!({
                        "released": trace.is_some_and(|field| field["released"] == true),
                        "held_byte": trace.map(|field| &field["held_byte"]),
                        "returned_byte": trace.map(|field| &field["returned_byte"])
                    });
                }
                row
            }).collect();
            let mut row = json!({"call": call, "trajectories": trajectories});
            if pin.document_index == 17 {
                row["emitted_facts"] = readouts
                    .iter()
                    .find(|event| event["call"] == call)
                    .map_or(Value::Null, |event| event["emitted"].clone());
            }
            row
        })
        .collect();
    let event_failures = events
        .iter()
        .filter_map(|event| event["contract_failures"].as_u64())
        .sum::<u64>();
    let failures = source_changes
        + trace_failures
        + revision_continued_calls
        + (call_caps + deadline_exits + event_failures) as usize
        + usize::from(
            natural_stops + call_caps + capacity_exits + deadline_exits != TRAJECTORIES as u64,
        )
        + usize::from(matches!(
            extraction.termination,
            ExtractionExit::CallCap | ExtractionExit::Deadline
        ));

    let receipt = pin.identity.with(json!({
        "kind": "document",
        "document_index": pin.document_index,
        "tokens": example.tokenized.len(),
        "labelled_facts": gold.labelled_facts,
        "counts": {"tp": counts.tp, "fp": counts.fp, "fn_": counts.fn_},
        "calls": call_rows,
        "terminal_calls": calls,
        "extraction_elapsed_ms": extraction.elapsed_ms,
        "extraction_seconds": seconds,
        "gold_measurement_seconds": gold.elapsed_ms / 1000.0,
        "seconds_including_gold_diagnostics": wall_seconds,
        "model_sampling_seed": extractor.config.train.sampling_seed,
        "d9": {
            "first": d9_row(first),
            "growth_free": diffusion.settled_steps.first().map(d9_row),
            "growth_free_terminal": diffusion.settled_steps.last().map(d9_row),
            "last": d9_row(last)
        },
        "termination": extraction.termination,
        "natural_stops": natural_stops,
        "call_caps": call_caps,
        "capacity_exits": capacity_exits,
        "deadline_exits": deadline_exits,
        "revision_continued_calls": revision_continued_calls,
        "contract_failures": failures,
        "source_checks": extraction.step_checks,
        "first_readout": extraction.step_readouts.first(),
        "terminal_readout": terminal_readout,
        "terminal_emitted": emitted_facts(terminal_readout),
        "readouts": readouts,
        "field_trace": field_trace,
        "terminal_draws": terminal_draws,
        "growth_free_readout": extraction.settled_readout,
        "terminal_gold": gold.calls.last(),
        "gold_likelihood": gold,
        "judged_emitted_facts": diffusion.rows,
        "refinement": extraction.refinement,
        "events": events,
        "memory": process_memory_report(),
    }));
    DocumentReplay {
        counts,
        calls,
        seconds,
        failures,
        receipt,
    }
}

fn report(
    pin: &SchemaPin,
    runs: &[DocumentReplay],
    evaluator_sha256: String,
    wall_seconds: f64,
    attribution_seconds: f64,
    keep_comparison_seconds: f64,
    attribution_failures: usize,
) -> Value {
    assert_eq!(runs.len(), pin.documents.len());
    let failures = attribution_failures + runs.iter().map(|row| row.failures).sum::<usize>();
    let documents: Vec<_> = pin
        .documents
        .iter()
        .zip(runs)
        .map(|(doc, run)| {
            let Counts { tp, fp, fn_, .. } = run.counts;
            doc.identity
                .with(json!({"counts": {"tp": tp, "fp": fp, "fn_": fn_}}))
        })
        .collect();
    let loss_documents: Vec<_> = pin
        .documents
        .iter()
        .zip(runs)
        .map(|(doc, run)| {
            doc.identity.with(json!({"stages": {
                "gold": 1,
                "terminal_calls": run.calls,
                "extraction_seconds": run.seconds,
                "contract_failures": failures
            }}))
        })
        .collect();
    json!({
        "evaluator_sha256": evaluator_sha256,
        "model_sha256": pin.model_sha256,
        "cohort": {"sha256": pin.cohort_sha256, "document_count": pin.document_count},
        "settings": pin.settings,
        "modes": {"proposed_entities": {"documents": documents, "loss_stages": {"documents": loss_documents}}},
        "test1": {
            "attribution_documents": ATTRIBUTION_DOCUMENTS,
            "attribution_seconds": attribution_seconds,
            "keep_comparison_seconds": keep_comparison_seconds,
            "contract_failures": failures,
            "extraction_seconds": runs.iter().map(|row| row.seconds).sum::<f64>(),
            "wall_seconds": wall_seconds,
            "memory": process_memory_report(),
        }
    })
}

fn write_feedback_pairs(raw: &mut impl Write, index: usize, receipt: &Value) -> usize {
    let pairs = receipt["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["kind"] == "h162_attribution");
    let mut count = 0;
    for pair in pairs {
        let mut arms = pair["arms"].clone();
        for arm in ["release_only", "zero_feedback"] {
            for key in [
                "context_sha256",
                "draw_variates_sha256",
                "penalty_sha256",
                "legal_support_sha256",
            ] {
                arms[arm][key] = pair[key].clone();
            }
        }
        write_line(
            raw,
            &json!({
                "kind": "attribution",
                "slice": "release_only_vs_zero_feedback",
                "fixture_id": format!("native54-{index}-call-{}-trajectory-{}", pair["call"], pair["trajectory"]),
                "document_index": index,
                "call": pair["call"],
                "trajectory": pair["trajectory"],
                "arms": arms,
                "shared_frame": pair,
            }),
        );
        count += 1;
    }
    count
}

#[test]
#[ignore = "requires an explicitly released GPU window and the frozen step-11232 inputs"]
fn h162_test1_replay_gpu() {
    assert_eq!(
        std::env::var("DRE_H162_TEST1_RELEASE").as_deref(),
        Ok(RELEASE)
    );
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    assert_eq!(std::env::var("BURN_DEVICE").as_deref(), Ok("cuda"));
    assert_eq!(std::env::var("DRE_COMPONENT_PROFILE").as_deref(), Ok("1"));
    assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("1"));

    let started = std::time::Instant::now();
    let pin = read_pin();
    let bundle = env_path("DRE_INTEGRATION_BUNDLE");
    assert_eq!(
        checksum(&bundle.join(MANIFEST_FILE)).unwrap(),
        pin.model_sha256
    );
    let options_file = env_path("DRE_INTEGRATION_OPTIONS");
    let options_bytes = std::fs::read(&options_file).expect("saved native replay options");
    let options_sha256 = digest(&options_bytes);
    let saved: crate::train::production_loop::ProductionOptions =
        serde_json::from_slice(&options_bytes).unwrap();
    let options = Options {
        bundle: bundle.clone(),
        prepared_root: saved.prepared_root,
        documents: 54,
        bootstrap_samples: 100,
        bootstrap_seed: 41,
        threads: THREADS,
        proposed_only: true,
        cohort_manifest: None,
        max_slots: MAX_SLOTS,
        max_calls: MAX_CALLS,
        max_padded_tokens: saved.max_padded_tokens,
        deadlines: None,
        trusted_inventory: None,
        trusted_inventory_sha256: None,
        gold_likelihood: true,
    };
    let output = env_path("DRE_H162_TEST1_OUTPUT");
    let candidate = output.join("candidate.json");
    assert!(!candidate.exists(), "a Test 1 candidate already exists");
    let mut raw = BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output.join("raw_receipts.jsonl"))
            .expect("new Test 1 receipt file"),
    );
    let evaluator_sha256 = checksum(&std::env::current_exe().unwrap()).unwrap();

    let mut extractor = Extractor::from_bundle(&bundle).unwrap();
    extractor.capture_diagnostics = true;
    assert_eq!(extractor.manifest.as_ref().unwrap().optimizer_steps, STEP);
    assert_eq!(extractor.config.guidance.readout_trajectories, TRAJECTORIES);
    let (examples, native_cohort) = cohort(&options, &extractor).unwrap();
    assert_eq!(native_cohort["sha256"].as_str(), Some(NATIVE54_SHA256));
    for doc in &pin.documents {
        let example = &examples[doc.document_index];
        assert_eq!(
            RecordIdentity::from_example(example),
            doc.identity,
            "document {} changed",
            doc.document_index
        );
    }
    let relations = extractor
        .model
        .encode_relations(
            &extractor.tokenizer,
            &extractor.config.ontology.relations,
            &dre_core::gpu_device(),
        )
        .unwrap();
    write_line(
        &mut raw,
        &json!({
            "kind": "run",
            "step": STEP,
            "model_sha256": pin.model_sha256,
            "cohort_sha256": pin.cohort_sha256,
            "native54_sha256": NATIVE54_SHA256,
            "evaluator_sha256": evaluator_sha256,
            "options_sha256": options_sha256,
            "settings": pin.settings,
            "prepared_root": options.prepared_root,
            "setup_seconds": started.elapsed().as_secs_f64()
        }),
    );

    let mut runs = Vec::with_capacity(DOCUMENTS.len());
    for doc in &pin.documents {
        let run = replay_document(
            &extractor,
            &relations,
            &options,
            &examples[doc.document_index],
            doc,
            ReplayVariant::Coupled,
        );
        write_line(&mut raw, &run.receipt);
        eprintln!(
            "H162 Test 1 document {}: {} calls, {:.3} s",
            doc.document_index, run.calls, run.seconds
        );
        runs.push(run);
    }

    let doc = |index| {
        pin.documents
            .iter()
            .find(|doc| doc.document_index == index)
            .unwrap()
    };
    let replay_fixture = |index, variant| {
        replay_document(
            &extractor,
            &relations,
            &options,
            &examples[index],
            doc(index),
            variant,
        )
    };
    let attribution_started = std::time::Instant::now();
    let mut attribution_failures = 0;
    let mut paired_events = 0;
    for index in ATTRIBUTION_DOCUMENTS {
        let attributed = replay_fixture(index, ReplayVariant::Attribution);
        let old_temperature = replay_fixture(index, ReplayVariant::OldTemperature);
        let official = &runs[DOCUMENTS.iter().position(|&i| i == index).unwrap()];
        attribution_failures += attributed.failures + old_temperature.failures;
        attribution_failures += usize::from(
            official.receipt["terminal_readout"]["facts"]
                != attributed.receipt["terminal_readout"]["facts"]
                || official.calls != attributed.calls,
        );
        paired_events += write_feedback_pairs(&mut raw, index, &attributed.receipt);
        write_line(
            &mut raw,
            &json!({
                "kind": "attribution",
                "slice": "unit_vs_old_law",
                "document_index": index,
                "unit_law": attributed.receipt,
                "old_law": old_temperature.receipt
            }),
        );
    }
    // A replay without a genuinely released unit cannot answer the feedback question.
    attribution_failures += usize::from(paired_events == 0);
    let attribution_seconds = attribution_started.elapsed().as_secs_f64();

    let keep_started = std::time::Instant::now();
    for index in ATTRIBUTION_DOCUMENTS {
        let keep = replay_fixture(index, ReplayVariant::Keep);
        let coupled = &runs[DOCUMENTS.iter().position(|&i| i == index).unwrap()];
        attribution_failures += keep.failures;
        write_line(
            &mut raw,
            &json!({
                "kind": "attribution",
                "slice": "full_plan_keep_comparison",
                "document_index": index,
                "coupled": coupled.receipt,
                "keep": keep.receipt
            }),
        );
    }
    let keep_comparison_seconds = keep_started.elapsed().as_secs_f64();
    let wall_seconds = started.elapsed().as_secs_f64();
    let report = report(
        &pin,
        &runs,
        evaluator_sha256,
        wall_seconds,
        attribution_seconds,
        keep_comparison_seconds,
        attribution_failures,
    );
    write_line(
        &mut raw,
        &json!({
            "kind": "attribution",
            "slice": "summary",
            "documents": runs.len(),
            "attribution_paired_events": paired_events,
            "test1": report["test1"],
        }),
    );
    raw.get_ref()
        .sync_all()
        .expect("retain complete Test 1 receipts");
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    write_atomic(&candidate, &bytes).unwrap();
}
