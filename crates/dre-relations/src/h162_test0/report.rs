use dre_text::source::{sha256, sha256_hex};
use serde_json::{Value, json};

const ROSTERS: &str = include_str!("rosters.json");

fn digest(bytes: &[u8]) -> String {
    sha256_hex(&sha256(bytes))
}

fn report(
    cohort: &str,
    evaluator: &str,
    reference: bool,
    failures: &[String],
    evidence: Value,
) -> Value {
    let mut row = json!({
        "id": "h162-test0",
        "source": "synthetic",
        "language": "und",
        "record_sha256": cohort,
    });
    let mut timing = row.clone();
    row["counts"] = json!({"tp": 0, "fp": 0, "fn_": 0});
    timing["stages"] = json!({
        "gold": 1,
        "cost_admission_failures": if reference { 0 } else { failures.len() },
    });
    json!({
        "model_sha256": digest(format!("H162 synthetic FP32 seed 162, S1024, {cohort}").as_bytes()),
        "evaluator_sha256": evaluator,
        "cohort": {"sha256": cohort, "document_count": 1},
        "modes": {"proposed_entities": {
            "documents": [row],
            "loss_stages": {"documents": [timing]},
        }},
        "latency": {"threads": 1},
        "synthetic_cost_evidence": evidence,
        "cost_admission_details": failures,
    })
}

#[test]
fn cost_report_uses_one_canonical_row_and_counts_all_failures_cpu() {
    let cohort = digest(ROSTERS.as_bytes());
    let baseline = report(&cohort, "build", true, &[], Value::Null);
    let candidate = report(
        &cohort,
        "build",
        false,
        &["missing shape".into(), "nonfinite".into()],
        Value::Null,
    );
    let row = "/modes/proposed_entities/loss_stages/documents/0";
    assert_eq!(
        baseline.pointer(&format!("{row}/stages/cost_admission_failures")),
        Some(&json!(0))
    );
    assert_eq!(
        candidate.pointer(&format!("{row}/stages/cost_admission_failures")),
        Some(&json!(2))
    );
    assert_eq!(
        candidate.pointer(&format!("{row}/stages/gold")),
        Some(&json!(1))
    );
    assert_eq!(
        baseline.pointer(&format!("{row}/record_sha256")),
        candidate.pointer(&format!("{row}/record_sha256"))
    );
    assert_eq!(
        candidate.pointer("/modes/proposed_entities/documents/0/record_sha256"),
        candidate.pointer(&format!("{row}/record_sha256"))
    );
}

#[test]
fn archived_rectangles_and_aggregate_counts_match_the_synthetic_rosters_cpu() {
    let manifest: Value = serde_json::from_str(ROSTERS).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    let mut past = cases.iter();
    for roster in manifest["receipts"].as_array().unwrap() {
        for (i, microbatch) in roster["microbatches"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let case = past.next().unwrap();
            let shape = &microbatch["shape"];
            for (field, measured) in [
                ("rows", "batch"),
                ("queries", "queries"),
                ("tokens", "tokens"),
            ] {
                assert_eq!(case[field], shape[measured]);
            }
            assert_eq!(case["byte_classes"], microbatch["byte_classes"]);
            let docs = case["documents"].as_array().unwrap();
            assert_eq!(json!(docs.len()), microbatch["logical_documents"]);
            let total = |key| json!(docs.iter().map(|d| d[key].as_u64().unwrap()).sum::<u64>());
            assert_eq!(total("slots"), microbatch["slots"]);
            assert_eq!(total("tokens"), microbatch["tokens"]);
            if i == 0 {
                assert_eq!(
                    total("exclusion_count"),
                    roster["baseline"]["mb0_absent_sets"]
                );
                assert_eq!(
                    total("repeat_excluded_slots"),
                    roster["baseline"]["mb0_repeat_excluded_slots"]
                );
            }
        }
    }
    for (name, rows, slots) in [
        ("stress-11x256", 11, 2816),
        ("stress-4x256", 4, 1024),
        ("stress-11x256-sparse", 11, 266),
        ("stress-4x256-sparse", 4, 259),
    ] {
        let case = past.next().unwrap();
        assert_eq!(case["id"], name);
        assert_eq!(case["rows"], rows);
        assert_eq!(case["queries"], 256);
        assert_eq!(
            case["documents"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d["slots"].as_u64().unwrap())
                .sum::<u64>(),
            slots
        );
    }
    assert!(past.next().is_none());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "H162 Test 0 requires the exclusive CUDA window"]
fn h162_cost_probe_gpu() {
    use super::cost::{Case, measure_case};
    use std::{
        env,
        fs::{self, File, OpenOptions},
        io::Write,
        path::Path,
        time::{Duration, Instant},
    };

    fn write_new(path: &Path, value: &Value) {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)
            .unwrap();
        serde_json::to_writer_pretty(&mut file, value).unwrap();
        file.write_all(b"\n").unwrap();
        file.sync_all().unwrap();
    }
    fn line(file: &mut File, value: &Value) {
        serde_json::to_writer(&mut *file, value).unwrap();
        file.write_all(b"\n").unwrap();
        file.flush().unwrap();
    }
    fn check_measurement(case: &Case, evidence: &Value) -> Result<(), String> {
        let phases = evidence["phases"]
            .as_array()
            .ok_or("missing phase receipts")?;
        let baseline_phases = [
            "baseline_held_margin_and_revision",
            "baseline_revision_backward",
            "baseline_leave_one_out",
        ];
        let required = [
            "release_condition_and_canonical_marginals",
            "revision_head_forward",
            "revision_head_backward",
            "scheduled_content_step",
            "teacher_release_condition_and_canonical_marginals",
            "teacher_keep_detached_step",
            "teacher_reopen_detached_step",
            "teacher_keep_condition_and_ffbs",
            "teacher_reopen_weighted_condition",
            "teacher_reopen_weighted_ffbs",
            "paired_strength_partitions",
            "scheduled_weighted_condition",
            "scheduled_weighted_ffbs",
            "grouped_alone_and_dependence",
            "weighted_canonical_feedback",
        ];
        let terminal = ["terminal_fact_scores", "terminal_legal_projection"];
        for name in required
            .into_iter()
            .chain(baseline_phases.into_iter().filter(|_| !case.extraction))
            .chain(terminal.into_iter().filter(|_| case.extraction))
        {
            let phase = phases
                .iter()
                .find(|phase| phase["phase"] == name)
                .ok_or_else(|| format!("missing phase {name}"))?;
            if !phase["seconds"]
                .as_f64()
                .is_some_and(|s| s.is_finite() && s >= 0.0)
                || !phase["error"].is_null()
            {
                return Err(format!("invalid phase {name}"));
            }
        }
        for field in ["peak_committed_bytes", "peak_reserved_bytes"] {
            if !evidence[field]
                .as_u64()
                .is_some_and(|bytes| bytes > 0 && bytes <= 80_000_000_000)
            {
                return Err(format!(
                    "{field} missing or outside the pinned allocator envelope"
                ));
            }
        }
        if !evidence["candidate_unit_passes"]
            .as_u64()
            .is_some_and(|passes| passes <= 8)
        {
            return Err("grouped query exceeds eight unit types or has no pass count".into());
        }
        Ok(())
    }

    let started = Instant::now();
    // The ledger grants 8.5 minutes inclusive of setup, scoring and the CUDA run.
    let cutoff = started + Duration::from_secs(8 * 60 + 30);
    assert_eq!(env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    assert_eq!(env::var("BURN_DEVICE").as_deref(), Ok("cuda"));
    let directory =
        env::var("DRE_H162_REPORT_DIR").expect("DRE_H162_REPORT_DIR must be a new directory");
    let directory = Path::new(&directory);
    fs::create_dir(directory).unwrap();
    let cpu_evidence = env::var("DRE_H162_CPU_TEST_LOG")
        .ok()
        .and_then(|path| fs::read(path).ok());
    let current_executable = env::current_exe().unwrap();
    let sum = std::process::Command::new("sha256sum")
        .arg(current_executable)
        .output()
        .unwrap();
    assert!(sum.status.success());
    let evaluator = std::str::from_utf8(&sum.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap();
    let roster_path = env::var("DRE_H162_ROSTER_MANIFEST")
        .expect("DRE_H162_ROSTER_MANIFEST must name the pinned case ledger");
    let roster_bytes = fs::read(roster_path).unwrap();
    let cohort = digest(&roster_bytes);
    assert_eq!(
        env::var("DRE_H162_ROSTER_SHA256").as_deref(),
        Ok(cohort.as_str())
    );
    let manifest: Value = serde_json::from_slice(&roster_bytes).unwrap();
    let cases: Vec<Case> = serde_json::from_value(manifest["cases"].clone()).unwrap();
    let expected: Value = serde_json::from_str(ROSTERS).unwrap();
    let ids = cases
        .iter()
        .map(|case| case.id.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.len(), cases.len(), "case ledger repeats a measurement");
    assert!(
        expected["cases"]
            .as_array()
            .unwrap()
            .iter()
            .all(|case| ids.contains(case["id"].as_str().unwrap())),
        "case ledger omits a registered measurement"
    );
    let environment = |var: &str| env::var(var).ok();
    let settings = json!({
        "precision": "fp32",
        "component_profile": environment("DRE_COMPONENT_PROFILE"),
        "memory_limit_bytes": environment("DRE_CUDA_MEMORY_LIMIT_BYTES"),
        "memory_reserve_bytes": environment("DRE_CUDA_MEMORY_RESERVE_BYTES"),
        "hardware": environment("DRE_H162_HARDWARE"),
        "cuda_environment": environment("CUBECL_ENVIRONMENT"),
        "seed": 162,
        "seconds_available": cutoff.duration_since(started).as_secs(),
        "cpu_test_sha256": cpu_evidence.as_deref().map(digest),
    });
    let mut failures = manifest["evidence_gaps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|gap| gap.as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    if !cpu_evidence.as_ref().is_some_and(|bytes| {
        let log = String::from_utf8_lossy(bytes);
        log.contains("h162_test0::oracle::")
            && log.contains("revision_head_forward_and_backward_match_fp64_cpu")
            && log.contains("test result: ok.")
            && !log.contains("FAILED")
    }) {
        failures.push("CPU parity receipt missing or incomplete".into());
    }
    if settings["hardware"].is_null()
        || environment("DRE_COMPONENT_PROFILE").as_deref() != Some("1")
        || environment("DRE_CUDA_MEMORY_LIMIT_BYTES").as_deref() != Some("80000000000")
        || environment("DRE_CUDA_MEMORY_RESERVE_BYTES").as_deref() != Some("27000000000")
    {
        failures.push(
            "Hardware, component profiling or allocator settings differ from the pinned envelope"
                .into(),
        );
    }
    write_new(
        &directory.join("baseline.json"),
        &report(
            &cohort,
            evaluator,
            true,
            &[],
            json!({
                "archived_context": manifest["receipts"],
                "scope": "Cost admission reference row. Archived wall times are contextual whole-update receipts.",
            }),
        ),
    );
    let mut progress = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(directory.join("progress.jsonl"))
        .unwrap();
    let mut measurements = Vec::<Value>::new();
    let update_partial = |done: usize, failures: &[String], measurements: &[Value]| {
        let missing = cases
            .iter()
            .skip(done)
            .map(|case| format!("{} missing required measurement", case.id));
        let incomplete = failures.iter().cloned().chain(missing).collect::<Vec<_>>();
        let snapshot = report(
            &cohort,
            evaluator,
            false,
            &incomplete,
            json!({
                "elapsed_seconds": started.elapsed().as_secs_f64(), "settings": settings,
                "manifest": manifest, "measurements": measurements, "complete": false,
            }),
        );
        let working = directory.join("candidate.partial.next");
        write_new(&working, &snapshot);
        fs::rename(working, directory.join("candidate.partial.json")).unwrap();
    };
    update_partial(0, &failures, &measurements);

    let device = dre_core::gpu_device();
    device.seed(162);
    let mut done = 0;
    for case in &cases {
        if Instant::now() >= cutoff {
            break;
        }
        line(&mut progress, &json!({"case": case.id, "event": "start"}));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            measure_case(case, &device, cutoff, &mut |phase| {
                line(
                    &mut progress,
                    &json!({"case": case.id, "phase_evidence": phase}),
                );
            })
        }));
        match outcome {
            Ok(Ok(evidence)) => {
                if let Err(reason) = check_measurement(case, &evidence) {
                    failures.push(format!("{}: {reason}", case.id));
                }
                measurements.push(evidence);
            }
            Ok(Err(reason)) => failures.push(format!("{}: {reason}", case.id)),
            Err(error) => {
                let message = error
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| error.downcast_ref::<&str>().copied())
                    .unwrap_or("CUDA case panicked");
                failures.push(format!("{}: {message}", case.id));
                break;
            }
        }
        done += 1;
        update_partial(done, &failures, &measurements);
    }
    failures.extend(
        cases
            .iter()
            .skip(done)
            .map(|case| format!("{} missing required measurement", case.id)),
    );
    if Instant::now() >= cutoff {
        failures.push("The registered measurement window expired".into());
    }
    write_new(
        &directory.join("candidate.json"),
        &report(
            &cohort,
            evaluator,
            false,
            &failures,
            json!({
                "elapsed_seconds": started.elapsed().as_secs_f64(), "settings": settings,
                "manifest": manifest, "measurements": measurements, "complete": done == cases.len(),
                "admission_ready": failures.is_empty(),
            }),
        ),
    );
}
