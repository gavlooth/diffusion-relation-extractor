//! CPU regression for preserving worker parse errors when the input queue closes.
use std::path::PathBuf;
use std::process::Command;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn malformed_training_shard_reports_the_worker_file_and_line() {
    let root = std::env::temp_dir().join(format!("dre-query-worker-error-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let scratch = Scratch(root.clone());
    let bundle = root.join("bundle");
    std::fs::create_dir(&bundle).unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::copy(fixtures.join("fixture_unigram_4099.json"), bundle.join("tokenizer.json")).unwrap();
    std::fs::copy(fixtures.join("fixture_unigram_4099.model"), bundle.join("fixture_unigram_4099.model")).unwrap();
    std::fs::write(bundle.join("config.json"), r#"{"encoder":{"max_tokens":4096}}"#).unwrap();
    let directory = root.join("prepared/redfm/en");
    std::fs::create_dir_all(&directory).unwrap();
    let shard = directory.join("train.jsonl");
    std::fs::write(&shard, "{invalid json}\n".repeat(512)).unwrap();
    let report = root.join("report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_query_distribution"))
        .arg("--prepared-root").arg(root.join("prepared"))
        .arg("--bundle").arg(&bundle)
        .arg("--output").arg(&report)
        .args(["--workers", "1"])
        .output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(&format!("{}:1:", shard.display())), "{stderr}");
    assert!(!report.exists());
    drop(scratch);
}
