//! Location of the deterministic tokenizer used by source and model regressions.

use std::path::{Path, PathBuf};

pub fn fixture_tokenizer_config() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json")
}
