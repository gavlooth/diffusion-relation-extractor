"""Training data: prepared JSONL records, the tokenizer, the loader's draw and the packing into microbatches.

Same behaviour as the Rust trainer (`rust/src/train/production_data.rs`, `production_packing.rs`,
`production_hardest.rs`, `rust/crates/dre-text`), so that a loader restored from a snapshot's state yields the
batches the Rust trainer drew.
"""
