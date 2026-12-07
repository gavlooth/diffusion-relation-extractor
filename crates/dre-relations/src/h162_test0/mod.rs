//! Disposable Test 0 experiment for the registered coupled revision design.
#[cfg(feature = "cuda")]
mod cost;
mod head;
mod oracle;
mod report;
pub(crate) use crate::chain_queries::h162_weighted as weighted;
