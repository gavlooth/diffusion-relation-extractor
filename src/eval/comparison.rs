//! CPU-only paired comparison of eval_modes reports for the registered H070 comparison; no
//! model/GPU initialization. Shared report readers and the cluster bootstrap live here.
use std::io::BufReader;
use std::path::Path;

use serde::{Deserialize,Serialize};
use rand::{Rng,rngs::StdRng};
use super::modes::{Counts,COHORT_SEED,percentile};

#[path="h070_comparison.rs"]
pub mod h070;

/// One draw per cluster, with replacement. A group contains all paired observations;
/// callers choose how to pool them, never a different draw for an arm or checkpoint.
fn draw_clusters<T:Default,G>(groups:&[G],rng:&mut StdRng,mut add:impl FnMut(&mut T,&G))->T{
    let mut total=T::default();
    for _ in groups{add(&mut total,&groups[rng.random_range(0..groups.len())]);}
    total
}

#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
struct Identity {id:String,source:String,language:String,record_sha256:String}
#[derive(Debug,Clone,Serialize,Deserialize)]
struct Cohort {
    name:String,sha256:String,seed:u64,split:String,checked_diagnostics:bool,test_splits_opened:bool,
    records:Vec<Identity>,
}
#[derive(Debug,Clone,Deserialize)]
struct Overall {counts:Counts}
fn read_json<T:serde::de::DeserializeOwned>(path:&Path)->Result<T,String> {
    let reader=BufReader::new(std::fs::File::open(path).map_err(|e|format!("{}: {e}",path.display()))?);
    // Deserialize only comparison inputs; large boundary samples and other modes are skipped.
    serde_json::from_reader(reader).map_err(|e|format!("{}: {e}",path.display()))
}
fn f1_decision(lower:f64,upper:f64)->(&'static str,&'static str) {
    if lower>0.0 {("go","paired95% F1 difference interval is strictly positive")}
    else if upper<0.0 {("no_go","paired95% F1 difference interval is strictly negative")}
    else {("no_go","no demonstrated positive F1 gain: paired95% difference interval includes zero; not an equivalence finding")}
}
