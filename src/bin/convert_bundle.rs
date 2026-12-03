//! Immutable-source converter:
//! - `convert_bundle faithful SOURCE NEW_DIR OPTIONS.json MANIFEST_SHA256 SEED`: native chain
//!   migration preserves retained weights, moments, cursor, RNG and schedule; only retired stop
//!   coordinates disappear and genuinely new H070 parameters are initialized. The historical v13
//!   state-copying migration remains an explicit separate source schema.
//! - `convert_bundle count-inputs SOURCE NEW_DIR MANIFEST_SHA256 SEED`: a v15 bundle into the
//!   current count network (H095: state scalars behind group gates); the law is unchanged.
//! - `convert_bundle objective SOURCE NEW_DIR MANIFEST_SHA256`: continue a v18 checkpoint saved
//!   under placement by cost matching (with the whole-row or the forward-hidden-only weighting)
//!   under the current objective, where the forward draw places facts, without mixing two
//!   objectives in a pending circuit update. Weights, Adam state and resume file are copied unchanged.
//! - `convert_bundle schedule SOURCE NEW_DIR MANIFEST_SHA256 SHIFT`: restart the learning-rate
//!   schedule from the rate it had SHIFT steps earlier, with the same shape (schedule start and end
//!   both move by SHIFT); everything else is copied unchanged.
use std::path::Path;
use diffusion_relation_extractor::train::checkpoint_conversion::{convert_count_inputs,convert_objective,convert_schedule,convert_to_faithful};
use serde_json::json;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let (source,target,report)=match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["faithful",source,target,options,manifest_sha256,seed]=>{
            let options=serde_json::from_slice(&std::fs::read(options)?)?;
            (source,target,convert_to_faithful(Path::new(source),Path::new(target),&options,seed.parse()?,manifest_sha256)?)
        }
        ["count-inputs",source,target,manifest_sha256,seed]=>
            (source,target,convert_count_inputs(Path::new(source),Path::new(target),manifest_sha256,seed.parse()?)?),
        ["objective",source,target,manifest_sha256]=>
            (source,target,convert_objective(Path::new(source),Path::new(target),manifest_sha256)?),
        ["schedule",source,target,manifest_sha256,shift]=>
            (source,target,convert_schedule(Path::new(source),Path::new(target),manifest_sha256,shift.parse()?)?),
        _=>return Err("usage: convert_bundle faithful SOURCE NEW_DIR OPTIONS.json MANIFEST_SHA256 SEED | count-inputs SOURCE NEW_DIR MANIFEST_SHA256 SEED | objective SOURCE NEW_DIR MANIFEST_SHA256 | schedule SOURCE NEW_DIR MANIFEST_SHA256 SHIFT".into()),
    };
    // The output loads as training and extraction load it (CPU backend, no GPU). Every conversion
    // refuses to finish when its source changed (`unchanged`); callers compare the bytes they keep.
    let bundle=diffusion_relation_extractor::load_bundle(Path::new(target),&burn::prelude::Device::ndarray())?;
    println!("{}",json!({"source":source,"output":target,"report":report,
        "loaded":{"model_parameters_on":"cpu","model":bundle.config.model,"circuit_states":bundle.config.denoiser.circuit_states}}));
    Ok(())
}
