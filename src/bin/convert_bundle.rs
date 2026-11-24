//! Immutable-source converter: `convert_bundle faithful SOURCE NEW_DIR OPTIONS.json MANIFEST_SHA256 SEED`.
//! Native chain migration preserves retained weights, moments, cursor, RNG and schedule;
//! only retired stop coordinates disappear and genuinely new H070 parameters are initialized.
//! The historical v13 state-copying migration remains an explicit separate source schema.
use std::path::Path;
use diffusion_relation_extractor::train::checkpoint_conversion::convert_to_faithful;
use serde_json::json;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let ["faithful",source,target,options,manifest_sha256,seed]=args.iter().map(String::as_str).collect::<Vec<_>>()[..] else {
        return Err("usage: convert_bundle faithful SOURCE NEW_DIR OPTIONS.json MANIFEST_SHA256 SEED".into());
    };
    let options=serde_json::from_slice(&std::fs::read(options)?)?;
    let report=convert_to_faithful(Path::new(source),Path::new(target),&options,seed.parse()?,manifest_sha256)?;
    // The output loads as training and extraction load it (CPU backend, no GPU).
    let bundle=diffusion_relation_extractor::load_bundle(Path::new(target),&burn::prelude::Device::ndarray())?;
    println!("{}",json!({"source":source,"output":target,"source_modified":false,"report":report,
        "loaded":{"model_parameters_on":"cpu","model":bundle.config.model,"circuit_states":bundle.config.denoiser.circuit_states}}));
    Ok(())
}
