//! The one checkpoint converter: `convert_bundle faithful STORED_BUNDLE NEW_DIR PREPARED_ROOT SEED`
//! copies a stored soft-mask-b bundle (model v13) into the faithful chain head in a new directory
//! (`checkpoint_conversion::convert_to_faithful`, plan §B4): 64 states copied to the current state
//! count with the stored law kept exactly, fresh stop weights from the mean fact count of the
//! exhaustive training documents under PREPARED_ROOT, the document roots, count node and count
//! network removed. The source is unchanged; the output is loaded here as training and
//! extraction load it. SEED fixes every draw, so the same source and seed give the same bundle.
use std::path::Path;
use diffusion_relation_extractor::train::checkpoint_conversion::convert_to_faithful;
use serde_json::json;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let ["faithful",source,target,prepared,seed]=args.iter().map(String::as_str).collect::<Vec<_>>()[..] else {
        return Err("usage: convert_bundle faithful STORED_BUNDLE NEW_DIR PREPARED_ROOT SEED".into());
    };
    let report=convert_to_faithful(Path::new(source),Path::new(target),Path::new(prepared),seed.parse()?)?;
    // The output loads as training and extraction load it (CPU backend, no GPU).
    let bundle=diffusion_relation_extractor::load_bundle(Path::new(target),&burn::prelude::Device::ndarray())?;
    println!("{}",json!({"source":source,"output":target,"source_modified":false,"report":report,
        "loaded":{"model_parameters_on":"cpu","model":bundle.config.model,"circuit_states":bundle.config.denoiser.circuit_states}}));
    Ok(())
}
