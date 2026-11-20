//! The one checkpoint converter: `convert_bundle current STOPPED_BUNDLE NEW_DIR` copies a stopped
//! native bundle into the current soft-masked model in a new directory
//! (`checkpoint_conversion::convert_to_current`). Two stored forms are read: the Gaussian form
//! (the diffusion-basis runs) loses its noise-level input and self-conditioning projections and
//! keeps its count network with zero summary columns; the pre-count form (H043 start-7992) first
//! gets the count network at the feature-free count law without the learned evidence strength
//! and confidence gate. Both get the soft-mask scalars at their initialisation and the current
//! identities. A bundle of the current model saved before 2026-11-20 loses only the soft-evidence
//! strength κ and its Adam state. The source is unchanged; the output is loaded here as training
//! and extraction load it.
use std::path::Path;
use diffusion_relation_extractor::train::checkpoint_conversion::convert_to_current;
use diffusion_relation_extractor::train::count_network::{CountNetwork,feature_width};
use serde_json::json;

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let ["current",source,target]=args.iter().map(String::as_str).collect::<Vec<_>>()[..] else {
        return Err("usage: convert_bundle current STOPPED_BUNDLE NEW_DIR".into());
    };
    let report=convert_to_current(Path::new(source),Path::new(target))?;
    // The output loads as training and extraction load it (CPU backend, no GPU).
    let bundle=diffusion_relation_extractor::load_bundle(Path::new(target),&burn::prelude::Device::ndarray())?;
    let network=CountNetwork::load(Path::new(target))?;
    if network.input_width!=feature_width(&bundle.config)||network.roots!=dre_relations::triplet_head::DOCUMENT_STATES {
        return Err("converted bundle's count network does not match the model".into());
    }
    println!("{}",json!({"source":source,"output":target,"source_modified":false,"report":report,
        "loaded":{"model_parameters_on":"cpu","count_network_roots":network.roots,"count_network_input_width":network.input_width}}));
    Ok(())
}
