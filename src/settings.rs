//! Read-only deployed trainer/evaluator settings, without loading model tensors.
use std::path::Path;
use burn::cubecl::config::{CubeClRuntimeConfig,RuntimeConfig};
use serde_json::{Value,json};
use crate::train::checkpoint_bundle::{verified_bundle_manifest,CONFIG_FILE,WEIGHTS_FILE};

pub fn report(bundle:&Path)->Result<Value,String>{
    let manifest=verified_bundle_manifest(bundle).map_err(|error|error.to_string())?;
    let text=std::fs::read_to_string(bundle.join(CONFIG_FILE)).map_err(|error|error.to_string())?;
    let config=crate::RelationExtractorConfig::from_bundle_json(&text).map_err(|error|error.to_string())?;
    config.validate().map_err(|error|error.to_string())?;
    let _device=dre_core::gpu_device();
    let environment=["CUDA_CACHE_MAXSIZE","CUDA_CACHE_PATH","DRE_CUDA_MEMORY_LIMIT_BYTES","DRE_CUDA_MEMORY_RESERVE_BYTES"]
        .into_iter().map(|name|(name,std::env::var(name).ok())).collect::<std::collections::BTreeMap<_,_>>();
    Ok(json!({"cubecl":CubeClRuntimeConfig::get().as_ref(),"cuda_environment":environment,
        "cubecl_cache_root":CubeClRuntimeConfig::get().environment.path.root(),
        "posterior_policy_sha256":config.posterior_policy_sha256(),"draws":dre_relations::triplet_head::TRIPLET_DRAWS,
        "model":config.model,"learned_output_policy":config.learned_output_policy,
        "weights_sha256":manifest.files.iter().find(|file|file.file==WEIGHTS_FILE).ok_or("bundle has no model checksum")?.sha256}))
}
