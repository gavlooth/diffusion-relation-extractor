//! Immutable-source converter:
//! - `convert_bundle migrate SOURCE NEW_DIR MANIFEST_SHA256 [--h162-calibration RAW_RECEIPTS --h162-calibration-sha256 SHA256]`:
//!   schema-aware migration copying every matching `(name, shape, dtype)` tensor + `ParamId` + Adam
//!   moments/clock, initializing new/reshaped/`--reset` parameters fresh, dropping obsolete parameters,
//!   optionally clearing unfinished `pending.*` circuit flows, updating policy metadata, and verifying
//!   with `load_bundle`. Adding the H162 head requires the two calibration flags. A native H162
//!   warm start preserves all shared parameters, Adam clocks and pending flows.
//! - `convert_bundle schedule SOURCE NEW_DIR MANIFEST_SHA256 SHIFT`: restart the learning-rate
//!   schedule from the rate it had SHIFT steps earlier, with the same shape (schedule start and end
//!   both move by SHIFT); everything else is copied unchanged.
use std::path::Path;
use diffusion_relation_extractor::train::checkpoint_conversion::{
    MigrateOptions, RevisionCalibrationInput, convert_migrate, convert_schedule,
};
use serde_json::{Value, json};

fn parse_migrate_options(flags: &[&str]) -> Result<MigrateOptions, Box<dyn std::error::Error>> {
    let mut options = MigrateOptions::default();
    let mut calibration = None;
    let mut calibration_sha256 = None;
    let mut i = 0;
    while i < flags.len() {
        match flags[i] {
            "--reset" => {
                let name = *flags.get(i + 1).ok_or("--reset requires a parameter name")?;
                options.reset.push(name.to_owned());
                i += 2;
            }
            "--clear-pending" => {
                options.clear_pending = true;
                i += 1;
            }
            "--config-patch" => {
                let path = *flags.get(i + 1).ok_or("--config-patch requires a JSON path")?;
                let text = std::fs::read_to_string(path)?;
                options.config_patch = Some(serde_json::from_str::<Value>(&text)?);
                i += 2;
            }
            "--h162-calibration" if calibration.is_none() => {
                calibration = Some(*flags.get(i + 1).ok_or("--h162-calibration requires raw Test 1 receipts")?);
                i += 2;
            }
            "--h162-calibration-sha256" if calibration_sha256.is_none() => {
                calibration_sha256 = Some(*flags.get(i + 1).ok_or("--h162-calibration-sha256 requires a SHA256")?);
                i += 2;
            }
            other => return Err(format!("unknown migrate flag: {other}").into()),
        }
    }
    options.revision_calibration = match (calibration, calibration_sha256) {
        (Some(path), Some(sha256)) => Some(RevisionCalibrationInput {
            raw_receipts: path.into(), sha256: sha256.into(),
        }),
        (None, None) => None,
        _ => return Err("--h162-calibration and --h162-calibration-sha256 must be supplied together".into()),
    };
    Ok(options)
}

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    let refs=args.iter().map(String::as_str).collect::<Vec<_>>();
    let (source,target,report)=match refs.as_slice() {
        ["migrate",source,target,manifest_sha256,rest @ ..]=>{
            let options=parse_migrate_options(rest)?;
            (*source,*target,convert_migrate(Path::new(source),Path::new(target),manifest_sha256,&options)?)
        }
        ["schedule",source,target,manifest_sha256,shift]=>
            (*source,*target,convert_schedule(Path::new(source),Path::new(target),manifest_sha256,shift.parse()?)?),
        _=>return Err("usage: convert_bundle migrate SOURCE NEW_DIR MANIFEST_SHA256 [--h162-calibration RAW_RECEIPTS --h162-calibration-sha256 SHA256] [--reset PARAM]... [--clear-pending] [--config-patch JSON_FILE] | schedule SOURCE NEW_DIR MANIFEST_SHA256 SHIFT".into()),
    };
    // The output loads as training and extraction load it (CPU backend, no GPU). Every conversion
    // refuses to finish when its source changed (`unchanged`); callers compare the bytes they keep.
    let bundle=diffusion_relation_extractor::load_bundle(Path::new(target),&burn::prelude::Device::ndarray())?;
    println!("{}",json!({"source":source,"output":target,"report":report,
        "loaded":{"model_parameters_on":"cpu","model":bundle.config.model,"circuit_states":bundle.config.denoiser.circuit_states}}));
    Ok(())
}
