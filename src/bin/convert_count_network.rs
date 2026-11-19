//! H049 (docs/true_soft_diffusion_design.md §23): add the count network to a stopped native
//! bundle, in place. Every document root starts at H047's feature-free Re-DocRED count law and
//! the count evidence is the exact likelihood of the count observation (H050). The
//! neural weights, optimizer and resume state are unchanged; H047's completion prior,
//! which the count node replaces, is removed from the bundle.
//!
//! The bundle config gains `guidance.emit_log_odds_offset`, given explicitly: 0 keeps the source
//! bundle's selection rule (emit when log P(tuple) > log P(EMPTY)); the measured value is the
//! config default (-0.95, experiments/results/emit-cutoff-sweep-20261118.json).
//!
//! `--migrate BUNDLE` rewrites an H049 format-1 count network in place to the current format: its
//! learned count evidence strength is dropped (recorded in provenance); κ, its Adam state and
//! counters, the weights, optimizer and resume state are unchanged.
use std::{fs::{self,File,OpenOptions},io::{Read,Write},path::Path};
use diffusion_relation_extractor::RelationExtractorConfig;
use diffusion_relation_extractor::train::count_network::{COUNT_NETWORK_FILE,CountNetwork,feature_width};
use serde_json::{Value,json};
use sha2::{Digest,Sha256};

const COMPLETION_PRIOR_FILE:&str="completion_prior.json";
const CONFIG_FILE:&str="config.json";

fn hash(path:&Path)->Result<String,Box<dyn std::error::Error>>{
    let mut file=File::open(path)?;let mut digest=Sha256::new();let mut buffer=[0u8;65536];
    loop{let count=file.read(&mut buffer)?;if count==0{break;}digest.update(&buffer[..count]);}
    Ok(format!("{:x}",digest.finalize()))
}

fn write_new(path:&Path,bytes:&[u8])->Result<(),Box<dyn std::error::Error>>{
    let mut file=OpenOptions::new().write(true).create_new(true).open(path)?;file.write_all(bytes)?;file.sync_all()?;Ok(())
}

/// The bundle manifest's bytes, parsed value and member names, every member checksum verified.
fn verified_manifest(root:&Path)->Result<(Vec<u8>,Value,std::collections::BTreeSet<String>),Box<dyn std::error::Error>>{
    let original=fs::read(root.join("manifest.json"))?;
    let manifest:Value=serde_json::from_slice(&original)?;
    if manifest["format"]!="dre-triplet-checkpoint-bundle-1"{return Err("unexpected bundle format".into());}
    let mut names=std::collections::BTreeSet::new();
    for row in manifest["files"].as_array().ok_or("missing bundle inventory")?{
        let name=row["file"].as_str().ok_or("missing member name")?;
        if Path::new(name).file_name().and_then(|name|name.to_str())!=Some(name)||!names.insert(name.to_owned()){return Err("unsafe or duplicate member".into());}
        if row["sha256"]!=hash(&root.join(name))?{return Err(format!("checksum differs: {name}").into());}
    }
    Ok((original,manifest,names))
}

fn run(root:&Path,seed:u64,emit_offset:f64)->Result<(),Box<dyn std::error::Error>>{
    if !emit_offset.is_finite(){return Err("the emit log-odds offset must be finite".into());}
    let manifest_path=root.join("manifest.json");
    let (original,mut manifest,names)=verified_manifest(root)?;
    if names.contains(COUNT_NETWORK_FILE)||root.join(COUNT_NETWORK_FILE).exists(){return Err("bundle already has a count network".into());}
    if !names.contains(CONFIG_FILE){return Err("bundle inventory has no config".into());}
    let mut config_value:Value=serde_json::from_slice(&fs::read(root.join(CONFIG_FILE))?)?;
    let guidance=config_value.get_mut("guidance").and_then(Value::as_object_mut).ok_or("bundle config has no guidance section")?;
    if guidance.contains_key("emit_log_odds_offset"){return Err("bundle config already has an emit offset".into());}
    guidance.insert("emit_log_odds_offset".into(),json!(emit_offset));
    let config=RelationExtractorConfig::from_bundle_json(&config_value.to_string()).map_err(std::io::Error::other)?;
    let mut network=CountNetwork::initial(feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,seed);
    network.provenance=json!({"initialization":network.provenance,"source_manifest_sha256":format!("{:x}",Sha256::digest(&original)),
        "source_optimizer_steps":manifest["optimizer_steps"],"removed_member":names.contains(COMPLETION_PRIOR_FILE).then_some(COMPLETION_PRIOR_FILE),
        "emit_log_odds_offset":emit_offset});
    network.validate()?;
    let staging=root.join(format!(".count-network-{}",std::process::id()));fs::create_dir(&staging)?;
    network.write(&staging)?;
    let mut config_bytes=serde_json::to_vec_pretty(&config_value)?;config_bytes.push(b'\n');
    write_new(&staging.join(CONFIG_FILE),&config_bytes)?;
    let files=manifest["files"].as_array_mut().unwrap();
    files.retain(|row|row["file"]!=COMPLETION_PRIOR_FILE);
    for row in files.iter_mut(){if row["file"]==CONFIG_FILE{row["sha256"]=json!(hash(&staging.join(CONFIG_FILE))?);}}
    files.push(json!({"file":COUNT_NETWORK_FILE,"sha256":hash(&staging.join(COUNT_NETWORK_FILE))?}));
    let mut manifest_bytes=serde_json::to_vec_pretty(&manifest)?;manifest_bytes.push(b'\n');
    write_new(&staging.join("manifest.json"),&manifest_bytes)?;
    File::open(staging.join(COUNT_NETWORK_FILE))?.sync_all()?;
    if fs::read(&manifest_path)?!=original{return Err("checkpoint writer changed the manifest".into());}
    fs::rename(staging.join(COUNT_NETWORK_FILE),root.join(COUNT_NETWORK_FILE))?;
    fs::rename(staging.join(CONFIG_FILE),root.join(CONFIG_FILE))?;
    fs::rename(staging.join("manifest.json"),&manifest_path)?;
    fs::remove_dir(&staging)?;File::open(root)?.sync_all()?;
    // The converted bundle loads as training and extraction load it: verified members, strict config,
    // weights (on the CPU backend, no GPU) and a count network matching the encoder width and roots.
    let bundle=diffusion_relation_extractor::load_bundle(root,&burn::prelude::Device::ndarray())?;
    let loaded=CountNetwork::load(root)?;
    if loaded.input_width!=feature_width(&bundle.config)||loaded.roots!=dre_relations::triplet_head::DOCUMENT_STATES
        ||bundle.config.guidance.emit_log_odds_offset!=emit_offset {
        return Err("converted bundle does not load with its count network and emit offset".into());
    }
    println!("{}",json!({"bundle":root,"optimizer_steps":manifest["optimizer_steps"],"count_network_sha256":hash(&root.join(COUNT_NETWORK_FILE))?,
        "emit_log_odds_offset":emit_offset,"config_sha256":hash(&root.join(CONFIG_FILE))?,"manifest_sha256":hash(&manifest_path)?,
        "loaded":{"model_parameters_on":"cpu","count_network_roots":loaded.roots,"count_network_input_width":loaded.input_width}}));
    Ok(())
}

fn migrate(root:&Path)->Result<(),Box<dyn std::error::Error>>{
    let manifest_path=root.join("manifest.json");
    let (original,mut manifest,names)=verified_manifest(root)?;
    if !names.contains(COUNT_NETWORK_FILE){return Err("bundle has no count network to migrate".into());}
    let old_sha=hash(&root.join(COUNT_NETWORK_FILE))?;
    let old:CountNetwork=serde_json::from_slice(&fs::read(root.join(COUNT_NETWORK_FILE))?)?;
    let (mut network,tau)=old.migrate_learned_tau()?;
    network.provenance=json!({"previous":network.provenance,"migrated_from":{"count_network_sha256":old_sha,
        "manifest_sha256":format!("{:x}",Sha256::digest(&original)),"dropped_learned_count_evidence_strength":tau}});
    let staging=root.join(format!(".count-network-{}",std::process::id()));fs::create_dir(&staging)?;
    network.write(&staging)?;File::open(staging.join(COUNT_NETWORK_FILE))?.sync_all()?;
    for row in manifest["files"].as_array_mut().unwrap().iter_mut(){
        if row["file"]==COUNT_NETWORK_FILE{row["sha256"]=json!(hash(&staging.join(COUNT_NETWORK_FILE))?);}
    }
    let mut manifest_bytes=serde_json::to_vec_pretty(&manifest)?;manifest_bytes.push(b'\n');
    write_new(&staging.join("manifest.json"),&manifest_bytes)?;
    if fs::read(&manifest_path)?!=original{return Err("checkpoint writer changed the manifest".into());}
    fs::rename(staging.join(COUNT_NETWORK_FILE),root.join(COUNT_NETWORK_FILE))?;
    fs::rename(staging.join("manifest.json"),&manifest_path)?;
    fs::remove_dir(&staging)?;File::open(root)?.sync_all()?;
    let loaded=CountNetwork::load(root)?;
    verified_manifest(root)?;
    println!("{}",json!({"bundle":root,"migrated":true,"dropped_tau":tau,"count_network_sha256":hash(&root.join(COUNT_NETWORK_FILE))?,
        "manifest_sha256":hash(&manifest_path)?,"network_updates":loaded.updates}));
    Ok(())
}

fn main()->Result<(),Box<dyn std::error::Error>>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [flag,root] if flag=="--migrate"=>migrate(Path::new(root)),
        [root,seed,offset]=>run(Path::new(root),seed.parse()?,offset.parse()?),
        _=>Err("usage: convert_count_network STOPPED_BUNDLE SEED EMIT_LOG_ODDS_OFFSET | convert_count_network --migrate BUNDLE".into()),
    }
}
