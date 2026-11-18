//! H049 (docs/true_soft_diffusion_design.md §23): add the count network to a stopped native
//! bundle, in place. Every document root starts at H047's feature-free Re-DocRED count law and
//! the count evidence strength is zero, so the count state has no effect until training moves
//! it. The neural weights, optimizer and resume state are unchanged; H047's completion prior,
//! which the count node replaces, is removed from the bundle.
use std::{fs::{self,File,OpenOptions},io::{Read,Write},path::Path};
use diffusion_relation_extractor::RelationExtractorConfig;
use diffusion_relation_extractor::train::count_network::{COUNT_NETWORK_FILE,CountNetwork};
use serde_json::{Value,json};
use sha2::{Digest,Sha256};

const COMPLETION_PRIOR_FILE:&str="completion_prior.json";

fn hash(path:&Path)->Result<String,Box<dyn std::error::Error>>{
    let mut file=File::open(path)?;let mut digest=Sha256::new();let mut buffer=[0u8;65536];
    loop{let count=file.read(&mut buffer)?;if count==0{break;}digest.update(&buffer[..count]);}
    Ok(format!("{:x}",digest.finalize()))
}

fn run(root:&Path,seed:u64)->Result<(),Box<dyn std::error::Error>>{
    let manifest_path=root.join("manifest.json");let original=fs::read(&manifest_path)?;
    let mut manifest:Value=serde_json::from_slice(&original)?;
    if manifest["format"]!="dre-triplet-checkpoint-bundle-1"{return Err("unexpected bundle format".into());}
    let mut names=std::collections::BTreeSet::new();
    for row in manifest["files"].as_array().ok_or("missing bundle inventory")?{
        let name=row["file"].as_str().ok_or("missing member name")?;
        if Path::new(name).file_name().and_then(|name|name.to_str())!=Some(name)||!names.insert(name.to_owned()){return Err("unsafe or duplicate member".into());}
        if row["sha256"]!=hash(&root.join(name))?{return Err(format!("checksum differs: {name}").into());}
    }
    if names.contains(COUNT_NETWORK_FILE)||root.join(COUNT_NETWORK_FILE).exists(){return Err("bundle already has a count network".into());}
    let config=RelationExtractorConfig::from_bundle_json(&fs::read_to_string(root.join("config.json"))?).map_err(std::io::Error::other)?;
    config.validate()?;
    let mut network=CountNetwork::initial(config.encoder.embedding.d_model,dre_relations::triplet_head::DOCUMENT_STATES,seed);
    network.provenance=json!({"initialization":network.provenance,"source_manifest_sha256":format!("{:x}",Sha256::digest(&original)),
        "source_optimizer_steps":manifest["optimizer_steps"],"removed_member":names.contains(COMPLETION_PRIOR_FILE).then_some(COMPLETION_PRIOR_FILE)});
    network.validate()?;
    let staging=root.join(format!(".count-network-{}",std::process::id()));fs::create_dir(&staging)?;
    network.write(&staging)?;
    let files=manifest["files"].as_array_mut().unwrap();
    files.retain(|row|row["file"]!=COMPLETION_PRIOR_FILE);
    files.push(json!({"file":COUNT_NETWORK_FILE,"sha256":hash(&staging.join(COUNT_NETWORK_FILE))?}));
    let mut manifest_bytes=serde_json::to_vec_pretty(&manifest)?;manifest_bytes.push(b'\n');
    let manifest_temp=staging.join("manifest.json");
    {let mut file=OpenOptions::new().write(true).create_new(true).open(&manifest_temp)?;file.write_all(&manifest_bytes)?;file.sync_all()?;}
    File::open(staging.join(COUNT_NETWORK_FILE))?.sync_all()?;
    if fs::read(&manifest_path)?!=original{return Err("checkpoint writer changed the manifest".into());}
    fs::rename(staging.join(COUNT_NETWORK_FILE),root.join(COUNT_NETWORK_FILE))?;
    fs::rename(&manifest_temp,&manifest_path)?;
    if root.join(COMPLETION_PRIOR_FILE).exists(){fs::remove_file(root.join(COMPLETION_PRIOR_FILE))?;}
    fs::remove_dir(&staging)?;File::open(root)?.sync_all()?;
    println!("{}",json!({"bundle":root,"optimizer_steps":manifest["optimizer_steps"],"count_network_sha256":hash(&root.join(COUNT_NETWORK_FILE))?,
        "manifest_sha256":hash(&manifest_path)?}));
    Ok(())
}

fn main()->Result<(),Box<dyn std::error::Error>>{
    let mut args=std::env::args().skip(1);
    let (Some(root),Some(seed),None)=(args.next(),args.next(),args.next()) else {return Err("usage: convert_count_network STOPPED_BUNDLE SEED".into());};
    run(Path::new(&root),seed.parse()?)
}
