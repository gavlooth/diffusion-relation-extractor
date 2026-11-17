//! Retire inert unit loss settings in a stopped v11 bundle using native config serialization.
use std::{fs::{self,File,OpenOptions},io::{Read,Write},path::Path};
use diffusion_relation_extractor::RelationExtractorConfig;
use serde_json::Value;
use sha2::{Digest,Sha256};
fn hash(path:&Path)->Result<String,Box<dyn std::error::Error>>{
    let mut file=File::open(path)?;let mut digest=Sha256::new();let mut buffer=[0u8;65536];
    loop{let count=file.read(&mut buffer)?;if count==0{break;}digest.update(&buffer[..count]);}
    Ok(format!("{:x}",digest.finalize()))
}
fn equivalent(a:&Value,b:&Value)->bool{
    match(a,b){
        (Value::Object(a),Value::Object(b))=>a.len()==b.len()&&a.iter().all(|(key,value)|b.get(key).is_some_and(|other|equivalent(value,other))),
        (Value::Array(a),Value::Array(b))=>a.len()==b.len()&&a.iter().zip(b).all(|(a,b)|equivalent(a,b)),
        (Value::Number(a),Value::Number(b))=>a==b||a.as_f64()==b.as_f64(),
        _=>a==b,
    }
}
fn run(root:&Path)->Result<(),Box<dyn std::error::Error>>{
    let manifest_path=root.join("manifest.json");let original=fs::read(&manifest_path)?;
    let mut manifest:Value=serde_json::from_slice(&original)?;
    if manifest["format"]!="dre-triplet-checkpoint-bundle-1"{return Err("unexpected bundle format".into());}
    let mut names=std::collections::BTreeSet::new();
    for row in manifest["files"].as_array().ok_or("missing bundle inventory")?{
        let name=row["file"].as_str().ok_or("missing member name")?;
        if Path::new(name).file_name().and_then(|name|name.to_str())!=Some(name)||!names.insert(name){return Err("unsafe or duplicate member".into());}
        if row["sha256"]!=hash(&root.join(name))?{return Err(format!("checksum differs: {name}").into());}
    }
    let mut value:Value=serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    if value["model"]!="multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11"{return Err("expected native v11 config".into());}
    let train=value["train"].as_object_mut().ok_or("missing training config")?;
    for key in ["pointer_loss_weight","empty_loss_weight"]{
        if let Some(weight)=train.remove(key){if weight.as_f64()!=Some(1.0){return Err(format!("refusing to retire non-unit {key}").into());}}
    }
    let config:RelationExtractorConfig=serde_json::from_value(value.clone())?;
    config.validate()?;
    if !equivalent(&value,&serde_json::to_value(&config)?){return Err("config contains undeclared fields or changed values".into());}
    let mut bytes=serde_json::to_vec_pretty(&config)?;bytes.push(b'\n');
    RelationExtractorConfig::from_bundle_json(std::str::from_utf8(&bytes)?).map_err(std::io::Error::other)?;
    let entry=manifest["files"].as_array_mut().unwrap().iter_mut().find(|row|row["file"]=="config.json").ok_or("missing config member")?;
    entry["sha256"]=Value::String(format!("{:x}",Sha256::digest(&bytes)));
    let mut manifest_bytes=serde_json::to_vec_pretty(&manifest)?;manifest_bytes.push(b'\n');
    let config_temp=root.join(format!("config.retiring-{}",std::process::id()));
    let manifest_temp=root.join(format!("manifest.retiring-{}",std::process::id()));
    for(path,bytes)in[(&config_temp,&bytes),(&manifest_temp,&manifest_bytes)]{
        let mut file=OpenOptions::new().write(true).create_new(true).open(path)?;file.write_all(bytes)?;file.sync_all()?;
    }
    if fs::read(&manifest_path)?!=original{return Err("checkpoint writer changed the manifest".into());}
    fs::rename(config_temp,root.join("config.json"))?;fs::rename(manifest_temp,manifest_path)?;File::open(root)?.sync_all()?;
    println!("{}",serde_json::json!({"bundle":root,"optimizer_steps":manifest["optimizer_steps"],"manifest_sha256":hash(&root.join("manifest.json"))?}));Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let mut args=std::env::args_os().skip(1);let root=args.next().ok_or("usage: retire_unused_loss_weights STOPPED_BUNDLE")?;
    if args.next().is_some(){return Err("expected one stopped bundle".into());}run(Path::new(&root))
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn native_config_retirement_preserves_float_representation_and_unknown_field_rejection(){
        let config=RelationExtractorConfig::for_tokenizer(
            diffusion_relation_extractor::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            diffusion_relation_extractor::OntologyConfig::synthetic());
        let canonical=serde_json::to_value(&config).unwrap();
        let mut integer=canonical.clone();integer["train"]["optimizer"]["gradient_clip_norm"]=serde_json::json!(1);
        assert_ne!(integer,canonical);
        assert!(equivalent(&integer,&canonical));
        let native:RelationExtractorConfig=serde_json::from_value(integer).unwrap();
        let text=serde_json::to_string(&native).unwrap();
        assert!(text.contains("\"gradient_clip_norm\":1.0"));
        RelationExtractorConfig::from_bundle_json(&text).unwrap();
        let mut unknown=canonical.clone();unknown["train"]["ignored"]=serde_json::json!(1);
        assert!(!equivalent(&unknown,&canonical));
    }
}
