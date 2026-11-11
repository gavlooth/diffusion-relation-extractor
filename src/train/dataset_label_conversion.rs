//! Refresh dataset label inventories and definitions without changing learned tensors.
use std::collections::BTreeSet;
use std::path::{Path,PathBuf};
use burn::module::ParamId;
use serde_json::{Value,json};
use super::checkpoint_bundle::{BundleError,BundleManifest,FileChecksum,CONFIG_FILE,MANIFEST_FILE,
    ablation_switches,checksum,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,publish_new_bundle,read_resume};

pub const CONVERSION_FILE:&str="dataset_label_conversion.json";
const SOURCE_ONTOLOGY:&str="audited-directed-529-v1";
const FORMAT:&str="dre-dataset-label-conversion-1";
pub(crate) fn invalid(e:impl ToString)->BundleError{BundleError::Format(e.to_string())}
pub(crate) fn io(p:&Path,e:impl ToString)->BundleError{BundleError::Io(p.into(),e.to_string())}
pub(crate) fn read_json(p:&Path)->Result<Value,BundleError>{serde_json::from_slice(&std::fs::read(p).map_err(|e|io(p,e))?).map_err(invalid)}
pub(crate) fn write_json(p:&Path,value:&impl serde::Serialize)->Result<(),BundleError>{std::fs::write(p,serde_json::to_vec_pretty(value).map_err(invalid)?).map_err(|e|io(p,e))}

pub(crate) struct TemporaryBundle(pub(crate) PathBuf);
impl Drop for TemporaryBundle{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
impl TemporaryBundle{
    pub(crate) fn new(parent:&Path)->Result<Self,BundleError>{loop{
        let p=parent.join(format!(".dataset-labels-{}-{}.tmp",std::process::id(),ParamId::new().val()));
        match std::fs::create_dir(&p){Ok(())=>return Ok(Self(p)),Err(e)if e.kind()==std::io::ErrorKind::AlreadyExists=>continue,Err(e)=>return Err(io(&p,e))}
    }}
    pub(crate) fn sync(&self)->Result<(),BundleError>{
        for entry in std::fs::read_dir(&self.0).map_err(|e|io(&self.0,e))?{
            let p=entry.map_err(|e|io(&self.0,e))?.path();std::fs::File::open(&p).and_then(|f|f.sync_all()).map_err(|e|io(&p,e))?;
        }
        std::fs::File::open(&self.0).and_then(|f|f.sync_all()).map_err(|e|io(&self.0,e))
    }
}
pub(crate) fn closed_bundle(dir:&Path)->Result<BundleManifest,BundleError>{
    if !dir.symlink_metadata().map_err(|e|io(dir,e))?.is_dir(){return Err(invalid("bundle must be a real directory, not a symlink"));}
    let mut members=BTreeSet::new();
    for entry in std::fs::read_dir(dir).map_err(|e|io(dir,e))?{
        let entry=entry.map_err(|e|io(dir,e))?;
        if !entry.file_type().map_err(|e|io(&entry.path(),e))?.is_file(){return Err(invalid("bundle contains a nonregular member"));}
        members.insert(entry.file_name());
    }
    if !members.remove(std::ffi::OsStr::new(MANIFEST_FILE)){return Err(invalid("bundle is missing its regular manifest"));}
    let manifest=verified_bundle_manifest(dir)?;
    for entry in &manifest.files{
        if Path::new(&entry.file).components().count()!=1||!members.remove(std::ffi::OsStr::new(entry.file.as_str())){
            return Err(invalid("bundle requires unique flat regular members"));
        }
    }
    for name in[OPTIMIZER_FILE,RESUME_FILE]{if !manifest.files.iter().any(|e|e.file==name){return Err(invalid(format!("bundle lacks checksummed {name}")));}}
    if !members.is_empty(){return Err(invalid("bundle contains an unchecksummed member"));}
    Ok(manifest)
}
fn refresh_resume(mut value:Value,old:&[String],new:&[String])->Result<Value,BundleError>{
    let loader=value.get_mut("loader").ok_or_else(||invalid("resume lacks loader"))?;
    if !loader.is_null(){
        if loader.get("labels")!=Some(&serde_json::to_value(old).map_err(invalid)?){return Err(invalid("saved loader labels differ from source ontology"));}
        loader["labels"]=serde_json::to_value(new).map_err(invalid)?;
    }
    Ok(value)
}

/// Copy all learned state byte-for-byte; change only ontology/schema metadata and loader label IDs.
pub fn migrate_dataset_labels(source:&Path,target:&Path)->Result<BundleManifest,BundleError>{
    if target.symlink_metadata().is_ok(){return Err(invalid("conversion output must be a new directory"));}
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let parent=target.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e|io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e|io(source,e))?){
        return Err(invalid("output must be outside the preserved source bundle"));
    }
    if original.files.iter().any(|f|f.file==CONVERSION_FILE){return Err(invalid("source already contains this dataset-label conversion"));}
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=crate::config::TRIPLET_MODEL||value["learned_output_policy"]!=crate::config::LEARNED_OUTPUT_POLICY
        ||value["ontology"]["version"]!=SOURCE_ONTOLOGY||original.phase!=2||original.relation_prior!="uniform"{
        return Err(invalid("expected current v6/v9 checkpoint with the previous audited dataset inventory"));
    }
    // Deserialize old metadata without treating its superseded definitions as current audited definitions.
    let old:crate::config::RelationExtractorConfig=serde_json::from_value(value.clone()).map_err(invalid)?;
    for(key,expected)in ablation_switches(&old){
        if original.ablation_switches.get(&key)!=Some(&expected){return Err(invalid(format!("source manifest/config policy differs: {key}")));}
    }
    let ontology=crate::config::OntologyConfig::from_native_labels(crate::ontology::native_relations().iter().map(|r|r.label.clone()).collect())
        .map_err(invalid)?;
    if old.ontology.labels.len()!=530||ontology.labels.len()!=638||old.ontology.no_relation!=ontology.no_relation
        ||old.ontology.labels.iter().any(|id|!ontology.labels.contains(id)){
        return Err(invalid("dataset inventory must retain every previous identity and add the audited negative-only labels"));
    }
    let(schemas,default_schema)=crate::schema_domain::schemas_for_ontology(&ontology).map_err(invalid)?;
    for previous in &old.output_schemas{
        let next=schemas.iter().find(|s|s.id==previous.id).ok_or_else(||invalid("dataset schema was removed"))?;
        for(alias,id)in &previous.label_mapping{
            if next.label_mapping.get(alias)!=Some(id){return Err(invalid(format!("existing native mapping changed: {alias}")));}
        }
    }
    if default_schema!=old.default_output_schema{return Err(invalid("default output schema changed"));}
    value["ontology"]=serde_json::to_value(&ontology).map_err(invalid)?;
    value["output_schemas"]=serde_json::to_value(&schemas).map_err(invalid)?;
    let config=crate::config::RelationExtractorConfig::from_bundle_value(value.clone()).map_err(BundleError::Config)?;
    let state=read_resume(source)?;
    if state.next_step!=original.optimizer_steps||state.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder){
        return Err(invalid("source resume/manifest clock or freeze state differs"));
    }
    let resume=refresh_resume(read_json(&source.join(RESUME_FILE))?,&old.ontology.labels,&ontology.labels)?;
    let temporary=TemporaryBundle::new(parent)?;
    for file in &original.files{
        if matches!(file.file.as_str(),CONFIG_FILE|RESUME_FILE){continue;}
        let to=temporary.0.join(&file.file);
        std::fs::copy(source.join(&file.file),&to).map_err(|e|io(&to,e))?;
        if checksum(&to)?!=file.sha256{return Err(invalid("source changed during copy"));}
    }
    write_json(&temporary.0.join(CONFIG_FILE),&value)?;
    write_json(&temporary.0.join(RESUME_FILE),&resume)?;
    read_resume(&temporary.0)?;
    write_json(&temporary.0.join(CONVERSION_FILE),&json!({
        "format":FORMAT,"source_manifest_sha256":source_hash,"source_files":original.files,
        "source_ontology":SOURCE_ONTOLOGY,"target_ontology":crate::ontology::ONTOLOGY_VERSION,
        "optimizer_steps":original.optimizer_steps,"old_classes":old.ontology.labels.len(),"new_classes":ontology.labels.len(),
        "schemas":schemas.iter().map(|s|json!({"id":s.id,"classes":s.labels.len()})).collect::<Vec<_>>(),
        "preservation":"all model/optimizer/tokenizer payload bytes unchanged; resume values unchanged except loader.labels; no fit, initialization, rewind or learning-rate change",
        "resume_changed_fields":["loader.labels"]
    }))?;
    let mut manifest=original.clone();manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("dataset_label_conversion".into(),FORMAT.into());
    for file in &mut manifest.files{
        if matches!(file.file.as_str(),CONFIG_FILE|RESUME_FILE){file.sha256=checksum(&temporary.0.join(&file.file))?;}
    }
    manifest.files.push(FileChecksum{file:CONVERSION_FILE.into(),sha256:checksum(&temporary.0.join(CONVERSION_FILE))?});
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    if closed_bundle(source)?!=original||checksum(&source.join(MANIFEST_FILE))?!=source_hash{return Err(invalid("source changed during dataset-label conversion"));}
    closed_bundle(&temporary.0)?;temporary.sync()?;publish_new_bundle(&temporary.0,target)?;Ok(manifest)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn resume_preserves_full_width_counters_and_changes_only_loader_labels(){
        let old=vec!["NO_RELATION".into(),"a".into()];let new=vec!["NO_RELATION".into(),"a".into(),"b".into()];
        let source=json!({"next_step":1234,"rng_seed":u64::MAX,"consumed_tokens":9007199254740993u64,
            "best_f1":0.125,"recorded_options":{"seed":u64::MAX,"learning_rate":0.0002},
            "loader":{"labels":old,"next_sequence":9007199254740993u64,"pending":[{"byte_offset":999,"sequence":7}]}});
        let result=refresh_resume(source.clone(),&old,&new).unwrap();
        let bytes=serde_json::to_vec(&result).unwrap();let mut restored:Value=serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored["loader"]["labels"],json!(new));restored["loader"]["labels"]=json!(old);
        assert_eq!(restored,source);
        assert!(refresh_resume(source,&["wrong".into()],&new).is_err());
    }
    #[test]
    fn closed_conversion_bundle_rejects_untracked_corrupt_duplicate_and_symlink_members(){
        use super::super::checkpoint_bundle::{BUNDLE_FORMAT,TOKENIZER_CONFIG_FILE,WEIGHTS_FILE};
        let temporary=TemporaryBundle::new(&std::env::temp_dir()).unwrap();
        let root=&temporary.0;let mut files=Vec::new();
        for name in[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE,RESUME_FILE,OPTIMIZER_FILE]{
            std::fs::write(root.join(name),name.as_bytes()).unwrap();
            files.push(FileChecksum{file:name.into(),sha256:checksum(&root.join(name)).unwrap()});
        }
        let manifest=BundleManifest{format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:7,
            relation_prior:"uniform".into(),ablation_switches:Default::default(),files};
        write_json(&root.join(MANIFEST_FILE),&manifest).unwrap();
        assert_eq!(closed_bundle(root).unwrap(),manifest);
        std::fs::write(root.join("untracked"),b"not checksummed").unwrap();
        assert!(closed_bundle(root).is_err());std::fs::remove_file(root.join("untracked")).unwrap();
        std::fs::write(root.join(RESUME_FILE),b"corrupt").unwrap();
        assert!(closed_bundle(root).is_err());std::fs::write(root.join(RESUME_FILE),RESUME_FILE.as_bytes()).unwrap();
        let mut duplicate=manifest.clone();duplicate.files.push(duplicate.files[0].clone());
        write_json(&root.join(MANIFEST_FILE),&duplicate).unwrap();assert!(closed_bundle(root).is_err());
        write_json(&root.join(MANIFEST_FILE),&manifest).unwrap();
        std::fs::remove_file(root.join(OPTIMIZER_FILE)).unwrap();
        std::os::unix::fs::symlink(root.join(WEIGHTS_FILE),root.join(OPTIMIZER_FILE)).unwrap();
        assert!(closed_bundle(root).is_err());
    }
}
