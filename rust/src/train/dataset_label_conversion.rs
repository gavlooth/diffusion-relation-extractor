//! Closed-bundle helpers shared by checkpoint conversion: strict member inventory, JSON I/O and
//! an atomically published temporary bundle.
use std::collections::BTreeSet;
use std::path::{Path,PathBuf};
use burn::module::ParamId;
use serde_json::Value;
use super::checkpoint_bundle::{BundleError,BundleManifest,MANIFEST_FILE,verified_bundle_manifest};
use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE};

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

#[cfg(test)]
mod tests{
    use super::*;
    use super::super::checkpoint_bundle::{CONFIG_FILE,FileChecksum,checksum};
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
