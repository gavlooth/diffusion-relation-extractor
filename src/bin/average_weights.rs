use std::{collections::BTreeMap, error::Error, fs, io::Read, path::{Path, PathBuf}};
use burn::{store::{bridge, burn_pack::{Reader, Tensor, Writer}}, tensor::TensorData};
use diffusion_relation_extractor::{RelationExtractorConfig, train::checkpoint_bundle::verified_bundle_manifest};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

fn checksum(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = PathBuf::from(args.next().ok_or("usage: average_weights OUTPUT INPUT INPUT...")?);
    let inputs: Vec<PathBuf> = args.map(PathBuf::from).collect();
    average_weights(&output, &inputs)
}

fn average_weights(output: &Path, inputs: &[PathBuf]) -> Result<()> {
    if inputs.len() < 2 { return Err("at least two inputs required".into()); }
    if output.exists() { return Err("output already exists".into()); }
    let manifests = inputs.iter().map(|p| verified_bundle_manifest(p)).collect::<std::result::Result<Vec<_>, _>>()?;
    let newest = (0..inputs.len()).max_by_key(|&i| manifests[i].optimizer_steps).unwrap();
    let configurations = inputs.iter().map(|p| -> Result<Value> {
        let mut value: Value = serde_json::from_str(&fs::read_to_string(p.join("config.json"))?)?;
        // Later saves name the same 16 draws that working-1823 fixed in model code.
        let denoiser = value.get_mut("denoiser").and_then(Value::as_object_mut).ok_or("missing denoiser configuration")?;
        if let Some(draws) = denoiser.remove("draws_per_round") {
            if draws != json!(16) { return Err("checkpoint draws differ from working-1823's fixed 16".into()); }
        }
        let config = RelationExtractorConfig::from_bundle_json(&serde_json::to_string(&value)?)?;
        config.validate()?;
        Ok(serde_json::to_value(config)?)
    }).collect::<Result<Vec<_>>>()?;
    if configurations.iter().any(|v| v != &configurations[newest]) {
        return Err("normalized checkpoint configurations differ".into());
    }
    let mut tables = Vec::with_capacity(inputs.len());
    let mut metadata = BTreeMap::new();
    let mut scalars = BTreeMap::new();
    for (i, path) in inputs.iter().enumerate() {
        let reader = Reader::from_file_exact(path.join("model.bpk"))?;
        if i == newest { metadata = reader.metadata().clone(); scalars = reader.scalars().clone(); }
        tables.push(reader.into_tensors()?);
    }
    let reference = &tables[newest];
    for table in &tables {
        if table.len() != reference.len() { return Err("tensor counts differ".into()); }
        for (a, b) in table.iter().zip(reference) {
            if a.name != b.name || a.dtype != b.dtype || a.shape != b.shape || a.param_id.is_some() != b.param_id.is_some() {
                return Err(format!("tensor metadata differs for {}", b.name).into());
            }
        }
    }
    let mut tensors = Vec::with_capacity(reference.len());
    let mut float_parameters = 0;
    let mut float_elements = 0_usize;
    let mut encoder_parameters = 0;
    let mut dtypes = BTreeMap::<String, usize>::new();
    for (index, tensor) in reference.iter().enumerate() {
        *dtypes.entry(format!("{:?}", tensor.dtype)).or_default() += 1;
        if !(tensor.dtype.is_float() && tensor.param_id.is_some()) {
            tensors.push(tensor.clone());
            continue;
        }
        float_parameters += 1;
        float_elements += tensor.shape.iter().product::<usize>();
        if tensor.name.starts_with("encoder.") { encoder_parameters += 1; }
        let sources: Vec<Tensor> = tables.iter().map(|t| t[index].clone()).collect();
        let dtype = tensor.dtype;
        let shape = tensor.shape.clone();
        tensors.push(Tensor::deferred(tensor.name.clone(), dtype, shape.clone(), tensor.param_id, tensor.byte_len(), move || {
            let mut values = bridge::to_data(&sources[0])?.iter::<f64>().collect::<Vec<_>>();
            for source in &sources[1..] {
                let data = bridge::to_data(source)?;
                for (sum, value) in values.iter_mut().zip(data.iter::<f64>()) { *sum += value; }
            }
            for value in &mut values {
                *value /= sources.len() as f64;
                if !value.is_finite() { return Err(burn::store::burn_pack::Error::ValidationError("nonfinite mean".into())); }
            }
            Ok(TensorData::new(values, shape.clone()).convert_dtype(dtype).into_bytes())
        }));
    }
    if float_parameters == 0 || encoder_parameters == 0 { return Err("model or encoder has no float parameters".into()); }
    fs::create_dir_all(&output)?;
    for entry in fs::read_dir(&inputs[newest])? {
        let entry = entry?;
        if !entry.file_type()?.is_file() { return Err("checkpoint contains a non-file member".into()); }
        if entry.file_name() != "model.bpk" && entry.file_name() != "manifest.json" { fs::copy(entry.path(), output.join(entry.file_name()))?; }
    }
    let mut writer = Writer::new(tensors);
    for (key, value) in metadata { writer = writer.with_metadata(&key, &value); }
    for (key, value) in scalars { writer = writer.with_scalar(&key, value); }
    writer.write_to_file(output.join("model.bpk"))?;
    let model_sha256 = checksum(&output.join("model.bpk"))?;
    let mut manifest = manifests[newest].clone();
    manifest.files.iter_mut().find(|f| f.file == "model.bpk").ok_or("manifest lacks model.bpk")?.sha256 = model_sha256.clone();
    fs::write(output.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "inputs":inputs,"output":output,"newest":inputs[newest],"steps":manifests.iter().map(|m|m.optimizer_steps).collect::<Vec<_>>(),
        "model_sha256":model_sha256,"tensors":reference.len(),"float_parameters":float_parameters,
        "float_elements":float_elements,"encoder_parameters":encoder_parameters,"dtypes":dtypes,
        "accumulation":"f64; rounded to source dtype", "non_parameter_state":"copied from newest", "optimizer":"copied from newest, evaluation only"
    }))?);
    Ok(())
}

fn main() { if let Err(error) = run() { eprintln!("{error}"); std::process::exit(1); } }

#[cfg(all(test, unix))]
#[path = "../../tests/common/mod.rs"]
mod test_common;

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use diffusion_relation_extractor::{BundleManifest, OntologyConfig, TextConfig,
        train::checkpoint_bundle::{BUNDLE_FORMAT, FileChecksum}};

    struct RestoreDirectoryWrites<'a>(&'a [PathBuf]);
    impl Drop for RestoreDirectoryWrites<'_> {
        fn drop(&mut self) {
            for path in self.0 {
                fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
    }

    fn input(path: &Path, step: usize, offset: f32) {
        fs::create_dir(path).unwrap();
        let config = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(), "0".repeat(64), 32),
            OntologyConfig::synthetic(),
        );
        fs::write(path.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        fs::write(path.join("tokenizer.json"), b"{}").unwrap();
        fs::write(path.join("optimizer.bpk"), format!("optimizer-{step}")).unwrap();
        fs::write(path.join("resume.json"), format!("{{\"next_step\":{step}}}")).unwrap();
        Writer::new(vec![
            bridge::from_data(TensorData::new(vec![offset + 1.0, offset + 3.0], [2]), "encoder.weight".into(), Some(1)),
            bridge::from_data(TensorData::new(vec![offset + 2.0, offset + 4.0], [2]), "head.weight".into(), Some(2)),
            bridge::from_data(TensorData::new(vec![step as i32], [1]), "saved_step".into(), None),
        ]).with_metadata("input", &step.to_string()).write_to_file(path.join("model.bpk")).unwrap();
        let files = ["config.json", "model.bpk", "tokenizer.json", "optimizer.bpk", "resume.json"]
            .into_iter().map(|file| FileChecksum { file: file.into(), sha256: checksum(&path.join(file)).unwrap() }).collect();
        let manifest = BundleManifest { format: BUNDLE_FORMAT.into(), phase: 2,
            optimizer_steps: step, relation_prior: "uniform".into(), ablation_switches: BTreeMap::new(), files };
        fs::write(path.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        for entry in fs::read_dir(path).unwrap() {
            fs::set_permissions(entry.unwrap().path(), fs::Permissions::from_mode(0o444)).unwrap();
        }
        fs::set_permissions(path, fs::Permissions::from_mode(0o555)).unwrap();
    }

    #[test]
    fn averages_read_only_bundles_without_changing_weights_or_newest_state_rules() {
        let root = test_common::TempRoot::new("dre-read-only-average");
        let inputs = [root.join("first"), root.join("latest")];
        input(&inputs[0], 1, 0.0);
        input(&inputs[1], 2, 4.0);
        let _restore = RestoreDirectoryWrites(&inputs);
        let original_manifests: Vec<_> = inputs.iter().map(|path| fs::read(path.join("manifest.json")).unwrap()).collect();
        let output = root.join("mean");
        average_weights(&output, &inputs).unwrap();
        let manifest = verified_bundle_manifest(&output).unwrap();
        assert_eq!(manifest.optimizer_steps, 2);
        assert!(!fs::metadata(output.join("manifest.json")).unwrap().permissions().readonly());
        for file in ["config.json", "tokenizer.json", "optimizer.bpk", "resume.json"] {
            assert_eq!(fs::read(output.join(file)).unwrap(), fs::read(inputs[1].join(file)).unwrap());
        }
        let reader = Reader::from_file_exact(output.join("model.bpk")).unwrap();
        assert_eq!(reader.metadata()["input"], "2");
        for tensor in reader.into_tensors().unwrap() {
            let data = bridge::to_data(&tensor).unwrap();
            match tensor.name.as_str() {
                "encoder.weight" => assert_eq!(data.iter::<f32>().collect::<Vec<_>>(), [3.0, 5.0]),
                "head.weight" => assert_eq!(data.iter::<f32>().collect::<Vec<_>>(), [4.0, 6.0]),
                "saved_step" => assert_eq!(data.iter::<i32>().collect::<Vec<_>>(), [2]),
                other => panic!("unexpected tensor {other}"),
            }
        }
        for (path, original) in inputs.iter().zip(original_manifests) {
            assert!(fs::metadata(path).unwrap().permissions().readonly());
            assert_eq!(fs::read(path.join("manifest.json")).unwrap(), original);
            for entry in fs::read_dir(path).unwrap() {
                assert!(entry.unwrap().metadata().unwrap().permissions().readonly());
            }
            verified_bundle_manifest(path).unwrap();
        }
    }
}
