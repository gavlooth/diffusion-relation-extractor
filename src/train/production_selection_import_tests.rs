//! Compatible parameters keep Adam history; new decision outputs start their own history.
use super::*;
use burn::prelude::*;
use burn::nn::{Linear,LinearConfig,Initializer};
use burn::optim::GradientsParams;

#[derive(Module,Debug)]
struct Original {retained:Linear}
#[derive(Module,Debug)]
struct Replacement {retained:Linear,added:Linear}

#[test]
fn selection_import_preserves_retained_adam_and_initializes_new_output_on_first_gradient_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(selection_import_preserves_retained_adam_and_initializes_new_output_on_first_gradient_cpu))) {return;}
    let device=Device::ndarray().autodiff();
    let linear=||LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.4}).init(&device);
    let mut original=Original {retained:linear()};
    let input=Tensor::<2>::ones([1,1],&device);
    let config=OptimizerConfig::new().with_weight_decay(0.0);
    let mut old_optimizer=adamw(&config);
    let gradients=GradientsParams::from_grads(original.retained.forward(input.clone()).sum().backward(),&original);
    original=old_optimizer.step(0.01,original,gradients);
    let id=original.retained.weight.id;
    let root=std::env::temp_dir().join(format!("dre-selection-import-{}-{}",std::process::id(),id.val()));
    std::fs::create_dir(&root).unwrap();let cleanup=ImportScratch(root.clone());
    let source=root.join("optimizer.bpk");old_optimizer.to_record().save(&source).unwrap();
    let before=Reader::from_file_exact(&source).unwrap();
    let before_moment=before.tensor_data(&format!("{}.momentum.moment_1",id.val())).unwrap();
    let mut replacement=Replacement {retained:linear(),added:linear()};
    let applied=replacement.apply(original.collect(None,None,false),None,None,false);
    assert!(applied.errors.is_empty()&&applied.unused.is_empty());
    assert_eq!(replacement.retained.weight.id,id);
    let added_id=replacement.added.weight.id;
    let missing_path=root.join("missing-path.bpk");
    let original_record=Reader::from_file_exact(&source).unwrap();
    let metadata=original_record.metadata().clone();let scalars=original_record.scalars().clone();
    let mut writer=Writer::new(original_record.into_tensors().unwrap());
    for key in metadata.keys(){writer=writer.with_metadata(key,"");}
    for (key,&value) in &scalars{writer=writer.with_scalar(key,value);}
    writer.write_to_file(&missing_path).unwrap();
    assert!(load_optimizer_in(&missing_path,&replacement,&config,&root,None).is_err(),
        "missing paths must not bypass parameter-specific optimizer rules");
    let (mut optimizer,event)=load_optimizer_in(&source,&replacement,&config,&root,None).unwrap();
    assert_eq!(event.retained_param_ids,vec![id.val()]);assert!(event.removed_param_ids.is_empty());
    let imported=root.join("imported.bpk");optimizer.to_record().save(&imported).unwrap();
    let imported=Reader::from_file_exact(&imported).unwrap();
    assert_eq!(imported.tensor_data(&format!("{}.momentum.moment_1",id.val())).unwrap(),before_moment);
    assert!(!imported.metadata().contains_key(&added_id.val().to_string()));
    let loss=(replacement.retained.forward(input.clone())+replacement.added.forward(input)).sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&replacement);
    replacement=optimizer.step(0.01,replacement,gradients);
    let updated=root.join("updated.bpk");optimizer.to_record().save(&updated).unwrap();
    let updated=Reader::from_file_exact(&updated).unwrap();
    assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",id.val())]).unwrap(),2);
    assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",added_id.val())]).unwrap(),1);
    assert!(replacement.added.weight.val().to_data().try_to_vec_as::<f32>().unwrap()[0]<0.4);
    drop(cleanup);
}
