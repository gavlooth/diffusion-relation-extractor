//! Actual native source/mention optimization, without a synthetic model or training executable.
//! The production optimizer and clipping visitors must update trained parameters, leave native
//! baseline/pair records unchanged, and reduce a deterministic source-grounded objective.

use super::native_bundle;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use diffusion_relation_extractor::train::gradient_ops::clip_and_split;
use diffusion_relation_extractor::train::production_checkpoint::production_optimizer;
use std::collections::HashSet;

#[derive(Default)]
struct Records(Vec<(ParamId, Vec<usize>, Vec<u32>)>);
impl ModuleVisitor for Records {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let value = param.val();
        self.0.push((param.id,value.dims().to_vec(),value.to_data().try_to_vec_as::<f32>().unwrap()
            .into_iter().map(f32::to_bits).collect()));
    }
}
fn records(model: &impl Module) -> Records {
    let mut values = Records::default();
    model.visit(&mut values);
    values
}
struct Norm<'a> {gradients:&'a GradientsParams,total:Option<Tensor<1>>}
impl ModuleVisitor for Norm<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(gradient)=self.gradients.get::<D>(param.id) {
            let value=gradient.square().sum();
            self.total=Some(match self.total.take() {Some(total)=>total+value,None=>value});
        }
    }
}
fn norm(model:&impl Module,gradients:&GradientsParams)->f64 {
    let mut visitor=Norm {gradients,total:None};model.visit(&mut visitor);
    visitor.total.map_or(0.0,|total|f64::from(total.into_scalar::<f32>()).sqrt())
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn native_source_optimizer_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let (config,_,tokenizer)=native_bundle::fixture();
    let device=dre_core::gpu_device().autodiff();device.seed(7301);
    let mut model=config.init(&device).unwrap();
    let (inputs,sources)=native_bundle::source_batch(&tokenizer,&device);
    assert_eq!(inputs.layout.host.documents_per_row()[0].len(),2,"packed source path");
    let input_ids=inputs.host_ids.clone();
    let baseline=records(&model.baseline).0;let pairs=records(&model.pairs).0;
    let initial_output=records(&model.mention_head.as_ref().unwrap().output).0;
    let mut optimizer=production_optimizer(&config.train.optimizer);
    let mut losses=Vec::new();
    for step in 0..12 {
        let objective=native_bundle::mention_objective(&model,&inputs,&sources);
        assert!(objective.positive_intervals>=sources.len());
        let value=f64::from(objective.total.clone().into_scalar::<f32>());
        assert!(value.is_finite(),"step {step}: native mention loss");losses.push(value);
        let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
        assert!(gradients.get::<2>(model.encoder.embedding.table.weight.id).is_some(),"source gradient reaches encoder");
        assert!(gradients.get::<2>(model.mention_head.as_ref().unwrap().output.weight.id).is_some(),"mention scorer gradient");
        let (gradients,table_gradients,before)=clip_and_split(&model,gradients,&HashSet::new(),0.05);
        assert!(before.is_finite()&&before>0.0,"step {step}: finite nonzero global gradient");
        let after=norm(&model,&gradients);
        assert!(after>0.0&&after<=0.05001,"step {step}: clipped norm {after}");
        assert_eq!(norm(&model,&table_gradients),0.0,"ordinary production optimizer owns table grouping");
        model=optimizer.step(2e-5,model,gradients);
    }
    let mean=|values:&[f64]|values.iter().sum::<f64>()/values.len() as f64;
    assert!(mean(&losses[8..])<mean(&losses[..4]),"native source loss must decrease: {losses:?}");
    assert_ne!(records(&model.mention_head.as_ref().unwrap().output).0,initial_output,"optimizer updates native learned head");
    assert_eq!(records(&model.baseline).0,baseline,"phase-1-only native records remain exact");
    assert_eq!(records(&model.pairs).0,pairs,"unused frozen pair records remain exact");
    assert_eq!(inputs.host_ids,input_ids,"optimizer cannot rewrite source tokens");
    assert_eq!(inputs.input_ids.to_data().try_to_vec_as::<i32>().unwrap(),input_ids);
}
