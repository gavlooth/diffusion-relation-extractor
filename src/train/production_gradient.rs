//! Numerically stable gradient norm and clipping for the current production model.
use std::collections::HashSet;
use burn::module::{Module,ModuleVisitor,Param,ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use crate::RelationExtractor;

struct SquaredNorm<'a> { grads:&'a GradientsParams,total:Option<Tensor<1>>,scale:Option<f64> }
impl ModuleVisitor for SquaredNorm<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let grad=if let Some(scale)=self.scale {grad.div_scalar(scale)}else{grad};
            let squared=grad.square().sum();
            self.total=Some(match self.total.take(){Some(total)=>total+squared,None=>squared});
        }
    }
}
struct MaximumGradient<'a> { grads:&'a GradientsParams,maximum:Option<Tensor<1>> }
impl ModuleVisitor for MaximumGradient<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let value=grad.abs().max();
            self.maximum=Some(match self.maximum.take(){Some(maximum)=>maximum.max_pair(value),None=>value});
        }
    }
}
pub fn global_gradient_norm(model:&impl Module,grads:&GradientsParams)->f64 {
    let mut norm=SquaredNorm{grads,total:None,scale:None};model.visit(&mut norm);
    let norm=norm.total.map_or(0.0,|total|f64::from(dre_core::profile::host_readback("gradient_norm.squared_sum",||total.into_scalar::<f32>())).sqrt());
    if !norm.is_infinite(){return norm;}
    let mut maximum=MaximumGradient{grads,maximum:None};model.visit(&mut maximum);
    let maximum=maximum.maximum.map_or(0.0,|value|f64::from(dre_core::profile::host_readback("gradient_norm.maximum",||value.into_scalar::<f32>())));
    if !maximum.is_finite()||maximum==0.0{return norm;}
    let mut scaled=SquaredNorm{grads,total:None,scale:Some(maximum)};model.visit(&mut scaled);
    maximum*scaled.total.map_or(0.0,|total|f64::from(dre_core::profile::host_readback("gradient_norm.scaled_sum",||total.into_scalar::<f32>())).sqrt())
}
struct ScaleAndSplit<'a> { grads:&'a mut GradientsParams,tables:GradientsParams,table_ids:&'a HashSet<ParamId>,scale:Option<f64> }
impl ModuleVisitor for ScaleAndSplit<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.remove::<D>(param.id) {
            let grad=match self.scale{Some(scale)=>grad.mul_scalar(scale),None=>grad};
            if self.table_ids.contains(&param.id){self.tables.register(param.id,grad);}else{self.grads.register(param.id,grad);}
        }
    }
}
pub fn clip_and_split(model:&RelationExtractor,mut grads:GradientsParams,table_ids:&HashSet<ParamId>,max_norm:f64)
    ->(GradientsParams,GradientsParams,f64) {
    let norm=global_gradient_norm(model,&grads);
    let scale=(norm.is_finite()&&norm>max_norm).then(||max_norm/norm);
    let mut split=ScaleAndSplit{grads:&mut grads,tables:GradientsParams::new(),table_ids,scale};model.visit(&mut split);
    let tables=split.tables;(grads,tables,norm)
}

#[cfg(test)]
pub fn fixture_tokenizer_config()->std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json")
}
