//! Numerically stable gradient norm and clipping for the current production model.
use burn::module::{Module,ModuleVisitor,Param};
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
struct ScaleGradients<'a> { grads:&'a mut GradientsParams,scale:f64 }
impl ModuleVisitor for ScaleGradients<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.remove::<D>(param.id) {
            self.grads.register(param.id,grad.mul_scalar(self.scale));
        }
    }
}
pub fn clip_gradients(model:&RelationExtractor,mut grads:GradientsParams,max_norm:f64)
    ->(GradientsParams,f64) {
    let norm=global_gradient_norm(model,&grads);
    if norm.is_finite()&&norm>max_norm {
        model.visit(&mut ScaleGradients{grads:&mut grads,scale:max_norm/norm});
    }
    (grads,norm)
}

/// Failure-only attribution; never read back parameter-sized gradient buffers.
pub fn report_nonfinite_gradients(model:&impl Module,grads:&GradientsParams) {
    struct Health<'a> { grads:&'a GradientsParams,path:Vec<String> }
    impl ModuleVisitor for Health<'_> {
        fn enter_module(&mut self,name:&str,_kind:&str) { self.path.push(name.into()); }
        fn exit_module(&mut self,_name:&str,_kind:&str) { self.path.pop(); }
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(grad)=self.grads.get::<D>(param.id) {
                let shape=grad.dims();
                let nan=grad.clone().not_equal(grad.clone());
                let infinite=grad.clone().abs().equal_elem(f32::INFINITY);
                let invalid=nan.clone().bool_or(infinite.clone());
                let stats=Tensor::cat(vec![nan.float().sum(),infinite.float().sum(),
                    grad.mask_fill(invalid,0.0).abs().max()],0);
                let values=stats.into_data().to_vec::<f32>().expect("gradient health readback");
                if values[0]>0.0||values[1]>0.0 {
                    eprintln!("nonfinite_gradient parameter={} id={} shape={shape:?} nan={} infinite={} finite_max_abs={}",
                        self.path.join("."),param.id.val(),values[0],values[1],values[2]);
                }
            }
        }
    }
    model.visit(&mut Health{grads,path:Vec::new()});
}

#[cfg(test)]
pub fn fixture_tokenizer_config()->std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json")
}
