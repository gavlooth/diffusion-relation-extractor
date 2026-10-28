//! Global gradient reduction and clipping used by production optimization.

use std::collections::HashSet;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use crate::model::RelationExtractor;

/// `Σ ‖g‖²` over every parameter that received a gradient.
struct SquaredNorm<'a> {
    grads: &'a GradientsParams,
    total: Option<Tensor<1>>,
    scale: Option<f64>,
}

impl ModuleVisitor for SquaredNorm<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.get::<D>(param.id) {
            let grad = if let Some(scale)=self.scale {grad.div_scalar(scale)} else {grad};
            let squared = grad.square().sum();
            self.total = Some(match self.total.take() {
                Some(total) => total + squared,
                None => squared,
            });
        }
    }
}

struct MaximumGradient<'a> { grads: &'a GradientsParams, maximum: Option<Tensor<1>> }
impl ModuleVisitor for MaximumGradient<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let value=grad.abs().max();
            self.maximum=Some(match self.maximum.take() {Some(maximum)=>maximum.max_pair(value),None=>value});
        }
    }
}

pub(super) fn global_gradient_norm(model:&impl Module,grads:&GradientsParams)->f64 {
    let mut norm = SquaredNorm { grads, total: None, scale: None };
    model.visit(&mut norm);
    let norm = norm.total.map_or(0.0, |total| f64::from(total.into_scalar::<f32>()).sqrt());
    if !norm.is_infinite() { return norm; }
    // Finite gradients can overflow when squared in FP32. Only this rare path pays for a
    // maximum and rescaled reduction. Actual NaN/Inf gradients remain nonfinite and are rejected.
    let mut maximum=MaximumGradient {grads,maximum:None};
    model.visit(&mut maximum);
    let maximum=maximum.maximum.map_or(0.0,|value|f64::from(value.into_scalar::<f32>()));
    if !maximum.is_finite() || maximum == 0.0 { return norm; }
    let mut scaled=SquaredNorm {grads,total:None,scale:Some(maximum)};
    model.visit(&mut scaled);
    maximum*scaled.total.map_or(0.0,|total|f64::from(total.into_scalar::<f32>()).sqrt())
}

/// Scales every gradient and moves the gradients of `table_ids` into their own set.
struct ScaleAndSplit<'a> {
    grads: &'a mut GradientsParams,
    tables: GradientsParams,
    table_ids: &'a HashSet<ParamId>,
    scale: Option<f64>,
}

impl ModuleVisitor for ScaleAndSplit<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(grad) = self.grads.remove::<D>(param.id) {
            let grad = match self.scale {
                Some(scale) => grad.mul_scalar(scale),
                None => grad,
            };
            if self.table_ids.contains(&param.id) {
                self.tables.register(param.id, grad);
            } else {
                self.grads.register(param.id, grad);
            }
        }
    }
}

/// Global-norm clipping, then `(other gradients, gradients of table_ids, norm before clipping)`.
pub fn clip_and_split(
    model: &RelationExtractor,
    mut grads: GradientsParams,
    table_ids: &HashSet<ParamId>,
    max_norm: f64,
) -> (GradientsParams, GradientsParams, f64) {
    let norm = global_gradient_norm(model, &grads);
    let scale = (norm.is_finite() && norm > max_norm).then(|| max_norm / norm);
    let mut split = ScaleAndSplit { grads: &mut grads, tables: GradientsParams::new(), table_ids, scale };
    model.visit(&mut split);
    let tables = split.tables;
    (grads, tables, norm)
}

#[cfg(test)]
mod gradient_norm_tests {
    use super::*;
    use burn::prelude::Device;
    #[derive(Module,Debug)]
    struct Fixture { a:Param<Tensor<1>>,b:Param<Tensor<2>> }
    fn fixture(values:[f32;3])->(Fixture,GradientsParams) {
        let device=Device::ndarray();
        let model=Fixture {a:Param::from_tensor(Tensor::zeros([2],&device)),
            b:Param::from_tensor(Tensor::zeros([1,1],&device))};
        let mut grads=GradientsParams::new();
        grads.register(model.a.id,Tensor::<1>::from_floats([values[0],values[1]],&device));
        grads.register(model.b.id,Tensor::<2>::from_floats([[values[2]]],&device));
        (model,grads)
    }
    #[test]
    fn finite_overflow_norm_and_configured_clip_match_f64() {
        for values in [[3.0,4.0,-12.0],[3e20,-4e20,1e19],[f32::MAX/2.0,-f32::MAX/4.0,1.0]] {
            for clip in [1.0,0.25] {
            let (model,mut grads)=fixture(values);
            let reference=values.iter().map(|&v|f64::from(v).powi(2)).sum::<f64>().sqrt();
            let norm=global_gradient_norm(&model,&grads);
            assert!((norm/reference-1.0).abs()<3e-6,"{norm} != {reference}");
            let tables=HashSet::new();
            let mut split=ScaleAndSplit {grads:&mut grads,tables:GradientsParams::new(),table_ids:&tables,scale:Some(clip/norm)};
            model.visit(&mut split);
            let actual=grads.get::<1>(model.a.id).unwrap().into_data().try_to_vec_as::<f32>().unwrap();
            for (&actual,&value) in actual.iter().zip(&values) {
                assert!((f64::from(actual)-clip*f64::from(value)/reference).abs()<3e-6);
            }
        }
            }
    }
    #[test]
    fn actual_nonfinite_gradients_are_not_hidden() {
        for values in [[f32::NAN,0.0,0.0],[f32::INFINITY,0.0,0.0]] {
            let (model,grads)=fixture(values);
            assert!(!global_gradient_norm(&model,&grads).is_finite());
        }
        let (model,grads)=fixture([0.0;3]);
        assert_eq!(global_gradient_norm(&model,&grads),0.0);
    }
}
