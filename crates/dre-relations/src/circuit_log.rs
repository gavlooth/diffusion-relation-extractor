//! Compensated two-FP32 log coordinates for the short circuit chain.
//!
//! A scalar log mass can be huge while its small residual decides a later
//! conditional. Never collapse the coordinates before cancellation/reduction.
//! This targets the reported finite 1e8 witnesses; it is not arbitrary precision.
use burn::prelude::*;
use std::ops::{Add, Sub};

#[derive(Debug, Clone)]
pub(crate) struct LogValue<const D: usize> {
    pub high: Tensor<D>,
    pub low: Tensor<D>,
    // Only rank-three messages use this cache. Reusing a fused output must not
    // allocate/copy another packed vector at every subsequent chain step.
    packed: std::sync::OnceLock<Tensor<4>>,
}

fn two_sum<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> (Tensor<D>, Tensor<D>) {
    let high = a.clone() + b.clone();
    let virtual_b = high.clone() - a.clone();
    let low = (a - (high.clone() - virtual_b.clone())) + (b - virtual_b);
    let invalid = high.clone().is_finite().bool_not();
    (high, low.mask_fill(invalid, 0.0))
}

impl<const D: usize> LogValue<D> {
    pub fn new(high: Tensor<D>, low: Tensor<D>) -> Self {
        Self { high, low, packed: std::sync::OnceLock::new() }
    }
    pub fn from_tensor(high: Tensor<D>) -> Self {
        let dims=high.dims();
        let low=if dims.contains(&0) {Tensor::<D>::zeros(dims,&high.device())}
            else {Tensor::<D>::zeros([1;D],&high.device()).expand(dims)};
        Self::new(high, low)
    }
    pub fn value(&self) -> Tensor<D> { self.high.clone() + self.low.clone() }
    pub fn dims(&self) -> [usize; D] { self.high.dims() }
    pub fn device(&self) -> Device { self.high.device() }
    pub fn is_finite(&self) -> Tensor<D, Bool> {
        self.high.clone().is_finite().bool_and(self.low.clone().is_finite())
    }
    pub fn is_tracked(&self) -> bool { self.high.is_tracked() || self.low.is_tracked() }
    pub fn computation(&self, detached: bool) -> Self {
        if !detached { return self.clone(); }
        let result = Self::new(self.high.clone().inner(), self.low.clone().inner());
        if let Some(packed) = self.packed.get() { let _ = result.packed.set(packed.clone().inner()); }
        result
    }
    pub fn inner(self) -> Self { self.computation(true) }
    pub fn slice<const N: usize>(self, ranges: [std::ops::Range<usize>; N]) -> Self {
        Self::new(self.high.slice(ranges.clone()), self.low.slice(ranges))
    }
    pub fn select(self, dim: usize, indices: Tensor<1, Int>) -> Self {
        Self::new(self.high.select(dim, indices.clone()), self.low.select(dim, indices))
    }
    pub fn cat(values: Vec<Self>, dim: usize) -> Self {
        let (high, low): (Vec<_>, Vec<_>) = values.into_iter().map(|value|(value.high,value.low)).unzip();
        Self::new(Tensor::cat(high, dim), Tensor::cat(low, dim))
    }
    pub fn reshape<const E: usize>(self, dims: [usize; E]) -> LogValue<E> {
        LogValue::new(self.high.reshape(dims), self.low.reshape(dims))
    }
    pub fn mask_fill(self, mask: Tensor<D, Bool>, value: f32) -> Self {
        Self::new(self.high.mask_fill(mask.clone(), value), self.low.mask_fill(mask, 0.0))
    }
    pub fn mask_where(self, mask: Tensor<D, Bool>, value: Self) -> Self {
        Self::new(self.high.mask_where(mask.clone(), value.high), self.low.mask_where(mask, value.low))
    }
    pub fn logsumexp(self, dim: usize) -> Self {
        let dims = self.dims();
        let autodiff=self.device().is_autodiff();
        // Both centering coordinates are statistics with stopped gradients.
        // Keep max/selection/mask work off the tape from its inputs onward.
        let maximum_high = self.high.clone().inner().max_dim(dim);
        let selected = self.high.clone().inner().equal(maximum_high.clone().expand(dims));
        let maximum_low = self.low.clone().inner().mask_fill(selected.bool_not(), f32::NEG_INFINITY).max_dim(dim);
        let absent = maximum_high.clone().equal_elem(f32::NEG_INFINITY);
        let maximum_high = maximum_high.mask_fill(absent.clone(), 0.0);
        let maximum_low = maximum_low.mask_fill(absent.clone(), 0.0);
        let (maximum_high,maximum_low)=if autodiff {
            (maximum_high.autodiff(),maximum_low.autodiff())
        }else{(maximum_high,maximum_low)};
        let shifted = (self.high - maximum_high.clone()) + (self.low - maximum_low.clone());
        let total = shifted.exp().sum_dim(dim).mask_fill(absent.clone(), 1.0);
        (Self::new(maximum_high, maximum_low) + Self::from_tensor(total.log()))
            .mask_fill(absent, f32::NEG_INFINITY)
    }
    pub fn normalized(self, dim: usize) -> Self {
        let dims = self.dims();
        let total = self.clone().logsumexp(dim);
        let absent = total.high.clone().equal_elem(f32::NEG_INFINITY);
        let total = total.mask_fill(absent.clone(), 0.0);
        (self.mask_fill(absent.clone().expand(dims), 0.0) - total)
            .mask_fill(absent.expand(dims), f32::NEG_INFINITY)
    }
}

impl LogValue<3> {
    pub fn packed(&self) -> Tensor<4> {
        self.packed.get_or_init(|| Tensor::cat(vec![
            self.high.clone().unsqueeze_dim::<4>(3), self.low.clone().unsqueeze_dim::<4>(3)], 3)).clone()
    }
    pub fn from_packed(packed: Tensor<4>) -> Self {
        let [batch, queries, states, parts] = packed.dims();
        assert_eq!(parts, 2);
        Self {
            high: packed.clone().slice([0..batch, 0..queries, 0..states, 0..1]).reshape([batch, queries, states]),
            low: packed.clone().slice([0..batch, 0..queries, 0..states, 1..2]).reshape([batch, queries, states]),
            packed: std::sync::OnceLock::from(packed),
        }
    }
}

impl<const D: usize> Add for LogValue<D> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let (high, error) = two_sum(self.high, rhs.high);
        let correction = error + (self.low + rhs.low);
        let (high, low) = two_sum(high, correction);
        Self::new(high, low)
    }
}
impl<const D: usize> Sub for LogValue<D> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self { self + Self::new(-rhs.high, -rhs.low) }
}
impl<const D: usize> Add<Tensor<D>> for LogValue<D> {
    type Output = Self;
    fn add(self, rhs: Tensor<D>) -> Self { self + Self::from_tensor(rhs) }
}
impl<const D: usize> Sub<Tensor<D>> for LogValue<D> {
    type Output = Self;
    fn sub(self, rhs: Tensor<D>) -> Self { self - Self::from_tensor(rhs) }
}

/// Scalar counterpart used by both fused circuit operations.
pub(crate) mod scalar {
    use burn::cubecl::prelude::*;
    #[derive(CubeType)]
    pub(crate) struct LogPair { pub high:f32, pub low:f32 }
    #[cube]
    pub(crate) fn two_sum(a:f32,b:f32)->LogPair {
        let high=a+b;
        let mut low=0.0f32;
        if high!=f32::NEG_INFINITY && high!=f32::INFINITY && !high.is_nan() {
            let virtual_b=high-a;
            low=(a-(high-virtual_b))+(b-virtual_b);
        }
        LogPair{high,low}
    }
    #[cube]
    pub(crate) fn add_pair(a:LogPair,b:LogPair)->LogPair {
        let sum=two_sum(a.high,b.high);
        two_sum(sum.high,sum.low+(a.low+b.low))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn large_common_scale_case(device: &Device) {
        let base = Tensor::<2>::from_data([[1.0e8f32; 4]], device).require_grad();
        let boost = 4.0f32.ln();
        let gate = Tensor::<2>::from_data([[boost, boost, 0.0, 0.0]], device).require_grad();
        let combined = LogValue::from_tensor(base) + LogValue::from_tensor(gate);
        let low = combined.low.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(low, vec![boost, boost, 0.0, 0.0], "TwoSum must retain the gate residual");
        let probabilities = combined.normalized(1).value().exp().to_data().try_to_vec_as::<f32>().unwrap();
        for (actual, expected) in probabilities.into_iter().zip([0.4, 0.4, 0.1, 0.1]) {
            assert!((actual - expected).abs() < 2.0e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn compensated_log_common_scale_preserves_gate_residual_cpu() {
        large_common_scale_case(&Device::ndarray().autodiff());
    }

    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn compensated_log_common_scale_preserves_gate_residual_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        large_common_scale_case(&dre_core::gpu_device().autodiff());
    }
}
