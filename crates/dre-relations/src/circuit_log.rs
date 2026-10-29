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

#[cfg(any(test, feature = "cpu-oracle"))]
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
    #[cfg(test)]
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

/// Tensor-operation form; kept for the CPU oracle, whose backend has no custom kernels.
#[cfg(any(test, feature = "cpu-oracle"))]
fn add_by_tensor_ops<const D: usize>(left: LogValue<D>, right: LogValue<D>) -> LogValue<D> {
    let (high, error) = two_sum(left.high, right.high);
    let correction = error + (left.low + right.low);
    let (high, low) = two_sum(high, correction);
    LogValue::new(high, low)
}

/// `left + right`, or `left - right` when `subtract`, as one compensated kernel.
fn combine<const D: usize>(left: LogValue<D>, right: LogValue<D>, subtract: bool) -> LogValue<D> {
    #[cfg(any(test, feature = "cpu-oracle"))]
    if left.high.clone().inner().device() == burn::tensor::Device::ndarray() {
        let right = if subtract { LogValue::new(-right.high, -right.low) } else { right };
        return add_by_tensor_ops(left, right);
    }
    let parts = [&left.high, &left.low, &right.high, &right.low];
    let mut shape = [1usize; D];
    for part in parts {
        assert_eq!(part.dtype(), burn::tensor::DType::F32, "log values are FP32");
        for (extent, &dim) in shape.iter_mut().zip(part.dims().iter()) {
            if dim != 1 {
                assert!(*extent == 1 || *extent == dim, "log value shapes do not broadcast");
                *extent = dim;
            }
        }
    }
    if shape.contains(&0) {
        return LogValue::new(Tensor::zeros(shape, &left.device()), Tensor::zeros(shape, &left.device()));
    }
    // Inputs keep their size-one dimensions; the kernel broadcasts them.
    let (high, low) = <burn::backend::Dispatch as crate::circuit_log_fused::LogValueAddOps>::log_value_add(
        left.high.into_dispatch(), left.low.into_dispatch(),
        right.high.into_dispatch(), right.low.into_dispatch(), subtract);
    LogValue::new(Tensor::from_dispatch(high), Tensor::from_dispatch(low))
}

impl<const D: usize> Add for LogValue<D> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self { combine(self, rhs, false) }
}
impl<const D: usize> Sub for LogValue<D> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self { combine(self, rhs, true) }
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

    /// Bit patterns; any NaN maps to one pattern. On mismatch, `same_bits` names the first differing element.
    fn bits(tensor: Tensor<3>) -> Vec<u32> {
        tensor.to_data().try_to_vec_as::<f32>().unwrap().into_iter()
            .map(|value| if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() }).collect()
    }

    fn same_bits(actual: Tensor<3>, expected: Tensor<3>, what: &str) {
        let (actual, expected) = (bits(actual), bits(expected));
        if let Some(index) = (0..actual.len()).find(|&i| actual[i] != expected[i]) {
            panic!("{what}: element {index} is {} but expected {}", f32::from_bits(actual[index]), f32::from_bits(expected[index]));
        }
    }

    fn edge_values(len: usize, seed: u32) -> Vec<f32> {
        let special = [1.0e8f32, -1.0e8, 4.0f32.ln(), 0.0, -0.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN,
            1.0e-40, -3.5, 7.25e3, 1.0e-7];
        (0..len).map(|index| {
            let mix = (index as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503));
            if mix % 3 == 0 { special[(mix as usize / 3) % special.len()] }
            else { ((mix % 20_011) as f32 - 10_005.0) * 1.0e-2 * if mix % 7 == 0 { 1.0e6 } else { 1.0 } }
        }).collect()
    }

    /// The fused kernel must give bit-identical values to the tensor form and the exact gradient:
    /// every input receives the large coordinate's adjoint (negated for a subtracted right operand).
    #[test]
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn fused_log_value_add_matches_tensor_form_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        let full = [2usize, 3, 5];
        let narrow = [2usize, 1, 5];
        let tensor = |dims: [usize; 3], seed| Tensor::<3>::from_data(
            burn::tensor::TensorData::new(edge_values(dims.iter().product(), seed), dims), &device).require_grad();
        for subtract in [false, true] {
            let (ah, al, bh, bl) = (tensor(full, 1), tensor(full, 2), tensor(narrow, 3), tensor(narrow, 4));
            let fused = combine(LogValue::new(ah.clone(), al.clone()), LogValue::new(bh.clone(), bl.clone()), subtract);
            let negated = if subtract { LogValue::new(-bh.clone(), -bl.clone()) } else { LogValue::new(bh.clone(), bl.clone()) };
            let reference = add_by_tensor_ops(LogValue::new(ah.clone().detach(), al.clone().detach()),
                LogValue::new(negated.high.detach(), negated.low.detach()));
            same_bits(fused.high.clone(), reference.high, &format!("large coordinate (subtract={subtract})"));
            same_bits(fused.low.clone(), reference.low, &format!("residual (subtract={subtract})"));

            // Finite adjoints only: weights multiply both coordinates of the result.
            let weight_high = Tensor::<3>::from_data(burn::tensor::TensorData::new(
                (0..30).map(|i| 0.5 + i as f32 * 0.25).collect::<Vec<_>>(), full), &device);
            let weight_low = Tensor::<3>::from_data(burn::tensor::TensorData::new(
                (0..30).map(|i| 3.0 - i as f32 * 0.125).collect::<Vec<_>>(), full), &device);
            let finite = fused.high.clone().is_finite().bool_and(fused.low.clone().is_finite());
            let loss = (fused.high.mask_fill(finite.clone().bool_not(), 0.0) * weight_high.clone()).sum()
                + (fused.low.mask_fill(finite.bool_not(), 0.0) * weight_low).sum();
            let grads = loss.backward();
            let expected_masked = weight_high.clone().inner().mask_fill(
                fused_finite_mask(&ah, &al, &bh, &bl, subtract).bool_not(), 0.0);
            for (name, input) in [("left high", &ah), ("left low", &al)] {
                same_bits(input.grad(&grads).unwrap(), expected_masked.clone(), &format!("{name} gradient"));
            }
            let reduced = expected_masked.sum_dim(1);
            let reduced = if subtract { -reduced } else { reduced };
            for (name, input) in [("right high", &bh), ("right low", &bl)] {
                same_bits(input.grad(&grads).unwrap(), reduced.clone(), &format!("{name} gradient"));
            }
        }
    }

    fn fused_finite_mask(ah: &Tensor<3>, al: &Tensor<3>, bh: &Tensor<3>, bl: &Tensor<3>, subtract: bool) -> Tensor<3, Bool> {
        let value = combine(LogValue::new(ah.clone().inner(), al.clone().inner()),
            LogValue::new(bh.clone().inner(), bl.clone().inner()), subtract);
        value.high.is_finite().bool_and(value.low.is_finite())
    }
}
