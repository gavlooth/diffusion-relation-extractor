//! Learned global-relay initialization (correction §2.2).

use burn::module::Param;
use burn::nn::Initializer;
use burn::prelude::*;

use crate::STREAMS;

// E ~ N(0, 1) and P ~ U(−1/√d_emb, 1/√d_emb) give Var((EP)_c) = 1/3.
// Match that variance before applying the same affine stream perturbations.
const PROJECTED_SOURCE_VARIANCE: f64 = 1.0 / 3.0;

#[derive(Config, Debug)]
pub struct RelayStreamInitConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Simplification E04 (design choice): this fixed-size bank compresses arbitrary document-wide context;
    /// relay updates communicate through 16 slots rather than full global source self-attention.
    #[config(default = 16)]
    pub relay_slots: usize,
    #[config(default = 640)]
    pub d_model: usize,
    #[config(default = 0.02)]
    pub perturbation_std: f64,
}

impl RelayStreamInitConfig {
    pub fn init(&self, device: &Device) -> RelayStreamInit {
        RelayStreamInit {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            relay_vectors: Initializer::Normal { mean: 0.0, std: PROJECTED_SOURCE_VARIANCE.sqrt() }
                .init([self.relay_slots, self.d_model], device),
            scales: Initializer::Normal { mean: 1.0, std: self.perturbation_std }
                .init([STREAMS, self.d_model], device),
            offsets: Initializer::Normal { mean: 0.0, std: self.perturbation_std }
                .init([STREAMS, self.d_model], device),
        }
    }
}

/// Trainable relay vectors and trainable four-stream initialization parameters.
#[derive(Module, Debug)]
pub struct RelayStreamInit {
    mixed: bool,
    /// `[16, d]`, independent of source token or position embeddings.
    pub relay_vectors: Param<Tensor<2>>,
    /// `[4, d]` trainable stream scaling.
    pub scales: Param<Tensor<2>>,
    /// `[4, d]` trainable stream offsets.
    pub offsets: Param<Tensor<2>>,
}

impl RelayStreamInit {
    /// Broadcast learned slots to the flattened document axis: `[documents, 16, 4, d]`.
    pub fn forward(&self, documents: usize) -> Tensor<4> {
        let [slots, width] = self.relay_vectors.dims();
        let streams = self.relay_vectors.val().unsqueeze_dim::<3>(1)
            * self.scales.val().unsqueeze_dim::<3>(0)
            + self.offsets.val().unsqueeze_dim::<3>(0);
        let streams = streams.unsqueeze_dim::<4>(0).expand([documents, slots, STREAMS, width]);
        if self.mixed { streams.cast(burn::tensor::DType::BF16) } else { streams }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OhcStageConfig, READ_WEIGHT_FLOOR};

    fn host<const D: usize>(value: Tensor<D>) -> Vec<f32> {
        value.into_data().try_into_vec().unwrap()
    }

    #[test]
    fn h159_ohc_relay_scale_matches_projected_source_variance_cpu() {
        let device = Device::ndarray();
        device.seed(159);
        let config = RelayStreamInitConfig::new().with_d_model(32).with_perturbation_std(0.0);
        let relays = config.init(&device);
        let sample = host(relays.relay_vectors.val());
        let mean_square = sample.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / sample.len() as f64;
        // The mean of squared Gaussian draws has this standard error.
        let standard_error = PROJECTED_SOURCE_VARIANCE * (2.0 / sample.len() as f64).sqrt();
        assert!((mean_square - PROJECTED_SOURCE_VARIANCE).abs() < 6.0 * standard_error);
    }

    #[test]
    fn h159_ohc_relay_scale_read_write_and_gradient_cpu() {
        let device = Device::ndarray().autodiff();
        let mut relays = RelayStreamInitConfig::new().with_d_model(2).with_relay_slots(2)
            .with_perturbation_std(0.0).init(&device);
        relays.relay_vectors = Param::from_tensor(Tensor::from_data(
            [[0.5_f32, -0.75], [-0.25, 1.0]],
            &device,
        ));
        let config = OhcStageConfig::new().with_d_model(2);
        let mut ohc = config.init(&device);
        ohc.gate_projection.weight = Param::from_tensor(Tensor::zeros([STREAMS * 2, 16], &device));
        let streams = relays.forward(1);
        let read = ohc.read(streams.clone());
        let actual = host(read.work.clone());
        for (slot, values) in host(relays.relay_vectors.val()).chunks_exact(2).enumerate() {
            let rms = ((f64::from(values[0]).powi(2) + f64::from(values[1]).powi(2)) / 2.0
                + config.norm_epsilon).sqrt();
            for channel in 0..2 {
                let expected = (1.0 + STREAMS as f64 * READ_WEIGHT_FLOOR) * f64::from(values[channel]) / rms;
                assert!((f64::from(actual[2 * slot + channel]) - expected).abs() < 1e-6);
            }
        }

        let work = read.work.clone().sin();
        let baseline = ohc.write(read.clone(), work.zeros_like());
        let written = ohc.write(read, work.clone());
        let residual = host(written.clone() - baseline);
        let values = host(work);
        for (index, actual) in residual.into_iter().enumerate() {
            let expected = config.write_scale_init * f64::from(values[2 * (index / (STREAMS * 2)) + index % 2]);
            assert!((f64::from(actual) - expected).abs() < 1e-6);
        }
        let gradients = written.square().sum().backward();
        let gradient = host(relays.relay_vectors.grad(&gradients).expect("relay vector gradient"));
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(gradient.iter().any(|&value| value != 0.0));
    }
}
