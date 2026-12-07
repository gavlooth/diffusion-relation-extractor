use burn::prelude::*;
use burn::tensor::activation::gelu;

pub(super) const WIDTHS: [usize; 4] = [537, 1024, 1024, 6];
pub(super) const PARAMETERS: usize = 1_606_662;

pub(super) struct RevisionHead {
    pub(super) weights: [Tensor<2>; 3],
    pub(super) biases: [Tensor<1>; 3],
}

impl RevisionHead {
    #[cfg(feature = "cuda")]
    pub(super) fn new(device: &Device) -> Self {
        let weights = std::array::from_fn(|layer| {
            let scale = 1.0 / (WIDTHS[layer] as f64).sqrt();
            Tensor::random(
                [WIDTHS[layer], WIDTHS[layer + 1]],
                burn::tensor::Distribution::Uniform(-scale, scale),
                device,
            )
            .require_grad()
        });
        let biases =
            std::array::from_fn(|layer| Tensor::zeros([WIDTHS[layer + 1]], device).require_grad());
        Self { weights, biases }
    }

    pub(super) fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let affine = |layer: usize, input: Tensor<2>| {
            input.matmul(self.weights[layer].clone()) + self.biases[layer].clone().unsqueeze_dim(0)
        };
        let first = gelu(affine(0, input));
        let second = gelu(affine(1, first));
        affine(2, second)
    }
}

// Evaluate the Gaussian CDF by integrating the normal density's Taylor series.
fn cdf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = term;
    let mut order = 0.0;
    loop {
        order += 1.0;
        term *= -x * x / (2.0 * order);
        let integrated = term / (2.0 * order + 1.0);
        sum += integrated;
        if integrated.abs() <= f64::EPSILON * sum.abs().max(1.0) {
            return 0.5 + sum / std::f64::consts::TAU.sqrt();
        }
    }
}

fn checked_values<const D: usize>(tensor: &Tensor<D>, expected: &[f64]) {
    let values = tensor.to_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(values.len(), expected.len());
    // Independent seeded signed terms accumulate rounding at the square root of the longest fan-in.
    let tolerance = 2.0 * f64::from(f32::EPSILON) * (WIDTHS[1] as f64).sqrt();
    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(a) - b).abs() <= tolerance * b.abs().max(1.0),
            "entry {i}: FP32 {a}, FP64 {b}"
        );
    }
}

#[test]
#[allow(deprecated)]
fn revision_head_forward_and_backward_match_fp64_cpu() {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let device = Device::ndarray().autodiff();
    let rows = 2;
    let mut rng = StdRng::seed_from_u64(162);
    let mut values = |n, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| rng.random_range(-1.0..1.0) * scale)
            .collect()
    };
    let weights: [Vec<f32>; 3] =
        std::array::from_fn(|i| values(WIDTHS[i] * WIDTHS[i + 1], 1.0 / (WIDTHS[i] as f32).sqrt()));
    let biases: [Vec<f32>; 3] = std::array::from_fn(|i| values(WIDTHS[i + 1], 0.1));
    assert_eq!(
        weights.iter().chain(&biases).map(Vec::len).sum::<usize>(),
        PARAMETERS
    );
    let head = RevisionHead {
        weights: std::array::from_fn(|i| {
            Tensor::from_data(
                TensorData::new(weights[i].clone(), [WIDTHS[i], WIDTHS[i + 1]]),
                &device,
            )
            .require_grad()
        }),
        biases: std::array::from_fn(|i| {
            Tensor::from_data(TensorData::new(biases[i].clone(), [WIDTHS[i + 1]]), &device)
                .require_grad()
        }),
    };
    let input_values = values(rows * WIDTHS[0], 0.5);
    let input = Tensor::<2>::from_data(
        TensorData::new(input_values.clone(), [rows, WIDTHS[0]]),
        &device,
    )
    .require_grad();
    let upstream = values(rows * WIDTHS[3], 0.5);
    let loss_weights = Tensor::from_data(
        TensorData::new(upstream.clone(), [rows, WIDTHS[3]]),
        &device,
    );

    let to_double = |values: &[f32]| values.iter().copied().map(f64::from).collect::<Vec<_>>();
    let mut activations = vec![to_double(&input_values)];
    let mut preactivations = Vec::new();
    for layer in 0..3 {
        let [fan_in, fan_out] = [WIDTHS[layer], WIDTHS[layer + 1]];
        let mut next = Vec::with_capacity(rows * fan_out);
        for row in activations[layer].chunks_exact(fan_in) {
            for output in 0..fan_out {
                let dot: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * f64::from(weights[layer][i * fan_out + output]))
                    .sum();
                next.push(dot + f64::from(biases[layer][output]));
            }
        }
        activations.push(if layer < 2 {
            next.iter().map(|&x| x * cdf(x)).collect()
        } else {
            next.clone()
        });
        preactivations.push(next);
    }

    let output = head.forward(input.clone());
    checked_values(&output, &activations[3]);
    let grads = (output * loss_weights).sum().backward();
    let mut adjoint = to_double(&upstream);
    for layer in (0..3).rev() {
        let [fan_in, fan_out] = [WIDTHS[layer], WIDTHS[layer + 1]];
        if layer < 2 {
            for (dx, &x) in adjoint.iter_mut().zip(&preactivations[layer]) {
                *dx *= cdf(x) + x * (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
            }
        }
        let mut weight_grad = vec![0.0; fan_in * fan_out];
        let mut bias_grad = vec![0.0; fan_out];
        let mut input_grad = vec![0.0; rows * fan_in];
        for (row, dy) in adjoint.chunks_exact(fan_out).enumerate() {
            for (j, &g) in dy.iter().enumerate() {
                bias_grad[j] += g;
                for i in 0..fan_in {
                    weight_grad[i * fan_out + j] += activations[layer][row * fan_in + i] * g;
                    input_grad[row * fan_in + i] += f64::from(weights[layer][i * fan_out + j]) * g;
                }
            }
        }
        checked_values(&head.weights[layer].grad(&grads).unwrap(), &weight_grad);
        checked_values(&head.biases[layer].grad(&grads).unwrap(), &bias_grad);
        adjoint = input_grad;
    }
    checked_values(&input.grad(&grads).unwrap(), &adjoint);
}
