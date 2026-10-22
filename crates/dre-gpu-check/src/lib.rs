#[cfg(test)]
mod tests {
    use burn::{
        module::Param,
        nn::{Initializer, LinearConfig, SwiGluConfig},
        prelude::*,
        tensor::{Distribution, TensorData},
    };
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn gpu_bf16_supported() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        use burn::tensor::DType;
        let device = gpu_device();
        let supported = device.supports_dtype(DType::BF16);
        println!("CUDA={} supports_dtype(BF16)={supported}", cfg!(feature = "cuda"));
        assert!(supported, "BF16 mixed precision requires native BF16 support");
        #[cfg(feature = "cuda")]
        {
            let client = burn::cubecl::Device::cuda(0).unwrap().client();
            println!("CUDA hardware: {:?}", client.properties().hardware);
            assert_eq!(client.properties().hardware.plane_size_min, 32);
            assert_eq!(client.properties().hardware.plane_size_max, 32);
            assert!(client.properties().hardware.max_shared_memory_size >= 24 * 1024);
        }
    }
    const SHAPES_M: [usize; 2] = [8, 40];
    const SHAPES_K: [usize; 4] = [16, 32, 64, 512];
    const SHAPES_N: [usize; 4] = [4, 40, 64, 512];
    const TOLERANCE: f64 = 2.0e-4;

    fn values(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i * 37 + seed * 19 + 11) % 101) as i32 - 50;
                x as f32 * (1.0 / 64.0)
            })
            .collect()
    }

    fn check_close(label: &str, actual: &[f32], expected: &[f64], m: usize, k: usize, n: usize) {
        assert_eq!(actual.len(), expected.len(), "{label}: output size");
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let error = (actual as f64 - expected).abs();
            let allowed = TOLERANCE * (1.0 + expected.abs());
            assert!(
                error <= allowed,
                "{label} failed for [M,K,N]=[{m},{k},{n}] at output {i}: GPU={actual}, host_f64={expected}, error={error}"
            );
        }
    }

    fn matmul_reference(lhs: &[f32], rhs: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0.0f64;
                for inner in 0..k {
                    sum += lhs[row * k + inner] as f64 * rhs[inner * n + col] as f64;
                }
                out[row * n + col] = sum;
            }
        }
        out
    }

    fn tensor_values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_into_vec::<f32>().unwrap()
    }



    fn check_gather_reduce(device: &Device) {
        const POSITIONS: usize = 40;
        const ROUTES: usize = 4;
        const ROWS: usize = 16;
        const WIDTH: usize = 64;
        let table = values(ROUTES * ROWS * WIDTH, 3);
        let indices: Vec<i64> = (0..POSITIONS * ROUTES)
            .map(|i| ((i * 7 + 3) % ROWS) as i64)
            .collect();
        let index_tensor =
            Tensor::<2, Int>::from_data(TensorData::new(indices.clone(), [POSITIONS, ROUTES]), device);
        let expanded = index_tensor
            .swap_dims(0, 1)
            .unsqueeze_dim::<3>(2)
            .expand([ROUTES, POSITIONS, WIDTH]);
        let gathered = Tensor::<2>::from_data(
            TensorData::new(table.clone(), [ROUTES * ROWS, WIDTH]),
            device,
        )
        .reshape([ROUTES, ROWS, WIDTH])
        .gather(1, expanded)
        .swap_dims(0, 1);
        let output = tensor_values(gathered.sum_dim(1));

        let mut expected = vec![0.0f64; POSITIONS * WIDTH];
        for position in 0..POSITIONS {
            for route in 0..ROUTES {
                let row = indices[position * ROUTES + route] as usize;
                for channel in 0..WIDTH {
                    expected[position * WIDTH + channel] +=
                        table[(route * ROWS + row) * WIDTH + channel] as f64;
                }
            }
        }
        check_close("gather then reduction", &output, &expected, POSITIONS, ROUTES, WIDTH);
    }

    #[derive(Clone, Copy)]
    enum NormMode {
        L2,
        Rms,
        MeanVariance,
    }

    fn normalization_input(batch: usize, tokens: usize, heads: usize, width: usize) -> Vec<f32> {
        let mut values = vec![0.0; batch * tokens * heads * width];
        for b in 0..batch.min(2) {
            for t in 0..tokens {
                for h in 0..heads {
                    for d in 0..width {
                        let i = ((t * heads + h) * width) + d;
                        let value = ((i * 29 + 7) % 97) as i32 - 48;
                        values[((b * tokens + t) * heads + h) * width + d] =
                            value as f32 * (1.0 / 64.0);
                    }
                }
            }
        }
        values
    }

    fn normalization_reference(
        input: &[f32],
        shape: [usize; 4],
        mode: NormMode,
        apply_silu: bool,
    ) -> Vec<f64> {
        let [batch, tokens, heads, width] = shape;
        let mut output = vec![0.0; input.len()];
        for b in 0..batch {
            for t in 0..tokens {
                for h in 0..heads {
                    let start = ((b * tokens + t) * heads + h) * width;
                    let row: Vec<f64> = input[start..start + width]
                        .iter()
                        .map(|&value| {
                            let value = value as f64;
                            if apply_silu {
                                value / (1.0 + (-value).exp())
                            } else {
                                value
                            }
                        })
                        .collect();
                    let mean = row.iter().sum::<f64>() / width as f64;
                    let denominator = match mode {
                        NormMode::L2 => {
                            (row.iter().map(|value| value * value).sum::<f64>() + 1.0e-6).sqrt()
                        }
                        NormMode::Rms => {
                            (row.iter().map(|value| value * value).sum::<f64>() / width as f64
                                + 1.0e-6)
                                .sqrt()
                        }
                        NormMode::MeanVariance => {
                            (row.iter()
                                .map(|value| (value - mean) * (value - mean))
                                .sum::<f64>()
                                / width as f64
                                + 1.0e-6)
                                .sqrt()
                        }
                    };
                    for d in 0..width {
                        let value = match mode {
                            NormMode::MeanVariance => row[d] - mean,
                            _ => row[d],
                        };
                        output[start + d] = value / denominator;
                    }
                }
            }
        }
        output
    }

    fn check_norm_close(label: &str, actual: &[f32], expected: &[f64], shape: [usize; 4]) {
        assert_eq!(actual.len(), expected.len(), "{label}: output size");
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let error = (actual as f64 - expected).abs();
            let allowed = 3.0e-4 * (1.0 + expected.abs());
            assert!(
                error <= allowed,
                "{label} failed for shape {shape:?} at output {i}: GPU={actual}, host_f64={expected}, error={error}"
            );
        }
    }

    fn normalize_heads(x: Tensor<4>) -> Tensor<4> {
        x.clone() / (x.square().sum_dim(3) + 1.0e-6).sqrt()
    }


    fn causal_depthwise(
        x: Tensor<3>,
        weights: Tensor<2>,
        layout: &BatchLayout,
        kernel: usize,
    ) -> Tensor<3> {
        let [batch, tokens, channels] = x.dims();
        let mut result = Tensor::zeros([batch, tokens, channels], &x.device());
        let starts = layout.doc_start.clone().unsqueeze_dim(2);
        let positions = Tensor::<1, Int>::arange(0..tokens as i64, &x.device())
            .reshape([1, tokens, 1])
            .expand([batch, tokens, 1]);
        let valid = layout.valid.clone();
        for lag in 0..kernel {
            let shifted = if lag == 0 {
                x.clone()
            } else {
                let zeros = Tensor::zeros([batch, lag, channels], &x.device());
                let body = x.clone().slice([0..batch, 0..tokens - lag, 0..channels]);
                Tensor::cat(vec![zeros, body], 1)
            };
            let active = (positions.clone() - starts.clone())
                .greater_equal_scalar(lag as i64)
                .float()
                * valid.clone();
            let weight = weights
                .clone()
                .slice([lag..lag + 1, 0..channels])
                .reshape([1, 1, channels]);
            result = result + shifted * active * weight;
        }
        result
    }

    fn gdn2_packed_inputs() -> (Vec<f32>, Vec<f32>) {
        let mut packed = vec![0.0; 2 * 32 * 512];
        for b in 0..2 {
            let valid = if b == 0 { 22 } else { 17 };
            for t in 0..valid {
                for c in 0..512 {
                    packed[(b * 32 + t) * 512 + c] =
                        ((b * 7919 + t * 97 + c * 13 + 5) % 127) as f32 / 127.0 - 0.5;
                }
            }
        }
        let mut separate = vec![0.0; 3 * 32 * 512];
        for t in 0..13 {
            separate[t * 512..(t + 1) * 512].copy_from_slice(&packed[t * 512..(t + 1) * 512]);
        }
        for t in 0..9 {
            separate[(32 + t) * 512..(33 + t) * 512]
                .copy_from_slice(&packed[(13 + t) * 512..(14 + t) * 512]);
        }
        for t in 0..17 {
            separate[(64 + t) * 512..(65 + t) * 512]
                .copy_from_slice(&packed[(32 + t) * 512..(33 + t) * 512]);
        }
        (packed, separate)
    }

    fn deterministic_linear(
        d_input: usize,
        d_output: usize,
        seed: usize,
        device: &Device,
    ) -> burn::nn::Linear {
        let values: Vec<f32> = (0..d_input * d_output)
            .map(|i| {
                if seed == 0 {
                    ((i * 7 + 3) % 29) as f32 / 512.0 - 0.02
                } else {
                    let salt = seed + 12;
                    (((i * 37 + salt * 13 + 5) % 101) as f32 - 50.0) / 101.0 * 0.04
                }
            })
            .collect();
        let mut linear = LinearConfig::new(d_input, d_output)
            .with_bias(false)
            .init(device);
        linear.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(values, [d_input, d_output]),
            device,
        ));
        linear
    }

    fn check_gdn2_q_context(device: Device) {
        let packed_layout = BatchLayout::new(
            DocumentLayout::packed(vec![vec![13, 9], vec![17]], 32),
            &device,
        );
        let separate_layout = BatchLayout::new(
            DocumentLayout::packed(vec![vec![13], vec![9], vec![17]], 32),
            &device,
        );
        let (packed_data, separate_data) = gdn2_packed_inputs();
        let packed = Tensor::<3>::from_data(TensorData::new(packed_data, [2, 32, 512]), &device);
        let separate =
            Tensor::<3>::from_data(TensorData::new(separate_data, [3, 32, 512]), &device);
        let projection_q = deterministic_linear(512, 128, 0, &device);
        let projection_k = deterministic_linear(512, 128, 1, &device);
        let conv_q =
            Tensor::<2>::from_data(TensorData::new(vec![0.025f32; 4 * 128], [4, 128]), &device);
        let conv_k_data: Vec<f32> = (0..4 * 128)
            .map(|i| (((i * 19 + 12 * 11 + 1) % 43) as f32 - 21.0) / 43.0 * 0.1)
            .collect();
        let conv_k = Tensor::<2>::from_data(TensorData::new(conv_k_data, [4, 128]), &device);

        let build_qk = |input: Tensor<3>, layout: &BatchLayout| {
            let [batch, tokens, _] = input.dims();
            let q = burn::tensor::activation::silu(causal_depthwise(
                projection_q.forward(input.clone()),
                conv_q.clone(),
                layout,
                4,
            ))
            .reshape([batch, tokens, 4, 32]);
            let k = burn::tensor::activation::silu(causal_depthwise(
                projection_k.forward(input),
                conv_k.clone(),
                layout,
                4,
            ))
            .reshape([batch, tokens, 4, 32]);
            (q.clone(), k.clone(), normalize_heads(q), normalize_heads(k))
        };

        let (packed_q_raw, packed_k_raw, packed_q, packed_k) = build_qk(packed, &packed_layout);
        let (separate_q_raw, separate_k_raw, separate_q, separate_k) =
            build_qk(separate, &separate_layout);
        let compare = |label: &str, packed: Tensor<4>, separate: Tensor<4>| {
            let packed = tensor_values(packed);
            let separate = tensor_values(separate);
            for (packed_row, packed_start, separate_row, separate_start, tokens) in [
                (0usize, 0usize, 0usize, 0usize, 13usize),
                (0, 13, 1, 0, 9),
                (1, 0, 2, 0, 17),
            ] {
                for token in 0..tokens {
                    for channel in 0..128 {
                        let packed_index =
                            (packed_row * 32 + packed_start + token) * 128 + channel;
                        let separate_index =
                            (separate_row * 32 + separate_start + token) * 128 + channel;
                        let (packed_value, separate_value) =
                            (packed[packed_index], separate[separate_index]);
                        assert!(
                            (packed_value - separate_value).abs() < 2.0e-5,
                            "GDN-2 {label} differs at doc token {token}, channel {channel}: {packed_value} vs {separate_value}"
                        );
                    }
                }
            }
        };
        compare("raw q", packed_q_raw, separate_q_raw);
        compare("raw k", packed_k_raw, separate_k_raw);
        compare("normalized q", packed_q, separate_q);
        compare("normalized k", packed_k, separate_k);
    }

    #[test]
    fn flex_gdn2_q_context_correctness() {
        check_gdn2_q_context(Device::flex().autodiff());
    }


    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn gpu_matmul_correctness() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = gpu_device();
        for m in SHAPES_M {
            for k in SHAPES_K {
                for n in SHAPES_N {
                    let lhs = values(m * k, 1);
                    let rhs = values(k * n, 2);
                    let expected = matmul_reference(&lhs, &rhs, m, k, n);
                    let lhs_tensor = Tensor::<2>::from_data(
                        TensorData::new(lhs.clone(), [m, k]),
                        &device,
                    );
                    let rhs_tensor = Tensor::<2>::from_data(
                        TensorData::new(rhs.clone(), [k, n]),
                        &device,
                    );

                    // Plain matmul result read back without another consumer.
                    let plain = tensor_values(lhs_tensor.clone().matmul(rhs_tensor.clone()));
                    check_close("plain matmul", &plain, &expected, m, k, n);

                    // Elementwise operations fuse into the matmul runner under Burn's fusion backend.
                    let fused = tensor_values(
                        lhs_tensor.clone().matmul(rhs_tensor.clone()).mul_scalar(1.25).add_scalar(0.125),
                    );
                    let fused_expected: Vec<f64> = expected
                        .iter()
                        .map(|&value| value * 1.25 + 0.125)
                        .collect();
                    check_close("matmul plus fused elementwise", &fused, &fused_expected, m, k, n);

                    // A Linear output is consumed independently twice, as happens with clone/narrow
                    // consumers in model code. Both consumers must see the same accurate projection.
                    let linear = LinearConfig::new(k, n)
                        .with_initializer(Initializer::Constant { value: 0.125 })
                        .init(&device);
                    let weights = tensor_values(linear.weight.val());
                    let bias = linear.bias.as_ref().map(|b| tensor_values(b.val()));
                    let linear_expected: Vec<f64> = matmul_reference(&lhs, &weights, m, k, n)
                        .iter()
                        .enumerate()
                        .map(|(i, &value)| value + bias.as_ref().map_or(0.0, |b| b[i % n] as f64))
                        .collect();
                    let output = linear.forward(lhs_tensor.clone());
                    let consumer_a = tensor_values(output.clone());
                    let consumer_b = tensor_values(output.narrow(1, 0, n));
                    check_close("Linear consumer A", &consumer_a, &linear_expected, m, k, n);
                    check_close("Linear consumer B", &consumer_b, &linear_expected, m, k, n);
                }
            }
        }
        check_gather_reduce(&device);
    }

    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn gpu_norm_host_reference_correctness() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = gpu_device();
        for (tokens, heads, width) in [(32, 4, 32), (32, 4, 64), (7, 3, 16)] {
            for batch in [2, 3] {
                let shape = [batch, tokens, heads, width];
                let input = normalization_input(batch, tokens, heads, width);
                let x3 = Tensor::<3>::from_data(
                    TensorData::new(input.clone(), [batch, tokens, heads * width]),
                    &device,
                );
                let x = x3.clone().reshape(shape);

                let reduced = tensor_values(x.clone().square().sum_dim(3));
                let mut reduced_expected = vec![0.0f64; batch * tokens * heads];
                for row in 0..batch * tokens * heads {
                    let start = row * width;
                    reduced_expected[row] = input[start..start + width]
                        .iter()
                        .map(|&value| (value as f64) * (value as f64))
                        .sum();
                }
                check_norm_close(
                    "standalone sum of squares",
                    &reduced,
                    &reduced_expected,
                    [batch, tokens, heads, 1],
                );

                let l2 = tensor_values(normalize_heads(x.clone()));
                check_norm_close(
                    "L2 reduce-broadcast",
                    &l2,
                    &normalization_reference(&input, shape, NormMode::L2, false),
                    shape,
                );

                let activated_values = normalization_reference(&input, shape, NormMode::L2, true);
                let activated = burn::tensor::activation::silu(x3).reshape(shape);
                let l2_activated = tensor_values(normalize_heads(activated.clone()));
                check_norm_close(
                    "SiLU plus L2 reduce-broadcast",
                    &l2_activated,
                    &activated_values,
                    shape,
                );

                let rms_denom = (activated.clone().square().mean_dim(3) + 1.0e-6).sqrt();
                let rms = tensor_values(activated.clone() / rms_denom);
                check_norm_close(
                    "RMS reduce-broadcast",
                    &rms,
                    &normalization_reference(&input, shape, NormMode::Rms, true),
                    shape,
                );

                let mean = activated.clone().mean_dim(3);
                let centered = activated.clone() - mean;
                let variance = centered.clone().square().mean_dim(3);
                let standardized = tensor_values(centered / (variance + 1.0e-6).sqrt());
                check_norm_close(
                    "mean-variance reduce-broadcast",
                    &standardized,
                    &normalization_reference(&input, shape, NormMode::MeanVariance, true),
                    shape,
                );
            }
        }
    }

    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn gpu_reduce_broadcast_correctness() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        check_gdn2_q_context(gpu_device().autodiff());
    }
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn gpu_long_dispatches_then_swiglu_autodiff() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = gpu_device().autodiff();
        let mut pressure = Tensor::<1>::zeros([1], &device);

        for _ in 0..20 {
            let lhs = Tensor::<2>::random(
                [512, 512],
                Distribution::Normal(0.0, 0.05),
                &device,
            );
            let rhs = Tensor::<2>::random(
                [512, 512],
                Distribution::Normal(0.0, 0.05),
                &device,
            );
            pressure = pressure + lhs.matmul(rhs).square().sum();
            device.flush().unwrap();
        }
        assert!(pressure.into_scalar::<f32>().is_finite());

        let gate_value = SwiGluConfig::new(512, 1024)
            .with_bias(false)
            .init(&device);
        let output = LinearConfig::new(1024, 512).with_bias(false).init(&device);
        let input =
            Tensor::<3>::random([4, 64, 512], Distribution::Normal(0.0, 1.0), &device)
                .require_grad();
        let product = burn::tensor::activation::silu(
            gate_value.linear_inner.forward(input.clone()),
        ) * gate_value.linear_outer.forward(input.clone());
        let output = output.forward(product);
        let loss = output.square().sum();
        let loss_value = loss.clone().into_scalar::<f32>();
        assert!(loss_value.is_finite());

        let gradients = loss.backward();
        let input_gradient = tensor_values(input.grad(&gradients).unwrap());
        assert!(input_gradient.iter().all(|value| value.is_finite()));
        device.sync().unwrap();
    }
}
