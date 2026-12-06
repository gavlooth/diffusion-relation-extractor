use super::*;
use dre_core::DocumentLayout;

#[test]
fn lngram_config_address_space_is_checked_before_allocation() {
    let native = LngramConfig::new();
    assert_eq!(native.table_rows(2), 16_384);
    assert_eq!(native.table_rows(3), 262_144);
    let binary = LngramConfig::new().with_routes(1).with_bits_per_route(1);
    assert_eq!(binary.table_rows(30), 1usize << 30);
    assert!(std::panic::catch_unwind(|| binary.table_rows(31)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(16)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(usize::MAX)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(0)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_routes(usize::MAX).table_rows(1)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_routes(0).table_rows(1)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_bits_per_route(usize::MAX).alphabet()).is_err());
}

// Scalar arithmetic over small explicit operands verifies the probability
// gradient by finite differences.
fn reference(symbols: &[i32], p: &[f64], table: &[f32], starts: &[i32], ends: &[i32], order: usize, expectation: bool) -> Vec<f64> {
    let (batch,time,routes,width,dim)=(3,8,2,2,3);
    let alphabet=1usize<<width; let rows=alphabet.pow(order as u32);
    let left = (order - 1) / 2;
    let right = order - 1 - left;
    let mut output=vec![0.0;batch*time*routes*dim];
    for b in 0..batch { for t in 0..time { for r in 0..routes {
        if t as i32 - starts[b*time+t] < left as i32 || ends[b*time+t] - (t as i32) < right as i32 { continue; }
        let first = t - left;
        let address: usize=(0..order).map(|slot|symbols[((b*time+first+slot)*routes)+r] as usize*alphabet.pow(slot as u32)).sum();
        for c in 0..dim {
            let row=|address: usize| table[(r*rows+address)*dim+c] as f64;
            let mut total=0.0;
            for slot in 0..order {
                let source=first+slot; let symbol=symbols[(b*time+source)*routes+r] as usize;
                let prob=|bit: usize| p[((b*time+source)*routes+r)*width+bit];
                let stride=alphabet.pow(slot as u32);
                if expectation {
                    total+=(0..alphabet).map(|code| {
                        let probability: f64=(0..width).map(|bit|if (code>>bit)&1==1 {prob(bit)}else{1.0-prob(bit)}).product();
                        probability*row(address-symbol*stride+code*stride)
                    }).sum::<f64>();
                } else {
                    total+=(0..width).map(|bit| {
                        let forced_one=address-symbol*stride+(symbol | (1<<bit))*stride;
                        let forced_zero=address-symbol*stride+(symbol & !(1<<bit))*stride;
                        prob(bit)*(row(forced_one)-row(forced_zero))
                    }).sum::<f64>();
                }
            }
            output[((b*time+t)*routes+r)*dim+c]=total;
        }
    }}}
    output
}
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn lngram_batched_addresses_preserve_lookup_and_counterfactual_adjoints_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    check_address_and_surrogate_adjoints(dre_core::gpu_device().autodiff());
}

#[test]
fn wave5c_lngram_centered_addresses_and_vjp_match_scalar_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable burn/cpu to run the routing kernel parity test");
    check_address_and_surrogate_adjoints(Device::new(cpu).autodiff());
}

fn check_address_and_surrogate_adjoints(device: Device) {
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![1,2,4],vec![5],vec![]],8),&device);
    let (starts,ends)=layout.host.limits_host();
    let symbols: Vec<i32>=(0..3*8*2).map(|i|((i*7+3)%4) as i32).collect();
    let symbols_tensor=Tensor::<3,Int>::from_data(TensorData::new(symbols.clone(),[3,8,2]),&device);
    let orders=[3,1,2,9];
    let local=routing::addresses(&symbols_tensor,&orders,4,&layout);
    let actual=local.to_data().try_to_vec_as::<i32>().unwrap();
    for (index,&order) in orders.iter().enumerate() { for b in 0..3 { for t in 0usize..8 { for r in 0..2 {
        let left = (order - 1) / 2;
        let expected: i32=(0..order).filter_map(|slot| (t + slot).checked_sub(left).filter(|&source| source < 8)
            .map(|source| symbols[(b*8+source)*2+r]*(4i32.pow(slot as u32)))).sum();
        assert_eq!(actual[((index*3+b)*8+t)*2+r],expected);
    }}}}
    // Exact reuse across cloned layouts and autodiff conversions, with no tape
    // retained: a second builder must never execute.
    let key=dre_core::LayoutTableKey::LngramOrders(orders.to_vec());
    let cached=layout.tables(key.clone(),|_,_|panic!("duplicate routing metadata upload"));
    let read_only=layout.without_autodiff();
    let cached_again=read_only.tables(key,|_,_|panic!("autodiff view rebuilt metadata"));
    assert!(std::sync::Arc::ptr_eq(&cached,&cached_again));
    assert!(cached.indices.iter().all(|v|!v.device().is_autodiff()));
    let probabilities: Vec<f64>=(0..3*8*2*2).map(|i|(0.2+0.6*((i*13%31) as f64/31.0)) as f32 as f64).collect();
    let upstream: Vec<f32>=(0..3*8*2*3).map(|i|((i*11+7) as f32*0.09).cos()).collect();
    let lookup: Vec<f32> = upstream
        .iter()
        .enumerate()
        .map(|(i, &value)| match i % 5 {
            0 => -0.0,
            1 => 0.0,
            _ => value,
        })
        .collect();
    for expectation in [false,true] { for (index,&order) in orders[..3].iter().enumerate() {
        let rows=2*4usize.pow(order as u32);
        let table: Vec<f32>=(0..rows*3).map(|i|((i*17+1) as f32*0.07).sin()).collect();
        let table_tensor=Tensor::from_data(TensorData::new(table.clone(),[rows,3]),&device).require_grad();
        let memory = Tensor::from_data(TensorData::new(lookup.clone(), [3, 8, 2, 3]), &device)
            .require_grad();
        let p=Tensor::from_data(TensorData::new(probabilities.iter().map(|&v|v as f32).collect::<Vec<_>>(),[3,8,2,2]),&device).require_grad();
        let address=local.clone().slice_dim(0,index..index+1).reshape([3,8,2]);
        let scale = if expectation { -1.25 } else { 0.625 };
        let output = routing::memory_with_surrogate(
            memory.clone(),
            table_tensor.clone().set_require_grad(false),
            address,
            &symbols_tensor,
            &p,
            &layout,
            order,
            expectation,
            scale,
        );
        let values=output.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(values.iter().zip(&lookup).all(|(&actual, &base)| {
            actual.to_bits() == base.to_bits()
        }));
        let grads=(output*Tensor::from_data(TensorData::new(upstream.clone(),[3,8,2,3]),&device)).sum().backward();
        assert!(table_tensor.grad(&grads).is_none(),"private counterfactual tables must not receive adjoints");
        let memory_gradient = memory.grad(&grads).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        assert!(memory_gradient.iter().zip(&upstream).all(|(&actual, &expected)| {
            actual.to_bits() == expected.to_bits()
        }));
        let actual=p.grad(&grads).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        let objective = |p: &[f64]| {
            reference(&symbols, p, &table, &starts, &ends, order, expectation)
                .iter()
                .zip(&upstream)
                .map(|(a, &g)| a * f64::from(g * scale as f32))
                .sum::<f64>()
        };
        for i in 0..probabilities.len() {
            let mut plus=probabilities.clone(); let mut minus=probabilities.clone();
            plus[i]+=1e-4; minus[i]-=1e-4;
            let expected=(objective(&plus)-objective(&minus))/2e-4;
            assert!((actual[i] as f64-expected).abs()<4e-5+2e-5*expected.abs(),"dp[{i}] {} != {expected}",actual[i]);
        }
    }}
    device.sync().unwrap();
}

/// FNV-1a over the bits of every value, in order.
fn fingerprint<'a>(values: impl IntoIterator<Item = &'a f32>) -> u64 {
    values.into_iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, value| {
        value.to_bits().to_le_bytes().iter().fold(hash, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
    })
}

/// The model's Lngram (64 routes of 4 bits, 8-wide rows, orders 2 and 3, one-bit surrogate) on
/// 4 rows of 512 tokens with packed documents. The surrogate only carries the discretizer's
/// gradient: a tracked forward equals the untracked one, and the discretizer receives a nonzero
/// gradient. Prints bit fingerprints of the output and of every gradient, to compare builds;
/// the table gradients come from an atomic scatter-add and vary from run to run.
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn lngram_training_forward_equals_inference_and_reaches_the_discretizer_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    device.seed(29);
    let module = LngramConfig::new().with_table_initializer(Initializer::Normal { mean: 0.0, std: 0.5 }).init(&device);
    let lengths = vec![vec![300, 120, 50, 35], vec![128, 384], vec![197, 270, 10, 31], vec![64, 66, 260, 121]];
    let layout = BatchLayout::new(DocumentLayout::packed(lengths, 512), &device);
    let data = (0..4 * 512 * 640).map(|i| ((i * 37 + 11) as f32 * 0.0013).sin()).collect::<Vec<_>>();
    let input = Tensor::<3>::from_data(TensorData::new(data, [4, 512, 640]), &device).require_grad();
    let upstream = Tensor::<3>::from_data(TensorData::new((0..4 * 512 * 640).map(|i| ((i * 13 + 5) as f32 * 0.0007).cos())
        .collect::<Vec<_>>(), [4, 512, 640]), &device);
    let output = module.forward(input.clone(), &layout);
    let inference = module.valid().forward(input.clone().inner(), &layout.without_autodiff()).into_data().try_to_vec::<f32>().unwrap();
    let grads = (output.clone() * upstream).sum().backward();
    let output = output.into_data().try_to_vec::<f32>().unwrap();
    let largest = output.iter().zip(&inference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("{{\"kind\":\"lngram_training_vs_inference\",\"max_abs_difference\":{largest:e}}}");
    assert!(largest <= 1e-6, "the surrogate changed the forward value by {largest:e}");
    let read = |x: Tensor<2>| x.into_data().try_to_vec::<f32>().unwrap();
    let discretizer = read(module.discretizer.weight.val().grad(&grads).unwrap());
    assert!(discretizer.iter().all(|g| g.is_finite()) && discretizer.iter().any(|&g| g != 0.0), "the discretizer learns through the surrogate");
    let mut gradients = vec![("input", input.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap()), ("discretizer", discretizer),
        ("key", read(module.key.weight.val().grad(&grads).unwrap())), ("value", read(module.value.weight.val().grad(&grads).unwrap()))];
    gradients.extend(module.tables.iter().map(|table| ("table", read(table.weight.val().grad(&grads).unwrap()))));
    eprintln!("{{\"kind\":\"lngram_fingerprint\",\"output\":\"{:016x}\",{}}}", fingerprint(&output),
        gradients.iter().enumerate().map(|(i, (name, values))| format!("\"{name}{i}\":\"{:016x}\"", fingerprint(values))).collect::<Vec<_>>().join(","));
}

#[test]
fn wave5c_lngram_bigram_reads_both_ends_and_trigram_reads_center_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable burn/cpu to run the routing kernel parity test");
    let device = Device::new(cpu).autodiff();
    let mut module = LngramConfig::new()
        .with_d_model(1)
        .with_routes(1)
        .with_bits_per_route(1)
        .with_memory_dim(1)
        .with_smoothing(false)
        .init(&device);
    module.discretizer.weight = Param::from_tensor(Tensor::from_data([[1.0f32]], &device));
    module.key.weight = Param::from_tensor(Tensor::zeros([1, 1], &device));
    module.value.weight = Param::from_tensor(Tensor::from_data([[1.0f32]], &device));
    module.tables[0].weight = Param::from_tensor(Tensor::from_data(
        [[0.0f32], [2.0], [6.0], [0.0]],
        &device,
    ));
    module.tables[1].weight = Param::from_tensor(Tensor::from_data(
        [[0.0f32], [0.0], [0.0], [0.0], [0.0], [10.0], [0.0], [0.0]],
        &device,
    ));

    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![3, 2]], 6), &device);
    let input = Tensor::from_data([[[1.0f32], [-1.0], [1.0], [-1.0], [1.0], [f32::NAN]]], &device);
    let output = module.forward(input.clone(), &layout);
    assert_eq!(output.to_data().try_to_vec_as::<f32>().unwrap(), [1.0, 7.0, 3.0, 3.0, 3.0, 0.0]);

    let gradients = output.sum().backward();
    let bigram = module.tables[0].weight.grad(&gradients).unwrap();
    let trigram = module.tables[1].weight.grad(&gradients).unwrap();
    assert_eq!(bigram.to_data().try_to_vec_as::<f32>().unwrap(), [0.0, 0.75, 1.75, 0.0]);
    assert_eq!(trigram.to_data().try_to_vec_as::<f32>().unwrap(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);

    let codes = module.route_codes(input, &layout);
    assert_eq!(codes.addresses[0].to_data().try_to_vec_as::<i32>().unwrap(), [1, 2, -1, 2, -1, -1]);
    assert_eq!(codes.addresses[1].to_data().try_to_vec_as::<i32>().unwrap(), [-1, 5, -1, -1, -1, -1]);
}

#[test]
fn wave5c_lngram_smoothing_reads_adjacent_tokens_in_the_same_document_cpu() {
    let device = Device::ndarray();
    let config = LngramConfig::new().with_d_model(1).with_routes(1).with_bits_per_route(1);
    let epsilon = config.norm_epsilon as f32;
    let mut smoothing = config.init(&device).smoothing.unwrap();
    assert_eq!(smoothing.dilation, 1);
    smoothing.weight = Param::from_tensor(Tensor::from_data([[2.0f32], [0.0], [3.0]], &device));
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], 4), &device);
    let values = Tensor::from_data([[[1.0f32], [2.0], [-1.0], [f32::NAN]]], &device);
    let output = smoothing.forward(values, &layout).into_data().try_to_vec_as::<f32>().unwrap();
    let normalized = |value: f32| value / (value * value + epsilon).sqrt();
    let silu = |value: f32| value / (1.0 + (-value).exp());
    let expected = [silu(3.0 * normalized(2.0)), silu(2.0 * normalized(1.0)), 0.0, 0.0];
    for (actual, expected) in output.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn wave5c_lngram_mixed_discretizer_rounds_operands_and_preserves_fp32_output_cpu() {
    use burn::tensor::DType;
    let cpu = cubecl::Device::cpu().expect("enable burn/cpu to run the mixed projection test");
    let device = Device::new(cpu);
    let config = LngramConfig::new().with_d_model(1).with_routes(1).with_bits_per_route(1);
    let mut full = config.clone().init(&device);
    let mut mixed = config.with_precision(dre_core::Precision::Bf16Mixed).init(&device);
    let weight = Tensor::from_data([[1.001f32]], &device);
    full.discretizer.weight = Param::from_tensor(weight.clone());
    mixed.discretizer.weight = Param::from_tensor(weight);
    let input = Tensor::from_data([[[1.0f32]]], &device);
    let fp32 = full.discretizer_logits(input.clone()).into_scalar::<f32>();
    let mixed = mixed.discretizer_logits(input);
    assert_eq!(mixed.dtype(), DType::F32);
    assert_eq!(mixed.into_scalar::<f32>(), 1.0);
    assert!((fp32 - 1.001).abs() < 2e-6);
}
