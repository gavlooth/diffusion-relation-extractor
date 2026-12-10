use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};
use crate::layer::{BidirKronHola, BidirKronHolaConfig};
use crate::layer_reference::{self as reference, Weights, host};

struct FixtureWeights { path: Vec<String> }
impl ModuleMapper for FixtureWeights {
    fn enter_module(&mut self, name: &str, _: &str) { self.path.push(name.into()); }
    fn exit_module(&mut self, _: &str, _: &str) { self.path.pop(); }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let path = self.path.join(".");
        let shape: [usize; D] = param.val().dims();
        let size: usize = shape.iter().product();
        let phase = if path.starts_with("reverse.") { 0.7 } else { 0.1 };
        let values: Vec<f32> = (0..size).map(|i| {
            let wave = ((i as f64 * 0.73) + phase).sin();
            if path.ends_with("decay_scale") { 0.0 }
            else if path.ends_with("decay_bias") { -0.6 + 0.05*wave }
            else if path.ends_with("gamma") { 0.9 + 0.1*wave }
            else if path.ends_with("cache.gate") { -0.4 }
            else if path.ends_with("cache.sink") { 0.15 }
            else if path.ends_with("output_gate.bias") { 0.3 + 0.05*wave }
            else if path.ends_with("erase.bias") { -0.2 }
            else if path.ends_with("write.bias") { 0.1 }
            else if path.ends_with("_conv") { 0.2 + 0.03*wave }
            else { 0.15*wave }
        } as f32).collect();
        Param::from_tensor(Tensor::from_data(TensorData::new(values, shape), &param.val().device()))
    }
}
fn fixture(device: &Device) -> (BidirKronHolaConfig, BidirKronHola) {
    let config = BidirKronHolaConfig::new().with_d_model(8).with_heads(1)
        .with_conv_width(3).with_local_span(3).with_cache_capacity(2);
    let layer = config.init(device).map(&mut FixtureWeights { path: Vec::new() });
    (config, layer)
}
fn close(name: &str, actual: &[f64], expected: &[f64], absolute: f64, relative: f64) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && e.is_finite() && (a-e).abs() <= absolute + relative*e.abs(),
            "{name}[{i}]: {a} != {e}");
    }
}
fn values(count: usize) -> Vec<f64> {
    (0..count).map(|i| (0.3 + ((i*7 + 3) as f64*0.031).sin()*0.4) as f32 as f64).collect()
}
fn tensor<const D: usize>(values: &[f64], shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape), device)
}
fn objective(output: &[f64], upstream: &[f64]) -> f64 {
    output.iter().zip(upstream).map(|(a,b)| a*b).sum()
}

fn whole_layer_gate(device: Device) {
    let (config, layer) = fixture(&device);
    let documents = vec![vec![7, 3], vec![4], vec![]];
    let tokens = 12;
    let layout = BatchLayout::new(DocumentLayout::packed(documents.clone(), tokens), &device);
    let input_values = values(3*tokens*8);
    let input = tensor(&input_values, [3, tokens, 8], &device).require_grad();
    let upstream: Vec<f64> = (0..input_values.len()).map(|i| ((i*13+1) as f64*0.071).cos()).collect();
    let weights = Weights::capture(&layer);
    let expected = reference::forward(&input_values, &documents, tokens, &weights, &config);
    let output = layer.forward(input.clone(), &layout);
    let cached = layout.tables(dre_core::LayoutTableKey::KronReversal, |_, _| panic!("missing reversal cache"));
    let again = layout.without_autodiff().tables(dre_core::LayoutTableKey::KronReversal, |_, _| panic!("duplicate reversal upload"));
    assert!(std::sync::Arc::ptr_eq(&cached, &again));
    assert!(!cached.indices[0].device().is_autodiff());
    let expected_indices: Vec<i32> = vec![
        6,5,4,3,2,1,0,9,8,7,10,11,
        3,2,1,0,4,5,6,7,8,9,10,11,
        0,1,2,3,4,5,6,7,8,9,10,11,
    ];
    assert_eq!(cached.indices[0].to_data().try_to_vec_as::<i32>().unwrap(), expected_indices);
    close("independent whole layer", &host(output.clone()), &expected, 3e-6, 2e-4);
    let gradients = (output*tensor(&upstream, [3,tokens,8], &device)).sum().backward();
    let actual_input = host(input.grad(&gradients).expect("actual layer input VJP"));
    let direction: Vec<f64> = (0..input_values.len()).map(|i| ((i*3+1) as f64*0.19).sin()).collect();
    let step = 1e-5;
    let shifted = |sign| input_values.iter().zip(&direction).map(|(x,d)| x+sign*step*d).collect::<Vec<_>>();
    let plus = objective(&reference::forward(&shifted(1.0), &documents, tokens, &weights, &config), &upstream);
    let minus = objective(&reference::forward(&shifted(-1.0), &documents, tokens, &weights, &config), &upstream);
    let analytic = actual_input.iter().zip(&direction).map(|(g,d)| g*d).sum();
    close("input directional VJP", &[analytic], &[(plus-minus)/(2.0*step)], 2e-5, 3e-3);
    for (row, used) in [(0,10),(1,4),(2,0)] {
        assert!(actual_input[(row*tokens+used)*8..(row+1)*tokens*8].iter().all(|&x| x==0.0));
    }
    type Field = fn(&mut Weights) -> &mut Vec<f64>;
    let parameters: Vec<(&str, Vec<f64>, Field)> = vec![
        ("forward q convolution", host(layer.forward.q_conv.val().grad(&gradients).unwrap()), |w| &mut w.forward.q_conv),
        ("forward beta bias", host(layer.forward.erase.bias.as_ref().unwrap().val().grad(&gradients).unwrap()), |w| &mut w.forward.erase.bias),
        ("forward write bias", host(layer.forward.write.bias.as_ref().unwrap().val().grad(&gradients).unwrap()), |w| &mut w.forward.write.bias),
        ("forward output gate bias", host(layer.forward.output_gate.bias.as_ref().unwrap().val().grad(&gradients).unwrap()), |w| &mut w.forward.output_gate.bias),
        ("forward cache Q gamma", host(layer.forward.cache.q_norm.gamma.val().grad(&gradients).unwrap()), |w| &mut w.forward.cache_q),
        ("forward cache K gamma", host(layer.forward.cache.k_norm.gamma.val().grad(&gradients).unwrap()), |w| &mut w.forward.cache_k),
        ("forward blend", host(layer.forward.cache.gate.val().grad(&gradients).unwrap()), |w| &mut w.forward.cache_gate),
        ("forward sink", host(layer.forward.cache.sink.val().grad(&gradients).unwrap()), |w| &mut w.forward.sink),
        ("reverse beta bias", host(layer.reverse.erase.bias.as_ref().unwrap().val().grad(&gradients).unwrap()), |w| &mut w.reverse.erase.bias),
        ("reverse cache Q gamma", host(layer.reverse.cache.q_norm.gamma.val().grad(&gradients).unwrap()), |w| &mut w.reverse.cache_q),
        ("reverse cache K gamma", host(layer.reverse.cache.k_norm.gamma.val().grad(&gradients).unwrap()), |w| &mut w.reverse.cache_k),
        ("reverse blend", host(layer.reverse.cache.gate.val().grad(&gradients).unwrap()), |w| &mut w.reverse.cache_gate),
        ("reverse sink", host(layer.reverse.cache.sink.val().grad(&gradients).unwrap()), |w| &mut w.reverse.sink),
        ("shared output", host(layer.output.weight.val().grad(&gradients).unwrap()), |w| &mut w.output.weight),
    ];
    for (name, gradient, field) in parameters {
        assert!(gradient.iter().all(|x| x.is_finite()) && gradient.iter().any(|x| x.abs()>1e-10), "{name}: live gradient");
        let direction: Vec<_> = (0..gradient.len()).map(|i| ((i*11+3) as f64*0.17).cos()).collect();
        let mut plus = weights.clone();
        let mut minus = weights.clone();
        for (x,d) in field(&mut plus).iter_mut().zip(&direction) { *x += step*d; }
        for (x,d) in field(&mut minus).iter_mut().zip(&direction) { *x -= step*d; }
        let plus = objective(&reference::forward(&input_values, &documents, tokens, &plus, &config), &upstream);
        let minus = objective(&reference::forward(&input_values, &documents, tokens, &minus, &config), &upstream);
        let analytic = gradient.iter().zip(&direction).map(|(g,d)| g*d).sum();
        close(name, &[analytic], &[(plus-minus)/(2.0*step)], 2e-5, 3e-3);
    }
}

#[test]
fn kron_hola_whole_layer_f64_forward_and_gradients_cpu() {
    whole_layer_gate(Device::ndarray().autodiff());
}
#[test]
#[ignore = "requires DRE_TEST_GPU=1 and a supported GPU"]
fn kron_hola_whole_layer_f64_forward_and_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    whole_layer_gate(dre_core::gpu_device().autodiff());
}

#[test]
fn kron_floor_tiny_and_zero_vectors_have_finite_exact_vjp_cpu() {
    let device = Device::ndarray().autodiff();
    let input = Tensor::<4>::from_data(TensorData::new(vec![0.0f32,0.0,1e-14,-2e-14,3.0,4.0], [1,3,1,2]), &device).require_grad();
    let output = crate::normalization::l2_floor(input.clone());
    close("floor", &host(output.clone()), &[0.0,0.0,0.01,-0.02,0.6,0.8], 1e-8, 1e-6);
    let grads = output.sum().backward();
    close("floor VJP", &host(input.grad(&grads).unwrap()), &[1e12,1e12,1e12,1e12,0.032,-0.024], 1e-6, 2e-6);
}

#[test]
fn kron_hola_document_relative_cache_packing_and_dirty_padding_cpu() {
    packed_document_gradients(Device::ndarray().autodiff());
}

#[test]
fn wave4c_kron_packed_documents_cube_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
    packed_document_gradients(Device::new(cpu).autodiff());
}

fn packed_document_gradients(device: Device) {
    let (config, layer) = fixture(&device);
    let tokens = 12;
    let documents = vec![vec![7,3],vec![4],vec![]];
    let layout = BatchLayout::new(DocumentLayout::packed(documents.clone(), tokens), &device);
    let mut input_values = values(3*tokens*8);
    for (row, used) in [(0,10),(1,4),(2,0)] {
        input_values[(row*tokens+used)*8..(row+1)*tokens*8].fill(f64::NAN);
    }
    let input = tensor(&input_values, [3,tokens,8], &device).require_grad();
    let packed = layer.forward(input.clone(), &layout);
    let expected = reference::forward(&input_values, &documents, tokens, &Weights::capture(&layer), &config);
    close("dirty packed oracle", &host(packed.clone()), &expected, 3e-6, 2e-4);
    let gradients = packed.clone().square().sum().backward();
    let packed_grad = host(input.grad(&gradients).unwrap());
    assert!(packed_grad.iter().all(|x| x.is_finite()));
    let mut separate_values = vec![0.0;3*tokens*8];
    for (row,start,destination,length) in [(0,0,0,7),(0,7,1,3),(1,0,2,4)] {
        separate_values[destination*tokens*8..(destination*tokens+length)*8]
            .copy_from_slice(&input_values[(row*tokens+start)*8..(row*tokens+start+length)*8]);
    }
    let separate_layout = BatchLayout::new(DocumentLayout::packed(vec![vec![7],vec![3],vec![4]],tokens),&device);
    let separate_input = tensor(&separate_values, [3, tokens, 8], &device).require_grad();
    let separate = layer.forward(separate_input.clone(), &separate_layout);
    let separate_grads = separate.clone().square().sum().backward();
    let separate_grad = host(separate_input.grad(&separate_grads).unwrap());
    let separate = host(separate);
    let packed = host(packed);
    for (row,start,destination,length) in [(0,0,0,7),(0,7,1,3),(1,0,2,4)] {
        close("packed vs separate input gradients", &packed_grad[(row*tokens+start)*8..(row*tokens+start+length)*8],
            &separate_grad[destination*tokens*8..(destination*tokens+length)*8], 4e-6, 3e-4);
        close("packed vs separate directional caches", &packed[(row*tokens+start)*8..(row*tokens+start+length)*8],
            &separate[destination*tokens*8..(destination*tokens+length)*8], 3e-6, 2e-4);
    }
}

#[test]
fn kron_hola_logical_visibility_is_not_numerical_tile_cpu() {
    let device = Device::ndarray();
    let (mut config, _) = fixture(&device);
    config.local_span = 256;
    config.cache_capacity = 2;
    let layer = config.init(&device).map(&mut FixtureWeights { path: Vec::new() });
    let documents = vec![vec![19]];
    let input = values(20*8);
    let layout = BatchLayout::new(DocumentLayout::packed(documents.clone(),20),&device);
    let weights = Weights::capture(&layer);
    let expected = reference::forward(&input,&documents,20,&weights,&config);
    let actual = host(layer.forward(tensor(&input,[1,20,8],&device),&layout));
    close("256 logical span",&actual,&expected,3e-6,2e-4);
    let mut wrong = config.clone();
    wrong.local_span = 16;
    let shortened = reference::forward(&input,&documents,20,&weights,&wrong);
    assert!(expected.iter().zip(&shortened).any(|(a,b)| (a-b).abs()>1e-5),
        "fixture must distinguish logical256 from replay16");
}

#[test]
fn fresh_decay_scales_are_in_the_log_of_the_initial_interval_cpu() {
    let device=Device::ndarray();
    let layer=BidirKronHolaConfig::new().with_d_model(8).with_heads(2).init(&device);
    let weights=Weights::capture(&layer);
    for value in weights.forward.decay_scale.into_iter().chain(weights.reverse.decay_scale) {
        assert!(value.is_finite() && value>=0.0 && value<=(16.0f32.ln() as f64));
    }
}

#[test]
fn wave5c_kron_hola_fused_layer_forward_and_gradients_cube_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
    whole_layer_gate(Device::new(cpu).autodiff());
}
