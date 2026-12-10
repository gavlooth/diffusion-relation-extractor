use std::ops::Range;
use burn::prelude::*;
use burn::backend::Dispatch;
use burn::tensor::activation::sigmoid;
use crate::{hola::HolaPlan, hola_ops::{HolaOps, read}, hola_reference};

fn values<const D: usize>(x: Tensor<D>) -> Vec<f32> { x.into_data().try_to_vec::<f32>().unwrap() }
fn assert_close(name: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && (f64::from(a) - e).abs() <= 3e-6 + 2e-4 * e.abs(),
            "{name}[{i}] actual={a} expected={e}");
    }
}
fn signal(n: usize, phase: usize) -> Vec<f32> {
    (0..n).map(|i| 0.65 * (((i * 13 + phase) as f64) * 0.09).sin() as f32).collect()
}
fn upload(data: &[f32], b: usize, t: usize, h: usize, c: usize, device: &Device) -> Tensor<4> {
    Tensor::from_data(TensorData::new(data.to_vec(), [b, t, h, c]), device).require_grad()
}
fn strided(data: &[f32], b: usize, t: usize, h: usize, c: usize, device: &Device) -> Tensor<4> {
    let mut backing = vec![0.0; data.len()];
    for row in 0..b { for pos in 0..t { for head in 0..h { for channel in 0..c {
        backing[((row * h + head) * t + pos) * c + channel] = data[((row * t + pos) * h + head) * c + channel];
    }}}}
    Tensor::<4>::from_data(TensorData::new(backing, [b, h, t, c]), device).swap_dims(1, 2).require_grad()
}

fn source_vjp_case(device: Device) {
    let (b, t, h, capacity, span) = (2, 91, 2, 7, 35);
    let ranges = vec![vec![0..19, 19..87], vec![2..75, 80..89]];
    let plan = HolaPlan::new(&ranges, t, span, capacity, &device);
    let mut q = signal(b * t * h * 32, 3);
    let k = signal(q.len(), 7);
    // Tiny unnormalized cache queries must not acquire a recurrence norm floor.
    for x in &mut q[4 * h * 32..5 * h * 32] { *x *= 1e-14; }
    let v = signal(b * t * h * 64, 11);
    let mut scores = (0..b * t * h).map(|i| ((i / h % t) % 5) as f32).collect::<Vec<_>>();
    for pos in 87..t { for head in 0..h { scores[pos * h + head] = 1e6; }}
    let sink = [0.2f32, -0.7];
    let upstream = signal(v.len(), 17);
    let f64s = |x: &[f32]| x.iter().copied().map(f64::from).collect::<Vec<_>>();
    let reference = hola_reference::evaluate(&f64s(&q), &f64s(&k), &f64s(&v), &f64s(&scores), &f64s(&sink),
        &ranges, [b, t, h, 32, 64], capacity, span, &f64s(&upstream));
    let q = strided(&q, b, t, h, 32, &device);
    let k = strided(&k, b, t, h, 32, &device);
    let v = strided(&v, b, t, h, 64, &device);
    let scores = strided(&scores, b, t, h, 1, &device);
    let sink = Tensor::<1>::from_data(sink, &device).require_grad();
    let output = read(q.clone(), k.clone(), v.clone(), scores.clone(), &plan, sink.clone());
    let loss = (output.clone() * strided(&upstream, b, t, h, 64, &device)).sum();
    let grads = loss.backward();
    let output = values(output);
    let dq = values(q.grad(&grads).expect("cache query gradient"));
    let dk = values(k.grad(&grads).expect("original source key gradient"));
    let dv = values(v.grad(&grads).expect("original source value gradient"));
    assert_close("output", &output, &reference.output);
    assert_close("dq", &dq, &reference.dq);
    assert_close("dk", &dk, &reference.dk);
    assert_close("dv", &dv, &reference.dv);
    assert_close("dsink", &values(sink.grad(&grads).expect("sink gradient")), &reference.dsink);
    assert!(scores.grad(&grads).is_none(), "discrete ranking must not create a surrogate score gradient");
    for row in 0..b { for pos in 0..t {
        if !ranges[row].iter().any(|doc| doc.contains(&pos)) {
            for (tensor, width) in [(&output, 64), (&dq, 32), (&dk, 32), (&dv, 64)] {
                let start = ((row * t + pos) * h) * width;
                assert!(tensor[start..start + h * width].iter().all(|&x| x == 0.0),
                    "padding must have exactly zero output and source-feature VJPs");
            }
        }
    }}
}

#[test]
fn hola_cpu_f64_outputs_and_all_source_vjps() { source_vjp_case(Device::ndarray().autodiff()); }
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_f64_outputs_and_all_source_vjps() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    source_vjp_case(dre_core::gpu_device().autodiff());
}

fn distant_cache_case(device: Device) {
    let t = 523;
    let plan = HolaPlan::new(&[vec![0..520]], t, 256, 64, &device);
    assert_eq!(plan.snapshot_count(), 2);
    let mut q = vec![0.0f32; t * 32];
    let mut k = q.clone();
    let mut v = vec![0.0f32; t * 64];
    q[517 * 32] = 0.5; q[517 * 32 + 1] = 0.2;
    k[0] = 1.0; k[1] = -0.3;
    v[0] = 2.0;
    // A token after the consuming query, and padding with enormous priority,
    // must never enter that query's cache/local read.
    v[519 * 64] = 1000.0;
    v[521 * 64] = 10000.0;
    let mut scores = vec![0.0f32; t]; scores[0] = 100.0; scores[521] = 10000.0;
    let raw_q = upload(&q, 1, t, 1, 32, &device);
    let raw_k = upload(&k, 1, t, 1, 32, &device);
    let raw_v = upload(&v, 1, t, 1, 64, &device);
    let q_scale = Tensor::<1>::ones([32], &device).require_grad();
    let k_scale = Tensor::<1>::ones([32], &device).require_grad();
    let normalized_q = raw_q.clone() / (raw_q.clone().square().mean_dim(3) + 1e-5).sqrt()
        * q_scale.clone().reshape([1, 1, 1, 32]);
    let normalized_k = raw_k.clone() / (raw_k.clone().square().mean_dim(3) + 1e-5).sqrt()
        * k_scale.clone().reshape([1, 1, 1, 32]);
    let scores = upload(&scores, 1, t, 1, 1, &device);
    let sink = Tensor::<1>::from_data([0.3f32], &device).require_grad();
    let blend = Tensor::<1>::from_data([-0.2f32], &device).require_grad();
    let cache = read(normalized_q, normalized_k, raw_v.clone(), scores, &plan, sink.clone());
    let read_value = values(cache.clone().slice([0..1, 517..518, 0..1, 0..1]))[0];
    assert!(read_value > 0.05 && read_value < 2.0, "distant source must influence a cache-only query: {read_value}");
    let mixed = cache * sigmoid(blend.clone()).reshape([1, 1, 1, 1]);
    let grads = mixed.slice([0..1, 517..518, 0..1, 0..1]).sum().backward();
    for (name, gradient) in [
        ("q RMS scale", q_scale.grad(&grads).unwrap()),
        ("k RMS scale", k_scale.grad(&grads).unwrap()),
        ("blend", blend.grad(&grads).unwrap()),
        ("sink", sink.grad(&grads).unwrap()),
    ] {
        let gradient = values(gradient);
        assert!(gradient.iter().all(|g| g.is_finite()) && gradient.iter().any(|g| g.abs() > 1e-6), "{name} must learn from cache-only read");
    }
    let dk = values(raw_k.grad(&grads).unwrap());
    let dv = values(raw_v.grad(&grads).unwrap());
    assert!(dk[..32].iter().any(|g| g.abs() > 1e-6));
    assert!(dv[0] > 0.01, "exact original distant V receives its gradient");
    assert!(dv[519 * 64..].iter().all(|&g| g == 0.0), "no future/pad gradients");
    let zero_values = Tensor::<4>::zeros([1, t, 1, 64], &device);
    let no_source = read(raw_q, raw_k, zero_values, Tensor::zeros([1, t, 1, 1], &device), &plan, sink);
    assert_eq!(values(no_source.slice([0..1, 517..518, 0..1, 0..1]))[0], 0.0);
    // Current chunk's complete logical prefix remains visible across tile16.
    let mut local_v = vec![0.0f32; t * 64]; local_v[17 * 64] = 3.0;
    let local = read(Tensor::zeros([1, t, 1, 32], &device), Tensor::zeros([1, t, 1, 32], &device),
        upload(&local_v, 1, t, 1, 64, &device), Tensor::zeros([1, t, 1, 1], &device), &plan,
        Tensor::zeros([1], &device));
    let observed = values(local.slice([0..1, 250..251, 0..1, 0..1]))[0];
    assert!((observed - 3.0 / 252.0).abs() < 1e-6, "logical visibility must not collapse to recurrent tile16");
}
#[test]
fn hola_cpu_cache_only_influence_and_parameter_gradients() { distant_cache_case(Device::ndarray().autodiff()); }
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_cache_only_influence_and_parameter_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    distant_cache_case(dre_core::gpu_device().autodiff());
}

fn packing_case(device: Device) {
    let (length, offset, total) = (520, 19, 557);
    let q = signal(length * 32, 5);
    let k = signal(length * 32, 9);
    let v = signal(length * 64, 13);
    let score = (0..length).map(|i| (i % 5) as f32).collect::<Vec<_>>();
    let plan = HolaPlan::new(&[vec![0..length]], length + 3, 256, 64, &device);
    let packed = HolaPlan::new(&[vec![0..offset, offset..offset + length, offset + length..total - 3]], total, 256, 64, &device);
    assert_eq!(plan.snapshot_count(), 2);
    assert_eq!(packed.snapshot_count(), 2, "short adjacent documents need no empty/full snapshot");
    let embed = |data: &[f32], width: usize, first: usize, time: usize, reverse: bool| {
        let mut result = vec![999.0f32; time * width];
        for p in 0..length {
            let source = if reverse { length - 1 - p } else { p };
            result[(first + p) * width..(first + p + 1) * width].copy_from_slice(&data[source * width..(source + 1) * width]);
        }
        upload(&result, 1, time, 1, width, &device)
    };
    for reverse in [false, true] {
        let standalone = read(embed(&q, 32, 0, length + 3, reverse), embed(&k, 32, 0, length + 3, reverse),
            embed(&v, 64, 0, length + 3, reverse), embed(&score, 1, 0, length + 3, reverse), &plan, Tensor::zeros([1], &device));
        let packed_output = read(embed(&q, 32, offset, total, reverse), embed(&k, 32, offset, total, reverse),
            embed(&v, 64, offset, total, reverse), embed(&score, 1, offset, total, reverse), &packed, Tensor::zeros([1], &device));
        let expected = values(standalone.clone().slice([0..1, 0..length, 0..1, 0..64]));
        let actual = values(packed_output.clone().slice([0..1, offset..offset + length, 0..1, 0..64]));
        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 2e-6, "packing changed directional={reverse} output[{i}]: {a} != {e}");
        }
        assert!(values(standalone.slice([0..1, length..length + 3, 0..1, 0..64])).iter().all(|&x| x == 0.0));
        assert!(values(packed_output.slice([0..1, total - 3..total, 0..1, 0..64])).iter().all(|&x| x == 0.0));
    }
    // Equal scores retain earliest positions; irrelevant padding priorities and
    // a nonaligned packed prefix must not change the selected source identities.
    let scores = Tensor::<4>::zeros([1, total, 1, 1], &device);
    let (_, selected, _, _) = <Dispatch as HolaOps>::hola_read(
        Tensor::<4>::zeros([1, total, 1, 32], &device).into_dispatch(),
        Tensor::<4>::zeros([1, total, 1, 32], &device).into_dispatch(),
        Tensor::<4>::zeros([1, total, 1, 64], &device).into_dispatch(), scores.into_dispatch(),
        packed.map.clone().into_dispatch(), packed.documents.clone().into_dispatch(),
        Tensor::<1>::zeros([1], &device).into_dispatch(), 64, 256, packed.snapshots);
    let selected = values(Tensor::<1>::from_dispatch(selected));
    let expected = (offset..offset + 64).map(|p| p as f32).collect::<Vec<_>>();
    assert_eq!(&selected[..64], &expected);
    assert_eq!(&selected[64..128], &expected, "equal-score earlier cache must remain resident");
}
#[test]
fn hola_cpu_packed_standalone_reverse_padding_and_ties() { packing_case(Device::ndarray().autodiff()); }
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_packed_standalone_reverse_padding_and_ties() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    packing_case(dre_core::gpu_device().autodiff());
}

fn normalized_value_case(device: Device) {
    let plan = HolaPlan::new(&[vec![0..4]], 6, 256, 64, &device);
    let mut v = vec![0.0f32; 6 * 64];
    let mut upstream = v.clone();
    for t in 0..4 { v[t * 64] = 1e38; upstream[t * 64] = 1e-36; }
    let v = upload(&v, 1, 6, 1, 64, &device);
    let q = Tensor::<4>::zeros([1, 6, 1, 32], &device).require_grad();
    let k = q.clone().detach().require_grad();
    let sink = Tensor::<1>::zeros([1], &device).require_grad();
    let output = read(q.clone(), k.clone(), v.clone(), Tensor::zeros([1, 6, 1, 1], &device), &plan, sink.clone());
    let observed = values(output.clone());
    for t in 0..4 {
        let expected = 1e38f64 * (t + 1) as f64 / (t + 2) as f64;
        assert!((observed[t * 64] as f64 / expected - 1.0).abs() < 2e-6, "normalize before original-V multiplication");
    }
    assert!(observed[4 * 64..].iter().all(|&x| x == 0.0));
    let grads = (output * upload(&upstream, 1, 6, 1, 64, &device)).sum().backward();
    assert!(values(q.grad(&grads).unwrap()).iter().all(|&g| g == 0.0));
    assert!(values(k.grad(&grads).unwrap()).iter().all(|&g| g == 0.0));
    assert!(values(sink.grad(&grads).unwrap()).iter().all(|g| g.is_finite() && *g < 0.0));
}
#[test]
fn hola_cpu_normalized_softmax_large_original_values() { normalized_value_case(Device::ndarray().autodiff()); }
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_normalized_softmax_large_original_values() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    normalized_value_case(dre_core::gpu_device().autodiff());
}

#[test]
fn hola_reference_independent_vjp_finite_differences() {
    let dims = [1, 11, 2, 3, 4];
    let ranges: Vec<Vec<Range<usize>>> = vec![vec![0..3, 3..10]];
    let groups = [signal(66, 3), signal(66, 7), signal(88, 11), vec![0.2, -0.3]];
    let mut groups = groups.map(|g| g.into_iter().map(f64::from).collect::<Vec<_>>());
    let scores = (0..22).map(|i| (i % 4) as f64).collect::<Vec<_>>();
    let upstream = signal(88, 17).into_iter().map(f64::from).collect::<Vec<_>>();
    let run = |g: &[Vec<f64>; 4]| hola_reference::evaluate(&g[0], &g[1], &g[2], &scores, &g[3], &ranges, dims, 2, 4, &upstream);
    let reference = run(&groups);
    let gradients = [&reference.dq, &reference.dk, &reference.dv, &reference.dsink];
    for group in 0..4 { for direction in 0..3 {
        let d = (0..groups[group].len()).map(|i| ((i * 17 + direction * 13 + 3) as f64).sin()).collect::<Vec<_>>();
        let analytic = gradients[group].iter().zip(&d).map(|(g, d)| g * d).sum::<f64>();
        let objective = |r: hola_reference::Result| r.output.iter().zip(&upstream).map(|(o, u)| o * u).sum::<f64>();
        let epsilon = 1e-6;
        for (x, &d) in groups[group].iter_mut().zip(&d) { *x += epsilon * d; }
        let plus = objective(run(&groups));
        for (x, &d) in groups[group].iter_mut().zip(&d) { *x -= 2.0 * epsilon * d; }
        let minus = objective(run(&groups));
        for (x, &d) in groups[group].iter_mut().zip(&d) { *x += epsilon * d; }
        let observed = (plus - minus) / (2.0 * epsilon);
        assert!((observed - analytic).abs() < 2e-8 + 2e-7 * analytic.abs(), "group={group} direction={direction} finite={observed} analytic={analytic}");
    }}
}

fn empty_document_case(device: Device) {
    let plan = HolaPlan::new(&[Vec::new(), vec![3..20, 20..39]], 43, 256, 64, &device);
    assert_eq!(plan.snapshot_count(), 0, "one-chunk documents have no empty-cache snapshots");
    let q = Tensor::<4>::ones([2, 43, 1, 32], &device).require_grad();
    let k = Tensor::<4>::ones([2, 43, 1, 32], &device).require_grad();
    let v = Tensor::<4>::ones([2, 43, 1, 64], &device).require_grad();
    let output = read(q.clone(), k.clone(), v.clone(), Tensor::full([2, 43, 1, 1], 1e6, &device),
        &plan, Tensor::zeros([1], &device));
    let observed = values(output.clone());
    assert!(observed[..43 * 64].iter().all(|&x| x == 0.0), "an entirely padded row has no source memory");
    let grads = output.slice([0..1, 0..43, 0..1, 0..64]).sum().backward();
    for gradient in [q.grad(&grads).unwrap(), k.grad(&grads).unwrap(), v.grad(&grads).unwrap()] {
        assert!(values(gradient).iter().all(|&x| x == 0.0), "padding-only loss has no source derivatives");
    }
    let all_padding = HolaPlan::new(&[Vec::new()], 17, 256, 64, &device);
    let output = read(Tensor::ones([1, 17, 1, 32], &device), Tensor::ones([1, 17, 1, 32], &device),
        Tensor::ones([1, 17, 1, 64], &device), Tensor::ones([1, 17, 1, 1], &device),
        &all_padding, Tensor::zeros([1], &device));
    assert!(values(output).iter().all(|&x| x == 0.0));
}
#[test]
fn hola_cpu_empty_rows_and_implicit_empty_cache() { empty_document_case(Device::ndarray().autodiff()); }
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_empty_rows_and_implicit_empty_cache() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    empty_document_case(dre_core::gpu_device().autodiff());
}

/// Largest absolute error of `actual` against `expected` and the number of entries outside
/// the f32-against-f32 tolerance (different summation orders only).
fn deviation(actual: &[f32], expected: &[f32]) -> (f64, usize) {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected).fold((0.0f64, 0usize), |(largest, bad), (&a, &e)| {
        let error = (f64::from(a) - f64::from(e)).abs();
        let wrong = !a.is_finite() || error > 3e-6 + 2e-4 * f64::from(e).abs();
        (largest.max(if a.is_finite() { error } else { f64::INFINITY }), bad + usize::from(wrong))
    })
}

/// Every buffer one HOLA read returns, read through its tensor metadata, and every VJP.
fn read_buffers(device: &Device, ranges: &[Vec<Range<usize>>], [b, t, h]: [usize; 3], capacity: usize, span: usize)
    -> Vec<(&'static str, Vec<f32>)> {
    let q = signal(b * t * h * 32, 3);
    let k = signal(q.len(), 7);
    let v = signal(b * t * h * 64, 11);
    let scores = (0..b * t * h).map(|i| ((i * 7 + i / h) % 13) as f32 * 0.25).collect::<Vec<_>>();
    let sink = (0..h).map(|i| 0.2 - 0.3 * i as f32).collect::<Vec<_>>();
    let upstream = signal(v.len(), 17);
    let plan = HolaPlan::new(ranges, t, span, capacity, device);
    let tensor = |data: &[f32], c: usize| Tensor::<4>::from_data(TensorData::new(data.to_vec(), [b, t, h, c]), device);
    let (output, schedule, expiry, stats) = <Dispatch as HolaOps>::hola_read(tensor(&q, 32).into_dispatch(),
        tensor(&k, 32).into_dispatch(), tensor(&v, 64).into_dispatch(), tensor(&scores, 1).into_dispatch(),
        plan.map.clone().into_dispatch(), plan.documents.clone().into_dispatch(),
        Tensor::<1>::from_data(TensorData::new(sink.clone(), [h]), device).into_dispatch(), capacity, span, plan.snapshots);
    // Only written entries: snapshots that exist, and expiry inside documents.
    let mut schedule = values(Tensor::<1>::from_dispatch(schedule));
    schedule.truncate(plan.snapshots * h * capacity);
    let expiry = values(Tensor::<3>::from_dispatch(expiry));
    let expiry = (0..b * t * h).filter(|i| ranges[i / (t * h)].iter().any(|doc| doc.contains(&(i / h % t))))
        .map(|i| expiry[i]).collect();
    let autodiff = device.clone().autodiff();
    let parameter = |data: &[f32], c: usize| Tensor::<4>::from_data(TensorData::new(data.to_vec(), [b, t, h, c]), &autodiff).require_grad();
    let (gq, gk, gv) = (parameter(&q, 32), parameter(&k, 32), parameter(&v, 64));
    let gsink = Tensor::<1>::from_data(TensorData::new(sink, [h]), &autodiff).require_grad();
    let plan = HolaPlan::new(ranges, t, span, capacity, &autodiff);
    let read_output = read(gq.clone(), gk.clone(), gv.clone(), Tensor::from_data(TensorData::new(scores, [b, t, h, 1]), &autodiff), &plan, gsink.clone());
    let grads = (read_output * Tensor::<4>::from_data(TensorData::new(upstream, [b, t, h, 64]), &autodiff)).sum().backward();
    vec![("output", values(Tensor::<4>::from_dispatch(output))), ("schedule", schedule), ("expiry", expiry),
        ("stats", values(Tensor::<4>::from_dispatch(stats))),
        ("dq", values(gq.grad(&grads).unwrap())), ("dk", values(gk.grad(&grads).unwrap())),
        ("dv", values(gv.grad(&grads).unwrap())), ("dsink", values(gsink.grad(&grads).unwrap()))]
}

/// CUDA pads the rows of a fresh buffer whose last dimension is not a power of two: `stats` and
/// `auxiliary` (`[B,T,H,2]`) always, `expiry` (`[B,T,H]`) for an odd head count. Every buffer and
/// VJP must agree with the NdArray implementation, on 3 heads and on the model's shape: 4 rows of
/// 512 tokens with 4 packed documents each, 4 heads, logical span 256 and capacity 64.
#[test]
#[ignore = "requires DRE_TEST_GPU=1 on a configured GPU"]
fn hola_gpu_every_buffer_and_vjp_matches_cpu_on_padded_and_model_shapes() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let odd = vec![vec![0..19, 19..87], vec![2..75, 80..89]];
    let model = vec![vec![0..300, 300..420, 420..470, 470..505], vec![0..128, 128..512],
        vec![3..200, 200..470, 470..480, 480..511], vec![0..64, 64..130, 130..390, 390..511]];
    let mut failures = Vec::new();
    for (name, ranges, dims, capacity, span) in [("odd", odd, [2, 91, 3], 7, 35), ("model", model, [4, 512, 4], 64, 256)] {
        let gpu = read_buffers(&dre_core::gpu_device(), &ranges, dims, capacity, span);
        let cpu = read_buffers(&Device::ndarray(), &ranges, dims, capacity, span);
        for ((buffer, actual), (_, expected)) in gpu.iter().zip(&cpu) {
            let (largest, wrong) = deviation(actual, expected);
            eprintln!("{}", format_args!("{{\"kind\":\"hola_gpu_vs_cpu\",\"shape\":\"{name}\",\"buffer\":\"{buffer}\",\"entries\":{},\"max_abs_error\":{largest:e},\"wrong\":{wrong}}}", actual.len()));
            if wrong > 0 { failures.push(format!("{name} {buffer}: {wrong} of {} wrong, max error {largest:e}", actual.len())); }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn wave5c_hola_split_query_lifetimes_and_all_vjps_cube_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
    source_vjp_case(Device::new(cpu).autodiff());
}
