use burn::prelude::*;
use crate::kron_ops::scan;
use crate::kron_reference::{self as reference, Token};

const WIDTHS: [usize; 6] = [32, 32, 64, 32, 1, 1];
const GROUPS: [&str; 6] = ["q", "k", "v", "alpha", "erase", "write"];

struct Fixture {
    batch: usize,
    time: usize,
    heads: usize,
    data: [Vec<f32>; 6],
    valid: Vec<f32>,
    reset: Vec<f32>,
    hidden_adjoint: Vec<f32>,
    surprise_adjoint: Vec<f32>,
}

impl Fixture {
    fn packed() -> Self {
        let (batch, time, heads) = (2, 35, 2);
        let cells = batch * time * heads;
        let mut data: [Vec<f32>; 6] = std::array::from_fn(|group| {
            (0..cells * WIDTHS[group]).map(|index| {
                let signal = ((index * 13 + group * 29 + 1) as f32 * 0.037).sin();
                match group {
                    3 => 0.86 + signal * 0.06,
                    4 => 0.51 + signal * 0.11,
                    5 => 0.64 + signal * 0.12,
                    _ => signal * 0.15,
                }
            }).collect()
        });
        // Exact zero decay is legal and must not trigger state inversion.
        for h in 0..heads {
            let cell = 7 * heads + h;
            data[3][cell * 32..(cell + 1) * 32].fill(0.0);
        }
        let mut valid = vec![0.0; batch * time];
        let mut reset = vec![0.0; batch * time];
        for (b, lengths) in [vec![1, 2, 17, 7], vec![3, 16, 1, 13]].iter().enumerate() {
            let mut first = 0;
            for &length in lengths {
                reset[b * time + first] = 1.0;
                valid[b * time + first..b * time + first + length].fill(1.0);
                first += length;
            }
        }
        // Invalid reset is ignored, even between active tokens of one document.
        valid[time + 8] = 0.0;
        reset[time + 8] = 1.0;
        // Invalid source payloads must never be read by recurrence or VJP.
        for (position, &active) in valid.iter().enumerate() {
            if active != 0.0 { continue; }
            for h in 0..heads {
                let cell = position * heads + h;
                for g in 0..6 {
                    data[g][cell * WIDTHS[g]..(cell + 1) * WIDTHS[g]].fill(f32::NAN);
                }
            }
        }
        Self {
            batch, time, heads, data, valid, reset,
            hidden_adjoint: (0..cells * 64).map(|i| ((i * 7 + 3) as f32 * 0.051).cos()).collect(),
            surprise_adjoint: (0..cells).map(|i| ((i * 11 + 5) as f32 * 0.071).sin()).collect(),
        }
    }

    fn tiny_and_zero() -> Self {
        let time = 5;
        let mut data: [Vec<f32>; 6] = std::array::from_fn(|g| {
            let value = match g { 0 => 0.13, 1 => 1e-9, 2 => 2e-9, 3 => 0.0, 4 => 0.61, _ => 0.73 };
            vec![value; time * WIDTHS[g]]
        });
        // Independent one-token documents cover nonzero tiny norms, zero key,
        // zero value, zero correction, and negative correction/abs derivative.
        data[1][32..64].fill(0.0);
        data[2][2 * 64..3 * 64].fill(0.0);
        data[5][3] = 0.0;
        data[5][4] = -0.4;
        Self {
            batch: 1, time, heads: 1, data,
            valid: vec![1.0; time], reset: vec![1.0; time],
            hidden_adjoint: vec![0.7; time * 64], surprise_adjoint: vec![1.1; time],
        }
    }

    fn tokens(&self, b: usize, h: usize) -> Vec<Token> {
        (0..self.time).map(|t| {
            let cell = (b * self.time + t) * self.heads + h;
            let field = |g: usize| self.data[g][cell * WIDTHS[g]..(cell + 1) * WIDTHS[g]]
                .iter().map(|&value| f64::from(value)).collect();
            Token { q: field(0), k: field(1), v: field(2), alpha: field(3), erase: field(4), write: field(5) }
        }).collect()
    }
}

struct Expected {
    hidden: Vec<f64>,
    surprise: Vec<f64>,
    gradients: [Vec<f64>; 6],
}

fn expected(fixture: &Fixture, hidden_weight: f64, score_weight: f64) -> Expected {
    let cells = fixture.batch * fixture.time * fixture.heads;
    let mut result = Expected {
        hidden: vec![0.0; cells * 64], surprise: vec![0.0; cells],
        gradients: std::array::from_fn(|g| vec![0.0; cells * WIDTHS[g]]),
    };
    for b in 0..fixture.batch {
        let row = b * fixture.time..(b + 1) * fixture.time;
        let valid: Vec<bool> = fixture.valid[row.clone()].iter().map(|&v| v != 0.0).collect();
        let reset: Vec<bool> = fixture.reset[row].iter().map(|&v| v != 0.0).collect();
        for h in 0..fixture.heads {
            let tokens = fixture.tokens(b, h);
            let cell = |t: usize| (b * fixture.time + t) * fixture.heads + h;
            let dy: Vec<Vec<f64>> = (0..fixture.time).map(|t| {
                fixture.hidden_adjoint[cell(t) * 64..(cell(t) + 1) * 64]
                    .iter().map(|&value| f64::from(value) * hidden_weight).collect()
            }).collect();
            let ds: Vec<f64> = (0..fixture.time).map(|t| f64::from(fixture.surprise_adjoint[cell(t)]) * score_weight).collect();
            let forward = reference::scan(&tokens, &valid, &reset);
            let backward = reference::backward(&tokens, &valid, &reset, &dy, &ds);
            for t in 0..fixture.time {
                let c = cell(t);
                result.hidden[c * 64..(c + 1) * 64].copy_from_slice(&forward.hidden[t]);
                result.surprise[c] = forward.surprise[t];
                for (g, field) in backward[t].fields().into_iter().enumerate() {
                    result.gradients[g][c * WIDTHS[g]..(c + 1) * WIDTHS[g]].copy_from_slice(field);
                }
            }
        }
    }
    result
}

fn input(fixture: &Fixture, group: usize, strided: bool, device: &Device) -> Tensor<4> {
    let (b, t, h, w) = (fixture.batch, fixture.time, fixture.heads, WIDTHS[group]);
    if !strided {
        return Tensor::from_data(TensorData::new(fixture.data[group].clone(), [b, t, h, w]), device).require_grad();
    }
    let mut transposed = vec![0.0; b * t * h * w];
    for row in 0..b { for head in 0..h { for token in 0..t {
        let source = ((row * t + token) * h + head) * w;
        let target = ((row * h + head) * t + token) * w;
        transposed[target..target + w].copy_from_slice(&fixture.data[group][source..source + w]);
    }}}
    Tensor::<4>::from_data(TensorData::new(transposed, [b, h, t, w]), device)
        .swap_dims(1, 2).require_grad()
}

fn mask(values: &[f32], batch: usize, time: usize, strided: bool, device: &Device) -> Tensor<2> {
    if !strided {
        return Tensor::from_data(TensorData::new(values.to_vec(), [batch, time]), device);
    }
    let mut transposed = vec![0.0; batch * time];
    for b in 0..batch { for t in 0..time { transposed[t * batch + b] = values[b * time + t]; }}
    Tensor::<2>::from_data(TensorData::new(transposed, [time, batch]), device).swap_dims(0, 1)
}

fn compare(name: &str, actual: &[f32], expected: &[f64], relative: f64, absolute_floor: f64) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let rms = (expected.iter().map(|value| value * value).sum::<f64>() / expected.len() as f64).sqrt();
    let absolute = absolute_floor.max(rms * 2e-5);
    for (index, (&value, &want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(value) - want).abs();
        assert!(value.is_finite() && error <= absolute + relative * want.abs(),
            "{name}[{index}] = {value:.12e}, reference {want:.12e}, error {error:.3e}, tolerance {:.3e}",
            absolute + relative * want.abs());
    }
}

fn check_backend(
    fixture: &Fixture, device: &Device, tile: usize, strided: bool,
    hidden_weight: f64, score_weight: f64, tiny: bool,
) {
    let inputs: [Tensor<4>; 6] = std::array::from_fn(|g| input(fixture, g, strided, device));
    let output = scan(
        inputs[0].clone(), inputs[1].clone(), inputs[2].clone(), inputs[3].clone(),
        inputs[4].clone(), inputs[5].clone(),
        mask(&fixture.valid, fixture.batch, fixture.time, strided, device),
        mask(&fixture.reset, fixture.batch, fixture.time, strided, device), tile,
    );
    let actual_hidden = output.hidden.clone().into_data().try_to_vec::<f32>().unwrap();
    let actual_score = output.surprise.clone().into_data().try_to_vec::<f32>().unwrap();
    let dy = Tensor::<4>::from_data(TensorData::new(fixture.hidden_adjoint.clone(),
        [fixture.batch, fixture.time, fixture.heads, 64]), device) * hidden_weight;
    let ds = Tensor::<4>::from_data(TensorData::new(fixture.surprise_adjoint.clone(),
        [fixture.batch, fixture.time, fixture.heads, 1]), device) * score_weight;
    // Do not merely multiply an unused output by zero: exercise surprise-only
    // and hidden-only slice VJPs as well as actual accumulation of both slices.
    let loss = if hidden_weight == 0.0 {
        (output.surprise * ds).sum()
    } else if score_weight == 0.0 {
        (output.hidden * dy).sum()
    } else {
        (output.hidden * dy).sum() + (output.surprise * ds).sum()
    };
    let grads = loss.backward();
    let actual_gradients: [Vec<f32>; 6] = std::array::from_fn(|g| {
        inputs[g].grad(&grads).expect("all six scan inputs receive a VJP")
            .into_data().try_to_vec::<f32>().unwrap()
    });
    let want = expected(fixture, hidden_weight, score_weight);
    let floor = if tiny { 1e-25 } else { 2e-7 };
    compare("hidden", &actual_hidden, &want.hidden, 2e-4, floor);
    compare("surprise", &actual_score, &want.surprise, 2e-4, floor);
    for g in 0..6 {
        compare(GROUPS[g], &actual_gradients[g], &want.gradients[g], 4e-4, floor);
    }
    for b in 0..fixture.batch { for t in 0..fixture.time {
        if fixture.valid[b * fixture.time + t] != 0.0 { continue; }
        for h in 0..fixture.heads {
            let cell = (b * fixture.time + t) * fixture.heads + h;
            assert!(actual_hidden[cell * 64..(cell + 1) * 64].iter().all(|&v| v == 0.0), "padding hidden");
            assert_eq!(actual_score[cell], 0.0, "padding surprise");
            for g in 0..6 {
                assert!(actual_gradients[g][cell * WIDTHS[g]..(cell + 1) * WIDTHS[g]].iter().all(|&v| v == 0.0),
                    "padding gradient {}", GROUPS[g]);
            }
        }
    }}
    if !tiny && hidden_weight != 0.0 && score_weight != 0.0 {
        for g in 0..6 {
            assert!(want.gradients[g].iter().any(|value| value.abs() > 1e-5), "degenerate {} VJP fixture", GROUPS[g]);
        }
    }
}

#[test]
fn kron_scan_cpu_packed_resets_partial_tiles_all_six_vjps() {
    let device = Device::ndarray().autodiff();
    let fixture = Fixture::packed();
    for tile in [1, 7, 16] {
        check_backend(&fixture, &device, tile, tile == 7, 0.8, -0.4, false);
    }
}

#[test]
fn kron_scan_cpu_hidden_only_and_surprise_only_vjps() {
    let device = Device::ndarray().autodiff();
    let fixture = Fixture::packed();
    check_backend(&fixture, &device, 16, false, 1.0, 0.0, false);
    check_backend(&fixture, &device, 16, true, 0.0, 1.0, false);
}

#[test]
fn kron_scan_cpu_tiny_norms_zero_norms_and_abs_subgradients() {
    check_backend(&Fixture::tiny_and_zero(), &Device::ndarray().autodiff(), 3, true, 0.7, 1.1, true);
}

#[test]
#[ignore = "GPU numerical gate; requires DRE_TEST_GPU=1"]
fn kron_scan_gpu_packed_resets_partial_tiles_all_six_vjps() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let fixture = Fixture::packed();
    for tile in [1, 7, 16] {
        check_backend(&fixture, &device, tile, tile == 7, 0.8, -0.4, false);
    }
}

#[test]
#[ignore = "GPU numerical gate; requires DRE_TEST_GPU=1"]
fn kron_scan_gpu_surprise_only_and_tiny_norm_vjps() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    check_backend(&Fixture::packed(), &device, 16, true, 0.0, 1.0, false);
    check_backend(&Fixture::tiny_and_zero(), &device, 3, false, 0.7, 1.1, true);
}

fn reference_fixture() -> Vec<Token> {
    (0..7).map(|t| {
        let values = |n: usize, phase: usize, center: f64, scale: f64| {
            (0..n).map(|i| center + ((t * 13 + i * 7 + phase) as f64 * 0.17).sin() * scale).collect()
        };
        Token {
            q: values(3, 1, 0.0, 0.4), k: values(3, 2, 0.0, 0.3),
            v: values(2, 3, 0.0, 0.5), alpha: values(3, 4, 0.8, 0.1),
            erase: values(1, 5, 0.6, 0.1), write: values(1, 6, 0.5, 0.2),
        }
    }).collect()
}

#[test]
fn kron_reference_all_six_vjps_match_independent_finite_differences() {
    let tokens = reference_fixture();
    let valid = [true, true, false, true, true, true, false];
    let reset = [true, false, true, true, false, true, true];
    let dy: Vec<Vec<f64>> = (0..tokens.len()).map(|t| vec![(t as f64 * 0.7).cos(), (t as f64 * 0.3).sin()]).collect();
    let ds: Vec<f64> = (0..tokens.len()).map(|t| (t as f64 * 0.9 + 0.2).cos()).collect();
    let objective = |tokens: &[Token]| {
        let result = reference::scan(tokens, &valid, &reset);
        result.hidden.iter().zip(&dy).map(|(y, g)| y.iter().zip(g).map(|(a, b)| a * b).sum::<f64>()).sum::<f64>()
            + result.surprise.iter().zip(&ds).map(|(a, b)| a * b).sum::<f64>()
    };
    let analytic = reference::backward(&tokens, &valid, &reset, &dy, &ds);
    for t in 0..tokens.len() {
        for g in 0..6 {
            for i in 0..tokens[t].fields()[g].len() {
                let mut plus = tokens.clone();
                let mut minus = tokens.clone();
                let epsilon = 1e-6;
                plus[t].field_mut(g)[i] += epsilon;
                minus[t].field_mut(g)[i] -= epsilon;
                let numerical = (objective(&plus) - objective(&minus)) / (2.0 * epsilon);
                let want = analytic[t].fields()[g][i];
                assert!((numerical - want).abs() <= 2e-9 + 2e-6 * want.abs(),
                    "reference t{t} {}[{i}]: analytic {want}, finite difference {numerical}", GROUPS[g]);
            }
        }
    }
}

#[test]
fn kron_reference_eq10_correction_query_scale_and_active_surprise() {
    let token = Token {
        q: vec![1.0, 0.0], k: vec![1.0, 0.0], v: vec![1.0],
        alpha: vec![0.5, 0.5], erase: vec![0.8], write: vec![0.6],
    };
    let result = reference::scan(&[token.clone(), token], &[true, true], &[true, false]);
    // S1=.6; decay(S1)=.3; correction=.6-.8*.3=.36; S2=.66.
    assert!((result.hidden[0][0] - 0.6 / 2.0f64.sqrt()).abs() < 1e-14);
    assert!((result.hidden[1][0] - 0.66 / 2.0f64.sqrt()).abs() < 1e-14);
    assert!((result.surprise[1] - 0.36).abs() < 1e-14);
}

#[test]
fn kron_reference_packing_offset_invalid_resets_and_directional_order() {
    let tokens = reference_fixture();
    let forward = reference::scan(&tokens[0..3], &[true; 3], &[true, false, false]);
    let mut reversed = tokens[0..3].to_vec();
    reversed.reverse();
    let backward = reference::scan(&reversed, &[true; 3], &[true, false, false]);
    let packed = reference::scan(&tokens, &[true, true, true, false, true, true, true],
        &[true, false, false, true, true, false, false]);
    for t in 0..3 { assert_eq!(forward.hidden[t], packed.hidden[t]); }
    let separate_tail = reference::scan(&tokens[4..7], &[true; 3], &[true, false, false]);
    for t in 0..3 { assert_eq!(separate_tail.hidden[t], packed.hidden[t + 4]); }
    let mut shifted = vec![tokens[6].clone(), tokens[5].clone()];
    shifted.extend_from_slice(&tokens[0..3]);
    let offset = reference::scan(&shifted, &[true; 5], &[true, false, true, false, false]);
    for t in 0..3 { assert_eq!(forward.hidden[t], offset.hidden[t + 2]); }
    // Directional order is supplied by the layer; the two states must not be shared.
    assert!(forward.hidden[0].iter().zip(&backward.hidden[2]).any(|(a, b)| (a - b).abs() > 1e-6));
    let frozen = reference::scan(&tokens[0..3], &[true, false, true], &[true, true, false]);
    let skipped = reference::scan(&[tokens[0].clone(), tokens[2].clone()], &[true; 2], &[true, false]);
    assert_eq!(frozen.hidden[2], skipped.hidden[1]);
}

/// The scan's hidden values, surprises and six VJPs on `device` for packed documents of
/// `lengths` per row (`[B,T,H]`, tile `tile`).
fn scan_buffers(device: &Device, lengths: &[Vec<usize>], [batch, time, heads]: [usize; 3], tile: usize) -> Vec<Vec<f32>> {
    let cells = batch * time * heads;
    let inputs: [Tensor<4>; 6] = std::array::from_fn(|group| {
        let data = (0..cells * WIDTHS[group]).map(|index| {
            let signal = ((index * 13 + group * 29 + 1) as f32 * 0.037).sin();
            match group { 3 => 0.86 + signal * 0.06, 4 => 0.51 + signal * 0.11, 5 => 0.64 + signal * 0.12, _ => signal * 0.15 }
        }).collect::<Vec<_>>();
        Tensor::<4>::from_data(TensorData::new(data, [batch, time, heads, WIDTHS[group]]), device).require_grad()
    });
    let (mut valid, mut reset) = (vec![0.0f32; batch * time], vec![0.0f32; batch * time]);
    for (b, row) in lengths.iter().enumerate() {
        let mut first = 0;
        for &length in row {
            reset[b * time + first] = 1.0;
            valid[b * time + first..b * time + first + length].fill(1.0);
            first += length;
        }
    }
    let mask = |data: Vec<f32>| Tensor::<2>::from_data(TensorData::new(data, [batch, time]), device);
    let output = scan(inputs[0].clone(), inputs[1].clone(), inputs[2].clone(), inputs[3].clone(),
        inputs[4].clone(), inputs[5].clone(), mask(valid), mask(reset), tile);
    let adjoint = |width: usize, salt: usize| Tensor::<4>::from_data(TensorData::new((0..cells * width)
        .map(|i| ((i * 7 + salt) as f32 * 0.021).cos()).collect::<Vec<_>>(), [batch, time, heads, width]), device);
    let grads = ((output.hidden.clone() * adjoint(64, 3)).sum() + (output.surprise.clone() * adjoint(1, 5)).sum()).backward();
    let mut buffers = vec![output.hidden.into_data().to_vec::<f32>().unwrap(), output.surprise.into_data().to_vec::<f32>().unwrap()];
    buffers.extend(inputs.iter().map(|input| input.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap()));
    buffers
}

/// Every buffer the scan writes by flat index has a power-of-two row width (32, 64 or 1), so
/// CUDA's pitched allocation never pads it. Hidden values, surprises and all six VJPs must agree
/// with the NdArray implementation on 3 heads with odd lengths and on the model's shape: 4 rows
/// of 512 tokens with 4 packed documents each, 4 heads, tile 16.
#[test]
#[ignore = "GPU numerical gate; requires DRE_TEST_GPU=1"]
fn kron_scan_gpu_matches_cpu_on_odd_and_model_shapes() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let names = ["hidden", "surprise", "dq", "dk", "dv", "dalpha", "derase", "dwrite"];
    let mut failures = Vec::new();
    for (shape, lengths, dims, tile) in [
        ("odd", vec![vec![5, 17, 9], vec![37], vec![1, 30]], [3, 37, 3], 7),
        ("model", vec![vec![300, 120, 50, 35], vec![128, 384], vec![197, 270, 10, 31], vec![64, 66, 260, 121]], [4, 512, 4], 16),
    ] {
        let gpu = scan_buffers(&dre_core::gpu_device().autodiff(), &lengths, dims, tile);
        let cpu = scan_buffers(&Device::ndarray().autodiff(), &lengths, dims, tile);
        for ((name, actual), expected) in names.iter().zip(&gpu).zip(&cpu) {
            let rms = (expected.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / expected.len() as f64).sqrt();
            let (mut largest, mut wrong) = (0.0f64, 0usize);
            for (&a, &e) in actual.iter().zip(expected) {
                let error = (f64::from(a) - f64::from(e)).abs();
                largest = largest.max(if a.is_finite() { error } else { f64::INFINITY });
                wrong += usize::from(!a.is_finite() || error > (2e-7f64).max(rms * 2e-5) + 4e-4 * f64::from(e).abs());
            }
            eprintln!("{}", format_args!("{{\"kind\":\"kron_gpu_vs_cpu\",\"shape\":\"{shape}\",\"buffer\":\"{name}\",\"entries\":{},\"max_abs_error\":{largest:e},\"wrong\":{wrong}}}", actual.len()));
            if wrong > 0 { failures.push(format!("{shape} {name}: {wrong} of {} wrong, max error {largest:e}", actual.len())); }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn wave5c_kron_shared_keys_and_all_vjps_cube_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
    check_backend(&Fixture::packed(), &Device::new(cpu).autodiff(), 7, true, 0.8, -0.4, false);
}
