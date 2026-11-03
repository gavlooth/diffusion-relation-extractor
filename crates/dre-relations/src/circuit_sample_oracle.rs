//! Host-only mathematical oracle for explicit CPU-oracle sampling fixtures.
//! Production GPU decisions never enter this module.
use super::*;
use burn::tensor::TensorData;

#[derive(Clone)]
struct HostLeaf {
    table: Vec<f32>, table_shape: [usize; 3],
    potential: Vec<f32>, shape: [usize; 3],
    evidence: Option<(Vec<f32>, [usize; 3])>,
    coordinates: Vec<i32>, coordinate_shape: [usize; 3],
}
fn floats(value: &Tensor<3>) -> Vec<f32> { value.to_data().try_to_vec_as::<f32>().unwrap() }
fn ints(value: &Tensor<3, Int>) -> Vec<i32> { value.to_data().try_to_vec_as::<i32>().unwrap() }
fn offset(shape: [usize; 3], coordinates: [usize; 3]) -> usize {
    coordinates.into_iter().zip(shape).fold(0, |at, (coordinate, extent)| at * extent + if extent == 1 { 0 } else { coordinate })
}
fn pair_sum(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    fn two_sum(a: f32, b: f32) -> [f32; 2] {
        let high = a + b;
        let low = if high.is_finite() { let virtual_b = high - a; (a - (high - virtual_b)) + (b - virtual_b) } else { 0.0 };
        [high, low]
    }
    let [high, error] = two_sum(a[0], b[0]);
    two_sum(high, error + (a[1] + b[1]))
}
impl HostLeaf {
    fn new(draw: &LeafDraw) -> Self {
        Self { table: floats(&draw.table), table_shape: draw.table.dims(),
            potential: floats(&draw.potential), shape: draw.potential.dims(),
            evidence: draw.evidence.as_ref().map(|x| (floats(x), x.dims())),
            coordinates: ints(&draw.coordinates), coordinate_shape: draw.coordinates.dims() }
    }
    fn coordinate(&self, b: usize, q: usize, c: usize) -> i32 {
        self.coordinates[offset(self.coordinate_shape, [b, q, c])]
    }
    fn score(&self, b: usize, q: usize, c: usize, k: usize) -> [f32; 2] {
        let p = self.potential[offset(self.shape, [b, q, c])];
        let t = self.table[offset(self.table_shape, [b, c, k])];
        let score = pair_sum([p, 0.0], [t, 0.0]);
        self.evidence.as_ref().map_or(score, |(e, shape)| pair_sum(score, [e[offset(*shape, [b, q, c])], 0.0]))
    }
}

pub(super) fn leaf_oracle(draw: LeafDraw, alternate: Option<(LeafDraw, Tensor<3, Bool>)>,
    state: Tensor<3, Int>, uniform: Tensor<3>, queries: usize,
    supplied: Option<(Tensor<3, Bool>, Tensor<3, Int>)>,
    relation: Option<(crate::circuit_log::LogValue<3>, usize, bool)>)
    -> (Tensor<3, Int>, Tensor<3, Bool>, Tensor<3>) {
    let device = draw.potential.device();
    let source = HostLeaf::new(&draw);
    let other = alternate.as_ref().map(|(draw, positive)| (HostLeaf::new(draw),
        positive.to_data().try_to_vec_as::<bool>().unwrap(), positive.dims()));
    let supplied = supplied.map(|(known, values)| (known.to_data().try_to_vec_as::<bool>().unwrap(), known.dims(), ints(&values), values.dims()));
    let relation = relation.map(|(bias, nr, only)| (floats(&bias.high), bias.high.dims(), floats(&bias.low), bias.low.dims(), nr as i32, only));
    let [rows, samples, _] = state.dims();
    let states = ints(&state);
    let uniforms = floats(&uniform);
    let mut choices = Vec::with_capacity(rows * samples);
    let mut validity = Vec::with_capacity(rows * samples);
    let mut stats = Vec::with_capacity(rows * samples * 2);
    for row in 0..rows { for sample in 0..samples {
        let slot = row * samples + sample;
        let b = row / queries; let q = row % queries;
        let active = other.as_ref().map_or(&source, |(other, positive, shape)|
            if positive[offset(*shape, [row, sample, 0])] { &source } else { other });
        let scores: Vec<_> = (0..source.shape[2]).map(|c| {
            let coordinate = source.coordinate(b, q, c);
            let mut score = active.score(b, q, c, states[slot] as usize);
            if let Some((known, ks, values, vs)) = &supplied {
                if known[offset(*ks, [b, q, 0])] && coordinate != values[offset(*vs, [b, q, 0])] { score = [f32::NEG_INFINITY, 0.0]; }
            }
            if let Some((high, hs, low, ls, nr, only)) = &relation {
                let branch = usize::from(coordinate != *nr);
                score = pair_sum(score, [high[offset(*hs, [row, sample, branch])], low[offset(*ls, [row, sample, branch])]]);
                if *only && coordinate == *nr { score = [f32::NEG_INFINITY, 0.0]; }
            }
            score
        }).collect();
        let high = scores.iter().map(|x| x[0]).fold(f32::NEG_INFINITY, |a, b| if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) });
        let low = scores.iter().filter(|x| x[0] == high).map(|x| x[1]).fold(f32::NEG_INFINITY, |a, b| if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) });
        let absent = high == f32::NEG_INFINITY;
        let total = if absent { [f32::NEG_INFINITY, 0.0] } else {
            let sum = scores.iter().fold(0.0f32, |sum, x| sum + ((x[0] - high) + (x[1] - low)).exp());
            pair_sum([high, low], [sum.ln(), 0.0])
        };
        stats.extend(total);
        let u = uniforms[slot]; let mut cdf = 0.0f32; let mut choice = 0; let mut supported = false;
        for (c, score) in scores.into_iter().enumerate() {
            let normalized = pair_sum(score, [-total[0], -total[1]]);
            let p = if absent { 0.0 } else { (normalized[0] + normalized[1]).exp() };
            cdf += p;
            if p > 0.0 { supported = true; choice = c as i32; if cdf > u { break; } }
        }
        choices.push(choice); validity.push(supported && u >= 0.0 && u < 1.0);
    }}
    (Tensor::from_data(TensorData::new(choices, [rows, samples, 1]), &device),
        Tensor::from_data(TensorData::new(validity, [rows, samples, 1]), &device),
        Tensor::from_data(TensorData::new(stats, [rows, samples, 2]), &device))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use crate::circuit_log::LogValue;

    fn tensor(values: Vec<f32>, shape: [usize; 3], device: &Device) -> Tensor<3> {
        Tensor::from_data(TensorData::new(values, shape), device)
    }
    fn integer(values: Vec<i32>, shape: [usize; 3], device: &Device) -> Tensor<3, Int> {
        Tensor::from_data(TensorData::new(values, shape), device)
    }
    fn boolean(values: Vec<bool>, shape: [usize; 3], device: &Device) -> Tensor<3, Bool> {
        Tensor::from_data(TensorData::new(values, shape), device)
    }
    // Poison physical padding, then present a non-contiguous logical tensor.
    // This catches class/state/source stride mistakes, including the last NONE.
    fn strided(values: Vec<f32>, shape: [usize; 3], device: &Device) -> Tensor<3> {
        let [b, q, c] = shape;
        let mut backing = vec![f32::NAN; c * (q + 1) * b];
        for row in 0..b { for query in 0..q { for class in 0..c {
            backing[(class * (q + 1) + query) * b + row] = values[(row * q + query) * c + class];
        }}}
        tensor(backing, [c, q + 1, b], device).swap_dims(0, 2).slice([0..b, 0..q])
    }
    fn logsumexp64(scores: &[[f32; 2]]) -> f64 {
        let maximum = scores.iter().map(|x| x[0] as f64 + x[1] as f64).fold(f64::NEG_INFINITY, f64::max);
        if maximum == f64::NEG_INFINITY { return maximum; }
        maximum + scores.iter().map(|x| ((x[0] as f64 + x[1] as f64) - maximum).exp()).sum::<f64>().ln()
    }

    fn full_geometry_case(device: &Device) {
        let (batch, queries, samples, states) = (2, 3, 16, 64);
        let rows = batch * queries;
        for classes in [513, 942] { for layout in 0..3 { for branched in [false, true] {
            let owners = if layout == 2 { 1 } else { batch };
            let raw_table = (0..owners * classes * states).map(|i|
                ((i * 17 + i / states * 7) % 53) as f32 / 13.0 - 2.0).collect::<Vec<_>>();
            let table = if layout == 1 { strided(raw_table.clone(), [owners, classes, states], device) }
                else { tensor(raw_table.clone(), [owners, classes, states], device) };
            // Cancel the enormous common scale only through compensated pairs.
            let potential = vec![1.0e8f32; batch * queries * classes];
            let potential = if layout == 1 { strided(potential, [batch, queries, classes], device) }
                else { tensor(potential, [batch, queries, classes], device) };
            let evidence = (0..classes).map(|c| if c % 11 == 0 { f32::NEG_INFINITY } else { -1.0e8 }).collect::<Vec<_>>();
            let evidence = if layout == 1 { strided(evidence.repeat(batch * queries), [batch, queries, classes], device) }
                else { tensor(evidence, [1, 1, classes], device).expand([batch, queries, classes]) };
            let coordinates = integer((0..classes as i32).rev().collect(), [1, 1, classes], device);
            let draw = LeafDraw { table, potential, evidence: Some(evidence), coordinates };
            let alternate = branched.then(|| {
                let other = LeafDraw { table: tensor(raw_table.into_iter().map(|x| -x).collect(), [owners, classes, states], device),
                    potential: draw.potential.clone(), evidence: if layout == 2 { None } else { draw.evidence.clone() },
                    coordinates: draw.coordinates.clone() };
                (other, boolean((0..rows * samples).map(|i| i % 2 == 0).collect(), [rows, samples, 1], device))
            });
            let selected = integer((0..rows * samples).map(|i| (i * 7 % states) as i32).collect(), [rows, samples, 1], device);
            // q0 is free; q1 is known but legal; q2 is known outside support.
            let known = boolean((0..rows).map(|row| row % queries != 0).collect(), [batch, queries, 1], device);
            let values = integer((0..rows).map(|row| match row % queries {
                0 => i32::MIN, 1 => 1, _ => classes as i32 + 5 }).collect(), [batch, queries, 1], device);
            let uniform = strided((0..rows * samples).map(|i| (i % samples) as f32 / samples as f32 + 0.017).collect(),
                [rows, samples, 1], device);
            let (choice, valid, stats) = leaf_with_stats(draw.clone(), alternate.clone(), selected.clone(), uniform.clone(),
                queries, Some((known.clone(), values.clone())), None);
            let actual = ints(&choice);
            let valid = valid.to_data().try_to_vec_as::<bool>().unwrap();
            let stats = floats(&stats);
            let source = HostLeaf::new(&draw);
            let other = alternate.as_ref().map(|(other, _)| HostLeaf::new(other));
            let selected = ints(&selected);
            let uniforms = floats(&uniform);
            for row in 0..rows { for sample in 0..samples {
                let slot = row * samples + sample;
                let b = row / queries; let q = row % queries;
                let active = if branched && slot % 2 == 1 { other.as_ref().unwrap() } else { &source };
                let scores: Vec<_> = (0..classes).map(|c| {
                    if q != 0 && (q == 2 || source.coordinate(b, q, c) != 1) { [f32::NEG_INFINITY, 0.0] }
                    else { active.score(b, q, c, selected[slot] as usize) }
                }).collect();
                let expected_total = logsumexp64(&scores);
                let total = [stats[slot * 2], stats[slot * 2 + 1]];
                if q == 2 {
                    assert_eq!(total, [f32::NEG_INFINITY, 0.0]);
                    assert_eq!(actual[slot], 0); assert!(!valid[slot]);
                    continue;
                }
                assert!(valid[slot], "classes={classes}, layout={layout}, row={row}, sample={sample}");
                assert!(((total[0] as f64 + total[1] as f64) - expected_total).abs() < 2.0e-5,
                    "normalizer: classes={classes}, layout={layout}, total={total:?}, expected={expected_total}");
                let exact_probability: Vec<_> = scores.iter().map(|score| ((score[0] as f64 + score[1] as f64) - expected_total).exp()).collect();
                let mut cumulative = 0.0f64; let mut expected = 0usize; let mut distance = f64::INFINITY;
                let u = uniforms[slot] as f64;
                for (c, &p) in exact_probability.iter().enumerate() {
                    // Reconstruct the returned FP32 normalizer's class masses
                    // independently and check its probability error as well.
                    let normalized = pair_sum(scores[c], [-total[0], -total[1]]);
                    let direct_p = (normalized[0] + normalized[1]).exp() as f64;
                    assert!((direct_p - p).abs() < 2.0e-5);
                    cumulative += p;
                    distance = distance.min((cumulative - u).abs());
                    if p > 0.0 && cumulative <= u { expected = c; }
                    if p > 0.0 && cumulative > u { expected = c; break; }
                }
                if distance > 2.0e-5 { assert_eq!(actual[slot] as usize, expected, "draw away from rounding boundary"); }
                let chosen = actual[slot] as usize;
                assert!(scores[chosen][0].is_finite(), "selected a masked class");
                if q == 1 { assert_eq!(source.coordinate(b, q, chosen), 1); }
            }}
        }}}
    }

    fn exact_boundary_and_branch_case(device: &Device) {
        let classes = 513;
        let draw = LeafDraw { table: Tensor::zeros([1, classes, 2], device),
            potential: tensor((0..classes).map(|c| if c == 0 || c == classes - 1 { 0.0 } else { f32::NEG_INFINITY }).collect(),
                [1, 1, classes], device), evidence: None,
            coordinates: integer((0..classes as i32).collect(), [1, 1, classes], device) };
        let below = f32::from_bits(0.5f32.to_bits() - 1);
        let above = f32::from_bits(0.5f32.to_bits() + 1);
        let uniforms = vec![0.0, below, 0.5, above, 0.999, 1.0, -0.1, f32::NAN,
            f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::from_bits(1), 0.25, 0.75, 0.5, 0.99];
        let state = Tensor::<3, Int>::zeros([1, 16, 1], device);
        let uniform = tensor(uniforms.clone(), [1, 16, 1], device);
        let (choice, valid, stats) = leaf_with_stats(draw.clone(), None, state.clone(), uniform.clone(), 1, None, None);
        let choices = ints(&choice); let validity = valid.to_data().try_to_vec_as::<bool>().unwrap();
        let stats = floats(&stats);
        // log(2) -> exp(-log(2)) is exactly 0.5 in the production FP32 path.
        for (i, &u) in uniforms.iter().enumerate() {
            assert_eq!(choices[i], if 0.5 > u { 0 } else { (classes - 1) as i32 }, "strict CDF / last-positive fallback: u={u:?}");
            assert_eq!(validity[i], u >= 0.0 && u < 1.0);
            assert!(((stats[2 * i] as f64 + stats[2 * i + 1] as f64) - 2.0f64.ln()).abs() < 2.0e-7);
        }
        // Relation bias is added AFTER supplied masking. The no-relation
        // coordinate need not be zero. Positive-only excludes it completely.
        let nr = classes - 1;
        let bias = LogValue::new(tensor(vec![1.0e8, 1.0e8], [1, 1, 2], device),
            tensor(vec![-0.7, 0.3], [1, 1, 2], device));
        for positive_only in [false, true] {
            let (choice, valid, stats) = leaf_with_stats(draw.clone(), None, state.clone(), uniform.clone(), 1, None,
                Some((bias.clone(), nr, positive_only)));
            let expected = leaf_oracle(draw.clone(), None, state.clone(), uniform.clone(), 1, None,
                Some((bias.clone(), nr, positive_only)));
            assert_eq!(ints(&choice), ints(&expected.0));
            assert_eq!(valid.to_data().try_to_vec_as::<bool>().unwrap(), expected.1.to_data().try_to_vec_as::<bool>().unwrap());
            for (actual, expected) in floats(&stats).chunks_exact(2).zip(floats(&expected.2).chunks_exact(2)) {
                assert!(((actual[0] as f64 + actual[1] as f64) - (expected[0] as f64 + expected[1] as f64)).abs() < 2.0e-5);
            }
        }
        let masked = Some((boolean(vec![true], [1, 1, 1], device), integer(vec![nr as i32], [1, 1, 1], device)));
        let (choice, valid, stats) = leaf_with_stats(draw.clone(), None, state.clone(), uniform, 1, masked,
            Some((bias, nr, true)));
        assert_eq!(ints(&choice), vec![0; 16]);
        assert!(valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x| !*x));
        assert!(floats(&stats).chunks_exact(2).all(|x| x == [f32::NEG_INFINITY, 0.0]));
        // Every coordinate, including the final NONE, remains selectable.
        for c in [0, 1, 255, classes - 1] {
            let supported = LeafDraw { potential: Tensor::zeros([1, 1, classes], device), ..draw.clone() };
            let (choice, valid) = leaf(supported, None, state.clone(), Tensor::full([1, 16, 1], 0.7, device), 1,
                Some((boolean(vec![true], [1, 1, 1], device), integer(vec![c as i32], [1, 1, 1], device))), None);
            assert_eq!(ints(&choice), vec![c as i32; 16]);
            assert!(valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x| *x));
        }
        let impossible = LeafDraw { potential: Tensor::full([1, 1, classes], f32::NEG_INFINITY, device), ..draw.clone() };
        let (choice, valid, stats) = leaf_with_stats(impossible, None, state.clone(),
            Tensor::full([1, 16, 1], 0.25, device), 1, None, None);
        assert_eq!(ints(&choice), vec![0; 16]);
        assert!(valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x| !*x));
        assert!(floats(&stats).chunks_exact(2).all(|x| x == [f32::NEG_INFINITY, 0.0]));
        let tracked = LeafDraw {
            table: draw.table.clone().autodiff().require_grad(),
            potential: draw.potential.clone().autodiff().require_grad(),
            ..draw
        };
        let (choice, valid, stats) = leaf_with_stats(tracked, None, state,
            Tensor::full([1, 16, 1], 0.25, device), 1, None, None);
        assert!(!stats.is_tracked(), "sampling normalizers must never enter the model's gradient tape");
        assert_eq!(ints(&choice), vec![0; 16]);
        assert!(valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x| *x));
    }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn circuit_direct_leaf_full_geometry_normalizers_draws_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        full_geometry_case(&dre_core::gpu_device());
    }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn circuit_direct_leaf_exact_boundaries_supplied_relation_branches_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        exact_boundary_and_branch_case(&dre_core::gpu_device());
    }
}
