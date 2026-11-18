//! CPU mirror of the H049 gates G2 and G3 (experiments/tools/count-diffusion-reference.mjs):
//! the count node's joint root/count weights, event normaliser, canonical log r and
//! observed-event gradients against independent enumeration of every clean document.
use super::*;

const Q: usize = 3;
const ROOTS: usize = 2;
const EMPTY: usize = 0; // relation values: 0 = EMPTY, 1 = A, 2 = B

/// Two-root toy: positive leaves per root and slot, slot evidence per value, count law.
struct Toy {
    root: [f64; ROOTS],
    kappa: [[f64; Q + 1]; ROOTS],
    leaves: [[[f64; 2]; Q]; ROOTS],
    count_evidence: [f64; Q + 1],
    evidence: [[f64; 3]; Q],
    materialised: usize,
}
fn normalise(values: &[f64]) -> Vec<f64> { let n = log_sum_exp(values.iter().copied()); values.iter().map(|v| v - n).collect() }

impl Toy {
    fn new(materialised: usize) -> Self {
        let kappa = [normalise(&[-1.5, 0.4, 0.1, -0.9]), normalise(&[-0.6, -1.0, -0.3, 0.2])];
        let leaf = |a: f64, b: f64| { let n = normalise(&[a, b]); [n[0], n[1]] };
        Self { root: { let n = normalise(&[0.2, -0.1]); [n[0], n[1]] },
            kappa: [kappa[0].clone().try_into().unwrap(), kappa[1].clone().try_into().unwrap()],
            leaves: [[leaf(1.2, -0.2), leaf(0.4, 0.1), leaf(-0.5, 0.4)], [leaf(-0.6, 0.5), leaf(0.3, -0.2), leaf(1.1, -1.0)]],
            count_evidence: [0.3, -0.2, 0.5, -0.4],
            evidence: [[0.2, -0.3, 0.6], [-0.4, 0.1, 0.0], [0.5, -0.2, -0.7]],
            materialised }
    }
    fn inputs(&self) -> CountInputs {
        let m = self.materialised;
        CountInputs {
            root: self.root.to_vec(), kappa: self.kappa.iter().map(|r| r.to_vec()).collect(),
            count_evidence: self.count_evidence.to_vec(),
            positive: (0..m).map(|i| (0..ROOTS).map(|z| log_sum_exp([1, 2].map(|x| self.leaves[z][i][x - 1] + self.evidence[i][x]))).collect()).collect(),
            empty: (0..m).map(|i| vec![self.evidence[i][EMPTY]; ROOTS]).collect(),
        }
    }
    /// Gold factor of slot i for the allowed values: with evidence when materialised.
    fn factor(&self, i: usize, allowed: &[usize]) -> Vec<f64> {
        (0..ROOTS).map(|z| log_sum_exp(allowed.iter().map(|&x|
            self.leaves[z][i][x - 1] + if i < self.materialised { self.evidence[i][x] } else { 0.0 }))).collect()
    }
    fn event(&self, min: usize, max: usize, prefix: &[&[usize]]) -> CountEvent {
        CountEvent { min, max, prefix: prefix.iter().enumerate().map(|(i, allowed)| self.factor(i, allowed)).collect() }
    }
    /// log u(z, X) by brute force, with per-(slot, root) multipliers on positive and EMPTY factors.
    fn enumerate(&self, inputs: &CountInputs, shift: &Shift) -> Vec<(usize, Vec<usize>, [f64; ROOTS])> {
        let mut out = Vec::new();
        for count in 0..=Q { for code in 0..(1usize << count) {
            let facts: Vec<usize> = (0..count).map(|i| 1 + ((code >> i) & 1)).collect();
            let u = std::array::from_fn(|z| {
                let mut total = inputs.root[z] + inputs.kappa[z][count] + inputs.count_evidence[count];
                for (i, &x) in facts.iter().enumerate() {
                    total += self.leaves[z][i][x - 1];
                    if i < self.materialised { total += self.evidence[i][x] + shift.positive[i][z]; }
                }
                for i in count..self.materialised { total += inputs.empty[i][z] + shift.empty[i][z]; }
                total
            });
            out.push((count, facts, u));
        }}
        out
    }
}
struct Shift { positive: [[f64; ROOTS]; Q], empty: [[f64; ROOTS]; Q] }
const NO_SHIFT: Shift = Shift { positive: [[0.0; ROOTS]; Q], empty: [[0.0; ROOTS]; Q] };

fn inside(count: usize, facts: &[usize], min: usize, max: usize, prefix: &[&[usize]]) -> bool {
    count >= min && count <= max && count >= prefix.len() && prefix.iter().enumerate().all(|(i, a)| a.contains(&facts[i]))
}
fn enumerated_event(toy: &Toy, inputs: &CountInputs, shift: &Shift, min: usize, max: usize, prefix: &[&[usize]]) -> f64 {
    let rows = toy.enumerate(inputs, shift);
    log_sum_exp(rows.iter().filter(|(c, f, _)| inside(*c, f, min, max, prefix)).flat_map(|(_, _, u)| u.iter().copied()))
        - log_sum_exp(rows.iter().flat_map(|(_, _, u)| u.iter().copied()))
}

#[test]
fn count_node_matches_enumeration_cpu() {
    for materialised in [0, 2, 3] {
        let toy = Toy::new(materialised);
        let inputs = toy.inputs();
        inputs.validate().unwrap();
        let rows = toy.enumerate(&inputs, &NO_SHIFT);
        let total = log_sum_exp(rows.iter().flat_map(|(_, _, u)| u.iter().copied()));
        // Every complete document: structured joint log probability equals enumeration.
        for (count, facts, u) in &rows {
            let point: Vec<&[usize]> = facts.iter().map(std::slice::from_ref).collect();
            let structured = inputs.event_log_probability(&toy.event(*count, *count, &point));
            assert!((structured - (log_sum_exp(u.iter().copied()) - total)).abs() < 1e-12, "M={materialised} document {count} {facts:?}");
        }
        // Partial gold-prefix event (gold A on slot 0, C >= 1), exact count with an ambiguous fact,
        // and a gold prefix longer than the materialised slots.
        let cases: [(usize, usize, Vec<&[usize]>); 3] = [(1, Q, vec![&[1][..]]), (2, 2, vec![&[1][..], &[1, 2][..]]),
            (3, Q, vec![&[1][..], &[2][..], &[1][..]])];
        for (min, max, prefix) in &cases {
            let event = toy.event(*min, *max, prefix);
            let posterior = inputs.posterior(&event);
            let mass = log_sum_exp(rows.iter().filter(|(c, f, _)| inside(*c, f, *min, *max, prefix)).flat_map(|(_, _, u)| u.iter().copied()));
            assert!((inputs.event_log_probability(&event) - (mass - total)).abs() < 1e-12);
            for z in 0..ROOTS { for c in 0..=Q {
                let joint = log_sum_exp(rows.iter().filter(|(count, f, _)| *count == c && inside(c, f, *min, *max, prefix)).map(|(_, _, u)| u[z]));
                let expected = if joint == f64::NEG_INFINITY { 0.0 } else { (joint - mass).exp() };
                assert!((posterior.probability[z][c] - expected).abs() < 1e-12, "root/count weight z={z} C={c}");
            }}
            // Canonical log r(X) = log P(X | s) - log P(B | s) for every X in B.
            for (count, facts, u) in rows.iter().filter(|(c, f, _)| inside(*c, f, *min, *max, prefix)) {
                let point: Vec<&[usize]> = facts.iter().map(std::slice::from_ref).collect();
                let log_r = inputs.posterior(&toy.event(*count, *count, &point)).log_mass - posterior.log_mass;
                assert!((log_r - (log_sum_exp(u.iter().copied()) - mass)).abs() < 1e-12);
            }
            // Dropping the gold factors changes the root/count law (power of the comparison).
            let dropped = inputs.posterior(&CountEvent { min: (*min).max(prefix.len()), max: *max, prefix: Vec::new() });
            let moved = posterior.probability.iter().flatten().zip(dropped.probability.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(moved > 1e-3, "gold factors must move the root/count law");
        }
    }
}

#[test]
fn count_node_draw_inverts_the_joint_cdf_cpu() {
    let toy = Toy::new(2);
    let posterior = toy.inputs().posterior(&toy.event(1, Q, &[&[1]]));
    let draws = 40_000;
    let mut histogram = vec![vec![0usize; Q + 1]; ROOTS];
    for k in 0..draws {
        let (z, c) = posterior.draw((k as f64 + 0.5) / draws as f64).unwrap();
        histogram[z][c] += 1;
    }
    for z in 0..ROOTS { for c in 0..=Q {
        assert!((histogram[z][c] as f64 / draws as f64 - posterior.probability[z][c]).abs() < 2.0 / draws as f64);
    }}
    assert_eq!(posterior.probability[0][0], 0.0);
}

#[test]
fn count_event_gradient_matches_enumeration_and_ignores_completions_cpu() {
    let toy = Toy::new(2);
    let inputs = toy.inputs();
    let h = 1e-5;
    for (min, max, prefix) in [(1usize, Q, vec![&[1usize][..]]), (2, 2, vec![&[1][..], &[1, 2][..]])] {
        let event = toy.event(min, max, &prefix);
        let gradient = inputs.event_gradient(&event);
        let objective = |inputs: &CountInputs, shift: &Shift| -enumerated_event(&toy, inputs, shift, min, max, &prefix);
        let mut worst: f64 = 0.0;
        let mut check = |analytic: f64, plus: f64, minus: f64| worst = worst.max((analytic - (plus - minus) / (2.0 * h)).abs());
        for z in 0..ROOTS {
            let mut up = inputs.clone(); up.root[z] += h; let mut down = inputs.clone(); down.root[z] -= h;
            check(gradient.root[z], objective(&up, &NO_SHIFT), objective(&down, &NO_SHIFT));
            for c in 0..=Q {
                let mut up = inputs.clone(); up.kappa[z][c] += h; let mut down = inputs.clone(); down.kappa[z][c] -= h;
                check(gradient.kappa[z][c], objective(&up, &NO_SHIFT), objective(&down, &NO_SHIFT));
            }
            for i in 0..toy.materialised {
                let mut up = NO_SHIFT.positive; up[i][z] = h; let mut down = NO_SHIFT.positive; down[i][z] = -h;
                if i >= prefix.len() {
                    check(gradient.positive[i][z], objective(&inputs, &Shift { positive: up, empty: NO_SHIFT.empty }),
                        objective(&inputs, &Shift { positive: down, empty: NO_SHIFT.empty }));
                }
                let mut up = NO_SHIFT.empty; up[i][z] = h; let mut down = NO_SHIFT.empty; down[i][z] = -h;
                check(gradient.empty[i][z], objective(&inputs, &Shift { positive: NO_SHIFT.positive, empty: up }),
                    objective(&inputs, &Shift { positive: NO_SHIFT.positive, empty: down }));
            }
        }
        for c in 0..=Q {
            let mut up = inputs.clone(); up.count_evidence[c] += h; let mut down = inputs.clone(); down.count_evidence[c] -= h;
            check(gradient.count_evidence[c], objective(&up, &NO_SHIFT), objective(&down, &NO_SHIFT));
        }
        assert!(worst < 1e-7, "observed-event gradient differs from enumeration by {worst}");
        // The plain joint gradient into kappa depends on which legal completion was sampled;
        // the observed-event gradient is one value for the event.
        let completions: Vec<(usize, Vec<usize>)> = if min == 2 { vec![(2, vec![1, 1]), (2, vec![1, 2])] } else { vec![(1, vec![1]), (3, vec![1, 2, 1])] };
        let joint: Vec<CountGradient> = completions.iter().map(|(count, facts)| {
            let point: Vec<&[usize]> = facts.iter().map(std::slice::from_ref).collect();
            inputs.event_gradient(&toy.event(*count, *count, &point))
        }).collect();
        let dependence = joint[0].kappa.iter().flatten().zip(joint[1].kappa.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(dependence > 1e-3, "sampled targets would leak completion-specific gradient into kappa");
    }
}
