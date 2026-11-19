//! T1 and T3 (docs/soft_masked_diffusion_design.md §D5, §A1, §A2, §A6): the masked bound of a
//! joint reverse on a toy law, by host f64 enumeration of reveal patterns and reverse chains.
//! Three fields with supports 2, 3, 2; the model's reverse step reveals each hidden field with
//! probability 1/j and draws the revealed values jointly from P_θ(X | x_j).

const SUPPORTS: [usize; 3] = [2, 3, 2];
type State = [Option<usize>; 3];

fn outcomes() -> Vec<[usize; 3]> {
    (0..SUPPORTS.iter().product::<usize>()).map(|code| [code % 2, code / 2 % 3, code / 6]).collect()
}
fn law(seed: u64) -> Vec<f64> {
    let raw = outcomes().iter().enumerate().map(|(index, _)| 0.2 + ((index as u64 * 7919 + seed * 104729) % 97) as f64 / 97.0).collect::<Vec<_>>();
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|value| value / total).collect()
}

/// P_θ(X | state): the joint of `joints[k]` restricted to the outcomes agreeing with the state,
/// k = number of revealed fields. One joint for every k is an order-consistent model; different
/// joints per k are not.
struct Model { joints: Vec<Vec<f64>> }
impl Model {
    fn consistent(joint: Vec<f64>) -> Self { Self { joints: vec![joint; SUPPORTS.len() + 1] } }
    fn posterior(&self, state: &State) -> Vec<f64> {
        let joint = &self.joints[state.iter().filter(|value| value.is_some()).count()];
        let agree = |x: &[usize; 3]| (0..3).all(|f| state[f].is_none_or(|v| v == x[f]));
        let mass = outcomes().iter().zip(joint).map(|(x, p)| if agree(x) { *p } else { 0.0 }).collect::<Vec<_>>();
        let total: f64 = mass.iter().sum();
        mass.into_iter().map(|value| value / total).collect()
    }
    /// P_θ(X_R = x_R | state), summed over the outcomes (no closed-form marginal).
    fn event(&self, state: &State, fields: &[usize], x: &[usize; 3]) -> f64 {
        outcomes().iter().zip(self.posterior(state)).filter(|(y, _)| fields.iter().all(|&f| y[f] == x[f])).map(|(_, p)| p).sum()
    }
}

fn subsets(fields: &[usize]) -> Vec<Vec<usize>> {
    (0..1usize << fields.len()).map(|mask| fields.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).map(|(_, &f)| f).collect()).collect()
}
fn reveal(state: &State, fields: &[usize], x: &[usize; 3]) -> State {
    let mut next = *state;
    for &f in fields { next[f] = Some(x[f]); }
    next
}

/// E_R[-log P_θ(x_0,R | x_j)] with R ⊆ hidden fields of `masked` revealed w.p. 1/j each.
fn step_term(model: &Model, x: &[usize; 3], state: &State, masked: &[usize], j: usize) -> f64 {
    let r = 1.0 / j as f64;
    subsets(masked).iter().map(|set| {
        let weight = r.powi(set.len() as i32) * (1.0 - r).powi((masked.len() - set.len()) as i32);
        if weight == 0.0 { 0.0 } else { -weight * model.event(state, set, x).ln() }
    }).sum()
}
/// KL(q(x_{j-1} | x_j, x_0) || p_θ(x_{j-1} | x_j)) by enumerating x_{j-1} through the joint draw.
fn step_kl(model: &Model, x: &[usize; 3], state: &State, masked: &[usize], j: usize) -> f64 {
    let r = 1.0 / j as f64;let posterior = model.posterior(state);
    subsets(masked).iter().map(|set| {
        let weight = r.powi(set.len() as i32) * (1.0 - r).powi((masked.len() - set.len()) as i32);
        if weight == 0.0 { return 0.0; }
        let target = reveal(state, set, x);
        let model_mass: f64 = outcomes().iter().zip(&posterior).filter(|(y, _)| reveal(state, set, y) == target).map(|(_, p)| weight * p).sum();
        weight * (weight / model_mass).ln()
    }).sum()
}
/// Σ_j E_{x_j}[step term] for the forward process on `observed` fields (others hidden throughout).
fn bound(model: &Model, x: &[usize; 3], observed: &[usize], steps: usize, kl: bool) -> f64 {
    (1..=steps).map(|j| {
        let hidden = j as f64 / steps as f64;
        subsets(observed).iter().map(|masked| {
            let weight = hidden.powi(masked.len() as i32) * (1.0 - hidden).powi((observed.len() - masked.len()) as i32);
            if weight == 0.0 { return 0.0; }
            let shown = observed.iter().copied().filter(|f| !masked.contains(f)).collect::<Vec<_>>();
            let state = reveal(&[None; 3], &shown, x);
            weight * if kl { step_kl(model, x, &state, masked, j) } else { step_term(model, x, &state, masked, j) }
        }).sum::<f64>()
    }).sum()
}
/// The model's generated law of complete documents: K reverse calls from all hidden.
fn generated(model: &Model, steps: usize) -> Vec<f64> {
    let mut states = vec![([None; 3], 1.0)];
    for j in (1..=steps).rev() {
        let r = 1.0 / j as f64;let mut next = Vec::<(State, f64)>::new();
        for (state, mass) in states {
            let masked = (0..3).filter(|&f| state[f].is_none()).collect::<Vec<_>>();
            let posterior = model.posterior(&state);
            for set in subsets(&masked) {
                let weight = r.powi(set.len() as i32) * (1.0 - r).powi((masked.len() - set.len()) as i32);
                if weight == 0.0 { continue; }
                for (y, p) in outcomes().iter().zip(&posterior) {
                    let target = reveal(&state, &set, y);
                    match next.iter_mut().find(|(s, _)| *s == target) { Some(entry) => entry.1 += mass * weight * p, None => next.push((target, mass * weight * p)) }
                }
            }
        }
        states = next;
    }
    outcomes().iter().map(|x| states.iter().filter(|(s, _)| (0..3).all(|f| s[f] == Some(x[f]))).map(|(_, p)| p).sum()).collect()
}
fn perturbed() -> Model { Model { joints: (0..=3).map(|k| law(11 + k as u64)).collect() } }

#[test]
fn masked_bound_is_the_exact_step_kl_and_tight_for_an_order_consistent_model_cpu() {
    let exact = Model::consistent(law(3));
    let other = perturbed();
    for steps in [4, 12] {
        let generated_law = generated(&other, steps);
        assert!((generated_law.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let consistent_law = generated(&exact, steps);
        for (index, x) in outcomes().iter().enumerate() {
            // (a) the step KL of the joint reverse equals E_R[-log P(x_0,R | x_j)].
            for model in [&exact, &other] {
                let (term, kl) = (bound(model, x, &[0, 1, 2], steps, false), bound(model, x, &[0, 1, 2], steps, true));
                assert!((term - kl).abs() < 1e-10, "K={steps} x={x:?}: {term} != {kl}");
            }
            // (b) an order-consistent model's bound is its exact NLL, and it generates its own law.
            let joint = law(3)[index];
            assert!((bound(&exact, x, &[0, 1, 2], steps, false) + joint.ln()).abs() < 1e-10);
            assert!((consistent_law[index] - joint).abs() < 1e-12, "the K-call reverse regenerates the law");
            // (c) any model: the bound is at least the generated law's NLL.
            assert!(bound(&other, x, &[0, 1, 2], steps, false) >= -generated_law[index].ln() - 1e-10);
        }
    }
}

#[test]
fn sampled_masked_objective_averages_to_the_bound_cpu() {
    // (d) uniform j, weight K, reveal times u_f uniform on 1..=K: R_j = {f : u_f = j}.
    let (model, x, steps, samples) = (perturbed(), [1usize, 2, 0], 12usize, 40000usize);
    let mut seed = 0x5eed_u64;
    let mut uniform = |n: usize| { seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15); let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize };
    let (mut sum, mut square) = (0.0, 0.0);
    for _ in 0..samples {
        let j = 1 + uniform(steps);
        let times: [usize; 3] = std::array::from_fn(|_| 1 + uniform(steps));
        let shown = (0..3).filter(|&f| times[f] > j).collect::<Vec<_>>();
        let revealed = (0..3).filter(|&f| times[f] == j).collect::<Vec<_>>();
        let value = steps as f64 * -model.event(&reveal(&[None; 3], &shown, &x), &revealed, &x).ln();
        sum += value; square += value * value;
    }
    let mean = sum / samples as f64;let error = ((square / samples as f64 - mean * mean) / samples as f64).sqrt();
    let expected = bound(&model, &x, &[0, 1, 2], steps, false);
    assert!((mean - expected).abs() < 3.0 * error, "sampled {mean} ± {error} against enumerated {expected}");
}

/// T3 (design §A6): labelled fields O = {0, 1} go through the masked process, U = {2} stays hidden
/// at every time and is never scored. J_O is −log p(x_0,O) for an order-consistent model and
/// J_O + |U| log K bounds the generated law's −log p_θ(x_0,O) for any model.
#[test]
fn partial_labels_with_unlabelled_fields_hidden_throughout_cpu() {
    let exact = Model::consistent(law(5));
    let other = perturbed();
    for steps in [4, 12] {
        let generated_law = generated(&other, steps);
        for x in outcomes() {
            let observed = |p: &[f64]| outcomes().iter().zip(p).filter(|(y, _)| y[0] == x[0] && y[1] == x[1]).map(|(_, p)| p).sum::<f64>();
            let objective = bound(&exact, &x, &[0, 1], steps, false);
            assert!((objective + observed(&law(5)).ln()).abs() < 1e-10, "K={steps} x={x:?}: J_O {objective}");
            let objective = bound(&other, &x, &[0, 1], steps, false) + (steps as f64).ln();
            assert!(objective >= -observed(&generated_law).ln() - 1e-10, "K={steps} x={x:?}");
        }
    }
}
