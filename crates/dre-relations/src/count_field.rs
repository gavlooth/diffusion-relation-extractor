//! The count network's fact-count law and keyed host draws for the count node
//! (docs/soft_masked_diffusion_design.md §B6). The count is not a field of its own:
//! revealed relation fields bound it (`MaskedState::count_limits`).

/// H047's feature-free Re-DocRED fit at the production token count (3,001 training
/// documents, experiments/results/H047-counts.json): log E[N] = a + b log T and log alpha.
/// Bootstrap 95%: a 0.460..1.224, b 0.373..0.508, log alpha -1.463..-1.325.
pub const COUNT_PRIOR_FIT: [f64; 3] = [0.8338127756355762, 0.44150233268737793, -1.3934786615071288];

pub fn lgamma(x: f64) -> f64 {
    const G: [f64; 9] = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if x < 0.5 { return (std::f64::consts::PI / (std::f64::consts::PI * x).sin().abs()).ln() - lgamma(1.0 - x); }
    let x = x - 1.0; let t = x + 7.5;
    let a = G[0] + (1..9).map(|i| G[i] / (x + i as f64)).sum::<f64>();
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}
pub fn digamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 6.0 { result -= 1.0 / x; x += 1.0; }
    let f = 1.0 / (x * x);
    result + x.ln() - 0.5 / x - f * (1.0 / 12.0 - f * (1.0 / 120.0 - f * (1.0 / 252.0 - f * (1.0 / 240.0 - f / 132.0))))
}
/// Negative binomial NB(mu, alpha) with Var = mu + alpha mu^2.
pub fn nb_log_pmf(n: usize, mu: f64, alpha: f64) -> f64 {
    let (n, r) = (n as f64, 1.0 / alpha);
    lgamma(n + r) - lgamma(r) - lgamma(n + 1.0) + r * (r / (r + mu)).ln() + n * (mu / (r + mu)).ln()
}
/// d log pmf(n) / d log mu and d log pmf(n) / d log alpha.
pub fn nb_log_pmf_gradient(n: usize, mu: f64, alpha: f64) -> (f64, f64) {
    let (count, r) = (n as f64, 1.0 / alpha);
    let d_log_mu = count - (count + r) * mu / (r + mu);
    let d_r = digamma(count + r) - digamma(r) + (r / (r + mu)).ln() + 1.0 - (count + r) / (r + mu);
    (d_log_mu, -r * d_r)
}
pub fn log_sum_exp(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if maximum == f64::NEG_INFINITY { return maximum; }
    maximum + values.iter().map(|v| (v - maximum).exp()).sum::<f64>().ln()
}

/// A count law truncated to 0..=Q and renormalised.
#[derive(Debug, Clone, PartialEq)]
pub struct CountLaw { log: Vec<f64> }
impl CountLaw {
    pub fn negative_binomial(capacity: usize, mu: f64, alpha: f64) -> Self {
        let raw: Vec<f64> = (0..=capacity).map(|n| nb_log_pmf(n, mu, alpha)).collect();
        let norm = log_sum_exp(raw.iter().copied());
        Self { log: raw.into_iter().map(|v| v - norm).collect() }
    }
    pub fn log(&self, count: usize) -> f64 { self.log[count] }
    pub fn logs(&self) -> &[f64] { &self.log }
}

/// Keyed f64 uniforms (splitmix64); one stream per document, purpose and index.
#[derive(Debug, Clone)]
pub struct CountRandom { state: u64 }
impl CountRandom {
    pub fn new(key: u64, seed: u64, purpose: usize, time: usize) -> Self {
        let mut state = key ^ seed.rotate_left(17) ^ (purpose as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (time as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let _ = Self::split(&mut state);
        Self { state }
    }
    fn split(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Open interval (0, 1).
    pub fn uniform(&mut self) -> f64 { ((Self::split(&mut self.state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
}
