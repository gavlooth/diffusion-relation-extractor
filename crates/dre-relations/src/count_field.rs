//! Diffused document fact count (H049, docs/true_soft_diffusion_design.md §23).
//!
//! The fact count C in 0..=Q is one more categorical field per document with the §4
//! Gaussian process and the support-calibrated grid for Q+1 values (terminal H at K).
//! Materialisation M(c_j) is the posterior mode of C under the fixed length law pi0 and
//! the count observation; slots below M carry observations, the rest are erased. The
//! forward chain is Markov given the clean document X; a slot that becomes materialised
//! draws its forward marginal afresh, so a reverse birth draws q_{j-1}(. | x_i).
//!
//! The state is one f64 vector per document and lives on the host. Draws are keyed by
//! document key, purpose and time, so they do not depend on packing.
use crate::diffusion_process::{schedule, Schedule, STEPS};
use std::sync::Arc;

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
    /// pi0: the fixed materialisation law. Depends on the source length only.
    pub fn prior(capacity: usize, tokens: usize) -> Self {
        let [a, b, log_alpha] = COUNT_PRIOR_FIT;
        Self::negative_binomial(capacity, (a + b * (tokens.max(1) as f64).ln()).exp(), log_alpha.exp())
    }
    pub fn log(&self, count: usize) -> f64 { self.log[count] }
    pub fn logs(&self) -> &[f64] { &self.log }
    /// Smallest most likely count.
    pub fn mode(&self) -> usize {
        let mut best = 0;
        for (count, &value) in self.log.iter().enumerate() { if value > self.log[best] { best = count; } }
        best
    }
}

/// Keyed f64 draws (splitmix64 + Box-Muller); one stream per document, purpose and time.
#[derive(Debug, Clone)]
pub struct CountRandom { state: u64, spare: Option<f64> }
impl CountRandom {
    pub fn new(key: u64, seed: u64, purpose: usize, time: usize) -> Self {
        let mut state = key ^ seed.rotate_left(17) ^ (purpose as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (time as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let _ = Self::split(&mut state);
        Self { state, spare: None }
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
    pub fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare.take() { return value; }
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * self.uniform();
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
    /// Independent standard normals projected on the centered subspace.
    pub fn centered(&mut self, n: usize) -> Vec<f64> {
        let mut values: Vec<f64> = (0..n).map(|_| self.normal()).collect();
        let mean = values.iter().sum::<f64>() / n as f64;
        for value in &mut values { *value -= mean; }
        values
    }
}

/// Centered clean vector e_c - 1/n.
pub fn clean_vector(n: usize, value: usize) -> Vec<f64> {
    let mut vector = vec![-1.0 / n as f64; n];
    vector[value] += 1.0;
    vector
}

/// One document's count field: time j and its centered observation (none at H).
#[derive(Debug, Clone)]
pub struct CountState {
    capacity: usize,
    time: usize,
    y: Vec<f64>,
    prior: Arc<CountLaw>,
    grid: Arc<Schedule>,
}
impl CountState {
    pub fn hidden(capacity: usize, prior: Arc<CountLaw>) -> Result<Self, String> {
        if prior.logs().len() != capacity + 1 { return Err("count prior support differs from the layout capacity".into()); }
        Ok(Self { capacity, time: STEPS, y: Vec::new(), prior, grid: schedule(capacity + 1)? })
    }
    pub fn support(&self) -> usize { self.capacity + 1 }
    pub fn capacity(&self) -> usize { self.capacity }
    pub fn time(&self) -> usize { self.time }
    pub fn observation(&self) -> Option<&[f64]> { (self.time < STEPS).then_some(self.y.as_slice()) }
    pub fn prior(&self) -> &Arc<CountLaw> { &self.prior }
    fn check(&self, count: usize) -> Result<(), String> {
        if count > self.capacity { Err(format!("count {count} exceeds the layout capacity {}", self.capacity)) } else { Ok(()) }
    }
    /// Direct draw from the forward marginal q_j(. | C).
    pub fn corrupt(&self, count: usize, time: usize, random: &mut CountRandom) -> Result<Self, String> {
        self.check(count)?;
        if time > STEPS { return Err("count time exceeds K".into()); }
        let n = self.support();
        let y = if time == STEPS { Vec::new() } else if time == 0 { clean_vector(n, count) } else {
            let row = self.grid.rows[time];
            let noise = random.centered(n);
            clean_vector(n, count).iter().zip(noise).map(|(c, e)| row.a * c + row.variance.sqrt() * e).collect()
        };
        Ok(Self { time, y, ..self.clone() })
    }
    /// Forward kernel to time+1 (y_t = r y_s + sqrt(1 - r^2) eps), H at K.
    pub fn forward(&self, count: usize, random: &mut CountRandom) -> Result<Self, String> {
        self.check(count)?;
        let time = self.time + 1;
        if time > STEPS { return Err("count is already at H".into()); }
        if self.time == 0 || time == STEPS { return self.corrupt(count, time, random); }
        let r = self.grid.rows[time].a / self.grid.rows[self.time].a;
        let noise = random.centered(self.support());
        let y = self.y.iter().zip(noise).map(|(y, e)| r * y + (1.0 - r * r).sqrt() * e).collect();
        Ok(Self { time, y, ..self.clone() })
    }
    /// Exact Gaussian bridge q(c_destination | c_time, C); from H it is the marginal.
    pub fn bridge(&mut self, count: usize, destination: usize, random: &mut CountRandom) -> Result<(), String> {
        self.check(count)?;
        if destination >= self.time { return Err("count bridge must move to an earlier time".into()); }
        let n = self.support();
        let bridge = self.grid.bridge(self.time, destination)?;
        let clean = clean_vector(n, count);
        let noise = random.centered(n);
        let previous = if self.time == STEPS { vec![0.0; n] } else { std::mem::take(&mut self.y) };
        self.y = (0..n).map(|k| bridge.a * previous[k] + bridge.b * clean[k] + bridge.variance.sqrt() * noise[k]).collect();
        self.time = destination;
        Ok(())
    }
    /// Count observation weights a_j / sigma_j^2 * y(C); None at H.
    fn observation_scores(&self) -> Option<Vec<f64>> {
        if self.time == STEPS { return None; }
        if self.time == 0 { return Some(self.y.iter().map(|&v| if v > 0.0 { 0.0 } else { f64::NEG_INFINITY }).collect()); }
        let row = self.grid.rows[self.time];
        Some(self.y.iter().map(|y| row.a / row.variance * y).collect())
    }
    /// M(c_j): smallest posterior mode of C under pi0; the clean count at time 0, the mode of pi0 at H.
    pub fn materialised(&self) -> usize {
        let scores = self.observation_scores();
        let mut best = (0, f64::NEG_INFINITY);
        for count in 0..self.support() {
            let score = self.prior.log(count) + scores.as_ref().map_or(0.0, |s| s[count]);
            if score > best.1 { best = (count, score); }
        }
        best.0
    }
    /// log Z_c: the count soft state, softmax of the observation scores (uniform at H, one-hot when clean).
    pub fn soft_log(&self) -> Vec<f64> {
        let scores = self.observation_scores().unwrap_or_else(|| vec![0.0; self.support()]);
        let norm = log_sum_exp(scores.iter().copied());
        scores.into_iter().map(|s| s - norm).collect()
    }
    /// Detached summary for the count network: time fraction, E_Z[log(1+C)], log(1+M).
    pub fn summary(&self) -> [f64; 3] {
        let soft = self.soft_log();
        let mean = soft.iter().enumerate().map(|(c, &l)| l.exp() * ((1 + c) as f64).ln()).sum::<f64>();
        [self.time as f64 / STEPS as f64, mean, ((1 + self.materialised()) as f64).ln()]
    }
    /// Gaussian log density on the centered subspace of the current observation, mean `mean`, variance `variance` P.
    fn log_gauss(y: &[f64], mean: &[f64], variance: f64) -> f64 {
        let n = y.len() as f64;
        let distance: f64 = y.iter().zip(mean).map(|(a, b)| (a - b) * (a - b)).sum();
        -distance / (2.0 * variance) - (n - 1.0) / 2.0 * (2.0 * std::f64::consts::PI * variance).ln()
    }
    /// log q_j(c_j | C) for 1 <= j < K.
    pub fn log_marginal(&self, count: usize) -> f64 {
        let row = self.grid.rows[self.time];
        let mean: Vec<f64> = clean_vector(self.support(), count).into_iter().map(|v| row.a * v).collect();
        Self::log_gauss(&self.y, &mean, row.variance)
    }
    /// log q(c_t | c_s) of the forward kernel, 1 <= s < t < K.
    pub fn log_forward(&self, previous: &Self) -> f64 {
        let r = self.grid.rows[self.time].a / self.grid.rows[previous.time].a;
        let mean: Vec<f64> = previous.y.iter().map(|v| r * v).collect();
        Self::log_gauss(&self.y, &mean, 1.0 - r * r)
    }
    /// log q(c_s | c_t, C) of the exact bridge, 1 <= s < t <= K.
    pub fn log_bridge(&self, next: &Self, count: usize) -> Result<f64, String> {
        let bridge = self.grid.bridge(next.time, self.time)?;
        let clean = clean_vector(self.support(), count);
        let mean: Vec<f64> = (0..self.support()).map(|k|
            if next.time == STEPS { 0.0 } else { bridge.a * next.y[k] } + bridge.b * clean[k]).collect();
        Ok(Self::log_gauss(&self.y, &mean, bridge.variance))
    }
}

#[cfg(test)]
#[path = "count_field_tests.rs"]
mod tests;
