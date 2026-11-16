//! Unit-scale centered Gaussian process and its support-calibrated finite grid.
//! The normal CDF and quadrature are the H033 reference's deterministic f64 solver.
use std::{collections::BTreeMap, sync::{Arc, LazyLock, Mutex}};

pub const STEPS: usize = 12;
pub const SOLVER_ID: &str = "normal-cdf-cephes-simpson64-check128-bisect48-f64-v1";
pub const GRID_FAMILY_ID: &str = "unit-scale-map-excess-linear-v1";
pub const NOISE_ID: &str = "indexed-mix32-open23-f32-box-muller-atanh8-signed-angle-ordered-center-v2";
#[derive(Debug, Clone, Copy)]
pub struct ScheduleRow { pub a: f64, pub variance: f64 }
impl ScheduleRow { pub fn sigma(self) -> f64 { self.variance.sqrt() } }
#[derive(Debug)]
pub struct Schedule { pub support: usize, pub steps: usize, pub rows: Vec<ScheduleRow> }
/// Analytic reverse mean: `a * previous_state + b * clean_centered_value`.
/// Thus `a` is the previous-state coefficient and `b` is the clean coefficient.
#[derive(Debug, Clone, Copy)]
pub struct Bridge { pub a: f64, pub b: f64, pub variance: f64 }
impl Schedule {
    pub fn new(support: usize, steps: usize) -> Result<Self, String> {
        if support == 0 || ![10, 12].contains(&steps) { return Err("diffusion needs nonempty support and ten or twelve steps".into()); }
        let mut rows = vec![ScheduleRow { a: 1.0, variance: 0.0 }];
        for time in 1..steps {
            if support == 1 { rows.push(ScheduleRow { a: 1.0, variance: 0.0 }); continue; }
            let target = 1.0 / support as f64 + (1.0 - 1.0 / support as f64) * (steps-time) as f64 / steps as f64;
            let (mut low, mut high) = (0.0, 1.0);
            while identifiability(support, high, 64) < target { high *= 2.0; }
            for _ in 0..48 {
                let middle = (low + high) * 0.5;
                if identifiability(support, middle, 64) < target { low = middle; } else { high = middle; }
            }
            let lambda = (low + high) * 0.5;
            if (identifiability(support, lambda, 128)-target).abs() > 2e-6 {
                return Err(format!("diffusion schedule inversion residual exceeds tolerance: n={support}, j={time}"));
            }
            let variance = 1.0 / (1.0 + lambda*lambda);
            rows.push(ScheduleRow { a: lambda / (1.0 + lambda*lambda).sqrt(), variance });
        }
        // The last row describes the denoiser representation of H, not a finite observation.
        rows.push(ScheduleRow { a: 0.0, variance: 1.0 });
        Ok(Self { support, steps, rows })
    }
    pub fn bridge(&self, source: usize, destination: usize) -> Result<Bridge, String> {
        if source > self.steps || destination >= source { return Err("Gaussian bridge requires 0 <= destination < source <= K".into()); }
        if self.support == 1 { return Ok(Bridge { a: 0.0, b: 0.0, variance: 0.0 }); }
        if destination == 0 { return Ok(Bridge { a: 0.0, b: 1.0, variance: 0.0 }); }
        let s = self.rows[destination];
        if source == self.steps { return Ok(Bridge { a: 0.0, b: s.a, variance: s.variance }); }
        let t = self.rows[source]; let r = t.a / s.a; let increment = 1.0-r*r;
        Ok(Bridge { a: r*s.variance/t.variance, b: s.a*increment/t.variance, variance: s.variance*increment/t.variance })
    }
    pub fn hash(&self) -> String {
        let mut bytes = identity_bytes();
        bytes.extend_from_slice(&(self.support as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.steps as u64).to_le_bytes());
        for row in &self.rows { bytes.extend_from_slice(&row.a.to_le_bytes()); bytes.extend_from_slice(&row.variance.to_le_bytes()); }
        fingerprint(&bytes)
    }
}
pub fn schedule(support: usize) -> Result<Arc<Schedule>, String> {
    type Cache = Mutex<BTreeMap<(usize,usize), Arc<Schedule>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(BTreeMap::new()));
    let mut cache = CACHE.lock().map_err(|_| "diffusion schedule cache poisoned")?;
    if let Some(value) = cache.get(&(support, STEPS)) { return Ok(value.clone()); }
    let value = Arc::new(Schedule::new(support, STEPS)?); cache.insert((support, STEPS), value.clone()); Ok(value)
}
fn identity_bytes() -> Vec<u8> {
    let mut bytes = Vec::from(SOLVER_ID.as_bytes()); bytes.push(0); bytes.extend_from_slice(GRID_FAMILY_ID.as_bytes()); bytes
}
pub fn solver_hash() -> String { let mut bytes=identity_bytes(); bytes.extend_from_slice(&(STEPS as u64).to_le_bytes()); fingerprint(&bytes) }
fn fingerprint(bytes: &[u8]) -> String {
    let mut value=0xcbf29ce484222325u64;
    for &byte in bytes { value=(value ^ byte as u64).wrapping_mul(0x100000001b3); }
    format!("fnv1a64:{value:016x}")
}
fn polynomial(x: f64, coefficients: &[f64]) -> f64 { coefficients[1..].iter().fold(coefficients[0], |y,&c| y*x+c) }
fn monic(x: f64, coefficients: &[f64]) -> f64 { coefficients[1..].iter().fold(x+coefficients[0], |y,&c| y*x+c) }
pub fn log_normal_cdf(x: f64) -> f64 {
    if x==f64::INFINITY { return 0.0; }
    if x==f64::NEG_INFINITY { return f64::NEG_INFINITY; }
    const P: &[f64]=&[9.604973739870516,90.02601972038427,2232.005345946843,7003.325141128051,55592.3013010395];
    const Q: &[f64]=&[33.56171416475031,521.3579497801527,4594.323829709801,22629.000061389095,49267.39426086359];
    const EP: &[f64]=&[2.461969814735305e-10,0.5641895648310688,7.463210564422699,48.63719709856814,196.5208329560771,526.4451949954773,934.5285271719576,1027.5518868951572,557.5353353693993];
    const EQ: &[f64]=&[13.228195115474499,86.70721408859897,354.9377788878199,975.7085017432055,1823.9091668790973,2246.3376081871097,1656.6630919416135,557.5353408177277];
    const RP: &[f64]=&[0.5641895835477551,1.275366707599781,5.019050422511805,6.160210979930536,7.4097426995044895,2.9788666537210022];
    const RQ: &[f64]=&[2.2605286322011726,9.396035249380015,12.048953980809666,17.08144507475659,9.608968090632859,3.369076451000815];
    let z=x.abs()/std::f64::consts::SQRT_2;
    let tail=if z<1.0 { (-(z*polynomial(z*z,P)/monic(z*z,Q))).ln_1p()-std::f64::consts::LN_2 }
        else { -z*z+(polynomial(z,if z<8.0 {EP}else{RP})/monic(z,if z<8.0 {EQ}else{RQ})).ln()-std::f64::consts::LN_2 };
    if x<=0.0 { tail } else { (-tail.exp()).ln_1p() }
}
fn integration_rule(divisions: usize) -> &'static [(f64,f64)] {
    static COARSE: LazyLock<Vec<(f64,f64)>>=LazyLock::new(|| build_rule(64));
    static FINE: LazyLock<Vec<(f64,f64)>>=LazyLock::new(|| build_rule(128));
    if divisions==64 { &COARSE } else { &FINE }
}
fn build_rule(divisions:usize)->Vec<(f64,f64)> {
    let count=24*divisions;
    (0..=count).map(|i| { let x=-12.0+i as f64/divisions as f64;
        let weight=if i==0||i==count {1.0}else if i%2==1 {4.0}else{2.0};
        (x,weight*(-x*x*0.5).exp()/((2.0*std::f64::consts::PI).sqrt()*3.0*divisions as f64)) }).collect()
}
pub fn identifiability(support: usize, lambda: f64, divisions: usize) -> f64 {
    assert!(support>0 && [64,128].contains(&divisions));
    if support==1 { return 1.0; } if lambda==0.0 { return 1.0/support as f64; }
    integration_rule(divisions).iter().map(|&(x,w)| w*((support-1) as f64*log_normal_cdf(x+lambda)).exp()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn calibrated_grid_and_bridge_composition() {
        for n in [1,2,35,638,16000] { for k in [10,12] {
            let grid=Schedule::new(n,k).unwrap();
            for j in 1..k { let row=grid.rows[j];
                if n>1 { let target=1.0/n as f64+(1.0-1.0/n as f64)*(k-j) as f64/k as f64;
                    assert!((identifiability(n,row.a/row.sigma(),128)-target).abs()<2e-6); }
            }
            if n>1 { for t in 3..=k { let first=grid.bridge(t,t-1).unwrap(); let second=grid.bridge(t-1,t-2).unwrap(); let skip=grid.bridge(t,t-2).unwrap();
                assert!((second.a*first.a-skip.a).abs()<1e-12);
                assert!((second.a*first.b+second.b-skip.b).abs()<1e-12);
                assert!((second.a*second.a*first.variance+second.variance-skip.variance).abs()<1e-12);
            }}
        }}
    }
}
