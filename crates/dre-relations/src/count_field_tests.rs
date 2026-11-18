//! CPU mirror of the H049 correctness gate G1 (experiments/tools/count-diffusion-reference.mjs):
//! the forward/reverse density identity with births and removals, and its negative control.
use super::*;

const Q: usize = 3;
const RELATIONS: usize = 3; // 0 = EMPTY, 1 = A, 2 = B

#[derive(Clone)]
struct Joint { count: CountState, slots: Vec<Vec<f64>> }

fn law() -> Arc<CountLaw> { Arc::new(CountLaw::negative_binomial(Q, 1.4, 0.3)) }
fn clean(facts: &[usize], slot: usize) -> usize { facts.get(slot).copied().unwrap_or(0) }

fn marginal(time: usize, value: usize, random: &mut CountRandom) -> Vec<f64> {
    let row = schedule(RELATIONS).unwrap().rows[time];
    clean_vector(RELATIONS, value).iter().zip(random.centered(RELATIONS)).map(|(c, e)| row.a * c + row.variance.sqrt() * e).collect()
}
fn direct(count: usize, facts: &[usize], time: usize, random: &mut CountRandom) -> Joint {
    let state = CountState::hidden(Q, law()).unwrap().corrupt(count, time, random).unwrap();
    let slots = (0..state.materialised()).map(|i| marginal(time, clean(facts, i), random)).collect();
    Joint { count: state, slots }
}
fn forward(previous: &Joint, count: usize, facts: &[usize], random: &mut CountRandom) -> Joint {
    let state = previous.count.forward(count, random).unwrap();
    let (s, t) = (previous.count.time(), state.time());
    let grid = schedule(RELATIONS).unwrap();
    let r = grid.rows[t].a / grid.rows[s].a;
    let slots = (0..state.materialised()).map(|i| if i < previous.slots.len() {
        previous.slots[i].iter().zip(random.centered(RELATIONS)).map(|(y, e)| r * y + (1.0 - r * r).sqrt() * e).collect()
    } else { marginal(t, clean(facts, i), random) }).collect();
    Joint { count: state, slots }
}
fn gauss(y: &[f64], mean: &[f64], variance: f64) -> f64 {
    let d: f64 = y.iter().zip(mean).map(|(a, b)| (a - b) * (a - b)).sum();
    -d / (2.0 * variance) - (y.len() as f64 - 1.0) / 2.0 * (2.0 * std::f64::consts::PI * variance).ln()
}
fn scaled(value: usize, a: f64) -> Vec<f64> { clean_vector(RELATIONS, value).into_iter().map(|v| a * v).collect() }
fn log_marginal(state: &Joint, count: usize, facts: &[usize]) -> f64 {
    let row = schedule(RELATIONS).unwrap().rows[state.count.time()];
    state.count.log_marginal(count) + state.slots.iter().enumerate()
        .map(|(i, y)| gauss(y, &scaled(clean(facts, i), row.a), row.variance)).sum::<f64>()
}
/// Forward kernel density written from the forward rule, not from the bridge.
fn log_forward(next: &Joint, previous: &Joint, facts: &[usize]) -> f64 {
    let grid = schedule(RELATIONS).unwrap();
    let (s, t) = (previous.count.time(), next.count.time());
    let r = grid.rows[t].a / grid.rows[s].a;
    next.count.log_forward(&previous.count) + next.slots.iter().enumerate().map(|(i, y)| if i < previous.slots.len() {
        gauss(y, &previous.slots[i].iter().map(|v| r * v).collect::<Vec<_>>(), 1.0 - r * r)
    } else { gauss(y, &scaled(clean(facts, i), grid.rows[t].a), grid.rows[t].variance) }).sum::<f64>()
}
/// Reverse posterior: count bridge, continuing slots bridge, newborns use the marginal at
/// `previous.time + shift` (shift 0 is correct), removed slots carry no density.
fn log_reverse(previous: &Joint, next: &Joint, count: usize, facts: &[usize], shift: usize) -> f64 {
    let grid = schedule(RELATIONS).unwrap();
    let (s, t) = (previous.count.time(), next.count.time());
    let bridge = grid.bridge(t, s).unwrap();
    let newborn = grid.rows[s + shift];
    previous.count.log_bridge(&next.count, count).unwrap() + previous.slots.iter().enumerate().map(|(i, y)| if i < next.slots.len() {
        let mean: Vec<f64> = clean_vector(RELATIONS, clean(facts, i)).iter().zip(&next.slots[i])
            .map(|(c, v)| bridge.a * v + bridge.b * c).collect();
        gauss(y, &mean, bridge.variance)
    } else { gauss(y, &scaled(clean(facts, i), newborn.a), newborn.variance) }).sum::<f64>()
}

#[test]
fn count_density_identity_with_births_and_removals_cpu() {
    let documents: [(usize, &[usize]); 4] = [(0, &[]), (1, &[1]), (2, &[2, 1]), (3, &[1, 2, 2])];
    let (mut continuing, mut births, mut removals, mut wrong_minimum) = (0usize, 0usize, 0usize, f64::INFINITY);
    let mut worst: f64 = 0.0;
    for draw in 0..200_000u64 {
        if continuing >= 300 && births >= 300 && removals >= 300 { break; }
        let mut random = CountRandom::new(draw, 0x0490_0003, 1, 0);
        let (count, facts) = documents[(random.uniform() * 4.0) as usize];
        let time = 2 + (random.uniform() * (STEPS - 2) as f64) as usize; // pairs (time-1, time), both finite
        let previous = direct(count, facts, time - 1, &mut random);
        let next = forward(&previous, count, facts, &mut random);
        let kind = previous.slots.len().cmp(&next.slots.len());
        let residual = log_marginal(&previous, count, facts) + log_forward(&next, &previous, facts)
            - log_marginal(&next, count, facts) - log_reverse(&previous, &next, count, facts, 0);
        match kind {
            std::cmp::Ordering::Equal if continuing < 300 => continuing += 1,
            std::cmp::Ordering::Greater if births < 300 => {
                births += 1;
                let wrong = log_marginal(&previous, count, facts) + log_forward(&next, &previous, facts)
                    - log_marginal(&next, count, facts) - log_reverse(&previous, &next, count, facts, 1);
                wrong_minimum = wrong_minimum.min(wrong.abs());
            }
            std::cmp::Ordering::Less if removals < 300 => removals += 1,
            _ => continue,
        }
        worst = worst.max(residual.abs());
    }
    assert_eq!((continuing, births, removals), (300, 300, 300), "every pair kind must be exercised");
    assert!(worst < 1e-8, "density identity residual {worst}");
    assert!(wrong_minimum > 1e-8, "a newborn at the wrong destination time must break the identity ({wrong_minimum})");
}

#[test]
fn count_materialisation_and_soft_state_cpu() {
    let prior = law();
    let hidden = CountState::hidden(Q, prior.clone()).unwrap();
    assert_eq!(hidden.materialised(), prior.mode());
    assert!(hidden.soft_log().iter().all(|&v| (v - (1.0 / (Q + 1) as f64).ln()).abs() < 1e-12));
    let mut random = CountRandom::new(7, 1, 2, 3);
    for count in 0..=Q {
        let clean = hidden.corrupt(count, 0, &mut random).unwrap();
        assert_eq!(clean.materialised(), count);
        assert_eq!(clean.soft_log()[count], 0.0);
    }
    assert!(hidden.corrupt(Q + 1, 3, &mut random).is_err());
}

#[test]
fn count_bridge_draws_its_density_mean_cpu() {
    // The sampler and log_bridge share one bridge law: compare the sample mean with its mean.
    let mut random = CountRandom::new(11, 2, 3, 4);
    let next = CountState::hidden(Q, law()).unwrap().corrupt(2, 7, &mut random).unwrap();
    let grid = schedule(Q + 1).unwrap();
    let bridge = grid.bridge(7, 6).unwrap();
    let expected: Vec<f64> = clean_vector(Q + 1, 2).iter().zip(next.observation().unwrap())
        .map(|(c, y)| bridge.a * y + bridge.b * c).collect();
    let draws = 20_000;
    let mut mean = vec![0.0; Q + 1];
    for draw in 0..draws {
        let mut state = next.clone();
        state.bridge(2, 6, &mut CountRandom::new(draw, 5, 6, 7)).unwrap();
        for (m, y) in mean.iter_mut().zip(state.observation().unwrap()) { *m += y / draws as f64; }
    }
    let error = (bridge.variance / draws as f64).sqrt();
    for (m, e) in mean.iter().zip(&expected) { assert!((m - e).abs() < 6.0 * error, "bridge mean {m} vs {e}"); }
}
