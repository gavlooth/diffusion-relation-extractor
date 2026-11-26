// H108 offline reference (bun, f64): the count law's zero-residual baselines and the opening rule, written from
// crates/dre-relations/src/slot_born.rs and src/extract.rs at 77a86359. Not wired to the Rust model; tests[0] (a1)
// checks the formula on it and tests[1] (the replay) computes both arms with it.
//   old baseline (H070, level-blind): q(m) ∝ p(n̂ + m), m = 0..remaining          (slot_born.rs:13-54)
//   new baseline (H108): the posterior of the missing count under the forward deletion process,
//     q(m | n, t) ∝ p(n + m) · C(n + m, n) · t^m = NegBin(m; k + n, t·q)        (H108 mechanism 1-2)
//   with p the document's H062 negative binomial (k, q = mu0 / (k + mu0)), n real, t the row's level.
import { h070TotalCountLogMasses } from '../h070/core.ts';

export { h070TotalCountLogMasses };

// The H062 masses are the NB recursion m[0] = k ln(1 - q), m[c+1] = m[c] + ln((c + k)/(c + 1)) + ln q
// (slot_born.rs:348-356), so (k, q) follow from their first three entries:
// m[1] - m[0] = ln k + ln q and m[2] - m[1] = ln((1 + k)/2) + ln q.
export function nbFromMasses(masses) {
  if (masses.length < 3) throw new Error('need three masses');
  const d1 = masses[1] - masses[0], d2 = masses[2] - masses[1];
  const k = 1 / (2 * Math.exp(d2 - d1) - 1);
  const q = Math.exp(d1) / k;
  if (!(k > 0) || !(q > 0 && q < 1)) throw new Error('masses are not a negative binomial');
  return { k, q, mu0: k * q / (1 - q) };
}

// Probabilities from log weights, as MissingCountLaw::from_log_masses normalises (maximum subtracted).
export function normalizeLog(logits) {
  if (!logits.length) throw new Error('empty support');
  if (logits.some(x => Number.isNaN(x) || x === Infinity)) throw new Error('log weight must be finite or negative infinity');
  const max = Math.max(...logits);
  if (!Number.isFinite(max)) throw new Error('no finite mass on legal support');
  const w = logits.map(x => Math.exp(x - max)), total = w.reduce((a, b) => a + b, 0);
  return w.map(x => x / total);
}

const withResidual = (logits, residual) => {
  if (!residual) return logits;
  if (residual.length !== logits.length) throw new Error('residual support differs from legal count support');
  if (residual.some(r => !Number.isFinite(r))) throw new Error('count residual logit must be finite');
  return logits.map((l, m) => l + residual[m]);
};

// Old baseline: MissingCountLaw::from_log_masses(masses, nHat, remaining, residual).
export function restrictedPriorLaw(masses, nHat, remaining, residual) {
  if (masses.length - nHat < remaining + 1) throw new Error('count prior does not cover the full remaining capacity');
  return normalizeLog(withResidual(Array.from({ length: remaining + 1 }, (_, m) => masses[nHat + m]), residual));
}

// New baseline, closed form: log weights l(0) = 0, l(m + 1) = l(m) + ln((k + n + m)/(m + 1)) + ln(t q); real n >= 0.
// At t = 0 the law is the point mass at m = 0 (the exact limit: every positive m carries t^m = 0).
export function levelPosteriorLogits({ k, q }, n, t, remaining) {
  if (!(n >= 0) || !Number.isFinite(n)) throw new Error('n must be finite and nonnegative');
  if (!(t >= 0 && t <= 1)) throw new Error('t must be in [0, 1]');
  if (!Number.isInteger(remaining) || remaining < 0) throw new Error('remaining must be a nonnegative integer');
  const logits = [0];
  const step = Math.log(t * q);
  for (let m = 0; m < remaining; m++) logits.push(t === 0 ? -Infinity : logits[m] + Math.log((k + n + m) / (m + 1)) + step);
  return logits;
}
export function levelPosteriorLaw(nb, n, t, remaining, residual) {
  return normalizeLog(withResidual(levelPosteriorLogits(nb, n, t, remaining), residual));
}

// New baseline from the masses directly, integer n: p(n + m) · C(n + m, n) · t^m.
export function levelPosteriorFromMasses(masses, n, t, remaining) {
  if (!Number.isInteger(n) || n < 0) throw new Error('the masses formula takes an integer n');
  if (masses.length - n < remaining + 1) throw new Error('count prior does not cover the full remaining capacity');
  const logits = [];
  let logChoose = 0;
  for (let m = 0; m <= remaining; m++) {
    if (m > 0) logChoose += Math.log((n + m) / m);
    logits.push(m === 0 ? masses[n] : t === 0 ? -Infinity : masses[n + m] + logChoose + m * Math.log(t));
  }
  return normalizeLog(logits);
}

// NB(shape, ratio) log pmf at m by its own recursion; the untruncated law's mass at and beyond m.
export function nbLogPmf(m, shape, ratio) {
  let l = shape * Math.log1p(-ratio);
  for (let j = 0; j < m; j++) l += Math.log((shape + j) / (j + 1)) + Math.log(ratio);
  return l;
}

// The untruncated posterior's mass beyond the remaining capacity, P(m > remaining | n, t): the new baseline's
// counterpart of prior_mass_beyond_capacity.
export function levelMassBeyondCapacity({ k, q }, n, t, remaining) {
  if (t === 0) return 0;
  const shape = k + n, ratio = t * q;
  let held = 0;
  for (let m = 0; m <= remaining; m++) held += Math.exp(nbLogPmf(m, shape, ratio));
  return Math.max(0, 1 - held);
}

// prior_mass_beyond_capacity (slot_born.rs:313-320): P(C > nHat + remaining | C >= nHat).
export function priorMassBeyondCapacity(masses, nHat, remaining) {
  const last = nHat + remaining;
  if (last >= masses.length) throw new Error('count prior does not cover the remaining capacity');
  const below = masses.slice(0, nHat).reduce((s, x) => s + Math.exp(x), 0);
  const held = masses.slice(nHat, last + 1).reduce((s, x) => s + Math.exp(x), 0);
  const atLeast = 1 - below;
  return atLeast > 0 ? Math.max(0, (atLeast - held) / atLeast) : 0;
}

// missing_count_draws (extract.rs:482-488).
export function missingCountDraws(law, uniforms) {
  return uniforms.map(u => {
    let cumulative = 0;
    const i = law.findIndex(p => { cumulative += p; return u < cumulative; });
    return i < 0 ? law.length - 1 : i;
  });
}

const listF1 = (known, listSize, missing) => {
  const d = 2 * known + listSize + missing;
  return d === 0 ? 1 : 2 * (known + Math.min(listSize, missing)) / d;
};
export const FUTILITY_PATIENCE = 2;

// opening_decision (slot_born.rs:97-163).
export function openingDecision(law, nHat, existingSlots, maxSlots, level, draws, contentChange, stalled) {
  if (existingSlots > maxSlots || nHat > existingSlots) throw new Error('occupied estimate or slot count exceeds the canvas');
  const remaining = maxSlots - existingSlots;
  if (law.length !== remaining + 1) throw new Error('count law support differs from remaining canvas');
  if (!(level > 0 && level <= 1)) throw new Error('diffusion level must be finite and in (0,1]');
  if (Math.abs(law.reduce((a, b) => a + b, 0) - 1) > 1e-12) throw new Error('count law is not normalized');
  const expectedMissing = law.reduce((s, p, m) => s + m * p, 0);
  let expectedF1 = 0;
  for (let size = 0; size <= remaining; size++) expectedF1 = Math.max(expectedF1, draws.reduce((s, m) => s + listF1(nHat, size, m), 0) / 4);
  let tailCut = 0, tail = 0;
  for (let m = law.length - 1; m >= 1; m--) { tail += law[m]; if (tail > expectedF1 / 2) tailCut++; }
  const futile = stalled >= FUTILITY_PATIENCE;
  let openings = 0, nextLevel, kind;
  if (futile) { nextLevel = 0; kind = 'NaturalStop'; }
  else if (tailCut > 0) {
    const doubling = expectedMissing > nHat + 1;
    openings = doubling ? Math.min(nHat + 1, remaining) : Math.min(tailCut, remaining);
    nextLevel = doubling ? level * (1 - openings / expectedMissing) : level / 2;
    kind = 'Open';
  } else if (contentChange >= 0.5) { nextLevel = level / 2; kind = 'Continue'; }
  else { nextLevel = 0; kind = 'NaturalStop'; }
  return { expectedMissing, expectedF1, tailCut, openings, nextLevel, kind, futile };
}

// slot_birth_plan and at_call_cap (slot_born.rs:181-226): what the call executes.
export function executedBirths(decision, atCallCap) {
  const terminal = decision.kind === 'NaturalStop';
  if (atCallCap && !terminal) return { openings: decision.tailCut, nextLevel: 0, terminal: false, capTerminal: true, futile: false };
  return { openings: decision.openings, nextLevel: decision.nextLevel, terminal, capTerminal: false, futile: terminal && decision.futile };
}

// One arm's decision on one saved state, with the state's own uniforms (extract.rs:451-480).
export function decide(law, state, massBeyondCapacity) {
  const draws = missingCountDraws(law, state.uniforms);
  const decision = openingDecision(law, state.nHat, state.existingSlots, state.maxSlots, state.level, draws, state.contentChange, state.stalled);
  const executed = executedBirths(decision, state.atCallCap);
  const remaining = state.maxSlots - state.existingSlots;
  return { draws, ...decision, executed, capacity: remaining === 0 && massBeyondCapacity > 0 };
}
