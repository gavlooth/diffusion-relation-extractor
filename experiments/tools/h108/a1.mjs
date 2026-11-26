// H108 tests[0] (a1): the formula checks that need no Rust build, run on the offline reference (reference.mjs).
// Prints PASS/FAIL per check, writes OUT.json and exits 1 if any check fails.
// usage: bun experiments/tools/h108/a1.mjs OUT.json
import { writeFileSync } from 'node:fs';
import { h070TotalCountLogMasses, levelPosteriorFromMasses, levelPosteriorLaw, nbFromMasses, nbLogPmf, normalizeLog } from './reference.mjs';

const TOLERANCE = 1e-12;
// Enumeration ceiling for the total count: the H062 priors' mass beyond it is reported with every check that uses it.
const C_MAX = 2000;
const PRIORS = [['redocred', 'en', 772], ['redfm', 'de', 3000], ['sredfm', 'fr', 400], ['klue', 'ko', 1500]];
const INTERIOR = [0.1, 0.5, 0.9];
const REMAINING = [0, 5, 40, 200];

const results = [];
const check = (name, fn) => {
  try { const detail = fn(); results.push({ name, pass: true, detail }); console.log(`PASS ${name}`); }
  catch (error) { results.push({ name, pass: false, error: error.message }); console.log(`FAIL ${name}: ${error.message}`); }
};
const maxDiff = (a, b) => { if (a.length !== b.length) throw new Error(`support ${a.length} != ${b.length}`); return Math.max(0, ...a.map((x, i) => Math.abs(x - b[i]))); };
const assertClose = (a, b, what, tolerance = TOLERANCE) => { const d = maxDiff(a, b); if (!(d <= tolerance)) throw new Error(`${what}: max difference ${d}`); return d; };

const priors = PRIORS.map(([source, language, bytes]) => {
  const masses = h070TotalCountLogMasses(source, language, bytes, C_MAX);
  const tail = 1 - masses.reduce((s, x) => s + Math.exp(x), 0);
  return { name: `${source}/${language}/${bytes}`, masses, nb: nbFromMasses(masses), tail };
});

// Brute force over the forward process: totals C with the prior's mass, survivors Binomial(C, 1 - t); the posterior
// of m = C - n given n survivors, restricted to m = 0..remaining and renormalised. Only positive-probability events.
function enumeratePosterior(masses, n, t, remaining) {
  const logits = [];
  for (let m = 0; m <= remaining; m++) {
    const C = n + m;
    let logChoose = 0;
    for (let j = 1; j <= n; j++) logChoose += Math.log((C - n + j) / j);
    const survive = n === 0 ? 0 : n * Math.log1p(-t);
    const deleted = m === 0 ? 0 : t === 0 ? -Infinity : m * Math.log(t);
    logits.push(masses[C] + logChoose + survive + deleted);
  }
  return normalizeLog(logits);
}

check('the H062 masses are exactly the negative binomial (k, q) recovered from them', () => {
  return priors.map(({ name, masses, nb }) => {
    const recomputed = masses.map((_, c) => nbLogPmf(c, nb.k, nb.q));
    return { prior: name, k: nb.k, q: nb.q, mu0: nb.mu0, max_log_difference: assertClose(recomputed, masses, name, 1e-9) };
  });
});

check('closed form = masses formula = forward-process enumeration on positive-probability events', () => {
  const rows = [];
  for (const { name, masses, nb, tail } of priors) {
    const events = [...INTERIOR.flatMap(t => [0, 1, 3, 10].map(n => [n, t])), [0, 1], [0, 0], [3, 0]];
    for (const [n, t] of events) for (const remaining of REMAINING) {
      const enumerated = enumeratePosterior(masses, n, t, remaining);
      const closed = levelPosteriorLaw(nb, n, t, remaining);
      const fromMasses = levelPosteriorFromMasses(masses, n, t, remaining);
      rows.push({ prior: name, n, t, remaining, closed_vs_enumerated: assertClose(closed, enumerated, `${name} n=${n} t=${t} r=${remaining}`),
        masses_vs_enumerated: assertClose(fromMasses, enumerated, `${name} masses n=${n} t=${t} r=${remaining}`), prior_tail_beyond_C_max: tail });
    }
  }
  return { events: rows.length, worst: Math.max(...rows.map(r => Math.max(r.closed_vs_enumerated, r.masses_vs_enumerated))) };
});

check('t = 1 is tested with n = 0 only, and there the law is the prior restricted to the capacity', () => {
  return priors.map(({ name, masses, nb }) => REMAINING.map(remaining =>
    assertClose(levelPosteriorLaw(nb, 0, 1, remaining), normalizeLog(masses.slice(0, remaining + 1)), `${name} r=${remaining}`)));
});

check('t = 0 with a finite residual: all mass at m = 0, positive m exactly zero', () => {
  for (const { nb } of priors) for (const n of [0, 2.5, 17]) for (const remaining of REMAINING) {
    const residual = Array.from({ length: remaining + 1 }, (_, m) => Math.sin(3 * m + n) * 4);
    const law = levelPosteriorLaw(nb, n, 0, remaining, residual);
    if (law[0] !== 1 || law.slice(1).some(p => p !== 0)) throw new Error(`t=0 n=${n} r=${remaining}: ${law.slice(0, 3)}`);
  }
  return 'ok';
});

check('renormalisation over the capacity: remaining = 0 gives [1]; every law sums to 1 on m = 0..remaining', () => {
  for (const { nb } of priors) for (const t of [0, ...INTERIOR, 1]) for (const n of t === 1 ? [0] : [0, 4.2, 30]) {
    const zero = levelPosteriorLaw(nb, n, t, 0);
    if (zero.length !== 1 || zero[0] !== 1) throw new Error(`remaining 0, t=${t}, n=${n}`);
    for (const remaining of REMAINING) {
      const law = levelPosteriorLaw(nb, n, t, remaining), sum = law.reduce((a, b) => a + b, 0);
      if (law.length !== remaining + 1 || Math.abs(sum - 1) > TOLERANCE) throw new Error(`t=${t} n=${n} r=${remaining}: sum ${sum}`);
    }
  }
  return 'ok';
});

check('real-valued n: mean and P(m = 0) lie between their values at floor(n) and ceil(n)', () => {
  const stats = law => ({ mean: law.reduce((s, p, m) => s + m * p, 0), p0: law[0] });
  for (const { nb } of priors) for (const t of INTERIOR) for (const n of [0.4, 2.5, 9.99, 33.3]) for (const remaining of [5, 40, 200]) {
    const [lo, mid, hi] = [Math.floor(n), n, Math.ceil(n)].map(x => stats(levelPosteriorLaw(nb, x, t, remaining)));
    const between = (a, x, b) => Math.min(a, b) - TOLERANCE <= x && x <= Math.max(a, b) + TOLERANCE;
    if (!between(lo.mean, mid.mean, hi.mean) || !between(lo.p0, mid.p0, hi.p0)) throw new Error(`n=${n} t=${t} r=${remaining}`);
  }
  return 'ok';
});

check('the untruncated deleted-count marginal is NB(k, t mu0 / (k + t mu0)) and differs from the conditional law at interior t', () => {
  return priors.map(({ name, masses, nb, tail }) => INTERIOR.map(t => {
    const D = 120, marginal = [];
    for (let d = 0; d <= D; d++) {
      let sum = 0;
      for (let C = d; C < masses.length; C++) {
        let logChoose = 0;
        for (let j = 1; j <= d; j++) logChoose += Math.log((C - d + j) / j);
        sum += Math.exp(masses[C] + logChoose + d * Math.log(t) + (C - d) * Math.log1p(-t));
      }
      marginal.push(sum);
    }
    const ratio = t * nb.mu0 / (nb.k + t * nb.mu0);
    const expected = marginal.map((_, d) => Math.exp(nbLogPmf(d, nb.k, ratio)));
    const difference = assertClose(marginal, expected, `${name} t=${t}`, TOLERANCE + Math.max(tail, 0));
    const conditional = Array.from({ length: D + 1 }, (_, m) => Math.exp(nbLogPmf(m, nb.k, t * nb.q)));
    const distinct = maxDiff(marginal, conditional);
    if (!(distinct > 1e-3)) throw new Error(`${name} t=${t}: marginal and conditional (n = 0) differ by only ${distinct}`);
    return { prior: name, t, marginal_vs_nb: difference, marginal_vs_conditional_n0: distinct, prior_tail_beyond_C_max: tail };
  }));
});

const failed = results.filter(r => !r.pass).length;
const out = { tool: 'h108-a1', checks: results.length, failed, results };
if (Bun.argv[2]) writeFileSync(Bun.argv[2], JSON.stringify(out, null, 1) + '\n');
console.log(`${results.length - failed} of ${results.length} checks passed`);
process.exitCode = failed ? 1 : 0;
