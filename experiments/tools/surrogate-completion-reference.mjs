// Independent finite arithmetic for H042. No model backend, data loading or GPU.
import assert from 'node:assert/strict';

const sum = xs => xs.reduce((a, b) => a + b, 0);
const logSum = xs => {
  const maximum = Math.max(...xs);
  return maximum === -Infinity ? maximum : maximum + Math.log(sum(xs.map(x => Math.exp(x - maximum))));
};
const close = (a, b, label) => assert.ok(Math.abs(a - b) <= 2e-12 * (1 + Math.abs(b)), `${label}: ${a} != ${b}`);

// Two encodings of A, one positive NONE, and a single canonical EMPTY.
// Correlated roots make multiplying unconditional slot complements wrong.
const roots = [.37, .63];
const slot = [
  [[.11, .19, .23, .17, .30], [.32, .12, .08, .21, .27]],
  [[.09, .25, .16, .31, .19], [.21, .07, .24, .13, .35]],
];
const canonical = ['EMPTY', 'A', 'A', 'B', 'positive-NONE'];
const forbidden = new Set(['B']);
const observed = value => value === 'A' || value === 'positive-NONE';

export function checkSurrogateCompletionArithmetic() {
  const joint = new Map();
  for (let z = 0; z < roots.length; z++) {
    for (let a = 0; a < canonical.length; a++) for (let b = 0; b < canonical.length; b++) {
      const key = JSON.stringify([canonical[a], canonical[b]]);
      joint.set(key, (joint.get(key) ?? 0) + roots[z] * slot[0][z][a] * slot[1][z][b]);
    }
  }
  close(sum([...joint.values()]), 1, 'canonical full mass');
  const evidence = key => observed(JSON.parse(key)[0]);
  const allowed = key => JSON.parse(key).every(value => !forbidden.has(value));
  const pb = sum([...joint].filter(([key]) => evidence(key)).map(([, p]) => p));
  const zbn = sum([...joint].filter(([key]) => evidence(key) && allowed(key)).map(([, p]) => p));
  const factorized = sum(roots.map((root, z) => root * sum(slot[0][z].map((p, i) => observed(canonical[i]) && !forbidden.has(canonical[i]) ? p : 0))
    * sum(slot[1][z].map((p, i) => !forbidden.has(canonical[i]) ? p : 0))));
  close(factorized, zbn, 'shared-root complement normalizer');
  const qn = new Map([...joint].filter(([key]) => evidence(key) && allowed(key)).map(([key, p]) => [key, p / zbn]));
  close(sum([...qn.values()]), 1, 'normalized genuine-negative proposal');
  for (const [key, p] of qn) close(Math.log(p), Math.log(joint.get(key)) - Math.log(zbn), 'canonical log q_N');
  assert.ok(qn.has(JSON.stringify(['A', 'EMPTY'])), 'unknown stays able to be EMPTY');
  assert.ok(qn.has(JSON.stringify(['A', 'positive-NONE'])), 'positive NONE is not EMPTY');
  const marginalAllowed = q => sum(roots.map((root, z) => root * sum(slot[q][z].map((p, i) => !forbidden.has(canonical[i]) ? p : 0))));
  assert.ok(Math.abs(marginalAllowed(0) * marginalAllowed(1) - sum([...joint].filter(([key]) => allowed(key)).map(([, p]) => p))) > 1e-5,
    'fixture detects unconditional-complement multiplication');

  const support = [...qn.keys()];
  // Duplicate occurrence scores must be averaged, not summed or exponentiated separately.
  const occurrences = [{key: support[0], score: 1}, {key: support[1], score: 3}, {key: support[0], score: 5}, {key: support[2], score: 2}];
  const grouped = new Map();
  for (const {key, score} of occurrences) {
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(score);
  }
  const rows = [...grouped].map(([key, scores]) => ({key, mean: sum(scores) / scores.length}));
  const normalizer = logSum(rows.map(row => -row.mean));
  for (const row of rows) { row.logR = -row.mean - normalizer; row.r = Math.exp(row.logR); }
  close(rows[0].mean, 3, 'duplicate mean score');
  close(rows[0].r, rows[1].r, 'multiplicity does not alter equal-score Gibbs weights');
  close(sum(rows.map(row => row.r)), 1, 'restricted support normalized');
  const optimum = sum(rows.map(row => row.r * (row.mean + row.logR)));
  close(optimum, -normalizer, 'estimated restricted optimum');
  const alternatives = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [.2, .3, .5]];
  for (const r of alternatives) {
    const value = sum(rows.map((row, i) => r[i] ? r[i] * (row.mean + Math.log(r[i])) : 0));
    assert.ok(value >= optimum - 2e-12, 'Gibbs minimizes estimated restricted objective');
  }
  // Fresh costs deliberately reverse the selecting ranking: selection improvement
  // is not guaranteed out of sample, and cannot substitute for fresh GPU scoring.
  const fresh = [2, 1, 9];
  const directedFresh = sum(rows.map((row, i) => row.r * (fresh[i] + row.logR)));
  const uniformFresh = sum(fresh) / rows.length - Math.log(rows.length);
  assert.ok(directedFresh > uniformFresh, 'fixture exposes selecting-noise overfit');

  const c = new Map(support.map((key, i) => [key, .7 + .43 * i]));
  const globalLogZ = logSum(support.map(key => -c.get(key)));
  const expression = sum(rows.map(row => row.r * (c.get(row.key) + row.logR)));
  const kl = sum(rows.map(row => row.r * (row.logR + c.get(row.key) + globalLogZ)));
  close(expression, -globalLogZ + kl, 'conditional-support variational identity');
  assert.ok(expression >= -globalLogZ - 2e-12, 'conditional-support upper inequality');
  const entropy = -sum(rows.map(row => row.r * row.logR));
  assert.ok(entropy <= Math.log(4) + 2e-12, 'finite support entropy cap');
  const point = [{...rows[0], r: 1, logR: 0}];
  close(sum(point.map(row => row.r * row.logR)), 0, 'canonical singleton entropy');

  // Direct numerical witness for E_U F(r_U) = F(mean r_U) + I(X;U).
  const laws = [[.8, .1, .1], [.1, .4, .5]];
  const mean = laws[0].map((_, i) => sum(laws.map(r => r[i])) / laws.length);
  const f = r => sum(r.map((p, i) => p * (fresh[i] + Math.log(p))));
  const information = sum(laws.map(r => sum(r.map((p, i) => p * Math.log(p / mean[i]))))) / laws.length;
  close(sum(laws.map(f)) / laws.length, f(mean) + information, 'random support information cost');

  // One unknown assignment from each independent pool, not each fresh score.
  const disagreement = keys => sum(keys.flatMap((left, i) => keys.slice(i + 1).map(right => Number(left !== right)))) / (keys.length * (keys.length - 1) / 2);
  close(disagreement(['EMPTY', 'EMPTY', 'A', 'A']), 2 / 3, 'six dependent pair indicators averaged within document');
  close(disagreement(['[]', '[]', '[]', '[]']), 0, 'no unknown slots have zero collision diversity');
  close(disagreement(['EMPTY', 'A', 'positive-NONE', 'B']), 1, 'all distinct unknown assignments');
  return {canonicalOutcomes: joint.size, acceptedOutcomes: qn.size, pb, zbn, predictedAcceptance: zbn / pb,
    expectedProposalsForFour: 4 * pb / zbn, duplicateOccurrences: occurrences.length - rows.length,
    entropy, estimatedOptimum: optimum, directedFresh, uniformFresh, conditionalExpression: expression, kl, information};
}

if (import.meta.main) console.log(JSON.stringify(checkSurrogateCompletionArithmetic(), null, 2));
