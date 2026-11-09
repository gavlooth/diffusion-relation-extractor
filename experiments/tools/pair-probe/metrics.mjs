// Document-level statistics are the sampling unit; anchors never become bootstrap units.
export function mean(values) {
  if (!values.length) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}
export function logSumExp(values) {
  const maximum = Math.max(...values);
  return maximum + Math.log(values.reduce((sum, value) => sum + Math.exp(value - maximum), 0));
}
export function anchorMetrics(scores, positive) {
  if (scores.length !== positive.length || scores.some(x => !Number.isFinite(x))) throw new Error('invalid entity scores');
  const yes = [], no = [];
  positive.forEach((value, index) => (value ? yes : no).push(index));
  if (!yes.length || !no.length) throw new Error('anchor needs known-positive and known-false entities');
  let wins = 0;
  for (const p of yes) for (const n of no) wins += scores[p] > scores[n] ? 1 : scores[p] === scores[n] ? 0.5 : 0;
  // Candidate order is fixed by entity ID. Tied maxima use the earliest entity.
  let best = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
  const ce = logSumExp(scores) - logSumExp(yes.map(i => scores[i]));
  return { auc: wins / (yes.length * no.length), top1: Number(positive[best]), union_ce: ce, correct_probability: Math.exp(-ce) };
}
export function documentMetrics(anchors) {
  if (!anchors.length) return null;
  const metrics = anchors.map(anchor => anchorMetrics(anchor.scores, anchor.positive));
  return Object.fromEntries(Object.keys(metrics[0]).map(key => [key, mean(metrics.map(metric => metric[key]))]));
}
export function random(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6D2B79F5;
    let t = Math.imul(state ^ state >>> 15, 1 | state);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
export function pairedBootstrap(differences, { samples = 10000, seed = 20261107 } = {}) {
  if (!differences.length || differences.some(value => !Number.isFinite(value))) throw new Error('bootstrap needs finite paired documents');
  const rng = random(seed), draws = new Float64Array(samples), n = differences.length;
  for (let draw = 0; draw < samples; draw++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += differences[Math.floor(rng() * n)];
    draws[draw] = sum / n;
  }
  draws.sort();
  const quantile = p => {
    const at = (samples - 1) * p, lo = Math.floor(at);
    return draws[lo] + (draws[Math.ceil(at)] - draws[lo]) * (at - lo);
  };
  return { estimate: mean(differences), ci95: [quantile(0.025), quantile(0.975)], documents: n, samples, seed };
}
export function verdict(auc, top1, seedDifferences, documents = 128) {
  if (documents < 112) return { verdict: 'INCONCLUSIVE', reason: 'fewer than 112 valid held-out documents (87.5% of 128); no replacement or held-out tuning' };
  if (auc.ci95[1] < 0.03 || top1.ci95[1] < 0) return { verdict: 'KILLED', reason: top1.ci95[1] < 0 ? 'clear adverse top-1 move' : 'AUC upper confidence bound below 0.03' };
  if (auc.ci95[0] > 0 && auc.estimate >= 0.03 && seedDifferences.length === 3 && seedDifferences.every(value => value > 0)) {
    return { verdict: 'SURVIVES', reason: 'positive paired interval, AUC effect at least 0.03, all three seed differences positive, no clear top-1 harm' };
  }
  return { verdict: 'INCONCLUSIVE', reason: 'survival and killing criteria both unmet' };
}
