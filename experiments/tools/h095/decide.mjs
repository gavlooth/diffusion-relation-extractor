// H095 decision tool. usage: bun experiments/tools/h095/decide.mjs ENTRY TEST OUT_DIR
// TEST 1 (tier 2): reads OUT_DIR from run.sh; per reporting document each quantity is averaged over its
// states and differenced fitted minus zero residual; a paired document bootstrap (10,000 resamples,
// seeded, 95% percentile interval) in each of the two reads (fit seeds A and B, one key set); the noise
// bound is |seed A - seed B| of the point estimates. An effect counts when its interval excludes zero in
// its direction in both reads and the mean of the two points exceeds the bound. R2 (H092 review): target-0
// own reporting states split at the median share of covered facts relying on a slot with a hidden field.
// TEST 2 (tier 3): reads OUT_DIR/diag-{8094-rerun,final-A,final-B}/trace.jsonl from diagnose.sh.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , entryPath, testArg, out] = process.argv;
const test = Number(testArg);
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : null;
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
const SEEDS = ['A', 'B'];
const BINS = [[-Infinity, -10, '<=-10'], [-9, -5, '-9..-5'], [-4, -1, '-4..-1'], [0, 0, '0'], [1, 4, '1..4'], [5, 9, '5..9'], [10, Infinity, '>=10']];
const bin = d => BINS.find(([lo, hi]) => d >= lo && d <= hi)[2];
const MEASURES = ['answer_slots', 'answer_expected', 'opened', 'opened_expected', 'duplicates', 'resolved', 'unresolved', 'slots', 'empty_mass'];

function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
// stat(docs) over a resample of documents; returns [point, lo, hi].
function bootstrap(docs, stat, resamples = 10000, seed = 91) {
  const point = stat(docs);
  const draw = rng(seed), values = [];
  for (let b = 0; b < resamples; b++) {
    const sample = Array.from({ length: docs.length }, () => docs[Math.floor(draw() * docs.length)]);
    const v = stat(sample);
    if (v !== null && Number.isFinite(v)) values.push(v);
  }
  values.sort((a, b) => a - b);
  return [point, values[Math.floor(0.025 * values.length)] ?? null, values[Math.ceil(0.975 * values.length) - 1] ?? null];
}
const docMean = key => docs => mean(docs.map(d => d[key]).filter(v => v !== null));

// The share of a target-0 own state's covered facts that rely on a slot with a hidden field.
const hiddenShare = s => s.covered > 0 ? (s.covered - s.revealed_covered) / s.covered : 0;
// Target-0 own reporting states split at the median share (rank split; ties by record hash, call).
function medianHalves(states) {
  const own0 = states.filter(s => s.branch === 'own' && s.target === 0)
    .sort((a, b) => hiddenShare(a) - hiddenShare(b) || a.record_sha256.localeCompare(b.record_sha256) || a.call - b.call);
  const cut = Math.floor(own0.length / 2);
  return { low: new Set(own0.slice(0, cut)), high: new Set(own0.slice(cut)), median: own0.length ? hiddenShare(own0[cut]) : null, states: own0.length };
}
function perDocument(states, halves) {
  const by = new Map();
  for (const s of states) { if (!by.has(s.record_sha256)) by.set(s.record_sha256, []); by.get(s.record_sha256).push(s); }
  return [...by.values()].map(ss => {
    const scored = ss.filter(s => s.target !== null);
    const zero = scored.filter(s => s.target === 0);
    const rise = xs => xs.length ? mean(xs.map(s => s.law.p0 - s.prior.p0)) : null;
    return {
      p0: rise(zero), nll: scored.length ? mean(scored.map(s => s.law.nll - s.prior.nll)) : null,
      rps: scored.length ? mean(scored.map(s => s.law.rps - s.prior.rps)) : null,
      bias_fitted: scored.length ? mean(scored.map(s => s.law.mean - s.target)) : null,
      bias_zero: scored.length ? mean(scored.map(s => s.prior.mean - s.target)) : null,
      p0_fitted: zero.length ? mean(zero.map(s => s.law.p0)) : null, p0_zero: zero.length ? mean(zero.map(s => s.prior.p0)) : null,
      high: rise(ss.filter(s => halves.high.has(s))), low: rise(ss.filter(s => halves.low.has(s))),
    };
  });
}
const r2stat = docs => { const h = mean(docs.map(d => d.high).filter(v => v !== null)), l = mean(docs.map(d => d.low).filter(v => v !== null)); return h === null || l === null ? null : h - l; };
const binMeans = (states, value) => { const out = {}; for (const s of states) { const v = value(s); if (v !== null && v !== undefined) (out[bin(s.slots_minus_gold)] ??= []).push(v); }
  return Object.fromEntries(BINS.map(([, , name]) => name).filter(name => out[name]).map(name => [name, { states: out[name].length, mean: mean(out[name]) }])); };

function tableBy(states, keyOf) {
  const groups = {};
  for (const s of states) (groups[keyOf(s)] ??= []).push(s);
  return Object.fromEntries(Object.entries(groups).sort().map(([k, ss]) => [k, { states: ss.length, documents: new Set(ss.map(s => s.record_sha256)).size }]));
}

function tier2() {
  const stopped = existsSync(join(out, 'stopped')) ? readFileSync(join(out, 'stopped'), 'utf8').trim() : null;
  const read = name => lines(join(out, `${name}.jsonl`));
  const reads = ['fwd', 'r1-own', ...SEEDS.map(s => `r2-own-${s}`), ...SEEDS.map(s => `report-${s}-own`)];
  const laws = SEEDS.flatMap(s => [`report-${s}-forward`, `stop-${s}-forward`, `stop-${s}-own`]);
  const loaded = Object.fromEntries([...reads, ...laws].map(name => [name, read(name)]));
  const complete = name => loaded[name]?.some(l => l.kind === 'read_complete' || l.kind === 'law_complete');
  const fits = Object.fromEntries([...SEEDS.map(s => `fit1-${s}`), ...SEEDS.map(s => `final-${s}`)].map(name => [name, lines(join(out, `${name}-log.jsonl`))]));
  const states = name => (loaded[name] ?? []).filter(l => l.kind === 'count_state');
  // Capped rollouts: documents whose last own state sits at their cap (max_calls - 1 of their microbatch).
  const capped = name => { const last = new Map(); for (const s of states(name).filter(s => s.branch === 'own')) last.set(s.record_sha256, Math.max(last.get(s.record_sha256) ?? 0, s.call));
    const caps = new Map(); for (const p of (loaded[name] ?? []).filter(l => l.kind === 'read_progress')) for (let i = 0; i < p.documents; i++) caps.set(`${p.batch}:${i}`, p.max_calls - 1);
    const start = (loaded[name] ?? []).find(l => l.kind === 'read_start');
    return start?.caps?.some(c => c !== null) ? { documents: last.size, at_largest_cap: [...last.values()].filter(c => c >= Math.max(...start.caps.filter(c => c !== null))).length } : null; };
  const shape = {
    reads: Object.fromEntries(reads.filter(complete).map(name => {
      const st = states(name), done = loaded[name].find(l => l.kind === 'read_complete');
      return [name, { seconds: done.seconds, peak_committed_bytes: done.cuda_memory?.peak_committed_bytes ?? null, documents: done.documents, states: done.states,
        by_source: tableBy(st, s => s.source), by_branch: tableBy(st, s => s.branch), by_slots_minus_trusted: tableBy(st, s => bin(s.slots_minus_gold)),
        with_target: st.filter(s => s.target !== null).length, target_zero: st.filter(s => s.target === 0).length, beyond_capacity: st.filter(s => s.beyond_capacity).length,
        capped: capped(name),
        // Reported only: the state inputs (measures and their change) by bin; fits report gates and weight norms (fit_chosen.input_groups).
        measures_by_slots_minus_trusted: Object.fromEntries(MEASURES.map(k => [k, binMeans(st, s => s.measures?.[k] ?? null)])),
        change_by_slots_minus_trusted: Object.fromEntries(MEASURES.map(k => [k, binMeans(st, s => s.branch === 'own' ? (s.change?.[k] ?? null) : null)])) }];
    })),
    fits: Object.fromEntries(Object.entries(fits).filter(([, l]) => l).map(([name, l]) => [name, {
      start: l.find(x => x.kind === 'fit_start'), passes: l.filter(x => x.kind === 'fit_pass').map(x => ({ pass: x.pass, fit_nll: x.fit_nll, stopping_nll: x.stopping_nll, seconds: x.seconds })),
      chosen: l.find(x => x.kind === 'fit_chosen'), complete: l.find(x => x.kind === 'fit_complete') }])),
  };
  if (stopped === 'HANG' || stopped === 'COST_TOO_HIGH') return { verdict: stopped, shape };
  if (stopped || ![...reads, ...laws].every(complete) || !Object.values(shape.fits).every(f => f.complete) || Object.keys(shape.fits).length !== 4) return { verdict: 'NOT_MEASURED', reason: stopped ?? 'a read, law or fit is missing', shape };
  const quantities = { p0: [docMean('p0'), +1], nll: [docMean('nll'), -1], rps: [docMean('rps'), -1], r2: [r2stat, -1] };
  const perRead = {}, r2table = {}, bias = {}, byBin = {}, stopping = {};
  let target0Own = Infinity;
  for (const s of SEEDS) {
    const st = [...states(`report-${s}-forward`), ...states(`report-${s}-own`)].filter(l => l.part === 'reporting');
    const halves = medianHalves(st);
    target0Own = Math.min(target0Own, halves.states);
    const docs = perDocument(st, halves);
    perRead[s] = Object.fromEntries(Object.entries(quantities).map(([q, [stat]]) => [q, bootstrap(q === 'r2' ? docs.filter(d => d.high !== null || d.low !== null) : docs.filter(d => d[q] !== null), stat)]));
    const half = set => ({ states: set.size, documents: new Set([...set].map(x => x.record_sha256)).size,
      share_range: set.size ? [Math.min(...[...set].map(hiddenShare)), Math.max(...[...set].map(hiddenShare))] : null,
      p0_zero: mean([...set].map(x => x.prior.p0)), p0_fitted: mean([...set].map(x => x.law.p0)) });
    r2table[s] = { target0_own_states: halves.states, median_share: halves.median, low: half(halves.low), high: half(halves.high) };
    bias[s] = { fitted: docMean('bias_fitted')(docs), zero_residual: docMean('bias_zero')(docs), p0_target0_fitted: docMean('p0_fitted')(docs), p0_target0_zero: docMean('p0_zero')(docs) };
    const bins = {};
    for (const x of st.filter(x => x.target !== null)) {
      const b = (bins[bin(x.slots_minus_gold)] ??= { states: 0, target0: 0, p0_fitted: [], p0_zero: [], nll: [], rps: [], bias_fitted: [], bias_zero: [] });
      b.states++; b.nll.push(x.law.nll - x.prior.nll); b.rps.push(x.law.rps - x.prior.rps); b.bias_fitted.push(x.law.mean - x.target); b.bias_zero.push(x.prior.mean - x.target);
      if (x.target === 0) { b.target0++; b.p0_fitted.push(x.law.p0); b.p0_zero.push(x.prior.p0); }
    }
    byBin[s] = Object.fromEntries(BINS.map(([, , name]) => name).filter(name => bins[name]).map(name => [name, Object.fromEntries(Object.entries(bins[name]).map(([q, v]) => [q, Array.isArray(v) ? mean(v) : v]))]));
    const stop = [...states(`stop-${s}-forward`), ...states(`stop-${s}-own`)].filter(x => x.target !== null);
    stopping[s] = { fitted_nll: binMeans(stop, x => x.law.nll), zero_residual_nll: binMeans(stop, x => x.prior.nll) };
  }
  const decided = {};
  for (const [q, [, direction]] of Object.entries(quantities)) {
    const points = Object.fromEntries(Object.entries(perRead).map(([seed, v]) => [seed, v[q][0]]));
    const noise = Math.abs(points.A - points.B);
    const pooled = mean(Object.values(points));
    const excludes = sign => Object.values(perRead).every(v => v[q][1] !== null && (sign > 0 ? v[q][1] > 0 : v[q][2] < 0));
    decided[q] = { points, intervals: Object.fromEntries(Object.entries(perRead).map(([seed, v]) => [seed, [v[q][1], v[q][2]]])), noise_bound: noise, mean_of_two: pooled,
      counts_predicted: excludes(direction) && Math.abs(pooled) > noise && Math.sign(pooled) === direction,
      counts_wrong_way: excludes(-direction) && Math.abs(pooled) > noise && Math.sign(pooled) === -direction };
  }
  let verdict;
  if (target0Own < 20) verdict = 'NOT_MEASURED';
  else if (decided.nll.counts_wrong_way || decided.rps.counts_wrong_way) verdict = 'WORSE';
  else if (decided.r2.counts_wrong_way) verdict = 'PREMATURE';
  else if (decided.p0.counts_predicted && decided.nll.counts_predicted) verdict = 'FITS';
  else verdict = 'NO_EFFECT';
  return { verdict, decided, r2: r2table, signed_bias: bias, by_slots_minus_trusted: byBin, stopping_nll_by_slots_minus_trusted: stopping, shape };
}

function tier3() {
  const tartu = JSON.parse(readFileSync(new URL('../../results/H089-tartu-trusted.json', import.meta.url)));
  const key = (s, o, r) => `${s}|${o}|${r}`;
  const matched = represented => {
    const entity = span => tartu.entities.filter(e => e.mentions.some(([a, b]) => a === span[0] && b === span[1])).map(e => e.id);
    const got = new Set(represented.flatMap(([subject, predicate, object]) => entity(subject).flatMap(s => entity(object).map(o => key(s, o, predicate)))));
    return new Set(tartu.trusted_facts.map(([s, o, r]) => key(s, o, r)).filter(k => got.has(k)));
  };
  const diag = name => {
    const trace = lines(join(out, `diag-${name}`, 'trace.jsonl'));
    const exit = existsSync(join(out, `diag-${name}`, 'exit.txt')) ? readFileSync(join(out, `diag-${name}`, 'exit.txt'), 'utf8').trim() : null;
    return { trace: (trace ?? []).filter(t => t.kind === 'extract_opening'), calls: (trace ?? []).filter(t => t.kind === 'extract_call'), exit };
  };
  const rerun = diag('8094-rerun');
  const finalOf = trajectory => { const rows = rerun.trace.filter(t => t.trajectory === trajectory); return rows.length ? matched(rows.at(-1).represented ?? []) : new Set(); };
  const copy = name => {
    const d = diag(name);
    if (!d.trace.length) return { verdict: 'NOT_MEASURED', exit: d.exit };
    const rows = [...new Set(d.trace.map(t => t.trajectory))].sort((a, b) => a - b).map(trajectory => {
      const calls = d.trace.filter(t => t.trajectory === trajectory);
      const stop = calls.find(t => t.decision === 'NaturalStop');
      const at = stop ? matched(stop.represented ?? []) : null;
      const before = finalOf(trajectory);
      return { trajectory, trace: calls.map(t => ({ call: t.call, slots: t.slots, n_hat: t.n_hat, empty_mass: t.empty_mass, mu: t.mu, p_zero: t.p_zero, c_star: t.c_star, u: t.u, decision: t.decision })),
        stop: stop ? { call: stop.call, slots: stop.slots, n_hat: stop.n_hat, fully_revealed: (stop.represented ?? []).length, trusted_matched: at.size, trusted: tartu.trusted_facts.length,
          unfitted_rerun_matched: before.size, lost: [...before].filter(k => !at.has(k)).length } : null,
        last: { call: calls.at(-1).call, slots: calls.at(-1).slots, decision: calls.at(-1).decision } };
    });
    const stops = rows.filter(r => r.stop);
    const verdict = !stops.length ? 'NO_STOP' : stops.every(r => r.stop.lost === 0) ? 'STOPS' : 'STOPS_WITH_LOSS';
    return { verdict, exit: d.exit, lost: stops.reduce((a, r) => a + r.stop.lost, 0), widest: Math.max(...d.trace.map(t => t.slots)), rows };
  };
  const copies = { 'final-A': copy('final-A'), 'final-B': copy('final-B') };
  const order = ['NOT_MEASURED', 'NO_STOP', 'STOPS_WITH_LOSS', 'STOPS'];
  const verdict = Object.values(copies).map(c => c.verdict).sort((a, b) => order.indexOf(a) - order.indexOf(b))[0];
  return { verdict, copies, unfitted_rerun: { exit: rerun.exit, widest: rerun.trace.length ? Math.max(...rerun.trace.map(t => t.slots)) : null,
    rows: [...new Set(rerun.trace.map(t => t.trajectory))].map(trajectory => ({ trajectory, fully_revealed_trusted_matched: finalOf(trajectory).size,
      last: rerun.trace.filter(t => t.trajectory === trajectory).at(-1) && (({ call, slots, n_hat, mu, p_zero, c_star, decision }) => ({ call, slots, n_hat, mu, p_zero, c_star, decision }))(rerun.trace.filter(t => t.trajectory === trajectory).at(-1)) })) } };
}

const result = test === 1 ? tier2() : test === 2 ? tier3() : (() => { throw new Error('TEST is 1 (tier 2) or 2 (tier 3)'); })();
console.log(JSON.stringify({ entry: entryPath, test, ...result }, null, 1));
