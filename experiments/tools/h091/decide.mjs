// H091 decision tool. usage: bun experiments/tools/h091/decide.mjs ENTRY TEST OUT_DIR
// TEST 1 (tier 2): reads OUT_DIR from run.sh; per reporting document each quantity is averaged over its
// states and differenced fitted minus zero residual; a paired document bootstrap (10,000 resamples,
// seeded, 95% percentile interval) in each of the four reads (seeds A, B x key sets A, B); the noise bound
// is the largest seed or key-set difference of point estimates. An effect counts when its interval
// excludes zero in its direction in all four reads and the mean of the four points exceeds the bound.
// TEST 2 (tier 3): reads OUT_DIR/diag-{8094-rerun,final-A,final-B}/trace.jsonl from diagnose.sh.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , entryPath, testArg, out] = process.argv;
const test = Number(testArg);
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : null;
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
const SEEDS = ['A', 'B'], KEYS = ['A', 'B'];
const BINS = [[-Infinity, -10, '<=-10'], [-9, -5, '-9..-5'], [-4, -1, '-4..-1'], [0, 0, '0'], [1, 4, '1..4'], [5, 9, '5..9'], [10, Infinity, '>=10']];
const bin = d => BINS.find(([lo, hi]) => d >= lo && d <= hi)[2];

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

function perDocument(states) {
  const by = new Map();
  for (const s of states) { if (!by.has(s.record_sha256)) by.set(s.record_sha256, []); by.get(s.record_sha256).push(s); }
  return [...by.values()].map(ss => {
    const scored = ss.filter(s => s.target !== null);
    const zero = scored.filter(s => s.target === 0);
    const own0 = zero.filter(s => s.branch === 'own');
    const revealed = own0.filter(s => s.revealed_covered === s.gold), hidden = own0.filter(s => s.revealed_covered < s.gold);
    const rise = xs => xs.length ? mean(xs.map(s => s.law.p0 - s.prior.p0)) : null;
    return {
      p0: rise(zero), nll: scored.length ? mean(scored.map(s => s.law.nll - s.prior.nll)) : null,
      rps: scored.length ? mean(scored.map(s => s.law.rps - s.prior.rps)) : null,
      bias_fitted: scored.length ? mean(scored.map(s => s.law.mean - s.target)) : null,
      bias_zero: scored.length ? mean(scored.map(s => s.prior.mean - s.target)) : null,
      p0_fitted: zero.length ? mean(zero.map(s => s.law.p0)) : null, p0_zero: zero.length ? mean(zero.map(s => s.prior.p0)) : null,
      hidden: rise(hidden), revealed: rise(revealed),
      hidden_facts: own0.reduce((a, s) => a + (s.gold - s.revealed_covered), 0), revealed_facts: own0.reduce((a, s) => a + s.revealed_covered, 0),
    };
  });
}
const r2stat = docs => { const h = mean(docs.map(d => d.hidden).filter(v => v !== null)), r = mean(docs.map(d => d.revealed).filter(v => v !== null)); return h === null || r === null ? null : h - r; };

function tableBy(states, keyOf) {
  const groups = {};
  for (const s of states) (groups[keyOf(s)] ??= []).push(s);
  return Object.fromEntries(Object.entries(groups).sort().map(([k, ss]) => [k, { states: ss.length, documents: new Set(ss.map(s => s.record_sha256)).size }]));
}

function tier2() {
  const stopped = existsSync(join(out, 'stopped')) ? readFileSync(join(out, 'stopped'), 'utf8').trim() : null;
  const read = name => lines(join(out, `${name}.jsonl`));
  const reads = ['r1-forward', 'r1-own', ...SEEDS.map(s => `r2-own-${s}`), ...SEEDS.flatMap(s => KEYS.flatMap(k => [`report-${s}-${k}-forward`, `report-${s}-${k}-own`]))];
  const loaded = Object.fromEntries(reads.map(name => [name, read(name)]));
  const complete = name => loaded[name]?.some(l => l.kind === 'read_complete');
  const fits = Object.fromEntries([...SEEDS.map(s => `fit1-${s}`), ...SEEDS.map(s => `final-${s}`)].map(name => [name, lines(join(out, `${name}-log.jsonl`))]));
  const shape = {
    reads: Object.fromEntries(reads.filter(complete).map(name => {
      const states = loaded[name].filter(l => l.kind === 'count_state'), done = loaded[name].find(l => l.kind === 'read_complete');
      return [name, { seconds: done.seconds, peak_committed_bytes: done.cuda_memory?.peak_committed_bytes ?? null, documents: done.documents, states: done.states,
        by_source: tableBy(states, s => s.source), by_branch: tableBy(states, s => s.branch), by_slots_minus_trusted: tableBy(states, s => bin(s.slots_minus_gold)),
        with_target: states.filter(s => s.target !== null).length, beyond_capacity: states.filter(s => s.beyond_capacity).length }];
    })),
    fits: Object.fromEntries(Object.entries(fits).filter(([, l]) => l).map(([name, l]) => [name, {
      start: l.find(x => x.kind === 'fit_start'), passes: l.filter(x => x.kind === 'fit_pass').map(x => ({ pass: x.pass, fit_nll: x.fit_nll, stopping_nll: x.stopping_nll, seconds: x.seconds })),
      chosen: l.find(x => x.kind === 'fit_chosen'), complete: l.find(x => x.kind === 'fit_complete') }])),
  };
  if (stopped === 'HANG' || stopped === 'COST_TOO_HIGH') return { verdict: stopped, shape };
  if (stopped || !reads.every(complete) || !Object.values(shape.fits).every(f => f.complete) || Object.keys(shape.fits).length !== 4) return { verdict: 'NOT_MEASURED', reason: stopped ?? 'a read or fit is missing', shape };
  const quantities = { p0: [docMean('p0'), +1], nll: [docMean('nll'), -1], rps: [docMean('rps'), -1], r2: [r2stat, -1] };
  const perRead = {}, r2table = {}, bias = {}, byBin = {};
  let r2documents = Infinity;
  for (const s of SEEDS) for (const k of KEYS) {
    const states = [...loaded[`report-${s}-${k}-forward`], ...loaded[`report-${s}-${k}-own`]].filter(l => l.kind === 'count_state' && l.part === 'reporting');
    const docs = perDocument(states);
    perRead[`${s}${k}`] = Object.fromEntries(Object.entries(quantities).map(([q, [stat]]) => [q, bootstrap(q === 'r2' ? docs.filter(d => d.hidden !== null || d.revealed !== null) : docs.filter(d => d[q] !== null), stat)]));
    r2documents = Math.min(r2documents, docs.filter(d => d.hidden !== null).length, docs.filter(d => d.revealed !== null).length);
    r2table[`${s}${k}`] = { hidden_class_documents: docs.filter(d => d.hidden !== null).length, revealed_class_documents: docs.filter(d => d.revealed !== null).length,
      hidden_only_facts: docs.reduce((a, d) => a + d.hidden_facts, 0), fully_revealed_facts: docs.reduce((a, d) => a + d.revealed_facts, 0),
      p0_rise_hidden: docMean('hidden')(docs), p0_rise_revealed: docMean('revealed')(docs) };
    bias[`${s}${k}`] = { fitted: docMean('bias_fitted')(docs), zero_residual: docMean('bias_zero')(docs), p0_target0_fitted: docMean('p0_fitted')(docs), p0_target0_zero: docMean('p0_zero')(docs) };
    const bins = {};
    for (const st of states.filter(x => x.target !== null)) {
      const b = (bins[bin(st.slots_minus_gold)] ??= { states: 0, target0: 0, p0_fitted: [], p0_zero: [], nll: [], rps: [], bias_fitted: [], bias_zero: [] });
      b.states++; b.nll.push(st.law.nll - st.prior.nll); b.rps.push(st.law.rps - st.prior.rps); b.bias_fitted.push(st.law.mean - st.target); b.bias_zero.push(st.prior.mean - st.target);
      if (st.target === 0) { b.target0++; b.p0_fitted.push(st.law.p0); b.p0_zero.push(st.prior.p0); }
    }
    byBin[`${s}${k}`] = Object.fromEntries(BINS.map(([, , name]) => name).filter(name => bins[name]).map(name => [name, Object.fromEntries(Object.entries(bins[name]).map(([q, v]) => [q, Array.isArray(v) ? mean(v) : v]))]));
  }
  const decided = {};
  for (const [q, [, direction]] of Object.entries(quantities)) {
    const points = Object.fromEntries(Object.entries(perRead).map(([read, v]) => [read, v[q][0]]));
    const noise = Math.max(...KEYS.map(k => Math.abs(points[`A${k}`] - points[`B${k}`])), ...SEEDS.map(s => Math.abs(points[`${s}A`] - points[`${s}B`])));
    const pooled = mean(Object.values(points));
    const excludes = sign => Object.values(perRead).every(v => v[q][1] !== null && (sign > 0 ? v[q][1] > 0 : v[q][2] < 0));
    decided[q] = { points, intervals: Object.fromEntries(Object.entries(perRead).map(([read, v]) => [read, [v[q][1], v[q][2]]])), noise_bound: noise, mean_of_four: pooled,
      counts_predicted: excludes(direction) && Math.abs(pooled) > noise && Math.sign(pooled) === direction,
      counts_wrong_way: excludes(-direction) && Math.abs(pooled) > noise && Math.sign(pooled) === -direction };
  }
  let verdict;
  if (r2documents < 20) verdict = 'NOT_MEASURED';
  else if (decided.nll.counts_wrong_way || decided.rps.counts_wrong_way) verdict = 'WORSE';
  else if (decided.r2.counts_wrong_way) verdict = 'PREMATURE';
  else if (decided.p0.counts_predicted && decided.nll.counts_predicted) verdict = 'FITS';
  else verdict = 'NO_EFFECT';
  return { verdict, decided, r2: r2table, r2_minimum_class_documents: r2documents, signed_bias: bias, by_slots_minus_trusted: byBin, shape };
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
