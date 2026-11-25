#!/usr/bin/env bun
// H089 tier 2 decision (H088 with the critic's R1-R3): the one-document Tartu diagnostic after 4 and 8 mixed
// updates with the new own-state count coverage, against the recorded 8094 diagnostic on row-calls above the
// trusted count by 10-slot bins, the same-session rerun of 8094 as the noise bound; delivered count targets per
// update (R1), the residual's added log-odds at m = 0 against the zero-residual prior (R2), and the facts a
// stopping row leaves unmatched (R3). Prints one JSON decision on stdout.
// Usage: bun experiments/tools/h089/decide.mjs ENTRY 1 OUT_DIR
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { validateEntryFile } from '../validate-entry.mjs';
import { bins, shape, difference, training, TRUSTED, BIN } from '../h086/decide.mjs';

export const START = 8094, UPDATES = 8, MID = 8098, END = 8102;
export const MODEL_SHA256 = 'e2531eff1f78badea10e89bec878e26a21916eaef6186402c93e8537ffb1f88b';
const RESULTS = join(import.meta.dir, '..', '..', 'results');
export const BASELINE = join(RESULTS, 'H087-diagnostic-8094-trace.jsonl');
export const BASELINE_SHA256 = 'a4e455a755c6bada353a72b4a3a80b31a61c15e9a18fc86786148b193ba96d6d';
export const TARTU = join(RESULTS, 'H089-tartu-trusted.json');
export const TARTU_SHA256 = 'f2a6e00d8d14040124b5f1eb5e35c0b90cade81410afda296b86ec4de2519478';
export const NEEDED_NATS = [2.25, 3.91];
const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
const finite = x => typeof x === 'number' && Number.isFinite(x);
const logit = p => Math.log(p / (1 - p));

// The pinned H070 prior for Tartu (redocred, en, its UTF-8 bytes), as h070_total_count_log_masses.
export function priorP0(utf8Bytes) {
  const eta = 2.9733204268080007 + 0.18843272533364938 + 0.3541344639073885 * (Math.log(Math.max(1, utf8Bytes)) - 6.571259329415561) / 0.7309000592728985;
  const mu = Math.exp(eta), r = Math.exp(1.3617281788779798);
  const masses = [r * Math.log(r / (r + mu))];
  for (let c = 0; c < 600; c++) masses.push(masses[c] + Math.log((c + r) / (c + 1)) + Math.log(mu) - Math.log(r + mu));
  // Zero-residual law at n_hat with the remaining capacity: q0(0) = P(C = n_hat) / sum_{m <= remaining} P(C = n_hat + m).
  return (nHat, remaining) => {
    const logs = masses.slice(nHat, nHat + remaining + 1), mx = Math.max(...logs);
    return Math.exp(logs[0] - mx) / logs.reduce((a, l) => a + Math.exp(l - mx), 0);
  };
}
// R2: per slot bin above the trusted count, the residual's added log-odds at m = 0.
export function residualByBin(trace, q0) {
  const out = new Map();
  for (const t of trace.filter(t => t.kind === 'extract_opening' && t.slots > TRUSTED && finite(t.p_zero) && t.p_zero > 0 && t.p_zero < 1)) {
    const low = TRUSTED + 1 + BIN * Math.floor((t.slots - TRUSTED - 1) / BIN);
    if (!out.has(low)) out.set(low, []);
    out.get(low).push(logit(t.p_zero) - logit(q0(t.n_hat, 256 - t.slots)));
  }
  return Object.fromEntries([...out].sort((a, b) => a[0] - b[0]).map(([low, ds]) => [`${low}-${low + BIN - 1}`, mean(ds)]));
}
// R3: trusted facts a row's fully revealed facts leave without an exact match (entity mention spans and relation).
export function unmatched(represented, tartu) {
  const entity = span => tartu.entities.filter(e => e.mentions.some(([s, e2]) => s === span[0] && e2 === span[1])).map(e => e.id);
  const got = new Set(represented.flatMap(([subject, predicate, object]) =>
    entity(subject).flatMap(s => entity(object).map(o => `${s}|${o}|${predicate}`))));
  return tartu.trusted_facts.filter(([s, o, label]) => !got.has(`${s}|${o}|${label}`)).length;
}
export function stops(trace, tartu) {
  return trace.filter(t => t.kind === 'extract_opening' && t.c_star === 0).map(t => ({ call: t.call, trajectory: t.trajectory, slots: t.slots,
    n_hat: t.n_hat, u: t.u, decision: t.decision, revealed_facts: t.represented?.length ?? null,
    trusted_unmatched: t.represented ? unmatched(t.represented, tartu) : null, trusted: tartu.trusted_facts.length }));
}
// R1: per update, the delivered count targets and the summed push on the m = 0 logit.
export function supervision(countTargets, metrics) {
  return metrics.filter(m => m.kind === 'step').map(s => {
    const ts = countTargets.filter(t => t.step === s.step - 1), own = ts.filter(t => t.own);
    return { step: s.step, seconds: s.seconds, loss: s.loss, count_nll: s.denoising?.denoising_pass?.count_nll ?? null, gradient_norm: s.gradient_norm,
      own_documents: s.denoising?.denoising_pass?.own_documents ?? null, count_targets: ts.length, own_count_targets: own.length,
      own_zero_new: own.filter(t => t.target === 0).length, own_zero_fully_revealed: own.filter(t => t.target_fully_revealed === 0).length,
      m0_push: ts.reduce((a, t) => a + t.q0 - (t.target === 0 ? 1 : 0), 0), peak_committed_bytes: s.cuda_memory?.peak_committed_bytes ?? null };
  });
}
const boundOf = (d, key) => d.bins.length ? Math.max(...d[key].per_bin.map(Math.abs)) : Infinity;
// P(m = 0) and mu differences per bin (h086's difference covers excess n_hat and EMPTY per slot).
export function lawDifference(treatment, baseline) {
  const a = bins(treatment), b = bins(baseline);
  const common = [...a.keys()].filter(k => b.has(k) && finite(a.get(k).p_zero) && finite(b.get(k).p_zero)).sort((x, y) => x - y);
  const of = key => common.map(k => a.get(k)[key] - b.get(k)[key]);
  const p = of('p_zero'), mu = of('mu');
  return { bins: common.map(k => a.get(k).slots), p_zero: { mean: mean(p), per_bin: p }, mu: { mean: mean(mu), per_bin: mu } };
}

export function verdictOf({ mid, end, rerun, perUpdate, tartu }) {
  const noise = { p_zero: boundOf(rerun.law, 'p_zero'), mu: boundOf(rerun.law, 'mu'), excess_n_hat: boundOf(rerun.slots, 'excess_n_hat') };
  const moved = (d, key, sign, bound) => d.bins.length > 0 && Math.sign(d[key].mean) === sign && Math.abs(d[key].mean) > bound;
  const stopRows = [...stops(mid.trace, tartu), ...stops(end.trace, tartu)];
  const natural = stopRows.filter(r => r.decision === 'NaturalStop');
  const delivered = perUpdate.reduce((a, u) => a + u.own_zero_new, 0), push = perUpdate.reduce((a, u) => a + u.m0_push, 0);
  const points = [mid, end];
  const toward = points.every(p => moved(p.law, 'p_zero', 1, noise.p_zero) && moved(p.law, 'mu', -1, noise.mu));
  const worse = points.every(p => moved(p.law, 'p_zero', -1, noise.p_zero) && moved(p.law, 'mu', 1, noise.mu));
  const verdict = natural.length ? (natural.some(r => r.trusted_unmatched > 0) ? 'STOPS_WITH_LOSS' : 'STOPS')
    : stopRows.length ? 'STOPS_OPENING' : toward ? 'MOVES' : worse ? 'WORSE'
    : delivered > 0 && push < 0 ? 'NO_EFFECT' : 'NOT_TESTED';
  const consequence = { STOPS: 'a row stopped naturally with every trusted fact revealed',
    STOPS_WITH_LOSS: 'a row stopped naturally leaving trusted facts unmatched: recorded as a trade, not as success',
    STOPS_OPENING: 'a row reached c* = 0 (its U, revealed facts and n_hat reported)',
    MOVES: 'further updates may be registered, sized from the per-update slope of the residual log-odds against the 2.25-3.91 nats needed',
    NO_EFFECT: 'the target definition is not what keeps the law opening; the next candidate is the law\'s form (a learnable stop term), sized from the measured slope',
    NOT_TESTED: 'no own zero target was delivered or the summed m = 0 push did not point toward stopping; nothing is attributed',
    WORSE: 'mu rises and P(m = 0) falls beyond noise at both points' }[verdict];
  const guardrailFails = points.every(p => moved(p.slots, 'excess_n_hat', 1, noise.excess_n_hat));
  return { verdict, consequence, noise_bound: noise, stop_rows: stopRows, own_zero_targets_delivered: delivered, m0_push_total: push,
    guardrail_excess_n_hat_up: guardrailFails,
    mean_of_points: { p_zero: mean(points.map(p => p.law.p_zero.mean)), mu: mean(points.map(p => p.law.mu.mean)),
      excess_n_hat: mean(points.map(p => p.slots.excess_n_hat.mean)), empty_per_slot: mean(points.map(p => p.slots.empty_per_slot.mean)) } };
}

export function runChecks({ metrics, phases, convertLog, stopped, status, startModel }) {
  const steps = metrics.filter(m => m.kind === 'step'), starts = metrics.filter(m => m.kind === 'start');
  const failures = [...metrics.filter(m => ['skipped_batch', 'state_failure'].includes(m.kind)),
    ...phases.filter(p => p.kind === 'microbatch_failed' || (p.kind === 'microbatch_objective_complete' && p.attempt >= 2))]
    .map(r => ({ kind: r.kind, step: r.step, microbatch: r.microbatch ?? null, error: r.error ?? r.reason ?? null, batch: r.batch ?? null, attempt: r.attempt ?? null }));
  const loaded = step => new RegExp(`diagnostic \\S+ on \\S+ \\(optimizer_steps ${step}\\)`).test(status);
  const checks = {
    starts_at_8094: starts[0]?.step === START,
    copied_model_is_h087_8094: /model\.bpk sha256 ([0-9a-f]{64})/.exec(convertLog)?.[1] === MODEL_SHA256 && startModel.trim() === MODEL_SHA256,
    eight_finite_updates_8095_to_8102: !stopped && steps.length === UPDATES && steps.every((s, i) => s.step === START + i + 1 && finite(s.loss) && finite(s.gradient_norm)),
    own_trajectory_in_every_update: steps.length > 0 && steps.every(s => (s.denoising?.denoising_pass?.own_documents ?? 0) >= 1),
    no_failure_skip_or_second_attempt: failures.length === 0,
    diagnostics_load_8098_8102_8094: loaded(MID) && loaded(END) && loaded(START),
  };
  return { passed: Object.values(checks).every(Boolean), checks, failures };
}

if (import.meta.main) {
  const [entryPath, test, dir] = Bun.argv.slice(2);
  if (!entryPath || test !== '1' || !dir) throw new Error('usage: decide.mjs ENTRY 1 OUT_DIR (tier 1 is tier1.sh)');
  const { entry, commit } = await validateEntryFile(entryPath);
  const text = async path => (await Bun.file(path).exists()) ? await Bun.file(path).text() : '';
  const lines = async path => (await text(path)).split('\n').filter(Boolean).flatMap((line, i, all) => {
    try { return [JSON.parse(line)]; } catch (error) { if (i === all.length - 1) return []; throw error; }
  });
  const pinned = async (path, sha) => { const t = await text(path); if (createHash('sha256').update(t).digest('hex') !== sha) throw new Error(`${path} differs from its registered sha256`); return t; };
  const baseline = (await pinned(BASELINE, BASELINE_SHA256)).split('\n').filter(Boolean).map(l => JSON.parse(l));
  const tartu = JSON.parse(await pinned(TARTU, TARTU_SHA256));
  const metrics = await lines(join(dir, 'train', 'metrics.jsonl'));
  const checks = runChecks({ metrics, phases: await lines(join(dir, 'train', 'phases.jsonl')), convertLog: await text(join(dir, 'train', 'convert.log')),
    stopped: await Bun.file(join(dir, 'training-stopped')).exists(), status: await text(join(dir, 'status.txt')), startModel: await text(join(dir, 'start-model.sha256')) });
  const q0 = priorP0(tartu.utf8_bytes);
  const point = trace => ({ trace, slots: difference(trace, baseline), law: lawDifference(trace, baseline), residual: residualByBin(trace, q0) });
  const [mid, end, rr] = [point(await lines(join(dir, 'diag-8098', 'trace.jsonl'))), point(await lines(join(dir, 'diag-8102', 'trace.jsonl'))),
    point(await lines(join(dir, 'diag-8094-rerun', 'trace.jsonl')))];
  const perUpdate = supervision(await lines(join(dir, 'train', 'count-targets.jsonl')), metrics);
  const decided = checks.passed ? verdictOf({ mid, end, rerun: { slots: rr.slots, law: lawDifference(rr.trace, baseline) }, perUpdate, tartu })
    : { verdict: 'NOT_MEASURED', consequence: 'a run check failed' };
  const residual = { rerun_8094: rr.residual, after_4: mid.residual, after_8: end.residual, needed_nats: NEEDED_NATS };
  const slope = Object.fromEntries(Object.keys(end.residual).filter(k => k in rr.residual).map(k => [k, (end.residual[k] - rr.residual[k]) / UPDATES]));
  console.log(JSON.stringify({ id: entry.id, test_index: 1, tier: 2, ...decided, run_checks: checks, per_update: perUpdate,
    residual_log_odds_m0: { ...residual, per_update_slope_8094_to_8102: slope },
    differences: { after_4: { slots: mid.slots, law: mid.law }, after_8: { slots: end.slots, law: end.law }, rerun_minus_8094: { slots: rr.slots, law: lawDifference(rr.trace, baseline) } },
    shapes: { baseline_8094: shape(baseline), rerun_8094: shape(rr.trace), after_4: shape(mid.trace), after_8: shape(end.trace) },
    training: training({ metrics, traces: await lines(join(dir, 'train', 'opening-trace.jsonl')) }),
    baseline: { path: 'experiments/results/H087-diagnostic-8094-trace.jsonl', sha256: BASELINE_SHA256 },
    decided_at: new Date().toISOString(), entry_commit: commit, entry_sha256: createHash('sha256').update(await Bun.file(entryPath).bytes()).digest('hex'), reports_dir: dir }));
}
