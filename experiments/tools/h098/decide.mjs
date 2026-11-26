// H098 decision tool. usage: bun experiments/tools/h098/decide.mjs ENTRY TEST OUT_DIR
// TEST 1 (tier 2): reads OUT_DIR/diag-{final-A,final-B}/trace.jsonl from diagnose.sh and the recorded
// H096 traces of the same rows (experiments/results/H096-tier3-traces/{final-A,final-B}.jsonl).
// Per row: the stop (the first NaturalStop decision), its slots and the trusted facts fully revealed
// there (exact entity mention spans and relation against Tartu's 30 trusted facts), and the best
// fully revealed count of the same row's recorded H096 trace from the stop call on.
// Lost = recorded best later - revealed at the stop. Verdict: STOPS when every row of both copies
// stops and each copy's lost total is at most its recorded K = 2 prediction (final-A 6, final-B 5)
// plus the seed difference |lost A - lost B|; STOPS_WITH_LOSS when every row stops but a copy loses
// more; NO_STOP when a row of either copy never stops; NOT_MEASURED when a diagnostic is missing or
// has no decision.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , entryPath, testArg, out] = process.argv;
if (Number(testArg) !== 1) throw new Error('TEST is 1 (tier 2); tier 3 is reported by report.mjs');
const lines = path => existsSync(path) ? readFileSync(path, 'utf8').split('\n').filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : null;
const tartu = JSON.parse(readFileSync(new URL('../../results/H089-tartu-trusted.json', import.meta.url)));
const key = (s, o, r) => `${s}|${o}|${r}`;
const entity = span => tartu.entities.filter(e => e.mentions.some(([a, b]) => a === span[0] && b === span[1])).map(e => e.id);
const trusted = new Set(tartu.trusted_facts.map(([s, o, r]) => key(s, o, r)));
const matched = represented => new Set((represented ?? []).flatMap(([s, p, o]) => entity(s).flatMap(a => entity(o).map(b => key(a, b, p)))).filter(k => trusted.has(k))).size;
const PREDICTED = { 'final-A': 6, 'final-B': 5 };

const copy = name => {
  const trace = lines(join(out, `diag-${name}`, 'trace.jsonl'));
  const recorded = lines(new URL(`../../results/H096-tier3-traces/${name}.jsonl`, import.meta.url).pathname);
  const exit = existsSync(join(out, `diag-${name}`, 'exit.txt')) ? readFileSync(join(out, `diag-${name}`, 'exit.txt'), 'utf8').trim() : null;
  const decisions = (trace ?? []).filter(t => t.kind === 'extract_opening');
  if (!decisions.length || !recorded) return { verdict: 'NOT_MEASURED', exit };
  const calls = (trace ?? []).filter(t => t.kind === 'extract_call');
  const rows = [...new Set(decisions.map(t => t.trajectory))].sort((a, b) => a - b).map(trajectory => {
    const mine = decisions.filter(t => t.trajectory === trajectory);
    const stop = mine.find(t => t.decision === 'NaturalStop');
    const old = recorded.filter(t => t.kind === 'extract_opening' && t.trajectory === trajectory);
    const at = stop ? matched(stop.represented) : null;
    const later = stop ? Math.max(0, ...old.filter(t => t.call >= stop.call).map(t => matched(t.represented))) : null;
    return { trajectory, stopped: !!stop,
      stop: stop ? { kind: (stop.stalled ?? 0) >= 2 ? 'FutilityStop' : 'NaturalStop', call: stop.call, slots: stop.slots, n_hat: stop.n_hat, empty_mass: stop.empty_mass, mu: stop.mu, p_zero: stop.p_zero, c_star: stop.c_star,
        u: stop.u, f_star: stop.f_star, answer_slots: stop.answer_slots, answer_expected: stop.answer_expected, stalled: stop.stalled,
        trusted_fully_revealed: at, recorded_best_later: later, lost: Math.max(0, later - at) } : null,
      recorded_last_call: old.length ? old.at(-1).call : null,
      trace: mine.map(t => ({ call: t.call, slots: t.slots, n_hat: t.n_hat, empty_mass: t.empty_mass, mu: t.mu, p_zero: t.p_zero, c_star: t.c_star, u: t.u,
        f_star: t.f_star, answer_slots: t.answer_slots, answer_expected: t.answer_expected, stalled: t.stalled, decision: t.decision, trusted_fully_revealed: matched(t.represented) })) };
  });
  return { exit, rows, all_stopped: rows.every(r => r.stopped), lost: rows.reduce((a, r) => a + (r.stop?.lost ?? 0), 0), predicted_lost: PREDICTED[name],
    calls: calls.length, seconds: calls.reduce((a, c) => a + c.seconds, 0) };
};

const copies = { 'final-A': copy('final-A'), 'final-B': copy('final-B') };
let verdict;
if (Object.values(copies).some(c => c.verdict === 'NOT_MEASURED')) verdict = 'NOT_MEASURED';
else if (!Object.values(copies).every(c => c.all_stopped)) verdict = 'NO_STOP';
else {
  const seed = Math.abs(copies['final-A'].lost - copies['final-B'].lost);
  verdict = Object.values(copies).every(c => c.lost <= c.predicted_lost + seed) ? 'STOPS' : 'STOPS_WITH_LOSS';
}
const entry = JSON.parse(readFileSync(entryPath, 'utf8'));
console.log(JSON.stringify({ entry: entry.id, test_index: 1, tier: 2, verdict, copies }, null, 1));
