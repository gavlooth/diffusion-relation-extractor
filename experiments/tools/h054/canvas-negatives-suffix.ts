// Follow-up 2 of the H054 timing review: can a partial document with checked negatives train on the
// canvas holding its drawn placement (not the cap) and keep the full-cap likelihood and gradient?
// Finite chain of test A (plan A1.2 form: S states + END, stop only at slot boundaries, stop forced at
// the cap, per-slot transitions and field tables standing for the network's per-slot potentials).
// Event (H054 rollout_events, partial document): labels at drawn slots p0 < p1, gap slots avoid the
// next label, every slot avoids the checked negative n, the tail after p1 unobserved.
// Compared with enumeration of every list:
//   full:     the event on the cap (today's rule for these documents);
//   canvas:   absence of n on the canvas only (test A3's coarser event);
//   suffix:   the canvas forward times a suffix factor beta(z) = P(slots after p1 avoid n | alive in z),
//             computed from the suffix potentials of another call (the detached all-hidden cap call the
//             alignment already ran) and held constant (no gradient), at several distances between that
//             call's suffix potentials and the attached call's.
// Gradients: central differences of log P with respect to every logit of the attached call.
// Usage: bun canvas-negatives-suffix.ts > H054-negatives-suffix-check.json
const S = 2, F = 5, V = 2, Q = 4; // states, fields per slot, positive values per field, cap in slots
let seed = 20261122;
const random = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const softmax = (logits: number[]) => { const m = Math.max(...logits); const e = logits.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));
// Logits of one call: rho, s0, stop[i][z], W[i][z][y], g[i][f][z][v]. Each slot i is one "network output".
type Logits = { rho: number[]; s0: number; stop: number[][]; W: number[][][]; g: number[][][][] };
const draw = (): Logits => ({ rho: Array.from({ length: S }, () => random() - 0.5), s0: -2 + random(),
  stop: Array.from({ length: Q }, () => Array.from({ length: S }, () => -1.5 + random())),
  W: Array.from({ length: Q }, () => Array.from({ length: S }, () => Array.from({ length: S }, () => 2 * random() - 1))),
  g: Array.from({ length: Q }, () => Array.from({ length: F }, () => Array.from({ length: S }, () => Array.from({ length: V }, () => 2 * random() - 1)))) });
// Flat views for differentiation and perturbation.
const flat = (l: Logits) => [...l.rho, l.s0, ...l.stop.flat(), ...l.W.flat(2), ...l.g.flat(3)];
const slotOf = (l: Logits) => [...l.rho.map(() => -1), -1].concat(l.stop.flatMap((r, i) => r.map(() => i)),
  l.W.flatMap((r, i) => r.flat().map(() => i)), l.g.flatMap((r, i) => r.flat(2).map(() => i)));
function unflat(values: number[]): Logits {
  let k = 0; const take = () => values[k++];
  return { rho: Array.from({ length: S }, take), s0: take(),
    stop: Array.from({ length: Q }, () => Array.from({ length: S }, take)),
    W: Array.from({ length: Q }, () => Array.from({ length: S }, () => Array.from({ length: S }, take))),
    g: Array.from({ length: Q }, () => Array.from({ length: F }, () => Array.from({ length: S }, () => Array.from({ length: V }, take)))) };
}
type Model = { rho: number[]; s0: number; stop: number[][]; W: number[][][]; g: number[][][][] };
const model = (l: Logits): Model => ({ rho: softmax(l.rho), s0: sigmoid(l.s0), stop: l.stop.map((r) => r.map(sigmoid)),
  W: l.W.map((r) => r.map(softmax)), g: l.g.map((r) => r.map((s) => s.map(softmax))) });
type Tuple = number[];
const tuples: Tuple[] = Array.from({ length: V ** F }, (_, n) => Array.from({ length: F }, (_, f) => Math.floor(n / V ** f) % V));
const same = (a: Tuple, b: Tuple) => a.every((v, f) => v === b[f]);
function slotStep(m: Model, i: number, entry: number[], t: Tuple): number[] {
  let alpha = entry.map((p, z) => p * m.g[i][0][z][t[0]]);
  for (let f = 1; f < F; f++) alpha = Array.from({ length: S }, (_, y) => alpha.reduce((s, p, z) => s + p * m.W[i][z][y], 0) * m.g[i][f][y][t[f]]);
  return alpha;
}
const enter = (m: Model, i: number, alive: number[]) => i === 0 ? m.rho.map((r) => r * (1 - m.s0))
  : Array.from({ length: S }, (_, y) => alive.reduce((s, p, z) => s + p * (1 - m.stop[i][z]) * m.W[i][z][y], 0));
const stopAt = (m: Model, i: number, alive: number[]) => i === 0 ? m.s0 : i === Q ? alive.reduce((a, b) => a + b, 0)
  : alive.reduce((s, p, z) => s + p * m.stop[i][z], 0);

const labels = [tuples[5], tuples[9]], n = tuples[3], p0 = 0, p1 = 1;
const onCanvas = (i: number, t: Tuple) => !same(t, n) && (i === p0 ? same(t, labels[0]) : i === p1 ? same(t, labels[1]) : i < p0 ? !same(t, labels[0]) : !same(t, labels[1]));
// Forward over the canvas (slots 0..p1): alive mass per state after slot p1.
function canvasAlive(m: Model): number[] {
  let alive: number[] = [];
  for (let i = 0; i <= p1; i++) { const entry = enter(m, i, alive); alive = Array(S).fill(0); for (const t of tuples) if (onCanvas(i, t)) slotStep(m, i, entry, t).forEach((p, z) => alive[z] += p); }
  return alive;
}
// beta(z): probability that the slots after p1 avoid n, given alive in z after slot p1 (backward).
function suffixFactor(m: Model): number[] {
  let beta = Array(S).fill(1); // after slot Q-1: the stop at the cap is forced, nothing left to avoid
  for (let i = Q - 1; i > p1; i--) {
    const next = beta;
    beta = Array.from({ length: S }, (_, z) => {
      const entry = Array.from({ length: S }, (_, y) => (1 - m.stop[i][z]) * m.W[i][z][y]);
      let continuing = 0; for (const t of tuples) if (!same(t, n)) continuing += slotStep(m, i, entry, t).reduce((s, p, y) => s + p * next[y], 0);
      return m.stop[i][z] + continuing;
    });
  }
  return beta;
}
// Enumeration of every list (count c <= Q) with its probability, for the reference values.
function enumerate(m: Model): { list: Tuple[]; p: number }[] {
  const out: { list: Tuple[]; p: number }[] = [];
  const walk = (list: Tuple[], alive: number[]) => {
    out.push({ list, p: stopAt(m, list.length, alive) });
    if (list.length === Q) return;
    for (const t of tuples) walk([...list, t], slotStep(m, list.length, enter(m, list.length, alive), t));
  };
  walk([], []);
  return out;
}
const placed = (list: Tuple[]) => list.length > p1 && list.slice(0, p1 + 1).every((t, i) => onCanvas(i, t));
const full = (m: Model) => canvasAlive(m).reduce((s, a, z) => s + a * suffixFactor(m)[z], 0);
const coarse = (m: Model) => canvasAlive(m).reduce((a, b) => a + b, 0);
const withSuffixFrom = (attached: Model, detached: Model) => { const beta = suffixFactor(detached); return canvasAlive(attached).reduce((s, a, z) => s + a * beta[z], 0); };

const base = draw(); const m = model(base); const all = enumerate(m);
const enumerationFull = all.filter((x) => placed(x.list) && !x.list.some((t) => same(t, n))).reduce((s, x) => s + x.p, 0);
const enumerationCoarse = all.filter((x) => placed(x.list)).reduce((s, x) => s + x.p, 0);
const relative = (a: number, b: number) => Math.abs(a - b) / Math.abs(b);
const report: Record<string, unknown> = {
  setup: { states: S, fields: F, values_per_field: V, cap_slots: Q, canvas_slots: p1 + 1, suffix_slots: Q - p1 - 1, labels_at: [p0, p1] },
  value: {
    enumeration_full_event: enumerationFull, cap_forward_backward: full(m), cap_matches_enumeration: relative(full(m), enumerationFull),
    enumeration_absent_on_canvas_only: enumerationCoarse, canvas_only: coarse(m),
    canvas_only_log_error: Math.log(coarse(m)) - Math.log(enumerationFull),
    probability_negative_in_suffix_given_placement: 1 - enumerationFull / enumerationCoarse,
  },
};
// Suffix factor from another call: the attached call's suffix logits moved by eps (standing for the
// network's suffix outputs at x_t against at the all-hidden state).
const suffixRows: Record<string, number>[] = [];
for (const eps of [0, 0.05, 0.2, 0.5, 1]) {
  const moved = flat(base).map((v, k) => slotOf(base)[k] > p1 ? v + eps * (2 * random() - 1) : v);
  const value = withSuffixFrom(m, model(unflat(moved)));
  suffixRows.push({ suffix_logit_shift_at_most: eps, log_error: Math.log(value) - Math.log(enumerationFull) });
}
report.suffix_factor_from_another_call = suffixRows;
// Gradients of log P by central differences over every logit of the attached call.
const h = 1e-6; const x0 = flat(base); const slot = slotOf(base);
const grad = (f: (values: number[]) => number) => x0.map((_, k) => { const up = [...x0], down = [...x0]; up[k] += h; down[k] -= h; return (f(up) - f(down)) / (2 * h); });
const gFull = grad((v) => Math.log(full(model(unflat(v)))));
const detachedBeta = suffixFactor(m); // held constant: computed once, no gradient
const gSuffixConstant = grad((v) => Math.log(canvasAlive(model(unflat(v))).reduce((s, a, z) => s + a * detachedBeta[z], 0)));
const gCoarse = grad((v) => Math.log(coarse(model(unflat(v)))));
const norm = (g: number[], keep: (k: number) => boolean) => Math.sqrt(g.reduce((s, v, k) => s + (keep(k) ? v * v : 0), 0));
const canvasLogit = (k: number) => slot[k] <= p1, suffixLogit = (k: number) => slot[k] > p1;
const difference = (a: number[], b: number[], keep: (k: number) => boolean) => Math.sqrt(a.reduce((s, v, k) => s + (keep(k) ? (v - b[k]) ** 2 : 0), 0));
report.gradient = {
  full_norm_canvas_logits: norm(gFull, canvasLogit), full_norm_suffix_logits: norm(gFull, suffixLogit),
  suffix_constant: { canvas_logits_difference_from_full: difference(gSuffixConstant, gFull, canvasLogit), suffix_logits_norm: norm(gSuffixConstant, suffixLogit) },
  canvas_only: { canvas_logits_difference_from_full: difference(gCoarse, gFull, canvasLogit), suffix_logits_norm: norm(gCoarse, suffixLogit) },
  finite_difference_step: h,
};
console.log(JSON.stringify(report, null, 1));
