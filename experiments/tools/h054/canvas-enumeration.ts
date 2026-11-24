// H054 offline test A: the open canvas end and the add-a-block continuation against full
// enumeration on a small chain (plan A1.2 form: S positive states + END, stop only at slot
// boundaries, stop forced at the cap, per-slot transition matrices standing for Eq.(11) gates).
// Usage: bun canvas-enumeration.ts
const S = 2, F = 5, V = 2, Q = 3; // states, fields per slot, positive values per field, cap in slots
let seed = 20261121;
const random = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return 0.05 + 0.9 * seed / 2147483648; };
const normalise = (row: number[]) => { const s = row.reduce((a, b) => a + b, 0); return row.map((v) => v / s); };
type Model = { rho: number[]; s0: number; stop: number[][]; W: number[][][]; g: number[][][][] };
const makeModel = (): Model => ({
  rho: normalise(Array.from({ length: S }, random)), s0: 0.2 * random(),
  stop: Array.from({ length: Q }, () => Array.from({ length: S }, () => 0.5 * random())), // stop[i][z], boundary i >= 1
  W: Array.from({ length: Q }, () => Array.from({ length: S }, () => normalise(Array.from({ length: S }, random)))),
  g: Array.from({ length: Q }, () => Array.from({ length: F }, () => Array.from({ length: S }, () => normalise(Array.from({ length: V }, random))))),
});
const E = -1; // END value of a field
type Tuple = number[]; // F positive values
const tuples: Tuple[] = Array.from({ length: V ** F }, (_, n) => Array.from({ length: F }, (_, f) => Math.floor(n / V ** f) % V));
const same = (a: Tuple, b: Tuple) => a.every((v, f) => v === b[f]);

// Oracle: every complete list (count c <= Q and its tuples) with its probability.
function slotStep(m: Model, i: number, entry: number[], t: Tuple, fields = F): number[] {
  let alpha = entry.map((p, z) => p * m.g[i][0][z][t[0]]);
  for (let f = 1; f < fields; f++) alpha = Array.from({ length: S }, (_, y) => alpha.reduce((s, p, z) => s + p * m.W[i][z][y], 0) * m.g[i][f][y][t[f]]);
  for (let f = fields; f < F; f++) alpha = Array.from({ length: S }, (_, y) => alpha.reduce((s, p, z) => s + p * m.W[i][z][y], 0)); // hidden fields sum to one
  return alpha;
}
const enter = (m: Model, i: number, alive: number[]) => i === 0 ? m.rho.map((r) => r * (1 - m.s0))
  : Array.from({ length: S }, (_, y) => alive.reduce((s, p, z) => s + p * (1 - m.stop[i][z]) * m.W[i][z][y], 0));
const stopAt = (m: Model, i: number, alive: number[]) => i === 0 ? m.s0 : i === Q ? alive.reduce((a, b) => a + b, 0)
  : alive.reduce((s, p, z) => s + p * m.stop[i][z], 0);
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
const fieldsOf = (list: Tuple[]) => Array.from({ length: F * Q }, (_, j) => Math.floor(j / F) < list.length ? list[Math.floor(j / F)][j % F] : E);

// Proposed: position-level forward over a canvas of P positions with evidence sets, an open end
// ("the list continues beyond what is computed") and the stop forced only at the cap.
function openPrefix(m: Model, P: number, allowed: (j: number, v: number) => boolean) {
  const stops: number[] = []; let alive: number[] = []; let open = 0; let alphaAt: number[][] = [];
  const endAllowed = (from: number) => { for (let j = from; j < P; j++) if (!allowed(j, E)) return false; return true; };
  for (let i = 0; ; i++) {
    if (F * i >= P) { open = i === Q ? 0 : alive.reduce((a, b) => a + b, 0); if (i === Q) stops[Q] = stopAt(m, Q, alive); break; }
    stops[i] = endAllowed(F * i) ? stopAt(m, i, alive) : 0;
    if (i === Q) break;
    let alpha = enter(m, i, alive);
    for (let f = 0; f < F; f++) {
      const j = F * i + f;
      if (f > 0) alpha = Array.from({ length: S }, (_, y) => alpha.reduce((s, p, z) => s + p * m.W[i][z][y], 0));
      if (j >= P) continue; // hidden beyond the canvas inside this slot: only reached when the slot is cut
      alpha = alpha.map((p, z) => p * [0, 1].reduce((s, v) => s + (allowed(j, v) ? m.g[i][f][z][v] : 0), 0));
      alphaAt[j] = alpha;
    }
    if (F * (i + 1) > P) { open = alpha.reduce((a, b) => a + b, 0); break; } // edge inside slot i
    alive = alpha;
  }
  return { stops, open, alphaAt };
}
const report: Record<string, unknown> = {};
const close = (a: number, b: number) => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(b));
const m = makeModel(); const all = enumerate(m);
const total = all.reduce((s, x) => s + x.p, 0);
report.normalised = { total, ok: close(total, 1) };

// A1: unobserved suffix, edge inside a fact (canvas = slot 0 + fields R, s0 of slot 1), evidence on canvas fields.
{
  const P = 7; const pin: (number | null)[] = [1, null, 0, null, null, null, 1];
  const allowed = (j: number, v: number) => pin[j] === null || pin[j] === v || (v === E && false);
  const ok = (fields: number[]) => pin.every((v, j) => v === null || fields[j] === v);
  const got = openPrefix(m, P, (j, v) => v === E ? pin[j] === null : allowed(j, v));
  const want = { stop0: 0, stop1: 0, open: 0 };
  for (const x of all) { const f = fieldsOf(x.list); if (!ok(f)) continue; if (x.list.length === 0) want.stop0 += x.p; else if (x.list.length === 1) want.stop1 += x.p; else want.open += x.p; }
  report.A1_unobserved_suffix_edge_inside_fact = { proposed: { stop0: got.stops[0], stop1: got.stops[1], open: got.open }, enumeration: want,
    ok: close(got.stops[0], want.stop0) && close(got.stops[1], want.stop1) && close(got.open, want.open) };
}
// A1b: same canvas, no evidence: stop masses inside the canvas and the open mass against the count law.
{
  const got = openPrefix(m, 7, () => true);
  const count = [0, 0, 0, 0]; for (const x of all) count[x.list.length] += x.p;
  // Today's code at a short canvas: the last slot boundary takes all surviving mass as a stop.
  report.A1b_count_law_open_end = { proposed: { stop0: got.stops[0], stop1: got.stops[1], continues: got.open },
    enumeration: { c0: count[0], c1: count[1], c_ge2: count[2] + count[3] },
    ok: close(got.stops[0], count[0]) && close(got.stops[1], count[1]) && close(got.open, count[2] + count[3]),
    forced_stop_at_canvas_end_would_report_c1: count[1] + count[2] + count[3] };
}
// A4: canvas = cap: the stop at the cap is implicit, nothing is open.
{
  const got = openPrefix(m, F * Q, () => true);
  const count = [0, 0, 0, 0]; for (const x of all) count[x.list.length] += x.p;
  report.A4_stop_at_cap = { proposed: got.stops, open: got.open, enumeration: count, ok: got.stops.every((p, c) => close(p, count[c])) && got.open === 0 };
}
// A5: add-a-block continuation, blocks of 4 positions: canvas 4, then 8. The conditional law of
// block 2 given the revealed block 1 times the law of block 1 must equal the joint; a fresh
// unconditional draw of block 2 must not.
{
  const values = [0, 1, E];
  const assignments = (n: number): number[][] => n === 0 ? [[]] : assignments(n - 1).flatMap((a) => values.map((v) => [...a, v]));
  const law = (P: number, pins: number[]) => { const r = openPrefix(m, P, (j, v) => pins[j] === v);
    return r.stops.reduce((a, b) => a + (b ?? 0), 0) + r.open; };
  const b1 = assignments(4).map((a) => ({ a, p: law(4, a) })).filter((x) => x.p > 0);
  let tvConditional = 0, tvFresh = 0, joint = 0;
  const b2marginal = new Map<string, number>();
  for (const x of b1) for (const b of assignments(4)) { const p = law(8, [...x.a, ...b]); b2marginal.set(b.join(), (b2marginal.get(b.join()) ?? 0) + p); }
  let consistency = 0;
  for (const x of b1) consistency = Math.max(consistency, Math.abs(assignments(4).reduce((s, b) => s + law(8, [...x.a, ...b]), 0) - x.p));
  for (const x of b1) for (const b of assignments(4)) {
    const fields = [...x.a, ...b];
    let want = 0; for (const y of all) { const f = fieldsOf(y.list); if (fields.every((v, j) => f[j] === v)) want += y.p; }
    // block 2 drawn from its law given the revealed block 1 on the grown canvas: law(8, b1 b2) / law(4, b1)
    const conditional = x.p * (law(8, fields) / x.p);
    tvConditional += Math.abs(conditional - want) / 2; tvFresh += Math.abs(x.p * (b2marginal.get(b.join()) ?? 0) - want) / 2; joint += want;
  }
  report.A5_add_a_block = { joint_mass: joint, block1_law_equals_marginal_of_grown_canvas_max_difference: consistency,
    tv_conditional_continuation: tvConditional, tv_fresh_unconditional_draw: tvFresh,
    ok: close(joint, 1) && consistency < 1e-15 && tvConditional < 1e-12 && tvFresh > 1e-3 };
}
// A6: reach (probability the chain is alive in state z at position j, all hidden) on a canvas equals
// the full-cap forward-backward value, whose backward message is one for every alive state.
{
  const canvas = openPrefix(m, 7, () => true).alphaAt; const full = openPrefix(m, F * Q, () => true).alphaAt;
  let worst = 0; for (let j = 0; j < 7; j++) for (let z = 0; z < S; z++) worst = Math.max(worst, Math.abs(canvas[j][z] - full[j][z]));
  report.A6_reach = { max_abs_difference: worst, ok: worst < 1e-15 };
}

// Slot-level evaluator with tuple predicates (labels, gaps, negatives), canvas = whole slots, open end.
function openSlots(m: Model, slots: number, pred: (i: number, t: Tuple) => boolean) {
  let alive: number[] = [];
  for (let i = 0; i < slots; i++) {
    const entry = enter(m, i, alive); alive = Array(S).fill(0);
    for (const t of tuples) if (pred(i, t)) slotStep(m, i, entry, t).forEach((p, z) => alive[z] += p);
  }
  return alive.reduce((a, b) => a + b, 0); // the list continues past the canvas, tail unobserved
}
const greedy = (list: Tuple[], labels: Tuple[]) => { const at: number[] = []; for (let i = 0; i < list.length && at.length < labels.length; i++) if (same(list[i], labels[at.length])) at.push(i); return at; };
const labels = [tuples[5], tuples[9]];
// A2: a label still to match at the edge. Two models equal on slot 0 and different after it: the
// prefix quantities agree, the exact event probabilities do not, so no prefix-only value is exact.
{
  const other = makeModel(); const twin: Model = { ...other, rho: m.rho, s0: m.s0, W: [m.W[0], other.W[1], other.W[2]], g: [m.g[0], other.g[1], other.g[2]] };
  const event = (mm: Model) => enumerate(mm).filter((x) => greedy(x.list, labels).length === labels.length).reduce((s, x) => s + x.p, 0);
  const prefix = (mm: Model) => [0, 1].map((k) => openSlots(mm, 1, (i, t) => k === 1 ? same(t, labels[0]) : !same(t, labels[0])));
  report.A2_label_unmatched_at_edge = { prefix_model: prefix(m), prefix_twin: prefix(twin), event_model: event(m), event_twin: event(twin),
    counterexample: close(prefix(m)[0], prefix(twin)[0]) && close(prefix(m)[1], prefix(twin)[1]) && !close(event(m), event(twin)) };
}
// A2b: the registered rule. The alignment is drawn on the full cap (exact today); the canvas then
// holds the drawn placement p (labels at p_k, gaps avoid the next label) and ends after p_L, open.
// Each placement's open-end value equals its enumerated probability and they sum to P(E).
{
  let worst = 0, sum = 0;
  const event = all.filter((x) => greedy(x.list, labels).length === labels.length).reduce((s, x) => s + x.p, 0);
  for (let p0 = 0; p0 < Q; p0++) for (let p1 = p0 + 1; p1 < Q; p1++) {
    const pred = (i: number, t: Tuple) => i === p0 ? same(t, labels[0]) : i === p1 ? same(t, labels[1]) : i < p0 ? !same(t, labels[0]) : !same(t, labels[1]);
    const got = openSlots(m, p1 + 1, pred);
    const want = all.filter((x) => { const at = greedy(x.list, labels); return at.length === 2 && at[0] === p0 && at[1] === p1; }).reduce((s, x) => s + x.p, 0);
    worst = Math.max(worst, Math.abs(got - want)); sum += got;
  }
  report.A2b_placement_then_canvas = { max_abs_difference: worst, sum_over_placements: sum, event_probability: event, ok: worst < 1e-15 && close(sum, event) };
}
// A3: a checked negative n. On the canvas the open end gives P(placement, n absent from the canvas);
// n in the unseen suffix is not excluded, so the value is that coarser event, not the full one.
{
  const n = tuples[3]; const p0 = 0, p1 = 1;
  const pred = (i: number, t: Tuple) => !same(t, n) && (i === p0 ? same(t, labels[0]) : i === p1 ? same(t, labels[1]) : true);
  const got = openSlots(m, p1 + 1, pred);
  const place = (x: { list: Tuple[] }) => { const at = greedy(x.list, labels); return at.length === 2 && at[0] === p0 && at[1] === p1; };
  const coarse = all.filter((x) => place(x) && !x.list.slice(0, p1 + 1).some((t) => same(t, n))).reduce((s, x) => s + x.p, 0);
  const full = all.filter((x) => place(x) && !x.list.some((t) => same(t, n))).reduce((s, x) => s + x.p, 0);
  report.A3_negative_in_suffix = { proposed: got, enumeration_negative_absent_on_canvas: coarse, enumeration_negative_absent_everywhere: full,
    ok: close(got, coarse) && !close(got, full) };
}
console.log(JSON.stringify(report, null, 1));
