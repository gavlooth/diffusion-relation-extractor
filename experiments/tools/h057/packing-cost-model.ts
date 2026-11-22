// H057 tier 1: the canvas-pass cost of a training microbatch against its longest canvas, fitted on
// the clean H054 timings, and the predicted update time when documents of similar canvas size share
// microbatches (experiments/ledger/H057-canvas-size-packing.json).
//
// Input: RUNS_DIR with copies of the remote experiments/learned-canvas replay*/run/phases.jsonl.
// Fitted (timings 4-6 of the H054 review, each with a quiet-host record): replay4-pinned,
// replay4-grouped, replay5-one-call (update 8041), replay6-pinned, replay6-one-call (8065, 8066).
// Held out as a check: replay2-pinned (8017-8022, warm, no monitor record).
// Canvas sizes per document: the per-microbatch histogram of the canvas runs (replay2-canvas for
// 8017-8022, replay5-one-call for 8041, replay6-one-call for 8065-8066).
//
// Canvas-pass seconds of a microbatch = training_first_pass + denoising_pass - step.backward (the
// backward is the encoder's and does not shrink with the canvas, review section 4b). Models, per call:
//   review: a + b L                         (a fixed part per call, a slope in the longest canvas)
//   rate:   L (b0 + bP [a partial document is present] + bE De + bD Dp)
// L = the call's longest chain in blocks of 32 positions (pinned: the longest cap), De / Dp its
// exhaustive / partial documents. The model with the lower leave-one-out error predicts.
//
// Packing (today = the logged membership): each microbatch keeps its document count; documents move
// freely between the microbatches of their update (an upper bound for the swap rule: token fits of
// rows are not logged). Keys known before the draw: partial with checked negatives (cap), then
// partial without (one class, order unknown: averaged over ORDERS random orders), then exhaustive by
// exact canvas; microbatches in ascending document count take documents in descending key order.
// Oracle: the drawn canvas known in advance (the limit of any packing). Documents whose cap differs
// from 40 blocks stay in their microbatch (a swap needs equal caps).
//
// Usage: bun packing-cost-model.ts RUNS_DIR [--negatives-shrink]
//   --negatives-shrink: also the time if documents held at the cap by checked negatives took a canvas
//   drawn from the same update's partial documents without negatives (information for the owner's
//   question on follow-up 2; not part of H057's prediction).
const [runsDir, flag] = Bun.argv.slice(2);
const negativesShrink = flag === "--negatives-shrink";
const BLOCK = 32, CAP = 40, ORDERS = 200, RESAMPLES = 2000;
let state = 20261122;
const random = () => { state = (state + 0x6d2b79f5) >>> 0; let t = state; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

// The fields of the denoising metrics this tool reads (production_query.rs METRIC_NAMES, canvas block).
type DenoisingMetrics = { exhaustive_documents: number; exhaustive_labelled_facts: number; canvas_negative_cap_documents: number;
  cap_chain_positions: number; canvas_chain_positions: number; canvas: { blocks_histogram: number[] } };
type Phase = { kind: string; phase?: string; step?: number; microbatch?: number; wall_seconds?: number; metrics?: DenoisingMetrics;
  logical_documents?: number; timing?: { wall_seconds: number } };
type Micro = { run: string; update: number; mb: number; docs: number; ph: Record<string, number>; metrics: DenoisingMetrics | null; wall: number };
async function load(run: string): Promise<Micro[]> {
  const out = new Map<string, Micro>();
  for (const line of (await Bun.file(`${runsDir}/${run}/phases.jsonl`).text()).trim().split("\n")) {
    const l: Phase = JSON.parse(line); if (l.step == null || l.microbatch == null) continue;
    const key = `${l.step}/${l.microbatch}`;
    if (!out.has(key)) out.set(key, { run, update: l.step + 1, mb: l.microbatch, docs: 0, ph: {}, metrics: null, wall: 0 });
    const m = out.get(key)!;
    if (l.kind === "phase_end") m.ph[l.phase!] = (m.ph[l.phase!] ?? 0) + l.wall_seconds!;
    if (l.kind === "phase_values" && l.phase === "denoising_metrics") m.metrics = l.metrics!;
    if (l.kind === "microbatch_objective_complete") m.docs = l.logical_documents!;
    if (l.kind === "microbatch_complete") m.wall = l.timing!.wall_seconds;
  }
  return [...out.values()];
}
const runs = Object.fromEntries(await Promise.all(["replay2-pinned", "replay2-canvas", "replay4-pinned", "replay4-grouped",
  "replay5-one-call", "replay6-pinned", "replay6-one-call"].map(async (run) => [run, await load(run)])));
const canvasRunOf: Record<string, string> = { "replay2-pinned": "replay2-canvas", "replay4-pinned": "replay5-one-call", "replay6-pinned": "replay6-one-call",
  "replay4-grouped": "replay5-one-call", "replay5-one-call": "replay5-one-call", "replay6-one-call": "replay6-one-call", "replay2-canvas": "replay2-canvas" };
const twin = (run: string, m: Micro) => runs[canvasRunOf[run]].find((x: Micro) => x.update === m.update && x.mb === m.mb)!;
const canvasSeconds = (m: Micro) => (m.ph.training_first_pass ?? 0) + (m.ph.denoising_pass ?? 0) - (m.ph["step.backward"] ?? 0);

// Documents of a microbatch from its canvas run: drawn canvas (blocks), cap (blocks), kind.
type Doc = { size: number; cap: number; kind: "negatives" | "partial" | "exhaustive" };
function documents(m: Micro): Doc[] {
  const c = m.metrics!; const histogram = c.canvas.blocks_histogram;
  const sizes = histogram.flatMap((n, i) => Array(n).fill(i + 1)).sort((a, b) => a - b);
  const longestCap = c.cap_chain_positions / m.docs / BLOCK, longestCanvas = c.canvas_chain_positions / m.docs / BLOCK;
  // The last bin holds documents above 40 blocks (caps above 256 slots: documents over 512 tokens).
  const caps = sizes.map(() => CAP);
  if (sizes.at(-1)! > CAP) { sizes[sizes.length - 1] = longestCanvas; caps[caps.length - 1] = longestCap; }
  const kinds: Doc["kind"][] = sizes.map(() => "partial");
  let negatives = c.canvas_negative_cap_documents;
  for (let i = sizes.length - 1; i >= 0 && negatives > 0; i--) if (sizes[i] === caps[i]) { kinds[i] = "negatives"; negatives--; }
  const ex = c.exhaustive_documents;
  if (ex === m.docs) kinds.fill("exhaustive");
  else if (ex > 0) {
    // Mixed: the exhaustive canvas is ceil((5L+1)/32) blocks; pick the ex-subset whose sum is nearest
    // (5F+n)/32 + n/2 for its F labelled facts, preferring smaller sizes (long ones are drawn placements).
    const target = (5 * c.exhaustive_labelled_facts + ex) / BLOCK + ex / 2;
    let best: number[] = [], bestCost = Infinity;
    const pick = (start: number, chosen: number[], sum: number) => {
      if (chosen.length === ex) { const cost = Math.abs(sum - target) + 1e-6 * chosen.reduce((s, i) => s + i, 0); if (cost < bestCost) { bestCost = cost; best = [...chosen]; } return; }
      for (let i = start; i <= sizes.length - (ex - chosen.length); i++) if (kinds[i] === "partial") pick(i + 1, [...chosen, i], sum + sizes[i]);
    };
    pick(0, [], 0); for (const i of best) kinds[i] = "exhaustive";
  }
  return sizes.map((size, i) => ({ size, cap: caps[i], kind: kinds[i] }));
}

// One call: longest chain L (blocks), exhaustive and partial documents.
type Call = { L: number; De: number; Dp: number };
const callOf = (docs: Doc[], pinned: boolean): Call => ({ L: Math.max(...docs.map((d) => pinned ? d.cap : d.size)),
  De: docs.filter((d) => d.kind === "exhaustive").length, Dp: docs.filter((d) => d.kind !== "exhaustive").length });
// The uncommitted grouping ran one call per class of 1, 2, 3-4, 5-8, ... blocks.
const groupedCalls = (docs: Doc[]): Call[] => {
  const classes = new Map<number, Doc[]>();
  for (const d of docs) { const k = d.size <= 1 ? 0 : Math.ceil(Math.log2(d.size)); classes.set(k, [...(classes.get(k) ?? []), d]); }
  return [...classes.values()].map((group) => callOf(group, false));
};
type Point = { run: string; update: number; mb: number; calls: Call[]; y: number };
const point = (run: string, m: Micro): Point => {
  const docs = documents(twin(run, m));
  const calls = run.includes("pinned") ? [callOf(docs, true)] : run.includes("grouped") ? groupedCalls(docs) : [callOf(docs, false)];
  return { run, update: m.update, mb: m.mb, calls, y: canvasSeconds(m) };
};
const fitRuns = ["replay4-pinned", "replay4-grouped", "replay5-one-call", "replay6-pinned", "replay6-one-call"];
const fitPoints = fitRuns.flatMap((run) => runs[run].map((m: Micro) => point(run, m)));
const heldOut = runs["replay2-pinned"].map((m: Micro) => point("replay2-pinned", m));

const models = {
  review: { names: ["fixed_per_call", "per_block"], features: (calls: Call[]) => [calls.length, calls.reduce((s, c) => s + c.L, 0)] },
  rate: { names: ["per_block", "per_block_if_partial_present", "per_block_per_exhaustive_document", "per_block_per_partial_document"],
    features: (calls: Call[]) => [calls.reduce((s, c) => s + c.L, 0), calls.reduce((s, c) => s + c.L * (c.Dp > 0 ? 1 : 0), 0),
      calls.reduce((s, c) => s + c.L * c.De, 0), calls.reduce((s, c) => s + c.L * c.Dp, 0)] },
};
type Model = keyof typeof models;
function solve(X: number[][], y: number[]): number[] {
  const n = X[0].length; const A = Array.from({ length: n }, () => Array(n + 1).fill(0));
  X.forEach((x, i) => { for (let j = 0; j < n; j++) { A[j][n] += x[j] * y[i]; for (let k = 0; k < n; k++) A[j][k] += x[j] * x[k]; } });
  for (let i = 0; i < n; i++) {
    let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r; [A[i], A[p]] = [A[p], A[i]];
    for (let r = 0; r < n; r++) if (r !== i) { const f = A[r][i] / A[i][i]; for (let c = i; c <= n; c++) A[r][c] -= f * A[i][c]; }
  }
  return A.map((row, i) => row[n] / row[i]);
}
const predict = (model: Model, beta: number[], calls: Call[]) => models[model].features(calls).reduce((s, x, j) => s + x * beta[j], 0);
const fit = (model: Model, points: Point[]) => solve(points.map((p) => models[model].features(p.calls)), points.map((p) => p.y));
const rms = (values: number[]) => Math.sqrt(values.reduce((s, v) => s + v * v, 0) / values.length);
const round = (v: number, d = 2) => +v.toFixed(d);
type ModelReport = { coefficients_seconds: Record<string, number>; residual_rms_seconds: number; leave_one_out_rms_seconds: number;
  held_out_replay2_pinned_rms_seconds: number; held_out_mean_residual_seconds: number; per_microbatch: Record<string, string | number>[] };
const report: { kind: string; fitted_microbatches: number; held_out_microbatches: number; models: Record<string, ModelReport>; [extra: string]: unknown } =
  { kind: "h057_tier1_packing_cost_model", fitted_microbatches: fitPoints.length, held_out_microbatches: heldOut.length, models: {} };
for (const model of Object.keys(models) as Model[]) {
  const beta = fit(model, fitPoints);
  const residuals = fitPoints.map((p) => p.y - predict(model, beta, p.calls));
  const leaveOneOut = fitPoints.map((p, i) => { const rest = fitPoints.filter((_, j) => j !== i); return p.y - predict(model, fit(model, rest), p.calls); });
  const held = heldOut.map((p) => p.y - predict(model, beta, p.calls));
  report.models[model] = { coefficients_seconds: Object.fromEntries(models[model].names.map((name, j) => [name, round(beta[j], 4)])),
    residual_rms_seconds: round(Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / (fitPoints.length - beta.length))),
    leave_one_out_rms_seconds: round(rms(leaveOneOut)), held_out_replay2_pinned_rms_seconds: round(rms(held)),
    held_out_mean_residual_seconds: round(held.reduce((s, r) => s + r, 0) / held.length),
    per_microbatch: fitPoints.map((p, i) => ({ run: p.run, update: p.update, microbatch: p.mb, calls: p.calls.map((c) => `${c.De}e+${c.Dp}p@${round(c.L, 1)}`).join(" "),
      measured: round(p.y, 1), fitted: round(p.y - residuals[i], 1), residual: round(residuals[i], 1) })) };
}
const chosen: Model = report.models.rate.leave_one_out_rms_seconds <= report.models.review.leave_one_out_rms_seconds ? "rate" : "review";
report.prediction_model = chosen;

// Updates with logged canvas sizes.
type Update = { update: number; micro: { docs: Doc[]; fixed: boolean[] }[]; measured: Record<string, number> };
const updateRuns: [string, string | null, string | null][] = [["replay2-canvas", "replay2-pinned", null], ["replay5-one-call", "replay4-pinned", "replay5-one-call"], ["replay6-one-call", "replay6-pinned", "replay6-one-call"]];
const updates: Update[] = [];
for (const [canvasRun, pinnedRun, oneCallRun] of updateRuns) {
  for (const update of [...new Set(runs[canvasRun].map((m: Micro) => m.update))].sort() as number[]) {
    const micro = runs[canvasRun].filter((m: Micro) => m.update === update).sort((a: Micro, b: Micro) => a.mb - b.mb)
      .map((m: Micro) => { const docs = documents(m); return { docs, fixed: docs.map((d) => d.cap !== CAP) }; });
    const sum = (run: string | null, part: (m: Micro) => number) => run === null ? NaN : runs[run].filter((m: Micro) => m.update === update).reduce((s: number, m: Micro) => s + part(m), 0);
    updates.push({ update, micro, measured: {
      pinned_microbatch_seconds: sum(pinnedRun, (m) => m.wall), pinned_canvas_pass_seconds: sum(pinnedRun, canvasSeconds),
      one_call_microbatch_seconds: sum(oneCallRun, (m) => m.wall), one_call_canvas_pass_seconds: sum(oneCallRun, canvasSeconds) } });
  }
}
const keyOf = (d: Doc) => d.kind === "negatives" ? 3e6 : d.kind === "partial" ? 2e6 : 1e6 + d.size;
// Re-assign: each microbatch keeps its count; fixed documents stay; the rest, longest key first, fill
// the microbatches in ascending document count (the registered rule) or, for the unregistered variant
// reported beside it, in descending document count.
function repack(micro: Update["micro"], key: (d: Doc) => number, ascending: boolean): Doc[][] {
  const movable = micro.flatMap((m) => m.docs.filter((_, i) => !m.fixed[i])).map((d) => ({ d, k: key(d) }))
    .sort((a, b) => b.k - a.k).map((x) => x.d);
  const order = micro.map((m, i) => ({ i, n: m.docs.length })).sort((a, b) => (ascending ? a.n - b.n : b.n - a.n) || a.i - b.i);
  const out = micro.map((m) => m.docs.filter((_, i) => m.fixed[i]));
  for (const { i } of order) while (out[i].length < micro[i].docs.length) out[i].push(movable.shift()!);
  return out;
}
const shuffled = <T,>(xs: T[]) => { const a = [...xs]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
// The model is linear in its coefficients, so a packing is summarised by its summed features and every
// bootstrap refit prices the same packings.
const features = (packing: Doc[][], pinned: boolean) => packing.map((docs) => models[chosen].features([callOf(docs, pinned)]))
  .reduce((s, f) => s.map((v, j) => v + f[j]));
const mean = (vectors: number[][]) => vectors.reduce((s, f) => s.map((v, j) => v + f[j] / vectors.length), vectors[0].map(() => 0));
const dot = (f: number[], beta: number[]) => f.reduce((s, x, j) => s + x * beta[j], 0);
const PACKINGS = ["sorted", "sorted_descending_unregistered", "oracle", "oracle_descending_unregistered"] as const;
// Summed features per arm: today, the pre-draw key (averaged over ORDERS random orders inside the
// partial class, which the key cannot order), the oracle key (the drawn canvas).
function scenarioFeatures(micro: Update["micro"]): Record<string, number[]> {
  const docs = micro.flatMap((m) => m.docs);
  const orders = Array.from({ length: ORDERS }, () => { const rank = new Map(shuffled(docs).map((d, i) => [d, i])); return (d: Doc) => keyOf(d) + rank.get(d)! * 1e-3; });
  const oracle = (d: Doc) => d.size + (d.kind === "negatives" ? 0.5 : 0);
  const out: Record<string, number[]> = {};
  for (const pinned of [false, true]) {
    const arm = pinned ? "pinned" : "one_call";
    out[`${arm}_today`] = features(micro.map((m) => m.docs), pinned);
    out[`${arm}_sorted`] = mean(orders.map((key) => features(repack(micro, key, true), pinned)));
    out[`${arm}_sorted_descending_unregistered`] = mean(orders.map((key) => features(repack(micro, key, false), pinned)));
    out[`${arm}_oracle`] = features(repack(micro, oracle, true), pinned);
    out[`${arm}_oracle_descending_unregistered`] = features(repack(micro, oracle, false), pinned);
  }
  return out;
}
// Negatives shrink (follow-up 2, information only): each document held by negatives takes a canvas
// drawn from the update's partial documents without negatives; it then joins their key class.
function shrunk(micro: Update["micro"]): Update["micro"] {
  const pool = micro.flatMap((m) => m.docs.filter((d) => d.kind === "partial").map((d) => d.size));
  return micro.map((m) => ({ fixed: m.fixed, docs: m.docs.map((d) => d.kind === "negatives" && pool.length ? { size: pool[Math.floor(random() * pool.length)], cap: d.cap, kind: "partial" as const } : d) }));
}
const beta = fit(chosen, fitPoints);
const residualRms: number = report.models[chosen].leave_one_out_rms_seconds;
// A resample without, say, any exhaustive call leaves a coefficient undetermined: such refits are
// drawn again (their count is reported).
let singularRefits = 0;
const boot = Array.from({ length: RESAMPLES }, () => {
  for (;;) {
    const refit = fit(chosen, Array.from({ length: fitPoints.length }, () => fitPoints[Math.floor(random() * fitPoints.length)]));
    if (refit.every(Number.isFinite) && refit.every((v) => Math.abs(v) < 1e6)) return refit;
    singularRefits++;
  }
});
const interval = (values: number[]) => { const s = [...values].sort((a, b) => a - b); return [round(s[Math.floor(0.025 * s.length)], 1), round(s[Math.floor(0.975 * s.length)], 1)]; };
type Saving = { predicted_update_seconds_today: number; predicted_update_seconds: number; saving_seconds: number; saving_share: number; saving_ci95_seconds: number[] };
type Arm = "one_call" | "pinned";
type UpdateRow = { update: number; microbatches: number; documents: number; negatives_held: number; exhaustive: number;
  longest_canvas_per_microbatch_today: number[]; measured: Record<string, number | null>;
  today_absolute_error_seconds: number; savings: Record<string, Saving> };
type ShrinkRow = { update: number; negatives_held: number; one_call_update_seconds_today: number; shrink_alone: Saving; shrink_with_packing: Saving; shrink_with_descending_packing_unregistered: Saving };
const perUpdate: UpdateRow[] = []; const shrinkUpdates: ShrinkRow[] = [];
const totals: Record<string, { today: number; difference: number[] }> = {};
const saving = (today: number, difference: number[]): Saving => {
  const point = dot(difference, beta);
  return { predicted_update_seconds_today: round(today, 1), predicted_update_seconds: round(today - point, 1), saving_seconds: round(point, 1),
    saving_share: round(point / today, 3), saving_ci95_seconds: interval(boot.map((b) => dot(difference, b))) };
};
for (const u of updates) {
  const f = scenarioFeatures(u.micro);
  const fixedPart = (arm: Arm) => u.measured[`${arm}_microbatch_seconds`] - u.measured[`${arm}_canvas_pass_seconds`];
  // Update time today: the canvas-free part measured where the arm ran (the one-call arm of 8017-8022
  // did not run: the pinned arm's, equal work: encoder, cap call, alignment, reach, backward), plus the
  // model's canvas passes.
  const base: Record<Arm, number> = { pinned: fixedPart("pinned"), one_call: Number.isNaN(fixedPart("one_call")) ? fixedPart("pinned") : fixedPart("one_call") };
  const row: UpdateRow = { update: u.update, microbatches: u.micro.length, documents: u.micro.reduce((s, m) => s + m.docs.length, 0),
    negatives_held: u.micro.reduce((s, m) => s + m.docs.filter((d) => d.kind === "negatives").length, 0),
    exhaustive: u.micro.reduce((s, m) => s + m.docs.filter((d) => d.kind === "exhaustive").length, 0),
    longest_canvas_per_microbatch_today: u.micro.map((m) => round(callOf(m.docs, false).L, 1)),
    measured: Object.fromEntries(Object.entries(u.measured).map(([k, v]) => [k, Number.isNaN(v) ? null : round(v, 1)])),
    today_absolute_error_seconds: round(residualRms * Math.sqrt(u.micro.length), 1), savings: {} };
  for (const arm of ["one_call", "pinned"] as const) {
    const today = base[arm] + dot(f[`${arm}_today`], beta);
    for (const packing of PACKINGS) {
      const difference = f[`${arm}_today`].map((v, j) => v - f[`${arm}_${packing}`][j]);
      row.savings[`${arm}_${packing}`] = saving(today, difference);
      const total = (totals[`${arm}_${packing}`] ??= { today: 0, difference: difference.map(() => 0) });
      total.today += today; total.difference = total.difference.map((v, j) => v + difference[j]);
    }
  }
  perUpdate.push(row);
  if (negativesShrink && row.negatives_held > 0) {
    const draws = Array.from({ length: 20 }, () => scenarioFeatures(shrunk(u.micro)));
    const today = base.one_call + dot(f.one_call_today, beta);
    const against = (key: string) => f.one_call_today.map((v, j) => v - mean(draws.map((d) => d[key]))[j]);
    shrinkUpdates.push({ update: u.update, negatives_held: row.negatives_held, one_call_update_seconds_today: round(today, 1),
      shrink_alone: saving(today, against("one_call_today")), shrink_with_packing: saving(today, against("one_call_sorted")),
      shrink_with_descending_packing_unregistered: saving(today, against("one_call_sorted_descending_unregistered")) });
  }
}
report.prediction = { model: chosen, error_per_microbatch_seconds: residualRms, singular_bootstrap_refits_redrawn: singularRefits,
  rule: "saving = model(today's membership) - model(packing); interval: 2,000 bootstrap refits over the fitted microbatches pricing the same packings; today_absolute_error_seconds = leave-one-out error per microbatch x sqrt(microbatches)",
  per_update: perUpdate,
  totals: Object.fromEntries(Object.entries(totals).map(([k, v]) => [k, saving(v.today, v.difference)])) };
if (negativesShrink) report.negatives_shrink_information_only = { assumption: "a document held by checked negatives would take a canvas drawn from its update's partial documents without negatives (20 draws)", per_update: shrinkUpdates };
console.log(JSON.stringify(report, null, 1));
