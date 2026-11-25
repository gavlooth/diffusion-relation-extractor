// Round 4 (H076 tier 1), restored from d154b17:experiments/slots_born_toy/check.ts (rounds 2-3) with: the treatment
// clock KH (halving, births round(mu/2) at non-last openings, the cut at the last opening), the H070-form law (prior
// shifted by n, zero residual, no t, support truncated to the remaining capacity), n held at 0 (counts "N0"), the
// capacity FMAX on slots, training-weighted slot-calls and the end classification of H076 (natural, capacity, ceiling).
// Rounds 2-3: bun experiments/slots_born_toy/check-round4.ts [round3]; round 4: ... round4 SEED OUT.json

const FMAX = 300;
const MEAN_E = 27.8, MEAN_P = 20.2, SIZE_E = 3; // means MEASURED (plan §A3; H056 frames), size ASSUMED (round 1)
const SIZE_READ = 4; // ASSUMED: spread of a law that has read the document (prereg-round2.md)
const N = 10000; // Monte Carlo documents per row

// ---------- numerics ----------
const lgammaTable: number[] = [];
function lgamma(x: number): number {
  if (Number.isInteger(x) && x >= 1 && x < 4000) {
    while (lgammaTable.length <= x) { const k = lgammaTable.length; lgammaTable.push(k <= 1 ? 0 : lgammaTable[k - 1] + Math.log(k - 1)); }
    return lgammaTable[x];
  }
  const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
  x -= 1; let a = c[0]; const t = x + g + 0.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
const logChoose = (n: number, k: number) => lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);
const binom = (n: number, k: number, p: number) => {
  if (k < 0 || k > n) return 0;
  if (p === 0) return k === 0 ? 1 : 0;
  if (p === 1) return k === n ? 1 : 0;
  return Math.exp(logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log1p(-p));
};
const normalise = (raw: number[]) => { const s = raw.reduce((a, b) => a + b, 0); return raw.map((p) => p / s); };
function negBin(mu: number, size: number, max = FMAX): number[] {
  if (mu === 0) return [1];
  return normalise(Array.from({ length: max + 1 }, (_, f) =>
    Math.exp(lgamma(f + size) - lgamma(size) - lgamma(f + 1) + size * Math.log(size / (size + mu)) + f * Math.log(mu / (size + mu)))));
}
function poisson(mu: number, max = FMAX): number[] {
  if (mu === 0) return [1];
  return normalise(Array.from({ length: max + 1 }, (_, f) => Math.exp(f * Math.log(mu) - mu - lgamma(f + 1))));
}
const point = (f: number) => Array.from({ length: f + 1 }, (_, i) => (i === f ? 1 : 0));
const meanOf = (law: number[]) => law.reduce((s, p, i) => s + i * p, 0);
const fmt = (x: number, d = 3) => x.toFixed(d);

// Seeded generator (mulberry32).
function rngFrom(seed: number): () => number {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const sampleCat = (law: number[], u: number) => { let acc = 0; for (let i = 0; i < law.length; i++) { acc += law[i]; if (u < acc) return i; } return law.length - 1; };
const sampleBin = (n: number, p: number, rng: () => number) => { let k = 0; for (let i = 0; i < n; i++) if (rng() < p) k++; return k; };

// ---------- the creation law and the opening cut ----------
// Exact posterior of the missing count m given n slots holding distinct facts at level t, under a belief about F.
function posterior(prior: number[], n: number, t: number): number[] {
  const len = prior.length - n;
  if (len <= 0) return [1];
  const out = new Array(len).fill(0);
  let total = 0;
  for (let m = 0; m < len; m++) {
    const f = n + m;
    if (prior[f] === 0) continue;
    const w = t >= 1 ? (n === 0 ? prior[f] : 0) : t <= 0 ? (m === 0 ? prior[f] : 0)
      : prior[f] * Math.exp(logChoose(f, n) + n * Math.log1p(-t) + m * Math.log(t));
    out[m] = w; total += w;
  }
  if (total === 0) return [1];
  let hi = len - 1; while (hi > 0 && out[hi] / total < 1e-13) hi--;
  return out.slice(0, hi + 1).map((w) => w / total);
}
type LawAt = { q: number[]; mu: number; cut: number; fstar: number };
// F* = max_j E[F1 of the n kept facts plus newborns 1..j], newborn j holds a fact iff m >= j; the empty list on an
// empty document has F1 = 1. The cut opens every j >= 1 with q(m >= j) > F*/2.
function lawAt(prior: number[], n: number, t: number, needCut: boolean): LawAt {
  const q = posterior(prior, n, t);
  return needCut ? withCut(q, n) : { q, mu: meanOf(q), cut: 0, fstar: 0 };
}
// H070 form: q(m) proportional to prior(n + m) on m = 0 .. min(prior length - n, remaining + 1) - 1 (zero residual, no t).
function lawH070(prior: number[], n: number, remaining: number): LawAt {
  const len = Math.min(prior.length - n, remaining + 1);
  return withCut(len <= 0 ? [1] : normalise(prior.slice(n, n + len)), n);
}
function withCut(q: number[], n: number): LawAt {
  const mu = meanOf(q);
  let fstar = 0;
  for (let j = 0; j < q.length; j++) {
    let e = 0;
    for (let m = 0; m < q.length; m++) {
      if (q[m] === 0) continue;
      const denom = 2 * n + j + m;
      e += q[m] * (denom === 0 ? 1 : (2 * (n + Math.min(j, m))) / denom);
    }
    if (e > fstar) fstar = e;
  }
  let tail = 1, cut = 0;
  for (let j = 1; j < q.length; j++) { tail -= q[j - 1]; if (tail > fstar / 2) cut = j; else break; }
  return { q, mu, cut, fstar };
}

type Belief = { name: string; law: number[]; cache: Map<string, LawAt> };
const belief = (name: string, law: number[]): Belief => ({ name, law, cache: new Map() });

// ---------- one document ----------
type Clock = "K1" | "Khalf" | "K2" | "K2h" | "KH";
type Opening = "O1" | "O2" | "O3" | "O5" | "OLD" | "PLAIN";
// O5 (added after the first run, report only): births drawn from the thinned law at decoding temperature 0.1.
const TEMPERATURE = 0.1; // config.rs placeholder decoding temperature (not derived; open)
function temperedBirths(q: number[], beta: number, u: number): number {
  const law = new Array(q.length).fill(0);
  for (let m = 0; m < q.length; m++) if (q[m] > 0) for (let b = 0; b <= m; b++) law[b] += q[m] * binom(m, b, beta);
  return sampleCat(normalise(law.map((p) => Math.pow(p, 1 / TEMPERATURE))), u);
}
type Opts = { clock: Clock; opening: Opening; C: number; d?: number; counts?: "L1" | "L2" | "N0"; law?: "exact" | "h070" };
type End = "natural" | "capacity" | "ceiling" | "final";
type Res = { calls: number; slotCalls: number; lost: number; spare: number; ceiling: number; bornFinal: number; covered: number; births: number; finalCount: number;
  wSlotCalls: number; empty: number; dups: number; end: End };

function simulate(F: number, b: Belief, o: Opts, rng: () => number): Res {
  const d = o.d ?? 0, counts = o.counts ?? "L2", h070 = o.law === "h070";
  let c = 0, u = 0, e = 0; // distinct facts covered, live duplicates, EMPTY slots (spare or dead duplicates)
  let t = 1;
  const r: Res = { calls: 0, slotCalls: 0, lost: 0, spare: 0, ceiling: 0, bornFinal: 0, covered: 0, births: 0, finalCount: 0,
    wSlotCalls: 0, empty: 0, dups: 0, end: "ceiling" };
  for (let k = 0; k < o.C; k++) {
    const n = counts === "L2" ? c : counts === "N0" ? 0 : c + u;
    const needCut = o.opening !== "PLAIN" && o.opening !== "OLD";
    const remaining = FMAX - (c + u + e);
    const key = h070 ? `${n}|${remaining}` : `${n}|${t}|${needCut}`;
    let law = b.cache.get(key);
    if (!law) { law = h070 ? lawH070(b.law, n, remaining) : lawAt(b.law, n, t, needCut); if (b.cache.size > 50000) b.cache.clear(); b.cache.set(key, law); }
    const U = 0.5 * u;
    r.calls++;
    // The level at the end of this call, chosen before the draw.
    let due: boolean, beta: number;
    if (o.opening === "OLD") { due = law.mu >= 0.5; beta = 1 / (o.C - k); }
    else if (o.opening === "PLAIN") { due = true; beta = o.clock === "K1" ? 1 / (o.C - k) : o.clock === "Khalf" ? 0.5 : Math.min(1, (n + 1) / Math.max(law.mu, 1e-300)); }
    else {
      due = law.cut >= 1;
      if (!due && U < 0.5) {
        // Natural stop, unless capacity changed this decision (H076 X-1): slots at FMAX, or the untruncated law opens.
        const full = remaining <= 0 || (h070 && lawH070(b.law, n, Number.MAX_SAFE_INTEGER).cut >= 1);
        r.end = full ? "capacity" : "natural";
        r.slotCalls += c + u + e; r.wSlotCalls += t * (c + u + e); break;
      }
      beta = o.clock === "K1" ? 1 / (o.C - k) : o.clock === "Khalf" ? 0.5 : due ? Math.min(1, (n + 1) / law.mu) : 0.5;
    }
    // Round 3, K2h: the last opening opens by the cut and halves the level instead of ending the document.
    let lastOpening = false;
    if ((o.clock === "K2h" || o.clock === "KH") && due && beta >= 1) { lastOpening = true; beta = 0.5; }
    // Round 4, KH: a non-last opening halves the level and opens round(mu/2) (O3 births at beta = 1/2).
    if (o.clock === "KH" && due && !lastOpening) beta = 0.5;
    const last = k === o.C - 1;
    const final = last || beta >= 1;
    if (final && (due || U >= 0.5) && last && beta < 1) r.ceiling++;
    // Births.
    let births = 0;
    if (due) {
      if ((final || lastOpening) && o.opening !== "O2" && o.opening !== "OLD" && o.opening !== "PLAIN") births = law.cut;
      else if (final || lastOpening) births = sampleCat(law.q, rng()); // beta = 1: b ~ q
      else if (o.opening === "O3") births = Math.round(beta * law.mu);
      else if (o.opening === "O5") births = temperedBirths(law.q, beta, rng());
      else births = sampleBin(sampleCat(law.q, rng()), beta, rng);
      births = Math.min(births, Math.max(0, remaining));
    }
    // Live duplicates resolve to EMPTY with probability 1/2 in this call's draw.
    const resolved = sampleBin(u, 0.5, rng);
    u -= resolved; e += resolved;
    const cStart = c;
    let filled = 0, spare = 0, dups = 0;
    for (let i = 0; i < births; i++) {
      if (cStart > 0 && d > 0 && rng() < d) dups++;
      else if (c < F) { c++; filled++; }
      else spare++;
    }
    r.births += births; r.spare += spare;
    if (final) r.bornFinal += filled;
    if (o.opening === "OLD") {
      // Round 1: spare slots are dropped after their birth call; stop when not due and nothing changed.
      r.slotCalls += cStart + u + resolved + births;
      u += dups;
      if (final || (!due && births === 0 && resolved === 0)) break;
    } else {
      r.slotCalls += cStart + u + e + births; r.wSlotCalls += t * (cStart + u + e + births);
      u += dups; e += spare;
      if (c + u + e >= FMAX) { r.end = "capacity"; break; }
      if (final) { r.end = last ? "ceiling" : "final"; break; }
    }
    t = t * (1 - beta);
  }
  r.covered = c; r.lost = F - c; r.finalCount = c + u; r.empty = e; r.dups = u;
  return r;
}

// ---------- rows: paired Monte Carlo ----------
type Doc = { F: number; b: Belief };
type Row = { name: string; o: Opts; docs?: Doc[] };
function draw(lawF: number[], beliefOf: (F: number) => Belief, count = N, seed = 1): Doc[] {
  const rng = rngFrom(seed);
  return Array.from({ length: count }, () => { const F = sampleCat(lawF, rng()); return { F, b: beliefOf(F) }; });
}
function runRow(docs: Doc[], o: Opts, seed = 7): Res[] {
  return docs.map((doc, i) => simulate(doc.F, doc.b, o, rngFrom(seed * 1000003 + i)));
}
const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const se = (xs: number[]) => { const m = avg(xs); return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1) / xs.length); };
function summary(res: Res[]) {
  const sum = (key: keyof Res) => res.reduce((s, x) => s + x[key], 0);
  const covered = sum("covered");
  return {
    lost: avg(res.map((x) => x.lost)), lostSe: se(res.map((x) => x.lost)),
    calls: avg(res.map((x) => x.calls)), slotCalls: avg(res.map((x) => x.slotCalls)), spare: avg(res.map((x) => x.spare)),
    ceiling: avg(res.map((x) => x.ceiling)), finalShare: covered > 0 ? sum("bornFinal") / covered : 0, covered: covered / res.length,
    births: avg(res.map((x) => x.births)),
  };
}
function line(name: string, res: Res[], ref?: Res[]) {
  const s = summary(res);
  let diff = "";
  if (ref) { const dl = res.map((x, i) => x.lost - ref[i].lost); diff = `, lost minus reference ${fmt(avg(dl))} (paired SE ${fmt(se(dl))})`; }
  console.log(`  ${name.padEnd(34)} lost ${fmt(s.lost)} (SE ${fmt(s.lostSe)}), covered ${fmt(s.covered, 2)}, spare ${fmt(s.spare, 2)}, calls ${fmt(s.calls, 2)}, slot-calls ${fmt(s.slotCalls, 1)}, born at a final call ${fmt(s.finalShare)}, ceiling ${fmt(s.ceiling)}${diff}`);
  return s;
}

const priorE = negBin(MEAN_E, SIZE_E);
const beliefE = belief("E prior", priorE);
const readCache = new Map<number, Belief>();
const reading = (F: number) => { let b = readCache.get(F); if (!b) { b = belief(`NB(${F},${SIZE_READ})`, negBin(F, SIZE_READ)); readCache.set(F, b); } return b; };
const exactCache = new Map<number, Belief>();
const exact = (F: number) => { let b = exactCache.get(F); if (!b) { b = belief(`F=${F}`, point(F)); exactCache.set(F, b); } return b; };
const poisCache = new Map<number, Belief>();
const pois = (F: number) => { let b = poisCache.get(F); if (!b) { b = belief(`Poisson(${F})`, poisson(F)); poisCache.set(F, b); } return b; };

// ---------- (g) newborn reveal ----------
function partG(): void {
  console.log("== (g) Hidden share at level 0.5 of a fact present there ==");
  const grids: [string, number[]][] = [
    ["uniform C = 12", Array.from({ length: 13 }, (_, k) => 1 - k / 12)],
    ["uniform C = 48", Array.from({ length: 49 }, (_, k) => 1 - k / 48)],
    ["halving", [1, 0.5]],
  ];
  console.log(`  forward: ln 2 = ${Math.LN2.toFixed(12)}`);
  for (const [name, grid] of grids) {
    let old = 0, tau = 0;
    for (let k = 0; grid[k + 1] >= 0.5 - 1e-12; k++) {
      const a = grid[k], b = grid[k + 1], born = (a - b) / 0.5, later = 0.5 / b;
      old += born * (b / a) * later;
      tau += born * (b * Math.log(a / b) / (a - b)) * later;
    }
    console.log(`  ${name.padEnd(16)} old rule ${old.toFixed(12)}, tau-draw ${tau.toFixed(12)}, |tau-draw - ln 2| ${Math.abs(tau - Math.LN2).toExponential(1)} -> ${Math.abs(tau - Math.LN2) <= 1e-12 ? "item 2 holds" : "item 2 WRONG"}`);
  }
  console.log("");
}

// ---------- (a) exactness ----------
function partA(): void {
  console.log("== (a) Exactness under the new clocks (plain reverse: draws everywhere, final call b ~ q, no cut, no stop) ==");
  const C = 12;
  let dist = new Array(FMAX + 1).fill(0); dist[0] = 1;
  for (let k = 0; k < C; k++) {
    const t = Math.pow(0.5, k), beta = k === C - 1 ? 1 : 0.5;
    const next = new Array(FMAX + 1).fill(0);
    dist.forEach((p, n) => {
      if (p === 0) return;
      const q = posterior(priorE, n, t);
      q.forEach((pm, m) => { for (let bb = 0; bb <= m; bb++) next[n + bb] += p * pm * binom(m, bb, beta); });
    });
    dist = next;
  }
  const mass = dist.reduce((a, b) => a + b, 0), tv = 0.5 * dist.reduce((s, p, n) => s + Math.abs(p - (priorE[n] ?? 0)), 0);
  console.log(`(a1) halving grid, C = ${C}, exact sums: mass ${mass.toPrecision(15)}, total variation to the prior ${tv.toExponential(2)} -> ${Math.abs(mass - 1) <= 1e-9 && tv <= 1e-9 ? "PASS" : "FATAL"}`);
  // (a1') K2: level depends on the state. The plain reverse covers min(drawn count, F); take F beyond reach so the final count is the drawn count.
  const M = 50000;
  const docs = Array.from({ length: M }, () => ({ F: FMAX, b: beliefE }));
  const res = runRow(docs, { clock: "K2", opening: "PLAIN", C: 64 }, 11);
  const counts = new Array(FMAX + 1).fill(0); res.forEach((x) => counts[x.finalCount]++);
  const tvOf = (hist: number[]) => 0.5 * hist.reduce((s, h, n) => s + Math.abs(h / M - (priorE[n] ?? 0)), 0);
  const tvK2 = tvOf(counts);
  const nulls: number[] = [];
  for (let rep = 0; rep < 20; rep++) {
    const rng = rngFrom(500 + rep), h = new Array(FMAX + 1).fill(0);
    for (let i = 0; i < M; i++) h[sampleCat(priorE, rng())]++;
    nulls.push(tvOf(h));
  }
  const fc = res.map((x) => x.finalCount), m = avg(fc), s = se(fc);
  const ok = tvK2 <= Math.max(...nulls) && Math.abs(m - meanOf(priorE)) <= 3 * s;
  console.log(`(a1') K2, Monte Carlo ${M} documents: final-count mean ${fmt(m)} (SE ${fmt(s)}) against ${fmt(meanOf(priorE))}; total variation ${tvK2.toFixed(4)}, largest of 20 direct-draw replicates ${Math.max(...nulls).toFixed(4)}; calls ${fmt(avg(res.map((x) => x.calls)), 2)} -> ${ok ? "PASS" : "FATAL"}`);
  console.log("");
}

// ---------- (h) low pressure ----------
function partH(): void {
  console.log("== (h) Low pressure: documents from Poisson(0.49), law = that prior ==");
  const law = poisson(0.49), b = belief("Poisson(0.49)", law);
  console.log(`  P(at least one fact) ${fmt(1 - law[0])}, mean ${fmt(meanOf(law))}`);
  const docs = draw(law, () => b, N, 3);
  const old = runRow(docs, { clock: "K1", opening: "OLD", C: 12 });
  line("OLD (round 1)", old);
  const o1 = runRow(docs, { clock: "Khalf", opening: "O1", C: 12 });
  const s = line("O1, K1/2", o1, old);
  line("O1, K2", runRow(docs, { clock: "K2", opening: "O1", C: 12 }), old);
  console.log(`  -> item 1 ${s.lost < summary(old).lost ? "holds here (O1 loses fewer facts than OLD)" : "WRONG here"}`);
  console.log("");
}

// ---------- (f) opening variants ----------
function partF(): void {
  console.log("== (f) Opening variants, clock K1/2, C = 12, E documents ==");
  const verdicts: Record<string, boolean[]> = { O2better: [], O3better: [], O2noWorse: [] };
  for (const [bname, beliefOf] of [["prior-only", () => beliefE], ["reading", reading]] as [string, (F: number) => Belief][]) {
    console.log(` belief: ${bname}`);
    const docs = draw(priorE, beliefOf, N, 5);
    const o1 = runRow(docs, { clock: "Khalf", opening: "O1", C: 12 });
    line("O1 (cut at the final call)", o1);
    const o2 = runRow(docs, { clock: "Khalf", opening: "O2", C: 12 });
    line("O2 (final call drawn)", o2, o1);
    const o3 = runRow(docs, { clock: "Khalf", opening: "O3", C: 12 });
    line("O3 (rounded mean between)", o3, o1);
    line("OLD (round 1, uniform clock)", runRow(docs, { clock: "K1", opening: "OLD", C: 12 }), o1);
    const dl = (x: Res[]) => x.map((r, i) => r.lost - o1[i].lost);
    const d2 = dl(o2), d3 = dl(o3);
    verdicts.O2better.push(avg(d2) < -2 * se(d2));
    verdicts.O3better.push(avg(d3) < -2 * se(d3));
    verdicts.O2noWorse.push(avg(d2) <= 2 * se(d2));
  }
  const kept = verdicts.O2better.every(Boolean) ? "O2" : verdicts.O3better.every(Boolean) ? "O3" : "O1";
  console.log(`  -> kept: ${kept}; item 1's cut at the last call ${verdicts.O2noWorse.every(Boolean) ? "WRONG (drawing loses no more)" : "holds (drawing loses more under at least one belief)"}`);
  console.log("");
}

// ---------- (k) clocks ----------
function partK(): void {
  console.log("== (k) Clocks under O1, ceiling C = 12 ==");
  console.log(" E documents, reading belief:");
  const docs = draw(priorE, reading, N, 9);
  const k1 = runRow(docs, { clock: "K1", opening: "O1", C: 12 });
  const s1 = line("K1 uniform (reference)", k1);
  const results: [string, ReturnType<typeof summary>, number[]][] = [];
  for (const clock of ["Khalf", "K2"] as Clock[]) {
    const res = runRow(docs, { clock, opening: "O1", C: 12 });
    const s = line(clock === "Khalf" ? "K1/2 halving" : "K2 doubling", res, k1);
    results.push([clock, s, res.map((x, i) => x.lost - k1[i].lost)]);
  }
  line("OLD (round 1)", runRow(docs, { clock: "K1", opening: "OLD", C: 12 }), k1);
  const qualifying = results.filter(([, s, dl]) => avg(dl) <= 2 * se(dl) && s.finalShare <= s1.finalShare);
  qualifying.sort((a, b) => a[1].calls - b[1].calls);
  console.log(`  qualifying: ${qualifying.map((x) => x[0]).join(", ") || "none"} -> kept: ${qualifying[0]?.[0] ?? "K1 (item 5 WRONG for this toy)"}`);
  console.log(" F known (exact law), 2,000 documents each: calls, slot-calls, born at a final call, ceiling hits, lost");
  for (const F of [0, 1, 2, 3, 5, 28, 100, 202]) {
    const fd = Array.from({ length: 2000 }, () => ({ F, b: exact(F) }));
    const cells = (["K1", "Khalf", "K2"] as Clock[]).map((clock) => {
      const s = summary(runRow(fd, { clock, opening: "O1", C: 12 }));
      return `${fmt(s.calls, 2)} ${fmt(s.slotCalls, 1)} ${fmt(s.finalShare, 2)} ${fmt(s.ceiling, 2)} ${fmt(s.lost, 2)}`;
    });
    const old = summary(runRow(fd, { clock: "K1", opening: "OLD", C: 12 }));
    console.log(`  F = ${String(F).padStart(3)} | K1: ${cells[0].padEnd(26)} | K1/2: ${cells[1].padEnd(26)} | K2: ${cells[2].padEnd(26)} | OLD: ${fmt(old.calls, 2)} ${fmt(old.slotCalls, 1)}`);
  }
  console.log("");
}

// ---------- (n) the law's family ----------
function partN(): void {
  console.log("== (n) Exact count law against Poisson(F), the tightest negative binomial with the right mean; E documents, O1 ==");
  const docsExact = draw(priorE, exact, N, 13), docsPois = docsExact.map((x) => ({ F: x.F, b: pois(x.F) }));
  for (const clock of ["Khalf", "K2"] as Clock[]) {
    const a = runRow(docsExact, { clock, opening: "O1", C: 12 });
    line(`${clock} exact law`, a);
    const p = runRow(docsPois, { clock, opening: "O1", C: 12 });
    const s = line(`${clock} Poisson(F) law`, p, a);
    const dl = p.map((x, i) => x.lost - a[i].lost);
    console.log(`  -> item 7 ${avg(dl) > 2 * se(dl) ? "holds (the negative binomial family loses facts the exact law keeps)" : "WRONG"} (${clock}); spare ${fmt(s.spare, 2)}`);
  }
  console.log("");
}

// ---------- (c) transfer ----------
function partC(): void {
  console.log("== (c) Transfer: the E-trained law on P documents, and P's own law (prior-only laws), O1 ==");
  for (const sizeP of [3, 1.9]) {
    const priorP = negBin(MEAN_P, sizeP), beliefP = belief(`P size ${sizeP}`, priorP), beliefEt = belief("E prior (transfer)", priorE);
    const docsE = draw(priorP, () => beliefEt, N, 17), docsP = docsE.map((x) => ({ F: x.F, b: beliefP }));
    for (const clock of ["Khalf", "K2"] as Clock[]) {
      console.log(` P size ${sizeP}, ${clock}:`);
      const own = runRow(docsP, { clock, opening: "O1", C: 12 });
      line("P's own law", own);
      line("E's law on P", runRow(docsE, { clock, opening: "O1", C: 12 }), own);
    }
  }
  console.log("");
}

// ---------- (d) duplicates ----------
function partD(): void {
  console.log("== (d) Duplicates, O1, laws knowing F: L1 counts kept slots, L2 counts distinct facts; 4,000 documents per cell ==");
  console.log("  clock  F  d    C | L1: coverage births/F calls ceiling | L2: coverage (SE) births/F calls ceiling");
  const verdict: string[] = [];
  for (const clock of ["Khalf", "K2"] as Clock[]) for (const F of [5, 20]) for (const d of [0, 0.1, 0.3]) {
    const l2ByC: { cov: number; covSe: number; bpf: number }[] = [];
    for (const C of [12, 24, 48]) {
      const docs = Array.from({ length: 4000 }, () => ({ F, b: exact(F) }));
      const cell = (counts: "L1" | "L2") => {
        const res = runRow(docs, { clock, opening: "O1", C, d, counts }, 23);
        const cov = res.map((x) => x.covered / F);
        return { cov: avg(cov), covSe: se(cov), bpf: avg(res.map((x) => x.births)) / F, calls: avg(res.map((x) => x.calls)), ceil: avg(res.map((x) => x.ceiling)) };
      };
      const a = cell("L1"), b = cell("L2");
      l2ByC.push({ cov: b.cov, covSe: b.covSe, bpf: b.bpf });
      if (d > 0 && b.cov < a.cov - 2 * Math.hypot(a.covSe ?? 0, b.covSe)) verdict.push(`L2 below L1 at ${clock} F=${F} d=${d} C=${C}`);
      if (d > 0 && b.cov > a.cov + 2 * Math.hypot(a.covSe ?? 0, b.covSe)) verdict.push("effect");
      console.log(`  ${clock.padEnd(5)} ${String(F).padStart(2)} ${d.toFixed(1)} ${String(C).padStart(2)} | ${fmt(a.cov)} ${fmt(a.bpf)} ${fmt(a.calls, 2)} ${fmt(a.ceil, 2)}`.padEnd(52) + ` | ${fmt(b.cov)} (${fmt(b.covSe)}) ${fmt(b.bpf)} ${fmt(b.calls, 2)} ${fmt(b.ceil, 2)}`);
    }
    const [c12, , c48] = l2ByC;
    if (c48.bpf > c12.bpf && Math.abs(c48.cov - c12.cov) <= 2 * Math.hypot(c12.covSe, c48.covSe) && d > 0)
      verdict.push(`loop? ${clock} F=${F} d=${d}: births/F ${fmt(c12.bpf)} -> ${fmt(c48.bpf)} with coverage ${fmt(c12.cov)} -> ${fmt(c48.cov)}`);
  }
  const below = verdict.filter((v) => v.startsWith("L2 below")), loops = verdict.filter((v) => v.startsWith("loop")), effect = verdict.includes("effect");
  console.log(`  -> L2 below L1: ${below.length ? below.join("; ") : "never"}; loop rule: ${loops.length ? loops.join("; ") : "not met"}; reading contents ${effect ? "adds coverage somewhere" : "adds nothing (no effect)"}`);
  console.log("");
}

// Round 2: bun check-round4.ts > output-round2.txt; round 3: ... round3 > output-round3.txt; round 4: ... round4 SEED OUT
const started = Date.now();
if (process.argv[2] === "round3") partRound3();
else if (process.argv[2] === "round4") await partRound4(Number(process.argv[3]), process.argv[4]);
else { partG(); partA(); partH(); partF(); partK(); partN(); partC(); partD(); partR(); }

// ---------- round 4 (H076 tier 1) ----------
// Documents are drawn once (seed 20261124); the simulation seed is the tier's seed. Per document and clock: facts lost,
// EMPTY slots and live duplicates at the last state, calls, slot-calls, training-weighted slot-calls and the end.
async function partRound4(seed: number, out: string): Promise<void> {
  if (!Number.isSafeInteger(seed) || !out) throw new Error("round4 needs SEED and OUT");
  const C = 320, docSeed = 20261124;
  const lowPrior = poisson(0.49), lowBelief = belief("Poisson(0.49)", lowPrior);
  const h070Belief = () => belief("H070 prior", priorE);
  const rows: { name: string; docs: Doc[]; o: Partial<Opts> }[] = [
    { name: "R1", docs: draw(priorE, reading, N, docSeed), o: {} },
    { name: "R2", docs: draw(priorE, () => beliefE, N, docSeed), o: {} },
    { name: "R3", docs: draw(priorE, (() => { const b = h070Belief(); return () => b; })(), N, docSeed), o: { law: "h070" } },
    { name: "R4", docs: draw(priorE, (() => { const b = h070Belief(); return () => b; })(), N, docSeed), o: { law: "h070", counts: "N0" } },
    { name: "low_pressure", docs: draw(lowPrior, () => lowBelief, N, docSeed), o: {} },
  ];
  const clocks: [string, Clock][] = [["comparison", "K2h"], ["treatment", "KH"]];
  const r4 = lawH070(priorE, 0, FMAX);
  const report: Record<string, unknown> = { round: 4, seed, document_seed: docSeed, ceiling: C, fmax: FMAX, documents: N,
    r4_law_mean: r4.mu, r4_treatment_births: Math.max(1, Math.round(r4.mu / 2)), rows: {} };
  for (const row of rows) {
    const arms: Record<string, unknown> = { F: row.docs.map((doc) => doc.F) };
    for (const [arm, clock] of clocks) {
      const res = runRow(row.docs, { clock, opening: "O3", C, ...row.o } as Opts, seed);
      arms[arm] = Object.fromEntries((["lost", "empty", "dups", "calls", "slotCalls", "wSlotCalls", "end"] as (keyof Res)[])
        .map((key) => [key, res.map((x) => x[key])]));
    }
    (report.rows as Record<string, unknown>)[row.name] = arms;
  }
  report.seconds = (Date.now() - started) / 1000;
  await Bun.write(out, JSON.stringify(report));
}

// ---------- added after the first run, report only ----------
function partR(): void {
  console.log("== (r) Added after the first run, report only: opening variants where a final call opens slots, and births at temperature 0.1 ==");
  for (const [bname, beliefOf] of [["prior-only", () => beliefE], ["reading", reading]] as [string, (F: number) => Belief][]) {
    const docs = draw(priorE, beliefOf, N, 5);
    for (const clock of ["K1", "Khalf", "K2"] as Clock[]) {
      console.log(` belief ${bname}, clock ${clock}:`);
      const o1 = runRow(docs, { clock, opening: "O1", C: 12 });
      line("O1", o1);
      for (const opening of ["O2", "O3", "O5"] as Opening[]) line(opening, runRow(docs, { clock, opening, C: 12 }), o1);
    }
  }
  console.log(" F known, O5 (temperature 0.1), K1/2 and K2: calls, slot-calls, born at a final call");
  for (const F of [1, 3, 28, 202]) {
    const fd = Array.from({ length: 2000 }, () => ({ F, b: exact(F) }));
    const cells = (["Khalf", "K2"] as Clock[]).map((clock) => { const s = summary(runRow(fd, { clock, opening: "O5", C: 12 })); return `${fmt(s.calls, 2)} ${fmt(s.slotCalls, 1)} ${fmt(s.finalShare, 2)} lost ${fmt(s.lost, 2)}`; });
    console.log(`  F = ${String(F).padStart(3)} | K1/2: ${cells[0].padEnd(28)} | K2: ${cells[1]}`);
  }
  console.log(" Duplicates, O5, L2, C = 12: coverage, births/F, calls");
  for (const clock of ["Khalf", "K2"] as Clock[]) for (const F of [5, 20]) {
    const docs = Array.from({ length: 4000 }, () => ({ F, b: exact(F) }));
    const res = runRow(docs, { clock, opening: "O5", C: 12, d: 0.3, counts: "L2" }, 23);
    console.log(`  ${clock.padEnd(5)} F = ${F}, d = 0.3: ${fmt(avg(res.map((x) => x.covered / F)))} ${fmt(avg(res.map((x) => x.births)) / F)} ${fmt(avg(res.map((x) => x.calls)), 2)}`);
  }
  console.log("");
}

// ---------- round 3 (prereg-round3.md) ----------
function partRound3(): void {
  console.log("== (q1) K2h against K1, openings O3, ceiling C = 12, E documents ==");
  const pass: boolean[] = [];
  let k1Share = 0, k2hShare = 0;
  for (const [bname, beliefOf] of [["prior-only", () => beliefE], ["reading", reading]] as [string, (F: number) => Belief][]) {
    console.log(` belief ${bname}:`);
    const docs = draw(priorE, beliefOf, N, 5);
    const k1 = runRow(docs, { clock: "K1", opening: "O3", C: 12 });
    const s1 = line("K1, O3", k1);
    line("K2, O3", runRow(docs, { clock: "K2", opening: "O3", C: 12 }), k1);
    const h = runRow(docs, { clock: "K2h", opening: "O3", C: 12 });
    const sh = line("K2h, O3", h, k1);
    const dl = h.map((x, i) => x.lost - k1[i].lost);
    pass.push(avg(dl) <= 2 * se(dl), sh.finalShare <= s1.finalShare);
    k1Share = Math.max(k1Share, s1.finalShare); k2hShare = Math.max(k2hShare, sh.finalShare);
  }
  console.log(" duplicates, L2, d = 0.3, C = 12 (4,000 documents): coverage (SE), births/F, calls; and L1 coverage");
  for (const F of [5, 20]) {
    const docs = Array.from({ length: 4000 }, () => ({ F, b: exact(F) }));
    const cov: Record<string, { m: number; s: number }> = {};
    const cells = (["K1", "K2", "K2h"] as Clock[]).map((clock) => {
      const res = runRow(docs, { clock, opening: "O3", C: 12, d: 0.3, counts: "L2" }, 23);
      const l1 = runRow(docs, { clock, opening: "O3", C: 12, d: 0.3, counts: "L1" }, 23);
      const cv = res.map((x) => x.covered / F);
      cov[clock] = { m: avg(cv), s: se(cv) };
      return `${clock}: ${fmt(avg(cv))} (${fmt(se(cv))}) ${fmt(avg(res.map((x) => x.births)) / F)} ${fmt(avg(res.map((x) => x.calls)), 2)}; L1 ${fmt(avg(l1.map((x) => x.covered / F)))}`;
    });
    console.log(`  F = ${String(F).padStart(2)} | ${cells.join(" | ")}`);
    pass.push(cov.K2h.m >= cov.K1.m - 2 * Math.hypot(cov.K1.s, cov.K2h.s));
  }
  console.log(`  -> ${pass.every(Boolean) ? "K2h replaces K1" : "K1 stays"} (checks: ${pass.map((p) => (p ? "pass" : "fail")).join(", ")}; largest share born at the ending call: K1 ${fmt(k1Share)}, K2h ${fmt(k2hShare)})`);
  console.log(" F known, O3: calls, slot-calls, born at the ending call, lost (2,000 documents each)");
  for (const F of [0, 1, 2, 3, 5, 28, 100, 202]) {
    const fd = Array.from({ length: 2000 }, () => ({ F, b: exact(F) }));
    const cells = (["K1", "K2", "K2h"] as Clock[]).map((clock) => { const s = summary(runRow(fd, { clock, opening: "O3", C: 12 })); return `${clock}: ${fmt(s.calls, 2)} ${fmt(s.slotCalls, 1)} ${fmt(s.finalShare, 2)} ${fmt(s.lost, 2)}`; });
    console.log(`  F = ${String(F).padStart(3)} | ${cells.join(" | ")}`);
  }
  console.log(" low pressure, Poisson(0.49) documents and law:");
  const lawLow = poisson(0.49), bLow = belief("Poisson(0.49)", lawLow), low = draw(lawLow, () => bLow, N, 3);
  const old = runRow(low, { clock: "K1", opening: "OLD", C: 12 });
  line("OLD (round 1)", old);
  line("K2h, O3", runRow(low, { clock: "K2h", opening: "O3", C: 12 }), old);
  console.log(" transfer (prior-only laws), K2h, O3:");
  for (const sizeP of [3, 1.9]) {
    const priorP = negBin(MEAN_P, sizeP), beliefP = belief(`P size ${sizeP}`, priorP), beliefEt = belief("E prior (transfer)", priorE);
    const docsE = draw(priorP, () => beliefEt, N, 17), docsP = docsE.map((x) => ({ F: x.F, b: beliefP }));
    const own = runRow(docsP, { clock: "K2h", opening: "O3", C: 12 });
    line(`P size ${sizeP}, P's own law`, own);
    line(`P size ${sizeP}, E's law on P`, runRow(docsE, { clock: "K2h", opening: "O3", C: 12 }), own);
  }
  console.log("");
}

console.log(`(ran in ${((Date.now() - started) / 1000).toFixed(0)} s)`);
