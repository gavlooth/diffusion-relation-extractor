// Toy of the creation, removal and stop rules of docs/slots_born_design.md (3f4bc42); questions and outcomes in
// prereg.md (written before this file). Exact dynamic programmes over slot counts; no sampling.
// Run: bun experiments/slots_born_toy/check.ts > experiments/slots_born_toy/output.txt

const FMAX = 150;
const LABEL_RATE = 0.243; // H056 frames: 381 labelled over 1,569 strict (MEASURED)
const MEAN_E = 27.8, MEAN_P = 20.2, DISPERSION = 3; // means MEASURED (plan §A3; H056 frames), dispersion ASSUMED

const lgammaTable: number[] = [];
function lgamma(x: number): number {
  // Lanczos for non-integers; exact log-factorial table for integers.
  if (Number.isInteger(x) && x >= 1 && x < 2000) {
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

// Negative binomial prior with mean mu and dispersion k, truncated at max and renormalised.
function negBin(mu: number, k: number, max = FMAX): { law: number[]; tail: number } {
  const raw = Array.from({ length: max + 1 }, (_, f) => Math.exp(lgamma(f + k) - lgamma(k) - lgamma(f + 1) + k * Math.log(k / (k + mu)) + f * Math.log(mu / (k + mu))));
  const total = raw.reduce((a, b) => a + b, 0);
  return { law: raw.map((p) => p / total), tail: 1 - total };
}
const point = (f: number) => Array.from({ length: f + 1 }, (_, i) => (i === f ? 1 : 0));
const meanOf = (law: number[]) => law.reduce((s, p, i) => s + i * p, 0);

// The creation law: posterior of the missing count m given n kept slots at level t under prior (exact population optimum).
function posterior(prior: number[], n: number, t: number): number[] {
  const out = new Array(Math.max(0, prior.length - n)).fill(0);
  if (t >= 1 && n > 0) throw new Error("no slots exist at t = 1");
  let total = 0;
  for (let m = 0; m < out.length; m++) {
    const f = n + m;
    if (prior[f] === 0) continue;
    const w = t >= 1 ? (n === 0 ? prior[f] : 0) : t <= 0 ? (m === 0 ? prior[f] : 0)
      : prior[f] * Math.exp(logChoose(f, n) + n * Math.log1p(-t) + m * Math.log(t));
    out[m] = w; total += w;
  }
  return total > 0 ? out.map((w) => w / total) : out;
}

// Births law: sum_m q(m) Bin(b; m, beta).
function birthLaw(q: number[], beta: number): number[] {
  const out = new Array(q.length).fill(0);
  for (let m = 0; m < q.length; m++) if (q[m] > 0) for (let b = 0; b <= m; b++) out[b] += q[m] * binom(m, b, beta);
  return out;
}

type Rules = { gate: boolean; earlyStop: "mean" | "classifier" | "none"; births: "draw" | "rounded" };
type Outcome = { calls: number; slotCalls: number; lost: number; spare: number; covered: number; births: number; birthsPerCall: number[] };

// One document with true count F and perfect content under a creation law (a prior's posterior, or a function), C calls.
// Laws depend only on (belief, n, k, C), so they are computed once per belief.
const lawCache = new WeakMap<object, Map<string, { q: number[]; mu: number; drawn: number[] }>>();
function cachedLaw(belief: number[] | ((n: number, t: number) => number[]), n: number, k: number, C: number) {
  let table = lawCache.get(belief);
  if (!table) { table = new Map(); lawCache.set(belief, table); }
  const key = `${n}|${k}|${C}`;
  let entry = table.get(key);
  if (!entry) {
    const t = 1 - k / C, beta = (t - (1 - (k + 1) / C)) / t;
    const q = typeof belief === "function" ? belief(n, t) : posterior(belief, n, t);
    entry = { q, mu: meanOf(q), drawn: birthLaw(q, beta) };
    table.set(key, entry);
  }
  return entry;
}
function runDocument(F: number, belief: number[] | ((n: number, t: number) => number[]), C: number, rules: Rules): Outcome {
  // dist[n] = P(state: n true facts covered, still running) before call k.
  let dist = new Map<number, number>([[0, 1]]);
  const out: Outcome = { calls: 0, slotCalls: 0, lost: 0, spare: 0, covered: 0, births: 0, birthsPerCall: [] };
  const finish = (n: number, p: number) => { out.lost += p * (F - n); out.covered += p * n; };
  for (let k = 0; k < C; k++) {
    const t = 1 - k / C, next = 1 - (k + 1) / C, beta = (t - next) / t;
    const nextDist = new Map<number, number>();
    for (const [n, p] of dist) {
      out.calls += p;
      const { q, mu, drawn } = cachedLaw(belief, n, k, C);
      const due = !rules.gate || mu >= 0.5;
      if (rules.earlyStop === "classifier" && q[0] > 0.5) { out.slotCalls += p * n; finish(n, p); continue; }
      let law: number[];
      if (!due) law = [1];
      else if (rules.births === "draw") law = drawn;
      else { const b = Math.round(beta * mu); law = Array.from({ length: b + 1 }, (_, i) => (i === b ? 1 : 0)); }
      for (let b = 0; b < law.length; b++) {
        const pb = p * law[b];
        if (pb === 0) continue;
        const filled = Math.min(b, F - n), spare = b - filled;
        out.slotCalls += pb * (n + b);
        out.spare += pb * spare;
        out.births += pb * b;
        out.birthsPerCall[b] = (out.birthsPerCall[b] ?? 0) + pb;
        const n2 = n + filled;
        const changed = b > 0; // spare newborns are removed in the same call, also a change
        const stop = (rules.earlyStop === "mean" && !due && !changed) || k === C - 1;
        if (stop) finish(n2, pb); else nextDist.set(n2, (nextDist.get(n2) ?? 0) + pb);
      }
    }
    dist = nextDist;
  }
  for (const [n, p] of dist) finish(n, p);
  return out;
}

function averageOver(prior: number[], fn: (F: number) => Outcome): Outcome {
  const acc: Outcome = { calls: 0, slotCalls: 0, lost: 0, spare: 0, covered: 0, births: 0, birthsPerCall: [] };
  prior.forEach((p, F) => {
    if (p === 0) return;
    const o = fn(F);
    for (const key of ["calls", "slotCalls", "lost", "spare", "covered", "births"] as const) acc[key] += p * o[key];
  });
  return acc;
}
const fmt = (x: number, d = 3) => x.toFixed(d);
const rules = (gate: boolean, earlyStop: Rules["earlyStop"], births: Rules["births"]): Rules => ({ gate, earlyStop, births });

// ---------- (a) ----------
function partA(): void {
  console.log("== (a) Exactness and the true count ==");
  const { law: priorE, tail } = negBin(MEAN_E, DISPERSION);
  console.log(`prior E: NegBin(mean ${MEAN_E}, dispersion ${DISPERSION}) truncated at ${FMAX} (tail mass ${tail.toExponential(2)}), mean ${fmt(meanOf(priorE))}`);
  for (const C of [12, 24]) {
    // (a1) plain exact reverse as a generative chain over n.
    let dist = new Array(FMAX + 1).fill(0); dist[0] = 1;
    for (let k = 0; k < C; k++) {
      const t = 1 - k / C, beta = (t - (1 - (k + 1) / C)) / t;
      const next = new Array(FMAX + 1).fill(0);
      dist.forEach((p, n) => { if (p === 0) return; birthLaw(posterior(priorE, n, t), beta).forEach((pb, b) => { next[n + b] += p * pb; }); });
      dist = next;
    }
    const mass = dist.reduce((a, b) => a + b, 0);
    const tv = 0.5 * dist.reduce((s, p, n) => s + Math.abs(p - priorE[n]), 0);
    console.log(`(a1) C = ${C}: total mass ${mass.toPrecision(15)}; total variation between final count and prior ${tv.toExponential(2)} -> ${Math.abs(mass - 1) <= 1e-9 && tv <= 1e-9 ? "PASS" : "FAIL"}`);
    for (const F of [0, 3, 28]) {
      const o = runDocument(F, point(F), C, rules(false, "none", "draw"));
      console.log(`(a1) C = ${C}, F known = ${F}: expected final covered ${fmt(o.covered, 9)}, facts lost ${o.lost.toExponential(1)}, spare ${o.spare.toExponential(1)} -> ${Math.abs(o.covered - F) <= 1e-9 ? "PASS" : "FAIL"}`);
    }
    const plain = averageOver(priorE, (F) => runDocument(F, priorE, C, rules(false, "none", "draw")));
    const noted = averageOver(priorE, (F) => runDocument(F, priorE, C, rules(true, "mean", "draw")));
    console.log(`(a2) C = ${C}, documents drawn from the prior, law = prior posterior:`);
    console.log(`     plain reverse:  calls ${fmt(plain.calls)}, slot-calls ${fmt(plain.slotCalls, 1)}, facts covered ${fmt(plain.covered)} of ${fmt(meanOf(priorE))}, lost ${fmt(plain.lost)}, spare births ${fmt(plain.spare)}`);
    console.log(`     note's rules:   calls ${fmt(noted.calls)}, slot-calls ${fmt(noted.slotCalls, 1)}, facts covered ${fmt(noted.covered)}, lost ${fmt(noted.lost)}, spare births ${fmt(noted.spare)}`);
  }
  console.log("");
}

// ---------- (b) and (c) ----------
function partBC(): void {
  console.log("== (b) Content-only partly labelled documents; (c) transfer ==");
  const priorE = negBin(MEAN_E, DISPERSION).law, priorP = negBin(MEAN_P, DISPERSION).law;
  // Labelled-count law of P documents (thinned by the label rate, at least one label).
  const labelled = new Array(FMAX + 1).fill(0);
  priorP.forEach((p, F) => { for (let L = 1; L <= F; L++) labelled[L] += p * binom(F, L, LABEL_RATE); });
  const keep = labelled.reduce((a, b) => a + b, 0);
  const labelledLaw = labelled.map((p) => p / keep);
  // The law is a function of (n, t). Content-only: P documents carry no creation loss, so the optimum is E's posterior.
  // Check: the mixture optimum with P's creation weight 0 equals E's posterior at every (n, t) on a grid.
  const mixturePosterior = (wE: number, wP: number, lawP: number[], n: number, t: number) => {
    const qE = posterior(priorE, n, t), qP = posterior(lawP, n, t);
    // Weights of each source's evidence P(n | source, t) times its document share.
    const evidence = (prior: number[]) => prior.reduce((s, p, f) => s + (f >= n ? p * binom(f, n, 1 - t) : 0), 0);
    const a = wE * evidence(priorE), b = wP * evidence(lawP);
    const len = Math.max(qE.length, qP.length);
    return Array.from({ length: len }, (_, m) => (a * (qE[m] ?? 0) + b * (qP[m] ?? 0)) / (a + b));
  };
  let worst = 0;
  for (const t of [0.95, 0.75, 0.5, 0.25, 0.05]) for (const n of [0, 3, 10, 25]) {
    const q = mixturePosterior(1, 0, labelledLaw, n, t), e = posterior(priorE, n, t);
    for (let m = 0; m < e.length; m++) worst = Math.max(worst, Math.abs((q[m] ?? 0) - e[m]));
  }
  console.log(`(b) content-only mix 13 P : 1 E, largest difference from the E-only law over a grid of (n, t): ${worst.toExponential(2)} -> ${worst <= 1e-12 ? "PASS" : "FAIL"}`);
  // The harm avoided: P documents trained on the false target "no labelled facts remain" (their labelled facts as the list).
  // A source-blind law fitted to the 1 : 13 mixture is the mixture posterior; run it as a belief.
  const C = 12;
  const runWithLaw = (truth: number[], law: (n: number, t: number) => number[]) =>
    averageOver(truth, (F) => runDocument(F, law, C, rules(true, "mean", "draw")));
  const falseZero = (n: number, t: number) => mixturePosterior(1, 13, labelledLaw, n, t);
  const eOnly = (n: number, t: number) => posterior(priorE, n, t);
  const pOwn = (n: number, t: number) => posterior(priorP, n, t);
  const row = (name: string, truth: number[], law: (n: number, t: number) => number[]) => {
    const o = runWithLaw(truth, law);
    console.log(`  ${name}: true mean ${fmt(meanOf(truth))}, facts covered ${fmt(o.covered)}, lost ${fmt(o.lost)}, spare births ${fmt(o.spare)}, calls ${fmt(o.calls)}`);
  };
  console.log("(b) harm avoided, false target 'no labelled facts remain' on P (source-blind law fitted to 1 E : 13 P):");
  row("E documents", priorE, falseZero);
  row("P documents", priorP, falseZero);
  console.log("(b) content-only (the note): the law is E's posterior");
  row("E documents", priorE, eOnly);
  console.log("(c)(i) transfer, source-blind law trained on E, applied to P:");
  row("P documents", priorP, eOnly);
  console.log("(c)(iii) P with its own law (strict audit lists as reference):");
  row("P documents", priorP, pOwn);
  const sdP = Math.sqrt(MEAN_P + MEAN_P * MEAN_P / DISPERSION);
  console.log(`(c)(iii) standard error of P's mean count from 115 audited documents: ${fmt(sdP / Math.sqrt(115))} (sd ${fmt(sdP)}); (c)(ii) source visible but untrained: undetermined`);
  console.log("");
}

// ---------- (d) duplicates ----------
function partD(): void {
  console.log("== (d) Duplicates: L1 reads the number of kept slots, L2 reads distinct facts covered ==");
  console.log("  F  d    C | L1: coverage births/F calls | L2: coverage births/F calls");
  for (const F of [5, 20]) for (const d of [0, 0.1, 0.3]) for (const C of [12, 24, 48]) {
    const cells = (["L1", "L2"] as const).map((law) => {
      // state: covered c, live duplicates u; key c*1000+u
      let dist = new Map<number, number>([[0, 1]]);
      let calls = 0, births = 0, coverage = 0;
      for (let k = 0; k < C; k++) {
        const t = 1 - k / C, beta = (t - (1 - (k + 1) / C)) / t;
        const next = new Map<number, number>();
        for (const [key, p] of dist) {
          const c = Math.floor(key / 1000), u = key % 1000;
          calls += p;
          const m = law === "L1" ? F - c - u : F - c;
          const due = m >= 0.5;
          // existing duplicates turn EMPTY (and are dropped) with probability 0.5 each
          for (let r = 0; r <= u; r++) {
            const pr = binom(u, r, 0.5);
            const bLaw = due ? Array.from({ length: m + 1 }, (_, b) => binom(m, b, beta)) : [1];
            bLaw.forEach((pb0, b) => {
              if (pb0 === 0) return;
              for (let dup = 0; dup <= b; dup++) {
                const pd = c > 0 ? binom(b, dup, d) : (dup === 0 ? 1 : 0);
                const pp = p * pr * pb0 * pd; if (pp === 0) continue;
                births += pp * b;
                const fill = Math.min(b - dup, F - c);
                const c2 = c + fill, u2 = u - r + dup + (b - dup - fill);
                const changed = b > 0 || r > 0;
                if ((!due && !changed) || k === C - 1) coverage += pp * c2;
                else { const k2 = c2 * 1000 + u2; next.set(k2, (next.get(k2) ?? 0) + pp); }
              }
            });
          }
        }
        dist = next;
      }
      return `${fmt(coverage / F)} ${fmt(births / F)} ${fmt(calls, 2)}`;
    });
    console.log(`  ${String(F).padStart(2)} ${d.toFixed(1)} ${String(C).padStart(2)} | ${cells[0].padEnd(26)} | ${cells[1]}`);
  }
  console.log("");
}

// ---------- (e) calls against the number of facts ----------
function partE(): void {
  console.log("== (e) Calls against the number of facts, F known ==");
  console.log("  F    C | calls  slot-calls  births/call(mean over calls with births)  99th pct births/call  coverage | one birth per call: coverage");
  for (const C of [12, 24]) for (const F of [0, 1, 2, 5, 28, 100, 202]) {
    const o = runDocument(F, point(F), C, rules(true, "mean", "draw"));
    const callsWithBirths = o.birthsPerCall.reduce((s, p, b) => s + (b > 0 ? p : 0), 0);
    const meanBirths = callsWithBirths > 0 ? o.births / callsWithBirths : 0;
    const total = o.birthsPerCall.reduce((s, p) => s + (p ?? 0), 0);
    let acc = 0, p99 = 0;
    for (let b = 0; b < o.birthsPerCall.length; b++) { acc += o.birthsPerCall[b] ?? 0; if (acc >= 0.99 * total) { p99 = b; break; } }
    console.log(`  ${String(F).padStart(3)} ${String(C).padStart(2)} | ${fmt(o.calls, 2).padStart(5)}  ${fmt(o.slotCalls, 1).padStart(10)}  ${fmt(meanBirths, 2).padStart(10)}  ${String(p99).padStart(10)}  ${F > 0 ? fmt(o.covered / F) : "  -  "} | ${F > 0 ? fmt(Math.min(F, C) / F) : "-"}`);
  }
  // Added after the first run, report only (not in prereg.md): (e) with the rounded-mean births that (f) keeps.
  console.log("(e') added after the first run, report only: the same with rounded-mean births b = round(beta mu)");
  for (const C of [12, 24]) for (const F of [1, 2, 5, 28, 202]) {
    const o = runDocument(F, point(F), C, rules(true, "mean", "rounded"));
    console.log(`  ${String(F).padStart(3)} ${String(C).padStart(2)} | calls ${fmt(o.calls, 2)}, slot-calls ${fmt(o.slotCalls, 1)}, coverage ${fmt(o.covered / F)}`);
  }
  console.log("");
}

// ---------- (f) three closing mechanisms ----------
function partF(): void {
  console.log("== (f) Closing mechanisms, documents from E's prior (F uncertain), C = 12 ==");
  const priorE = negBin(MEAN_E, DISPERSION).law;
  const C = 12;
  const cases: [string, Rules][] = [
    ["(i) formula, births drawn", rules(true, "mean", "draw")],
    ["(i') formula, rounded mean", rules(true, "mean", "rounded")],
    ["(ii) diffused count of slots (same births law as (i) when exact)", rules(true, "mean", "draw")],
    ["(iii) stop classifier P(m = 0) > 1/2, (i)'s creation", rules(true, "classifier", "draw")],
    ["no early stop (reference)", rules(true, "none", "draw")],
  ];
  for (const [name, r] of cases) {
    const all = averageOver(priorE, (F) => runDocument(F, priorE, C, r));
    const few = [0, 1, 2, 5].map((F) => runDocument(F, priorE, C, r));
    console.log(`${name}:`);
    console.log(`   prior-averaged: facts lost ${fmt(all.lost)} of ${fmt(meanOf(priorE))}, calls ${fmt(all.calls)}, slot-calls ${fmt(all.slotCalls, 1)}, spare births ${fmt(all.spare)}`);
    console.log(`   F = 0, 1, 2, 5: calls ${few.map((o) => fmt(o.calls, 2)).join(", ")}; slot-calls ${few.map((o) => fmt(o.slotCalls, 1)).join(", ")}; lost ${few.map((o) => fmt(o.lost, 2)).join(", ")}; spare ${few.map((o) => fmt(o.spare, 2)).join(", ")}`);
  }
}

partA();
partBC();
partD();
partE();
partF();
