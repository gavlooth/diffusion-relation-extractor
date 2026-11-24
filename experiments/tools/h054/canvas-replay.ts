// H054 offline test B: padded circuit work of H053's logged updates at 256 slots against a free
// label-fit oracle canvas. H053 logs per update the documents, labelled facts, exhaustive documents
// and facts, and each physical microbatch's document count (metrics.jsonl), not which documents
// were in it; so each update is rebuilt from the measured corpus (docs.tsv): its exhaustive and
// partial documents are drawn until both labelled-fact totals match the log (within 10% or 3
// facts), sorted by tokens as the planner orders them, and cut into the logged microbatch sizes.
// The circuit runs on [documents, largest canvas in the call] (chain_circuit.rs `padded()`),
// sequentially over its positions.
// Usage: bun canvas-replay.ts docs.tsv steps.jsonl > replay.json
const [docsPath, stepsPath] = Bun.argv.slice(2);
const BLOCK = 32, FIELDS = 5, TODAY = 1280, DRAWS = 40;
const pools: Record<"exhaustive" | "partial", { tokens: number[]; facts: number[] }> = { exhaustive: { tokens: [], facts: [] }, partial: { tokens: [], facts: [] } };
const text = await Bun.file(docsPath).text();
for (let start = 0; start < text.length; ) {
  let end = text.indexOf("\n", start); if (end < 0) end = text.length;
  const [split, source, , tokens, facts] = text.slice(start, end).split("\t"); start = end + 1;
  const n = Number(tokens);
  if (split !== "train" || n === 0 || n > 512) continue;
  const pool = pools[source === "redocred" ? "exhaustive" : "partial"]; pool.tokens.push(n); pool.facts.push(Number(facts));
}
// Smallest canvas holding the labels: partial documents their L facts (tail open), exhaustive
// documents also the stop field R_L.
const oracleBlocks = (facts: number, exhaustive: boolean) => Math.min(40, exhaustive ? Math.ceil((FIELDS * facts + 1) / BLOCK) : Math.max(1, Math.ceil(FIELDS * facts / BLOCK)));
let state = 20261121;
const random = () => { state = (state + 0x6d2b79f5) >>> 0; let t = state; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const near = (value: number, target: number) => Math.abs(value - target) <= Math.max(3, 0.1 * target);
type Doc = { tokens: number; facts: number; exhaustive: boolean };
function draw(kind: "exhaustive" | "partial", count: number, target: number): Doc[] | null {
  const pool = pools[kind];
  for (let attempt = 0; attempt < 20000; attempt++) {
    const docs = Array.from({ length: count }, () => { const i = Math.floor(random() * pool.tokens.length); return { tokens: pool.tokens[i], facts: pool.facts[i], exhaustive: kind === "exhaustive" }; });
    if (count === 0 || near(docs.reduce((s, d) => s + d.facts, 0), target)) return docs;
  }
  return null;
}
// Today: padded = documents x 1,280 per call; oracle in the logged membership; oracle repacked
// into rows of 512 tokens, at most 16 rows (8,192 padded tokens) per call, slots no longer binding.
const totals = { updates: 0, unmatched_updates: 0, documents: 0, calls_today: 0, calls_repacked: 0,
  padded_today: 0, padded_oracle_same_calls: 0, padded_oracle_repacked: 0, unpadded_oracle: 0,
  sequential_today: 0, sequential_oracle_same_calls: 0, sequential_oracle_repacked: 0 };
const perUpdate: unknown[] = [];
for (const line of (await Bun.file(stepsPath).text()).trim().split("\n")) {
  const step = JSON.parse(line); const exhaustive = step.ex, partial = step.docs - step.ex;
  if (step.mb.reduce((s: number, d: number) => s + d, 0) !== step.docs) { totals.unmatched_updates++; continue; }
  const acc = { padded_today: 0, padded_same: 0, padded_repacked: 0, unpadded: 0, sequential_today: 0, sequential_same: 0, sequential_repacked: 0, calls_repacked: 0 };
  let matched = 0;
  for (let k = 0; k < DRAWS; k++) {
    const ex = draw("exhaustive", exhaustive, step.exf), pa = draw("partial", partial, step.facts - step.exf);
    if (!ex || !pa) continue; matched++;
    const docs = [...ex, ...pa].sort((a, b) => b.tokens - a.tokens);
    const blocks = docs.map((d) => oracleBlocks(d.facts, d.exhaustive));
    let at = 0;
    for (const size of step.mb) {
      const qm = BLOCK * Math.max(...blocks.slice(at, at + size));
      acc.padded_today += size * TODAY; acc.padded_same += size * qm; acc.sequential_today += TODAY; acc.sequential_same += qm; at += size;
    }
    acc.unpadded += BLOCK * blocks.reduce((s, b) => s + b, 0);
    // Repack: first-fit decreasing rows of 512 tokens; calls of at most 16 rows, documents in canvas order.
    const order = docs.map((d, i) => ({ d, b: blocks[i] })).sort((x, y) => y.b - x.b || y.d.tokens - x.d.tokens);
    const rows: { tokens: number; qm: number; n: number }[] = [];
    for (const { d, b } of order) { const row = rows.find((r) => r.tokens + d.tokens <= 512); if (row) { row.tokens += d.tokens; row.n++; } else rows.push({ tokens: d.tokens, qm: b, n: 1 }); }
    for (let r = 0; r < rows.length; r += 16) {
      const call = rows.slice(r, r + 16); const qm = BLOCK * Math.max(...call.map((x) => x.qm));
      acc.padded_repacked += call.reduce((s, x) => s + x.n, 0) * qm; acc.sequential_repacked += qm; acc.calls_repacked++;
    }
  }
  if (matched === 0) { totals.unmatched_updates++; continue; }
  totals.updates++; totals.documents += step.docs; totals.calls_today += step.mb.length; totals.calls_repacked += acc.calls_repacked / matched;
  totals.padded_today += acc.padded_today / matched; totals.padded_oracle_same_calls += acc.padded_same / matched;
  totals.padded_oracle_repacked += acc.padded_repacked / matched; totals.unpadded_oracle += acc.unpadded / matched;
  totals.sequential_today += acc.sequential_today / matched; totals.sequential_oracle_same_calls += acc.sequential_same / matched;
  totals.sequential_oracle_repacked += acc.sequential_repacked / matched;
  perUpdate.push({ step: step.step, documents: step.docs, exhaustive, labelled_facts: step.facts, calls: step.mb.length, matched_draws: matched,
    padded_today: acc.padded_today / matched, padded_oracle_same_calls: Math.round(acc.padded_same / matched),
    padded_oracle_repacked: Math.round(acc.padded_repacked / matched), sequential_today: acc.sequential_today / matched,
    sequential_oracle_same_calls: Math.round(acc.sequential_same / matched), sequential_oracle_repacked: Math.round(acc.sequential_repacked / matched) });
}
const per = (v: number) => +(v / totals.documents).toFixed(1);
console.log(JSON.stringify({
  kind: "h054_test_b_padded_work", draws_per_update: DRAWS, totals,
  per_consumed_document: { padded_today: per(totals.padded_today), padded_oracle_same_calls: per(totals.padded_oracle_same_calls),
    padded_oracle_repacked: per(totals.padded_oracle_repacked), unpadded_oracle: per(totals.unpadded_oracle),
    sequential_today: per(totals.sequential_today), sequential_oracle_same_calls: per(totals.sequential_oracle_same_calls),
    sequential_oracle_repacked: per(totals.sequential_oracle_repacked) },
  per_update: perUpdate,
}, null, 1));
