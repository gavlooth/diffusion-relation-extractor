// H054 tier 0, pass 2: canvas sizes from docs.tsv (split, source, language, tokens, L).
// Usage: bun canvas-analysis.ts docs.tsv > tier0.json
const [path] = Bun.argv.slice(2);
const MAX_TOKENS = 512, BLOCK = 32, FIELDS = 5, TODAY_SLOTS = 256;
const TODAY_POSITIONS = FIELDS * TODAY_SLOTS; // query_count(N) = 256 for every N <= 512
const SOURCES = ["klue", "redfm", "redocred", "sredfm", "webred"];
// Blocks holding L facts (positions 0..5L-1) and L facts plus the stop field R_L (position 5L).
const factBlocks = (l: number) => Math.max(1, Math.ceil(FIELDS * l / BLOCK));
const stopBlocks = (l: number) => Math.ceil((FIELDS * l + 1) / BLOCK);
const band = (tokens: number) => Math.min(7, Math.floor((tokens - 1) / 64)); // 64-token bands up to 512

type Docs = { tokens: Uint16Array; facts: Uint16Array; source: Uint8Array; length: number };
const make = (n: number): Docs => ({ tokens: new Uint16Array(n), facts: new Uint16Array(n), source: new Uint8Array(n), length: 0 });
const train = make(12_500_000), validation = make(200_000);
let over = { train: 0, validation: 0 }, empty = 0;
const text = await Bun.file(path).text();
let start = 0;
while (start < text.length) {
  let end = text.indexOf("\n", start); if (end < 0) end = text.length;
  const [split, source, , tokens, facts] = text.slice(start, end).split("\t"); start = end + 1;
  if (!split) continue;
  const n = Number(tokens);
  if (n === 0) { empty++; continue; }
  if (n > MAX_TOKENS) { over[split as "train" | "validation"]++; continue; }
  const docs = split === "train" ? train : validation;
  docs.tokens[docs.length] = n; docs.facts[docs.length] = Math.min(65535, Number(facts));
  docs.source[docs.length] = SOURCES.indexOf(source); docs.length++;
}

const quantile = (sorted: ArrayLike<number>, q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
function summary(values: number[]) {
  const sorted = Float64Array.from(values).sort();
  return { documents: sorted.length, mean: +(sorted.reduce((s, v) => s + v, 0) / Math.max(1, sorted.length)).toFixed(3),
    q50: quantile(sorted, 0.5), q90: quantile(sorted, 0.9), q99: quantile(sorted, 0.99), q999: quantile(sorted, 0.999),
    q9999: quantile(sorted, 0.9999), max: sorted[sorted.length - 1] };
}
const indices = (docs: Docs, keep: (i: number) => boolean) => { const out: number[] = []; for (let i = 0; i < docs.length; i++) if (keep(i)) out.push(i); return out; };
const needed = (docs: Docs, i: number) => stopBlocks(docs.facts[i]);

function distributions(docs: Docs) {
  const all = indices(docs, () => true);
  const by = (key: (i: number) => string) => {
    const groups = new Map<string, number[]>();
    for (const i of all) { const k = key(i); (groups.get(k) ?? groups.set(k, []).get(k)!).push(needed(docs, i)); }
    return Object.fromEntries([...groups.entries()].sort().map(([k, v]) => [k, summary(v)]));
  };
  return {
    labelled_facts: summary(all.map((i) => docs.facts[i])),
    blocks_for_facts: summary(all.map((i) => factBlocks(docs.facts[i]))),
    blocks_for_facts_and_stop: summary(all.map((i) => needed(docs, i))),
    blocks_by_source: by((i) => SOURCES[docs.source[i]]),
    blocks_by_token_band: by((i) => `${band(docs.tokens[i]) * 64 + 1}-${band(docs.tokens[i]) * 64 + 64}`),
    tokens: summary(all.map((i) => docs.tokens[i])),
  };
}

// Predictors: a table from a group key to a start canvas in blocks, fitted on train.
type Key = (docs: Docs, i: number) => number;
const KEYS: Record<string, Key> = {
  constant: () => 0,
  token_band_64: (d, i) => band(d.tokens[i]),
  token_band_16: (d, i) => Math.floor((d.tokens[i] - 1) / 16),
  source_and_token_band_64: (d, i) => d.source[i] * 8 + band(d.tokens[i]),
};
function groupsOf(docs: Docs, key: Key) {
  const groups = new Map<number, number[]>();
  for (let i = 0; i < docs.length; i++) { const k = key(docs, i); (groups.get(k) ?? groups.set(k, []).get(k)!).push(needed(docs, i)); }
  for (const values of groups.values()) values.sort((a, b) => a - b);
  return groups;
}
// Training cost of a start b0 when B blocks are needed: one all-hidden alignment pass per canvas
// tried (b0, b0+1, ..., max(b0,B)) plus 1.8 further passes on the final canvas (plan A3.1: 0.8
// detached first pass + 1 attached pass), all proportional to the canvas.
const trainingCost = (b0: number, b: number) => { const last = Math.max(b0, b); let sum = 0; for (let k = b0; k <= last; k++) sum += k; return sum + 1.8 * last; };
function costOptimalStart(values: number[]) {
  let best = 1, bestCost = Infinity;
  for (let b0 = 1; b0 <= values[values.length - 1]; b0++) {
    let cost = 0; for (const b of values) cost += trainingCost(b0, b);
    if (cost < bestCost) { bestCost = cost; best = b0; }
  }
  return best;
}
function evaluate(docs: Docs, key: Key, table: Map<number, number>, fallback: number) {
  let start = 0, final = 0, cost = 0; const expansions = [0, 0, 0, 0];
  for (let i = 0; i < docs.length; i++) {
    const b0 = table.get(key(docs, i)) ?? fallback; const b = needed(docs, i);
    start += b0; final += Math.max(b0, b); cost += trainingCost(b0, b);
    expansions[Math.min(3, Math.max(0, b - b0))]++;
  }
  const n = docs.length;
  return { start_positions_per_document: +(BLOCK * start / n).toFixed(1), final_positions_per_document: +(BLOCK * final / n).toFixed(1),
    covered_share: +(expansions[0] / n).toFixed(5), one_expansion: +(expansions[1] / n).toFixed(5),
    two_expansions: +(expansions[2] / n).toFixed(5), three_or_more: +(expansions[3] / n).toFixed(6),
    training_passes_cost_positions_per_document: +(BLOCK * cost / n).toFixed(1) };
}
function predictors() {
  const out: Record<string, unknown> = {};
  for (const [name, key] of Object.entries(KEYS)) {
    const groups = groupsOf(train, key);
    const all = Array.from({ length: train.length }, (_, i) => needed(train, i)).sort((a, b) => a - b);
    const rules: Record<string, unknown> = {};
    for (const q of [0.5, 0.9, 0.99, 0.999]) {
      const table = new Map([...groups.entries()].map(([k, v]) => [k, quantile(v, q)]));
      rules[`quantile_${q}`] = { train: evaluate(train, key, table, quantile(all, q)), validation: evaluate(validation, key, table, quantile(all, q)),
        start_blocks_by_group: Object.fromEntries([...table.entries()].sort((a, b) => a[0] - b[0])) };
    }
    const optimal = new Map([...groups.entries()].map(([k, v]) => [k, costOptimalStart(v)]));
    rules.training_cost_optimal = { train: evaluate(train, key, optimal, costOptimalStart(all)),
      validation: evaluate(validation, key, optimal, costOptimalStart(all)),
      start_blocks_by_group: Object.fromEntries([...optimal.entries()].sort((a, b) => a[0] - b[0])) };
    out[name] = rules;
  }
  const oracle = (docs: Docs) => { let s = 0, c = 0; for (let i = 0; i < docs.length; i++) { const b = needed(docs, i); s += b; c += trainingCost(b, b); } return {
    positions_per_document: +(BLOCK * s / docs.length).toFixed(1), training_passes_cost_positions_per_document: +(BLOCK * c / docs.length).toFixed(1) }; };
  out.oracle = { train: oracle(train), validation: oracle(validation) };
  out.today = { positions_per_document: TODAY_POSITIONS, training_passes_cost_positions_per_document: 2.8 * TODAY_POSITIONS };
  out.one_block_start = { train: evaluate(train, KEYS.constant, new Map([[0, 1]]), 1), validation: evaluate(validation, KEYS.constant, new Map([[0, 1]]), 1) };
  return out;
}

// Microbatches: the circuit runs on [documents, Qm] with Qm the largest canvas in the call
// (chain_circuit.rs `padded()`), sequentially over Qm slots. Logical batches of 128 random
// training documents; microbatches filled in planner order (dominant resource, descending) until
// 8192 tokens or 8192 slots (H053 options; row fragmentation ignored).
function microbatches(canvasSlots: (i: number) => number, seed: number) {
  let state = seed >>> 0; const random = () => { state = (state + 0x6d2b79f5) >>> 0; let t = state; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  let documents = 0, padded = 0, unpadded = 0, sequential = 0, batches = 0;
  for (let logical = 0; logical < 2000; logical++) {
    const batch = Array.from({ length: 128 }, () => Math.floor(random() * train.length));
    batch.sort((a, b) => Math.max(train.tokens[b] * 2048, canvasSlots(b) * 512) - Math.max(train.tokens[a] * 2048, canvasSlots(a) * 512));
    let tokens = 0, slots = 0, members: number[] = [];
    const close = () => { if (!members.length) return; const qm = Math.max(...members.map(canvasSlots));
      padded += members.length * qm; unpadded += members.reduce((s, i) => s + canvasSlots(i), 0); sequential += qm; batches++; documents += members.length; members = []; tokens = 0; slots = 0; };
    for (const i of batch) {
      if (tokens + train.tokens[i] > 8192 || slots + canvasSlots(i) > 8192) close();
      members.push(i); tokens += train.tokens[i]; slots += canvasSlots(i);
    }
    close();
  }
  return { documents_per_microbatch: +(documents / batches).toFixed(1), microbatches_per_128_documents: +(batches * 128 / documents).toFixed(2),
    circuit_positions_per_document_padded: +(FIELDS * padded / documents).toFixed(1), circuit_positions_per_document_unpadded: +(FIELDS * unpadded / documents).toFixed(1),
    sequential_positions_per_document: +(FIELDS * sequential / documents).toFixed(2) };
}
function batching() {
  const slotsOf = (blocks: (i: number) => number) => (i: number) => Math.ceil(BLOCK * blocks(i) / FIELDS);
  const table = (key: Key, q: number) => { const groups = groupsOf(train, key); return new Map([...groups.entries()].map(([k, v]) => [k, q < 0 ? costOptimalStart(v) : quantile(v, q)])); };
  const band64 = KEYS.token_band_64;
  const rule = (q: number) => { const t = table(band64, q); return slotsOf((i) => Math.max(t.get(band64(train, i))!, needed(train, i))); };
  return {
    today: microbatches(() => TODAY_SLOTS, 1),
    oracle: microbatches(slotsOf((i) => needed(train, i)), 1),
    token_band_64_quantile_0_9: microbatches(rule(0.9), 1),
    token_band_64_quantile_0_99: microbatches(rule(0.99), 1),
    token_band_64_training_cost_optimal: microbatches(rule(-1), 1),
    one_block_start: microbatches(slotsOf((i) => Math.max(1, needed(train, i))), 1),
  };
}

console.log(JSON.stringify({
  kind: "h054_tier0_canvas", block_positions: BLOCK, today_positions: TODAY_POSITIONS,
  kept: { train: train.length, validation: validation.length }, skipped_over_512_tokens: over, empty_text: empty,
  exhaustive_share: { train: +(indices(train, (i) => train.source[i] === 2).length / train.length).toFixed(6),
    validation: +(indices(validation, (i) => validation.source[i] === 2).length / validation.length).toFixed(6) },
  distributions: { train: distributions(train), validation: distributions(validation) },
  predictors: predictors(),
  batching: batching(),
}, null, 1));
