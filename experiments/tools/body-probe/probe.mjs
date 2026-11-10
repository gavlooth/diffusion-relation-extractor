// Frozen-feature relation probe over ordered pairs of gold entities exported by export_entity_features.
import { random } from '../pair-probe/metrics.mjs';
export const SEEDS = [20261107, 20261108, 20261109];
export const PROTOCOL = {
  features: '[s, o, s*o, |s-o|] of entity rows standardized with training-row mean and standard deviation',
  model: 'Linear(4H,256) SiLU Linear(256,labels); no relation when no label probability reaches the threshold',
  loss: 'per-label sigmoid BCE summed over labels, mean over the document\'s training pairs',
  negatives: 'per document and epoch, at most 3x positive pairs sampled from no-relation pairs (training only)',
  optimizer: 'Adam lr 1e-3, L2 weight decay 1e-4 added to gradients (not AdamW), one update per document',
  epochs: 10, seeds: SEEDS,
  selection: '10% of training documents (lowest sha256 of source/language/id) held out; epoch and one global probability threshold maximize held-out micro F1',
  thresholds: 'observed held-out probabilities >= 0.001',
};
export const NO_RELATION = 'NO_RELATION';
export const BUCKETS = ['[0,1)', '[1,100)', '[100,300)', '[300,1000)', '[1000,inf)'];
const LIMITS = [1, 100, 300, 1000];
const THRESHOLD_FLOOR = 1e-3;
const sigmoid = x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
const softplus = x => x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
const sha256 = text => new Bun.CryptoHasher('sha256').update(text).digest('hex');
export const identity = doc => JSON.stringify([doc.source, doc.language, doc.id]);

// Byte gap between two half-open mentions; 0 when they touch or overlap.
export const mentionGap = (a, b) => Math.max(0, Math.max(a.start, b.start) - Math.min(a.end, b.end));
export function closestGap(subject, object) {
  let gap = Infinity;
  for (const a of subject) for (const b of object) gap = Math.min(gap, mentionGap(a, b));
  return gap;
}
export function bucketIndex(gap) {
  const index = LIMITS.findIndex(limit => gap < limit);
  return index < 0 ? LIMITS.length : index;
}

// Standardization statistics over every entity row of the training export.
export function rowStatistics(rows, hidden) {
  const count = rows.length / hidden, mean = new Float64Array(hidden), square = new Float64Array(hidden);
  for (let r = 0; r < count; r++) for (let i = 0; i < hidden; i++) { const v = rows[r * hidden + i]; mean[i] += v; square[i] += v * v; }
  const scale = new Float64Array(hidden);
  for (let i = 0; i < hidden; i++) {
    mean[i] /= count;
    scale[i] = 1 / Math.max(1e-6, Math.sqrt(Math.max(0, square[i] / count - mean[i] * mean[i])));
  }
  return { mean, scale };
}

// Documents with standardized entity vectors and all ordered distinct-entity pairs (entity-features-v1 metadata).
export function prepareDocuments(metadata, rows, { mean, scale }) {
  const hidden = metadata.hidden, standardized = new Float32Array(rows.length);
  for (let r = 0; r < rows.length / hidden; r++) for (let i = 0; i < hidden; i++) standardized[r * hidden + i] = (rows[r * hidden + i] - mean[i]) * scale[i];
  return metadata.documents.map(doc => {
    const position = new Map(doc.entities.map((entity, index) => [entity.id, index]));
    const gold = new Map(), n = doc.entities.length;
    for (const relation of doc.relations) {
      if (relation.label === NO_RELATION || relation.subject === relation.object) continue;
      if (!position.has(relation.subject) || !position.has(relation.object)) throw new Error(`${identity(doc)}: relation names an unexported entity`);
      const key = position.get(relation.subject) * n + position.get(relation.object);
      if (!gold.has(key)) gold.set(key, new Set());
      gold.get(key).add(relation.label);
    }
    const pairs = n * (n - 1), subject = new Uint16Array(pairs), object = new Uint16Array(pairs), bucket = new Uint8Array(pairs), labels = new Array(pairs).fill(null);
    let p = 0;
    for (let s = 0; s < n; s++) for (let o = 0; o < n; o++) {
      if (s === o) continue;
      subject[p] = s; object[p] = o;
      bucket[p] = bucketIndex(closestGap(doc.entities[s].mentions, doc.entities[o].mentions));
      if (gold.has(s * n + o)) labels[p] = [...gold.get(s * n + o)].sort();
      p++;
    }
    return { source: doc.source, language: doc.language, id: doc.id, entities: doc.entities.map(entity => ({ id: entity.id, type: entity.entity_type,
      vector: standardized.subarray(entity.row * hidden, (entity.row + 1) * hidden) })), pairs, subject, object, bucket, labels };
  });
}
export async function loadExport(prefix) {
  const metadata = await Bun.file(`${prefix}.json`).json();
  if (metadata.format !== 'entity-features-v1') throw new Error(`${prefix}.json is not entity-features-v1`);
  const bytes = await Bun.file(`${prefix}.f32`).arrayBuffer();
  if (bytes.byteLength !== metadata.rows * metadata.hidden * 4) throw new Error(`${prefix}.f32 has ${bytes.byteLength} bytes; expected ${metadata.rows}x${metadata.hidden} f32`);
  const view = new DataView(bytes), rows = new Float32Array(metadata.rows * metadata.hidden);
  for (let i = 0; i < rows.length; i++) {
    rows[i] = view.getFloat32(4 * i, true);
    if (!Number.isFinite(rows[i])) throw new Error(`${prefix}.f32 has a nonfinite value at ${i}`);
  }
  return { metadata, rows };
}
export function labelIndex(documents) {
  const labels = [...new Set(documents.flatMap(doc => doc.labels.filter(Boolean).flat()))].sort();
  return new Map(labels.map((label, k) => [label, k]));
}
// Fixed held-out split independent of file order and seed.
export function splitTraining(documents, fraction = 0.1) {
  const ordered = documents.map(doc => ({ doc, key: sha256(identity(doc)) })).sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  const dev = new Set(ordered.slice(0, Math.max(1, Math.round(documents.length * fraction))).map(({ doc }) => doc));
  return { fit: documents.filter(doc => !dev.has(doc)), dev: documents.filter(doc => dev.has(doc)) };
}

// Work is split across worker threads in three phases per chunk of at most CHUNK pairs.
// FORWARD: worker k owns first-layer input rows i, H+i, 2H+i, 3H+i (subject, object, s*o, |s-o| blocks) for i in
// its row range and writes partial pre-activations. HEAD: worker k owns a pair range, sums the partials, runs
// SiLU and the output layer, and (when training) writes dz plus its own partial head and entity gradients, which
// the caller adds up. BACKWARD/UPDATE: worker k accumulates and applies Adam to its own first-layer rows.
// With one thread the caller runs the same phases inline; thread count changes only float summation order.
export const GENERATION = 0, DONE = 1, PHASE = 2, ENTITIES = 3, PAIRS = 4;
export const FORWARD = 1, SCORE = 2, HEAD = 3, BACKWARD = 4, UPDATE = 5, STOP = 6;
const LEARNING_RATE = 0, WEIGHT_DECAY = 1, FIRST_CORRECTION = 2, SECOND_CORRECTION = 3, LOSS_SCALE = 4;
const CHUNK = 512;
const INTEGER_BUFFERS = new Set(['control', 'subject', 'object', 'targetStart', 'targetLabels']);
const DOUBLE_BUFFERS = new Set(['scalars', 'losses']);
export function attachState(buffers, shape) {
  const { hidden: H, width: W, labels: L, threads: K, maxEntities: E } = shape, parameters = 4 * H * W + W + W * L + L, head = W + W * L + L;
  const sizes = { control: 8, scalars: 5, losses: K, weights: parameters, gradients: parameters, first: parameters, second: parameters,
    entities: E * H, subject: CHUNK, object: CHUNK, targetStart: CHUNK + 1, targetLabels: CHUNK * L, partial: K * CHUNK * W,
    probabilities: CHUNK * L, dz: CHUNK * W, headGradients: K * head, entityGradients: K * 2 * E * W, dSubject: E * W, dObject: E * W };
  const state = Object.fromEntries(Object.entries(sizes).map(([name, size]) => {
    const Type = INTEGER_BUFFERS.has(name) ? Int32Array : DOUBLE_BUFFERS.has(name) ? Float64Array : Float32Array;
    return [name, new Type(buffers?.[name] ?? new SharedArrayBuffer(Math.max(1, size) * Type.BYTES_PER_ELEMENT))];
  }));
  return { ...state, shape, head, b1: 4 * H * W };
}
const range = (k, length, K) => [Math.floor(k * length / K), Math.floor((k + 1) * length / K)];
export function runPhase(state, phase, k) {
  const { hidden: H, width: W, labels: L, threads: K, maxEntities: E } = state.shape, n = state.control[ENTITIES], P = state.control[PAIRS];
  const { weights: w, gradients: g, entities: v, subject, object, dz } = state;
  if (phase === FORWARD) {
    const [i0, i1] = range(k, H, K), projected = new Float32Array(2 * n * W), out = state.partial, base = k * CHUNK * W;
    for (let e = 0; e < n; e++) for (let i = i0; i < i1; i++) {
      const x = v[e * H + i], rs = i * W, ro = (H + i) * W, ps = e * W, po = (n + e) * W;
      for (let j = 0; j < W; j++) { projected[ps + j] += x * w[rs + j]; projected[po + j] += x * w[ro + j]; }
    }
    for (let p = 0; p < P; p++) {
      const s = subject[p] * H, o = object[p] * H, row = base + p * W, ps = subject[p] * W, po = (n + object[p]) * W;
      for (let j = 0; j < W; j++) out[row + j] = projected[ps + j] + projected[po + j];
      for (let i = i0; i < i1; i++) {
        const product = v[s + i] * v[o + i], difference = Math.abs(v[s + i] - v[o + i]), rm = (2 * H + i) * W, rd = (3 * H + i) * W;
        for (let j = 0; j < W; j++) out[row + j] += product * w[rm + j] + difference * w[rd + j];
      }
    }
  } else if (phase === SCORE || phase === HEAD) {
    const [p0, p1] = range(k, P, K), training = phase === HEAD, b1 = state.b1, w2 = b1 + W, b2 = w2 + W * L, scale = state.scalars[LOSS_SCALE];
    const z = new Float32Array(W), h = new Float32Array(W), logits = new Float32Array(L), dLogits = new Float32Array(L);
    const hg = k * state.head, eg = k * 2 * E * W, headGradients = state.headGradients, entityGradients = state.entityGradients;
    if (training) { headGradients.fill(0, hg, hg + state.head); entityGradients.fill(0, eg, eg + 2 * E * W); state.losses[k] = 0; }
    for (let p = p0; p < p1; p++) {
      for (let j = 0; j < W; j++) { let sum = w[b1 + j]; for (let t = 0; t < K; t++) sum += state.partial[(t * CHUNK + p) * W + j]; z[j] = sum; }
      for (let c = 0; c < L; c++) logits[c] = w[b2 + c];
      for (let j = 0; j < W; j++) {
        const value = z[j] * sigmoid(z[j]), row = w2 + j * L; h[j] = value;
        for (let c = 0; c < L; c++) logits[c] += value * w[row + c];
      }
      if (!training) { for (let c = 0; c < L; c++) state.probabilities[p * L + c] = sigmoid(logits[c]); continue; }
      let loss = 0;
      for (let c = 0; c < L; c++) { loss += softplus(logits[c]); dLogits[c] = sigmoid(logits[c]) * scale; }
      for (let t = state.targetStart[p]; t < state.targetStart[p + 1]; t++) { const c = state.targetLabels[t]; loss -= logits[c]; dLogits[c] -= scale; }
      state.losses[k] += loss * scale;
      for (let c = 0; c < L; c++) headGradients[hg + W + W * L + c] += dLogits[c];
      const es = eg + subject[p] * W, eo = eg + (E + object[p]) * W;
      for (let j = 0; j < W; j++) {
        const row = w2 + j * L, gradientRow = hg + W + j * L; let dh = 0;
        for (let c = 0; c < L; c++) { headGradients[gradientRow + c] += h[j] * dLogits[c]; dh += w[row + c] * dLogits[c]; }
        const sig = sigmoid(z[j]), d = dh * sig * (1 + z[j] * (1 - sig));
        dz[p * W + j] = d; headGradients[hg + j] += d; entityGradients[es + j] += d; entityGradients[eo + j] += d;
      }
    }
  } else if (phase === BACKWARD) {
    const [i0, i1] = range(k, H, K), { dSubject, dObject } = state;
    for (let i = i0; i < i1; i++) {
      const rs = i * W, ro = (H + i) * W, rm = (2 * H + i) * W, rd = (3 * H + i) * W;
      for (let e = 0; e < n; e++) {
        const x = v[e * H + i], de = e * W;
        for (let j = 0; j < W; j++) { g[rs + j] += x * dSubject[de + j]; g[ro + j] += x * dObject[de + j]; }
      }
      for (let p = 0; p < P; p++) {
        const s = subject[p] * H + i, o = object[p] * H + i, product = v[s] * v[o], difference = Math.abs(v[s] - v[o]), dp = p * W;
        for (let j = 0; j < W; j++) { const d = dz[dp + j]; g[rm + j] += product * d; g[rd + j] += difference * d; }
      }
    }
  } else if (phase === UPDATE) {
    const [i0, i1] = range(k, H, K), [t0, t1] = range(k, state.head, K);
    for (let block = 0; block < 4; block++) adam(state, (block * H + i0) * W, (block * H + i1) * W);
    adam(state, state.b1 + t0, state.b1 + t1);
  }
}
// Classical Adam with L2 weight decay added to the gradient (as in pair-probe); clears the gradient.
function adam(state, start, end) {
  const { weights, gradients, first, second, scalars } = state;
  const learningRate = scalars[LEARNING_RATE], weightDecay = scalars[WEIGHT_DECAY], c1 = scalars[FIRST_CORRECTION], c2 = scalars[SECOND_CORRECTION];
  for (let i = start; i < end; i++) {
    const gradient = gradients[i] + weightDecay * weights[i];
    first[i] = 0.9 * first[i] + 0.1 * gradient;
    second[i] = 0.999 * second[i] + 0.001 * gradient * gradient;
    weights[i] -= learningRate * (first[i] / c1) / (Math.sqrt(second[i] / c2) + 1e-8);
    gradients[i] = 0;
  }
}

export class PairProbe {
  constructor(hidden, labels, seed, { width = 256, threads = 1, maxEntities }) {
    this.hidden = hidden; this.labels = labels; this.width = width; this.threads = threads; this.maxEntities = maxEntities;
    this.state = attachState(null, { hidden, width, labels, threads, maxEntities });
    this.b1 = this.state.b1; this.w2 = this.b1 + width; this.b2 = this.w2 + width * labels;
    this.weights = this.state.weights; this.gradients = this.state.gradients; this.updates = 0;
    const rng = random(seed), first = Math.sqrt(6 / (4 * hidden + width)), second = Math.sqrt(6 / (width + labels));
    for (let i = 0; i < this.b1; i++) this.weights[i] = (rng() * 2 - 1) * first;
    for (let i = this.w2; i < this.b2; i++) this.weights[i] = (rng() * 2 - 1) * second;
    const buffers = Object.fromEntries(Object.entries(this.state).filter(([, array]) => ArrayBuffer.isView(array)).map(([name, array]) => [name, array.buffer]));
    this.workers = threads > 1 ? Array.from({ length: threads }, (_, worker) => {
      const thread = new Worker(new URL('./row-worker.mjs', import.meta.url).href);
      thread.postMessage({ buffers, shape: this.state.shape, worker });
      return thread;
    }) : [];
  }
  close() {
    if (!this.workers.length) return;
    const control = this.state.control;
    control[PHASE] = STOP; Atomics.add(control, GENERATION, 1); Atomics.notify(control, GENERATION);
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
  }
  dispatch(phase) {
    if (!this.workers.length) return runPhase(this.state, phase, 0);
    const control = this.state.control;
    Atomics.store(control, DONE, 0); control[PHASE] = phase;
    Atomics.add(control, GENERATION, 1); Atomics.notify(control, GENERATION);
    for (let done; (done = Atomics.load(control, DONE)) < this.threads;) Atomics.wait(control, DONE, done);
  }
  setLabelRates(rates) { for (let k = 0; k < this.labels; k++) { const r = Math.min(1 - 1e-6, Math.max(1e-6, rates[k])); this.weights[this.b2 + k] = Math.log(r / (1 - r)); } }
  loadEntities(doc) {
    const n = doc.entities.length, H = this.hidden;
    if (n > this.maxEntities) throw new Error(`document has ${n} entities; probe holds at most ${this.maxEntities}`);
    doc.entities.forEach((entity, e) => this.state.entities.set(entity.vector, e * H));
    this.state.control[ENTITIES] = n;
  }
  loadPairs(doc, pairs) {
    pairs.forEach((p, index) => { this.state.subject[index] = doc.subject[p]; this.state.object[index] = doc.object[p]; });
    this.state.control[PAIRS] = pairs.length;
  }
  // Mean over `pairs` of summed per-label BCE; accumulates gradients. `targets[i]` lists label indices of pairs[i].
  train(doc, pairs, targets) {
    const { width: W, threads: K, maxEntities: E, gradients, state } = this, n = doc.entities.length;
    this.loadEntities(doc);
    state.scalars[LOSS_SCALE] = 1 / pairs.length;
    let loss = 0;
    for (let start = 0; start < pairs.length; start += CHUNK) {
      const chunk = pairs.slice(start, start + CHUNK);
      this.loadPairs(doc, chunk);
      let cursor = 0;
      chunk.forEach((_, index) => {
        state.targetStart[index] = cursor;
        for (const label of targets[start + index]) state.targetLabels[cursor++] = label;
      });
      state.targetStart[chunk.length] = cursor;
      this.dispatch(FORWARD);
      this.dispatch(HEAD);
      for (let k = 0; k < K; k++) {
        loss += state.losses[k];
        const hg = k * state.head, eg = k * 2 * E * W;
        for (let t = 0; t < state.head; t++) gradients[this.b1 + t] += state.headGradients[hg + t];
        for (let t = 0; t < n * W; t++) {
          if (k === 0) { state.dSubject[t] = 0; state.dObject[t] = 0; }
          state.dSubject[t] += state.entityGradients[eg + t]; state.dObject[t] += state.entityGradients[eg + E * W + t];
        }
      }
      this.dispatch(BACKWARD);
    }
    return loss;
  }
  update(learningRate = 1e-3, weightDecay = 1e-4) {
    const time = ++this.updates;
    this.state.scalars.set([learningRate, weightDecay, 1 - 0.9 ** time, 1 - 0.999 ** time], LEARNING_RATE);
    this.dispatch(UPDATE);
  }
  // Probabilities `[pairs, labels]` for every ordered pair of the document.
  probabilities(doc) {
    const L = this.labels, output = new Float32Array(doc.pairs * L), all = Array.from({ length: doc.pairs }, (_, p) => p);
    this.loadEntities(doc);
    for (let start = 0; start < doc.pairs; start += CHUNK) {
      const chunk = all.slice(start, start + CHUNK);
      this.loadPairs(doc, chunk);
      this.dispatch(FORWARD);
      this.dispatch(SCORE);
      output.set(this.state.probabilities.subarray(0, chunk.length * L), start * L);
    }
    return output;
  }
}

const positivePairs = doc => { const result = []; for (let p = 0; p < doc.pairs; p++) if (doc.labels[p]) result.push(p); return result; };
export function sampleTrainingPairs(doc, index, rng) {
  const positives = positivePairs(doc), negatives = [];
  for (let p = 0; p < doc.pairs; p++) if (!doc.labels[p]) negatives.push(p);
  const keep = Math.min(negatives.length, 3 * positives.length);
  for (let i = 0; i < keep; i++) { const j = i + Math.floor(rng() * (negatives.length - i)); [negatives[i], negatives[j]] = [negatives[j], negatives[i]]; }
  const pairs = [...positives, ...negatives.slice(0, keep)];
  return { pairs, targets: pairs.map(p => (doc.labels[p] ?? []).map(label => index.get(label))) };
}
// Expected label frequency among sampled training pairs; initializes output biases.
export function trainingLabelRates(documents, index) {
  const counts = new Float64Array(index.size); let pairs = 0;
  for (const doc of documents) {
    const positives = positivePairs(doc);
    pairs += positives.length + Math.min(doc.pairs - positives.length, 3 * positives.length);
    for (const p of positives) for (const label of doc.labels[p]) counts[index.get(label)]++;
  }
  return Array.from(counts, count => pairs ? count / pairs : 0);
}
function shuffled(length, rng) {
  const order = Array.from({ length }, (_, i) => i);
  for (let i = length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  return order;
}

// Gold labels outside the label index cannot be predicted and count only as false negatives.
function forEachScore(scorer, documents, index, visit) {
  const labels = [...index.keys()], L = labels.length;
  for (const doc of documents) {
    const probabilities = scorer(doc);
    for (let p = 0; p < doc.pairs; p++) {
      const gold = doc.labels[p] ? new Set(doc.labels[p]) : null;
      for (let k = 0; k < L; k++) visit(probabilities[p * L + k], gold?.has(labels[k]) ?? false, doc.bucket[p]);
      if (gold) for (const label of gold) if (!index.has(label)) visit(-Infinity, true, doc.bucket[p]);
    }
  }
}
// Highest-F1 threshold among observed probabilities >= THRESHOLD_FLOOR; ties keep the higher threshold.
export function bestThreshold(scorer, documents, index) {
  const kept = [new Float32Array(1024), new Float32Array(1024)], count = [0, 0]; let gold = 0;
  forEachScore(scorer, documents, index, (probability, positive) => {
    if (positive) gold++;
    if (probability < THRESHOLD_FLOOR) return;
    const side = positive ? 1 : 0;
    if (count[side] === kept[side].length) { const grown = new Float32Array(2 * kept[side].length); grown.set(kept[side]); kept[side] = grown; }
    kept[side][count[side]++] = probability;
  });
  const [negative, positive] = kept.map((values, side) => values.subarray(0, count[side]).sort().reverse());
  let best = { threshold: 1, f1: 0 }, tp = 0, fp = 0;
  while (tp < positive.length || fp < negative.length) {
    const threshold = Math.max(tp < positive.length ? positive[tp] : -Infinity, fp < negative.length ? negative[fp] : -Infinity);
    while (tp < positive.length && positive[tp] === threshold) tp++;
    while (fp < negative.length && negative[fp] === threshold) fp++;
    const f1 = 2 * tp / (2 * tp + fp + (gold - tp));
    if (f1 > best.f1) best = { threshold, f1 };
  }
  return best;
}
const summary = ({ tp, fp, fn }) => ({ tp, fp, fn, precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + fn ? tp / (tp + fn) : 0, f1: tp ? 2 * tp / (2 * tp + fp + fn) : 0 });
// Micro scores over (subject, object, label) triples among gold entities, overall and per closest-mention gap bucket.
export function scoreTriples(scorer, documents, index, threshold) {
  const total = { tp: 0, fp: 0, fn: 0 }, buckets = BUCKETS.map(() => ({ tp: 0, fp: 0, fn: 0 }));
  forEachScore(scorer, documents, index, (probability, positive, bucket) => {
    const key = probability >= threshold ? (positive ? 'tp' : 'fp') : positive ? 'fn' : null;
    if (key) { total[key]++; buckets[bucket][key]++; }
  });
  return { overall: summary(total), buckets: Object.fromEntries(BUCKETS.map((name, b) => [name, summary(buckets[b])])) };
}

export function fit(fitDocuments, devDocuments, index, seed, { hidden, maxEntities, width = 256, threads = 1, epochs = 10, learningRate = 1e-3, weightDecay = 1e-4, log = () => {} }) {
  const probe = new PairProbe(hidden, index.size, seed, { width, threads, maxEntities }), rng = random(seed ^ 0xB0D1);
  probe.setLabelRates(trainingLabelRates(fitDocuments, index));
  const scorer = doc => probe.probabilities(doc);
  let best = null; const history = [];
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const started = Date.now(); let loss = 0, updates = 0;
    for (const position of shuffled(fitDocuments.length, rng)) {
      const doc = fitDocuments[position], { pairs, targets } = sampleTrainingPairs(doc, index, rng);
      if (!pairs.length) continue;
      loss += probe.train(doc, pairs, targets); updates++;
      probe.update(learningRate, weightDecay);
    }
    if (!Number.isFinite(loss)) throw new Error(`nonfinite training loss at epoch ${epoch}`);
    const dev = bestThreshold(scorer, devDocuments, index);
    history.push({ epoch, fit_loss: updates ? loss / updates : null, dev_f1: dev.f1, dev_threshold: dev.threshold, seconds: (Date.now() - started) / 1000 });
    log(`seed ${seed} epoch ${epoch}: loss ${(loss / Math.max(1, updates)).toFixed(4)} held-out F1 ${dev.f1.toFixed(4)} at ${dev.threshold.toFixed(4)} (${history.at(-1).seconds}s)`);
    if (!best || dev.f1 > best.dev_f1) best = { epoch, dev_f1: dev.f1, threshold: dev.threshold, weights: probe.weights.slice() };
  }
  probe.weights.set(best.weights);
  return { probe, scorer, best_epoch: best.epoch, dev_f1: best.dev_f1, threshold: best.threshold, history };
}

// Label priors per (subject type, object type) over all training pairs; one global key when types carry no information.
export function typePriorScorer(documents, index) {
  const types = new Set(documents.flatMap(doc => doc.entities.map(entity => entity.type)).filter(type => type && type !== 'unknown'));
  const typed = types.size > 1, key = (doc, p) => typed ? `${doc.entities[doc.subject[p]].type}\t${doc.entities[doc.object[p]].type}` : '*';
  const L = index.size, table = new Map(), global = { pairs: 0, counts: new Float64Array(L) };
  for (const doc of documents) for (let p = 0; p < doc.pairs; p++) {
    const k = key(doc, p);
    if (!table.has(k)) table.set(k, { pairs: 0, counts: new Float64Array(L) });
    for (const row of [table.get(k), global]) {
      row.pairs++;
      for (const label of doc.labels[p] ?? []) row.counts[index.get(label)]++;
    }
  }
  const scorer = doc => {
    const output = new Float32Array(doc.pairs * L);
    for (let p = 0; p < doc.pairs; p++) {
      const row = table.get(key(doc, p)) ?? global;
      for (let k = 0; k < L; k++) output[p * L + k] = row.counts[k] / row.pairs;
    }
    return output;
  };
  return { scorer, keyed_by: typed ? 'entity_type pair (unseen pairs use global label frequency)' : 'global label frequency (no informative entity_type)', keys: table.size };
}
export function seedSummary(results) {
  const stat = values => ({ mean: values.reduce((a, b) => a + b, 0) / values.length, min: Math.min(...values), max: Math.max(...values) });
  const fields = ['precision', 'recall', 'f1', 'tp', 'fp', 'fn'];
  const block = pick => Object.fromEntries(fields.map(field => [field, stat(results.map(result => pick(result)[field]))]));
  return { overall: block(result => result.overall), buckets: Object.fromEntries(BUCKETS.map(name => [name, block(result => result.buckets[name])])) };
}
