// Frozen inputs, rank-32 SiLU query/key probe, and document-balanced union CE.
import { join } from 'node:path';
import { logSumExp, mean, random } from './metrics.mjs';
import { options, sha256 } from './select-cohort.mjs';
import { REGISTRATION, predictionIdentity, validateFeatures, withSlotRule } from './binding.mjs';
export const SEEDS = [20261107, 20261108, 20261109];
export const PROTOCOL = { rank: 32, hidden: 512, learning_rate: 0.001, weight_decay: 0.001, max_epochs: 20, optimizer: 'Adam', batch: 'one document', epoch_selection: 'minimum development document-macro union cross-entropy', seeds: SEEDS };
const sigmoid = x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
function project(input, weights, offset, rank, output) {
  output.fill(0);
  for (let i = 0; i < input.length; i++) {
    const value = input[i], row = offset + i * rank;
    for (let j = 0; j < rank; j++) output[j] += value * weights[row + j];
  }
}
function outer(input, adjoint, gradients, offset, rank) {
  for (let i = 0; i < input.length; i++) {
    const value = input[i], row = offset + i * rank;
    for (let j = 0; j < rank; j++) gradients[row + j] += value * adjoint[j];
  }
}
export class Probe {
  constructor(hidden = 512, rank = 32, seed = SEEDS[0]) {
    this.hidden = hidden; this.rank = rank; this.matrix = hidden * rank;
    this.weights = new Float32Array(4 * this.matrix + rank);
    this.gradients = new Float32Array(this.weights.length);
    this.first = new Float32Array(this.weights.length); this.second = new Float32Array(this.weights.length); this.updates = 0;
    const rng = random(seed), scale = Math.sqrt(6 / (hidden + rank));
    for (let i = 0; i < 4 * this.matrix; i++) this.weights[i] = (rng() * 2 - 1) * scale;
  }
  document(doc, arm, { gradient = false, permute = false } = {}) {
    const rank = this.rank, matrix = this.matrix, scale = 1 / Math.sqrt(rank), weights = this.weights;
    const keys = new Float32Array(doc.starts.length * rank), scratch = new Float32Array(rank);
    for (let t = 0; t < doc.starts.length; t++) project(doc.starts[t], weights, 3 * matrix, rank, keys.subarray(t * rank, (t + 1) * rank));
    const keyGrad = gradient ? new Float32Array(keys.length) : null;
    const outputs = [], z = new Float32Array(rank), u = new Float32Array(rank), du = new Float32Array(rank), dz = new Float32Array(rank);
    for (const anchor of doc.anchors) {
      const subject = arm === 'control' ? doc.control : permute ? anchor.permutedSubject : anchor.s;
      project(anchor.h, weights, 0, rank, z);
      project(anchor.r, weights, matrix, rank, scratch);
      for (let j = 0; j < rank; j++) z[j] += scratch[j] + weights[4 * matrix + j];
      project(subject, weights, 2 * matrix, rank, scratch);
      for (let j = 0; j < rank; j++) { z[j] += scratch[j]; u[j] = z[j] * sigmoid(z[j]); }
      const mentionScores = anchor.candidates.map(candidate => candidate.starts.map(t => {
        let score = anchor.base[t];
        for (let j = 0; j < rank; j++) score += u[j] * keys[t * rank + j] * scale;
        return score;
      }));
      const scores = mentionScores.map(values => logSumExp(values) - Math.log(values.length));
      const positive = anchor.candidates.map(candidate => candidate.positive);
      const all = logSumExp(scores), correct = logSumExp(scores.filter((_, i) => positive[i]));
      outputs.push({ ...predictionIdentity(anchor), permutable: anchor.permutable, scores, positive, union_ce: all - correct });
      if (!gradient) continue;
      du.fill(0);
      for (let entity = 0; entity < scores.length; entity++) {
        const dEntity = (Math.exp(scores[entity] - all) - (positive[entity] ? Math.exp(scores[entity] - correct) : 0)) / doc.anchors.length;
        const normalizer = logSumExp(mentionScores[entity]);
        for (let mention = 0; mention < mentionScores[entity].length; mention++) {
          const t = anchor.candidates[entity].starts[mention], dScore = dEntity * Math.exp(mentionScores[entity][mention] - normalizer) * scale;
          for (let j = 0; j < rank; j++) { du[j] += dScore * keys[t * rank + j]; keyGrad[t * rank + j] += dScore * u[j]; }
        }
      }
      for (let j = 0; j < rank; j++) {
        const sig = sigmoid(z[j]); dz[j] = du[j] * sig * (1 + z[j] * (1 - sig));
        this.gradients[4 * matrix + j] += dz[j];
      }
      outer(anchor.h, dz, this.gradients, 0, rank);
      outer(anchor.r, dz, this.gradients, matrix, rank);
      outer(subject, dz, this.gradients, 2 * matrix, rank);
    }
    if (gradient) for (let t = 0; t < doc.starts.length; t++) outer(doc.starts[t], keyGrad.subarray(t * rank, (t + 1) * rank), this.gradients, 3 * matrix, rank);
    return outputs;
  }
  update(learningRate = 0.001, weightDecay = 0.001) {
    const time = ++this.updates, c1 = 1 - 0.9 ** time, c2 = 1 - 0.999 ** time;
    for (let i = 0; i < this.weights.length; i++) {
      // Classical Adam L2 weight decay, including the bias; not AdamW.
      const gradient = this.gradients[i] + weightDecay * this.weights[i];
      this.first[i] = 0.9 * this.first[i] + 0.1 * gradient;
      this.second[i] = 0.999 * this.second[i] + 0.001 * gradient * gradient;
      this.weights[i] -= learningRate * (this.first[i] / c1) / (Math.sqrt(this.second[i] / c2) + 1e-8);
    }
    this.gradients.fill(0);
  }
}
export function shuffled(length, rng) {
  const order = Array.from({ length }, (_, i) => i);
  for (let i = length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  return order;
}
export function evaluate(probe, documents, arm, permute = false) {
  return documents.map(doc => ({ id: doc.id, textsha: doc.textsha, partition: doc.partition, anchors: probe.document(doc, arm, { permute }) }));
}
export function fit(documents, arm, seed, { hidden = 512, rank = 32, epochs = 20, learningRate = 0.001, weightDecay = 0.001, deadline = Infinity } = {}) {
  const probe = new Probe(hidden, rank, seed), rng = random(seed ^ 0xA51CE);
  const train = documents.filter(doc => doc.partition === 'fit'), dev = documents.filter(doc => doc.partition === 'dev');
  if (!train.length || !dev.length) throw new Error('fitting and development documents are required');
  let best = Infinity, bestEpoch = 0, selected = null;
  const history = [];
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const losses = [];
    for (const index of shuffled(train.length, rng)) {
      if (Date.now() > deadline) throw new Error('CPU resource failure: 120-minute probe cap exceeded; not an evidence-based rejection');
      const output = probe.document(train[index], arm, { gradient: true });
      losses.push(mean(output.map(anchor => anchor.union_ce)));
      probe.update(learningRate, weightDecay);
    }
    const devLoss = mean(evaluate(probe, dev, arm).map(doc => mean(doc.anchors.map(anchor => anchor.union_ce))));
    if (!Number.isFinite(devLoss)) throw new Error('nonfinite development loss');
    history.push({ epoch, fit_union_ce: mean(losses), dev_union_ce: devLoss });
    if (devLoss < best) { best = devLoss; bestEpoch = epoch; selected = probe.weights.slice(); }
  }
  probe.weights.set(selected);
  return { probe, best_epoch: bestEpoch, dev_union_ce: best, history };
}
export async function loadFeatures(directory, cohort, registration = REGISTRATION) {
  const metadataBytes = await Bun.file(join(directory, 'metadata.json')).bytes();
  const metadata = JSON.parse(new TextDecoder().decode(metadataBytes));
  validateFeatures(metadata, cohort, registration);
  const banks = {};
  for (const [name, bank] of Object.entries(metadata.banks)) {
    const bytes = await Bun.file(join(directory, bank.file)).arrayBuffer();
    if (bytes.byteLength !== bank.shape.reduce((a, b) => a * b, 1) * 4 || sha256(new Uint8Array(bytes)) !== bank.sha256) throw new Error(`corrupt feature bank ${name}`);
    banks[name] = new Float32Array(bytes);
    if (banks[name].some(value => !Number.isFinite(value))) throw new Error(`nonfinite feature bank ${name}`);
  }
  const vector = (name, index) => {
    if (!Number.isInteger(index) || index < 0 || index >= metadata.banks[name].shape[0]) throw new Error(`invalid ${name} row ${index}`);
    return banks[name].subarray(index * 512, (index + 1) * 512);
  };
  const documents = metadata.documents.map(doc => {
    const control = new Float32Array(512);
    const spanIndices = [...new Set(doc.mentions.map(mention => mention.span_index))];
    for (const index of spanIndices) {
      const span = vector('spans', index);
      for (let i = 0; i < 512; i++) control[i] += span[i] / spanIndices.length;
    }
    const anchors = doc.anchors.map(anchor => ({ ...anchor, h: vector('slots', anchor.slot_index), r: vector('relations', anchor.relation_index), s: vector('spans', anchor.subject_span_index),
      base: banks.base.subarray(anchor.base_offset, anchor.base_offset + doc.starts.length) }));
    for (const anchor of anchors) {
      if (anchor.base.length !== doc.starts.length || !anchor.candidates.some(c => c.positive) || !anchor.candidates.some(c => !c.positive)) throw new Error('invalid rated anchor');
      for (const candidate of anchor.candidates) if (!candidate.starts.length || new Set(candidate.starts).size !== candidate.starts.length || candidate.starts.some(t => !Number.isInteger(t) || t < 0 || t >= doc.starts.length)) throw new Error('invalid distinct mention starts');
      const alternatives = anchors.filter(other => other.primary && other.relation === anchor.relation && other.subject !== anchor.subject)
        .sort((a, b) => a.subject - b.subject);
      // Deterministic nonidentity permutation of primary subjects in each relation.
      const group = anchors.filter(other => other.primary && other.relation === anchor.relation).sort((a, b) => a.subject - b.subject);
      const index = group.findIndex(other => other.subject === anchor.subject);
      anchor.permutedSubject = alternatives.length ? group[(index + 1) % group.length].s : anchor.s;
      anchor.permutable = anchor.primary && alternatives.length > 0;
    }
    return { ...doc, control, anchors, starts: doc.starts.map(start => vector('starts', start.vector_index)) };
  });
  return { metadata, documents, metadata_sha256: sha256(metadataBytes) };
}
if (import.meta.main) {
  const args = options(Bun.argv.slice(2), ['--features', '--cohort', '--output', '--slot-rule']);
  if (!args.features || !args.cohort || !args.output) throw new Error('usage: fit-probe.mjs --features DIR --cohort cohort.json --output DIR [--slot-rule subject|relation]');
  const started = Date.now(), deadline = started + 120 * 60 * 1000;
  const cohort = await Bun.file(args.cohort).json();
  const { metadata, documents, metadata_sha256 } = await loadFeatures(args.features, cohort, withSlotRule(args['slot-rule'] ?? 'subject'));
  const training = documents.map(doc => ({ ...doc, anchors: doc.anchors.filter(anchor => anchor.primary) })).filter(doc => doc.anchors.length);
  const heldout = documents.filter(doc => doc.partition === 'heldout');
  const runs = [];
  for (const seed of SEEDS) for (const arm of ['subject-aware', 'control']) {
    const result = fit(training, arm, seed, { deadline });
    const name = `${arm}-${seed}`;
    await Bun.write(join(args.output, `${name}.f32`), result.probe.weights);
    runs.push({ seed, arm, best_epoch: result.best_epoch, dev_union_ce: result.dev_union_ce, history: result.history,
      predictions: evaluate(result.probe, heldout, arm), subject_permutation: evaluate(result.probe, heldout, arm, true) });
  }
  await Bun.write(join(args.output, 'predictions.json'), JSON.stringify({ format: 'pair-probe-v1', model_sha256: metadata.model_sha256, cohort_digests: metadata.cohort_digests,
    feature_metadata_sha256: metadata_sha256, protocol: PROTOCOL,
    exclusions: metadata.exclusions, expected_heldout_documents: 128, elapsed_seconds: (Date.now() - started) / 1000, runs }, null, 2) + '\n');
  console.log(join(args.output, 'predictions.json'));
}
