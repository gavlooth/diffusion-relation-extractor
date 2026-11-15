// CPU-only numerical reference. No model, data, accelerator, or filesystem access.
// The joint distribution represents the shared document latent after marginalization.
// All finite noisy states retain every log probability; H is a distinct erasure atom.

export const H = Object.freeze({ kind: 'H' });
export const REQUIRED_CHECKS = Object.freeze([
  'normalCDF', 'schedules', 'softStates', 'moments', 'jointPosterior',
  'reverseBayesIdentity', 'objective', 'properScoring', 'partialObservation',
  'aliasesAndEvents', 'semantics', 'weighting', 'coverage', 'finiteNumbers',
]);
export const CHECK_PLAN = Object.freeze({
  seed: 0x0332026,
  samples: 30000,
  budgets: [12, 10],
  actualMaxSupport: 638,
  supportSizes: [2, 3, 35, 638, 2668, 16000],
  supportEvidence: {
    exactTraceMaximum: 638,
    exactTraceMaximumScope: 'Largest exact support in the captured trace, not a production-wide maximum.',
    endpoint35: '32-byte ASCII example: 33 boundaries plus NONE and inactive. Production alias mapping is not established by this synthetic reference.',
    endpoint2668: 'Source ceiling: 2665 characters plus one boundary and two symbols; not an observed canonical support count.',
    validationSource: '/home/christos/data/dre/relations/prepared/redocred/en/validation.jsonl',
    validationSHA256: '226982f6ee908615c67703727d391fec55248f8093ca87808f1cc97e1980412d',
    validationRows: 497,
    largestCharacterRow: 388,
    largestCharacterRowSHA256: '7a37f8218385d702ad9ca490b39ed28c076ab19d7947c7bfbd7a3a0e67882875',
  },
  simultaneousStandardErrors: 6,
  scheduleResidualTolerance: 2e-8,
  quadratureOrders: [128, 256],
  quadratureConvergenceTolerance: 5e-6,
  float64RoundtripTolerance: 2e-11,
  float32RoundtripTolerance: 2e-5,
  float32NormalizationTolerance: 2e-5,
  reverseBayesLogTolerance: 2e-10,
  requiredChecks: REQUIRED_CHECKS,
  deterministicTolerances: {
    normalCDFRelative: 2e-13,
    binaryIdentifiabilityAbsolute: 2e-12,
    gaussianLikelihoodAbsolute: 2e-14,
    quadratureMassAbsolute: 2e-12,
    algebraAbsolute: 1e-12,
    momentAbsoluteSlack: 1e-12,
    float64NormalizationAbsolute: 2e-11,
  },
  expectedCounts: {
    schedules: 14, scheduleRows: 168, softStates: 280, moments: 78,
    jointDistributions: 4, independentProjections: 2, reverseBayesIdentities: 796,
    objectives: 2, objectiveRows: 22, partialObservations: 2, partialObjectiveRows: 44,
    suppliedDistributions: 2, statisticalComparisons: 560,
  },
  numericalDomain: {
    finiteTimes: 'Every integer j=1,...,K-1 for K in [12,10]. H is an atom, not a Gaussian.',
    supports: 'Exactly 1,2,3,35,638,2668,16000. The exact trace maximum is638; 2668 is a source ceiling and16000 is a stress size.',
    stateFixtures: 'Seeded finite Gaussian draws and 1000*(e_0-1/n); exact supplied and clean log states may contain -Infinity but are not Gaussian inverse inputs.',
    quadrature: 'Normal-weighted tensor quadrature on [-10,10]^2 at orders128 and256; schedule Simpson integration on [-12,12], 64 and128 divisions per unit.',
    float32: 'Round input Y,a,variance; round division a/variance; round each logit product, max subtraction and exp; adjacent-pair tree sum with rounding after every add; rounded log, subtraction, centered-log tree sum, division and inverse product. No fused operations.',
    interpretation: 'Finite fixture domain only; these checks are not a universal floating-point error theorem.',
  },
  fixtures: {
    binaryTuples: [[0, 0], [0, 1], [1, 0], [1, 1]],
    correlationPriors: [[.45, .05, .05, .45], [.05, .45, .45, .05]],
    independentProjection: [.25, .25, .25, .25],
    momentSupports: [1, 2, 3],
    forwardTimes: ['1', 'floor(K/2)', 'K-1'],
    bridgeTriples: [['1', '3', 'K-1'], ['1', '3', 'K'], ['0', '3', 'K']],
    bridgeStateScale: .7,
    adjacentBridge: { t: 'floor(K/2)', s: 't-1', stateScale: -.4 },
    softStressScale: 1000,
    visibility: { K: 10, confidentTime: 5, confidentY: [10, -10], revisedTime: 4, revisedY: [0, 0] },
    likelihood: { K: 12, j: 6, states: [[.3, -.3], [-.2, .2]] },
    bayesPoints: [
      { s: [.2, -.35], t: [-.45, .1] },
      { s: [-1.1, .7], t: [.8, -.9] },
    ],
    objectivePrior: [.35, .15, .1, .4],
    objectiveCleanIndex: 0,
    partialPrior: [.01, .989, .0005, .0005],
    partialEventIndices: [0, 1],
    partialCompletion: [.5, .5],
    properScore: { trueProbability: .6, d: 1 },
    aliases: { rawProbabilities: [.5, .5], canonicalSymbols: ['SPAN', 'SPAN'] },
    matching: { prior: [.1, .3, .4, .2], eventIndices: [1, 2, 3], subsetIndices: [2, 3] },
    semantics: {
      supports: [2, 3, 3, 3, 3],
      tuples: [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [1, 2, 2, 2, 2], [1, 1, 2, 1, 2]],
      prior: [.3, .2, .35, .15],
      supplied: { 0: 1, 1: 1 },
      expectedConditional: [0, 4 / 7, 0, 3 / 7],
    },
    normalCDF: [[0, .5], [1, .8413447460685429], [-1, .15865525393145707], [2, .9772498680518208], [-8, 6.220960574271784e-16]],
    binaryIdentitySignals: [.1, 1, 3, 6],
  },
});

export class SeededRandom {
  constructor(seed) { this.state = seed >>> 0; this.spare = null; this.draws = 0; }
  uniform() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    this.draws++;
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  }
  normal() {
    if (this.spare !== null) { const z = this.spare; this.spare = null; return z; }
    const radius = Math.sqrt(-2 * Math.log(this.uniform()));
    const angle = 2 * Math.PI * this.uniform();
    this.spare = radius * Math.sin(angle);
    return radius * Math.cos(angle);
  }
  categorical(probabilities) {
    let remainder = this.uniform();
    for (let i = 0; i < probabilities.length - 1; i++) {
      remainder -= probabilities[i];
      if (remainder < 0) return i;
    }
    return probabilities.length - 1;
  }
}

const LOG_2PI = Math.log(2 * Math.PI);
const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);
function polynomial(x, coefficients) {
  let y = coefficients[0];
  for (let i = 1; i < coefficients.length; i++) y = y * x + coefficients[i];
  return y;
}
function monicPolynomial(x, coefficients) {
  let y = x + coefficients[0];
  for (let i = 1; i < coefficients.length; i++) y = y * x + coefficients[i];
  return y;
}
const ERF_P = [9.604973739870516, 90.02601972038427, 2232.005345946843, 7003.325141128051, 55592.3013010395];
const ERF_Q = [33.56171416475031, 521.3579497801527, 4594.323829709801, 22629.000061389095, 49267.39426086359];
const ERFC_P = [2.461969814735305e-10, .5641895648310688, 7.463210564422699, 48.63719709856814, 196.5208329560771, 526.4451949954773, 934.5285271719576, 1027.5518868951572, 557.5353353693993];
const ERFC_Q = [13.228195115474499, 86.70721408859897, 354.9377788878199, 975.7085017432055, 1823.9091668790973, 2246.3376081871097, 1656.6630919416135, 557.5353408177277];
const ERFC_R = [.5641895835477551, 1.275366707599781, 5.019050422511805, 6.160210979930536, 7.4097426995044895, 2.9788666537210022];
const ERFC_S = [2.2605286322011726, 9.396035249380015, 12.048953980809666, 17.08144507475659, 9.608968090632859, 3.369076451000815];

// Rational erf/erfc evaluation avoids subtraction in the small normal tail.
export function logNormalCDF(x) {
  if (x === Infinity) return 0;
  if (x === -Infinity) return -Infinity;
  const z = Math.abs(x) / Math.SQRT2;
  let logTail;
  if (z < 1) {
    const erf = z * polynomial(z * z, ERF_P) / monicPolynomial(z * z, ERF_Q);
    logTail = Math.log1p(-erf) - Math.LN2;
  } else {
    const numerator = polynomial(z, z < 8 ? ERFC_P : ERFC_R);
    const denominator = monicPolynomial(z, z < 8 ? ERFC_Q : ERFC_S);
    logTail = -z * z + Math.log(numerator / denominator) - Math.LN2;
  }
  return x <= 0 ? logTail : Math.log1p(-Math.exp(logTail));
}
export const normalCDF = x => Math.exp(logNormalCDF(x));

const simpsonCache = new Map();
function normalSimpsonRule(divisionsPerUnit) {
  if (simpsonCache.has(divisionsPerUnit)) return simpsonCache.get(divisionsPerUnit);
  const count = 24 * divisionsPerUnit;
  const points = new Float64Array(count + 1);
  const weights = new Float64Array(count + 1);
  for (let i = 0; i <= count; i++) {
    const x = -12 + i / divisionsPerUnit;
    points[i] = x;
    weights[i] = (i === 0 || i === count ? 1 : i % 2 ? 4 : 2)
      * INV_SQRT_2PI * Math.exp(-x * x / 2) / (3 * divisionsPerUnit);
  }
  const rule = { points, weights };
  simpsonCache.set(divisionsPerUnit, rule);
  return rule;
}

export function identifiability(n, lambda, divisionsPerUnit = 64) {
  if (!Number.isInteger(n) || n < 1 || lambda < 0) throw new RangeError('Invalid simplex or signal');
  if (n === 1 || lambda === Infinity) return 1;
  if (lambda === 0) return 1 / n;
  const { points, weights } = normalSimpsonRule(divisionsPerUnit);
  let result = 0;
  for (let i = 0; i < points.length; i++) {
    result += weights[i] * Math.exp((n - 1) * logNormalCDF(points[i] + lambda));
  }
  return result;
}

const scheduleCache = new Map();
export function makeSchedule(n, K) {
  if (!Number.isInteger(n) || n < 1 || ![10, 12].includes(K)) throw new RangeError('Expected n >= 1 and K=10 or K=12');
  const key = `${n}:${K}`;
  if (scheduleCache.has(key)) return scheduleCache.get(key);
  const rows = [{ j: 0, kind: 'clean', lambda: null, alphaBar: 1, a: 1, variance: 0, sigma: 0, target: 1 }];
  for (let j = 1; j < K; j++) {
    const target = 1 / n + (1 - 1 / n) * (K - j) / K;
    let lambda = 0;
    if (n > 1) {
      let low = 0, high = 1;
      while (identifiability(n, high) < target) high *= 2;
      for (let iteration = 0; iteration < 48; iteration++) {
        const middle = (low + high) / 2;
        if (identifiability(n, middle) < target) low = middle;
        else high = middle;
      }
      lambda = (low + high) / 2;
    }
    const variance = 1 / (1 + lambda * lambda);
    const alphaBar = 1 - variance;
    rows.push({ j, kind: n === 1 ? 'singleton' : 'gaussian', lambda, alphaBar,
      a: lambda / Math.sqrt(1 + lambda * lambda), variance, sigma: Math.sqrt(variance), target });
  }
  rows.push({ j: K, kind: 'H', lambda: 0, alphaBar: 0, a: 0, variance: null, sigma: null, target: 1 / n });
  const schedule = { n, K, rows };
  scheduleCache.set(key, schedule);
  return schedule;
}

export function cleanVector(n, clean) {
  const vector = new Float64Array(n).fill(-1 / n);
  vector[clean] += 1;
  return vector;
}
export function centeredNormal(n, rng) {
  const vector = new Float64Array(n);
  if (n === 1) return vector;
  let sum = 0;
  for (let i = 0; i < n; i++) { vector[i] = rng.normal(); sum += vector[i]; }
  const mean = sum / n;
  for (let i = 0; i < n; i++) vector[i] -= mean;
  return vector;
}

export function sampleForward(schedule, j, clean, rng, supplied = false) {
  const { n, K, rows } = schedule;
  if (supplied || j === 0) return cleanVector(n, clean);
  if (j === K) return H;
  const y = centeredNormal(n, rng);
  const { a, sigma } = rows[j];
  for (let i = 0; i < n; i++) y[i] = a * ((i === clean ? 1 : 0) - 1 / n) + sigma * y[i];
  return y;
}

export function sampleForwardTransition(schedule, s, t, y, rng) {
  if (!(s >= 0 && s < t && t <= schedule.K)) throw new RangeError('Expected 0 <= s < t <= K');
  if (t === schedule.K) return H;
  if (schedule.n === 1) return new Float64Array(1);
  const r = schedule.rows[t].a / schedule.rows[s].a;
  const noise = centeredNormal(schedule.n, rng);
  const scale = Math.sqrt(1 - r * r);
  for (let i = 0; i < noise.length; i++) noise[i] = r * y[i] + scale * noise[i];
  return noise;
}

export function bridgeParameters(schedule, s, t) {
  if (!(s >= 0 && s < t && t <= schedule.K)) throw new RangeError('Expected 0 <= s < t <= K');
  if (s === 0) return { A: 0, B: 1, V: 0, d: null, kind: 'clean' };
  if (schedule.n === 1) return { A: 0, B: 0, V: 0, d: 0, kind: 'singleton' };
  const from = schedule.rows[s];
  if (t === schedule.K) return { A: 0, B: from.a, V: from.variance, d: from.lambda ** 2, kind: 'H' };
  const to = schedule.rows[t];
  const r = to.a / from.a;
  const oneMinusR2 = 1 - r * r;
  const A = r * from.variance / to.variance;
  const B = from.a * oneMinusR2 / to.variance;
  const V = from.variance * oneMinusR2 / to.variance;
  return { A, B, V, d: B * B / V, kind: 'gaussian' };
}

export function sampleBridge(schedule, s, t, y, clean, rng) {
  if (s === 0) return cleanVector(schedule.n, clean);
  const { A, B, V } = bridgeParameters(schedule, s, t);
  const result = centeredNormal(schedule.n, rng);
  const scale = Math.sqrt(V);
  for (let i = 0; i < result.length; i++) {
    result[i] = (t === schedule.K ? 0 : A * y[i])
      + B * ((i === clean ? 1 : 0) - 1 / schedule.n) + scale * result[i];
  }
  return result;
}

export function logSumExp(values) {
  let maximum = -Infinity;
  for (const value of values) if (value > maximum) maximum = value;
  if (maximum === -Infinity) return maximum;
  let sum = 0;
  for (const value of values) sum += Math.exp(value - maximum);
  return maximum + Math.log(sum);
}

function pairwiseFloat32Sum(values) {
  const work = Float32Array.from(values);
  for (let length = work.length; length > 1; length = Math.ceil(length / 2)) {
    for (let i = 0; i < Math.ceil(length / 2); i++) {
      work[i] = i * 2 + 1 < length ? Math.fround(work[i * 2] + work[i * 2 + 1]) : work[i * 2];
    }
  }
  return work[0];
}
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

export function softState(schedule, j, y, { supplied = null, float32 = false } = {}) {
  const { n, K, rows } = schedule;
  const round = float32 ? Math.fround : value => value;
  if (supplied !== null) {
    return { kind: 'supplied', logZ: Array.from({ length: n }, (_, i) => i === supplied ? 0 : -Infinity), rho: 1 };
  }
  if (j === K) return { kind: 'H', logZ: Array(n).fill(round(-Math.log(n))), rho: 0 };
  if (j === 0) {
    let clean = 0;
    for (let i = 1; i < n; i++) if (y[i] > y[clean]) clean = i;
    return { kind: 'clean', logZ: Array.from({ length: n }, (_, i) => i === clean ? 0 : -Infinity), rho: .9 * sigmoid(4) };
  }
  if (n === 1) return { kind: 'singleton', logZ: [0], rho: (K - j) / K * sigmoid(4) * .9 };
  const coefficient = round(round(rows[j].a) / round(rows[j].variance));
  const logits = Array.from(y, value => round(coefficient * round(value)));
  let maximum = -Infinity;
  for (const value of logits) if (value > maximum) maximum = value;
  let logNormalizer;
  if (float32) {
    const exponentials = logits.map(value => round(Math.exp(round(value - maximum))));
    logNormalizer = round(Math.log(pairwiseFloat32Sum(exponentials)));
  } else {
    let sum = 0;
    for (const value of logits) sum += Math.exp(value - maximum);
    logNormalizer = Math.log(sum);
  }
  const logZ = logits.map(value => round(round(value - maximum) - logNormalizer));
  const maxZ = Math.exp(-logNormalizer);
  return { kind: 'gaussian', logZ, rho: (K - j) / K * sigmoid(8 * (maxZ - .5)) * .9 };
}

export function invertSoftState(schedule, j, state, float32 = false) {
  if (state.kind === 'H' || j === 0 || state.kind === 'supplied') throw new RangeError('Only finite noisy states have this inverse');
  if (schedule.n === 1) return new Float64Array(1);
  const round = float32 ? Math.fround : value => value;
  let sum = 0;
  if (float32) sum = pairwiseFloat32Sum(state.logZ);
  else for (const value of state.logZ) sum += value;
  const mean = round(sum / schedule.n);
  const coefficient = round(round(schedule.rows[j].variance) / round(schedule.rows[j].a));
  return Float64Array.from(state.logZ, value => round(coefficient * round(value - mean)));
}

export function makeJoint(supportSizes, tuples, probabilities) {
  if (tuples.length !== probabilities.length || tuples.length === 0) throw new RangeError('Invalid joint table');
  let sum = 0;
  const keys = new Set();
  for (let i = 0; i < tuples.length; i++) {
    const tuple = tuples[i];
    if (tuple.length !== supportSizes.length || tuple.some((x, f) => !Number.isInteger(x) || x < 0 || x >= supportSizes[f])) throw new RangeError('Illegal clean tuple');
    if (!(probabilities[i] >= 0) || !Number.isFinite(probabilities[i])) throw new RangeError('Invalid probability');
    const key = tuple.join(',');
    if (keys.has(key)) throw new RangeError('Duplicate clean tuple');
    keys.add(key);
    sum += probabilities[i];
  }
  if (Math.abs(sum - 1) > 1e-12) throw new RangeError('Joint probabilities must sum to one');
  return { supportSizes, tuples, probabilities };
}

// Canonicalization sums probability mass before constructing diffusion supports.
// Multiple raw encodings of one value are aliases, not extra latent outcomes.
export function canonicalizeAliases(joint, symbolsByField) {
  const symbols = symbolsByField.map(values => [...new Set(values)]);
  const rawToCanonical = symbolsByField.map((values, f) => values.map(value => symbols[f].indexOf(value)));
  const tuples = [], probabilities = [], indices = new Map();
  for (let i = 0; i < joint.tuples.length; i++) {
    const tuple = joint.tuples[i].map((x, f) => rawToCanonical[f][x]);
    const key = tuple.join(',');
    if (indices.has(key)) probabilities[indices.get(key)] += joint.probabilities[i];
    else {
      indices.set(key, tuples.length);
      tuples.push(tuple);
      probabilities.push(joint.probabilities[i]);
    }
  }
  return { ...makeJoint(symbols.map(values => values.length), tuples, probabilities), symbols };
}

// On a centered simplex, -||y-a mu_x||²/(2 sigma²) differs from
// (a/sigma²)y_x only by a tuple-independent constant. This is the product
// Gaussian likelihood, not a product of independently sampled posterior fields.
export function jointPosterior(joint, schedules, j, states, supplied = {}) {
  const logWeights = joint.tuples.map((tuple, index) => {
    let value = Math.log(joint.probabilities[index]);
    for (let f = 0; f < tuple.length; f++) {
      if (Object.hasOwn(supplied, f)) {
        if (tuple[f] !== supplied[f]) return -Infinity;
      } else if (j !== schedules[f].K && schedules[f].n > 1) {
        const row = schedules[f].rows[j];
        value += row.a / row.variance * states[f][tuple[f]];
      }
    }
    return value;
  });
  const normalizer = logSumExp(logWeights);
  if (!Number.isFinite(normalizer)) throw new RangeError('Supplied event has zero probability');
  return logWeights.map(value => Math.exp(value - normalizer));
}

export function reverseStep(joint, schedules, s, t, states, rng, supplied = {}) {
  const posterior = jointPosterior(joint, schedules, t, states, supplied);
  const cleanIndex = rng.categorical(posterior);
  const clean = joint.tuples[cleanIndex];
  const next = schedules.map((schedule, f) => Object.hasOwn(supplied, f)
    ? states[f] : sampleBridge(schedule, s, t, states[f], clean[f], rng));
  return { states: next, cleanIndex, clean };
}

export function sampleReverseChain(joint, K, rng, supplied = {}, inspect = null) {
  const schedules = joint.supportSizes.map(n => makeSchedule(n, K));
  let states = schedules.map((schedule, f) => Object.hasOwn(supplied, f) ? cleanVector(schedule.n, supplied[f]) : H);
  if (inspect) inspect(K, states, schedules);
  let result;
  for (let t = K; t >= 1; t--) {
    result = reverseStep(joint, schedules, t - 1, t, states, rng, supplied);
    states = result.states;
    if (inspect) inspect(t - 1, states, schedules);
  }
  return result;
}

function normalQuadrature(order) {
  const points = new Float64Array(order), weights = new Float64Array(order);
  // Gauss-Legendre on [-10,10], multiplied by the normal density.
  for (let i = 0; i < Math.ceil(order / 2); i++) {
    let z = Math.cos(Math.PI * (i + .75) / (order + .5));
    let derivative = 0;
    for (let iteration = 0; iteration < 30; iteration++) {
      let previous = 1, current = z;
      for (let k = 2; k <= order; k++) {
        const next = ((2 * k - 1) * z * current - (k - 1) * previous) / k;
        previous = current; current = next;
      }
      derivative = order * (z * current - previous) / (z * z - 1);
      const next = z - current / derivative;
      if (Math.abs(next - z) < 2e-16) { z = next; break; }
      z = next;
    }
    const x = 10 * z;
    const weight = 20 / ((1 - z * z) * derivative * derivative) * INV_SQRT_2PI * Math.exp(-x * x / 2);
    points[i] = -x; points[order - i - 1] = x;
    weights[i] = weight; weights[order - i - 1] = weight;
  }
  return { points, weights };
}
const quadratureCache = new Map();
function getQuadrature(order) {
  if (!quadratureCache.has(order)) quadratureCache.set(order, normalQuadrature(order));
  return quadratureCache.get(order);
}

export function mixtureUpperBound(tuples, probabilities, clean, distances) {
  const logTerms = tuples.map((tuple, i) => {
    let value = Math.log(probabilities[i]);
    for (let f = 0; f < clean.length; f++) if (tuple[f] !== clean[f]) value -= distances[f];
    return value;
  });
  return -logSumExp(logTerms);
}

// Two binary fields have two orthonormal contrast coordinates. Under q_true
// these coordinates are independent standard normals after whitening.
export function binaryJointBridgeKL(joint, cleanIndex, distances, order) {
  if (joint.supportSizes.length !== 2 || joint.supportSizes.some(n => n !== 2)) throw new RangeError('Quadrature fixture requires two binary fields');
  const clean = joint.tuples[cleanIndex];
  const shifts = joint.tuples.map(tuple => tuple.map((x, f) => (x - clean[f]) * Math.sqrt(2 * distances[f])));
  const constants = shifts.map((shift, i) => Math.log(joint.probabilities[i]) - (shift[0] ** 2 + shift[1] ** 2) / 2);
  const { points, weights } = getQuadrature(order);
  let result = 0, mass = 0;
  const terms = new Float64Array(joint.tuples.length);
  for (let i = 0; i < points.length; i++) {
    for (let j = 0; j < points.length; j++) {
      for (let k = 0; k < terms.length; k++) terms[k] = constants[k] + shifts[k][0] * points[i] + shifts[k][1] * points[j];
      const weight = weights[i] * weights[j];
      result -= weight * logSumExp(terms);
      mass += weight;
    }
  }
  return { KL: result, mass };
}

function multinomialCheck(counts, probabilities, label) {
  const N = counts.reduce((a, b) => a + b, 0);
  const standardizedErrors = counts.map((count, i) => {
    const se = Math.sqrt(N * probabilities[i] * (1 - probabilities[i]));
    return se === 0 ? (count === N * probabilities[i] ? 0 : Infinity) : Math.abs(count - N * probabilities[i]) / se;
  });
  const maximumStandardErrors = Math.max(...standardizedErrors);
  return { label, N, counts, expected: probabilities, standardizedErrors, maximumStandardErrors,
    pass: maximumStandardErrors <= CHECK_PLAN.simultaneousStandardErrors };
}
function binomialCheck(successes, N, probability, label) {
  const result = multinomialCheck([successes, N - successes], [probability, 1 - probability], label);
  return { ...result, successes, probability };
}

function gaussianMomentCheck(label, n, draw, mean, variance) {
  const N = CHECK_PLAN.samples;
  const average = new Float64Array(n), M2 = new Float64Array(n * n), delta = new Float64Array(n);
  for (let count = 1; count <= N; count++) {
    const x = draw();
    for (let i = 0; i < n; i++) { delta[i] = x[i] - average[i]; average[i] += delta[i] / count; }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M2[i * n + j] += delta[i] * (x[j] - average[j]);
  }
  const covariance = [], expectedCovariance = [];
  let maximumMeanStandardErrors = 0, maximumCovarianceStandardErrors = 0, pass = true;
  for (let i = 0; i < n; i++) {
    const diagonal = variance * (1 - 1 / n);
    const se = Math.sqrt(diagonal / N);
    const error = Math.abs(average[i] - mean[i]);
    maximumMeanStandardErrors = Math.max(maximumMeanStandardErrors, se ? error / se : 0);
    pass &&= error <= 6 * se + 1e-12;
    covariance[i] = []; expectedCovariance[i] = [];
    for (let j = 0; j < n; j++) {
      const target = variance * ((i === j ? 1 : 0) - 1 / n);
      const observed = M2[i * n + j] / (N - 1);
      const covarianceSE = Math.sqrt((diagonal * diagonal + target * target) / (N - 1));
      const covarianceError = Math.abs(observed - target);
      maximumCovarianceStandardErrors = Math.max(maximumCovarianceStandardErrors, covarianceSE ? covarianceError / covarianceSE : 0);
      pass &&= covarianceError <= 6 * covarianceSE + 1e-12;
      covariance[i][j] = observed; expectedCovariance[i][j] = target;
    }
  }
  return { label, N, n, mean: Array.from(average), expectedMean: Array.from(mean), covariance, expectedCovariance,
    maximumMeanStandardErrors, maximumCovarianceStandardErrors, pass };
}

function scheduleChecks(supportSizes) {
  const records = [];
  for (const K of CHECK_PLAN.budgets) for (const n of [1, ...supportSizes]) {
    const schedule = makeSchedule(n, K);
    const rows = schedule.rows.map(row => {
      const measured = row.j === 0 ? 1 : row.j === K ? 1 / n : identifiability(n, row.lambda, 128);
      const coarse = row.j === 0 ? 1 : row.j === K ? 1 / n : identifiability(n, row.lambda, 64);
      const residual = Math.abs(measured - row.target);
      return { ...row, identifiability: measured, residual, quadratureDifference: Math.abs(measured - coarse),
        pass: residual <= CHECK_PLAN.scheduleResidualTolerance };
    });
    const strictlyDecreasing = n === 1 || rows.slice(1, K).every((row, i) => i === 0 || row.lambda < rows[i].lambda);
    records.push({ n, K, c: 1, dimension: n - 1, rows, strictlyDecreasing,
      pass: strictlyDecreasing && rows.every(row => row.pass) });
  }
  return { records, pass: records.every(record => record.pass) };
}

function normalCDFChecks() {
  const fixtures = CHECK_PLAN.fixtures.normalCDF;
  const records = fixtures.map(([x, expected]) => {
    const observed = normalCDF(x), relativeError = Math.abs(observed - expected) / expected;
    return { x, expected, observed, relativeError, pass: relativeError < 2e-13 };
  });
  const tail = logNormalCDF(-40);
  const binaryIdentity = CHECK_PLAN.fixtures.binaryIdentitySignals.map(lambda => {
    const numerical = identifiability(2, lambda), analytic = normalCDF(lambda / Math.SQRT2);
    return { lambda, numerical, analytic, pass: Math.abs(numerical - analytic) < 2e-12 };
  });
  return { records, tailAtMinus40: tail, binaryIdentity,
    pass: records.every(x => x.pass) && Number.isFinite(tail) && tail < -800 && binaryIdentity.every(x => x.pass) };
}

function momentChecks(rng) {
  const records = [];
  for (const K of CHECK_PLAN.budgets) for (const n of CHECK_PLAN.fixtures.momentSupports) {
    const schedule = makeSchedule(n, K), clean = 0, mu = cleanVector(n, clean);
    for (const j of [1, Math.floor(K / 2), K - 1]) {
      const row = schedule.rows[j], mean = Float64Array.from(mu, value => row.a * value);
      records.push(gaussianMomentCheck(`forward-direct K${K} n${n} j${j}`, n,
        () => sampleForward(schedule, j, clean, rng), mean, n === 1 ? 0 : row.variance));
      records.push(gaussianMomentCheck(`forward-Markov K${K} n${n} j${j}`, n, () => {
        let state = cleanVector(n, clean);
        for (let t = 1; t <= j; t++) state = sampleForwardTransition(schedule, t - 1, t, state, rng);
        return state;
      }, mean, n === 1 ? 0 : row.variance));
    }
    for (const [s, u, t] of [[1, 3, K - 1], [1, 3, K], [0, 3, K]]) {
      const y = t === K ? H : Float64Array.from(mu, value => CHECK_PLAN.fixtures.bridgeStateScale * value);
      const parameters = bridgeParameters(schedule, s, t);
      const mean = Float64Array.from(mu, (value, i) => parameters.B * value + (t === K ? 0 : parameters.A * y[i]));
      for (const composed of [false, true]) {
        records.push(gaussianMomentCheck(`bridge-${composed ? 'composed' : 'skipped'} K${K} n${n} ${t}->${s}`, n, () => {
          if (!composed) return sampleBridge(schedule, s, t, y, clean, rng);
          const middle = sampleBridge(schedule, u, t, y, clean, rng);
          return sampleBridge(schedule, s, u, middle, clean, rng);
        }, mean, parameters.V));
      }
    }
    const t = Math.floor(K / 2), s = t - 1, y = Float64Array.from(mu, value => CHECK_PLAN.fixtures.adjacentBridge.stateScale * value);
    const p = bridgeParameters(schedule, s, t);
    const mean = Float64Array.from(mu, (value, i) => p.B * value + p.A * y[i]);
    records.push(gaussianMomentCheck(`bridge-adjacent K${K} n${n} ${t}->${s}`, n,
      () => sampleBridge(schedule, s, t, y, clean, rng), mean, p.V));
  }
  return { records, pass: records.every(record => record.pass) };
}

function roundtripChecks(supportSizes, rng) {
  const records = [];
  for (const K of CHECK_PLAN.budgets) for (const n of [1, ...supportSizes]) {
    const schedule = makeSchedule(n, K);
    for (let j = 1; j < K; j++) for (const stress of [false, true]) {
      const y = stress ? Float64Array.from(cleanVector(n, 0), value => CHECK_PLAN.fixtures.softStressScale * value) : sampleForward(schedule, j, 0, rng);
      let scale = 1;
      for (const value of y) scale = Math.max(scale, Math.abs(value));
      const record = { K, n, j, stress, pass: true };
      for (const float32 of [false, true]) {
        const state = softState(schedule, j, y, { float32 });
        const recovered = invertSoftState(schedule, j, state, float32);
        let error = 0, mass = 0, exponentUnderflows = 0, minimumLogProbability = Infinity, maximumLogProbability = -Infinity;
        let finite = true;
        for (let i = 0; i < n; i++) {
          error = Math.max(error, Math.abs(y[i] - recovered[i]) / scale);
          mass += Math.exp(state.logZ[i]);
          if ((float32 ? Math.fround(Math.exp(state.logZ[i])) : Math.exp(state.logZ[i])) === 0) exponentUnderflows++;
          minimumLogProbability = Math.min(minimumLogProbability, state.logZ[i]);
          maximumLogProbability = Math.max(maximumLogProbability, state.logZ[i]);
          finite &&= Number.isFinite(state.logZ[i]);
        }
        const normalizationError = Math.abs(mass - 1);
        const tolerance = float32 ? CHECK_PLAN.float32RoundtripTolerance : CHECK_PLAN.float64RoundtripTolerance;
        const pass = finite && error <= tolerance && normalizationError <= (float32 ? CHECK_PLAN.float32NormalizationTolerance : 2e-11)
          && state.logZ.length === n && state.rho >= 0 && state.rho < 1;
        record[float32 ? 'float32' : 'float64'] = { relativeMaximumError: error, normalizationError,
          minimumLogProbability, maximumLogProbability, exponentUnderflows, finite, rho: state.rho, pass };
        record.pass &&= pass;
      }
      records.push(record);
    }
  }
  const fixture = CHECK_PLAN.fixtures.visibility, schedule = makeSchedule(2, fixture.K);
  const confident = softState(schedule, fixture.confidentTime, Float64Array.from(fixture.confidentY));
  const revised = softState(schedule, fixture.revisedTime, Float64Array.from(fixture.revisedY));
  const hidden = softState(schedule, fixture.K, H);
  const visibility = { confident: confident.rho, revised: revised.rho, hidden: hidden.rho,
    pass: revised.rho < confident.rho && hidden.rho === 0 && hidden.logZ.every(value => value === -Math.LN2) };
  return { records, visibility, pass: records.every(record => record.pass) && visibility.pass };
}

const BINARY_TUPLES = CHECK_PLAN.fixtures.binaryTuples;
function jointChecks(rng) {
  const records = [];
  for (const K of CHECK_PLAN.budgets) for (const [index, probabilities] of CHECK_PLAN.fixtures.correlationPriors.entries()) {
    const label = index === 0 ? 'positive-correlation' : 'negative-correlation';
    const joint = makeJoint([2, 2], BINARY_TUPLES, probabilities), counts = [0, 0, 0, 0];
    for (let i = 0; i < CHECK_PLAN.samples; i++) counts[sampleReverseChain(joint, K, rng).cleanIndex]++;
    const multinomial = multinomialCheck(counts, probabilities, `${label} K${K}`);
    const agreement = binomialCheck(counts[0] + counts[3], CHECK_PLAN.samples, probabilities[0] + probabilities[3], 'same-value event');
    records.push({ K, label, multinomial, agreement, pass: multinomial.pass && agreement.pass });
  }
  const negativeRecords = [];
  for (const probabilities of CHECK_PLAN.fixtures.correlationPriors) {
    const counts = [0, 0, 0, 0];
    for (let i = 0; i < CHECK_PLAN.samples; i++) {
      const first = rng.categorical([.5, .5]), second = rng.categorical([.5, .5]);
      counts[2 * first + second]++;
    }
    const independentLaw = multinomialCheck(counts, CHECK_PLAN.fixtures.independentProjection, 'independent terminal-to-clean projection');
    const rejectedJoint = multinomialCheck(counts, probabilities, 'joint target');
    negativeRecords.push({ independentLaw, rejectedJoint, exactTotalVariation: .4,
      pass: independentLaw.pass && !rejectedJoint.pass });
  }
  const joint = makeJoint([2, 2], BINARY_TUPLES, CHECK_PLAN.fixtures.correlationPriors[0]);
  const fixture = CHECK_PLAN.fixtures.likelihood;
  const schedules = [makeSchedule(2, fixture.K), makeSchedule(2, fixture.K)];
  const states = fixture.states.map(values => Float64Array.from(values));
  const posterior = jointPosterior(joint, schedules, fixture.j, states);
  const fullLogs = BINARY_TUPLES.map((tuple, index) => {
    let value = Math.log(joint.probabilities[index]);
    for (let f = 0; f < 2; f++) {
      const row = schedules[f].rows[fixture.j], mu = cleanVector(2, tuple[f]);
      let norm = 0;
      for (let i = 0; i < 2; i++) norm += (states[f][i] - row.a * mu[i]) ** 2;
      value -= norm / (2 * row.variance) + .5 * (LOG_2PI + Math.log(row.variance));
    }
    return value;
  });
  const normalizer = logSumExp(fullLogs);
  const likelihoodError = Math.max(...posterior.map((p, i) => Math.abs(p - Math.exp(fullLogs[i] - normalizer))));
  return { records, negativeIndependentProjection: {
    interpretation: 'Different joint H-to-clean kernel; not a claim that later exact conditional steps cannot repair independent intermediate proposals.',
    records: negativeRecords, pass: negativeRecords.every(record => record.pass),
  }, gaussianLikelihoodError: likelihoodError,
  pass: records.every(record => record.pass) && negativeRecords.every(record => record.pass) && likelihoodError < 2e-14 };
}

function normalLogDensity(value, mean, variance) {
  return -.5 * (LOG_2PI + Math.log(variance) + (value - mean) ** 2 / variance);
}

function reverseBayesIdentityChecks() {
  const records = [];
  for (const K of CHECK_PLAN.budgets) for (const probabilities of CHECK_PLAN.fixtures.correlationPriors) {
    const joint = makeJoint([2, 2], BINARY_TUPLES, probabilities);
    const schedule = makeSchedule(2, K), schedules = [schedule, schedule];
    for (let t = 1; t <= K; t++) for (let s = 0; s < t; s++) {
      for (const point of CHECK_PLAN.fixtures.bayesPoints) {
        const states = t === K ? [H, H] : point.t.map(z => new Float64Array([z / Math.SQRT2, -z / Math.SQRT2]));
        const posterior = jointPosterior(joint, schedules, t, states);
        const marginalTerms = joint.tuples.map((tuple, i) => {
          let value = Math.log(probabilities[i]);
          if (t < K) for (let f = 0; f < 2; f++) {
            const mu = (tuple[f] === 0 ? 1 : -1) / Math.SQRT2;
            value += normalLogDensity(point.t[f], schedule.rows[t].a * mu, schedule.rows[t].variance);
          }
          return value;
        });
        const marginalLogDensity = logSumExp(marginalTerms);
        if (s === 0) {
          for (let cleanIndex = 0; cleanIndex < joint.tuples.length; cleanIndex++) {
            const forwardLogDensity = marginalTerms[cleanIndex];
            const reverseLogDensity = marginalLogDensity + Math.log(posterior[cleanIndex]);
            const logError = Math.abs(forwardLogDensity - reverseLogDensity);
            records.push({ K, probabilities, s, t, point, cleanIndex, forwardLogDensity, reverseLogDensity, logError,
              pass: logError <= CHECK_PLAN.reverseBayesLogTolerance });
          }
          continue;
        }
        // This side uses the independent bivariate Gaussian covariance formula,
        // not the implementation's conditional bridge coefficients.
        const from = schedule.rows[s], to = schedule.rows[t];
        const forwardTerms = joint.tuples.map((tuple, i) => {
          let value = Math.log(probabilities[i]);
          for (let f = 0; f < 2; f++) {
            const mu = (tuple[f] === 0 ? 1 : -1) / Math.SQRT2;
            if (t === K) value += normalLogDensity(point.s[f], from.a * mu, from.variance);
            else {
              const covariance = to.a / from.a * from.variance;
              const determinant = from.variance * to.variance - covariance * covariance;
              const ds = point.s[f] - from.a * mu, dt = point.t[f] - to.a * mu;
              const quadratic = (to.variance * ds * ds - 2 * covariance * ds * dt + from.variance * dt * dt) / determinant;
              value += -LOG_2PI - .5 * Math.log(determinant) - .5 * quadratic;
            }
          }
          return value;
        });
        const bridge = bridgeParameters(schedule, s, t);
        const reverseTerms = joint.tuples.map((tuple, i) => {
          let value = Math.log(posterior[i]);
          for (let f = 0; f < 2; f++) {
            const mu = (tuple[f] === 0 ? 1 : -1) / Math.SQRT2;
            const mean = bridge.B * mu + (t === K ? 0 : bridge.A * point.t[f]);
            value += normalLogDensity(point.s[f], mean, bridge.V);
          }
          return value;
        });
        const forwardLogDensity = logSumExp(forwardTerms);
        const reverseLogDensity = marginalLogDensity + logSumExp(reverseTerms);
        const logError = Math.abs(forwardLogDensity - reverseLogDensity);
        records.push({ K, probabilities, s, t, point, forwardLogDensity, reverseLogDensity, logError,
          pass: logError <= CHECK_PLAN.reverseBayesLogTolerance });
      }
    }
  }
  return { method: 'Pointwise forward joint density equals terminal-state marginal density times the implemented reverse kernel, for every pair 0<=s<t<=K.',
    samplingInterpretation: 'Histogram checks are diagnostics; this deterministic density identity separately checks the exact reverse law.',
    records, maximumLogError: Math.max(...records.map(record => record.logError)),
    pass: records.every(record => record.pass) };
}

function properScoringChecks() {
  const { trueProbability: pi, d } = CHECK_PLAN.fixtures.properScore;
  const c = Math.exp(-d);
  const optimum = Math.max(0, Math.min(1, (pi - (1 - pi) * c) / (1 - c)));
  const expectedCE = p => -pi * Math.log(p) - (1 - pi) * Math.log1p(-p);
  const expectedU = p => -pi * Math.log(p + (1 - p) * c) - (1 - pi) * Math.log(1 - p + p * c);
  const ceAtTruth = expectedCE(pi), ceAtUOptimum = expectedCE(optimum);
  const uAtTruth = expectedU(pi), uAtOptimum = expectedU(optimum);
  return { pi, d, c, analyticUOptimum: optimum, ceAtTruth, ceAtUOptimum, uAtTruth, uAtOptimum,
    trainingObjective: 'Sum of complete clean joint cross-entropies at all K times. For partial observations, add the expected canonical completion log probability.',
    diagnosticOnly: 'U is a tighter analytic upper bound, not a proper posterior score and not the training objective.',
    pass: Math.abs(optimum - pi) > .05 && ceAtTruth < ceAtUOptimum && uAtOptimum < uAtTruth };
}

function objectiveForClean(joint, cleanIndex, K) {
  const schedule = makeSchedule(2, K), clean = joint.tuples[cleanIndex];
  const CE = -Math.log(joint.probabilities[cleanIndex]);
  const rows = [{ j: 1, kind: 'reconstruction', CE, U: CE, KL: null, negativeELBOTerm: CE, trainingLoss: CE,
    CEminusU: 0, UminusKL: null, CEminusKL: null, quadratureDifference: 0, pass: true }];
  let negativeELBO = CE, diagnosticUpper = CE, convergenceSum = 0;
  for (let j = 2; j <= K; j++) {
    const parameters = bridgeParameters(schedule, j - 1, j);
    const distances = [parameters.d, parameters.d];
    const U = mixtureUpperBound(joint.tuples, joint.probabilities, clean, distances);
    const scalarWeight = 2 * normalCDF(Math.sqrt(distances.reduce((sum, d) => sum + d, 0) / 2)) - 1;
    const scalarCEUpper = scalarWeight * CE;
    const coarse = binaryJointBridgeKL(joint, cleanIndex, distances, CHECK_PLAN.quadratureOrders[0]);
    const fine = binaryJointBridgeKL(joint, cleanIndex, distances, CHECK_PLAN.quadratureOrders[1]);
    const difference = Math.abs(fine.KL - coarse.KL);
    const tolerance = CHECK_PLAN.quadratureConvergenceTolerance;
    const pass = difference <= tolerance && Math.abs(fine.mass - 1) < 2e-12 && Math.abs(coarse.mass - 1) < 2e-12
      && fine.KL >= -tolerance && fine.KL <= U + tolerance && U <= CE + 1e-12
      && fine.KL <= scalarCEUpper + tolerance;
    rows.push({ j, kind: j === K ? 'H' : 'gaussian', d: parameters.d, CE, U, KL: fine.KL,
      negativeELBOTerm: fine.KL, trainingLoss: CE,
      CEminusKL: CE - fine.KL, UminusKL: U - fine.KL, CEminusU: CE - U,
      scalarWeight, scalarCEUpper,
      coarseKL: coarse.KL, quadratureDifference: difference, quadratureMass: fine.mass, pass });
    negativeELBO += fine.KL; diagnosticUpper += U; convergenceSum += difference;
  }
  return { K, clean, model: 'The same state-independent joint clean predictor at every step.', rows,
    terminalPriorKL: 0, exactGenerativeNegativeLogProbability: CE, negativeELBO, diagnosticUpper,
    trainingCompleteCESum: K * CE, summedQuadratureDifference: convergenceSum,
    pass: rows.every(row => row.pass) && negativeELBO >= CE - K * CHECK_PLAN.quadratureConvergenceTolerance
      && diagnosticUpper >= negativeELBO - K * CHECK_PLAN.quadratureConvergenceTolerance
      && K * CE >= diagnosticUpper - 1e-12 };
}

function objectiveChecks() {
  const joint = makeJoint([2, 2], BINARY_TUPLES, CHECK_PLAN.fixtures.objectivePrior);
  const records = CHECK_PLAN.budgets.map(K => objectiveForClean(joint, CHECK_PLAN.fixtures.objectiveCleanIndex, K));
  return { quadrature: { orders: CHECK_PLAN.quadratureOrders, interval: [-10, 10],
    method: 'Tensor-product Gauss-Legendre weighted by the standard normal density.',
    uncertainty: 'Reported order difference is a convergence diagnostic, not a rigorous integration interval. Both orders must normalize and agree within the predeclared tolerance.',
    tail: 'Outside [-10,10], normal mass is below 1.6e-23 per coordinate. The log mixture ratio grows at most linearly in the coordinates; all component weights in these fixtures are positive.',
  }, records, pass: records.every(record => record.pass) };
}

function partialObservationChecks() {
  const joint = makeJoint([2, 2], BINARY_TUPLES, CHECK_PLAN.fixtures.partialPrior);
  const eventIndices = CHECK_PLAN.fixtures.partialEventIndices, completion = CHECK_PLAN.fixtures.partialCompletion;
  const eventProbability = eventIndices.reduce((sum, index) => sum + joint.probabilities[index], 0);
  const observedNegativeLogProbability = -Math.log(eventProbability);
  const expectedLogCompletion = completion.reduce((sum, p) => sum + p * Math.log(p), 0);
  const oneStepUpper = eventIndices.reduce((sum, index, i) => sum - completion[i] * Math.log(joint.probabilities[index]), 0) + expectedLogCompletion;
  const records = CHECK_PLAN.budgets.map(K => {
    const complete = eventIndices.map(index => objectiveForClean(joint, index, K));
    const variationalELBO = complete.reduce((sum, record, i) => sum + completion[i] * record.negativeELBO, 0) + expectedLogCompletion;
    const diagnosticVariationalUpper = complete.reduce((sum, record, i) => sum + completion[i] * record.diagnosticUpper, 0) + expectedLogCompletion;
    const trainingCompleteCEBound = complete.reduce((sum, record, i) => sum + completion[i] * record.trainingCompleteCESum, 0) + expectedLogCompletion;
    const naive = complete[0].rows[1];
    const tolerance = K * CHECK_PLAN.quadratureConvergenceTolerance;
    return { K, complete, observedNegativeLogProbability, expectedLogCompletion, variationalELBO,
      diagnosticVariationalUpper, trainingCompleteCEBound,
      naiveObservedEventCE: observedNegativeLogProbability, trueCompleteBridgeKL: naive.KL,
      naiveObservedEventFails: naive.KL > observedNegativeLogProbability + CHECK_PLAN.quadratureConvergenceTolerance,
      pass: complete.every(record => record.pass) && variationalELBO >= observedNegativeLogProbability - tolerance
        && diagnosticVariationalUpper >= variationalELBO - tolerance
        && trainingCompleteCEBound >= diagnosticVariationalUpper - 1e-12
        && naive.KL > observedNegativeLogProbability + CHECK_PLAN.quadratureConvergenceTolerance };
  });
  return { event: 'X[0]=0; X[1] is unobserved, not a negative label.', completion,
    generativeLaw: 'Final reconstruction draws the constant joint predictor, so p_generative(A)=sum_{x in A} p(x) exactly for every K.',
    oneStep: { K: 1, observedNegativeLogProbability, variationalUpper: oneStepUpper,
      pass: oneStepUpper >= observedNegativeLogProbability - 1e-12 },
    records, pass: oneStepUpper >= observedNegativeLogProbability - 1e-12 && records.every(record => record.pass) };
}

function aliasAndEventChecks() {
  const aliasFixture = CHECK_PLAN.fixtures.aliases;
  const raw = makeJoint([2], [[0], [1]], aliasFixture.rawProbabilities);
  const canonical = canonicalizeAliases(raw, [aliasFixture.canonicalSymbols]);
  const canonicalCompletionLogProbability = Math.log(canonical.probabilities[0]);
  const rawCompletionLogProbability = raw.probabilities.reduce((sum, p) => sum + p * Math.log(p), 0);
  const eventNegativeLogProbability = -Math.log(canonical.probabilities[0]);
  const aliases = { rawEncodings: 2, canonicalValues: canonical.supportSizes[0], canonical,
    canonicalCompletionLogProbability, rawCompletionLogProbability, eventNegativeLogProbability,
    incorrectAliasEntropyUpper: eventNegativeLogProbability + rawCompletionLogProbability,
    pass: canonical.supportSizes[0] === 1 && canonical.probabilities[0] === 1
      && canonicalCompletionLogProbability === 0 && Math.abs(rawCompletionLogProbability + Math.LN2) < 1e-14
      && eventNegativeLogProbability + rawCompletionLogProbability < eventNegativeLogProbability };
  const p = CHECK_PLAN.fixtures.partialPrior;
  const entropy = -p.reduce((sum, probability) => sum + probability * Math.log(probability), 0);
  const unconstrained = {
    event: 'A is the entire canonical clean support.', completion: p, eventProbability: 1,
    observedNegativeLogProbability: 0, oneStepVariationalBound: entropy - entropy,
    records: CHECK_PLAN.budgets.map(K => ({ K, trainingCompleteCEBound: (K - 1) * entropy, pass: (K - 1) * entropy >= 0 })),
  };
  unconstrained.pass = unconstrained.oneStepVariationalBound === 0 && unconstrained.records.every(record => record.pass);
  const matching = CHECK_PLAN.fixtures.matching;
  const eventProbability = matching.eventIndices.reduce((sum, i) => sum + matching.prior[i], 0);
  const subsetProbability = matching.subsetIndices.reduce((sum, i) => sum + matching.prior[i], 0);
  const completion = matching.subsetIndices.map(i => matching.prior[i] / subsetProbability);
  const completionCE = -completion.reduce((sum, r, i) => sum + r * Math.log(matching.prior[matching.subsetIndices[i]]), 0);
  const expectedLogCompletion = completion.reduce((sum, r) => sum + r * Math.log(r), 0);
  const fixedMatching = {
    event: 'At least one of two slots is positive.',
    subset: 'A fixed match assigns the positive to slot0; slot1 stays unknown, so both [1,0] and [1,1] remain.',
    eventIndices: matching.eventIndices, subsetIndices: matching.subsetIndices, eventProbability, subsetProbability, completion,
    eventNegativeLogProbability: -Math.log(eventProbability), subsetNegativeLogProbability: -Math.log(subsetProbability),
    oneStepVariationalBound: completionCE + expectedLogCompletion,
    records: CHECK_PLAN.budgets.map(K => ({
      K, trainingCompleteCEBound: K * completionCE + expectedLogCompletion,
      pass: K * completionCE + expectedLogCompletion >= -Math.log(subsetProbability) - 1e-12,
    })),
  };
  fixedMatching.pass = matching.subsetIndices.every(i => matching.eventIndices.includes(i))
    && matching.subsetIndices.includes(3) && subsetProbability < eventProbability
    && fixedMatching.eventNegativeLogProbability <= fixedMatching.subsetNegativeLogProbability
    && Math.abs(fixedMatching.oneStepVariationalBound - fixedMatching.subsetNegativeLogProbability) < 1e-12
    && fixedMatching.records.every(record => record.pass);
  return { aliases, unconstrained, fixedMatching, pass: aliases.pass && unconstrained.pass && fixedMatching.pass };
}

function semanticChecks(rng) {
  // Endpoint symbol 0 is inactive; symbol 1 is positive NONE, not inactive.
  const fixture = CHECK_PLAN.fixtures.semantics;
  const joint = makeJoint(fixture.supports, fixture.tuples, fixture.prior);
  const legal = joint.tuples.every(tuple => tuple[0] === 0 ? tuple.slice(1).every(x => x === 0) : tuple.slice(1).every(x => x !== 0));
  const records = [];
  for (const K of CHECK_PLAN.budgets) {
    const supplied = fixture.supplied, counts = [0, 0, 0, 0];
    let fixed = true, exactVisibility = true;
    for (let i = 0; i < CHECK_PLAN.samples; i++) {
      let originals;
      const result = sampleReverseChain(joint, K, rng, supplied, (j, states, schedules) => {
        if (j === K) originals = [states[0], states[1]];
        for (const f of [0, 1]) {
          fixed &&= states[f] === originals[f];
          const state = softState(schedules[f], j, states[f], { supplied: supplied[f] });
          exactVisibility &&= state.rho === 1 && state.logZ[supplied[f]] === 0
            && state.logZ.every((value, x) => x === supplied[f] || value === -Infinity);
        }
      });
      counts[result.cleanIndex]++;
    }
    const distribution = multinomialCheck(counts, fixture.expectedConditional, `supplied fields K${K}`);
    const schedule = makeSchedule(3, K), before = rng.draws;
    for (let j = 0; j <= K; j++) sampleForward(schedule, j, 1, rng, true);
    const noSuppliedNoise = rng.draws === before;
    const schedules = joint.supportSizes.map(n => makeSchedule(n, K));
    const activeEndpointPosteriors = [1, 2].map(value => jointPosterior(joint, schedules, K, schedules.map(() => H), { 1: value }));
    const activeEndpointExcludesEMPTY = activeEndpointPosteriors.every(p => p[0] === 0);
    let incompatibleSuppliedEventRejected = false;
    try { jointPosterior(joint, schedules, K, schedules.map(() => H), { 0: 0, 1: 1 }); }
    catch (error) { incompatibleSuppliedEventRejected = error instanceof RangeError && error.message === 'Supplied event has zero probability'; }
    records.push({ K, distribution, fixed, exactVisibility, noSuppliedNoise, activeEndpointPosteriors,
      activeEndpointExcludesEMPTY, incompatibleSuppliedEventRejected,
      pass: distribution.pass && fixed && exactVisibility && noSuppliedNoise
        && activeEndpointExcludesEMPTY && incompatibleSuppliedEventRejected });
  }
  const singleton = makeSchedule(1, 12), before = rng.draws;
  const singletonForward = sampleForward(singleton, 4, 0, rng);
  const singletonBridge = sampleBridge(singleton, 2, 4, singletonForward, 0, rng);
  const singletonState = softState(singleton, 2, singletonBridge);
  const singletonPass = singletonForward[0] === 0 && singletonBridge[0] === 0 && singletonState.logZ[0] === 0 && rng.draws === before;
  return { relationSymbols: ['EMPTY', 'RELATION'], endpointSymbols: ['INACTIVE', 'NONE', 'SPAN'],
    legal, emptyProbability: .3, positiveAllNONEProbability: .2,
    positiveNONEIsDistinct: joint.tuples[0][1] !== joint.tuples[1][1], records,
    singleton: { dimension: 0, consumedRandomDraws: rng.draws - before, pass: singletonPass },
    pass: legal && records.every(record => record.pass) && singletonPass };
}

function weightingChecks() {
  const records = CHECK_PLAN.budgets.map(K => {
    const losses = Array.from({ length: K }, (_, j) => .2 + (j + 1) / 7);
    const completionLogProbability = -.7, ownExposure = .4;
    const directSum = losses.reduce((sum, loss) => sum + loss, 0);
    const uniformEstimatorExpectation = losses.reduce((sum, loss) => sum + K * loss / K, 0);
    const branchEstimatorExpectation = losses.reduce((sum, loss) =>
      sum + .5 * 2 * (K * loss + completionLogProbability) / K, 0) + .5 * 2 * ownExposure;
    const expected = directSum + completionLogProbability + ownExposure;
    return { K, directSum, uniformEstimatorExpectation, branchEstimatorExpectation, expected,
      pass: Math.abs(directSum - uniformEstimatorExpectation) < 1e-12
        && Math.abs(branchEstimatorExpectation - expected) < 1e-12 };
  });
  return { interpretation: 'Expectation identities, not a per-sample likelihood upper bound.', records,
    pass: records.every(record => record.pass) };
}

export function runChecks({ actualMaxSupport = CHECK_PLAN.actualMaxSupport } = {}) {
  if (actualMaxSupport !== CHECK_PLAN.actualMaxSupport) throw new RangeError('The registered exact trace maximum is638');
  const supportSizes = [...new Set([...CHECK_PLAN.supportSizes, actualMaxSupport])].sort((a, b) => a - b);
  const rng = new SeededRandom(CHECK_PLAN.seed);
  const results = {
    schema: 'H033-reference-checks-v1', plan: CHECK_PLAN, actualMaxSupport, supportSizes,
    statistics: {
      method: 'Maximum absolute standardized error <= 6 across every reported multinomial cell, binomial event, Gaussian mean and Gaussian covariance.',
      simultaneousInterpretation: 'Conservative normal-approximation union bound: at most 2*m*Phi(-6) for m reported scalar comparisons; not an exact finite-sample confidence guarantee.',
      covarianceSE: 'sqrt((Sigma_ii*Sigma_jj+Sigma_ij^2)/(N-1)); unbiased sample covariance.',
    },
    normalCDF: normalCDFChecks(), schedules: scheduleChecks(supportSizes),
    softStates: roundtripChecks(supportSizes, rng), moments: momentChecks(rng),
    jointPosterior: jointChecks(rng), reverseBayesIdentity: reverseBayesIdentityChecks(),
    objective: objectiveChecks(), properScoring: properScoringChecks(),
    partialObservation: partialObservationChecks(), aliasesAndEvents: aliasAndEventChecks(), semantics: semanticChecks(rng),
    weighting: weightingChecks(),
  };
  const comparisons = results.moments.records.reduce((sum, record) => sum + record.n + record.n ** 2, 0)
    + results.jointPosterior.records.length * 6 + results.jointPosterior.negativeIndependentProjection.records.length * 4
    + results.semantics.records.length * 4;
  results.statistics.scalarComparisons = comparisons;
  results.statistics.normalApproximationUnionBound = 2 * comparisons * normalCDF(-6);
  results.randomUniformDraws = rng.draws;
  results.coverage = {
    expected: CHECK_PLAN.expectedCounts,
    observed: { schedules: results.schedules.records.length, softStates: results.softStates.records.length,
      moments: results.moments.records.length, jointDistributions: results.jointPosterior.records.length,
      independentProjections: results.jointPosterior.negativeIndependentProjection.records.length,
      reverseBayesIdentities: results.reverseBayesIdentity.records.length, objectives: results.objective.records.length,
      partialObservations: results.partialObservation.records.length, suppliedDistributions: results.semantics.records.length,
      scheduleRows: results.schedules.records.reduce((sum, record) => sum + record.rows.length, 0),
      objectiveRows: results.objective.records.reduce((sum, record) => sum + record.rows.length, 0),
      partialObjectiveRows: results.partialObservation.records.reduce((sum, record) => sum + record.complete.reduce((total, clean) => total + clean.rows.length, 0), 0),
      statisticalComparisons: comparisons },
  };
  results.coverage.pass = Object.keys(results.coverage.expected).every(key => results.coverage.expected[key] === results.coverage.observed[key]);
  const nonfinitePaths = [];
  function visitNumbers(value, path) {
    if (typeof value === 'number' && !Number.isFinite(value)) nonfinitePaths.push(path);
    else if (value !== null && typeof value === 'object') for (const [key, child] of Object.entries(value)) visitNumbers(child, `${path}.${key}`);
  }
  visitNumbers(results, 'results');
  results.finiteNumbers = { nonfinitePaths, pass: nonfinitePaths.length === 0 };
  results.pass = REQUIRED_CHECKS.every(key => results[key]?.pass === true);
  return results;
}
