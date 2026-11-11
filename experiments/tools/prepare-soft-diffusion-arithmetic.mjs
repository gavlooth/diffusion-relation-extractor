#!/usr/bin/env bun
// Disposable FP64 arithmetic admission; never loads a model or touches a GPU.
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { validateEntryFile } from './validate-entry.mjs';

const POLICY = 'H014-arithmetic-v1';
const PAIRS = [[0, 0], [0, 1], [1, 0], [2, 0]]; // token2 is positive NONE, not inactive.
const EPS = 1e-10, GRAD_EPS = 1e-6, DIFFERENCE_STEP = 1e-5;
const sha = value => createHash('sha256').update(value).digest('hex');
const canonical = value => Array.isArray(value) ? `[${value.map(canonical).join(',')}]`
  : value && typeof value === 'object' ? `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}` : JSON.stringify(value);
const sum = values => values.reduce((a, b) => a + b, 0);
const sigmoid = x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
const softmax = values => { const top = Math.max(...values), weights = values.map(x => Math.exp(x - top)); return weights.map(x => x / sum(weights)); };
const unit = (index, purpose) => parseInt(sha(`${POLICY}\0${index}\0${purpose}`).slice(0, 13), 16) / 2 ** 52;
const uniform = n => { if (!Number.isSafeInteger(n) || n < 1) throw Error('empty legal support'); return Array(n).fill(1 / n); };
const blend = (a, b, eta) => a.map((x, i) => (1 - eta) * x + eta * b[i]);
const sharp = (n, value, a) => { if (value < 0 || value >= n) throw Error('illegal selected value'); return uniform(n).map((x, i) => (1 - a) * x + (i === value ? a : 0)); };
const confidence = (mass, e = null) => Math.max(...mass, ...(e === null ? [] : [e]));
const rho = (c, p, absent = false, supplied = false) => supplied ? 1 : absent ? 0 : sigmoid(p.scale) * sigmoid(p.slope * (c - p.threshold));
const parameters = () => ({ strength: Math.log(0.5), scale: Math.log(9), slope: 8, threshold: 0.5, base: 0 });
const marginal = (joint, axis, size) => { const values = Array(size).fill(0); joint.forEach((mass, i) => { values[PAIRS[i][axis]] += mass; }); return values; };
function fixture(index) {
  const e = 0.15 + 0.1 * unit(index, 'empty'), a = 0.8 + 0.1 * unit(index, 'relation');
  const root = 0.35 + 0.3 * unit(index, 'root');
  return { index, root: [root, 1 - root], relation: [[e, (1 - e) * a, (1 - e) * (1 - a)], [e, (1 - e) * (1 - a), (1 - e) * a]],
    endpoints: [[[0.7, 0.1, 0.1, 0.1], ...Array.from({ length: 3 }, () => uniform(4))],
      [[0.1, 0.1, 0.7, 0.1], ...Array.from({ length: 3 }, () => uniform(4))]], target: index % 2 ? 2 : 1, shown: index % 2 ? 2 : 0, pairs: PAIRS };
}
function state(relation, joints, absent = Array(5).fill(false)) {
  const positive = 1 - relation[0];
  return { relation, joints: joints.map(q => q.map(x => x * positive)), absent };
}
function hidden() { return state(uniform(3), Array.from({ length: 4 }, () => uniform(4)), Array(5).fill(true)); }
function shown(f) {
  const s = hidden();
  s.joints[0] = sharp(4, f.shown, 0.75).map(x => x * (1 - s.relation[0])); s.absent[1] = false;
  return s;
}
function advance(previous, prediction, eta, fixed = Array(5).fill(false)) {
  const relation = fixed[0] ? [...previous.relation] : blend(previous.relation, prediction.relation, eta);
  const positive = 1 - relation[0];
  const joints = previous.joints.map((q, field) => {
    const candidate = fixed[field + 1] ? [...q] : blend(q, prediction.joints[field], eta);
    const total = sum(candidate);
    return total === 0 ? uniform(4).map(x => x * positive) : candidate.map(x => x / total * positive);
  });
  return { relation, joints, absent: Array(5).fill(false) };
}
function wrongAlternative(probabilities, gold) {
  let value = gold, best = -Infinity;
  probabilities.forEach((p, i) => { if (i !== gold && p > best) { value = i; best = p; } });
  return { value, unavailable: best === -Infinity };
}
// Derivative of each log likelihood, not of a previous posterior. All calls use fresh base potentials.
function weights(s, p, derivative = null) {
  const k = 9 * sigmoid(p.strength), scale = sigmoid(p.scale), e = s.relation[0];
  function component(mass, inactive, absent, reference = null) {
    const c = confidence(mass, inactive), v = rho(c, p, absent);
    const logistic = sigmoid(p.slope * (c - p.threshold));
    const dv = absent ? 0 : derivative === 'scale' ? scale * (1 - scale) * logistic
      : derivative === 'slope' ? scale * logistic * (1 - logistic) * (c - p.threshold)
      : derivative === 'threshold' ? -scale * logistic * (1 - logistic) * p.slope : 0;
    const dk = derivative === 'strength' ? 9 * sigmoid(p.strength) * (1 - sigmoid(p.strength)) : 0;
    return mass.map((z, i) => {
      const offset = inactive === null ? 1 : (1 - inactive) * reference[i];
      return derivative ? (dk * v + k * dv) * (z - offset) : k * v * (z - offset);
    });
  }
  return { relation: component(s.relation, null, s.absent[0]), endpoints: s.joints.map((q, field) => {
    const token = component(marginal(q, 0, 3), e, s.absent[field + 1], marginal(uniform(4), 0, 3));
    const byte = component(marginal(q, 1, 2), e, s.absent[field + 1], marginal(uniform(4), 1, 2));
    return PAIRS.map(([t, b]) => token[t] + byte[b]);
  }) };
}
function relations(f, p) { return f.relation.map(row => softmax(row.map((x, r) => Math.log(x) + (r === 1 ? p.base : 0)))); }
// Source semantics: relation weights apply in both branches; endpoint/byte weights only in positive branch.
// This implementation contracts each endpoint before mixing document roots.
function sumProduct(f, w, p) {
  const rel = relations(f, p), endpoint = f.endpoints.map((fields, z) => fields.map((q, field) => sum(q.map((x, v) => x * Math.exp(w.endpoints[field][v])))));
  const relation = Array(3).fill(0), joint = Array.from({ length: 4 }, () => Array(4).fill(0));
  for (let z = 0; z < 2; z++) {
    relation[0] += f.root[z] * rel[z][0] * Math.exp(w.relation[0]);
    for (let r = 1; r < 3; r++) {
      const base = f.root[z] * rel[z][r] * Math.exp(w.relation[r]);
      relation[r] += base * endpoint[z].reduce((a, b) => a * b, 1);
      for (let field = 0; field < 4; field++) for (let v = 0; v < 4; v++) {
        const other = endpoint[z].reduce((a, b, i) => i === field ? a : a * b, 1);
        joint[field][v] += base * other * f.endpoints[z][field][v] * Math.exp(w.endpoints[field][v]);
      }
    }
  }
  const partition = sum(relation);
  return { partition, relation: relation.map(x => x / partition), joint: joint.map(q => q.map(x => x / partition)) };
}
// Independent oracle explicitly enumerates every root/tuple (including positive NONE).
function enumerate(f, w, p, dw = null, baseDerivative = false) {
  const rel = relations(f, p), rows = [];
  for (let z = 0; z < 2; z++) for (let r = 0; r < 3; r++) {
    const base = f.root[z] * rel[z][r] * Math.exp(w.relation[r]);
    const baseD = baseDerivative ? (r === 1 ? 1 : 0) - rel[z][1] : 0;
    if (r === 0) { rows.push({ r, v: null, mass: base, derivative: baseD + (dw?.relation[r] ?? 0) }); continue; }
    for (let packed = 0; packed < 256; packed++) {
      const v = [packed % 4, Math.floor(packed / 4) % 4, Math.floor(packed / 16) % 4, Math.floor(packed / 64)];
      let mass = base, derivative = baseD + (dw?.relation[r] ?? 0);
      for (let field = 0; field < 4; field++) { mass *= f.endpoints[z][field][v[field]] * Math.exp(w.endpoints[field][v[field]]); derivative += dw?.endpoints[field][v[field]] ?? 0; }
      rows.push({ r, v, mass, derivative });
    }
  }
  const partition = sum(rows.map(row => row.mass)), relation = Array(3).fill(0), joint = Array.from({ length: 4 }, () => Array(4).fill(0));
  for (const row of rows) { relation[row.r] += row.mass / partition; if (row.v) row.v.forEach((v, field) => { joint[field][v] += row.mass / partition; }); }
  const targetMass = sum(rows.filter(row => row.r === f.target).map(row => row.mass));
  const dlogZ = sum(rows.map(row => row.mass * row.derivative)) / partition;
  const dnll = dlogZ - sum(rows.filter(row => row.r === f.target).map(row => row.mass * row.derivative)) / targetMass;
  return { partition, relation, joint, dlogZ, dnll, rows: rows.length };
}
function runCase(f) {
  const checks = [], details = {}, p = parameters();
  function check(name, residual, tolerance = EPS) {
    checks.push({ name, residual, tolerance, passed: Number.isFinite(residual) && residual <= tolerance });
  }
  function compare(name, a, b) {
    const flat = value => Array.isArray(value) ? value.flat(Infinity) : [value];
    const left = flat(a), right = flat(b);
    if (left.length !== right.length) throw Error(`${name}: oracle shape mismatch`);
    check(name, Math.max(0, ...left.map((x, i) => Math.abs(x - right[i]))));
  }
  function valid(name, s) {
    check(`${name}_relation`, Math.abs(sum(s.relation) - 1));
    s.joints.forEach((q, field) => {
      check(`${name}_joint_${field}`, Math.abs(sum(q) - (1 - s.relation[0])));
      check(`${name}_token_${field}`, Math.abs(sum(marginal(q, 0, 3)) + s.relation[0] - 1));
      check(`${name}_byte_${field}`, Math.abs(sum(marginal(q, 1, 2)) + s.relation[0] - 1));
      check(`${name}_nonnegative_${field}`, Math.max(0, -Math.min(...q, ...s.relation)));
    });
  }
  const controlState = hidden(), treatmentState = shown(f), controlWeight = weights(controlState, p), treatmentWeight = weights(treatmentState, p);
  valid('hidden', controlState); valid('shown', treatmentState);
  const control = sumProduct(f, controlWeight, p), treatment = sumProduct(f, treatmentWeight, p);
  const referenceControl = enumerate(f, controlWeight, p), referenceTreatment = enumerate(f, treatmentWeight, p);
  // Reference self-validation is mandatory admission, never a manufactured control failure count.
  for (const oracle of [referenceControl, referenceTreatment]) {
    if (!Number.isFinite(oracle.partition) || Math.abs(sum(oracle.relation) - 1) > EPS || oracle.rows !== 1026
      || oracle.joint.some(q => Math.abs(sum(q) + oracle.relation[0] - 1) > EPS)
      || [...oracle.relation, ...oracle.joint.flat()].some(x => !Number.isFinite(x) || x < 0)) throw Error('invalid enumeration reference');
  }
  for (const [name, actual, expected] of [['hidden', control, referenceControl], ['shown', treatment, referenceTreatment]]) {
    compare(`${name}_partition`, actual.partition, expected.partition); compare(`${name}_relation`, actual.relation, expected.relation); compare(`${name}_joint`, actual.joint, expected.joint);
    valid(`${name}_readout`, { relation: actual.relation, joints: actual.joint });
  }
  compare('rho0_partition', control.partition, 1);
  check('rho0_weights', Math.max(...controlWeight.relation.map(Math.abs), ...controlWeight.endpoints.flat().map(Math.abs)));
  details.gradients = [];
  for (const key of ['strength', 'scale', 'slope', 'threshold', 'base']) {
    const dw = key === 'base' ? null : weights(treatmentState, p, key);
    const analytic = enumerate(f, treatmentWeight, p, dw, key === 'base');
    const minus = { ...p, [key]: p[key] - DIFFERENCE_STEP }, plus = { ...p, [key]: p[key] + DIFFERENCE_STEP };
    const lo = sumProduct(f, weights(treatmentState, minus), minus), hi = sumProduct(f, weights(treatmentState, plus), plus);
    const dz = (Math.log(hi.partition) - Math.log(lo.partition)) / (2 * DIFFERENCE_STEP);
    const dnll = (-Math.log(hi.relation[f.target]) + Math.log(lo.relation[f.target])) / (2 * DIFFERENCE_STEP);
    check(`gradient_partition_${key}`, Math.abs(dz - analytic.dlogZ), GRAD_EPS); check(`gradient_nll_${key}`, Math.abs(dnll - analytic.dnll), GRAD_EPS);
    details.gradients.push({ key, analytic_partition: analytic.dlogZ, finite_partition: dz, analytic_nll: analytic.dnll, finite_nll: dnll });
  }
  details.mixed_empty = [];
  for (const e of [0, 0.25, 0.5, 0.75, 1]) {
    const s = state([e, (1 - e) / 2, (1 - e) / 2], Array.from({ length: 4 }, () => uniform(4)));
    valid(`mixed_${e}`, s);
    const w = weights(s, p), actual = sumProduct(f, w, p), oracle = enumerate(f, w, p);
    compare(`mixed_${e}_partition`, actual.partition, oracle.partition); compare(`mixed_${e}_readout`, actual.relation, oracle.relation);
    const relationOnly = sumProduct(f, { ...w, endpoints: w.endpoints.map(q => q.map(() => 0)) }, p);
    const odds = output => Math.log((1 - output.relation[0]) / output.relation[0]);
    const endpointShift = odds(actual) - odds(relationOnly);
    check(`ignorance_endpoint_neutrality_${e}`, Math.max(Math.abs(endpointShift), ...w.endpoints.flat().map(Math.abs)));
    if (e === 1) check('exact_empty_endpoint_neutrality', Math.max(Math.abs(endpointShift), ...w.endpoints.flat().map(Math.abs)));
    // For an informative conditional Q, compare with the independently factored (1-e)*(Q-U) expression.
    const conditional = sharp(4, f.shown, 0.75);
    const informative = state(s.relation, Array.from({ length: 4 }, () => conditional));
    valid(`informative_mixed_${e}`, informative);
    const informativeWeights = weights(informative, p), informativeOutput = sumProduct(f, informativeWeights, p);
    const informativeOracle = enumerate(f, informativeWeights, p);
    compare(`informative_mixed_${e}_readout`, informativeOutput.relation, informativeOracle.relation);
    for (let field = 0; field < 4; field++) {
      const q = informative.joints[field], token = marginal(q, 0, 3), byte = marginal(q, 1, 2);
      const rt = rho(confidence(token, e), p), rb = rho(confidence(byte, e), p), k = 9 * sigmoid(p.strength);
      const qt = marginal(conditional, 0, 3), qb = marginal(conditional, 1, 2);
      const ut = marginal(uniform(4), 0, 3), ub = marginal(uniform(4), 1, 2);
      PAIRS.forEach(([t, b], v) => compare(`mixed_${e}_attenuation_${field}_${v}`, informativeWeights.endpoints[field][v],
        k * (1 - e) * (rt * (qt[t] - ut[t]) + rb * (qb[b] - ub[b]))));
    }
    details.mixed_empty.push({ e, endpoint_shift: endpointShift, relation_only_odds: odds(relationOnly), full_odds: odds(actual),
      positive_none: s.joints[0][3], informative_endpoint_shift: odds(informativeOutput) - odds(relationOnly), informative_state: informative,
      informative_log_weights: informativeWeights });
  }
  for (const raw of [-30, Math.log(0.5), 0, 30]) {
    const k = 9 * sigmoid(raw); check(`cap_${raw}`, k >= 0 && k <= 9 && Number.isFinite(k) ? 0 : 1);
    const output = sumProduct(f, weights(treatmentState, { ...p, strength: raw }), p); check(`cap_finite_${raw}`, Number.isFinite(output.partition) && output.relation.every(x => x > 0) ? 0 : 1);
  }
  let current = hidden();
  details.trajectory = [];
  for (let step = 0; step < 4; step++) {
    const next = step === 2 ? state(sharp(3, 2, 0.99), Array.from({ length: 4 }, () => sharp(4, 2, 0.99))) : state(sharp(3, 1, 0.99), Array.from({ length: 4 }, () => sharp(4, 0, 0.99)));
    current = advance(current, next, 0.5);
    valid(`advance_${step}`, current); details.trajectory.push({ relation: current.relation, joints: current.joints, visibility: rho(confidence(current.relation), p) });
  }
  check('answer_flip_remasking', Math.max(0, details.trajectory[2].visibility - details.trajectory[1].visibility));
  details.visibility = [33, 4097].map(n => {
    let q = uniform(n); const values = [];
    for (let step = 0; step < 4; step++) { q = blend(q, sharp(n, step === 2 ? 1 : 0, 1), 0.5); values.push(rho(confidence(q), p)); }
    check(`visibility_flip_${n}`, Math.max(0, values[2] - values[1])); return { n, values, tie2: rho(0.5, p), tie8: rho(0.125, p) };
  });
  compare('single_support_confidence', confidence(uniform(1)), 1);
  const singletonWrong = wrongAlternative([1], 0);
  check('single_support_wrong_unavailable', singletonWrong.unavailable && singletonWrong.value === 0 ? 0 : 1);
  let rejected = false; try { uniform(0); } catch { rejected = true; } check('empty_support_rejected', rejected ? 0 : 1);
  compare('positive_none_not_inactive', confidence([0.3, 0.3], 0.4), 0.4);
  compare('legal_pair_token_reference', marginal(uniform(4), 0, 3), [0.5, 0.25, 0.25]);
  compare('legal_pair_byte_reference', marginal(uniform(4), 1, 2), [0.75, 0.25]);
  const exactState = state([0, 1, 0], Array.from({ length: 4 }, () => [1, 0, 0, 0]));
  const opposite = state([0.3, 0.1, 0.6], Array.from({ length: 4 }, () => [0, 0, 1, 0]));
  const suppliedUpdate = advance(exactState, opposite, 0.5, [true, true, false, false, false]);
  compare('supplied_relation_retained', suppliedUpdate.relation, exactState.relation);
  compare('supplied_endpoint_retained', suppliedUpdate.joints[0], exactState.joints[0]);
  check('unsupplied_endpoint_changes', suppliedUpdate.joints[1][2] > 0 && suppliedUpdate.joints[1][0] < exactState.joints[1][0] ? 0 : 1);
  valid('supplied_advance', suppliedUpdate); compare('supplied_visibility', rho(1, p, false, true), 1);
  details.corruptions = [];
  // Distinct indexed draws across relation and endpoint fields; joint scaling happens last.
  for (const t of [1, unit(f.index, 'noise_t')]) {
    const visible = Array.from({ length: 5 }, (_, field) => t !== 1 && unit(f.index, `shown_${field}`) < 1 - t);
    const gold = [f.target, f.shown, f.shown, f.shown, f.shown];
    const first = [referenceControl.relation, ...referenceControl.joint];
    const alternatives = first.map((probability, field) => wrongAlternative(probability, gold[field]));
    const selectedValues = gold.map((value, field) => visible[field] && unit(f.index, `wrong_${field}`) < 0.1 ? alternatives[field].value : value);
    const selected = t === 1 ? hidden() : state(visible[0] ? sharp(3, selectedValues[0], 0.3 + 0.7 * unit(f.index, 'sharp_0')) : uniform(3),
      Array.from({ length: 4 }, (_, field) => visible[field + 1] ? sharp(4, selectedValues[field + 1], 0.3 + 0.7 * unit(f.index, `sharp_${field + 1}`)) : uniform(4)), visible.map(value => !value));
    const detached = sumProduct(f, weights(selected, p), p);
    const ownPrediction = { relation: detached.relation, joints: detached.joint, absent: Array(5).fill(false) };
    const softMask = unit(f.index, `soft_mask_${t}`) < 0.5;
    const second = softMask ? advance(selected, ownPrediction, 0.5, visible) : selected;
    valid(`corruption_${t}`, selected); valid(`second_pass_${t}`, second);
    details.corruptions.push({ t, visible, selected_values: selectedValues, alternatives, soft_mask: softMask, state: selected, second_state: second, known_target_scored: true, loss_weight: 1 });
  }
  // The density integrates to1; fixed known targets are scored at every t, including softened/wrong states.
  const cells = 1024, integral = 0.15 + 0.85 * sum(Array(cells).fill(1 / cells)); compare('weight1_objective_mass', integral, 1);
  details.inverse_t = [1e-2, 1e-4, 1e-8].map(cutoff => ({ cutoff, integral: 0.15 + 0.85 * Math.log(1 / cutoff) }));
  check('inverse_t_divergence', details.inverse_t.every((row, i, rows) => !i || row.integral > rows[i - 1].integral) ? 0 : 1);
  check('all_hidden_pass_reuse', canonical(hidden()) === canonical(controlState) ? 0 : 1);
  const required = ['gradient_partition_base', 'gradient_nll_strength', 'exact_empty_endpoint_neutrality', 'answer_flip_remasking', 'empty_support_rejected', 'all_hidden_pass_reuse', 'ignorance_endpoint_neutrality_0.5', 'legal_pair_token_reference', 'legal_pair_byte_reference'];
  if (required.some(name => !checks.some(row => row.name === name)) || checks.length < 100) throw Error('missing registered arithmetic checks');
  const failed = checks.filter(row => !row.passed);
  return { control_nll: -Math.log(control.relation[f.target]), treatment_nll: -Math.log(treatment.relation[f.target]), checks, failed, details };
}

export async function prepare(entryPath, outputPath) {
  const started = performance.now();
  if (!entryPath || !outputPath) throw Error('Usage: bun prepare-soft-diffusion-arithmetic.mjs ENTRY OUTPUT_DIRECTORY');
  const entryFile = resolve(entryPath), directory = resolve(outputPath), { entry, commit } = await validateEntryFile(entryFile);
  if (entry.id !== 'H015-centered-soft-evidence' || entry.review.status !== 'approved' || entry.arithmetic_design?.cases !== 64 || entry.arithmetic_design?.fixture_policy !== POLICY) throw Error('arithmetic registration is not approved or policy differs');
  const source = fileURLToPath(import.meta.url), sourceBytes = await readFile(source), entryBytes = await readFile(entryFile);
  const sourceCheck = Bun.spawnSync(['git', '-C', resolve(source, '../..'), 'diff', '--quiet', 'HEAD', '--', source], { stdout: 'pipe', stderr: 'pipe' });
  const tracked = Bun.spawnSync(['git', '-C', resolve(source, '../..'), 'ls-files', '--error-unmatch', source], { stdout: 'pipe', stderr: 'pipe' });
  if (sourceCheck.exitCode || tracked.exitCode) throw Error('preparer must be tracked, committed and unchanged');
  const fixtures = Array.from({ length: 64 }, (_, index) => fixture(index));
  const identities = fixtures.map((f, index) => ({ source: 'finite-domain-arithmetic', language: 'und', id: `H014-case-${String(index).padStart(3, '0')}`, record_sha256: sha(canonical(f)) }));
  const cases = fixtures.map(f => runCase(f));
  const failures = cases.flatMap((result, index) => result.failed.map(check => ({ case: identities[index].id, ...check })));
  // Correctness is universal here, not a bootstrap guardrail: even one failed invariant refuses admission.
  if (failures.length) throw Error(`arithmetic admission failed: ${JSON.stringify(failures)}`);
  const cohort = { name: POLICY, sha256: sha(canonical(identities)), records: identities };
  const evaluator = sha(sourceBytes), model = sha(canonical({ kind: 'finite_joint_spec_not_checkpoint', policy: POLICY, fixtures }));
  const report = arm => ({ version: 1, evaluator_sha256: evaluator, model_sha256: model, cohort,
    semantics: 'FP64 source-derived EMPTY/positive circuit branch arithmetic, not model inference or extraction quality. Fixed relation target; all legal endpoint assignments are marginalized in both arms.',
    modes: { proposed_entities: { documents: identities.map(identity => ({ ...identity, counts: {} })), loss_stages: { documents: identities.map((identity, index) => ({ ...identity, stages: { gold: 1, fixed_target_nll: cases[index][`${arm}_nll`], invariant_failures: arm === 'control' ? 0 : cases[index].failed.length } })) } } } });
  const control = report('control'), treatment = report('treatment');
  for (const value of [control, treatment]) {
    const documents = value.modes.proposed_entities.documents, stages = value.modes.proposed_entities.loss_stages.documents;
    const identityOf = row => Object.fromEntries(Object.entries(row).filter(([key]) => !['counts', 'stages'].includes(key)));
    if (documents.length !== 64 || stages.length !== 64 || documents.some((row, index) => canonical(identities[index]) !== canonical(identityOf(row)))
      || stages.some((row, index) => canonical(identities[index]) !== canonical(identityOf(row)))) throw Error('report identity parity failed');
  }
  const timing = { seconds: (performance.now() - started) / 1000, max_rss_bytes: process.resourceUsage().maxRSS * 1024 };
  if (timing.seconds > 60 || timing.max_rss_bytes > 512 * 1024 ** 2) throw Error('registered arithmetic resource allowance exceeded');
  const evidence = { policy: POLICY, entry_commit: commit, entry_sha256: sha(entryBytes), evaluator_sha256: evaluator,
    tolerances: { normalization_absolute: EPS, gradient_absolute: GRAD_EPS, symmetric_difference_step: DIFFERENCE_STEP,
      rationale: 'FP64 epsilon is2.22e-16; <=1026 nonnegative tuple contributions allow rounding on the order of1e-12. 1e-10 leaves margin for contraction ordering without admitting a missing branch. Symmetric differences at1e-5 have O(h^2) truncation and O(epsilon/h) cancellation; absolute1e-6 is conservative for bounded logits/scalars, and raw numerical residuals are retained.' },
    fixtures, cases, timing, reference_failures: 0, invariant_failures: failures,
    graph_estimates: [2, 64, 2048].map(q => ({ q, h: 512, directed_pairs: q * q, csr_i32_edge_bytes: q * q * 4, csr_i32_offset_bytes: (q + 1) * 4, forward_qk_and_av_multiply_adds: 2 * q * q * 512, slot_f32_bytes: q * 512 * 4, measured_runtime: false })),
    limitations: 'No CUDA execution, GraphMixer, learned reverse process, neural model, corpus or quality evidence. Independent enumeration and source-derived sum-product agree only on these exact finite fixtures.' };
  const texts = { 'control.json': JSON.stringify(control, null, 2) + '\n', 'treatment.json': JSON.stringify(treatment, null, 2) + '\n', 'evidence.json': JSON.stringify(evidence, null, 2) + '\n' };
  texts['admission.json'] = JSON.stringify({ entry_commit: commit, entry_sha256: sha(entryBytes), evaluator_sha256: evaluator, cohort_sha256: cohort.sha256,
    model_sha256: model, files: Object.entries(texts).map(([file, bytes]) => ({ file, sha256: sha(bytes) })), timing, all_invariants_passed: true, rows_per_arm: 64 }, null, 2) + '\n';
  for (const name of Object.keys(texts)) { try { await stat(join(directory, name)); throw Error(`refusing existing output ${name}`); } catch (error) { if (error.code !== 'ENOENT') throw error; } }
  await mkdir(directory, { recursive: true });
  for (const [name, bytes] of Object.entries(texts)) await writeFile(join(directory, name), bytes, { flag: 'wx' });
  console.log(JSON.stringify({ directory, rows: 64, checks: sum(cases.map(result => result.checks.length)), ...timing }));
}
if (import.meta.main) prepare(...process.argv.slice(2)).catch(error => { console.error(error.message); process.exitCode = 1; });
