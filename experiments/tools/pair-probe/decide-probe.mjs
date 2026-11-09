import { documentMetrics, logSumExp, mean, pairedBootstrap, verdict } from './metrics.mjs';
import { SEEDS, PROTOCOL, loadFeatures } from './fit-probe.mjs';
import { MODEL_SHA256, options } from './select-cohort.mjs';
import { REGISTRATION, validateFeatures, validatePredictions, withSlotRule } from './binding.mjs';
const metrics = ['auc', 'top1', 'union_ce', 'correct_probability'];
function documentMap(run, field) {
  const map = new Map(run[field].map(doc => [doc.id, doc]));
  if (map.size !== run[field].length) throw new Error('duplicate document identity');
  return map;
}
export function ensemble(documents) {
  const first = documents[0];
  for (const doc of documents) if (doc.id !== first.id || doc.textsha !== first.textsha || doc.anchors.length !== first.anchors.length) throw new Error('unpaired documents');
  return { ...first, anchors: first.anchors.map((anchor, i) => {
    const seedLogs = documents.map(doc => {
      const other = doc.anchors[i];
      if (other.id !== anchor.id || JSON.stringify(other.positive) !== JSON.stringify(anchor.positive) || other.scores.length !== anchor.scores.length) throw new Error('unpaired anchor candidates');
      const normalizer = logSumExp(other.scores);
      return other.scores.map(value => value - normalizer);
    });
    // Stay in log space: flooring underflowed probabilities creates false AUC ties.
    const scores = anchor.scores.map((_, j) => logSumExp(seedLogs.map(values => values[j])) - Math.log(documents.length));
    return { ...anchor, scores };
  }) };
}
function summarize(documents, select) {
  const per_document = documents.flatMap(doc => {
    const anchors = doc.anchors.filter(select);
    const values = documentMetrics(anchors);
    return values ? [{ id: doc.id, textsha: doc.textsha, anchors: anchors.length, ...values }] : [];
  });
  return { documents: per_document.length, anchors: per_document.reduce((n, doc) => n + doc.anchors, 0),
    ...Object.fromEntries(metrics.map(key => [key, mean(per_document.map(doc => doc[key]))])), per_document };
}
function differences(treatment, baseline) {
  if (treatment.documents !== baseline.documents || treatment.per_document.some((doc, i) => doc.id !== baseline.per_document[i].id || doc.textsha !== baseline.per_document[i].textsha || doc.anchors !== baseline.per_document[i].anchors)) throw new Error('unpaired metric documents');
  return Object.fromEntries(metrics.map(key => [key, treatment.documents ? pairedBootstrap(treatment.per_document.map((doc, i) => doc[key] - baseline.per_document[i][key])) : null]));
}
function compare(subject, control, select) {
  const treatment = summarize(subject, select), baseline = summarize(control, select);
  return { subject_aware: treatment, control: baseline, differences: differences(treatment, baseline) };
}
function frozenScores(documents) {
  return documents.filter(doc => doc.partition === 'heldout').map(doc => ({ ...doc, anchors: doc.anchors.map(anchor => ({ ...anchor,
    scores: anchor.candidates.map(candidate => logSumExp(candidate.starts.map(start => anchor.base[start])) - Math.log(candidate.starts.length)),
    positive: anchor.candidates.map(candidate => candidate.positive) })) }));
}
function identicalSupports(documents) {
  let comparisons = 0, identical = 0;
  const anchors = [];
  for (const doc of documents.filter(doc => doc.partition === 'heldout')) for (const anchor of doc.anchors.filter(anchor => anchor.primary)) {
    let count = 0;
    for (const positive of anchor.candidates.filter(candidate => candidate.positive)) for (const negative of anchor.candidates.filter(candidate => !candidate.positive)) {
      comparisons++;
      if (JSON.stringify(positive.starts) === JSON.stringify(negative.starts)) { identical++; count++; }
    }
    if (count) anchors.push({ document: doc.id, anchor: anchor.id, pairs: count });
  }
  return { positive_negative_pairs: comparisons, identical_mention_start_support_pairs: identical, fraction: comparisons ? identical / comparisons : null, anchors };
}
export function decide(input, features, cohort, registration = REGISTRATION) {
  validateFeatures(features.metadata, cohort, registration);
  if (input.format !== 'pair-probe-v1' || input.model_sha256 !== MODEL_SHA256 || JSON.stringify(input.protocol) !== JSON.stringify(PROTOCOL)) throw new Error('probe identity/protocol mismatch');
  if (input.feature_metadata_sha256 !== features.metadata_sha256) throw new Error('feature_metadata_sha256 mismatch');
  if (JSON.stringify(input.exclusions) !== JSON.stringify(features.metadata.exclusions)) throw new Error('prediction exclusions mismatch');
  for (const partition of Object.keys(registration.digests)) if (input.cohort_digests?.[partition] !== registration.digests[partition]) throw new Error('cohort digest mismatch');
  if (input.runs.length !== 6) throw new Error('exactly three paired seeds required');
  const runs = Object.fromEntries(['subject-aware', 'control'].map(arm => [arm, SEEDS.map(seed => {
    const matching = input.runs.filter(run => run.arm === arm && run.seed === seed);
    if (matching.length !== 1 || matching[0].best_epoch < 1 || matching[0].best_epoch > 20) throw new Error('missing or duplicated paired run');
    return matching[0];
  })]));
  for (const arm of Object.values(runs)) for (const run of arm) for (const field of ['predictions', 'subject_permutation']) validatePredictions(run[field], features.metadata.documents);
  const reference = features.metadata.documents.filter(doc => doc.partition === 'heldout').map(doc => doc.id);
  const joined = (arm, field) => {
    const maps = runs[arm].map(run => documentMap(run, field));
    return reference.map(id => ensemble(maps.map(map => map.get(id))));
  };
  const aware = joined('subject-aware', 'predictions'), control = joined('control', 'predictions');
  const primary = compare(aware, control, anchor => anchor.primary);
  const seed_differences = SEEDS.map((seed, i) => {
    const treatment = summarize(runs['subject-aware'][i].predictions, anchor => anchor.primary);
    const baseline = summarize(runs.control[i].predictions, anchor => anchor.primary);
    return { seed, auc: treatment.auc - baseline.auc, top1: treatment.top1 - baseline.top1 };
  });
  const on_policy = compare(aware, control, anchor => !anchor.primary && anchor.on_policy);
  const permuted = compare(joined('subject-aware', 'subject_permutation'), joined('control', 'subject_permutation'), anchor => anchor.primary && anchor.permutable);
  const originalPermutable = compare(aware, control, anchor => anchor.primary && anchor.permutable);
  const primaryAnchors = aware.flatMap(doc => doc.anchors.filter(anchor => anchor.primary));
  const coverage = { eligible_anchors: primaryAnchors.length, own_sample_covered_anchors: primaryAnchors.filter(anchor => anchor.on_policy).length,
    fraction: primaryAnchors.length ? primaryAnchors.filter(anchor => anchor.on_policy).length / primaryAnchors.length : null,
    sampled_anchor_rows: on_policy.subject_aware.anchors };
  const decision = primary.differences.auc ? verdict(primary.differences.auc, primary.differences.top1, seed_differences.map(value => value.auc), primary.subject_aware.documents)
    : { verdict: 'INCONCLUSIVE', reason: 'no valid held-out documents' };
  return { format: 'pair-probe-verdict-v1', ...decision, minimum_worthwhile_auc: 0.03, seed_differences, primary, on_policy, coverage,
    diagnostics: { frozen_base_only: summarize(frozenScores(features.documents), anchor => anchor.primary),
      control_auc_headroom: primary.control.auc === null ? null : 1 - primary.control.auc, identical_mention_start_support: identicalSupports(features.documents) },
    subject_permutation: { original: originalPermutable, permuted,
      original_minus_permuted: { subject_aware: differences(originalPermutable.subject_aware, permuted.subject_aware), control: differences(originalPermutable.control, permuted.control) },
      coverage: { documents: originalPermutable.subject_aware.documents, anchors: originalPermutable.subject_aware.anchors, total_documents: primary.subject_aware.documents,
        total_anchors: primaryAnchors.length, fraction: primaryAnchors.length ? originalPermutable.subject_aware.anchors / primaryAnchors.length : null } },
    cohort_digests: input.cohort_digests, model_sha256: input.model_sha256, feature_metadata_sha256: features.metadata_sha256,
    exclusions: input.exclusions, uncertainty: '10000 paired document resamples, percentile 95% interval; log-mean entity softmax probabilities over the three seeds before document metrics',
    interpretation: 'Falsifies only the small frozen-feature conditional-pointer mechanism, not end-to-end subject conditioning.' };
}
if (import.meta.main) {
  const args = options(Bun.argv.slice(2), ['--predictions', '--features', '--cohort', '--output', '--slot-rule']);
  if (!args.predictions || !args.features || !args.cohort || !args.output) throw new Error('usage: decide-probe.mjs --predictions DIR/predictions.json --features DIR --cohort cohort.json --output verdict.json [--slot-rule subject|relation]');
  const registration = withSlotRule(args['slot-rule'] ?? 'subject');
  const cohort = await Bun.file(args.cohort).json();
  const features = await loadFeatures(args.features, cohort, registration);
  const result = decide(await Bun.file(args.predictions).json(), features, cohort, registration);
  await Bun.write(args.output, JSON.stringify(result, null, 2) + '\n');
  console.log(`${result.verdict}: ${result.reason}`);
}
